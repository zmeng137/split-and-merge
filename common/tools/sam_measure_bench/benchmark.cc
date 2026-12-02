// Standalone benchmark only. Never linked into sam-job/sam-measure.
#include "distributed/distributed_checkpoint_v2.h"
#include "distributed/native_checkpoint_v1_recovery.h"
#include "distributed/physical_axis_recovery_placement.h"
#include "measurement/distributed_transfer.h"
#include "measurement/connected_correlators.h"
#include "measurement/born_sampling.h"
#include "platform/mpi_collective_transport.h"
#include "platform/mpi_distributed_checkpoint_io.h"
#include "platform/generic_mpi_runtime_profile.h"
#include "platform/mpi_measurement_backend.h"
#include "sam_lingsheng/thread_policy.h"
#include "tools/sam_measure_bench/numerical_progress.h"
#include "measurement/progress_snapshot.h"
#include "tools/sam_measure_bench/checkpoint_norm.h"
#include "benchmark/performance_profile.h"
#include "resource/resource_inventory.h"
#include "local/memory_budget.h"
#include "json.hpp"
#include <mpi.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <sys/resource.h>

namespace d = sam::distributed;
namespace m = sam::measurement;
namespace p = sam::platform;
namespace b = sam::benchmark;
namespace fs = std::filesystem;
using J = nlohmann::ordered_json;
void Need(bool ok,const char* why) {if(!ok)throw std::runtime_error(why);}
void Mpi(int result){Need(result==MPI_SUCCESS,"MPI operation failed");}
J Read(const fs::path& path,std::size_t byte_limit) {
  Need(fs::file_size(path)<=byte_limit,"request exceeds admitted metadata limit");
  std::ifstream in(path);J value;in>>value;Need(bool(in),"request read failed");return value;
}
std::string NativeManifestSha(const fs::path& path,std::size_t limit) {
  Need(fs::is_regular_file(fs::symlink_status(path)),"native manifest is not a regular file");
  const auto bytes=fs::file_size(path);
  Need(bytes<=limit,"native manifest exceeds metadata limit");
  std::string data(static_cast<std::size_t>(bytes),'\0');
  std::ifstream in(path,std::ios::binary);
  in.read(data.data(),static_cast<std::streamsize>(data.size()));
  Need(in.gcount()==static_cast<std::streamsize>(data.size()) &&
      in.peek()==std::char_traits<char>::eof(),"native manifest changed during bounded read");
  return sam::Sha256Hex(sam::ComputeSha256(
      reinterpret_cast<const std::uint8_t*>(data.data()),data.size()));
}
void Write(const fs::path& path,const J& value) {
  Need(!fs::exists(path),"output already exists");
  std::ofstream out(path);out<<value.dump(2)<<'\n';out.flush();Need(bool(out),"output write failed");
}
std::uint64_t FingerprintValue(std::uint64_t fingerprint,std::size_t query_id,sam::Complex value) {
  // Stable FNV-1a over the logical ID and exact finite IEEE-754 result bits.
  const auto mix=[&](std::uint64_t word) {
    for(unsigned int shift=0;shift<64;shift+=8) {
      fingerprint^=(word>>shift)&0xffU;
      fingerprint*=1099511628211ULL;
    }
  };
  std::uint64_t real_bits=0,imag_bits=0;
  static_assert(sizeof(real_bits)==sizeof(value.real()),"unexpected double representation");
  const double real=value.real(),imag=value.imag();
  std::memcpy(&real_bits,&real,sizeof(real_bits));
  std::memcpy(&imag_bits,&imag,sizeof(imag_bits));
  mix(static_cast<std::uint64_t>(query_id));mix(real_bits);mix(imag_bits);
  return fingerprint;
}
J RecoveryCounters(const d::CheckpointRecoveryReadStatistics& stats) {
  return {{"sha256_backend",stats.sha256_backend},
    {"integrity_strategy",stats.integrity_strategy},
    {"verifier_read_bytes",stats.verifier_read_bytes},
    {"owned_chunk_read_bytes",stats.owned_chunk_read_bytes},
    {"payload_read_calls",stats.payload_read_calls},
    {"payload_io_seconds",stats.payload_io_nanoseconds*1e-9},
    {"tensor_checksum_seconds",stats.checksum_nanoseconds*1e-9},
    {"tensor_decode_seconds",stats.decode_nanoseconds*1e-9},
    {"checksum_threads",stats.checksum_threads},
    {"stream_collective_seconds",stats.collective_nanoseconds*1e-9}};
}
// Each rank writes locally timed milestones; no extra MPI or payload checks.
class Progress final : public b::LiveProfileSink {
 public:
  Progress(const fs::path& out,int rank,b::PerformanceProfileRecorder& profile,
      const d::CheckpointRecoveryReadStatistics* stats)
      : rank_(rank),profile_(profile),start_(Clock::now()),last_(start_),phase_(start_),stats_(stats) {
    file_.open(out/("progress-rank-"+std::to_string(rank)+".jsonl"));
    Need(bool(file_),"cannot open progress log");profile_.SetLiveSink(this);
  }
  ~Progress() override {profile_.SetLiveSink(nullptr);}
  void Completed(const b::PerformanceProfileSnapshot&) noexcept override {}
  void Milestone(const b::PerformanceProfileSnapshot&,const char* stage,std::size_t bytes) noexcept override {
    try {
      const auto now=Clock::now();const bool changed=stage_!=stage;
      if(!changed && std::chrono::duration<double>(now-last_).count()<30) return;
      J row={{"schema","sam.measurement.progress.v1"},{"rank",rank_},{"stage",stage},
        {"elapsed_seconds",std::chrono::duration<double>(now-start_).count()},
        {"completed_bytes",bytes},{"recovery_counters",stats_?RecoveryCounters(*stats_):J(nullptr)}};
      if(changed && !stage_.empty()) {
        row["previous_stage"]=stage_;
        row["previous_stage_seconds"]=std::chrono::duration<double>(now-phase_).count();
      }
      if(changed){stage_=stage;phase_=now;}last_=now;
      file_<<row.dump()<<'\n';file_.flush();
      if(!file_)std::fputs("measurement progress write failed\n",stderr);
      if(rank_==0)std::cout<<row.dump()<<std::endl;
    }catch(...){std::fputs("measurement progress write failed\n",stderr);}
  }
 private:
  using Clock=std::chrono::steady_clock;
  int rank_;b::PerformanceProfileRecorder& profile_;Clock::time_point start_,last_,phase_;
  std::ofstream file_;std::string stage_;
  const d::CheckpointRecoveryReadStatistics* stats_;
};
d::ProcessGroupPlacement Placement(std::size_t world,std::size_t memory) {
  std::vector<std::size_t> ranks(world);std::iota(ranks.begin(),ranks.end(),0);
  auto inventory=sam::resource::BuildResourceInventory("measure-bench.inventory",
      sam::resource::ResourceFactSource::kVersionedProfile,
      {{"logical",ranks,0,sam::local::CheckedMultiply({world,memory})}});
  std::vector<sam::resource::ExclusiveRankAllocationInput> allocation;
  for(std::size_t rank=0;rank<world;++rank)allocation.push_back({rank,"logical",rank,{rank},0,memory});
  auto quota=sam::resource::BuildExclusiveRankQuota(inventory,"measure-bench.quota",std::move(allocation));
  return d::BuildProcessGroupPlacement(inventory,quota,{"measure-bench.world",ranks});
}
double Start(){Mpi(MPI_Barrier(MPI_COMM_WORLD));return MPI_Wtime();}
double Stop(double start) {
  double local=MPI_Wtime()-start,maximum=0;
  Mpi(MPI_Allreduce(&local,&maximum,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD));return maximum;
}
std::vector<m::SamplingRankCapacity> Capacities(
    const p::GenericMpiRuntimeProfile& runtime,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger,std::size_t threads,std::size_t world) {
  auto h=ledger->available_headroom();
  std::uint64_t local[3]={std::min(threads,runtime.worker_limit()),h.available_workspace_bytes,
      runtime.allowed_cpu_ids().has_value()?1U:0U};
  std::vector<std::uint64_t> all(world*3);
  Mpi(MPI_Allgather(local,3,MPI_UINT64_T,all.data(),3,MPI_UINT64_T,MPI_COMM_WORLD));
  std::vector<m::SamplingRankCapacity> result;
  for(std::size_t r=0;r<world;++r)result.push_back({static_cast<std::size_t>(all[3*r]),
      static_cast<std::size_t>(all[3*r+1]),all[3*r+2]!=0});
  return result;
}
J Evidence(const m::ContractionBatchEvidence& e) {
  return {{"query_count",e.query_count},{"batch_count",e.batch_count},
      {"mixed_batch_count",e.mixed_batch_count},{"maximum_batch_size",e.maximum_batch_size},
      {"shared_query_graph",e.shared_query_graph},{"graph_nodes",e.graph_nodes},
      {"graph_output_aliases",e.graph_output_aliases},{"graph_scalar_closures",e.graph_scalar_closures},
      {"unique_block_contractions",e.unique_block_contractions},
      {"prefix_cache_hits",e.prefix_cache_hits},{"prefix_cache_entries",e.prefix_cache_entries},
      {"prefix_cache_bytes_per_rank",e.prefix_cache_bytes_per_rank},
      {"right_environment_closures",e.right_environment_closures},
      {"physical_slice_fetches",e.physical_slice_fetches},{"workspace_bytes_per_rank",e.workspace_bytes_per_rank},
      {"planned_threads_per_rank",e.planned_threads_per_rank},{"observed_threads_per_rank",e.observed_threads_per_rank},
      {"distributed_numerical_backend",e.distributed_numerical_backend},
      {"observed_threads_scope",e.distributed_numerical_backend?"packing_workers; not measured BLAS threads":"query_workers"},
      {"numerical",NumericalStatisticsJson(e.numerical)}};
}
J TransportDelta(const b::PerformanceProfileSnapshot& before,const b::PerformanceProfileSnapshot& after) {
  J result=J::array();
  for(std::size_t i=0;i<after.semantic_transport.size();++i) {
    const auto& a=after.semantic_transport[i];const auto& z=before.semantic_transport[i];
    result.push_back({{"operation",i},{"calls",a.calls-z.calls},
      {"outbound_bytes",a.outbound_bytes-z.outbound_bytes},{"inbound_bytes",a.inbound_bytes-z.inbound_bytes},
      {"seconds",double(a.nanoseconds-z.nanoseconds)/1e9}});
  }
  Need(!after.overflowed,"profile counters overflowed");return result;
}
std::vector<m::ContractionQuery> Queries(const J& request,const d::CanonicalDistributedCheckpointV2Header& h,std::size_t memory) {
  using Q=m::ContractionQuery;
  const auto sites=request.at("site_ids").get<std::vector<std::size_t>>();
  std::set<std::size_t> actual;
  for(const auto& block:h.logical_blocks)actual.insert(block.physical_site_ids.begin(),block.physical_site_ids.end());
  Need(sites==std::vector<std::size_t>(actual.begin(),actual.end()),"request site order differs");
  Need(request.at("queries").size()>0 && request.at("queries").size()<=memory/(sizeof(Q)+sizeof(sam::Complex)+4*sizeof(std::size_t)),"query count outside bound");
  std::vector<Q> result;
  for(const auto& query:request.at("queries")) {
    Q q;const std::string kind=query.at("kind");
    if(query.contains("connected")) {
      Need(query.at("connected").is_boolean(),"connected must be a boolean");
      Need(kind=="expectation" && query.contains("operators") &&
          query.at("operators").is_array() && query.at("operators").size()==2,
          "connected requires exactly two operators");
    }
    if(kind=="amplitude") {
      q.kind=Q::Kind::kAmplitude;const std::string bits=query.at("bitstring");
      Need(bits.size()==sites.size() && bits.find_first_not_of("01")==std::string::npos,"invalid bitstring");
      for(const auto& block:h.logical_blocks) {
        std::size_t physical=0;
        for(std::size_t j=0;j<block.physical_site_ids.size();++j) {
          auto found=std::lower_bound(sites.begin(),sites.end(),block.physical_site_ids[j]);
          if(bits.at(static_cast<std::size_t>(found-sites.begin()))=='1')physical|=sam::local::CheckedPowerOfTwo(j);
        }
        q.physical_indices.push_back(physical);
      }
    }else{
      Need(kind=="expectation","invalid query kind");q.kind=Q::Kind::kExpectation;
      Need(query.at("operators").size()<=2,"operator list exceeds benchmark bound");
      for(const auto& op:query.at("operators")) {
        const auto name=op.at(1).get<std::string>();m::LocalSpinOp v;
        if(name=="Sx")v=m::LocalSpinOp::kSx;else if(name=="Sy")v=m::LocalSpinOp::kSy;
        else {Need(name=="Sz","unknown spin operator");v=m::LocalSpinOp::kSz;}
        q.operators.push_back({op.at(0).get<std::size_t>(),v});
      }
    }
    result.push_back(std::move(q));
  }
  Need(result[0].kind==Q::Kind::kExpectation && result[0].operators.empty(),"first query must be norm");
  return result;
}
int Run(int argc,char** argv,int rank,int world) {
  Need(argc==6 || argc==7,"usage: bench CHECKPOINT REQUEST_JSON OUTPUT_DIRECTORY MEMORY_BYTES_PER_RANK THREADS [INTEGRITY_INDEX]");
  const fs::path checkpoint=fs::canonical(argv[1]),request_path=fs::canonical(argv[2]),out=fs::absolute(argv[3]);
  const bool native=fs::is_directory(checkpoint);
  Need(!native || argc==6,"SAMNCP1 does not accept a legacy integrity index sidecar");
  const auto memory=std::stoull(argv[4]),threads=std::stoull(argv[5]);
  Need(memory>0 && threads>0,"invalid memory or threads");
  // Large all-site labels exceed the historical 1 MiB request cap. Keep JSON
  // parsing bounded by the admitted per-rank memory instead of a workload-sized
  // constant; retain 1 MiB compatibility for small-memory archived invocations.
  const auto request_metadata_limit=std::max<std::size_t>(1024*1024,memory/64);
  const J request=Read(request_path,request_metadata_limit);
  Need(request.at("schema")=="sam.saved_mps_benchmark.request.v1","request schema differs");
  const auto repeats=request.at("repeats").get<std::size_t>(),batch=request.at("batch_size").get<std::size_t>(),
      shots=request.at("shots").get<std::size_t>();
  Need(repeats>0 && repeats<=4 && shots<=1000000,"request size outside bound");
  const auto result_storage=request.value("result_storage",std::string("per-rank"));
  Need(result_storage=="per-rank" || result_storage=="shared-rank0","invalid result storage");
  const bool shared_rank0=result_storage=="shared-rank0";
  // Requests generated now explicitly select parallel once. Missing modes
  // retains compatibility with archived requests and their comparison records.
  const auto requested_modes=request.value("modes",std::vector<std::string>{"single","batch","parallel"});
  Need(!requested_modes.empty() && requested_modes.size()<=3,"invalid measurement modes");
  for(const auto& mode:requested_modes)
    Need((mode=="single" || mode=="batch" || mode=="parallel") &&
        std::count(requested_modes.begin(),requested_modes.end(),mode)==1,"invalid measurement modes");
  if(rank==0)Need(fs::create_directory(out),"output directory exists or cannot be created");
  Mpi(MPI_Barrier(MPI_COMM_WORLD));
  const auto placement=Placement(static_cast<std::size_t>(world),memory);
  const auto runtime=p::DiscoverGenericMpiRuntimeProfile(MPI_COMM_WORLD,placement,
      {memory,threads,"sam.measure-bench","sam.measure-bench.v1"});
  Need(runtime.thread_budget().local_affinity_disjoint && runtime.worker_limit()==threads,
       "requested threads exceed actual disjoint CPU reservation");
  b::PerformanceProfileRecorder profile(rank,world,placement.fingerprint(),
      runtime.allowed_cpu_ids()?runtime.allowed_cpu_ids()->size():0);
  d::CheckpointRecoveryReadStatistics read_stats;
  Progress progress(out,rank,profile,&read_stats);
  profile.LiveMilestone("inspection",0);
  auto transport=p::BuildMpiCollectiveTransport(MPI_COMM_WORLD,placement,16*1024*1024,&profile);
  std::unique_ptr<d::DistributedCheckpointIo> io;
  if(!native)io=p::BuildMpiDistributedCheckpointIo(MPI_COMM_WORLD,placement,checkpoint,16*1024*1024,&profile);
  auto ledger=sam::local::MemoryLedger::Create({memory,memory,memory});
  if(rank==0)std::cout<<(native?"Inspecting native checkpoint manifest":"Inspecting checkpoint index")<<std::endl;
  double started=Start();
  d::CanonicalDistributedCheckpointV2Header header;
  sam::Sha256Digest legacy_header_sha{},legacy_payload_sha{};
  std::uint64_t total_bytes=0;
  std::string native_manifest_sha;
  // Bound parsing overhead by the admitted per-rank budget, not a fixed
  // metadata size that would reject larger checkpoint shard inventories.
  const auto native_metadata_limit=memory/64;
  if(native){
    std::exception_ptr inspection_error;
    try{
      const auto inspection=d::InspectNativeCheckpointV1(checkpoint,native_metadata_limit);
      header=inspection.header;
      native_manifest_sha=NativeManifestSha(checkpoint/"manifest.json",native_metadata_limit);
      for(const auto& file:inspection.rank_files)total_bytes+=file.at("bytes").get<std::uint64_t>();
    }catch(...){inspection_error=std::current_exception();}
    int failed=inspection_error?1:0,any_failed=0;
    Mpi(MPI_Allreduce(&failed,&any_failed,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD));
    if(any_failed){if(inspection_error)std::rethrow_exception(inspection_error);
      Need(false,"native checkpoint inspection failed on another rank");}
  }else{
    const auto inspection=d::InspectPublishedDistributedCheckpointV2(*io,*transport,ledger,
        d::CheckpointV2MaximumIndexBytesForMetadataBudget(memory));
    header=inspection.header;total_bytes=inspection.total_bytes;
    legacy_header_sha=header.checksums.header_sha256;
    legacy_payload_sha=header.checksums.payload_sha256;
  }
  const double inspect_seconds=Stop(started);
  J geometry=J::array();
  for(const auto& block:header.logical_blocks)
    geometry.push_back({{"id",block.block_id},{"sites",block.physical_site_ids},{"extents",block.extents}});
  if(rank==0) {
    Write(out/"inspection.json",{{"checkpoint_format",native?"SAMNCP1":"SAMDPC2"},
      {"geometry",geometry},{"total_bytes",total_bytes},
      {"source_circuit",header.identity.source_circuit_fingerprint},
      {"completed_layers",header.identity.completed_layer_count},
      {"payload_verified",false},{"inspection_seconds",inspect_seconds}});
    std::cout<<"Metadata verified; recovering checkpoint "<<total_bytes<<" bytes"<<std::endl;
  }
  const auto queries=Queries(request,header,memory);
  std::vector<bool> connected;
  for(const auto& query:request.at("queries"))connected.push_back(query.value("connected",false));
  const bool has_connected=std::any_of(connected.begin(),connected.end(),[](bool flag){return flag;});
  auto fixed_queries=queries;
  const auto connected_dependencies=m::AppendConnectedQueries(connected,&fixed_queries);
  const auto contraction_count=fixed_queries.size();
  Need(!has_connected || contraction_count<=memory/(sizeof(m::ContractionQuery)+
      sizeof(std::optional<sam::Complex>)+8*sizeof(std::size_t)),
      "connected dependency queries exceed memory bound");
  const auto recovery=d::BuildPhysicalAxisRecoveryPlacement(header,world,
      placement.process_group_id(),memory,1024*1024);
  std::optional<fs::path> integrity_index;
  double index_build_seconds=0;int index_created=0;
  if(argc==7) {
    integrity_index=fs::absolute(argv[6]);
    int ready=1;
    if(rank==0)try {
      index_created=!fs::exists(*integrity_index);
    }catch(const std::exception&e){std::cerr<<"Integrity index path: "<<e.what()<<std::endl;ready=0;}
    Mpi(MPI_Bcast(&ready,1,MPI_INT,0,MPI_COMM_WORLD));Need(ready==1,"integrity index path failed");
    Mpi(MPI_Bcast(&index_created,1,MPI_INT,0,MPI_COMM_WORLD));
    if(index_created) {
      read_stats.integrity_strategy="index-build-wait";
      read_stats.sha256_backend="not-started";
      profile.LiveMilestone("integrity_index_build_wait",0);
      const auto build_start=Start();
      if(rank==0)try {
        std::cout<<"Building reusable integrity index once: "<<*integrity_index<<std::endl;
        d::BuildCheckpointChunkIntegrityIndex(*io,*integrity_index,ledger,16*1024*1024,
            d::CheckpointV2MaximumIndexBytesForMetadataBudget(memory),&profile,&read_stats,
            runtime.worker_limit());
      }catch(const std::exception&e){std::cerr<<"Integrity index build: "<<e.what()<<std::endl;ready=0;}
      Mpi(MPI_Bcast(&ready,1,MPI_INT,0,MPI_COMM_WORLD));
      Need(ready==1,"integrity index construction failed; source was not modified");
      index_build_seconds=Stop(build_start);
      if(rank==0)Write(out/"index-build-rank-0.json",
          {{"status","INDEX_BUILD_PASS"},{"index_build_seconds",index_build_seconds},
           {"source_payload_bytes",read_stats.source_payload_bytes},
           {"validation_wall_seconds",read_stats.checksum_nanoseconds*1e-9},
           {"counters",RecoveryCounters(read_stats)}});
    }
    if(rank==0)std::cout<<"Integrity index ready; created="<<index_created
        <<" build_seconds="<<index_build_seconds<<std::endl;
  }
  started=Start();
  auto state=native
      ?d::RecoverNativeCheckpointV1(checkpoint,recovery,*transport,ledger,native_metadata_limit,&profile,&read_stats)
      :d::RecoverDistributedCheckpointV2(*io,recovery,*transport,ledger,&profile,&read_stats,std::nullopt,integrity_index);
  const double recover_seconds=Stop(started);
  profile.LiveMilestone("recovery_complete",0);
  if(native)Need(NativeManifestSha(checkpoint/"manifest.json",native_metadata_limit)==native_manifest_sha,
      "native manifest changed during measurement recovery");
  else Need(state.header.checksums.header_sha256==legacy_header_sha &&
      state.header.checksums.payload_sha256==legacy_payload_sha,"recovered source differs from inspection");
  J recovery_row={{"status","RECOVERY_PASS"},{"rank",rank},{"recovery_seconds",recover_seconds},
      {"inspection_seconds",inspect_seconds},{"payload_verified",true},
      {"checkpoint_format",native?"SAMNCP1":"SAMDPC2"},
      {"measurement_status","NOT_RUN"},{"index_build_seconds",index_build_seconds},
      {"index_created",index_created!=0}};
  if(native){
    recovery_row["integrity"]="sha256-per-chunk";
    recovery_row["checkpoint_manifest_sha256"]=native_manifest_sha;
    recovery_row["read_strategy"]=read_stats.integrity_strategy;
    recovery_row["recovery_counters"]=RecoveryCounters(read_stats);
    recovery_row["source_payload_bytes"]=read_stats.source_payload_bytes;
    recovery_row["owned_chunk_read_bytes"]=read_stats.owned_chunk_read_bytes;
    recovery_row["owned_payload_bytes"]=read_stats.owned_payload_bytes;
    recovery_row["instrumentation_status"]="rank-local read, SHA, mapping and route counters";
  }else{
    recovery_row["read_strategy"]=read_stats.integrity_strategy;
    recovery_row["integrity_index_sha256"]=read_stats.integrity_index_sha256;
    recovery_row["indexed_document_sha256"]=read_stats.indexed_document_sha256;
    recovery_row["recovery_counters"]=RecoveryCounters(read_stats);
    recovery_row["source_payload_bytes"]=read_stats.source_payload_bytes;
    recovery_row["verifier_read_bytes"]=read_stats.verifier_read_bytes;
    recovery_row["owned_chunk_read_bytes"]=read_stats.owned_chunk_read_bytes;
    recovery_row["owned_payload_bytes"]=read_stats.owned_payload_bytes;
    recovery_row["payload_read_calls"]=read_stats.payload_read_calls;
  }
  const auto generation=state.state.state_generation();
  const auto bound_norm=CheckpointNorm(state.header,generation,state.state.source_circuit_fingerprint());
  // Record the already-bound evidence; this does not remeasure or assume norm=1.
  recovery_row["normalization"]={{"generation",generation},{"source",bound_norm.source},
      {"checkpoint_evidence_reused",bound_norm.value.has_value()},
      {"norm2",bound_norm.value?J(*bound_norm.value):J(nullptr)}};
  Write(out/("recovery-rank-"+std::to_string(rank)+".json"),recovery_row);
  const std::size_t query_offset=bound_norm.value?1:0;
  if(query_offset)fixed_queries.erase(fixed_queries.begin());
  std::vector<std::size_t> contracted_query_ids(queries.size()-query_offset);
  std::iota(contracted_query_ids.begin(),contracted_query_ids.end(),query_offset);
  if(rank==0)std::cout<<"Recovery verified; seconds="<<recover_seconds<<std::endl;
  J variants=J::array();
  for(std::size_t repeat=0;repeat<repeats;++repeat) {
    auto modes=requested_modes;
    if(repeat%2)std::reverse(modes.begin(),modes.end());
    for(const auto& mode:modes) {
      const auto workers=mode=="parallel"?threads:1;
      const auto slots=mode=="single"?1:batch;
      std::unique_ptr<sam::lingsheng::ScopedThreadPolicy> numerical_threads;
      std::optional<sam::local::MemoryReservation> progress_buffer_memory;
      std::unique_ptr<NumericalProgressWriter> numerical_progress;
      std::ofstream completed_queries,fixed_progress,sample_output;
      const std::string sample_file="samples-"+std::to_string(repeat)+"-"+mode+".bits";
      std::size_t samples_written=0;
      std::exception_ptr numerical_setup_error;
      try {
#if defined(SAM_LOCAL_MATH_BACKEND_KML) && SAM_LOCAL_MATH_BACKEND_KML == 1
        constexpr auto api=sam::lingsheng::BlasThreadApi::kKml;
#else
        constexpr auto api=sam::lingsheng::BlasThreadApi::kOpenBlas;
#endif
        numerical_threads=sam::lingsheng::ApplyThreadPolicy(api,workers);
        const auto progress_headroom=ledger->available_headroom();
        if(progress_headroom.available_workspace_bytes>=NumericalProgressWriter::BufferedBytes()&&
           progress_headroom.available_resident_bytes>=NumericalProgressWriter::BufferedBytes()&&
           (!progress_headroom.available_total_bytes||*progress_headroom.available_total_bytes>=NumericalProgressWriter::BufferedBytes()))
          progress_buffer_memory.emplace(ledger->ReserveWorkspace(NumericalProgressWriter::BufferedBytes()));
        numerical_progress=std::make_unique<NumericalProgressWriter>(
            (out/("numerical-rank-"+std::to_string(rank)+"-"+std::to_string(repeat)+"-"+mode+".jsonl")).string(),rank,progress_buffer_memory.has_value());
        if(!shared_rank0 || rank==0) {
          completed_queries.open(out/("completed-queries-rank-"+std::to_string(rank)+"-"+std::to_string(repeat)+"-"+mode+".jsonl"));
          Need(bool(completed_queries),"cannot open completed query log");
        }
        if(shared_rank0 && rank==0) {
          fixed_progress.open(out/("fixed-progress-"+std::to_string(repeat)+"-"+mode+".jsonl"));
          Need(bool(fixed_progress),"cannot open fixed progress log");
        }
        if(shots&&rank==0){sample_output.open(out/sample_file,std::ios::binary);Need(bool(sample_output),"cannot open sample output");}
      }catch(...){numerical_setup_error=std::current_exception();}
      int failed=numerical_setup_error?1:0,any_failed=0;
      Mpi(MPI_Allreduce(&failed,&any_failed,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD));
      if(any_failed){if(numerical_setup_error)std::rethrow_exception(numerical_setup_error);
        Need(false,"numerical thread/progress setup failed on another rank");}
      const double numerical_start=MPI_Wtime();
      const auto completed_start=std::chrono::steady_clock::now();
      bool fixed_in_progress=false;
      std::optional<double> observed_norm=bound_norm.value;
      std::size_t completed_query_count=0;
      std::optional<m::ConnectedQueryCompletion> query_completion;
      if(has_connected)query_completion.emplace(connected_dependencies,contraction_count);
      const auto persist_query=[&](std::size_t query_id,sam::Complex value,const char* source) {
        Need(query_id<queries.size() && std::isfinite(value.real()) && std::isfinite(value.imag()),
            "invalid completed measurement");
        if(query_id==0) {
          Need(value.real()>0 && std::abs(value.imag())<=1e-11+1e-10*value.real(),"invalid norm");
          observed_norm=value.real();
        }
        ++completed_query_count;
        const double elapsed=std::chrono::duration<double>(
            std::chrono::steady_clock::now()-completed_start).count();
        J row={{"schema","sam.measurement.completed_query.v1"},{"query_id",query_id},
          {"rank",rank},{"repeat",repeat},{"mode",mode},{"raw_value",{value.real(),value.imag()}},
          {"source",source},{"elapsed_seconds",elapsed}};
        if(observed_norm) {
          row["norm2"]=*observed_norm;
          if(queries[query_id].kind==m::ContractionQuery::Kind::kAmplitude)
            row["probability"]=std::norm(value)/ *observed_norm;
          else if(connected[query_id]) {
            const auto normalized=query_completion->Connected(query_id,*observed_norm);
            row["connected"]=true;
            row["normalized_value"]={normalized.real(),normalized.imag()};
          } else row["normalized_value"]={value.real()/ *observed_norm,value.imag()/ *observed_norm};
        }
        if(!shared_rank0 || rank==0) {
          completed_queries<<row.dump()<<'\n';completed_queries.flush();
          Need(bool(completed_queries),"completed query write failed");
        }
        if(shared_rank0 && rank==0 &&
            (completed_query_count==1 || completed_query_count==queries.size() || completed_query_count%256==0)) {
          fixed_progress<<J{{"schema","sam.measurement.fixed_progress.v1"},
              {"completed_queries",completed_query_count},{"requested_queries",queries.size()},
              {"repeat",repeat},{"mode",mode},{"elapsed_seconds",elapsed},
              {"status",completed_query_count==queries.size()?"COMPLETE":"RUNNING"}}.dump()<<'\n';
          fixed_progress.flush();Need(bool(fixed_progress),"fixed progress write failed");
        }
      };
      const auto record_contraction=[&](std::size_t slot,sam::Complex value,const char* source) {
        if(!query_completion){persist_query(slot,value,source);return;}
        if(slot==0) {
          Need(value.real()>0 && std::abs(value.imag())<=1e-11+1e-10*value.real(),"invalid norm");
          observed_norm=value.real();
        }
        for(const auto query_id:query_completion->Record(slot,value))
          persist_query(query_id,query_completion->Raw(query_id),source);
      };
      m::TransferOptions options{65536,1e-11,1e-11,1e-10};
      options.verified_norm_squared=bound_norm.value;
      options.numerical_backend=p::BuildMpiMeasurementBackend(MPI_COMM_WORLD,state.state,ledger,workers,
          [&](const m::TransferProgress& event){
            auto mapped=event;
            if(fixed_in_progress)mapped.query_id+=query_offset;
            numerical_progress->Record(mapped,MPI_Wtime()-numerical_start);
          });
      options.completed_query=[&](std::size_t id,sam::Complex value) {
        if(fixed_in_progress)record_contraction(id+query_offset,value,"contracted");
      };
      m::DistributedTransfer transfer(state,request.at("site_ids").get<std::vector<std::size_t>>(),
          options,*transport,ledger,&profile);
      auto capacity=Capacities(runtime,ledger,workers,world);
      double env_seconds=0,sampling_seconds=0;
      // Fixed requests select reusable environments independently of sampling.
      // The existing bound-norm sampling path still requires them explicitly.
      // Time the decision/construction outside the fixed-query stage, and reuse
      // its result so sampling never constructs the same environments again.
      const auto prepare_environments=[&](bool required,bool before_fixed) {
        if(rank==0)std::cout<<"Begin "<<repeat<<' '<<mode<<" shared right environments"<<std::endl;
        profile.LiveMilestone((std::to_string(repeat)+"_"+mode+"_right_environments").c_str(),0);
        started=Start();
        bool available=false;
        if(required){transfer.OwnedRightEnvironments();available=true;}
        else available=transfer.PrepareFixedEnvironments(fixed_queries,
            capacity[static_cast<std::size_t>(rank)].available_workspace_bytes);
        env_seconds+=Stop(started);
        const J environment_record=
            {{"status",available?"RIGHT_ENVIRONMENTS_PASS":"RIGHT_ENVIRONMENTS_SKIPPED"},
             {"environment_seconds",env_seconds},{"right_closure_available",available},
             {"execution_order",before_fixed?"shared_environments_before_fixed":"environments_after_fixed"},
             {"numerical_cumulative",NumericalStatisticsJson(options.numerical_backend->statistics())}};
        const std::string suffix=std::to_string(rank)+"-"+std::to_string(repeat)+"-"+mode+".json";
        Write(out/((before_fixed?"environment-before-fixed-rank-":"environment-after-fixed-rank-")+suffix),
            environment_record);
        // A skipped optional preparation can be followed by required sampling
        // preparation after an unknown NORM has been computed. Preserve both
        // decision records and publish the canonical summary exactly once.
        if(available||!before_fixed||shots==0)
          Write(out/("environment-rank-"+suffix),environment_record);
        return available;
      };
      const bool early_environments=prepare_environments(shots>0 && bound_norm.value.has_value(),true);
      const auto fixed_numerical_begin=NumericalStatisticsJson(options.numerical_backend->statistics());
      fixed_in_progress=true;
      if(rank==0)std::cout<<"Begin "<<repeat<<' '<<mode<<" fixed queries"<<std::endl;
      profile.LiveMilestone((std::to_string(repeat)+"_"+mode+"_fixed_queries").c_str(),0);
      auto prior=profile.snapshot();started=Start();
      if(bound_norm.value)record_contraction(0,{*bound_norm.value,0},bound_norm.source);
      m::ContractionBatchResult values;
      if(!fixed_queries.empty())values=transfer.ContractBatch(fixed_queries,capacity,slots);
      fixed_in_progress=false;
      if(bound_norm.value)values.values.insert(values.values.begin(),sam::Complex{*bound_norm.value,0});
      const double fixed_seconds=Stop(started);
      Need(completed_query_count==queries.size(),"completed query count differs");
      Need(values.values.size()==contraction_count,"fixed contraction count differs");
      J connected_values=J::array();
      std::uint64_t connected_value_fingerprint=1469598103934665603ULL;
      if(has_connected) {
        Need(observed_norm.has_value(),"connected normalization is missing");
        for(std::size_t query_id=0;query_id<queries.size();++query_id) {
          if(!connected[query_id])continue;
          const auto value=query_completion->Connected(query_id,*observed_norm);
          connected_value_fingerprint=FingerprintValue(connected_value_fingerprint,query_id,value);
          connected_values.push_back({{"query_id",query_id},{"value",{value.real(),value.imag()}}});
        }
      }
      // Auxiliary one-point contractions are internal; legacy raw values and
      // user query IDs retain their original order and duplicate semantics.
      values.values.resize(queries.size());
      const auto fixed_numerical_end=NumericalStatisticsJson(options.numerical_backend->statistics());
      if(options.numerical_backend){
        m::TransferProgress done;done.stage="fixed_complete";done.phase="end";
        done.group_size=world;done.group_rank=rank;
        done.fixed_nodes_completed=done.fixed_nodes_total=values.execution.graph_nodes;
        done.fixed_completed=done.fixed_requested=fixed_queries.size();
        done.totals=options.numerical_backend->statistics();
        numerical_progress->Record(done,MPI_Wtime()-numerical_start);
      }
      numerical_progress->Flush();
      const auto fixed_transport=TransportDelta(prior,profile.snapshot());
      std::uint64_t value_fingerprint=1469598103934665603ULL;
      J encoded=J::array();for(std::size_t query_id=0;query_id<values.values.size();++query_id) {
        const auto v=values.values[query_id];
        Need(std::isfinite(v.real()) && std::isfinite(v.imag()),"nonfinite measurement");
        value_fingerprint=FingerprintValue(value_fingerprint,query_id,v);
        if(!shared_rank0 || rank==0)encoded.push_back({v.real(),v.imag()});
      }
      const std::string owner_fixed_file="fixed-rank-0-"+std::to_string(repeat)+"-"+mode+".json";
      const std::string owner_result_file="rank-0-"+std::to_string(repeat)+"-"+mode+".json";
      J fixed_row={{"status","FIXED_QUERIES_PASS"},{"fixed_seconds",fixed_seconds},
           {"result_storage",result_storage},{"value_count",values.values.size()},
           {"value_fingerprint",std::to_string(value_fingerprint)},
           {"norm_source",bound_norm.source},{"norm_evidence_generation",generation},
           {"fixed_numerical_begin",fixed_numerical_begin},
           {"numerical_scope","cumulative; subtract fixed_numerical_begin for fixed stage"},
           {"contraction_execution",Evidence(values.execution)},{"semantic_transport",fixed_transport}};
      if(!shared_rank0 || rank==0) {
        fixed_row["values"]=encoded;fixed_row["contracted_query_ids"]=contracted_query_ids;
        if(has_connected)fixed_row["connected_values"]=connected_values;
      }else{
        fixed_row["values_file"]=owner_fixed_file;
        fixed_row["query_mapping_file"]=owner_fixed_file;
        fixed_row["result_owner_rank"]=0;
      }
      if(has_connected) {
        fixed_row["connected_value_convention"]="AB/N-(A/N)*(B/N); values remain raw AB";
        fixed_row["connected_value_count"]=connected_values.size();
        fixed_row["connected_value_fingerprint"]=std::to_string(connected_value_fingerprint);
      }
      Write(out/("fixed-rank-"+std::to_string(rank)+"-"+std::to_string(repeat)+"-"+mode+".json"),fixed_row);
      J sample_bits=J::array(),sampling_threads=J::array(),sampling_planned_threads=J::array();
      J sampling_transport=J::array();std::size_t sampling_batch=0,sample_count=0;std::uint64_t sample_fingerprint=0;
      if(shots>0) {
        if(!early_environments)prepare_environments(true,false);
        capacity=Capacities(runtime,ledger,workers,world);
        m::SamplingRuntimeRequest sampling{{m::SamplingParallelismOrigin::kConfigured,
            {slots?m::SamplingParallelValueKind::kExplicit:m::SamplingParallelValueKind::kAuto,slots},
            {m::SamplingParallelValueKind::kExplicit,workers}},capacity};
        if(rank==0)std::cout<<"Begin "<<repeat<<' '<<mode<<" sampling; environment_seconds="<<env_seconds<<std::endl;
        profile.LiveMilestone((std::to_string(repeat)+"_"+mode+"_sampling").c_str(),0);
        sampling.retain_bitstrings=false;
        sampling.completed_batch=[&](std::size_t begin,const std::vector<std::string>& bits){
          Need(begin==samples_written,"sample output sequence differs");
          for(const auto& row:bits)sample_output<<row<<'\n';
          sample_output.flush();Need(bool(sample_output),"sample output write failed");
          samples_written+=bits.size();
          m::WriteProgressSnapshot(out/("sampling-progress-"+std::to_string(repeat)+"-"+mode+".json"),
              {{"completed_shots",samples_written},{"requested_shots",shots},{"sample_file",sample_file},
               {"status",samples_written==shots?"COMPLETE":"RUNNING"}});
          if(samples_written==shots){sample_output.close();Need(!sample_output.fail(),"sample output close failed");}
        };
        prior=profile.snapshot();started=Start();
        const auto samples=m::SampleBorn({shots,request.at("seed").get<std::uint64_t>()},sampling,transfer,*transport);
        sampling_seconds=Stop(started);
        sample_count=samples.sample_count;sample_fingerprint=samples.sample_fingerprint;
        Need(samples.bitstrings.empty()&&sample_count==shots,"streamed sample output count differs");
        sampling_threads=samples.execution.observed_threads_per_rank;
        sampling_planned_threads=samples.execution.plan.planned_threads_per_rank;
        sampling_batch=samples.execution.plan.planned_batch_size;
        sampling_transport=TransportDelta(prior,profile.snapshot());
      }
      struct rusage usage{};Need(getrusage(RUSAGE_SELF,&usage)==0,"getrusage failed");
      J row={{"mode",mode},{"repeat",repeat},{"samples",sample_bits},
        {"result_storage",result_storage},{"value_count",values.values.size()},
        {"value_fingerprint",std::to_string(value_fingerprint)},
        {"measurement_phase",shots?"fixed-and-sampling":"fixed-only"},
        {"sampling_status",shots?"COMPLETE":"NOT_REQUESTED"},{"norm_source",bound_norm.source},
        {"sample_count",sample_count},{"sample_file",shots?sample_file:""},
        {"sample_fingerprint",std::to_string(sample_fingerprint)},
        {"sample_format","one-bitstring-per-line-v1"},
        {"fixed_seconds",fixed_seconds},{"environment_seconds",env_seconds},{"sampling_seconds",sampling_seconds},
        {"execution_order",shots ?
            (early_environments?"shared_environments_then_fixed_then_sampling":"fixed_then_environments_then_sampling") :
            (early_environments?"shared_environments_then_fixed":"fixed_only")},
        {"fixed_numerical_begin",fixed_numerical_begin},
        {"numerical_scope","cumulative; subtract stage snapshots for disjoint counters"},
        {"contraction_execution",Evidence(values.execution)},
        {"numerical_cumulative",NumericalStatisticsJson(options.numerical_backend->statistics())},
        {"configured_library_threads",numerical_threads->applied_threads()},
        {"memory_status","NOT_VERIFIED"},
        {"sampling_threads",sampling_threads},
        {"sampling_planned_threads",sampling_planned_threads},
        {"sampling_observed_threads_scope","packing_workers; not measured BLAS threads"},
        {"sampling_batch",sampling_batch},{"sampling_probability_mode",transfer.SupportsStreamingSampling()?"streamed-known-mass-cdf":"table-cdf"},
        {"ledger_cumulative_peak_bytes",ledger->peak_total_bytes()},
        {"rss_cumulative_peak_kib",usage.ru_maxrss},
        {"fixed_semantic_transport",fixed_transport},
        {"sampling_semantic_transport",sampling_transport}};
      if(!shared_rank0 || rank==0) {
        row["values"]=encoded;row["contracted_query_ids"]=contracted_query_ids;
        if(has_connected)row["connected_values"]=connected_values;
      }else{
        row["values_file"]=owner_result_file;
        row["query_mapping_file"]=owner_result_file;
        row["result_owner_rank"]=0;
      }
      if(has_connected) {
        row["connected_value_convention"]="AB/N-(A/N)*(B/N); values remain raw AB";
        row["connected_value_count"]=connected_values.size();
        row["connected_value_fingerprint"]=std::to_string(connected_value_fingerprint);
      }
      numerical_progress->Flush();
      Write(out/("rank-"+std::to_string(rank)+"-"+std::to_string(repeat)+"-"+mode+".json"),row);
      variants.push_back(row);
      Need(state.state.state_generation()==generation,"read-only measurement changed generation");
      // Keep completion and cumulative stage evidence independently of the
      // potentially large result payload. Reuse the fingerprints already
      // computed above; no tensor scan or extra MPI coordination is needed.
      Write(out/("final-summary-rank-"+std::to_string(rank)+"-"+std::to_string(repeat)+"-"+mode+".json"),
          {{"schema","sam.measurement.final_summary.v1"},{"status","COMPLETE"},
           {"rank",rank},{"world_ranks",world},{"repeat",repeat},{"mode",mode},
           {"value_count",values.values.size()},{"value_fingerprint",std::to_string(value_fingerprint)},
           {"connected_value_count",connected_values.size()},
           {"connected_value_fingerprint",std::to_string(connected_value_fingerprint)},
           {"fixed_requested",queries.size()},{"fixed_completed",completed_query_count},
           {"graph_nodes",values.execution.graph_nodes},{"norm_source",bound_norm.source},
           {"sample_count",sample_count},{"sample_fingerprint",std::to_string(sample_fingerprint)},
           {"sampling_requested",shots},{"sampling_status",shots?"COMPLETE":"NOT_REQUESTED"},
           {"fixed_seconds",fixed_seconds},{"environment_seconds",env_seconds},{"sampling_seconds",sampling_seconds},
           {"fixed_numerical_begin",fixed_numerical_begin},{"fixed_numerical_end",fixed_numerical_end},
           {"numerical_cumulative",NumericalStatisticsJson(options.numerical_backend->statistics())},
           {"configured_library_threads",numerical_threads->applied_threads()},
           {"actual_blas_threads_status","NOT_VERIFIED"},{"memory_status","NOT_VERIFIED"}});
      if(rank==0)std::cout<<"Completed "<<repeat<<' '<<mode<<" fixed="<<fixed_seconds
          <<" environment="<<env_seconds<<" sampling="<<sampling_seconds<<std::endl;
      profile.LiveMilestone((std::to_string(repeat)+"_"+mode+"_complete").c_str(),0);
    }
  }
  if(rank==0){
    J result={{"schema","sam.saved_mps_benchmark.result.v1"},
      {"checkpoint",checkpoint.string()},{"request",request},{"geometry",geometry},
      {"checkpoint_format",native?"SAMNCP1":"SAMDPC2"},
      {"inspection_seconds",inspect_seconds},{"recovery_seconds",recover_seconds},
      {"index_build_seconds",index_build_seconds},{"index_created",index_created!=0},
      {"integrity_index",integrity_index?integrity_index->string():""},
      {"gauge_policy","general; no right-canonical shortcut assumed"},
      {"world_ranks",world},{"requested_threads",threads},{"variants",variants}};
    if(native){
      result["integrity"]="sha256-per-chunk";
      result["checkpoint_manifest_sha256"]=native_manifest_sha;
      result["read_strategy"]="native-target-intersecting-chunks";
      result["recovery_counters"]=nullptr;
      result["instrumentation_status"]="native recovery does not expose read counters";
    }else{
      result["checkpoint_header_sha256"]=state.header.checksums.header_sha256;
      result["checkpoint_payload_sha256"]=state.header.checksums.payload_sha256;
      result["read_strategy"]=read_stats.integrity_strategy;
      result["integrity_index_sha256"]=read_stats.integrity_index_sha256;
      result["indexed_document_sha256"]=read_stats.indexed_document_sha256;
    }
    Write(out/"result.json",result);
  }
  return 0;
}
int main(int argc,char** argv) {
  int provided=0;MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
  int rank=0,world=0;MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&world);
  int status=1;
  try {Need(provided>=MPI_THREAD_FUNNELED,"insufficient MPI thread level");status=Run(argc,argv,rank,world);}
  catch(const std::exception& error){std::cerr<<"measurement benchmark rank "<<rank<<": "<<error.what()<<std::endl;MPI_Abort(MPI_COMM_WORLD,1);}
  MPI_Finalize();return status;
}
