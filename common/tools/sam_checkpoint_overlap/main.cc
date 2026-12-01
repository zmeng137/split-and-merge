#include "distributed/distributed_checkpoint_v2.h"
#include "distributed/native_checkpoint_v1_recovery.h"
#include "distributed/physical_axis_recovery_placement.h"
#include "measurement/mps_overlap_result.h"
#include "platform/mpi_collective_transport.h"
#include "platform/mpi_distributed_checkpoint_io.h"
#include "platform/generic_mpi_runtime_profile.h"
#include "platform/mpi_mps_overlap.h"
#include "resource/resource_inventory.h"
#include "sam_lingsheng/thread_policy.h"
#include "tools/sam_measure_bench/numerical_progress.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <optional>
#include <stdexcept>
namespace d=sam::distributed;
namespace p=sam::platform;
namespace m=sam::measurement;
namespace fs=std::filesystem;
using J=nlohmann::ordered_json;
using S=std::size_t;
using C=sam::Complex;
void Need(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
void Mpi(int code){Need(code==MPI_SUCCESS,"overlap MPI operation failed");}
template<class F> void Phase(F action){
  std::exception_ptr error;try{action();}catch(...){error=std::current_exception();}
  int bad=error?1:0,any=0;Mpi(MPI_Allreduce(&bad,&any,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD));
  if(any){if(error)std::rethrow_exception(error);throw std::runtime_error("overlap preparation failed on peer");}
}
void Write(const fs::path& path,const J& value){
  Need(!fs::exists(path),"overlap output already exists");
  std::ofstream file(path);file<<value.dump(2)<<'\n';file.flush();Need(bool(file),"overlap result write failed");
}
bool Within(const fs::path& child,const fs::path& parent){
  auto at=child.begin();for(const auto& item:parent){if(at==child.end()||*at!=item)return false;++at;}return true;
}
J ComplexJson(C z){return {{"real",z.real()},{"imag",z.imag()}};}
std::string ManifestSha(const fs::path& path,S limit,const std::shared_ptr<sam::local::MemoryLedger>& ledger){
  Need(fs::is_regular_file(fs::symlink_status(path)),"native manifest must be regular");
  const auto count=fs::file_size(path);Need(count<=limit,"native metadata exceeds bound");
  auto lease=ledger->ReserveWorkspace(count);std::string bytes(S(count),'\0');
  std::ifstream in(path,std::ios::binary);in.read(bytes.data(),std::streamsize(bytes.size()));
  Need(in.gcount()==std::streamsize(bytes.size())&&in.peek()==std::char_traits<char>::eof(),"native manifest changed during read");
  return sam::Sha256Hex(sam::ComputeSha256(reinterpret_cast<const std::uint8_t*>(bytes.data()),bytes.size()));
}
d::ProcessGroupPlacement Placement(S world,S memory){
  std::vector<S> ranks(world);std::iota(ranks.begin(),ranks.end(),0);
  auto inventory=sam::resource::BuildResourceInventory("overlap.inventory",sam::resource::ResourceFactSource::kVersionedProfile,
      {{"logical",ranks,0,sam::local::CheckedMultiply({world,memory})}});
  std::vector<sam::resource::ExclusiveRankAllocationInput> allocations;
  for(S r=0;r<world;++r)allocations.push_back({r,"logical",r,{r},0,memory});
  auto quota=sam::resource::BuildExclusiveRankQuota(inventory,"overlap.quota",std::move(allocations));
  return d::BuildProcessGroupPlacement(inventory,quota,{"overlap.world",ranks});
}
d::RecoveredDistributedCheckpointV2 Recover(const fs::path& path,const std::optional<fs::path>& index,
    const d::ProcessGroupPlacement& placement,d::CollectiveTransport& transport,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger,S memory,S world,J& identity){
  // Use the same admitted metadata fraction at every scale, without a fixed
  // native-manifest ceiling tied to an earlier production checkpoint size.
  const bool native=fs::is_directory(path);const S limit=memory/64;
  d::CanonicalDistributedCheckpointV2Header header;std::string manifest;
  std::unique_ptr<d::DistributedCheckpointIo> io;
  Phase([&]{Need(!native||!index,"native checkpoint cannot have legacy index");
    if(index)Need(fs::is_regular_file(*index),"integrity index must already exist (read-only)");
    if(native){header=d::InspectNativeCheckpointV1(path,limit).header;manifest=ManifestSha(path/"manifest.json",limit,ledger);}
  });
  if(!native){io=p::BuildMpiDistributedCheckpointIo(MPI_COMM_WORLD,placement,path,16U<<20);
    header=d::InspectPublishedDistributedCheckpointV2(*io,transport,ledger,
        d::CheckpointV2MaximumIndexBytesForMetadataBudget(memory)).header;
  }
  std::optional<d::RecoveryPlacementPlan> recovery;
  Phase([&]{recovery.emplace(d::BuildPhysicalAxisRecoveryPlacement(header,world,placement.process_group_id(),memory,1U<<20));});
  d::CheckpointRecoveryReadStatistics stats;
  auto result=native?d::RecoverNativeCheckpointV1(path,*recovery,transport,ledger,limit):
      d::RecoverDistributedCheckpointV2(*io,*recovery,transport,ledger,nullptr,&stats,std::nullopt,index);
  Phase([&]{
    if(native)Need(ManifestSha(path/"manifest.json",limit,ledger)==manifest,"native manifest changed during recovery");
    else Need(result.header.checksums.header_sha256==header.checksums.header_sha256&&
        result.header.checksums.payload_sha256==header.checksums.payload_sha256,"legacy checkpoint changed during recovery");
    J geometry=J::array();for(const auto& block:header.logical_blocks)
      geometry.push_back({{"id",block.block_id},{"sites",block.physical_site_ids},{"extents",block.extents}});
    identity={{"checkpoint",path.string()},{"format",native?"SAMNCP1":"SAMDPC2"},{"payload_verified",true},
        {"source_circuit_fingerprint",header.identity.source_circuit_fingerprint},
        {"circuit_fingerprint",header.identity.circuit_fingerprint},
        {"completed_layers",header.identity.completed_layer_count},{"state_generation",result.state.state_generation()},
        {"geometry",geometry},{"integrity_index",index?index->string():""}};
    if(native){identity["manifest_sha256"]=manifest;identity["integrity"]="sha256-per-chunk";}
    else {identity["header_sha256"]=sam::Sha256Hex(header.checksums.header_sha256);
      identity["payload_sha256"]=sam::Sha256Hex(header.checksums.payload_sha256);
      identity["integrity_index_sha256"]=stats.integrity_index_sha256;
      identity["read_strategy"]=stats.integrity_strategy;
      identity["owned_chunk_read_bytes"]=stats.owned_chunk_read_bytes;
      identity["verifier_read_bytes"]=stats.verifier_read_bytes;
    }
  });return result;
}
int Run(int argc,char** argv,int rank,int world){
  Need(argc>=6&&argc<=8,"usage: overlap LEFT RIGHT OUTPUT_DIRECTORY MEMORY_BYTES_PER_RANK THREADS [LEFT_INDEX|-] [RIGHT_INDEX|-]");
  fs::path left,right,out;std::optional<fs::path> left_index,right_index;S memory=0,threads=0;
  Phase([&]{left=fs::canonical(argv[1]);right=fs::canonical(argv[2]);out=fs::weakly_canonical(fs::absolute(argv[3]));
    Need(!Within(out,left)&&!Within(out,right),"output must not be inside a source checkpoint");
    for(int field=4;field<=5;++field){const std::string value=argv[field];
      Need(!value.empty()&&value.find_first_not_of("0123456789")==std::string::npos,"memory/threads must be positive decimal integers");}
    memory=std::stoull(argv[4]);threads=std::stoull(argv[5]);Need(memory>0&&threads>0,"invalid memory/threads");
    if(argc>6&&std::string(argv[6])!="-")left_index=fs::canonical(argv[6]);
    if(argc>7&&std::string(argv[7])!="-")right_index=fs::canonical(argv[7]);
    if(rank==0)Need(fs::create_directory(out),"output directory exists or cannot be created");
  });
  const auto placement=Placement(S(world),memory);
  const auto runtime=p::DiscoverGenericMpiRuntimeProfile(MPI_COMM_WORLD,placement,{memory,threads,"sam.overlap","sam.overlap.v1"});
  Need(runtime.thread_budget().local_affinity_disjoint&&runtime.worker_limit()==threads,"overlap threads exceed actual disjoint CPU reservation");
  auto ledger=sam::local::MemoryLedger::Create({memory,memory,memory});
  auto transport=p::BuildMpiCollectiveTransport(MPI_COMM_WORLD,placement,16U<<20);
  const double started=MPI_Wtime();J left_identity,right_identity;
  if(rank==0)std::cout<<"Recovering left checkpoint: "<<left<<std::endl;
  auto a=Recover(left,left_index,placement,*transport,ledger,memory,S(world),left_identity);
  Phase([&]{Write(out/("recovery-left-rank-"+std::to_string(rank)+".json"),left_identity);});
  if(rank==0)std::cout<<"Recovering right checkpoint: "<<right<<std::endl;
  auto b=Recover(right,right_index,placement,*transport,ledger,memory,S(world),right_identity);
  Phase([&]{Write(out/("recovery-right-rank-"+std::to_string(rank)+".json"),right_identity);});
  std::unique_ptr<sam::lingsheng::ScopedThreadPolicy> policy;
  Phase([&]{
#if defined(SAM_LOCAL_MATH_BACKEND_KML) && SAM_LOCAL_MATH_BACKEND_KML == 1
    constexpr auto api=sam::lingsheng::BlasThreadApi::kKml;
#else
    constexpr auto api=sam::lingsheng::BlasThreadApi::kOpenBlas;
#endif
    policy=sam::lingsheng::ApplyThreadPolicy(api,threads);
  });
  J contractions=J::array();
  const auto contract=[&](const char* name,const d::DistributedBlockMps& bra,const d::DistributedBlockMps& ket){
    std::unique_ptr<NumericalProgressWriter> progress;
    Phase([&]{progress=std::make_unique<NumericalProgressWriter>((out/(std::string(name)+"-rank-"+std::to_string(rank)+".log")).string(),S(rank));});
    if(rank==0)std::cout<<"Contracting "<<name<<std::endl;
    const double begin=MPI_Wtime();m::TransferBackendStatistics stats;
    const C z=p::ContractMpiMpsOverlap(MPI_COMM_WORLD,bra,ket,ledger,threads,[&](const m::TransferProgress& event){
      progress->Record(event,MPI_Wtime()-started);stats=event.totals;
    });
    const J row={{"stage",name},{"value",ComplexJson(z)},{"seconds",MPI_Wtime()-begin},{"numerical",NumericalStatisticsJson(stats)}};
    Phase([&]{Write(out/(std::string(name)+"-rank-"+std::to_string(rank)+".json"),row);contractions.push_back(row);});
    return z;
  };
  const C raw=contract("raw_overlap",a.state,b.state),aa=contract("norm2_left",a.state,a.state),bb=contract("norm2_right",b.state,b.state);
  const auto evaluated=m::EvaluateMpsOverlap(raw,aa,bb);
  Phase([&]{if(rank==0){
    J result={{"schema","sam.checkpoint_overlap.v1"},{"left_checkpoint",left.string()},{"right_checkpoint",right.string()},
      {"left_identity",left_identity},{"right_identity",right_identity},
      {"raw_overlap",ComplexJson(raw)},{"norm2_left",ComplexJson(aa)},{"norm2_right",ComplexJson(bb)},
      {"normalized_overlap",evaluated.normalized_overlap?ComplexJson(*evaluated.normalized_overlap):J(nullptr)},
      {"normalized_magnitude",evaluated.normalized_magnitude?J(*evaluated.normalized_magnitude):J(nullptr)},
      {"error",evaluated.error?J(*evaluated.error):J(nullptr)},
      {"error_definition","1-abs(raw_overlap/sqrt(norm2_left.real)/sqrt(norm2_right.real))"},
      {"threshold",evaluated.threshold},{"overshoot_tolerance",evaluated.overshoot_tolerance},
      {"norm_imag_relative_tolerance",evaluated.norm_imag_relative_tolerance},
      {"roundoff_policy","raw negative error retained; abs(normalized)-1 > overshoot_tolerance is INVALID_OVERSHOOT and fails"},
      {"numerical_status",evaluated.numerical_status},{"pass",evaluated.pass},
      {"norm_source","two explicit distributed contractions"},{"kernel","ScaLAPACK PZGEMM"},
      {"memory_status","NOT_VERIFIED"},{"world_ranks",world},{"threads_per_rank",threads},
      {"memory_limit_per_rank",memory},{"seconds_rank0",MPI_Wtime()-started},{"contractions_rank0",contractions}};
    Write(out/"result.json",result);std::cout<<"overlap "<<(evaluated.pass?"PASS":"FAIL")<<" status="<<evaluated.numerical_status<<std::endl;
  }});return evaluated.pass?0:2;
}
int main(int argc,char** argv){
  int level=0;MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&level);int rank=0,world=0;
  MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&world);int result=1;
  try{Need(level>=MPI_THREAD_FUNNELED,"MPI_THREAD_FUNNELED unavailable");result=Run(argc,argv,rank,world);}
  catch(const std::exception& e){std::cerr<<"checkpoint overlap rank "<<rank<<": "<<e.what()<<std::endl;MPI_Abort(MPI_COMM_WORLD,1);}
  MPI_Finalize();return result;
}
