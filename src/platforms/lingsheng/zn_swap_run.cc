#include "platforms/lingsheng/zn_swap_run.h"
#include "platforms/lingsheng/thread_policy.h"
#include "platforms/lingsheng/validation/collective_prepare.h"
#include "platforms/lingsheng/validation/string_agreement.h"
#include "io/sam_collective_file_io.h"
#include "app/sam_product_mpi_main.h"
#include "core/sha256.h"
#include "core/strict_json.h"
#include "symmetry/distributed/scalapack_zn_swap_runtime.h"
#include "symmetry/distributed/scalapack_zn_state_io.h"
#include "core/local_errors.h"
#include "symmetry/zn_matched_resume.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#elif defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#endif

namespace sam::lingsheng {
namespace {
using S=std::size_t;
using U=std::uint64_t;
using Json=torus::Json;
namespace fs=std::filesystem;
using validation::CollectivePrepare;
constexpr S kMaxConfigBytes=64U<<10;
constexpr S kMaxProgramBytes=16U<<20;
constexpr S kBootstrapBudget=16U<<20;
void Require(bool value,const char* why){if(!value)throw local::LocalInputError(why);}
S Add(S a,S b){return local::CheckedAdd({a,b});}
S Mul(S a,S b){return local::CheckedMultiply({a,b});}
void Mpi(int code){if(code!=MPI_SUCCESS)throw local::InternalFault("Zn research CLI MPI failed");}
std::string HashText(const std::string& text){
  return Sha256Hex(ComputeSha256(reinterpret_cast<const std::uint8_t*>(text.data()),text.size()));
}
std::string FileHash(const fs::path& path){return Sha256Hex(ComputeFileSha256(path));}
std::string LongDouble(long double value){
  Require(std::isfinite(value),"Zn output long-double value nonfinite");
  std::ostringstream out;out<<std::setprecision(std::numeric_limits<long double>::max_digits10)<<value;return out.str();
}
std::string RankName(S rank){std::ostringstream out;out<<"rank-"<<std::setw(6)<<std::setfill('0')<<rank;return out.str();}
S Unsigned(const Json& value,const char* why){
  Require(value.is_number_integer(),why);U n=0;
  if(value.is_number_unsigned())n=value.get<U>();
  else{const auto signed_value=value.get<std::int64_t>();Require(signed_value>=0,why);n=static_cast<U>(signed_value);}
  Require(n<=std::numeric_limits<S>::max(),why);return static_cast<S>(n);
}
S Count(const Json& doc,const char* key,S fallback=0,bool required=true){
  if(!doc.contains(key)){Require(!required,"Zn run config is missing a required integer");return fallback;}
  return Unsigned(doc.at(key),"Zn run config integer is negative or outside size_t");
}
fs::path Path(const Json& doc,const char* key){
  const auto text=doc.at(key).get<std::string>();Require(!text.empty()&&text.size()<=4096,"Zn run path empty or too long");
  fs::path p(text);Require(p.is_absolute()&&p==p.lexically_normal(),"Zn run paths must be absolute and normalized");return p;
}
struct Configuration {
  fs::path program_path,output_root;
  std::string program_sha256,source_commit,source_sha256;
  std::array<S,2> grid{};std::vector<S> rank_order;
  S tile=0,threads=0,tensor_bytes=0,workspace_bytes=0,total_bytes=0;
  S factor_workspace=0,frame=0,input_metadata_bytes=0,callback_bytes=0;
  S safety_bytes=0,export_metadata_bytes=0,export_buffer_bytes=0,combined_ceiling=0;
  bool reflection=false;double partner_rtol=1e-10,partner_atol=1e-14;
  platform::NativeZnMomentOptions measurement;
  std::optional<benchmark::ZnMatchedResumeRequest> resume;
  std::optional<fs::path> checkpoint_root;
  bool checkpoint_async_io=true;
  S checkpoint_keep_last=1;
  BlasThreadApi thread_api=BlasThreadApi::kKml;
};
Configuration Decode(const std::string& bytes,S world){
  ParseStrictJson(bytes);const auto doc=Json::parse(bytes);
  Require(doc.is_object()&&doc.at("schema")=="sam.zn_swap_run.v1","Zn run config schema differs");
  constexpr std::array<const char*,31> keys{"schema","program_path","program_sha256","output_root","grid","rank_order",
    "tile","threads","tensor_budget_bytes","workspace_budget_bytes","total_budget_bytes","factor_workspace_limit_bytes",
    "frame_elements","reflection_partners","source_commit","source_sha256","input_metadata_budget_bytes","callback_budget_bytes",
    "provider_safety_bytes","export_metadata_budget_bytes","export_io_buffer_bytes","partner_rtol","partner_atol",
    "measurement_workspace_limit_bytes","measurement_max_workers","measurement_max_team_ranks","measurement_reuse_environment",
    "measurement_parallel_route_mapping","resume","checkpoint","thread_api"};
  for(auto it=doc.begin();it!=doc.end();++it)
    Require(std::find(keys.begin(),keys.end(),it.key())!=keys.end(),"Zn run config has an unknown key");
  Configuration c;c.program_path=Path(doc,"program_path");c.output_root=Path(doc,"output_root");
  c.program_sha256=Sha256Hex(ParseSha256Hex(doc.at("program_sha256").get<std::string>()));
  c.source_sha256=Sha256Hex(ParseSha256Hex(doc.at("source_sha256").get<std::string>()));
  c.source_commit=doc.at("source_commit").get<std::string>();Require(!c.source_commit.empty()&&c.source_commit.size()<=128,"declared source commit invalid");
  Require(doc.at("grid").is_array()&&doc.at("grid").size()==2,"Zn grid needs two dimensions");
  for(S i=0;i<2;++i)c.grid[i]=Unsigned(doc.at("grid")[i],"Zn grid dimension invalid");
  Require(c.grid[0]&&c.grid[1]&&Mul(c.grid[0],c.grid[1])==world,"Zn grid differs from actual MPI world");
  Require(doc.at("rank_order").is_array()&&doc.at("rank_order").size()==world,"Zn rank order length differs from MPI world");
  c.rank_order.resize(world);std::vector<bool> seen(world,false);
  for(S i=0;i<world;++i){const S rank=Unsigned(doc.at("rank_order")[i],"Zn rank order entry invalid");
    Require(rank<world&&!seen[rank],"Zn rank order is not a permutation");seen[rank]=true;c.rank_order[i]=rank;}
  c.tile=Count(doc,"tile");c.threads=Count(doc,"threads");c.tensor_bytes=Count(doc,"tensor_budget_bytes");
  c.workspace_bytes=Count(doc,"workspace_budget_bytes");c.total_bytes=Count(doc,"total_budget_bytes");
  c.factor_workspace=Count(doc,"factor_workspace_limit_bytes");c.frame=Count(doc,"frame_elements");
  c.input_metadata_bytes=Count(doc,"input_metadata_budget_bytes",S{2}<<30,false);
  c.callback_bytes=Count(doc,"callback_budget_bytes",64U<<20,false);
  c.safety_bytes=Count(doc,"provider_safety_bytes",1U<<20,false);
  if(doc.contains("checkpoint")){
    const auto& entry=doc.at("checkpoint");
    Require(entry.is_object()&&entry.size()==(entry.contains("keep_last")?4U:3U)&&
            Count(entry,"every_steps")==1&&entry.at("async_io").is_boolean(),
            "Zn checkpoint configuration requires every_steps=1 and a boolean async_io");
    c.checkpoint_root=Path(entry,"root");
    c.checkpoint_async_io=entry.at("async_io").get<bool>();
    c.checkpoint_keep_last=Count(entry,"keep_last",1,false);
    Require(c.checkpoint_keep_last>0,"Zn checkpoint keep_last must be positive");
  }
  const S metadata_default=Add(16U<<20,c.checkpoint_root?Mul(world,4096):0);
  c.export_metadata_bytes=Count(doc,"export_metadata_budget_bytes",metadata_default,false);
  c.export_buffer_bytes=Count(doc,"export_io_buffer_bytes",1U<<20,false);
  c.measurement.streamed_limit_bytes=Count(doc,"measurement_workspace_limit_bytes",std::numeric_limits<S>::max(),false);
  c.measurement.max_workers=Count(doc,"measurement_max_workers",0,false);
  c.measurement.max_team_ranks=Count(doc,"measurement_max_team_ranks",1,true);
  if(doc.contains("measurement_reuse_environment"))
    c.measurement.reuse_environment=doc.at("measurement_reuse_environment").get<bool>();
  if(doc.contains("measurement_parallel_route_mapping"))
    c.measurement.parallel_route_mapping=doc.at("measurement_parallel_route_mapping").get<bool>();
  c.reflection=doc.at("reflection_partners").get<bool>();
  if(doc.contains("thread_api")){
    const auto api=doc.at("thread_api").get<std::string>();
    Require(api=="kml"||api=="openblas","Zn thread_api must be kml or openblas");
    c.thread_api=api=="kml"?BlasThreadApi::kKml:BlasThreadApi::kOpenBlas;
  }
  if(doc.contains("partner_rtol"))c.partner_rtol=doc.at("partner_rtol").get<double>();
  if(doc.contains("partner_atol"))c.partner_atol=doc.at("partner_atol").get<double>();
  Require(c.tile&&c.tile<=INT_MAX&&c.threads&&c.threads<=INT_MAX&&c.frame,"Zn tile/thread/frame invalid");
  for(S bytes_limit:{c.tensor_bytes,c.workspace_bytes,c.total_bytes,c.factor_workspace,c.input_metadata_bytes,c.callback_bytes,c.export_metadata_bytes,c.export_buffer_bytes})
    Require(bytes_limit&&bytes_limit<std::numeric_limits<S>::max(),"Zn run requires finite positive memory limits");
  Require(c.factor_workspace<=c.workspace_bytes&&c.tensor_bytes<=c.total_bytes&&c.workspace_bytes<=c.total_bytes,
          "Zn numerical memory limits inconsistent");
  Require(Add(Mul(world,4096),1U<<20)<=c.callback_bytes,
          "Zn callback envelope cannot hold all rank completion receipts");
  Require(std::isfinite(c.partner_rtol)&&c.partner_rtol>=0&&std::isfinite(c.partner_atol)&&c.partner_atol>=0,"Zn reflection partner tolerances invalid");
  if(doc.contains("resume")){
    const auto& entry=doc.at("resume");
    Require(entry.is_object()&&entry.size()==(entry.contains("io_frame_elements")?5:4),
            "Zn resume configuration has unexpected fields");
    c.resume.emplace();
    auto& resume=*c.resume;
    resume.state_root=Path(entry,"state_root");resume.program_path=Path(entry,"program_path");
    resume.manifest_sha256=Sha256Hex(ParseSha256Hex(entry.at("manifest_sha256").get<std::string>()));
    resume.metadata_budget_bytes=Count(entry,"metadata_budget_bytes");
    resume.io_frame_elements=Count(entry,"io_frame_elements",
        std::min(c.frame,benchmark::ZnResumeMaxFrameElements(world)),false);
    Require(resume.metadata_budget_bytes&&resume.metadata_budget_bytes<=c.workspace_bytes&&resume.io_frame_elements,
            "Zn resume input budget or frame invalid");
  }
  c.combined_ceiling=local::CheckedAdd({c.total_bytes,c.input_metadata_bytes,c.callback_bytes,kBootstrapBudget});
  return c;
}

// Every publication uses O_EXCL. Failed partial files remain in the fresh run
// directory as evidence; no rename/truncate/retry path can replace old results.
class ExclusiveFile {
 public:
  ExclusiveFile()=default;
  ExclusiveFile(const ExclusiveFile&)=delete;
  ExclusiveFile& operator=(const ExclusiveFile&)=delete;
  ~ExclusiveFile(){if(fd_>=0)CloseRaw();}
  void Open(const fs::path& path){
    Require(fd_<0,"Zn output file already open");
#if defined(__linux__)
    fd_=::open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);
#elif defined(_WIN32)
    fd_=::_wopen(path.c_str(),_O_WRONLY|_O_CREAT|_O_EXCL|_O_BINARY,_S_IREAD|_S_IWRITE);
#else
#error "Zn research CLI requires exclusive file creation support"
#endif
    if(fd_<0)throw std::system_error(errno,std::generic_category(),"Zn exclusive output open failed");
  }
  void Write(const std::string& bytes){
    Require(fd_>=0,"Zn output file is not open");S offset=0;
    while(offset<bytes.size()){
      const S count=std::min<S>(bytes.size()-offset,INT_MAX);
#if defined(__linux__)
      const auto written=::write(fd_,bytes.data()+offset,count);
#else
      const auto written=::_write(fd_,bytes.data()+offset,static_cast<unsigned int>(count));
#endif
      if(written<0&&errno==EINTR)continue;
      if(written<=0)throw std::system_error(errno,std::generic_category(),"Zn output write failed");
      offset+=static_cast<S>(written);
    }
  }
  void Close(){
    if(fd_<0)return;
#if defined(__linux__)
    const int status=::fsync(fd_);
#else
    const int status=::_commit(fd_);
#endif
    const int saved=errno,closed=CloseRaw();
    if(status)throw std::system_error(saved,std::generic_category(),"Zn output sync failed");
    if(closed)throw std::system_error(errno,std::generic_category(),"Zn output close failed");
  }
 private:
  int CloseRaw()noexcept{const int fd=fd_;fd_=-1;
#if defined(__linux__)
    return ::close(fd);
#else
    return ::_close(fd);
#endif
  }
  int fd_=-1;
};
void WriteExclusive(const fs::path& path,const std::string& bytes){ExclusiveFile out;out.Open(path);out.Write(bytes);out.Close();}
void WriteJson(const fs::path& path,const Json& doc,S budget){
  const auto bytes=doc.dump(2)+"\n";Require(bytes.size()<=budget/2,"Zn output JSON exceeds serialization envelope");WriteExclusive(path,bytes);
}
void LogJson(ExclusiveFile& output,const Json& doc,S budget){
  const auto bytes=doc.dump()+"\n";Require(bytes.size()<=budget/2,"Zn log JSON exceeds serialization envelope");output.Write(bytes);
}
Json Budgets(const Configuration& c){
  return {{"per_rank",true},{"numeric_tensor_bytes",c.tensor_bytes},{"numeric_workspace_bytes",c.workspace_bytes},
    {"numeric_total_bytes",c.total_bytes},{"input_metadata_budget_bytes",c.input_metadata_bytes},
    {"callback_budget_bytes",c.callback_bytes},{"bootstrap_budget_bytes",kBootstrapBudget},
    {"combined_configured_ceiling_bytes",c.combined_ceiling},{"export_metadata_budget_bytes",c.export_metadata_bytes},
    {"export_io_buffer_bytes",c.export_buffer_bytes},{"export_budget_scope","charged_inside_numeric_ledger_not_added_twice"},
    {"provider_safety_bytes",c.safety_bytes},{"opaque_mpi_blas_memory","excluded_requires_external_node_safety_reserve"}};
}
Json MomentJson(S step,const platform::NativeZnMoments& m,long double retained){
  return {{"schema","sam.zn_moments.v1"},{"step",step},{"norm2",m.norm2},{"mz",m.mz},{"mz2",m.mz2},
    {"imaginary_relative_residual",m.imaginary_relative_residual},{"log_retained_weight_product",LongDouble(retained)},
    {"retention_semantics","diagnostic_not_fidelity"}};
}
Json MeasurementPolicyJson(const platform::NativeZnMomentOptions& options){
  const S limit=options.streamed_limit_bytes;
  const bool automatic=limit==std::numeric_limits<S>::max();
  return {{"streamed_workspace_policy",automatic?"automatic_ledger_headroom":limit?"explicit_ceiling":"disabled"},
    {"streamed_workspace_limit_bytes",automatic?Json(nullptr):Json(limit)},
    {"compact_workspace_limit_bytes",options.compact_limit_bytes},
    {"max_team_ranks",options.max_team_ranks},{"max_workers",options.max_workers},{"workers_policy",options.max_workers?"bounded_by_cap":"automatic"},
    {"reuse_environment",options.reuse_environment},{"parallel_route_mapping",options.parallel_route_mapping}};
}
const char* MeasurementPath(platform::NativeZnMomentPath path){
  switch(path){
    case platform::NativeZnMomentPath::kCompact:return "compact";
    case platform::NativeZnMomentPath::kStreamed:return "streamed";
    case platform::NativeZnMomentPath::kDistributed:return "distributed";
  }
  throw local::InternalFault("Zn measurement profile has an unknown path");
}
Json NativeMeasurementGemmJson(const platform::NativeGemmStatistics& g){
  if(!g.calls&&!g.preparations)return nullptr;
  return {{"calls",g.calls},{"batches",g.batches},{"preparations",g.preparations},
    {"protocol_collectives",g.protocol_collectives},{"finite_collectives",g.finite_collectives},
    {"preparation_seconds",g.preparation_seconds},{"protocol_seconds",g.protocol_seconds},
    {"local_finite_scan_seconds",g.finite_seconds},{"library_seconds_including_internal_mpi",g.library_seconds},
    {"library_internal_mpi_seconds",nullptr},
    {"last_prepared_grid",{g.grid_rows,g.grid_columns}},
    {"last_prepared_tiles",{g.left_tile,g.right_tile,g.output_tile}},
    {"last_prepared_batch_first_m_n_k",{g.first_m,g.first_n,g.first_k}},
    {"last_prepared_batch_last_m_n_k",{g.last_m,g.last_n,g.last_k}},
    {"last_prepared_operations",{std::string(1,g.left_operation),std::string(1,g.right_operation)}}};
}
Json MeasurementEnvironmentRouteJson(const platform::NativeTensorStatistics& r){
  if(!r.route_detail_available)return nullptr;
  Json result={{"total_seconds",r.redistribution_seconds},{"mapping_seconds",r.redistribution_mapping_seconds},
    {"packing_seconds",r.redistribution_packing_seconds},{"communication_seconds",r.redistribution_communication_seconds},
    {"passes",r.redistribution_passes},{"frames",r.redistribution_frames},{"remote_sent_values",r.remote_sent_values},
    {"remote_received_values",r.remote_received_values},{"wire_sent_bytes",r.redistribution_wire_sent_bytes},
    {"wire_received_bytes",r.redistribution_wire_received_bytes},{"owner_exchange",nullptr}};
  if(r.owner_exchange_detail_available)
    result["owner_exchange"]={{"counts_calls",r.redistribution_counts_exchange_calls},
      {"payload_calls",r.redistribution_payload_exchange_calls},{"agreement_calls",r.redistribution_agreement_calls},
      {"counts_exchange_seconds",r.redistribution_counts_exchange_seconds},
      {"payload_exchange_seconds",r.redistribution_payload_exchange_seconds},
      {"agreement_seconds",r.redistribution_agreement_seconds}};
  return result;
}
Json MeasurementStatisticsJson(const platform::NativeZnMomentStatistics& s,bool complete){
  const bool streamed=s.path==platform::NativeZnMomentPath::kStreamed;
  const bool local_path=s.path!=platform::NativeZnMomentPath::kDistributed;
  const bool environment_transport=s.environment_route_passes||s.environment_transfer_seconds>0;
  const auto seconds=[](bool measured,double value){return measured?Json(value):Json(nullptr);};
  Json route=nullptr,work=nullptr;
  if(streamed){
    route={{"total_seconds",s.route_seconds},{"pack_and_map_seconds",s.route_pack_seconds},
      {"parallel_route_mapping",s.parallel_route_mapping},{"mapping_seconds",s.route_mapping_seconds},
      {"send_pack_seconds",s.route_send_pack_seconds},{"receive_apply_seconds",s.route_receive_apply_seconds},
      {"communication_seconds",s.route_communication_seconds},{"counts_calls",s.route_counts_calls},
      {"payload_calls",s.route_payload_calls},{"agreement_calls",s.route_agreement_calls},
      {"wire_sent_bytes",s.route_wire_sent_bytes},{"wire_received_bytes",s.route_wire_received_bytes}};
    if(s.estimated_mean_work>0)work={{"rank_local",s.member_gemm_work},{"maximum",s.estimated_max_work},
      {"mean",s.estimated_mean_work},{"worst_batch_max_over_mean",s.worst_batch_max_over_mean}};
  }
  return {{"path",MeasurementPath(s.path)},{"complete",complete},{"physical_terms",s.physical_terms},
    {"left_canonical_prefix",s.left_canonical_prefix},{"canonical_prefix_requested",s.canonical_prefix_requested},
    {"canonical_prefix_used",s.canonical_prefix_used},
    {"batches",s.batches},{"last_batch_terms",s.last_batch_terms},
    {"world_ranks",s.world_ranks},{"worker_ranks",s.worker_ranks},{"active_worker",s.active_worker},
    {"worker_groups",local_path?Json(s.worker_groups):Json(nullptr)},{"team_width",local_path?Json(s.team_width):Json(nullptr)},{"actual_compute_ranks",s.actual_compute_ranks},
    {"world_panel_deliveries",s.world_panel_deliveries},{"local_distribution_calls",s.local_distribution_calls},
    {"local_distribution_bytes",s.local_distribution_bytes},{"local_distribution_seconds",s.local_distribution_seconds},
    {"stripe_reduction_bytes",s.stripe_reduction_bytes},{"stripe_reduction_seconds",s.stripe_reduction_seconds},
    {"cache_assembly_bytes",s.cache_assembly_bytes},{"cache_assembly_seconds",s.cache_assembly_seconds},
    {"cache_handoffs",s.cache_handoffs},{"cache_handoff_seconds",s.cache_handoff_seconds},
    {"cache_materializations",s.cache_materializations},{"team_map_changes",s.team_map_changes},
    {"stream_budget_cap_bytes",s.budget_cap_bytes},{"admitted_workspace_bytes",s.admitted_workspace_bytes},
    {"fixed_workspace_bytes",s.fixed_workspace_bytes},{"cached_environment_bytes",s.cached_environment_bytes},
    {"environment_reused",s.environment_reused},{"streamed_decline_reason",s.streamed_decline_reason},
    {"member_gemm_calls",s.member_gemm_calls},{"all_workers_local_gemm_calls",s.local_gemm_calls},
    {"collective_distributed_gemm_calls",s.distributed_gemm_calls},{"shape_based_gemm_work_estimate",std::move(work)},
    {"team_setup_seconds",seconds(streamed||s.team_setup_seconds>0,s.team_setup_seconds)},
    {"scheduling_seconds",seconds(streamed,s.scheduling_seconds)},
    {"packing_seconds",seconds(local_path,s.pack_seconds)},{"local_gemm_seconds",seconds(local_path,s.local_gemm_seconds)},
    {"reduction_seconds",seconds(local_path,s.reduction_seconds)},{"reduction_payload_bytes",s.reduction_payload_bytes},
    {"environment_reductions",s.environment_reductions},{"result_reductions",s.result_reductions},
    {"physical_tensor_route",std::move(route)},{"environment_route_passes",s.environment_route_passes},
    {"environment_transfer_seconds",seconds(environment_transport,s.environment_transfer_seconds)},
    {"environment_route",MeasurementEnvironmentRouteJson(s.environment_route)},
    {"native_gemm",NativeMeasurementGemmJson(s.distributed_gemm)},{"total_seconds",seconds(complete,s.total_seconds)}};
}
Json MeasurementStageJson(const platform::NativeZnSwapMeasurementStage& event,S rank,
    const std::array<S,2>& grid,S tile,S requested_threads,U applied_threads){
  const auto& p=event.progress;
  const auto& layout=event.layout;
  const auto unix_ms=std::chrono::duration_cast<std::chrono::milliseconds>(
    std::chrono::system_clock::now().time_since_epoch()).count();
  return {{"schema","sam.zn_measurement_profile.v1"},{"rank",rank},{"operation",event.operation},{"step",event.step},
    {"site_index",event.site_index},{"mps_sites",event.mps_sites},{"columns",event.columns},
    {"left_charge_dimensions",layout.left().multiplicities()},{"physical_charge_dimensions",layout.physical().multiplicities()},
    {"right_charge_dimensions",layout.right().multiplicities()},{"nonempty_tensor_blocks",layout.blocks().size()},
    {"stored_tensor_elements",layout.elements()},{"grid",grid},{"tile",tile},
    {"requested_threads",requested_threads},{"actual_applied_threads",applied_threads},
    {"stage",p.stage},{"unix_time_ms",unix_ms},{"completed_terms",p.completed_terms},{"total_terms",p.total_terms},
    {"elapsed_seconds",p.elapsed_seconds},
    {"statistics",p.statistics?MeasurementStatisticsJson(*p.statistics,std::string_view(p.stage)=="end"):Json(nullptr)}};
}
Json CenterStatistics(const platform::NativeZnSwapOperationRecord& r){
  const auto& s=r.center_statistics;
  const auto route=[](const platform::NativeTensorStatistics& t)->Json{
    return {{"passes",t.redistribution_passes},{"frames",t.redistribution_frames},
      {"sent_values",t.remote_sent_values},{"received_values",t.remote_received_values},
      {"wire_sent_bytes",t.redistribution_wire_sent_bytes},{"wire_received_bytes",t.redistribution_wire_received_bytes}};
  };
  return {{"scope","rank_local"},{"library_internal_communication","unobserved"},
    {"hops",r.center_hops},{"parallel_hops",r.center_parallel_hops},
    {"grouped_statistics_available",s.groups!=0},{"counter_overflow",r.center_counter_overflow},
    {"max_groups",s.groups},{"max_local_group_ranks",s.local_group_ranks},{"waves",s.waves},
    {"session_builds",s.session_builds},{"session_hits",s.session_hits},
    {"ledger_peak_total_bytes",s.ledger_peak_total_bytes},{"planning_seconds",s.planning_seconds},
    {"session_seconds",s.session_seconds},{"output_allocation_seconds",s.output_allocation_seconds},
    {"input_route_seconds",s.input_route_seconds},{"factor_seconds",s.factor_seconds},
    {"absorb_seconds",s.absorb_seconds},{"output_route_seconds",s.output_route_seconds},
    {"validation_seconds",s.validation_seconds},{"total_seconds",s.total_seconds},
    {"input_route",route(s.input_route)},{"output_route",route(s.output_route)}};
}
Json ColumnStatistics(const platform::NativeZnColumnStatistics& c){
  const auto& t=c.route;
  return {{"available",t.route_detail_available},{"scope","rank_local; route details nested in route_seconds; library_internal_MPI_unobserved"},
    {"sector_streamed_merge",c.sector_streamed_merge},
    {"merge_seconds",c.merge_seconds},{"allocation_seconds",c.allocation_seconds},
    {"route_prepare_seconds",c.route_prepare_seconds},{"route_validation_seconds",c.route_validation_seconds},
    {"route_seconds",t.redistribution_seconds},{"setup_seconds",t.redistribution_setup_seconds},
    {"mapping_seconds",t.redistribution_mapping_seconds},{"packing_seconds",t.redistribution_packing_seconds},
    {"send_pack_seconds",t.redistribution_send_pack_seconds},{"receive_apply_seconds",t.redistribution_receive_apply_seconds},
    {"agreement_seconds",t.redistribution_agreement_seconds},{"count_exchange_seconds",t.redistribution_counts_exchange_seconds},
    {"payload_exchange_seconds",t.redistribution_payload_exchange_seconds},{"agreement_calls",t.redistribution_agreement_calls},
    {"count_calls",t.redistribution_counts_exchange_calls},{"payload_calls",t.redistribution_payload_exchange_calls},
    {"passes",t.redistribution_passes},{"frames",t.redistribution_frames},
    {"wire_sent_bytes",t.redistribution_wire_sent_bytes},{"wire_received_bytes",t.redistribution_wire_received_bytes},
    {"local_repacked_values",t.local_repacked_values},{"remote_sent_values",t.remote_sent_values},
    {"remote_received_values",t.remote_received_values}};
}
Json OperationJson(const platform::NativeZnSwapOperationRecord& r,S rank){
  Json merge_route=nullptr;
  if(r.merge_route==platform::NativeZnMergeRoute::kCompactLocalBlas)merge_route="compact_local_blas";
  if(r.merge_route==platform::NativeZnMergeRoute::kDistributedPblas)merge_route="distributed_pblas";
  if(r.merge_route==platform::NativeZnMergeRoute::kReplicatedPanels)merge_route="replicated_panels";
  Json result={{"schema","sam.zn_operation_rank.v1"},{"rank",rank},{"operation",r.operation},{"step",r.step},{"center",r.center},
    {"merge_route",merge_route},{"center_move",CenterStatistics(r)},{"grouped_columns",ColumnStatistics(r.column_statistics)},
    {"elapsed_seconds",r.elapsed_seconds},{"maximum_member_seconds",r.maximum_member_seconds},{"resident_bytes",r.resident_bytes},
    {"permutation_fused_with_cut",r.permutation_fused_with_cut},{"used_prepared_cut",r.used_prepared_cut},
    {"merge_pair_retained",r.merge_pair_retained},{"cut_from_retained_pair",r.cut_from_retained_pair},
    {"merge_cut_streamed",r.merge_cut_streamed},
    {"workspace_bytes",r.workspace_bytes},{"numeric_ledger_peak_bytes",r.peak_total_bytes},
    {"log_retained_weight_product",LongDouble(r.log_retained_weight_product)},{"gate_calls",r.gate_calls},
    {"gate_route_passes",r.gate_route_passes},{"gate_sent_values",r.gate_sent_values},{"gate_received_values",r.gate_received_values},
    {"gate_wire_sent_bytes",r.gate_wire_sent_bytes},{"gate_wire_received_bytes",r.gate_wire_received_bytes},
    {"horizontal_orbit_frames",r.horizontal_orbit_frames},{"horizontal_full_transform_frames",r.horizontal_full_transform_frames},
    {"horizontal_phase_certificates",r.horizontal_phase_certificates},
    {"gate_physical_seconds",r.gate_physical_seconds},{"gate_route_seconds",r.gate_route_seconds},
    {"rx_batch_calls",r.rx_batch_calls},{"rx_batched_frames",r.rx_batched_frames},
    {"gate_charge_leakage",r.gate_charge_leakage},{"gate_max_workspace_bound",r.gate_max_workspace_bound},
    {"gate_max_additional_peak_bytes",r.gate_max_additional_peak_bytes},{"gate_max_packed_shard_elements",r.gate_max_packed_shard_elements}};
  if(r.checkpoint_timing){
    const auto& t=*r.checkpoint_timing;
    result["checkpoint"]={{"scope","rank_local_wall_intervals"},{"async_io",t.async_io},
      {"before_measurement_seconds",t.before_measurement_seconds},{"measurement_seconds",t.measurement_seconds},
      {"local_shard_seconds",t.local_shard_seconds},{"measurement_io_overlap_seconds",t.measurement_io_overlap_seconds},
      {"wait_seconds",t.wait_seconds},{"publication_seconds",t.publication_seconds},{"local_payload_bytes",t.local_payload_bytes},
      {"keep_last",t.keep_last},{"retirement_seconds",t.retirement_seconds},{"retired_generations",t.retired_generations},
      {"retirement_failures",t.retirement_failures},
      {"streamed_final_rx",t.streamed_final_rx},
      {"final_rx_seconds",t.streamed_final_rx?Json(t.final_rx_seconds):Json(nullptr)},
      {"final_rx_io_overlap_seconds",t.streamed_final_rx?Json(t.final_rx_io_overlap_seconds):Json(nullptr)},
      {"first_site_ready_seconds",t.streamed_final_rx?Json(t.first_site_ready_seconds):Json(nullptr)},
      {"final_site_ready_seconds",t.streamed_final_rx?Json(t.final_site_ready_seconds):Json(nullptr)}};
  }
  return result;
}
Json SvdStatistics(const platform::NativeSvdStatistics& s){
  return {{"core_shape",{s.actual_core_m,s.actual_core_n}},{"core_ranks",s.actual_core_ranks},
    {"core_grid",{s.actual_core_grid_rows,s.actual_core_grid_columns}},{"core_tile",s.actual_core_tile},
    {"factor_shape",{s.actual_factor_m,s.actual_factor_n}},{"core_wire_bytes",s.core_wire_bytes},
    {"core_received_wire_bytes",s.core_received_wire_bytes},{"core_sent_values",s.core_sent_values},
    {"core_received_values",s.core_received_values},{"core_route_calls",s.core_route_calls},{"core_route_frames",s.core_route_frames},
    {"core_route_nanoseconds",s.core_route_nanoseconds},{"core_svd_nanoseconds",s.core_svd_nanoseconds},
    {"qr_lq_nanoseconds",s.qr_lq_nanoseconds},{"backtransform_nanoseconds",s.backtransform_nanoseconds},
    {"input_adjoint_nanoseconds",s.input_adjoint_nanoseconds},{"output_adjoint_nanoseconds",s.output_adjoint_nanoseconds},
    {"used_wide_adjoint_qr",s.used_wide_adjoint_qr},{"counter_overflow",s.counter_overflow}};
}
Json SplitJson(S operation,S rank,const platform::NativeZnSvdResult& svd,long double retained,bool spectra,double tolerance){
  Json sectors=Json::array();
  for(S q=0;q<svd.sectors.size();++q){const auto& s=svd.sectors[q];
    Json sector={{"charge",q},{"full_rank",s.full_rank},{"retained_rank",s.retained_rank},{"statistics",SvdStatistics(s.statistics)}};
    // The adaptive solver has its own end-to-end timer. Its legacy native
    // statistics placeholders are not measured zero-cost factorizations.
    if(svd.partial_svd_used)sector["statistics_available"]=false;
    if(svd.partial_svd_used){
      sector["spectrum_complete"]=s.spectrum_complete;
      sector["input_frobenius_weight_long_double"]=LongDouble(s.input_frobenius_weight);
      sector["partial_svd"]={{"attempts",s.partial_attempts},{"subspace",s.partial_subspace},
        {"power_steps",s.partial_power_steps},{"verified_prefix",s.verified_prefix},
        {"projection_residual_upper",s.projection_residual_upper},{"missing_after_prefix_upper",s.missing_after_prefix_upper},
        {"projection_bound_failure_probability",s.projection_bound_failure_probability},
        {"maximum_retained_relative_residual",s.maximum_retained_relative_residual},
        {"retained_absolute_residual_frobenius",s.retained_absolute_residual_frobenius},
        {"retained_normalized_residual_frobenius",s.retained_normalized_residual_frobenius},
        {"bound_semantics","Gaussian-probe model; floating-point diagnostic, not an interval or fidelity bound"}};
    }
    if(spectra){
      if(s.spectrum_complete){Require(s.complete_spectrum.size()==s.full_rank,"Zn CLI requires declared complete spectrum");sector["complete_spectrum"]=s.complete_spectrum;}
      else{Require(s.complete_spectrum.empty()&&s.projected_spectrum.size()==s.partial_subspace,"Zn partial spectrum metadata differs");sector["projected_spectrum"]=s.projected_spectrum;}
      sector["normalized_lambda"]=s.lambda;
    }
    sectors.push_back(std::move(sector));
  }
  const auto& t=svd.truncation;
  return {{"schema",svd.partial_svd_used?(spectra?"sam.zn_split_spectra.v2":"sam.zn_split_rank.v2"):(spectra?"sam.zn_split_spectra.v1":"sam.zn_split_rank.v1")},{"operation",operation},{"rank",rank},
    {"partial_svd_used",svd.partial_svd_used},{"partial_solver_seconds",svd.partial_solver_seconds},{"partial_fallback_reason",svd.partial_fallback_reason},
    {"partial_cutoff_band_weight",LongDouble(svd.partial_cutoff_band_weight)},
    {"partial_cutoff_band_distance_bound",svd.partial_cutoff_band_distance_bound},
    {"sectors",std::move(sectors)},{"retained_by_charge",t.retained_by_charge},{"full_rank",t.full_rank},{"retained_rank",t.retained_rank},
    {"total_weight_long_double",LongDouble(t.total_weight)},{"kept_weight_long_double",LongDouble(t.kept_weight)},
    {"discarded_weight_long_double",LongDouble(t.discarded_weight)},{"relative_discarded_weight",t.relative_discarded_weight},
    {"tolerance_satisfied",t.tolerance_satisfied},{"rank_cap_prevented_next_group",t.rank_cap_prevented_next_group},
    {"truncation_tolerance",tolerance},
    {"budget_comparison_weight_lower_long_double",LongDouble(t.discarded_weight_lower)},
    {"budget_comparison_weight_upper_long_double",LongDouble(t.discarded_weight_upper)},
    {"budget_comparison_relative_upper",t.relative_discarded_weight_upper},
    {"tolerance_uncertain",t.tolerance_uncertain},{"cluster_boundary",t.cluster_boundary},
    {"rank_cap_conflict",t.rank_cap_conflict},{"weight_bound_model","conditional_fp64_not_interval"},
    {"cluster_gap_multiplier",t.cluster_gap_multiplier},
    {"cluster_absolute_gap",LongDouble(t.cluster_absolute_gap)},
    {"cluster_relative_gap",LongDouble(t.cluster_relative_gap)},
    {"boundary_cluster_begin_rank",t.boundary_cluster_begin_rank},
    {"boundary_cluster_end_rank",t.boundary_cluster_end_rank},
    {"lambda_normalized",svd.lambda_normalized},{"log_total_norm",LongDouble(svd.log_total_norm)},
    {"log_kept_norm",LongDouble(svd.log_kept_norm)},{"log_applied_scale",LongDouble(svd.log_applied_scale)},
    {"log_retained_weight_product",LongDouble(retained)},{"retention_semantics","diagnostic_not_fidelity"}};
}

class Body final:public app::SamProductMpiBody {
 public:
  int Run(const app::SamProductMpiContext& context)const override{
    const auto comm=context.world;const S rank=static_cast<S>(context.rank),world=static_cast<S>(context.size);
    std::shared_ptr<local::MemoryLedger> bootstrap;
    std::optional<local::MemoryReservation> bootstrap_lease;
    std::string config_path,config_bytes,config_sha,program_path_text,program_bytes,compiled_commit,binary_sha,host;
    Configuration config;
    CollectivePrepare(comm,"zn config arguments",[&]{
      bootstrap=local::MemoryLedger::Create({kBootstrapBudget,kBootstrapBudget,kBootstrapBudget});
      bootstrap_lease.emplace(bootstrap->ReserveWorkspace(kBootstrapBudget));
      Require(context.argc==3&&std::string_view(context.argv[1])=="--config","usage: sam.out zn-swap-run --config FILE");
      Require(!context.profile_root&&!context.performance_profile,"zn-swap-run uses its explicit bounded rank telemetry");
      config_path=fs::absolute(context.argv[2]).lexically_normal().string();Require(config_path.size()<=4096,"Zn config path too long");
    });
    Require(validation::AllRanksEqualStrings(comm,config_path),"Zn CLI config paths differ across ranks");
    config_bytes=app::ReadAgreedProductTextFile(comm,config_path,nullptr,kMaxConfigBytes);
    CollectivePrepare(comm,"zn config decode",[&]{config=Decode(config_bytes,world);config_sha=HashText(config_bytes);
      if(rank==0)Require(FileHash(config_path)==config_sha,"Zn config changed during agreed read");});

    std::shared_ptr<local::MemoryLedger> input_ledger,callback_ledger,numeric;
    std::optional<local::MemoryReservation> input_lease;
    std::optional<distributed::SwapProgram> program;
    U program_size=0;
    CollectivePrepare(comm,"zn program file identity",[&]{
      input_ledger=local::MemoryLedger::Create({config.input_metadata_bytes,config.input_metadata_bytes,config.input_metadata_bytes});
      callback_ledger=local::MemoryLedger::Create({config.callback_bytes,config.callback_bytes,config.callback_bytes});
      numeric=local::MemoryLedger::Create({config.tensor_bytes,config.workspace_bytes,config.total_bytes});
      if(rank==0){Require(fs::is_regular_file(config.program_path),"Zn program is not a regular file");
        program_size=fs::file_size(config.program_path);Require(program_size<=kMaxProgramBytes,"Zn program exceeds 16MiB input limit");
        Require(FileHash(config.program_path)==config.program_sha256,"Zn program file SHA-256 differs from config");}
    });
    Mpi(MPI_Bcast(&program_size,1,MPI_UINT64_T,0,comm));
    CollectivePrepare(comm,"zn program metadata admission",[&]{
      Require(program_size<=kMaxProgramBytes,"Zn program broadcast length invalid");
      // Two parsing/authentication trees, decoded/rebuilt plans and raw bytes.
      // This envelope is additional to the runtime's own closed-plan budget.
      const S envelope=Add(Mul(static_cast<S>(program_size),128),1U<<20);
      Require(envelope<=config.input_metadata_bytes,"Zn program parsing exceeds configured metadata envelope");
      input_lease.emplace(input_ledger->ReserveWorkspace(envelope));
      program_path_text=config.program_path.string();
    });
    program_bytes=app::ReadAgreedProductTextFile(comm,program_path_text,nullptr,kMaxProgramBytes);
    CollectivePrepare(comm,"zn authenticated program",[&]{
      Require(program_bytes.size()==program_size&&HashText(program_bytes)==config.program_sha256,"Zn agreed program bytes differ from declared SHA-256");
      ParseStrictJson(program_bytes);program=distributed::ParseAuthenticatedSwapProgram(Json::parse(program_bytes));
      // Across charges, the complete split rank cannot exceed d*chi. Include
      // the compact lambdas and generous per-sector JSON descriptor overhead.
      const S physical=local::CheckedPowerOfTwo(program->spec.grid.rows);
      const S output_scalars=Mul(Add(physical,1),program->spec.numerics.chi_max);
      const S callback_required=local::CheckedAdd({1U<<20,Mul(output_scalars,256),Mul(program->spec.grid.rows,16384)});
      Require(callback_required<=config.callback_bytes,"Zn configured callback envelope cannot hold the largest complete split spectrum");
      compiled_commit=app::SamProductCompiledSourceCommit();
#if defined(__linux__)
      binary_sha=FileHash(fs::canonical("/proc/self/exe"));
#else
      throw local::LocalInputError("Zn research execution requires Linux /proc/self/exe provenance");
#endif
      std::array<char,MPI_MAX_PROCESSOR_NAME> name{};int count=0;
      Mpi(MPI_Get_processor_name(name.data(),&count));Require(count>=0&&static_cast<S>(count)<name.size(),"MPI processor name invalid");
      host.assign(name.data(),static_cast<S>(count));
    });
    Require(validation::AllRanksEqualStrings(comm,binary_sha)&&validation::AllRanksEqualStrings(comm,compiled_commit),"Zn members run different binary/build identities");
    std::unique_ptr<ScopedThreadPolicy> threads;
    CollectivePrepare(comm,"zn thread policy",[&]{threads=ApplyThreadPolicy(config.thread_api,config.threads);
      if(const char* planned=std::getenv("SAM_ZN_RESOURCE_THREADS"))
        Require(std::string(planned)==std::to_string(config.threads),"Zn resource planner threads differ from actual config");
      Require(threads->applied_threads()==config.threads,"Zn actual BLAS/OpenMP threads differ from config");});

    fs::path rank_root,operation_path,split_path,measurement_profile_path;
    ExclusiveFile operations,splits,moments,measurement_profile;
    CollectivePrepare(comm,"zn fresh output root",[&]{
      if(rank==0){Require(fs::is_directory(config.output_root.parent_path()),"Zn output parent must already exist");
        Require(fs::create_directory(config.output_root),"Zn output root already exists");
        Require(fs::create_directory(config.output_root/"frozen")&&fs::create_directory(config.output_root/"spectra"),"Zn output subdirectory creation failed");
        WriteExclusive(config.output_root/"frozen"/"config.json",config_bytes);
        WriteExclusive(config.output_root/"frozen"/"program.json",program_bytes);
        Require(FileHash(config.output_root/"frozen"/"program.json")==config.program_sha256,"Zn frozen program hash differs after write");
      }
    });
    CollectivePrepare(comm,"zn rank output preparation",[&]{
      rank_root=config.output_root/RankName(rank);Require(fs::create_directory(rank_root),"Zn rank output already exists");
      operation_path=rank_root/"operations.jsonl";split_path=rank_root/"splits.jsonl";
      measurement_profile_path=rank_root/"measurement-profile.jsonl";
      operations.Open(operation_path);splits.Open(split_path);if(rank==0)moments.Open(config.output_root/"moments.jsonl");
      measurement_profile.Open(measurement_profile_path);
      auto charge=callback_ledger->ReserveWorkspace(config.callback_bytes);
      const Json provenance={{"schema","sam.zn_run_provenance.v1"},{"rank",rank},{"world_ranks",world},{"host",host},
        {"config_sha256",config_sha},{"program_sha256",config.program_sha256},{"program_fingerprint",program->fingerprint},
        {"declared_source",{{"commit",config.source_commit},{"bundle_sha256",config.source_sha256},{"verification","caller_declared_not_locally_verified"}}},
        {"compiled_source_commit",compiled_commit},{"actual_executable_sha256",binary_sha},{"grid",config.grid},{"rank_order",config.rank_order},
        {"tile",config.tile},{"requested_threads",config.threads},{"actual_applied_threads",threads->applied_threads()},
        {"budgets",Budgets(config)},{"runtime_scope",program->spec.automatic_route?
          "experimental_native_Zn_auto_pairs_original_SAM_schedule":
          symmetry::ZnSwapUsesGroupedColumns(program->spec)?"experimental_native_Zn_fixed_PQ_original_SAM_schedule":
          "experimental_native_Zn_single_columns_original_SAM_schedule"},
        {"partial_svd_requested",!std::getenv("SAM_ZN_PARTIAL_SVD")||std::string_view(std::getenv("SAM_ZN_PARTIAL_SVD"))!="0"},
        {"measurement",MeasurementPolicyJson(config.measurement)},
        {"measurement_profile",{{"rank_local_file","measurement-profile.jsonl"},{"progress_scope","execution_boundaries"},
          {"library_gemm_wall_time","opaque_includes_internal_MPI"},{"library_internal_mpi_time","unavailable"},
          {"timer_nesting","physical and environment route child timers are included in their parent intervals"}}},
        {"telemetry_scope","rank_operation_total_and_explicit_gate_routes; library_internal_MPI_not_measured"}};
      WriteJson(rank_root/"provenance.json",provenance,config.callback_bytes);
      if(rank==0)WriteJson(config.output_root/"provenance.json",provenance,config.callback_bytes);
    });
    CollectivePrepare(comm,"zn release saved program bytes",[&]{std::string().swap(program_bytes);});
    auto assembly=platform::BuildScalapackNativeGemmForAssembly(comm,config.grid,config.rank_order,numeric,config.safety_bytes);
    auto session=assembly.TakeBackend();
    platform::NativeZnSwapOptions options;
    platform::NativeZnSwapObserver observer;
    S split_count=0,moment_count=0,operation_count=0;
    long double retained_log=0;
    platform::NativeZnMoments final_moments{};
    std::optional<platform::NativeZnSwapContinuation> continuation;
    std::optional<platform::NativeZnStateExportReceipt> resumed_final_checkpoint;
    platform::NativeZnStateExportContext export_context;
    double recovery_seconds=0;
    platform::NativeZnStateExportOptions export_options;
    const auto final_state_root=config.output_root/"final-state";
    CollectivePrepare(comm,"zn state export provenance",[&]{
      auto charge=callback_ledger->ReserveWorkspace(config.callback_bytes);
      export_context.source_commit=config.source_commit;export_context.source_sha256=config.source_sha256;
      export_context.executable_sha256=binary_sha;export_context.input_sha256=config_sha;
      export_context.program_sha256=config.program_sha256;export_context.reflection_partners=config.reflection;
      export_context.partner_rtol=config.partner_rtol;export_context.partner_atol=config.partner_atol;
      export_context.execution_metadata={{"source_identity_verification","caller_declared_not_locally_verified"},
        {"compiled_source_commit",compiled_commit},{"actual_executable_sha256",binary_sha},
        {"budgets",Budgets(config)},{"threads",config.threads},{"tile",config.tile}};
      if(config.resume||config.checkpoint_root){
        export_context.execution_metadata["matched_state_numerics"]=benchmark::ZnMatchedNumericsPolicy();
        export_context.execution_metadata["checkpoint_numerics"]=benchmark::ZnCheckpointNumericsPolicy();
      }
#if defined(SAM_ZN_MATCHED_STATE_BENCHMARK)
      else export_context.execution_metadata["matched_state_numerics"]=benchmark::ZnMatchedNumericsPolicy();
#endif
      export_options.metadata_budget_bytes=config.export_metadata_bytes;export_options.io_buffer_bytes=config.export_buffer_bytes;
      export_options.async_io=config.checkpoint_async_io;
      export_options.keep_last=config.checkpoint_keep_last;
    });
    if(config.resume){
      const double recovery_started=MPI_Wtime();
      continuation=benchmark::ReadZnMatchedState(session,*program,export_context,*config.resume,config.tile);
      recovery_seconds=MPI_Wtime()-recovery_started;
      CollectivePrepare(comm,"zn matched-state continuation",[&]{
        if(continuation->next_operation==program->operations.size()){
          Require(continuation->source_checkpoint&&continuation->saved_moments,
                  "Zn final-boundary resume requires a v2 checkpoint with completed measurement");
          resumed_final_checkpoint=std::move(continuation->source_checkpoint);
          final_moments=*continuation->saved_moments;
        }
        operation_count=continuation->next_operation;
        moment_count=continuation->state.completed_steps+(continuation->measurement_pending?0:1);
        retained_log=continuation->state.log_retained_weight_product;
        export_context.execution_metadata["matched_state_resume"]={{"manifest_sha256",config.resume->manifest_sha256},
            {"completed_steps",continuation->state.completed_steps},{"first_operation",operation_count},
            {"source_measurement_pending",continuation->measurement_pending}};
      });
    }
    std::optional<platform::NativeZnStateCheckpoint> checkpoint;
    CollectivePrepare(comm,"zn checkpoint coordinator",[&]{
      Require(export_context.execution_metadata.dump().size()<=kBootstrapBudget/128,
              "Zn persistent export metadata exceeds bootstrap envelope");
      if(config.checkpoint_root&&!resumed_final_checkpoint)
        checkpoint.emplace(*config.checkpoint_root,export_context,export_options,
          config.resume?config.resume->state_root:fs::path{},
          continuation&&continuation->source_checkpoint?&*continuation->source_checkpoint:nullptr);
    });
    const S operation_begin=operation_count,moment_begin=moment_count;
    CollectivePrepare(comm,"zn callbacks and options",[&]{
      options.tensor.tile=config.tile;options.tensor.frame_elements=config.frame;
      options.tensor.factor_workspace_limit_bytes=config.factor_workspace;options.gate.output_tile=config.tile;
      options.gate.route_frame_elements=config.frame;options.reflection_partners=config.reflection;
      options.partner_rtol=config.partner_rtol;options.partner_atol=config.partner_atol;options.retain_complete_spectra=true;
      options.measurement=config.measurement;
      observer.split=[&](S at,const platform::NativeZnSvdResult& svd){
        S scalars=0;for(const auto& sector:svd.sectors)scalars=local::CheckedAdd({scalars,sector.complete_spectrum.size(),sector.projected_spectrum.size(),sector.lambda.size()});
        const S required=local::CheckedAdd({1U<<20,Mul(scalars,256),Mul(svd.sectors.size(),16384)});
        Require(required<=config.callback_bytes,"Zn spectrum callback exceeds independent output budget");
        auto charge=callback_ledger->ReserveWorkspace(config.callback_bytes);
        retained_log+=std::log(svd.truncation.kept_weight/svd.truncation.total_weight);++split_count;
        LogJson(splits,SplitJson(at,rank,svd,retained_log,false,program->spec.numerics.trunc_tol),config.callback_bytes);
        if(rank==0){std::ostringstream name;name<<"split-"<<std::setw(8)<<std::setfill('0')<<at<<".json";
          WriteJson(config.output_root/"spectra"/name.str(),SplitJson(at,rank,svd,retained_log,true,program->spec.numerics.trunc_tol),config.callback_bytes);}
      };
      observer.measurement=[&](S step,const platform::NativeZnMoments& value){
        Require(step==moment_count,"Zn moment callback skipped or repeated a step");
        final_moments=value;++moment_count;
        if(rank==0){auto charge=callback_ledger->ReserveWorkspace(config.callback_bytes);
          LogJson(moments,MomentJson(step,value,retained_log),config.callback_bytes);}
      };
      observer.measurement_stage=[&](const platform::NativeZnSwapMeasurementStage& event){
        auto charge=callback_ledger->ReserveWorkspace(config.callback_bytes);
        LogJson(measurement_profile,MeasurementStageJson(event,rank,session.grid(),options.tensor.tile,
          config.threads,threads->applied_threads()),config.callback_bytes);
      };
      observer.operation=[&](const platform::NativeZnSwapOperationRecord& record){
        Require(record.operation==operation_count,"Zn operation callback skipped or repeated an ordinal");++operation_count;
        Require(threads->applied_threads()==config.threads,"Zn thread authority changed during execution");
        auto charge=callback_ledger->ReserveWorkspace(config.callback_bytes);
        LogJson(operations,OperationJson(record,rank),config.callback_bytes);
      };
    });
    const double started=MPI_Wtime();
    auto state=platform::RunScalapackZnSwap(session,*program,options,observer,std::move(continuation),
        checkpoint?&*checkpoint:nullptr);
    const double runtime_seconds=MPI_Wtime()-started;
    CollectivePrepare(comm,"zn complete runtime observations",[&]{
      Require(moment_count==program->spec.steps+1&&operation_count==program->operations.size(),"Zn final observation count incomplete");
      Require(state.completed_steps==program->spec.steps,"Zn runtime returned before final step");
      Require(retained_log==state.log_retained_weight_product,"Zn callback retention diagnostic differs from runtime");
      operations.Close();splits.Close();measurement_profile.Close();if(rank==0)moments.Close();
    });
    const double export_started=MPI_Wtime();
    platform::NativeZnStateExportReceipt exported;
    if(checkpoint||resumed_final_checkpoint)CollectivePrepare(comm,"zn final checkpoint receipt",[&]{
      exported=resumed_final_checkpoint?*resumed_final_checkpoint:checkpoint->last_receipt();
      Require(!exported.manifest_sha256.empty(),"Zn runtime has no final step checkpoint");
    });
    else{
      export_context.final_moments_available=true;export_context.final_moments=final_moments;
      exported=platform::WriteScalapackZnFinalState(session,state,*program,final_state_root,export_context,export_options);
    }
    const std::array<double,3> elapsed{runtime_seconds,MPI_Wtime()-export_started,recovery_seconds};std::array<double,3> maxima{};
    Mpi(MPI_Allreduce(elapsed.data(),maxima.data(),operation_begin?3:2,MPI_DOUBLE,MPI_MAX,comm));
    CollectivePrepare(comm,"zn rank completion receipt",[&]{
      auto charge=callback_ledger->ReserveWorkspace(config.callback_bytes);
      Json receipt={{"schema","sam.zn_run_rank_completion.v1"},{"rank",rank},
        {"runtime_completed",true},{"final_state_exported",true},{"operations",operation_count},{"splits",split_count},{"moments",moment_count},
        {"runtime_seconds",elapsed[0]},{"export_seconds",elapsed[1]},{"runtime_wall_includes_callbacks",true},
        {"numeric_ledger_peak_bytes",numeric->peak_total_bytes()},{"input_metadata_ledger_peak_bytes",input_ledger->peak_total_bytes()},
        {"callback_ledger_peak_bytes",callback_ledger->peak_total_bytes()},{"bootstrap_ledger_peak_bytes",bootstrap->peak_total_bytes()},
        {"combined_configured_ceiling_bytes",config.combined_ceiling},{"operations_sha256",FileHash(operation_path)},
        {"splits_sha256",FileHash(split_path)},{"measurement_profile_sha256",FileHash(measurement_profile_path)},
        {"final_manifest_sha256",exported.manifest_sha256}};
      if(operation_begin)receipt.update(Json{{"first_operation",operation_begin},{"first_measurement_step",moment_begin},
          {"operations_executed",operation_count-operation_begin},{"moments_executed",moment_count-moment_begin},
          {"recovery_seconds",elapsed[2]}});
      WriteJson(rank_root/"completion.json",receipt,config.callback_bytes);
    });
    CollectivePrepare(comm,"zn final acceptance receipt",[&]{
      if(rank!=0)return;
      auto charge=callback_ledger->ReserveWorkspace(config.callback_bytes);
      Json ranks=Json::array();for(S member=0;member<world;++member){const auto path=config.output_root/RankName(member)/"completion.json";
        ranks.push_back({{"rank",member},{"path",path.lexically_relative(config.output_root).generic_string()},{"sha256",FileHash(path)}});}
      const auto relative_manifest=exported.manifest_path.lexically_relative(config.output_root);
      const auto& manifest=relative_manifest.empty()||*relative_manifest.begin()==".."?exported.manifest_path:relative_manifest;
      Json receipt={{"schema","sam.zn_run_acceptance.v1"},
        {"status","runtime_completed_and_final_state_exported"},{"runtime_completed",true},{"final_state_exported",true},
        {"physical_convergence","not_assessed"},{"performance_comparison","not_assessed"},
        {"world_ranks",world},{"operations",operation_count},{"splits",split_count},{"moments",moment_count},
        {"maximum_member_runtime_seconds",maxima[0]},{"maximum_member_export_seconds",maxima[1]},
        {"runtime_wall_includes_callbacks",true},{"budgets",Budgets(config)},
        {"program_sha256",config.program_sha256},{"config_sha256",config_sha},{"actual_executable_sha256",binary_sha},
        {"final_manifest",manifest.generic_string()},{"final_manifest_sha256",exported.manifest_sha256},
        {"runtime_moments",MomentJson(program->spec.steps,final_moments,state.log_retained_weight_product)},
        {"rank_receipts",std::move(ranks)}};
      if(checkpoint||resumed_final_checkpoint)receipt["per_step_checkpoint"]=true;
      if(exported.checkpoint_timing){
        const auto& t=*exported.checkpoint_timing;
        receipt["checkpoint_retention"]={{"keep_last",t.keep_last},{"retired_generations",t.retired_generations},
            {"retirement_failures",t.retirement_failures}};
      }
      if(operation_begin)receipt.update(Json{{"first_operation",operation_begin},{"first_measurement_step",moment_begin},
          {"operations_executed",operation_count-operation_begin},{"moments_executed",moment_count-moment_begin},
          {"maximum_member_recovery_seconds",maxima[2]},
          {"resume_manifest_sha256",export_context.execution_metadata.at("matched_state_resume").at("manifest_sha256")}});
      WriteJson(config.output_root/"acceptance.json",receipt,config.callback_bytes);
    });
    return 0;
  }
};
} // namespace
int RunZnSwapMain(int argc,char** argv){const Body body;return app::RunSamProductMpiMain(argc,argv,body);}
} // namespace sam::lingsheng
