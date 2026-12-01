#ifndef SAM_BENCHMARK_POST_STARTUP_TRACE_H_
#define SAM_BENCHMARK_POST_STARTUP_TRACE_H_

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string_view>
#include <time.h>
#include <unistd.h>

namespace sam::benchmark {

enum class PostStartupStage {
  kNodeFileCaptureBegin, kNodeFileCaptureEnd, kExecutableIdentityBegin,
  kExecutableIdentityEnd, kProviderIdentityBegin, kProviderIdentityEnd,
  kWorkerCpuPlacementEnd, kWorkerSetupAgreementBegin, kExecutableHashBegin,
  kExecutableHashEnd, kReceiptHashBegin, kReceiptHashEnd, kBindingBegin,
  kProviderHashBegin, kProviderHashEnd, kBindingEnd, kWorkerSetupLocalEnd,
  kWorkerSetupAgreementEnd, kPoolConstructionBegin, kPoolCommDupBegin,
  kPoolCommDupEnd, kPoolRankAdmissionBegin, kPoolRankAdmissionEnd,
  kPoolNodeAdmissionBegin, kPoolNodeAdmissionEnd, kPoolConfigEncodeBegin,
  kPoolConfigEncodeEnd, kPoolConfigBroadcastBegin, kPoolConfigBroadcastEnd,
  kPoolHostGatherBegin, kPoolHostGatherEnd, kPoolHostValidationBegin,
  kPoolHostValidationEnd, kPoolCommSplitBegin, kPoolCommSplitEnd,
  kPoolConstructionEnd, kFinalAgreementBegin, kFinalAgreementEnd,
  kSourceLoopBegin, kCoordinatorLoopBegin, kWorkerLoopBegin,
  kPlanAuthenticationBegin,kPlanAuthenticationEnd,kPlanConsumptionBegin,kPlanConsumptionEnd,
  kRuntimePrepareBegin,kRuntimePrepareEnd,kNativeGroupsBegin,kNativeGroupsEnd,kScientificReady,
  kMomentGroupsBegin,kMomentGroupsEnd
};

// Startup-thread-only diagnostics, independent of the early native recorder
// that closes at live_probe_end. Only launcher-selected stderr representatives
// participate: no new files, heap allocation, MPI, threads or retry loops.
// A selected stderr sink can block. CLOCK_MONOTONIC values are host-local;
// subtract them only within one rank/PID stream, never between hosts.
class PostStartupTrace final {
 public:
  static constexpr unsigned kMaximumRecords = 48;
  static constexpr std::size_t kMaximumRecordBytes = 768;
  PostStartupTrace() noexcept {
    const int saved=errno;
    Initialize();
    errno=saved;
  }
  PostStartupTrace(const PostStartupTrace&)=delete;
  PostStartupTrace& operator=(const PostStartupTrace&)=delete;
  void Record(PostStartupStage stage,std::uint64_t identity=0) noexcept {
    const int saved=errno;
    RecordImpl(stage,identity);
    errno=saved;
  }
  void Capture(std::uint64_t objects,std::uint64_t bytes,std::uint64_t node_objects,
               std::uint64_t node_bytes,double wall,double scan_wall,double scan_cpu) noexcept {
    const int saved=errno;
    if(enabled_&&records_<kMaximumRecords){
      char line[kMaximumRecordBytes];
      const int count=std::snprintf(line,sizeof(line),
        "{\"schema\":\"sam.post-startup.v1\",\"rank\":%d,\"pid\":%ld,\"sequence\":%u,\"stage\":\"node_file_capture_summary\","
        "\"local_scanned_objects\":%llu,\"local_logical_bytes\":%llu,\"node_scanned_objects\":%llu,\"node_logical_bytes\":%llu,"
        "\"capture_wall_seconds\":%.9f,\"local_scan_wall_seconds\":%.9f,\"local_scan_cpu_seconds\":%.9f,\"bytes_scope\":\"logical_file_bytes_not_storage_traffic\"}\n",
        rank_,static_cast<long>(pid_),records_,static_cast<unsigned long long>(objects),static_cast<unsigned long long>(bytes),
        static_cast<unsigned long long>(node_objects),static_cast<unsigned long long>(node_bytes),wall,scan_wall,scan_cpu);
      if(count<=0||static_cast<std::size_t>(count)>=sizeof(line))enabled_=false;
      else{++records_;if(::write(STDERR_FILENO,line,static_cast<std::size_t>(count))!=count)enabled_=false;}
    }
    errno=saved;
  }
 private:
  void Initialize() noexcept {
    const char* selected=std::getenv("SAM_NATIVE_STARTUP_TRACE_STDERR");
    if(selected==nullptr || std::strcmp(selected,"1")!=0)return;
    const char* rank=std::getenv("OMPI_COMM_WORLD_RANK");
    if(rank==nullptr || *rank=='\0' || (rank[0]=='0' && rank[1]!='\0'))return;
    int parsed=0;
    for(std::size_t i=0;rank[i]!='\0';++i) {
      if(i>=10 || rank[i]<'0' || rank[i]>'9' || parsed>(INT_MAX-(rank[i]-'0'))/10)return;
      parsed=parsed*10+(rank[i]-'0');
    }
    rank_=parsed;pid_=::getpid();enabled_=true;
  }
  void RecordImpl(PostStartupStage stage,std::uint64_t identity) noexcept {
    if(!enabled_ || records_>=kMaximumRecords)return;
    const char* name=Name(stage);
    struct timespec now{};
    if(name==nullptr || ::clock_gettime(CLOCK_MONOTONIC,&now)!=0 || now.tv_sec<0) {
      enabled_=false;return;
    }
    const auto ns=static_cast<unsigned long long>(now.tv_sec)*1000000000ULL+
                  static_cast<unsigned long long>(now.tv_nsec);
    char line[kMaximumRecordBytes];
    const int count=std::snprintf(line,sizeof(line),
        "{\"schema\":\"sam.post-startup.v1\",\"rank\":%d,\"pid\":%ld,\"sequence\":%u,"
        "\"monotonic_ns\":%llu,\"stage\":\"%s\",\"identity\":%llu}\n",rank_,static_cast<long>(pid_),records_,ns,name,static_cast<unsigned long long>(identity));
    if(count<=0 || static_cast<std::size_t>(count)>=sizeof(line)) {enabled_=false;return;}
    ++records_;
    // One bounded write; failure or partial output disables further diagnostics.
    if(::write(STDERR_FILENO,line,static_cast<std::size_t>(count))!=count)enabled_=false;
  }
  static const char* Name(PostStartupStage stage) noexcept {
    switch(stage) {
      case PostStartupStage::kPlanAuthenticationBegin:return "plan_authentication_begin";
      case PostStartupStage::kPlanAuthenticationEnd:return "plan_authentication_end";
      case PostStartupStage::kPlanConsumptionBegin:return "plan_consumption_begin";
      case PostStartupStage::kPlanConsumptionEnd:return "plan_consumption_end";
      case PostStartupStage::kRuntimePrepareBegin:return "runtime_prepare_begin";
      case PostStartupStage::kRuntimePrepareEnd:return "runtime_prepare_end";
      case PostStartupStage::kNativeGroupsBegin:return "native_groups_begin";
      case PostStartupStage::kNativeGroupsEnd:return "native_groups_end";
      case PostStartupStage::kScientificReady:return "scientific_ready";
      case PostStartupStage::kMomentGroupsBegin:return "moment_groups_begin_candidate_count";
      case PostStartupStage::kMomentGroupsEnd:return "moment_groups_end_new_count";
      case PostStartupStage::kNodeFileCaptureBegin:return "node_file_capture_begin";
      case PostStartupStage::kNodeFileCaptureEnd:return "node_file_capture_end";
      case PostStartupStage::kExecutableIdentityBegin:return "verified_executable_identity_begin";
      case PostStartupStage::kExecutableIdentityEnd:return "verified_executable_identity_end";
      case PostStartupStage::kProviderIdentityBegin:return "verified_provider_identity_begin";
      case PostStartupStage::kProviderIdentityEnd:return "verified_provider_identity_end";
      case PostStartupStage::kWorkerCpuPlacementEnd:return "worker_cpu_placement_end";
      case PostStartupStage::kWorkerSetupAgreementBegin:return "worker_setup_agreement_begin";
      case PostStartupStage::kExecutableHashBegin:return "executable_hash_begin";
      case PostStartupStage::kExecutableHashEnd:return "executable_hash_end";
      case PostStartupStage::kReceiptHashBegin:return "receipt_hash_begin";
      case PostStartupStage::kReceiptHashEnd:return "receipt_hash_end";
      case PostStartupStage::kBindingBegin:return "binding_begin";
      case PostStartupStage::kProviderHashBegin:return "provider_hash_begin";
      case PostStartupStage::kProviderHashEnd:return "provider_hash_end";
      case PostStartupStage::kBindingEnd:return "binding_end";
      case PostStartupStage::kWorkerSetupLocalEnd:return "worker_setup_local_end";
      case PostStartupStage::kWorkerSetupAgreementEnd:return "worker_setup_agreement_end";
      case PostStartupStage::kPoolConstructionBegin:return "pool_construction_begin";
      case PostStartupStage::kPoolCommDupBegin:return "pool_comm_dup_begin";
      case PostStartupStage::kPoolCommDupEnd:return "pool_comm_dup_end";
      case PostStartupStage::kPoolRankAdmissionBegin:return "pool_rank_admission_begin";
      case PostStartupStage::kPoolRankAdmissionEnd:return "pool_rank_admission_end";
      case PostStartupStage::kPoolNodeAdmissionBegin:return "pool_node_admission_begin";
      case PostStartupStage::kPoolNodeAdmissionEnd:return "pool_node_admission_end";
      case PostStartupStage::kPoolConfigEncodeBegin:return "pool_config_encode_begin";
      case PostStartupStage::kPoolConfigEncodeEnd:return "pool_config_encode_end";
      case PostStartupStage::kPoolConfigBroadcastBegin:return "pool_config_broadcast_begin";
      case PostStartupStage::kPoolConfigBroadcastEnd:return "pool_config_broadcast_end";
      case PostStartupStage::kPoolHostGatherBegin:return "pool_host_gather_begin";
      case PostStartupStage::kPoolHostGatherEnd:return "pool_host_gather_end";
      case PostStartupStage::kPoolHostValidationBegin:return "pool_host_validation_begin";
      case PostStartupStage::kPoolHostValidationEnd:return "pool_host_validation_end";
      case PostStartupStage::kPoolCommSplitBegin:return "pool_comm_split_begin";
      case PostStartupStage::kPoolCommSplitEnd:return "pool_comm_split_end";
      case PostStartupStage::kPoolConstructionEnd:return "pool_construction_end";
      case PostStartupStage::kFinalAgreementBegin:return "final_agreement_begin";
      case PostStartupStage::kFinalAgreementEnd:return "final_agreement_end";
      case PostStartupStage::kSourceLoopBegin:return "source_loop_begin";
      case PostStartupStage::kCoordinatorLoopBegin:return "coordinator_loop_begin";
      case PostStartupStage::kWorkerLoopBegin:return "worker_loop_begin";
    }
    return nullptr;
  }
  int rank_=-1;
  pid_t pid_=0;
  unsigned records_=0;
  bool enabled_=false;
};

inline PostStartupTrace& PostStartupRecorder() noexcept {
  static PostStartupTrace trace;
  return trace;
}
// Diagnostic exact-byte identity only; execution authority uses authenticated data.
inline std::uint64_t PostStartupIdentity(std::string_view bytes) noexcept {
  std::uint64_t value=14695981039346656037ULL;for(unsigned char c:bytes)value=(value^c)*1099511628211ULL;return value;
}
inline void RecordPostStartup(PostStartupStage stage,std::uint64_t identity=0) noexcept {
  const int saved=errno;
  PostStartupRecorder().Record(stage,identity);
  errno=saved;
}
inline void RecordNodeFileCapture(std::uint64_t objects,std::uint64_t bytes,std::uint64_t node_objects,std::uint64_t node_bytes,
                                 double wall,double scan_wall,double scan_cpu) noexcept {
  const int saved=errno;
  PostStartupRecorder().Capture(objects,bytes,node_objects,node_bytes,wall,scan_wall,scan_cpu);
  errno=saved;
}

}  // namespace sam::benchmark
#endif
