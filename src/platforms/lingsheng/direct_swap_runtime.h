#ifndef SAM_LINGSHENG_DIRECT_SWAP_RUNTIME_H_
#define SAM_LINGSHENG_DIRECT_SWAP_RUNTIME_H_
#include "platforms/lingsheng/swap_job_plan.h"
#include "platforms/lingsheng/thread_policy.h"
#include "mps/native/mpi_native_contained_layer.h"
namespace sam::lingsheng {
struct DirectSwapLaunchArguments {
  std::filesystem::path plan_path;
  BlasThreadApi thread_api=BlasThreadApi::kKml;
  std::optional<std::filesystem::path> performance_profile_root;
};
struct PreparedDirectSwapLaunch {
  std::filesystem::path plan_path,companion_path;
  std::string plan_bytes,companion_bytes;
  SwapJobPlan plan;
  BlasThreadApi thread_api=BlasThreadApi::kKml;
};
struct PreparedDirectSwapRuntime {
  std::shared_ptr<local::MemoryLedger> ledger;
  std::shared_ptr<platform::MpiCollectiveTransport> transport;
  std::shared_ptr<platform::NativeContainedGroupPolicy> native_policy;
};
DirectSwapLaunchArguments ParseDirectSwapRunArguments(int,char**,int,bool require_thread_api=true);
PreparedDirectSwapLaunch ReadDirectSwapLaunch(MPI_Comm,const DirectSwapLaunchArguments&,
    benchmark::PerformanceProfileRecorder* = nullptr);
std::unique_ptr<PreparedDirectSwapRuntime> PrepareDirectSwapRuntime(MPI_Comm,
    const PreparedDirectSwapLaunch&,benchmark::PerformanceProfileRecorder* = nullptr);
}
#endif
