#ifndef SAM_LINGSHENG_LAUNCH_RUNTIME_H_
#define SAM_LINGSHENG_LAUNCH_RUNTIME_H_
#include "sam_lingsheng/runtime.h"
#include "sam_lingsheng/launch_plan_view.h"
#include "app/sam_complete_product_runtime.h"
#include "platform/mpi_collective_transport.h"
#include "platform/runtime_memory_budget.h"
#include "app/sam_run_cli.h"
namespace sam::lingsheng {
inline constexpr std::size_t kMaximumLaunchJsonBytes = 16U << 20;
using LingShengLaunchArguments = app::SamRunArguments;
// Parse post-MPI arguments inside the borrowed body. Agree parse failures before
// calling ReadLingShengLaunch; first is normally 1 for a subcommand argv slice.
LingShengLaunchArguments ParseLingShengRunArguments(int argc,char** argv,
    int first,bool torus);
class AuthenticatedSwapLaunch;
class AuthenticatedCircuitLaunch;
struct PreparedLingShengLaunch {
  std::filesystem::path plan_path,companion_path,context_path;
  std::string plan_bytes,companion_bytes;
  AuthenticatedLaunchPlanView view;
  LingShengRuntimeConfiguration configuration;
  std::optional<platform::ThreadRuntimePreflightPaths> preflight;
 private:
  // Consumers cannot replace or transplant the seal independently of its launch.
  std::shared_ptr<const AuthenticatedSwapLaunch> authenticated_swap_;
  std::shared_ptr<const AuthenticatedCircuitLaunch> authenticated_circuit_;
  friend PreparedLingShengLaunch ReadLingShengLaunch(MPI_Comm,
      const LingShengLaunchArguments&,bool,benchmark::PerformanceProfileRecorder*);
  friend const SwapJobPlan& ConsumeAuthenticatedSwapPlan(const PreparedLingShengLaunch&,
      std::optional<std::size_t>);
  friend const PlannedSamJob& ConsumeAuthenticatedCircuitPlan(const PreparedLingShengLaunch&);
};
// Borrow the immutable result of this launch's full circuit authentication.
const PlannedSamJob& ConsumeAuthenticatedCircuitPlan(const PreparedLingShengLaunch&);
// Validates the exact prepared identity without rerunning deterministic planning.
// The returned reference remains owned by launch; no new execution authority.
const SwapJobPlan& ConsumeAuthenticatedSwapPlan(const PreparedLingShengLaunch&,
    std::optional<std::size_t> expected_moment_tile=std::nullopt);
const AuthenticatedSwapResources& ConsumeAuthenticatedSwapResources(const PreparedLingShengLaunch&);
// Collective; agrees every option before variable-length manifest reads. Exact
// bytes are retained for profile/output identities and real live receipt binding.
PreparedLingShengLaunch ReadLingShengLaunch(MPI_Comm,
    const LingShengLaunchArguments&,bool torus,
    benchmark::PerformanceProfileRecorder* = nullptr);
struct PreparedLingShengRuntime {
  platform::ResolvedRuntimeMemoryBudget memory{};
  app::CompleteProductRuntimePreparation complete;
  std::shared_ptr<local::MemoryLedger> ledger;
  std::shared_ptr<platform::MpiCollectiveTransport> transport;
  std::shared_ptr<platform::NativeContainedGroupPolicy> native_policy;
};
// No scientific tensors, fake job, generic-provider option, or legacy fallback.
// Keep result and all services borrowing it inside the MPI body's lifetime.
}
#endif
