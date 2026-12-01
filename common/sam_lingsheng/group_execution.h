#ifndef SAM_LINGSHENG_GROUP_EXECUTION_H_
#define SAM_LINGSHENG_GROUP_EXECUTION_H_

#include "sam_lingsheng/resource_plan.h"
#include "distributed/distributed_svd_backend.h"
#include "distributed/distributed_gemm_backend.h"
#include "platform/mpi_collective_transport.h"
#include <functional>
#include <memory>
#include <optional>

namespace sam::lingsheng {
#if defined(SAM_LINGSHENG_EXECUTION_TEST_HOOKS)
namespace test_support {
enum class FaultPoint { kNone, kSplitView, kMergeView, kSvdLocalPlan, kActualSvdWorkspace, kGemmLocalPlan, kGemmConsumingPlan, kGemmPlanResult };
using FaultProbe = void (*)(FaultPoint);
void SetFaultProbe(FaultProbe) noexcept;
void FireFaultProbe(FaultPoint);
}  // namespace test_support
#endif

/** Owns an actually applied BLAS/OpenMP policy until group execution ends. */
class ScopedThreadPolicy {
 public:
  virtual ~ScopedThreadPolicy() = default;
  virtual std::uint64_t applied_threads() const noexcept = 0;
};

/** Providers are destroyed before their thread scope and MPI transport. */
struct GroupBackends {
  std::unique_ptr<ScopedThreadPolicy> thread_policy;
  std::optional<distributed::DistributedSvdBackend> svd;
  std::optional<distributed::DistributedGemmBackend> gemm;
};

/** Deployment supplies subgroup-specific qualification and thread activation.
 * Build is group-collective: implementations must agree local preparation
 * failures before calling collective provider constructors.
 */
class GroupBackendBuilder {
 public:
  virtual ~GroupBackendBuilder() = default;
  virtual GroupBackends Build(
      const PlannedTask&, platform::MpiCollectiveTransport&,
      const distributed::ProcessGroupPlacement&,
      const std::shared_ptr<local::MemoryLedger>&,
      benchmark::PerformanceProfileRecorder*) = 0;
};

/** Local preparation plus failure agreement. Body may use only this group. */
void AgreeGroupPhase(distributed::CollectiveTransport& transport,
                     std::uint64_t schedule, std::uint64_t phase,
                     const std::function<void()>& body);

/** Agrees an already captured result without allocating a callback on failure. */
void AgreeGroupPreparation(distributed::CollectiveTransport& transport,
                           std::uint64_t schedule,std::uint64_t phase,
                           std::exception_ptr failure);

/** One immutable assignment and optional resources for the current member. */
struct ExecutionGroup {
  PlannedTask task;
  std::shared_ptr<const distributed::ProcessGroupPlacement> placement;
  std::unique_ptr<platform::MpiCollectiveTransport> transport;
  std::optional<GroupBackends> backends;
};

/** Every world rank constructs all groups in this exact order. */
std::vector<ExecutionGroup> BuildExecutionGroups(
    const ResourcePlan&, std::uint64_t stage_id, MPI_Comm,
    const resource::ResourceInventory&, const resource::ExclusiveRankQuota&,
    GroupBackendBuilder&, distributed::CollectiveTransport& world,
    const std::shared_ptr<local::MemoryLedger>&,
    benchmark::PerformanceProfileRecorder*,
    const std::vector<std::pair<std::uint64_t,std::uint64_t>>& tile_overrides = {});

/** Query a proposed final GEMM geometry before any native input allocation.
 * Returns false collectively only for pre-kernel resource inapplicability.
 * The complete per-rank coexistence bound must fit the frozen temporary
 * allowance, so the existing rank/node admission remains authoritative.
 */
bool AdmitRuntimeGemmLayout(const ResourcePlan&,std::uint64_t stage_id,
    ExecutionGroup&,const PlannedTask&,const MatrixShape&,
    distributed::CollectiveTransport& world);
/** Query the real backend envelope and reject rank/node oversubscription. */
void AdmitExecutionGroups(const ResourcePlan&, std::uint64_t stage_id,
                         std::vector<ExecutionGroup>&,
                         distributed::CollectiveTransport&,
                         const std::shared_ptr<local::MemoryLedger>&,
                         std::size_t anticipated_resident_bytes = 0);
}  // namespace sam::lingsheng
#endif
