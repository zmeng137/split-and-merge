#ifndef SAM_DISTRIBUTED_DISTRIBUTED_LAYER_EXECUTOR_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_LAYER_EXECUTOR_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sam::local {
class MemoryLedger;
}

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

namespace sam::platform {
class WorkerCpuRoleReservation;
}

namespace sam::distributed {

class CollectiveTransport;
class DistributedBlockMps;
class DistributedLayerPlan;
class DistributedLayerSession;
class DistributedLazyPublishingOccurrenceExecutor;
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
struct DistributedWithinBlockGateTestHooks;
#endif

/// Executes and atomically publishes one complete contained layer. Implementations
/// retain private candidates across all waves; the formal source stays immutable.
class NativeContainedLayerExecutor {
 public:
  virtual ~NativeContainedLayerExecutor() = default;
  virtual void Execute(DistributedBlockMps*, const DistributedLayerPlan&,
      DistributedLayerSession*, CollectiveTransport&, std::uint64_t event_id_base,
      sam::benchmark::PerformanceProfileRecorder*) = 0;
};

/// Bounded layer-level execution policy. The event base is expanded into
/// disjoint per-wave entry, planning, and numerical protocol identifiers.
struct DistributedLayerExecutorOptions {
  std::size_t maximum_panel_elements;
  std::size_t panel_compute_workers;
  std::size_t fully_local_workers;
  std::size_t panel_slot_count;
  std::uint64_t event_id_base;
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
  const DistributedWithinBlockGateTestHooks *within_block_test_hooks =
      nullptr;
#endif
  /// Common hard resident-plus-workspace cap. Zero preserves the panel bound.
  std::size_t hard_memory_budget_bytes_per_rank = 0;
  /// Borrowed rank-local manual T1 authority; storage must outlive every plan
  /// and all joined workers. Null preserves existing affinity behavior.
  const std::vector<std::size_t> *worker_cpu_reservation = nullptr;
  /// General authenticated role policy; runtime storage outlives all workers.
  /// Mutually exclusive with the legacy T1 reservation above.
  const sam::platform::WorkerCpuRoleReservation *worker_cpu_roles = nullptr;
  std::shared_ptr<NativeContainedLayerExecutor> native_contained_layer_executor = nullptr;
};

/// Executes every deterministic wave of one frozen layer plan exactly once.
void ExecuteDistributedLayer(
    DistributedBlockMps *state, const DistributedLayerPlan &plan,
    DistributedLayerSession *session,
    DistributedLazyPublishingOccurrenceExecutor &cross_executor,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    DistributedLayerExecutorOptions options,
    sam::benchmark::PerformanceProfileRecorder *performance_profile =
        nullptr);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_LAYER_EXECUTOR_H_
