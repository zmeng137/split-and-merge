#ifndef SAM_DISTRIBUTED_NATIVE_RESIDENT_FLOW_H_
#define SAM_DISTRIBUTED_NATIVE_RESIDENT_FLOW_H_
#include "distributed/distributed_layer_executor.h"
#include "distributed/distributed_native_state_transaction.h"
#include "distributed/collective_replicated_regroup.h"
#include "distributed/distributed_final_normalization.h"
#include "local/local_errors.h"
namespace sam::distributed {
class NativeResidentFlowExecutor : public NativeContainedLayerExecutor {
 public:
  virtual DistributedFinalNormalizationResult RightNormalizeFinal(DistributedBlockMps*,
      CollectiveTransport&, const std::shared_ptr<sam::local::MemoryLedger>&,
      std::uint64_t) { throw sam::local::LocalInputError("native final normalization unavailable"); }
  virtual CollectiveReplicatedRegroupReceipt Regroup(DistributedBlockMps*,
      const MaterializedColumnPartition&, const CollectiveReplicatedRegroupOptions&,
      CollectiveTransport&, const std::shared_ptr<sam::local::MemoryLedger>&,
      sam::benchmark::PerformanceProfileRecorder*) = 0;
  virtual DistributedBlockMps MaterializeCanonical(const DistributedBlockMps&,
      CollectiveTransport&, const std::shared_ptr<sam::local::MemoryLedger>&,
      std::uint64_t event_id) = 0;
 protected:
  void BeginLayerNumerical(DistributedLayerSession*) noexcept;
  void FailLayer(DistributedLayerSession*) noexcept;
  void CommitLayerCandidate(DistributedBlockMps*, const DistributedLayerPlan&,
      DistributedLayerSession*, DistributedNativeStateTransaction&&,
      std::vector<std::uint64_t> ordered_wave_receipts, CollectiveTransport&,
      std::uint64_t event_id);
};
}
#endif
