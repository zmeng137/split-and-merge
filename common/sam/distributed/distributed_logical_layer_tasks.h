#ifndef SAM_DISTRIBUTED_DISTRIBUTED_LOGICAL_LAYER_TASKS_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_LOGICAL_LAYER_TASKS_H_
#include "distributed/distributed_layer_plan.h"
#include "distributed/distributed_block_mps.h"
#include "contracts/circuit_lowering_lineage.h"
namespace sam::distributed::detail {
// Internal metadata result. Only the private compiler member can authenticate
// and construct tasks/waves. This aggregate is not execution authority.
struct LoweredLogicalLayer final {
  std::vector<DistributedPlannedTask> tasks;
  std::vector<DistributedExecutionWave> waves;
  std::vector<CompiledOperationReceipt> operations;
};
// Pure storage accounting, with no logical Hilbert-space dimension. Scratch
// covers canonical circuit validation/JSON and simultaneous lowering metadata.
std::size_t CircuitMetadataStorageBytes(const CircuitIR&);
std::size_t LogicalLayerScratchMetadataBytes(const CircuitIR&,std::size_t,
    const std::vector<DistributedPartitionBlockInput>&,const CircuitLoweringLineage* = nullptr);
std::size_t LogicalLayerStorageBytes(const std::vector<DistributedPlannedTask>&,
    const std::vector<DistributedExecutionWave>&,const std::vector<CompiledOperationReceipt>&);
}
#endif
