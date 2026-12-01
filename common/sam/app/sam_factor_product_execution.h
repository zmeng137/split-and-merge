#ifndef SAM_APP_SAM_FACTOR_PRODUCT_EXECUTION_H_
#define SAM_APP_SAM_FACTOR_PRODUCT_EXECUTION_H_
#include "app/sam_distributed_product_runtime.h"
#include "distributed/distributed_layer_compiler.h"
#include "platform/mpi_distributed_checkpoint_io.h"
#include "platform/worker_cpu_affinity.h"
namespace sam::app {
// Borrowed runtime inputs after the existing collective platform, allocation,
// thread and source validation. The shared transport and ledger remain owned
// through factor execution; no dense bootstrap or regroup executor is supplied.
struct SamFactorProductRuntimeContext final {
  const SamDistributedCliCommand& command;
  const CircuitIR& circuit;
  const std::vector<distributed::DistributedPartitionBlockInput>& blocks;
  const distributed::DynamicPartitionSchedule* schedule;
  const CircuitLoweringLineage* lineage;
  const platform::PreparedProductPlatformValidation& validation;
  const std::shared_ptr<platform::MpiCollectiveTransport>& transport;
  const std::shared_ptr<local::MemoryLedger>& ledger;
  const distributed::ProcessGroupPlacement& placement;
  const SamDistributedProductBackends& backends;
  const platform::RankThreadBudget& thread_budget;
  const platform::WorkerCpuRoleReservation* worker_cpu_roles;
  std::size_t memory_bytes_per_rank;
  std::size_t maximum_mpi_byte_count;
  std::size_t checkpoint_readback_tile_bytes;
  platform::CheckpointPayloadBackend checkpoint_payload_backend;
  benchmark::PerformanceProfileRecorder* performance_profile;
  const std::filesystem::path& output_root;
  MPI_Comm checkpoint_world;
};
class SamFactorProductExecution {
 public:
  virtual ~SamFactorProductExecution()=default;
  // Must return a real published factor completion. The common runtime attaches
  // its actual profile after this call; failures never select the dense path.
  virtual SamStage6ProductRunOutcome ExecuteFactorRun(
      const SamFactorProductRuntimeContext&) const=0;
};
}
#endif
