#ifndef SAM_APP_SAM_DISTRIBUTED_EXECUTION_EXTENSION_H_
#define SAM_APP_SAM_DISTRIBUTED_EXECUTION_EXTENSION_H_

#include "distributed/persistent_regroup_operations.h"
#include "distributed/distributed_product_state_bootstrap.h"
#include "distributed/distributed_checkpoint.h"
#include "distributed/canonical_distributed_checkpoint_v2.h"
#include "distributed/dynamic_partition_program.h"
#include "resource/resource_inventory.h"
#include "platform/runtime_memory_budget.h"

#include <mpi.h>

#include <cstdint>
#include <memory>

namespace sam::platform {
class MpiCollectiveTransport;
class PreparedProductPlatformValidation;
class ProductPlatformLiveQualificationVerifier;
}

namespace sam::distributed {
class ProcessGroupPlacement;
class FixedPartitionBackendFactory;
class NativeContainedLayerExecutor;
}

namespace sam::app {
struct SamDistributedCliCommand;
class SamFactorProductExecution;

/** Borrowed deployment policy; the owner must outlive the complete run.
 * Default SAM execution does not install this extension. Implementations must
 * agree fallible preparation before constructing any subgroup communicator.
 */
class SamDistributedExecutionExtension {
 public:
  virtual ~SamDistributedExecutionExtension() = default;
  virtual std::uint64_t fingerprint() const noexcept = 0;
  // Opt-in for adapters bound to an independently qualified generic MPI build.
  // The ordinary collective validation/finalization remains mandatory.
  virtual bool AcceptsQualifiedGenericMpi() const noexcept { return false; }

  /// Use the same reserve during qualification and actual product execution.
  virtual platform::RuntimeMemoryReservePolicy MemoryReservePolicy() const noexcept {
    return platform::RuntimeMemoryReservePolicy::kTenPercent;
  }

  /// Opt-in deployment receipt validation; default SAM keeps compiled evidence.
  virtual const platform::ProductPlatformLiveQualificationVerifier*
  LiveQualificationVerifier() const noexcept { return nullptr; }

  /// Optional source selection during already-agreed command preparation.
  virtual void ConfigureCommand(SamDistributedCliCommand*) const {}

  /// Explicit representation selection. Absence preserves the existing path;
  /// a selected factor execution never falls back after a rejected stage.
  virtual const SamFactorProductExecution* FactorExecution() const noexcept {
    return nullptr;
  }

  /// Optional complete-layer execution on persistent native matrix candidates.
  /// The default extension retains the existing general distributed executor.
  virtual std::shared_ptr<distributed::NativeContainedLayerExecutor>
  BuildNativeContainedLayerExecutor(
      MPI_Comm, const platform::PreparedProductPlatformValidation&,
      platform::MpiCollectiveTransport&,
      const resource::ResourceInventory&, const resource::ExclusiveRankQuota&,
      const distributed::ProcessGroupPlacement&,
      const std::shared_ptr<local::MemoryLedger>&) const {
    return nullptr;
  }

  /// Optional world-provider admission policy, before any numerical planning.
  virtual void ConfigureBackendFactory(
      distributed::FixedPartitionBackendFactory&,
      platform::MpiCollectiveTransport&) const {}

  /// Supplies exact allocation assertions while preserving runtime thread caps.
  virtual void ConfigureResourceCaps(
      const sam::resource::ResourceInventory& inventory,
      const sam::resource::ExclusiveRankQuota& quota,
      sam::resource::ResourceCaps* caps) const = 0;

  /** Validate actual parsed inputs before allocating any MPS tensor.
   * Called inside a world-wide preparation agreement, never perform MPI here.
   */
  virtual void ValidateRunInput(
      const SamDistributedCliCommand&, const CircuitIR&,
      const std::vector<distributed::DistributedPartitionBlockInput>&,
      const distributed::DynamicPartitionSchedule*,
      const distributed::CanonicalDistributedCheckpointV2Header*) const = 0;

  /// Map initial product-state slices to the same storage plan as later states.
  virtual std::vector<distributed::DistributedProductShardAssignment>
  BuildBootstrapPlacement(
      const std::vector<distributed::DistributedPartitionBlockInput>&) const = 0;

  /// Reuse checkpoint semantics while supplying the new target rank ownership.
  virtual distributed::RecoveryPlacementPlan BuildRecoveryPlacement(
      const distributed::CanonicalDistributedCheckpointV2Header&,
      std::size_t io_tile_bytes) const = 0;

  /// Returns an executor whose owned MPI objects are destroyed before finalize.
  virtual std::unique_ptr<sam::distributed::PersistentRegroupTaskExecutor>
  BuildRegroupExecutor(
      MPI_Comm world, const SamDistributedCliCommand& command,
      const sam::platform::PreparedProductPlatformValidation& validation,
      sam::platform::MpiCollectiveTransport& transport,
      const sam::resource::ResourceInventory& inventory,
      const sam::resource::ExclusiveRankQuota& quota,
      const sam::distributed::ProcessGroupPlacement& placement,
      const std::shared_ptr<sam::local::MemoryLedger>& ledger,
      sam::benchmark::PerformanceProfileRecorder* recorder) const = 0;
};

}  // namespace sam::app
#endif  // SAM_APP_SAM_DISTRIBUTED_EXECUTION_EXTENSION_H_
