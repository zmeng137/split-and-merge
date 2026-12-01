#ifndef SAM_APP_SAM_DISTRIBUTED_PRODUCT_RUNTIME_H_
#define SAM_APP_SAM_DISTRIBUTED_PRODUCT_RUNTIME_H_

#include "app/sam_collective_file_io.h"
#include "app/sam_distributed_cli.h"
#include "contracts/circuit_lowering_lineage.h"
#include "contracts/json_no_allocation_teardown.h"
#include "distributed/distributed_layer_plan.h"
#include "distributed/distributed_circuit_runner.h"
#include "distributed/dynamic_partition_program.h"
#include "distributed/fixed_partition_backend_factory.h"
#include "experiment/circuit_ir_v2_adapter.h"
#include "experiment/stage6_result_bundle.h"
#include "platform/generic_mpi_runtime_profile.h"
#include "platform/lingsheng_platform_context_loader.h"
#include "platform/thread_runtime_preflight.h"

#include "json.hpp"

#include <mpi.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sam::platform {
class MpiCollectiveTransport;
}

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

namespace sam::local {
class MemoryLedger;
class MemoryReservation;
}

namespace sam::distributed {
class DistributedRunObserver;
class DistributedRunGate;
class ProcessGroupPlacement;
#if defined(SAM_LAYER12_LOCAL_EXECUTOR_DIAGNOSTICS) && \
    SAM_LAYER12_LOCAL_EXECUTOR_DIAGNOSTICS == 1
struct DistributedWithinBlockGateTestHooks;
#endif
}

namespace sam::app {

class SamDistributedExecutionExtension;

#if defined(SAM_PRODUCT_RUNTIME_RESOURCES_TEST_HOOKS) && \
    SAM_PRODUCT_RUNTIME_RESOURCES_TEST_HOOKS == 1
void ResetProductRuntimeTransportConstructionForTest() noexcept;
bool ProductRuntimeTransportConstructionStartedForTest() noexcept;
#endif

enum class SamDistributedProductMode { kLocalOneRank, kGenericMpi };

/// Qualified backend family plus identities recorded by the portable runtime.
struct SamDistributedProductBackends final {
  SamDistributedProductBackends(
      sam::distributed::FixedPartitionBackendFactory factory_value,
      std::string provider_identity_value,
      std::string backend_build_identity_value,
      std::string validation_identity_value)
      : factory(std::move(factory_value)),
        provider_identity(std::move(provider_identity_value)),
        backend_build_identity(std::move(backend_build_identity_value)),
        validation_identity(std::move(validation_identity_value)) {}

  sam::distributed::FixedPartitionBackendFactory factory;
  std::string provider_identity;
  std::string backend_build_identity;
  std::string validation_identity;
};

/// Mode-specific qualification seam used by both thin product mains.
class SamDistributedProductBackendBuilder {
 public:
  virtual ~SamDistributedProductBackendBuilder() = default;
  virtual SamDistributedProductBackends Build(
      const SamDistributedCliCommand &command,
      const sam::platform::PreparedProductPlatformValidation &validation,
      sam::platform::MpiCollectiveTransport &transport,
      const sam::distributed::ProcessGroupPlacement &placement,
      const std::shared_ptr<sam::local::MemoryLedger> &ledger,
      sam::benchmark::PerformanceProfileRecorder *performance_profile =
          nullptr) = 0;
};

struct SamDistributedProductRuntimeOptions final {
  MPI_Comm world;
  SamDistributedProductMode mode;
  SamDistributedProductBackendBuilder *backend_builder;
  std::size_t maximum_mpi_byte_count = 1U << 20U;
  std::size_t checkpoint_readback_tile_bytes = 1U << 20U;
  sam::distributed::DistributedRunObserver *observer = nullptr;
  sam::distributed::DistributedRunGate *gate = nullptr;
  std::vector<sam::platform::PrequalifiedThreadBudgetRecord>
      thread_qualification_catalog{};
  std::optional<sam::platform::ThreadRuntimePreflightPaths>
      thread_runtime_preflight{};
  sam::benchmark::PerformanceProfileRecorder *performance_profile = nullptr;
  const SamDistributedExecutionExtension *execution_extension = nullptr;
  sam::distributed::DistributedFinalStateConsumer final_state_consumer{};
  bool checkpoint_strict_readback = false;
#if defined(SAM_LAYER12_LOCAL_EXECUTOR_DIAGNOSTICS) && \
    SAM_LAYER12_LOCAL_EXECUTOR_DIAGNOSTICS == 1
  const sam::distributed::DistributedWithinBlockGateTestHooks
      *within_block_hooks = nullptr;
#endif
};

// Keeps the private publication alive through the synchronous Stage 6 copy.
// The service checks that input.publication refers to this exact owned object.
struct SamStage6FactorProductArtifact final {
  std::shared_ptr<const sam::distributed::PublishedCompletedFactorRun> publication;
  sam::Stage6FactorArtifactInput input;
  std::shared_ptr<sam::local::MemoryReservation> metadata_lease = nullptr;
};

/// Stage 6 evidence captured directly from the one real runner invocation.
struct SamStage6ProductRunArtifacts final {
  // First-declaration defaults preserve C++17 aggregate brace initialization.
  SamStage6ProductRunArtifacts() = default;
  SamStage6ProductRunArtifacts(const SamStage6ProductRunArtifacts&) = default;
  SamStage6ProductRunArtifacts(SamStage6ProductRunArtifacts&&) noexcept = default;
  SamStage6ProductRunArtifacts& operator=(const SamStage6ProductRunArtifacts&) = default;
  SamStage6ProductRunArtifacts& operator=(SamStage6ProductRunArtifacts&& other) noexcept {
    if (this != &other) {
      this->~SamStage6ProductRunArtifacts();
      ::new (static_cast<void*>(this)) SamStage6ProductRunArtifacts(std::move(other));
    }
    return *this;
  }
  ~SamStage6ProductRunArtifacts() noexcept {
    for (auto* value : {&checkpoint_receipts, &truncation_journal, &norm_evidence,
                       &final_normalization, &timings, &diagnostics, &run_manifest_fragment})
      sam::ClearOwnedJsonWithoutAllocation(*value);
    if (performance_profile) sam::ClearOwnedJsonWithoutAllocation(*performance_profile);
    for (auto& layer : compiled_execution)
      for (auto& operation : layer.operations)
        sam::ClearOwnedJsonWithoutAllocation(operation.matrix);
  }
  std::filesystem::path final_checkpoint;
  std::vector<std::filesystem::path> layer_checkpoints;
  std::vector<sam::distributed::CompiledLayerReceipt> compiled_execution;
  nlohmann::ordered_json checkpoint_receipts;
  nlohmann::ordered_json truncation_journal;
  nlohmann::ordered_json norm_evidence;
  nlohmann::ordered_json final_normalization;
  nlohmann::ordered_json timings;
  nlohmann::ordered_json diagnostics;
  nlohmann::ordered_json run_manifest_fragment;
  std::size_t resolved_memory_bytes_per_rank;
  bool completed_with_warnings;
  std::optional<nlohmann::ordered_json> performance_profile = std::nullopt;
  std::vector<std::filesystem::path> performance_profile_details{};
  std::optional<std::string> performance_profile_sha256 = std::nullopt;
  std::optional<SamStage6FactorProductArtifact> factor_artifact = std::nullopt;
  std::shared_ptr<const sam::distributed::NativeCheckpointV1Receipt> native_checkpoint = nullptr;
};

struct SamStage6ProductRunOutcome final {
  SamDistributedCliOutcome command_outcome;
  SamStage6ProductRunArtifacts artifacts;
};

/// Shared product assembly for local and generic-MPI commands.
class SamDistributedProductRuntime final : public SamDistributedCliRuntime {
 public:
  explicit SamDistributedProductRuntime(
      SamDistributedProductRuntimeOptions options);
  ~SamDistributedProductRuntime() override;
  SamDistributedProductRuntime(SamDistributedProductRuntime &&) noexcept;
  SamDistributedProductRuntime &operator=(
      SamDistributedProductRuntime &&) noexcept;
  SamDistributedProductRuntime(const SamDistributedProductRuntime &) = delete;
  SamDistributedProductRuntime &operator=(
      const SamDistributedProductRuntime &) = delete;

  std::size_t logical_rank() const noexcept override;
  std::size_t logical_size() const noexcept override;
  void AgreeCommand(std::uint64_t fingerprint) override;
  SamDistributedCliOutcome Execute(
      const SamDistributedCliCommand &command) override;

  /// Additive Stage 6 run/resume entrypoint. Existing Execute behavior and
  /// command defaults are unchanged.
  SamStage6ProductRunOutcome ExecuteStage6Run(
      const SamDistributedCliCommand &command,
      const sam::ResolvedCircuit &resolved_circuit,
      const sam::CircuitIrV2Adaptation &adaptation,
      const sam::distributed::DynamicPartitionSchedule
          *dynamic_partition_schedule = nullptr);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sam::app

#endif  // SAM_APP_SAM_DISTRIBUTED_PRODUCT_RUNTIME_H_
