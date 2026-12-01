#ifndef SAM_APP_SAM_STAGE6_PRODUCT_SERVICE_H_
#define SAM_APP_SAM_STAGE6_PRODUCT_SERVICE_H_

#include "app/sam_distributed_product_runtime.h"
#include "app/sam_stage6_product_options.h"
#include "contracts/circuit_ir.h"
#include "contracts/sha256.h"
#include "distributed/dynamic_partition_program.h"
#include "distributed/mps_output_policy.h"
#include "experiment/stage6_result_bundle.h"

#include "json.hpp"

#include <mpi.h>

#include <cstddef>
#include <filesystem>
#include <optional>

namespace sam::app {

/// Complete fresh-run input for the shared Stage 6 product service.
struct SamStage6ProductRequest final {
  CircuitIR circuit;
  nlohmann::ordered_json partition_document;
  std::filesystem::path checkpoint_root;
  std::optional<std::size_t> memory_bytes_per_rank;
  std::optional<std::size_t> scheduler_allocation_limit_bytes;
  SamStage6RetentionOptions retention;
  std::optional<std::size_t> norm_every_layers;
  std::optional<std::filesystem::path> platform_validation;
  nlohmann::ordered_json source_manifest;
  nlohmann::ordered_json run_manifest;
  std::filesystem::path result_directory;
  std::filesystem::path shared_work_parent;
  std::optional<distributed::DynamicPartitionSchedule>
      dynamic_partition_schedule;
  bool performance_profile_enabled = false;
  distributed::DistributedRunGate *gate = nullptr;
  std::optional<sam::platform::ThreadRuntimePreflightPaths>
      thread_runtime_preflight = std::nullopt;
#if defined(SAM_LAYER12_LOCAL_EXECUTOR_DIAGNOSTICS) && \
    SAM_LAYER12_LOCAL_EXECUTOR_DIAGNOSTICS == 1
  distributed::DistributedRunObserver *observer = nullptr;
  const distributed::DistributedWithinBlockGateTestHooks
      *within_block_hooks = nullptr;
#endif
  sam::benchmark::PerformanceProfileRecorder *performance_profile = nullptr;
  const SamDistributedExecutionExtension *execution_extension = nullptr;
  /// Controls intermediate snapshots only; FINAL is always published.
  distributed::MpsOutputPolicy mps_output = distributed::MpsOutputPolicy::kFull;
  std::size_t mps_every_layers = 0;
  sam::distributed::DistributedFinalStateConsumer final_state_consumer{};
  bool checkpoint_strict_readback = false;
};

struct SamStage6ProductResult final {
  Stage6RunStatus status;
  std::size_t compiled_layer_receipt_count;
  std::filesystem::path result_directory;
  std::size_t resolved_memory_bytes_per_rank;
  /// Only the publishing rank owns the transaction-scoped verification token.
  std::optional<VerifiedStage6BundleReceipt> verified_bundle = std::nullopt;
  Sha256Digest bundle_manifest_sha256{};
};

/// Executes the existing Stage 6 runner and publishes exactly one formal bundle.
SamStage6ProductResult RunAndPublishStage6Product(
    const SamStage6ProductRequest &request, MPI_Comm world,
    SamDistributedProductMode mode,
    SamDistributedProductBackendBuilder &backend_builder);

}  // namespace sam::app

#endif  // SAM_APP_SAM_STAGE6_PRODUCT_SERVICE_H_
