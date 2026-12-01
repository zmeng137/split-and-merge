#include "benchmark/profiled_external_call.h"
#include "app/sam_distributed_product_runtime.h"
#include "app/sam_complete_product_runtime.h"
#include "app/async_layer_scalar_writer.h"
#include "app/sam_distributed_execution_extension.h"
#include "app/sam_factor_product_execution.h"
#include "distributed/factor_completed_run_checkpoint.h"
#include "distributed/native_resident_flow.h"
#include "benchmark/compute_probe.h"

#include "app/sam_product_recovery_placement.h"
#include "distributed/physical_axis_recovery_placement.h"

#include "benchmark/performance_profile.h"
#include "platform/manual_rank_thread_budget.h"
#include "platform/worker_cpu_affinity.h"
#include "contracts/circuit_ir.h"
#include "contracts/sha256.h"
#include "contracts/strict_json.h"
#include "distributed/distributed_checkpoint.h"
#include "distributed/distributed_checkpoint_v2.h"
#include "distributed/distributed_circuit_runner.h"
#include "distributed/distributed_runner_contracts.h"
#include "distributed/dynamic_partition_program.h"
#include "distributed/process_group_placement.h"
#include "distributed/profiling_collective_transport.h"
#include "distributed/product_adaptive_occurrence_executor.h"
#include "experiment/circuit_ir_v2_adapter.h"
#include "experiment/circuit_materializer.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"
#include "platform/generic_mpi_runtime_profile.h"
#include "platform/linux_process_memory_telemetry.h"
#include "platform/mpi_collective_transport.h"
#include "platform/mpi_distributed_checkpoint_io.h"
#include "platform/runtime_memory_budget.h"
#include "platform/thread_runtime_preflight.h"
#if !defined(SAM_PRODUCT_RUNTIME_DISABLE_DENSE_VALIDATION)
#include "reference/dense_statevector.h"
#endif
#include "resource/adaptive_core_svd_policy.h"
#include "resource/checked_arithmetic.h"
#include "resource/resource_inventory.h"
#if !defined(SAM_PRODUCT_RUNTIME_DISABLE_DENSE_VALIDATION)
#include "validation/distributed_mps_dense_overlap.h"
#endif

#include "json.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>
#include <unistd.h>

namespace sam::app {
namespace {

// MPI and state access stay on the main thread. The worker only writes copied
// scalar records; Finish joins it before the final result can be published.
class RuntimeScalarObserver final
    : public sam::distributed::DistributedRunScalarObserver {
 public:
  bool Prepare(std::size_t layers, std::size_t truncations) noexcept override {
    try {
      writer_ = std::make_unique<AsyncLayerScalarWriter>(
          layers, [](std::string_view text) {
            if (std::fwrite(text.data(), 1, text.size(), stderr) != text.size() ||
                std::fflush(stderr) != 0) {
              throw std::runtime_error("cannot write layer scalar records");
            }
          }, truncations);
      return true;
    } catch (...) { return false; }
  }
  bool OnCompletedLayer(const sam::distributed::LayerScalarRecord& record,
      const sam::distributed::TruncationJournalRecord* events,
      std::size_t count) noexcept override {
    return writer_ && writer_->Append(record, events, count);
  }
  bool healthy() const noexcept override {
    return writer_ && writer_->healthy();
  }
  bool Finish() noexcept override {
    try {
      if (!writer_) return false;
      writer_->Finish();
      return true;
    } catch (...) { return false; }
  }
 private:
  std::unique_ptr<AsyncLayerScalarWriter> writer_;
};

constexpr std::uint64_t kFnvOffset = UINT64_C(1469598103934665603);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);
#if defined(SAM_PRODUCT_RUNTIME_RESOURCES_TEST_HOOKS) && \
    SAM_PRODUCT_RUNTIME_RESOURCES_TEST_HOOKS == 1
bool g_product_runtime_transport_construction_started = false;
#endif
void HashByte(std::uint64_t *hash, const std::uint8_t value) noexcept {
  *hash ^= value;
  *hash *= kFnvPrime;
}

void HashWord(std::uint64_t *hash, const std::uint64_t value) noexcept {
  for (unsigned shift = 0; shift != 64; shift += 8) {
    HashByte(hash, static_cast<std::uint8_t>(value >> shift));
  }
}

void HashString(std::uint64_t *hash, const std::string &value) noexcept {
  HashWord(hash, value.size());
  for (const unsigned char byte : value) HashByte(hash, byte);
}

std::uint64_t TextFingerprint(const std::string &domain,
                              const std::string &value) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, domain);
  HashString(&hash, value);
  return hash;
}

void RequireMpi(const int status, const char *message) {
  if (status != MPI_SUCCESS) throw sam::local::InternalFault(message);
}

sam::CircuitIR ReadCircuit(MPI_Comm world, const std::string &path) {
  const auto bytes = ReadAgreedProductBytes(world, path);
  const std::string text(bytes.begin(), bytes.end());
  return sam::ParseAndValidateCircuitIR(sam::ParseStrictJson(text));
}

std::vector<sam::distributed::DistributedPartitionBlockInput> ReadPartition(
    MPI_Comm world, const std::string &path) {
  const auto bytes = ReadAgreedProductBytes(world, path);
  const std::string text(bytes.begin(), bytes.end());
  const auto input = sam::ParseStrictJson(text);
  std::vector<sam::distributed::DistributedPartitionBlockInput> blocks;
  const auto &rows = input.at("blocks");
  blocks.reserve(rows.size());
  for (const auto &row : rows) {
    blocks.push_back({row.at("block_id").get<std::size_t>(),
                      row.at("physical_site_ids")
                          .get<std::vector<std::size_t>>()});
  }
  return blocks;
}

std::array<std::size_t, 2> ProcessGrid(const std::size_t ranks) {
  if (ranks == 0) throw sam::local::LocalInputError("rank count is zero");
  std::size_t rows = 1;
  while ((rows + 1) <= ranks / (rows + 1)) ++rows;
  while (rows > 1 && ranks % rows != 0) --rows;
  return {rows, ranks / rows};
}

std::vector<std::size_t> IdentityRanks(const std::size_t ranks) {
  std::vector<std::size_t> result(ranks);
  std::iota(result.begin(), result.end(), std::size_t{0});
  return result;
}

sam::platform::RankThreadBudget ConservativeThreadBudget() noexcept {
  return {0, 1, 0, 0, 0, false, UINT64_C(1)};
}

using CollectiveThreadSelection =
    sam::platform::RankThreadBudgetSelection;

sam::platform::ThreadBudgetSelection ToDecisionSelection(
    const CollectiveThreadSelection &selection) {
  return {{selection.budget.blas_threads,
           selection.budget.panel_compute_workers,
           selection.budget.fully_local_workers,
           selection.budget.progress_threads},
          selection.requested_mode,
          selection.status,
          selection.selection_identity,
          selection.reason,
          selection.catalog_sha256,
          selection.manual_threads,
          selection.fallback_threads};
}

std::string ThreadSelectionAuthorityText(
    const CollectiveThreadSelection &selection) {
  nlohmann::ordered_json value = nlohmann::ordered_json::object();
  value["blas_threads"] = selection.budget.blas_threads;
  value["panel_compute_workers"] = selection.budget.panel_compute_workers;
  value["fully_local_workers"] = selection.budget.fully_local_workers;
  value["progress_threads"] = selection.budget.progress_threads;
  value["local_affinity_disjoint"] =
      selection.budget.local_affinity_disjoint;
  value["requested_mode"] = static_cast<int>(selection.requested_mode);
  value["status"] = static_cast<int>(selection.status);
  value["selection_identity"] = selection.selection_identity;
  value["reason"] = selection.reason;
  value["catalog_sha256"] = selection.catalog_sha256.has_value()
                                ? nlohmann::ordered_json(
                                      *selection.catalog_sha256)
                                : nlohmann::ordered_json(nullptr);
  value["manual_threads"] = selection.manual_threads.has_value()
                                ? nlohmann::ordered_json(
                                      *selection.manual_threads)
                                : nlohmann::ordered_json(nullptr);
  value["fallback_threads"] = selection.fallback_threads.has_value()
                                  ? nlohmann::ordered_json(
                                        *selection.fallback_threads)
                                  : nlohmann::ordered_json(nullptr);
  return value.dump();
}

void RequireSameThreadSelectionAuthority(
    const MPI_Comm world, const CollectiveThreadSelection &local) {
  int rank = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommRank,
        sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
        [&]() noexcept { return MPI_Comm_rank(world, &rank); }),
             "MPI_Comm_rank(thread authority) failed");
  std::optional<std::string> local_text;
  try {
    local_text.emplace(ThreadSelectionAuthorityText(local));
  } catch (const std::exception &) {
  }
  const int local_encoded = local_text.has_value() ? 1 : 0;
  int all_encoded = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
        [&]() noexcept { return MPI_Allreduce(&local_encoded, &all_encoded, 1, MPI_INT, MPI_MIN,
                           world); }),
             "MPI_Allreduce(thread authority encoding) failed");
  if (all_encoded != 1) {
    throw sam::local::InternalFault(
        "product thread authority encoding failed");
  }
  std::uint64_t root_size = rank == 0 ? local_text->size() : 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBcast,
        sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
        [&]() noexcept { return MPI_Bcast(&root_size, 1, MPI_UINT64_T, 0, world); }),
             "MPI_Bcast(thread authority size) failed");
  if (root_size > 1U << 20U ||
      root_size > std::numeric_limits<std::size_t>::max()) {
    throw sam::local::InternalFault("thread authority is too large");
  }
  std::optional<std::string> root_text;
  try {
    root_text.emplace(static_cast<std::size_t>(root_size), '\0');
    if (rank == 0) *root_text = *local_text;
  } catch (const std::exception &) {
  }
  const int local_allocated = root_text.has_value() ? 1 : 0;
  int all_allocated = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
        [&]() noexcept { return MPI_Allreduce(&local_allocated, &all_allocated, 1, MPI_INT,
                           MPI_MIN, world); }),
             "MPI_Allreduce(thread authority allocation) failed");
  if (all_allocated != 1) {
    throw sam::local::ResourceLimit(
        "product thread authority allocation failed");
  }
  if (root_size != 0) {
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBcast,
        sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
        [&]() noexcept { return MPI_Bcast(root_text->data(), static_cast<int>(root_size),
                         MPI_CHAR, 0, world); }),
               "MPI_Bcast(thread authority) failed");
  }
  const int local_same = *local_text == *root_text ? 1 : 0;
  int all_same = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
        [&]() noexcept { return MPI_Allreduce(&local_same, &all_same, 1, MPI_INT, MPI_MIN,
                           world); }),
             "MPI_Allreduce(thread authority agreement) failed");
  if (all_same != 1) {
    throw sam::local::InternalFault(
        "product ranks disagree on thread selection authority");
  }
}

CollectiveThreadSelection CollectiveThreadBudget(
    MPI_Comm world, const sam::platform::RankThreadBudgetSelection &local) {
  RequireSameThreadSelectionAuthority(world, local);
  const std::array<std::uint64_t, 6> local_words{
      local.budget.affinity_cpu_count, local.budget.blas_threads,
      local.budget.panel_compute_workers,
      local.budget.fully_local_workers, local.budget.progress_threads,
      local.budget.local_affinity_disjoint ? 1U : 0U};
  std::array<std::uint64_t, 6> common_words{};
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
        [&]() noexcept { return MPI_Allreduce(local_words.data(), common_words.data(),
                           static_cast<int>(common_words.size()),
                           MPI_UINT64_T, MPI_MIN, world); }),
             "MPI_Allreduce(product thread budget) failed");
  const bool unknown_affinity =
      common_words[0] == 0 && common_words[1] == 1 &&
      common_words[2] == 0 && common_words[3] == 0 &&
      common_words[5] == 0;
  const bool bounded_affinity =
      common_words[0] != 0 && common_words[1] != 0 &&
      common_words[1] <= common_words[0] &&
      common_words[2] < common_words[0] &&
      common_words[3] < common_words[0];
  if (common_words[0] > std::numeric_limits<std::size_t>::max() ||
      (!unknown_affinity && !bounded_affinity) || common_words[4] != 0 ||
      common_words[5] > 1) {
    throw sam::local::InternalFault(
        "product thread budget is not representable");
  }
  sam::platform::RankThreadBudget common{
      static_cast<std::size_t>(common_words[0]),
      static_cast<std::size_t>(common_words[1]),
      static_cast<std::size_t>(common_words[2]),
      static_cast<std::size_t>(common_words[3]),
      static_cast<std::size_t>(common_words[4]), common_words[5] != 0, 0};
  std::uint64_t fingerprint = kFnvOffset;
  HashString(&fingerprint, "sam.product-runtime.thread-budget.v1");
  for (const auto word : common_words) HashWord(&fingerprint, word);
  common.fingerprint = fingerprint == 0 ? UINT64_C(1) : fingerprint;
  return {common,
          local.requested_mode,
          local.status,
          local.selection_identity,
          local.reason,
          local.catalog_sha256,
          local.manual_threads,
          local.fallback_threads};
}

std::uint64_t ProductRuntimeFingerprint(
    const std::size_t ranks, const std::size_t memory_bytes_per_rank,
    const sam::platform::RankThreadBudget &thread_budget,
    const std::string &provider_identity,
    const std::string &validation_identity) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.product-runtime.collective-profile.v1");
  HashWord(&hash, ranks);
  HashWord(&hash, memory_bytes_per_rank);
  HashWord(&hash, thread_budget.fingerprint);
  HashString(&hash, provider_identity);
  HashString(&hash, validation_identity);
  return hash;
}

using RuntimeResources = CompleteRuntimeResources;

void BuildLegacyRuntimeResources(
    const std::size_t ranks, const std::size_t budget,
    const sam::platform::RankThreadBudget &thread_budget,
    std::optional<RuntimeResources> *resources) {
  std::vector<sam::resource::NodeResourceCapacityInput> nodes;
  std::vector<sam::resource::ExclusiveRankAllocationInput> allocations;
  nodes.reserve(ranks);
  allocations.reserve(ranks);
  const std::size_t cpu_count =
      std::max<std::size_t>(1, thread_budget.affinity_cpu_count);
  std::vector<std::size_t> cpu_ids(cpu_count);
  std::iota(cpu_ids.begin(), cpu_ids.end(), std::size_t{0});
  for (std::size_t rank = 0; rank < ranks; ++rank) {
    const std::string node = "portable-rank-" + std::to_string(rank);
    nodes.push_back({node, cpu_ids, 0, budget});
    allocations.push_back({rank, node, 0, cpu_ids, 0, budget});
  }
  auto inventory = sam::resource::BuildResourceInventory(
      "sam-product-runtime.inventory.v1",
      sam::resource::ResourceFactSource::kConservativeDefault,
      std::move(nodes));
  auto quota = sam::resource::BuildExclusiveRankQuota(
      inventory, "sam-product-runtime.quota.v1", std::move(allocations));
  sam::resource::ResourceCaps caps{};
  caps.expected_nodes = ranks;
  caps.expected_world_ranks = ranks;
  caps.max_active_ranks = ranks;
  caps.max_compute_threads_per_rank =
      1 + std::max(thread_budget.panel_compute_workers,
                   thread_budget.fully_local_workers);
  caps.max_blas_threads = thread_budget.blas_threads;
  caps.progress_threads = thread_budget.progress_threads;
  caps.ddr_bytes_per_rank = budget;
  // Adaptive execution compares a 1x1 local baseline with the product
  // process-grid distributed route.  A ResourceEnvelope grid override applies
  // to every mapping candidate and would incorrectly reject one of those two
  // valid layouts before the route selector runs.  The distributed grid is
  // still frozen by ProductOccurrencePlanningConfig and revalidated by the
  // fixed-partition schedule against the actual core layout.
  auto envelope =
      sam::resource::ResolveResourceEnvelope(inventory, quota, caps);
  auto placement = sam::distributed::BuildProcessGroupPlacement(
      inventory, quota,
      {kSamProductProcessGroupId, IdentityRanks(ranks)});
  resources->emplace(inventory, quota, envelope, placement);
}

class LegacyCompleteCaps final : public CompleteRuntimeCapsConfigurer {
 public:
  explicit LegacyCompleteCaps(const SamDistributedExecutionExtension* extension)
      : extension_(extension) {}
  void Configure(const resource::ResourceInventory& inventory,
      const resource::ExclusiveRankQuota& quota, resource::ResourceCaps* caps) const override {
    caps->expected_nodes = 2;
    caps->expected_world_ranks = 4;
    for (const auto& node : inventory.nodes())
      caps->expected_ranks_by_node.push_back({node.node_id, 2});
    caps->max_active_ranks = 4;
    if (extension_ != nullptr) extension_->ConfigureResourceCaps(inventory, quota, caps);
  }
 private:
  const SamDistributedExecutionExtension* extension_;
};

sam::resource::AdaptiveCoreSvdPolicyConfig BuildRuntimePolicy() {
  return sam::resource::BuildAdaptiveCoreSvdPolicyConfig(
      {"sam-product-runtime.policy.v1", {9, 10}, {7, 10}, 2, 2, 4096,
       {1, 20},
       {sam::resource::AdaptiveMemoryTelemetryScope::kProcessPeak},
       32, {3, 2}});
}

struct WholePhysicalBlockPlacement final {
  std::size_t shard_id;
  std::size_t block_id;
  std::size_t physical_dimension;
  std::size_t owner_rank;
};

std::vector<WholePhysicalBlockPlacement> BuildWholePhysicalPlacements(
    const std::vector<sam::distributed::DistributedPartitionBlockInput> &blocks,
    const std::size_t ranks) {
  if (ranks == 0) {
    throw sam::local::LocalInputError(
        "product runtime requires at least one logical rank");
  }
  std::vector<WholePhysicalBlockPlacement> result;
  result.reserve(blocks.size());
  std::size_t next_shard = 1;
  for (std::size_t block_ordinal = 0; block_ordinal < blocks.size();
       ++block_ordinal) {
    const auto dimension = sam::local::CheckedPowerOfTwo(
        blocks[block_ordinal].physical_site_ids.size());
    result.push_back({next_shard++, blocks[block_ordinal].block_id, dimension,
                      block_ordinal % ranks});
  }
  return result;
}

std::vector<sam::distributed::DistributedProductShardAssignment>
BuildBootstrapAssignments(
    const std::vector<sam::distributed::DistributedPartitionBlockInput> &blocks,
    const std::size_t ranks) {
  std::vector<sam::distributed::DistributedProductShardAssignment> result;
  for (const auto &placement : BuildWholePhysicalPlacements(blocks, ranks)) {
    result.push_back({placement.shard_id, placement.block_id, 0,
                      placement.physical_dimension, placement.owner_rank});
  }
  return result;
}

sam::distributed::runner::RetentionPolicy RuntimeRetention(
    const SamDistributedCliCommand &command) {
  if (command.retention_kind == "bond-dimension" && command.maximum_bond_dimension)
    return sam::distributed::runner::ToleranceWithCapRetention{0.0,*command.maximum_bond_dimension,true};
  if (command.retention_kind == "full-rank") {
    return sam::distributed::runner::FullRankRetention{};
  }
  if (command.retention_kind == "tolerance-only" &&
      command.truncation_tolerance.has_value()) {
    return sam::distributed::runner::ToleranceOnlyRetention{
        *command.truncation_tolerance};
  }
  if (command.retention_kind == "tolerance-with-cap" &&
      command.truncation_tolerance.has_value() &&
      command.maximum_bond_dimension.has_value()) {
    return sam::distributed::runner::ToleranceWithCapRetention{
        *command.truncation_tolerance, *command.maximum_bond_dimension};
  }
  throw sam::local::LocalInputError("runtime retention controls are incomplete");
}

sam::distributed::runner::NormSchedule RuntimeNormSchedule(
    const SamDistributedCliCommand &command) {
  if (command.norm_every_layers == 0) {
    return sam::distributed::runner::FinalOnly{};
  }
  return sam::distributed::runner::EveryKLayers{command.norm_every_layers};
}

std::uint64_t RunnerConfigurationFingerprint(
    const sam::CircuitIR &circuit,
    const std::vector<sam::distributed::DistributedPartitionBlockInput> &blocks,
    const SamDistributedCliCommand &command,
    const sam::distributed::DynamicPartitionSchedule
        *dynamic_partition_schedule) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.product-runtime.runner-configuration.v1");
  HashString(&hash, circuit.fingerprint);
  HashString(&hash, command.retention_kind);
  HashWord(&hash, command.norm_every_layers);
  if (command.truncation_tolerance) {
    std::uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(*command.truncation_tolerance));
    std::memcpy(&bits, &*command.truncation_tolerance, sizeof(bits));
    HashWord(&hash, bits);
  }
  HashWord(&hash, command.maximum_bond_dimension.value_or(0));
  if (dynamic_partition_schedule != nullptr) {
    HashString(&hash, "sam.dynamic-partition-program.v1");
    HashString(&hash, dynamic_partition_schedule->fingerprint);
  } else {
    for (const auto &block : blocks) {
      HashWord(&hash, block.block_id);
      HashWord(&hash, block.physical_site_ids.size());
      for (const auto site : block.physical_site_ids) HashWord(&hash, site);
    }
  }
  return hash;
}

class RuntimeExecutorFactory final
    : public sam::distributed::DistributedRunOccurrenceExecutorFactory {
 public:
  RuntimeExecutorFactory(
      const sam::resource::ResourceInventory &inventory,
      const sam::resource::ExclusiveRankQuota &quota,
      const sam::resource::ResourceEnvelope &resources,
      const sam::distributed::ProcessGroupPlacement &placement,
      const sam::resource::AdaptiveCoreSvdPolicyConfig &policy,
      sam::distributed::ProductOccurrencePlanningConfig config,
      const sam::distributed::ProcessPeakMemoryTelemetry &telemetry)
      : inventory_(inventory), quota_(quota), resources_(resources),
        placement_(placement), policy_(policy), config_(std::move(config)),
        telemetry_(telemetry) {}

  std::unique_ptr<
      sam::distributed::DistributedLazyPublishingOccurrenceExecutor>
  Build(sam::distributed::FixedPartitionBackendFactory &backends,
        sam::distributed::CollectiveTransport &transport,
        const std::shared_ptr<sam::local::MemoryLedger> &ledger,
        sam::benchmark::PerformanceProfileRecorder
            *performance_profile) override {
    return std::make_unique<
        sam::distributed::ProductAdaptiveOccurrenceExecutor>(
        inventory_, quota_, resources_, backends, placement_, policy_, config_,
        transport, telemetry_, ledger, performance_profile);
  }

 private:
  const sam::resource::ResourceInventory &inventory_;
  const sam::resource::ExclusiveRankQuota &quota_;
  const sam::resource::ResourceEnvelope &resources_;
  const sam::distributed::ProcessGroupPlacement &placement_;
  const sam::resource::AdaptiveCoreSvdPolicyConfig &policy_;
  sam::distributed::ProductOccurrencePlanningConfig config_;
  const sam::distributed::ProcessPeakMemoryTelemetry &telemetry_;
};

class RuntimeCheckpointTargets final
    : public sam::distributed::DistributedRunCheckpointTargets {
 public:
  explicit RuntimeCheckpointTargets(const std::size_t layers)
      : targets_(layers) {}

  void Set(const std::size_t completed_layer,
           std::unique_ptr<sam::distributed::DistributedCheckpointIo> io) {
    if (completed_layer == 0 || completed_layer > targets_.size() || !io) {
      throw sam::local::InternalFault("runtime checkpoint target is invalid");
    }
    targets_[completed_layer - 1] = std::move(io);
  }

  sam::distributed::DistributedCheckpointIo &ForCompletedLayer(
      const std::size_t completed_layer) override {
    if (completed_layer == 0 || completed_layer > targets_.size() ||
        !targets_[completed_layer - 1]) {
      throw sam::local::InternalFault("runtime checkpoint target is missing");
    }
    return *targets_[completed_layer - 1];
  }

 private:
  std::vector<std::unique_ptr<sam::distributed::DistributedCheckpointIo>>
      targets_;
};

std::filesystem::path LayerPath(const std::filesystem::path &root,
                                const std::size_t completed_layer) {
  std::ostringstream name;
  name << "layer-" << std::setw(8) << std::setfill('0') << completed_layer
       << ".samdpc2";
  return root / name.str();
}

std::vector<sam::distributed::DistributedPartitionBlockInput>
BlocksFromHeader(
    const sam::distributed::CanonicalDistributedCheckpointV2Header &header) {
  std::vector<sam::distributed::DistributedPartitionBlockInput> result;
  result.reserve(header.logical_blocks.size());
  for (const auto &block : header.logical_blocks) {
    result.push_back({block.block_id, block.physical_site_ids});
  }
  return result;
}

nlohmann::ordered_json CheckpointReceiptJson(
    const sam::distributed::VerifiedDistributedCheckpointV2Receipt &receipt,
    const std::filesystem::path &path) {
  return {{"path", path.filename().generic_string()},
          {"valid", receipt.valid},
          {"generation", receipt.generation},
          {"request_identity", receipt.request_identity},
          {"total_bytes", receipt.total_bytes},
          {"header_sha256", sam::Sha256Hex(receipt.checksums.header_sha256)},
          {"payload_sha256",
           sam::Sha256Hex(receipt.checksums.payload_sha256)}};
}

nlohmann::ordered_json TruncationJournalJson(
    const std::vector<sam::distributed::TruncationJournalRecord> &journal) {
  nlohmann::ordered_json records = nlohmann::ordered_json::array();
  for (const auto &record : journal) {
    const bool regroup =
        sam::distributed::IsRegroupTruncationOccurrence(
            record.occurrence_ordinal);
    records.push_back(
        {{"layer_ordinal", record.layer_ordinal},
         {"event_kind", regroup ? "partition_regroup" : "cross_block_gate"},
         {"occurrence_ordinal",
          regroup ? record.occurrence_ordinal -
                        sam::distributed::kRegroupTruncationOccurrenceBase
                  : record.occurrence_ordinal},
         {"encoded_occurrence_ordinal", record.occurrence_ordinal},
         {"full_rank", record.full_rank},
         {"retained_rank", record.retained_rank},
         {"relative_discarded_weight", record.relative_discarded_weight},
         {"tolerance_satisfied", record.tolerance_satisfied},
         {"hit_rank_cap", record.hit_rank_cap},
         {"evidence_fingerprint", record.evidence_fingerprint}});
  }
  const auto summary =
      sam::distributed::runner::SummarizeTruncationJournal(journal);
  nlohmann::ordered_json layer_summaries = nlohmann::ordered_json::array();
  for (const auto &layer : summary.layers) {
    layer_summaries.push_back(
        {{"layer_ordinal", layer.layer_ordinal},
         {"event_count", layer.event_count},
         {"survival_amplitude_product", layer.survival_amplitude_product},
         {"estimated_truncation_fidelity",
          layer.estimated_truncation_fidelity},
         {"retained_weight_product", layer.retained_weight_product},
         {"log_retained_weight_product", layer.log_retained_weight_product},
         {"log10_retained_weight_product", layer.log10_retained_weight_product},
         {"retained_weight_product_underflow",
          layer.retained_weight_product_underflow}});
  }
  return {{"schema", "sam.stage6.truncation_journal.v1"},
          {"records", std::move(records)},
          {"layer_summaries", std::move(layer_summaries)},
          {"overall_summary",
           {{"event_count", summary.event_count},
            {"survival_amplitude_product",
             summary.survival_amplitude_product},
            {"estimated_truncation_fidelity",
             summary.estimated_truncation_fidelity},
            {"retained_weight_product", summary.retained_weight_product},
            {"log_retained_weight_product", summary.log_retained_weight_product},
            {"log10_retained_weight_product",
             summary.log10_retained_weight_product},
            {"retained_weight_product_underflow",
             summary.retained_weight_product_underflow}}}};
}

nlohmann::ordered_json NormEvidenceJson(
    const sam::distributed::NormEvidence &evidence) {
  nlohmann::ordered_json value = std::visit(
      [](const auto &record) -> nlohmann::ordered_json {
        using T = std::decay_t<decltype(record)>;
        if constexpr (std::is_same_v<
                          T, sam::distributed::NotEvaluatedForGeneration>) {
          return {{"kind", "NotEvaluatedForGeneration"},
                  {"generation", record.generation}};
        } else if constexpr (std::is_same_v<
                                 T, sam::distributed::VerifiedNormEvidence>) {
          return {{"kind", "VerifiedNormEvidence"},
                  {"generation", record.generation},
                  {"snapshot_fingerprint", record.snapshot_fingerprint},
                  {"arithmetic_fingerprint", record.arithmetic_fingerprint},
                  {"norm2", record.norm2},
                  {"imaginary_residual", record.imaginary_residual}};
        } else {
          return {{"kind", "DerivedNormalizedEvidence"},
                  {"source_generation", record.source_generation},
                  {"normalized_generation", record.normalized_generation},
                  {"measured_pre_normalization_norm2",
                   record.measured_pre_normalization_norm2},
                  {"scale", record.scale},
                  {"anchor_block_id", record.anchor_block_id},
                  {"normalization_fingerprint",
                   record.normalization_fingerprint}};
        }
      },
      evidence);
  return {{"schema", "sam.stage6.norm_evidence.v1"},
          {"evidence", std::move(value)}};
}

nlohmann::ordered_json NormalizationJson(
    const sam::distributed::NormalizationRecord &normalization) {
  nlohmann::ordered_json value = std::visit(
      [](const auto &record) -> nlohmann::ordered_json {
        using T = std::decay_t<decltype(record)>;
        if constexpr (std::is_same_v<
                          T,
                          sam::distributed::NotNormalizedForGeneration>) {
          return {{"kind", "NotNormalizedForGeneration"},
                  {"generation", record.generation}};
        } else {
          return {{"kind", "AppliedNormalizationRecord"},
                  {"source_generation", record.source_generation},
                  {"normalized_generation", record.normalized_generation},
                  {"measured_pre_normalization_norm2",
                   record.measured_pre_normalization_norm2},
                  {"scale", record.scale},
                  {"anchor_block_id", record.anchor_block_id},
                  {"normalization_fingerprint",
                   record.normalization_fingerprint}};
        }
      },
      normalization);
  return {{"schema", "sam.stage6.final_normalization.v1"},
          {"record", std::move(value)}};
}

nlohmann::ordered_json DiagnosticsJson(
    const sam::distributed::ToleranceWarningAnchor &warning) {
  return std::visit(
      [](const auto &record) -> nlohmann::ordered_json {
        using T = std::decay_t<decltype(record)>;
        if constexpr (std::is_same_v<
                          T, sam::distributed::NoToleranceWarningAnchor>) {
          return {{"schema", "sam.stage6.diagnostics.v1"},
                  {"warnings", nlohmann::ordered_json::array()}};
        } else {
          return {{"schema", "sam.stage6.diagnostics.v1"},
                  {"warnings",
                   nlohmann::ordered_json::array(
                       {{{"kind", "tolerance_with_cap_miss"},
                         {"rollback_layer_ordinal",
                          record.rollback_layer_ordinal},
                         {"first_warning_layer_ordinal",
                          record.first_warning_layer_ordinal},
                         {"first_warning_evidence_fingerprint",
                          record.first_warning_evidence_fingerprint}}})}};
        }
      },
      warning);
}

bool HasToleranceWarning(
    const sam::distributed::ToleranceWarningAnchor &warning) noexcept {
  return std::holds_alternative<
      sam::distributed::ToleranceWarningAnchorRecord>(warning);
}

}  // namespace

#if defined(SAM_PRODUCT_RUNTIME_RESOURCES_TEST_HOOKS) && \
    SAM_PRODUCT_RUNTIME_RESOURCES_TEST_HOOKS == 1
void ResetProductRuntimeTransportConstructionForTest() noexcept {
  g_product_runtime_transport_construction_started = false;
}

bool ProductRuntimeTransportConstructionStartedForTest() noexcept {
  return g_product_runtime_transport_construction_started;
}
#endif

class SamDistributedProductRuntime::Impl final {
 public:
  explicit Impl(SamDistributedProductRuntimeOptions options_value)
      : options(std::move(options_value)) {
    if (options.backend_builder == nullptr ||
        options.maximum_mpi_byte_count == 0 ||
        options.checkpoint_readback_tile_bytes == 0) {
      throw std::invalid_argument("product runtime options are incomplete");
    }
    int initialized = 0;
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kInitialized,
        sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
        [&]() noexcept { return MPI_Initialized(&initialized); }), "MPI_Initialized failed");
    if (initialized == 0) {
      throw std::invalid_argument("product runtime requires initialized MPI");
    }
    int rank_value = 0;
    int size_value = 0;
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommRank,
        sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
        [&]() noexcept { return MPI_Comm_rank(options.world, &rank_value); }),
               "MPI_Comm_rank(product runtime) failed");
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSize,
        sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
        [&]() noexcept { return MPI_Comm_size(options.world, &size_value); }),
               "MPI_Comm_size(product runtime) failed");
    if (rank_value < 0 || size_value <= 0) {
      throw std::invalid_argument("product runtime MPI world is invalid");
    }
    rank = static_cast<std::size_t>(rank_value);
    size = static_cast<std::size_t>(size_value);
    if (options.mode == SamDistributedProductMode::kLocalOneRank && size != 1) {
      throw std::invalid_argument(
          "local product runtime requires exactly one MPI rank");
    }
  }

  SamStage6ProductRunOutcome ExecuteRun(
      const SamDistributedCliCommand &command, const bool resume,
      const sam::CircuitLoweringLineage *lowering_lineage,
      const std::string *expected_transport_fingerprint,
      const sam::distributed::DynamicPartitionSchedule
          *dynamic_partition_schedule) {
    auto circuit = ReadCircuit(options.world, command.circuit_path);
    std::optional<sam::distributed::DynamicPartitionSchedule>
        command_dynamic_partition_schedule;
    if (!command.dynamic_partition_schedule_path.empty()) {
      if (!resume || dynamic_partition_schedule != nullptr) {
        throw sam::local::LocalInputError(
            "explicit dynamic partition schedule is only valid for an "
            "otherwise schedule-less resume command");
      }
      const auto bytes = ReadAgreedProductBytes(
          options.world, command.dynamic_partition_schedule_path);
      const std::string text(bytes.begin(), bytes.end());
      command_dynamic_partition_schedule.emplace(
          sam::distributed::ParseDynamicPartitionSchedule(
              sam::ParseStrictJson(text), circuit));
      dynamic_partition_schedule = &*command_dynamic_partition_schedule;
    }
    if (expected_transport_fingerprint != nullptr &&
        circuit.fingerprint != *expected_transport_fingerprint) {
      throw sam::local::LocalInputError(
          "Stage 6 command circuit differs from the authenticated adaptation");
    }
    std::optional<sam::distributed::CanonicalDistributedCheckpointV2Header>
        resume_header;
    std::vector<sam::distributed::DistributedPartitionBlockInput> blocks;
    std::size_t completed_layer = 0;
    if (!resume) {
      blocks = ReadPartition(options.world, command.partition_path);
    }

    const auto memory_resolution =
        sam::platform::ResolveCollectiveRuntimeMemoryBudget(
            options.world, command.memory_bytes_per_rank,
            options.execution_extension == nullptr
                ? sam::platform::RuntimeMemoryReservePolicy::kTenPercent
                : options.execution_extension->MemoryReservePolicy());
    const std::size_t memory_bytes_per_rank =
        memory_resolution.resolved_bytes_per_rank;

    std::optional<sam::platform::CollectiveProductPlatformValidationCandidate>
        validation_candidate;
    if (options.mode == SamDistributedProductMode::kGenericMpi) {
      if (command.platform_validation_path.empty()) {
        throw sam::local::LocalInputError(
            "generic MPI mode requires platform validation");
      }
      validation_candidate.emplace(
          sam::platform::LoadCollectiveProductPlatformValidationCandidate(
              options.world, command.platform_validation_path,
              command.scheduler_allocation_limit_bytes,
              command.memory_bytes_per_rank,
              options.execution_extension == nullptr ? nullptr :
                  options.execution_extension->LiveQualificationVerifier()));
    }

    CompleteProductRuntimePreparation complete;
    auto& prepared_validation = complete.validation;
    auto& profile = complete.profile;
    auto& thread_preflight = complete.thread_preflight;
    auto& thread_selection = complete.thread_selection;
    thread_selection = CollectiveThreadSelection{
        ConservativeThreadBudget(),
        sam::platform::ThreadSelectionMode::kAuto,
        sam::platform::ThreadSelectionStatus::kSafeAffinityFallback,
        "safe-affinity-fallback",
        "runtime-initial-safe-fallback",
        std::nullopt,
        std::nullopt,
        std::size_t{1}};
    const bool complete_context =
        validation_candidate.has_value() &&
        validation_candidate->kind() ==
            sam::platform::ProductPlatformValidationKind::
                kCompleteProductPlatformContext;
    if (options.thread_runtime_preflight.has_value() && !complete_context) {
      throw sam::local::LocalInputError(
          "thread runtime preflight requires a complete platform context");
    }
    if (options.execution_extension != nullptr && !complete_context &&
        !options.execution_extension->AcceptsQualifiedGenericMpi()) {
      throw sam::local::LocalInputError(
          "deployment execution extension requires a complete platform context");
    }
    auto& resources = complete.resources;
    if (complete_context) {
      const LegacyCompleteCaps caps(options.execution_extension);
      PrepareCompleteProductRuntime(options.world, *validation_candidate,
          memory_bytes_per_rank, ProcessGrid(size), options.thread_runtime_preflight,
          options.thread_qualification_catalog, caps, &complete);
    } else {
      // Preserve the legacy memory/profile/resource sequence exactly. The
      // first profile is affinity-only; backend identity is resolved later.
      BuildLegacyRuntimeResources(size, memory_bytes_per_rank,
                                  ConservativeThreadBudget(), &resources);
      const auto affinity_profile =
          sam::platform::DiscoverGenericMpiRuntimeProfile(
              options.world, resources->placement,
              {memory_bytes_per_rank, std::nullopt,
               "sam-product-affinity-probe", "sam-product-affinity-probe"});
      const auto affinity_selection = CollectiveThreadBudget(
          options.world,
          {affinity_profile.thread_budget(),
           sam::platform::ThreadSelectionMode::kAuto,
           sam::platform::ThreadSelectionStatus::kSafeAffinityFallback,
           "safe-affinity-fallback",
           "legacy-affinity-probe",
           std::nullopt,
           std::nullopt,
           std::size_t{1}});
      resources.reset();
      BuildLegacyRuntimeResources(size, memory_bytes_per_rank,
                                  affinity_selection.budget, &resources);
      if (validation_candidate.has_value()) {
        prepared_validation =
            sam::platform::FinalizeProductPlatformValidation(
                options.world, *validation_candidate,
                affinity_selection);
      }
    }
    const auto placement_fingerprint = resources->placement.fingerprint();
    if (options.performance_profile != nullptr) {
      options.performance_profile->SetProcessGroupFingerprint(
          placement_fingerprint);
    }
    std::vector<sam::benchmark::PerformanceProfileSummary> profile_summaries;
    if (command.performance_profile_enabled !=
        (options.performance_profile != nullptr)) {
      throw sam::local::LocalInputError(
          "performance profile request and recorder disagree");
    }
    if (options.performance_profile != nullptr) {
      int allocation_status = 0;
      try {
        profile_summaries.resize(size);
      } catch (const std::bad_alloc &) {
        allocation_status = 1;
      } catch (...) {
        allocation_status = 2;
      }
      int global_allocation_status = 0;
      RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
        [&]() noexcept { return MPI_Allreduce(&allocation_status, &global_allocation_status,
                               1, MPI_INT, MPI_MAX, options.world); }),
                 "MPI_Allreduce(performance profile allocation) failed");
      if (global_allocation_status == 1) {
        throw sam::local::ResourceLimit(
            "performance profile aggregation allocation failed");
      }
      if (global_allocation_status != 0) {
        throw sam::local::InternalFault(
            "performance profile aggregation preparation failed");
      }
    }
#if defined(SAM_PRODUCT_RUNTIME_RESOURCES_TEST_HOOKS) && \
    SAM_PRODUCT_RUNTIME_RESOURCES_TEST_HOOKS == 1
    g_product_runtime_transport_construction_started = true;
#endif
    std::shared_ptr<sam::platform::MpiCollectiveTransport> transport =
        sam::platform::BuildMpiCollectiveTransport(
        options.world, resources->placement, options.maximum_mpi_byte_count,
        options.performance_profile);
    if (!transport) {
      throw sam::local::InternalFault("product process group is unavailable");
    }
    const auto ledger = sam::local::MemoryLedger::Create(
        {memory_bytes_per_rank, memory_bytes_per_rank,
         memory_bytes_per_rank});
    auto backend_bundle = options.backend_builder->Build(
        command, prepared_validation, *transport, resources->placement,
        ledger, options.performance_profile);
    if (options.execution_extension != nullptr) {
      options.execution_extension->ConfigureBackendFactory(
          backend_bundle.factory, *transport);
    }
    if (backend_bundle.provider_identity.empty() ||
        backend_bundle.backend_build_identity.empty() ||
        backend_bundle.validation_identity.empty()) {
      throw sam::local::InternalFault(
          "product backend identity bundle is incomplete");
    }
    if (thread_preflight.has_value()) {
      thread_preflight->RequireBackendIdentities(
          backend_bundle.provider_identity,
          backend_bundle.backend_build_identity,
          backend_bundle.validation_identity);
    }
    if (!complete_context) {
      profile.emplace(sam::platform::DiscoverGenericMpiRuntimeProfile(
          options.world, resources->placement,
          {memory_bytes_per_rank, std::nullopt,
           backend_bundle.provider_identity,
           backend_bundle.validation_identity}));
      thread_selection = CollectiveThreadBudget(
          options.world, sam::platform::ResolvePrequalifiedRankThreadBudget(
                             *profile, ProcessGrid(size),
                             {sam::platform::ThreadKernelClass::kPzgesvd,
                              sam::platform::ThreadKernelClass::kPzgemm,
                              sam::platform::ThreadKernelClass::
                                  kWithinBlockArithmetic,
                              sam::platform::ThreadKernelClass::kNorm},
                             options.thread_qualification_catalog));
      resources.reset();
      BuildLegacyRuntimeResources(size, memory_bytes_per_rank,
                                  thread_selection.budget, &resources);
    }
    if (options.performance_profile != nullptr) {
      options.performance_profile->SetAffinityCpuCount(
          profile->allowed_cpu_ids().has_value()
              ? profile->allowed_cpu_ids()->size()
              : 0);
    }
    const auto &thread_budget = thread_selection.budget;
    // The agreed context and selection make this predicate job-wide. Rank-local
    // reservation errors must still be agreed before subsequent collectives.
    std::optional<sam::platform::WorkerCpuRoleReservation> worker_cpu_roles;
    if (complete_context &&
        validation_candidate->complete_context().thread_policy().mode == "manual" &&
        thread_selection.requested_mode == sam::platform::ThreadSelectionMode::kManual) {
      int local_valid = 0;
      std::string local_role_error = "rank allocation is missing";
      try {
        const auto &ranks = validation_candidate->complete_context().placement().ranks();
        const auto allocation = std::find_if(
            ranks.begin(), ranks.end(),
            [&](const auto &entry) { return entry.world_rank() == rank; });
        if (allocation != ranks.end()) {
          const auto caller_mask = sam::platform::ReadCurrentThreadCpuMask();
          // The whole gate wave uses scalar Matrix4 kernels and joins all
          // ordinary workers before a backend phase. No numerical pool mask
          // is inferred from an unrelated OpenMP observation.
          worker_cpu_roles =
              sam::platform::SelectManualGateWorkerCpuRoles(
                  true, true, thread_budget.blas_threads,
                  std::max(thread_budget.panel_compute_workers,
                           thread_budget.fully_local_workers),
                  thread_budget.local_affinity_disjoint,
                  profile->allowed_cpu_ids(), allocation->exclusive_cpu_ids(),
                  caller_mask);
          local_valid = 1;
        }
      } catch (const std::exception &error) {
        local_role_error = error.what();
      } catch (...) {
        local_role_error = "unknown CPU role observation failure";
      }
      int all_valid = 0;
      RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
          sam::benchmark::NativeMpiOperation::kAllreduce,
          sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
          [&]() noexcept {
            return MPI_Allreduce(&local_valid, &all_valid, 1, MPI_INT, MPI_MIN,
                                 options.world);
          }), "MPI_Allreduce(manual worker CPU roles) failed");
      if (all_valid != 1) {
        throw sam::local::LocalInputError(
            "manual worker CPU role admission failed: " +
            (local_valid == 1 ? std::string("another rank rejected its roles")
                              : local_role_error));
      }
    }
    if (auto *probe = sam::benchmark::ActiveComputeProbe(); probe != nullptr) {
      const bool matched = profile->allowed_cpu_ids().has_value() &&
          probe->ValidateRankReservation(*profile->allowed_cpu_ids());
      int local_valid = matched ? 1 : 0;
      int all_valid = 0;
      RequireMpi(MPI_Allreduce(&local_valid, &all_valid, 1, MPI_INT, MPI_MIN, options.world),
                 "compute probe reservation agreement failed");
      if (all_valid != 1)
        throw sam::local::LocalInputError("compute probe reservation mismatch across ranks");
    }
    std::optional<nlohmann::ordered_json> thread_decision;
    if (thread_preflight.has_value()) {
      const auto optional_identity = [](const std::string &identity)
          -> std::optional<std::string> {
        return identity.empty() ? std::nullopt
                                : std::optional<std::string>{identity};
      };
      thread_decision.emplace(
          sam::benchmark::BuildThreadDecisionAuthorityJson(
              {ToDecisionSelection(thread_selection),
               thread_budget.affinity_cpu_count,
               thread_budget.local_affinity_disjoint,
               thread_preflight->process_grid(),
               optional_identity(
                   thread_preflight->affinity_layout_sha256()),
               optional_identity(thread_preflight->catalog_schema()),
               optional_identity(
                   thread_preflight->catalog_qualification_identity()),
               optional_identity(
                   thread_preflight->environment_profile_sha256()),
               thread_preflight->environment()}));
    }
    if (resources->placement.fingerprint() != placement_fingerprint ||
        transport->process_group_fingerprint() != placement_fingerprint) {
      throw sam::local::InternalFault(
          "product thread budget changed process-group placement");
    }
    const auto policy = BuildRuntimePolicy();
    auto telemetry = sam::platform::BuildLinuxProcessPeakMemoryTelemetry();
    if (!telemetry) {
      throw sam::local::InternalFault("product telemetry adapter is missing");
    }
    std::unique_ptr<sam::distributed::DistributedCheckpointIo> source_io;
    // Only finalized, collectively authorized platform contexts opt into the
    // POSIX payload writer. Legacy/local runs keep their existing MPI-I/O path.
    const auto checkpoint_payload_backend =
        prepared_validation.formal_product_execution_authorized() &&
                prepared_validation.kind() ==
                    sam::platform::PreparedProductPlatformValidationKind::
                        kCompleteProductPlatformContext
            ? sam::platform::kCompleteProductCheckpointPayloadBackend
            : sam::platform::CheckpointPayloadBackend::kMpiIo;
    if (resume) {
      source_io = sam::platform::BuildMpiDistributedCheckpointIo(
          options.world, resources->placement, command.checkpoint_path,
          options.maximum_mpi_byte_count, options.performance_profile,
          checkpoint_payload_backend);
      if (!source_io) {
        throw sam::local::InternalFault("resume checkpoint I/O is missing");
      }
      // Resume needs the authenticated semantic index for placement planning,
      // not a full payload copy on every rank.  Streaming recovery below owns
      // the only tensor materialization.
      auto inspected =
          sam::distributed::InspectPublishedDistributedCheckpointV2(
              *source_io, *transport, ledger,
              memory_bytes_per_rank);
      resume_header.emplace(std::move(inspected.header));
      blocks = BlocksFromHeader(*resume_header);
      completed_layer = resume_header->identity.completed_layer_count;
    }
    auto runner_configuration = RunnerConfigurationFingerprint(
        circuit, blocks, command, dynamic_partition_schedule);
    std::optional<std::uint64_t> adapted_runner_configuration;
    if (resume &&
        resume_header->identity.runner_configuration_fingerprint !=
            runner_configuration) {
      // sam-job writes the stable direct-v2 Stage 6 adaptation into its
      // checkpoint identity, while its work copy of that circuit is
      // intentionally transient.  Reconstruct that one deterministic form
      // for resume.  Native distributed-CLI checkpoints keep the direct path.
      try {
        auto resolved = sam::MaterializeDirectCircuitIrV2(circuit);
        // Compatibility for checkpoints produced before direct inputs retained
        // their frozen matrices. New direct checkpoints match above already.
        resolved.provenance.erase("frozen_circuit_ir_v2");
        resolved.fingerprint = sam::ComputeResolvedCircuitFingerprint(resolved);
        auto adapted = sam::AdaptResolvedCircuitToV2(resolved).circuit_ir;
        adapted_runner_configuration = RunnerConfigurationFingerprint(
            adapted, blocks, command, dynamic_partition_schedule);
        if (*adapted_runner_configuration ==
            resume_header->identity.runner_configuration_fingerprint) {
          circuit = std::move(adapted);
          runner_configuration = *adapted_runner_configuration;
        }
      } catch (const std::exception &) {
        adapted_runner_configuration.reset();
      }
    }
    if (resume &&
        resume_header->identity.runner_configuration_fingerprint !=
            runner_configuration) {
      throw sam::local::LocalInputError(
          "resume command does not match checkpoint runner configuration: "
          "checkpoint=" +
          std::to_string(
              resume_header->identity.runner_configuration_fingerprint) +
          " command=" + std::to_string(runner_configuration) +
          " adapted=" +
          (adapted_runner_configuration.has_value()
               ? std::to_string(*adapted_runner_configuration)
               : std::string("unavailable")));
    }

    const auto finish_profile = [&](std::uint64_t generation,
                                    const std::filesystem::path& output_root) {
    std::optional<nlohmann::ordered_json> performance_profile;
    std::optional<std::string> performance_profile_sha256;
    std::vector<std::filesystem::path> performance_profile_details;
    if (options.performance_profile != nullptr) {
      using sam::benchmark::PerformanceProfileSummary;
      static_assert(std::is_trivially_copyable_v<PerformanceProfileSummary>);
      static_assert(sizeof(PerformanceProfileSummary) < 16384);
      std::uint64_t job = 0;
      std::filesystem::path detail_root;
      PerformanceProfileSummary local_summary{};
      auto agree_profile_success = [&](int local_ok, const char *message) {
        int all_ok = 0;
        RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
            sam::benchmark::NativeMpiOperation::kAllreduce,
            sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
            [&]() noexcept { return MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, options.world); }), message);
        if (!all_ok) throw sam::local::InternalFault(message);
      };
      int local_ok = 1;
      try {
        job = SamDistributedCliCommandFingerprint(command);
        detail_root = output_root /
            ("profile-generation-" + std::to_string(generation));
        const auto snapshot = options.performance_profile->snapshot();
        const auto detail = sam::benchmark::BuildRankPerformanceDetailJson(snapshot, job, circuit.fingerprint, generation);
        const auto bytes = detail.dump() + "\n";
        std::filesystem::create_directories(detail_root);
        if (std::filesystem::is_symlink(detail_root)) throw std::runtime_error("profile detail directory is a symlink");
        const auto path = detail_root / sam::benchmark::PerformanceProfileDetailFilename(rank);
#if defined(SAM_STAGE6_PRODUCT_TEST_HOOKS) && SAM_STAGE6_PRODUCT_TEST_HOOKS == 1
        const char *fail = std::getenv("SAM_TEST_FAIL_PROFILE_DETAIL_RANK");
        if (fail != nullptr && std::to_string(rank) == fail) throw std::runtime_error("injected rank profile detail failure");
#endif
        std::FILE *file = std::fopen(path.c_str(), "wx");
        if (file == nullptr) throw std::runtime_error("cannot exclusively create rank profile detail");
        bool written = std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size();
        written = (std::fflush(file) == 0) && written;
        written = (::fsync(::fileno(file)) == 0) && written;
        written = (std::fclose(file) == 0) && written;
        if (!written) throw std::runtime_error("cannot finish rank profile detail");
        const auto digest = sam::Sha256Hex(sam::ComputeSha256(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()));
        if (std::filesystem::file_size(path) != bytes.size() || sam::Sha256Hex(sam::ComputeFileSha256(path)) != digest)
          throw std::runtime_error("rank profile detail write verification failed");
        local_summary = sam::benchmark::SummarizePerformanceProfile(snapshot, bytes.size(), digest, generation);
      } catch (...) { local_ok = 0; }
      agree_profile_success(local_ok, "performance profile rank-detail publication failed");
      RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
          sam::benchmark::NativeMpiOperation::kAllgather,
          sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
          [&]() noexcept { return MPI_Allgather(&local_summary, static_cast<int>(sizeof(local_summary)), MPI_BYTE,
              profile_summaries.data(), static_cast<int>(sizeof(local_summary)), MPI_BYTE, options.world); }),
          "MPI_Allgather(performance profile summaries) failed");
      local_ok = 1;
      try {
        auto report = sam::benchmark::BuildCompactPerformanceProfileJson(profile_summaries, job, circuit.fingerprint, thread_decision);
        report["snapshot_boundary"] = "after runner and timing reduction; before rank-detail writing, profile aggregation, Stage6 publication, measurement and final job publication; post-finalize rank receipts contain complete lifetime timings";
        report["aggregation"] = {{"collective", "MPI_Allgather"}, {"collective_calls", 1},
            {"publication_success_agreement_calls", 2},
            {"snapshot_bytes_per_rank", sizeof(local_summary)},
            {"received_bytes_per_rank", sam::local::CheckedMultiply({sizeof(local_summary), size})},
            {"timing_observed", false}, {"timing_omission_reason", "one collective cannot publish its post-call per-rank durations"}};
        const auto bytes = report.dump();
        performance_profile_sha256 = sam::Sha256Hex(sam::ComputeSha256(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()));
        performance_profile.emplace(std::move(report));
        performance_profile_details.reserve(size);
        for (std::size_t r=0; r<size; ++r)
          performance_profile_details.push_back(detail_root / sam::benchmark::PerformanceProfileDetailFilename(r));
      } catch (...) { local_ok = 0; }
      agree_profile_success(local_ok, "performance profile summary construction failed");
    }
      return std::make_tuple(std::move(performance_profile),
          std::move(performance_profile_sha256),std::move(performance_profile_details));
    };
    const auto* factor_execution = options.execution_extension == nullptr ? nullptr
        : options.execution_extension->FactorExecution();
    const int factor_selected = factor_execution != nullptr ? 1 : 0;
    int factor_minimum = 0, factor_maximum = 0;
    RequireMpi(MPI_Allreduce(&factor_selected, &factor_minimum, 1, MPI_INT,
                            MPI_MIN, options.world), "factor representation agreement failed");
    RequireMpi(MPI_Allreduce(&factor_selected, &factor_maximum, 1, MPI_INT,
                            MPI_MAX, options.world), "factor representation agreement failed");
    if (factor_minimum != factor_maximum)
      throw sam::local::LocalInputError("product representation differs across ranks");
    if (factor_execution != nullptr) {
      std::optional<std::filesystem::path> factor_root;
      int local_ready = 1;
      std::exception_ptr failure;
      try {
        factor_root.emplace(command.checkpoint_root);
        if (resume || lowering_lineage == nullptr || dynamic_partition_schedule == nullptr)
          throw sam::local::LocalInputError("factor product requires a fresh Stage6 dynamic circuit");
        if (factor_root->empty() || !std::filesystem::is_directory(*factor_root))
          throw sam::local::LocalInputError("factor checkpoint root must already exist");
        options.execution_extension->ValidateRunInput(
            command, circuit, blocks, dynamic_partition_schedule, nullptr);
      } catch (...) { local_ready = 0; failure = std::current_exception(); }
      int all_ready = 0;
      RequireMpi(MPI_Allreduce(&local_ready, &all_ready, 1, MPI_INT, MPI_MIN,
                              options.world), "factor source preparation agreement failed");
      if (!all_ready) {
        if (failure) std::rethrow_exception(failure);
        throw sam::local::LocalInputError("another rank rejected the factor product source");
      }
      auto factor_result = factor_execution->ExecuteFactorRun({
          command, circuit, blocks, dynamic_partition_schedule, lowering_lineage,
          prepared_validation, transport, ledger, resources->placement,
          backend_bundle, thread_budget,
          worker_cpu_roles ? &*worker_cpu_roles : nullptr,
          memory_bytes_per_rank, options.maximum_mpi_byte_count,
          options.checkpoint_readback_tile_bytes, checkpoint_payload_backend,
          options.performance_profile, *factor_root, options.world});
      // Completion is represented by an actual private publication, not a flag
      // or an empty dense artifact. Stage6 independently binds its saved bytes.
      local_ready = 1;
      try {
        const auto& artifact = factor_result.artifacts.factor_artifact;
        if (!artifact || !artifact->publication ||
            &artifact->input.publication.get() != artifact->publication.get() ||
            factor_result.command_outcome.exit_code != 0 ||
            factor_result.artifacts.compiled_execution.size() != circuit.layers.size() ||
            factor_result.artifacts.final_checkpoint != *factor_root / "FINAL.samfpc1" ||
            artifact->input.completion_journal != *factor_root / "FINAL.samfcj1" ||
            !factor_result.artifacts.layer_checkpoints.empty())
          throw sam::local::InternalFault("factor executor did not return its actual final publication pair");
      } catch (...) { local_ready = 0; failure = std::current_exception(); }
      RequireMpi(MPI_Allreduce(&local_ready, &all_ready, 1, MPI_INT, MPI_MIN,
                              options.world), "factor completion agreement failed");
      if (!all_ready) {
        if (failure) std::rethrow_exception(failure);
        throw sam::local::InternalFault("another rank rejected factor completion");
      }
      auto& artifacts = factor_result.artifacts;
      std::tie(artifacts.performance_profile, artifacts.performance_profile_sha256,
               artifacts.performance_profile_details) = finish_profile(
          artifacts.factor_artifact->publication->checkpoint().generation(), *factor_root);
      return factor_result;
    }
    auto retention = RuntimeRetention(command);
    auto norm_schedule = RuntimeNormSchedule(command);
    sam::distributed::ProductOccurrencePlanningConfig planning{
        ProcessGrid(size), {32, 32}, IdentityRanks(size), 0, 4096,
        std::nullopt,
        command.retention_kind == "full-rank"
            ? sam::distributed::DistributedPublicationClass::kExactPublishable
            : sam::distributed::DistributedPublicationClass::
                  kCertifiedTruncatedPublishable};
    if (command.retention_kind == "bond-dimension") {
      planning.truncation = sam::local::TruncationConfig{*command.maximum_bond_dimension,0.0,true};
    } else if (command.retention_kind == "tolerance-only") {
      planning.tolerance_only_reference = command.truncation_tolerance;
    } else if (command.retention_kind == "tolerance-with-cap") {
      planning.truncation = sam::local::TruncationConfig{
          *command.maximum_bond_dimension, *command.truncation_tolerance};
    }
    RuntimeExecutorFactory executor_factory(
        resources->inventory, resources->quota, resources->envelope,
        resources->placement, policy, std::move(planning), *telemetry);

    std::optional<sam::distributed::RecoveryPlacementPlan> recovery;
    std::optional<sam::distributed::DistributedRunSource> source;
    const auto prepare_source = [&] {
      if (options.execution_extension != nullptr) {
        options.execution_extension->ValidateRunInput(
            command, circuit, blocks, dynamic_partition_schedule,
            resume_header ? &*resume_header : nullptr);
      }
      if (resume) {
        recovery.emplace(options.execution_extension != nullptr
            ? options.execution_extension->BuildRecoveryPlacement(
                  *resume_header, options.checkpoint_readback_tile_bytes)
            : sam::distributed::BuildPhysicalAxisRecoveryPlacement(
                  *resume_header, size,
                  resources->placement.process_group_id(),
                  memory_bytes_per_rank,
                  options.checkpoint_readback_tile_bytes));
        source.emplace(sam::distributed::DistributedResumeRunSource{
            source_io.get(), &*recovery});
      } else {
        const auto partition_fingerprint =
            sam::distributed::ComputeDistributedBootstrapPartitionFingerprint(
                circuit.fingerprint, 0, blocks);
        auto assignments = options.execution_extension != nullptr
            ? options.execution_extension->BuildBootstrapPlacement(blocks)
            : BuildBootstrapAssignments(blocks, size);
        source.emplace(sam::distributed::DistributedBootstrapRunSource{
            {partition_fingerprint, 0, circuit.fingerprint, blocks},
            {resources->placement.process_group_id(), IdentityRanks(size),
             std::move(assignments)}});
      }
    };
    if (options.execution_extension == nullptr) {
      prepare_source();
    } else {
      int local_ready = 1;
      try {
        prepare_source();
      } catch (const std::exception&) {
        local_ready = 0;
      }
      int all_ready = 0;
      RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
          sam::benchmark::NativeMpiOperation::kAllreduce,
          sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
          [&]() noexcept { return MPI_Allreduce(
              &local_ready, &all_ready, 1, MPI_INT, MPI_MIN, options.world); }),
          "MPI_Allreduce(deployment source preparation) failed");
      if (all_ready != 1) {
        throw sam::local::LocalInputError(
            "deployment rejected run input or source placement on one or more ranks");
      }
    }

    const std::filesystem::path output_root =
        resume ? std::filesystem::path(command.checkpoint_path).parent_path()
               : std::filesystem::path(command.checkpoint_root);
    if (output_root.empty() || !std::filesystem::is_directory(output_root)) {
      throw sam::local::LocalInputError(
          "checkpoint root must be an existing directory");
    }
    RuntimeCheckpointTargets layer_targets(circuit.layers.size());
    for (std::size_t layer = completed_layer + 1;
         layer <= circuit.layers.size(); ++layer) {
      if (!sam::distributed::PublishesLayerCheckpoint(command.mps_output,
          command.mps_every_layers, layer, circuit.layers.size())) continue;
      layer_targets.Set(
          layer, sam::platform::BuildMpiDistributedCheckpointIo(
                     options.world, resources->placement,
                     LayerPath(output_root, layer),
                     options.maximum_mpi_byte_count,
                     options.performance_profile, checkpoint_payload_backend));
    }
    auto final_io = sam::platform::BuildMpiDistributedCheckpointIo(
        options.world, resources->placement, output_root / "FINAL.samdpc2",
        options.maximum_mpi_byte_count, options.performance_profile,
        checkpoint_payload_backend);
    if (!final_io) {
      throw sam::local::InternalFault("final checkpoint I/O is missing");
    }

    const auto capability = TextFingerprint(
        "sam.product-runtime.capability.v1",
        backend_bundle.provider_identity + ":" +
            backend_bundle.validation_identity);
    // GenericMpiRuntimeProfile::fingerprint() deliberately identifies one
    // rank-local affinity view.  Runner configuration and checkpoint
    // provenance instead require one rank-independent product identity.
    const auto runtime_fingerprint = ProductRuntimeFingerprint(
        size, memory_bytes_per_rank, thread_budget,
        backend_bundle.provider_identity, backend_bundle.validation_identity);
    sam::distributed::DistributedRunOptions run_options{
        std::move(*source),
        std::move(retention),
        std::move(norm_schedule),
        {capability,
         TextFingerprint("sam.product-runtime.route.v1", "adaptive"),
         TextFingerprint("sam.product-runtime.memory.v1",
                         std::to_string(memory_bytes_per_rank)),
         TextFingerprint("sam.product-runtime.publication.v1", "samdpc2"),
         1},
        {4096, thread_budget.panel_compute_workers,
         thread_budget.fully_local_workers, 2,
         UINT64_C(0x5354414745357000)},
        {{64, 64, 1.0e-13, 1.0e-13}, false},
        &executor_factory,
        &layer_targets,
        ledger,
        runner_configuration,
         runtime_fingerprint,
         static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()),
         options.checkpoint_readback_tile_bytes,
         options.observer,
         lowering_lineage};
    RuntimeScalarObserver scalar_observer;
    run_options.mps_output = command.mps_output;
    run_options.mps_every_layers = command.mps_every_layers;
    run_options.scalar_output_enabled = true;
    run_options.scalar_observer = rank == 0 ? &scalar_observer : nullptr;
    run_options.layer_executor_options.hard_memory_budget_bytes_per_rank =
        memory_bytes_per_rank;
    // Runtime-owned immutable roles outlive Run() and all joined workers.
    run_options.layer_executor_options.worker_cpu_roles =
        worker_cpu_roles ? &*worker_cpu_roles : nullptr;
    if (dynamic_partition_schedule != nullptr) {
      run_options.dynamic_partition_schedule = dynamic_partition_schedule;
      run_options.regroup_memory_bytes_per_rank =
          memory_bytes_per_rank;
      run_options.regroup_transfer_tile_elements = std::max<std::size_t>(
          1, options.maximum_mpi_byte_count / sizeof(sam::Complex));
    }
    std::unique_ptr<sam::distributed::PersistentRegroupTaskExecutor>
        regroup_executor;
    if (options.execution_extension != nullptr) {
      run_options.layer_executor_options.native_contained_layer_executor =
          options.execution_extension->BuildNativeContainedLayerExecutor(
              options.world, prepared_validation, *transport,
              resources->inventory, resources->quota, resources->placement, ledger);
      run_options.native_resident_flow = std::dynamic_pointer_cast<
          sam::distributed::NativeResidentFlowExecutor>(
              run_options.layer_executor_options.native_contained_layer_executor);
      if (!run_options.native_resident_flow) {
        regroup_executor = options.execution_extension->BuildRegroupExecutor(
            options.world, command, prepared_validation, *transport,
            resources->inventory, resources->quota, resources->placement,
            ledger, options.performance_profile);
        if (!regroup_executor) {
          throw sam::local::InternalFault("deployment did not create its executor");
        }
        run_options.regroup_task_executor = regroup_executor.get();
      }
    }
    run_options.performance_profile =
        options.performance_profile;
    if (run_options.native_resident_flow) {
      run_options.native_final_checkpoint_directory =
          std::filesystem::absolute(output_root / "FINAL.native");
      run_options.final_state_consumer = options.final_state_consumer;
      run_options.native_checkpoint_options.maximum_metadata_bytes =
          std::max<std::size_t>(4096, memory_bytes_per_rank / 32);
      run_options.native_checkpoint_options.strict_readback =
          options.checkpoint_strict_readback;
    }
    run_options.gate = options.gate;
#if defined(SAM_LAYER12_LOCAL_EXECUTOR_DIAGNOSTICS) && \
    SAM_LAYER12_LOCAL_EXECUTOR_DIAGNOSTICS == 1 &&                  \
    defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
    run_options.layer_executor_options.within_block_test_hooks =
        options.within_block_hooks;
#endif
    std::optional<sam::distributed::ProfilingCollectiveTransport>
        profiling_transport;
    sam::distributed::CollectiveTransport *runner_transport = transport.get();
    if (options.performance_profile != nullptr) {
      profiling_transport.emplace(*transport, *options.performance_profile);
      runner_transport = &*profiling_transport;
    }
    const auto runner_started = std::chrono::steady_clock::now();
    sam::benchmark::ScopedPerformanceRegion runner_profile(
        options.performance_profile, sam::benchmark::PerformanceRegion::kRunner);
    auto result = sam::distributed::RunDistributedCircuit(
        circuit, run_options, backend_bundle.factory, *runner_transport,
        *final_io);
    runner_profile.End();
    const double local_runner_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      runner_started)
            .count();
    double rank_max_runner_seconds = local_runner_seconds;
    if (lowering_lineage != nullptr) {
      sam::benchmark::ScopedPerformanceRegion timing_reduction_profile(
          options.performance_profile,
          sam::benchmark::PerformanceRegion::kRunnerTimingReduction);
      RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
        [&]() noexcept { return MPI_Allreduce(&local_runner_seconds, &rank_max_runner_seconds,
                               1, MPI_DOUBLE, MPI_MAX, options.world); }),
                 "MPI_Allreduce(Stage 6 runner timing) failed");
    }
    auto [performance_profile, performance_profile_sha256, performance_profile_details] =
        finish_profile(result.state().state_generation(), output_root);
    std::ostringstream summary;
    summary << "SAM_OK status=FINAL_NORMALIZED completed_layers="
            << result.completed_layer_count()
            << " generation=" << result.state().state_generation()
            << " ranks=" << size;
    std::vector<std::filesystem::path> layer_paths;
    layer_paths.reserve(result.layer_receipts().size());
    for (std::size_t layer = completed_layer + 1;
         layer <= result.completed_layer_count(); ++layer) {
      if (!sam::distributed::PublishesLayerCheckpoint(command.mps_output,
          command.mps_every_layers, layer, circuit.layers.size())) continue;
      layer_paths.push_back(LayerPath(output_root, layer));
    }
    if (layer_paths.size() != result.layer_receipts().size()) {
      throw sam::local::InternalFault(
          "runner checkpoint receipt count is inconsistent");
    }
    nlohmann::ordered_json layer_receipts = nlohmann::ordered_json::array();
    for (std::size_t index = 0; index < layer_paths.size(); ++index) {
      layer_receipts.push_back(CheckpointReceiptJson(
          result.layer_receipts()[index], layer_paths[index]));
    }
    const std::filesystem::path final_path = result.native_final_receipt()
        ? result.native_final_receipt()->directory() / "manifest.json"
        : output_root / "FINAL.samdpc2";
    nlohmann::ordered_json checkpoint_receipts{
        {"schema", "sam.stage6.checkpoint_receipts.v1"},
        {"layers", std::move(layer_receipts)},
        {"final", CheckpointReceiptJson(result.final_receipt(), final_path)}};
    if (result.native_final_receipt()) {
      const auto& receipt = *result.native_final_receipt();
      checkpoint_receipts["final"] = {
          {"format", "SAMNCP1"}, {"path", final_path.string()},
          {"generation", receipt.generation()},
          {"payload_bytes", receipt.payload_bytes()},
          {"manifest_sha256", Sha256Hex(receipt.manifest_sha256())},
          {"integrity", "sha256-per-chunk"}};
    }
    if (command.mps_output == sam::distributed::MpsOutputPolicy::kLatest) {
      // Retain the audit receipts, but Stage 6 must not copy retired files.
      checkpoint_receipts["retired_layers"] = std::move(checkpoint_receipts["layers"]);
      checkpoint_receipts["layers"] = nlohmann::ordered_json::array();
      layer_paths.clear();
    }
    const bool completed_with_warnings =
        HasToleranceWarning(result.warning_anchor());
    const nlohmann::ordered_json requested_memory =
        command.memory_bytes_per_rank.has_value()
            ? nlohmann::ordered_json(*command.memory_bytes_per_rank)
            : nlohmann::ordered_json(nullptr);
    SamStage6ProductRunArtifacts artifacts{
        final_path,
        std::move(layer_paths),
        result.compiled_layer_receipts(),
        std::move(checkpoint_receipts),
        TruncationJournalJson(result.truncation_journal()),
        NormEvidenceJson(result.norm_evidence()),
        NormalizationJson(result.normalization()),
        {{"schema", "sam.stage6.timings.v1"},
         {"correctness_fingerprint_included", false},
         {"records",
          lowering_lineage == nullptr
              ? nlohmann::ordered_json::array()
              : nlohmann::ordered_json::array(
                    {{{"phase", "RunDistributedCircuit"},
                      {"metric", "rank_max_seconds"},
                      {"seconds", rank_max_runner_seconds}}})}},
        DiagnosticsJson(result.warning_anchor()),
        {{"schema", "sam.stage6.product_runtime_fragment.v1"},
         {"source_circuit_fingerprint", circuit.fingerprint},
         {"runner_configuration_fingerprint", runner_configuration},
         {"runtime_fingerprint", runtime_fingerprint},
         {"capability_fingerprint", capability},
         {"provider_identity", backend_bundle.provider_identity},
         {"backend_build_identity", backend_bundle.backend_build_identity},
         {"validation_identity", backend_bundle.validation_identity},
         {"mpi_ranks", size},
         {"thread_budget",
          {{"affinity_cpu_count", thread_budget.affinity_cpu_count},
           {"blas_threads", thread_budget.blas_threads},
           {"panel_compute_workers", thread_budget.panel_compute_workers},
           {"fully_local_workers", thread_budget.fully_local_workers},
           {"progress_threads", thread_budget.progress_threads},
           {"local_affinity_disjoint",
            thread_budget.local_affinity_disjoint},
           {"fingerprint", thread_budget.fingerprint},
           {"selection_identity", thread_selection.selection_identity},
           {"prequalified",
            thread_selection.status ==
                sam::platform::ThreadSelectionStatus::kQualified}}},
        {"memory_bytes_per_rank", memory_bytes_per_rank},
        {"requested_memory_bytes_per_rank", requested_memory},
        {"memory_resolution",
         {{"node_limit_bytes", memory_resolution.node_limit_bytes},
          {"reserved_bytes", memory_resolution.reserved_bytes},
          {"local_rank_count", memory_resolution.local_rank_count},
          {"automatic_bytes_per_rank",
           memory_resolution.automatic_bytes_per_rank},
          {"resolved_bytes_per_rank", memory_bytes_per_rank},
          {"source_mask", memory_resolution.source_mask},
          {"fingerprint", memory_resolution.fingerprint}}},
        {"completed_layer_count", result.completed_layer_count()},
        {"dynamic_partition_schedule",
         dynamic_partition_schedule == nullptr
             ? nlohmann::ordered_json(nullptr)
             : sam::distributed::ToCanonicalJson(
                   *dynamic_partition_schedule, true)},
        {"regroup_receipts",
         [&result] {
           nlohmann::ordered_json receipts =
               nlohmann::ordered_json::array();
           for (const auto &receipt : result.regroup_receipts()) {
             nlohmann::ordered_json evidence =
                 nlohmann::ordered_json::array();
             for (const auto &svd : receipt.svd_evidence) {
               evidence.push_back(
                   {{"event_index", svd.event_index},
                    {"full_rank", svd.full_rank},
                    {"retained_rank", svd.retained_rank},
                    {"relative_discarded_weight",
                     svd.relative_discarded_weight},
                    {"tolerance_satisfied", svd.tolerance_satisfied},
                    {"hit_rank_cap", svd.hit_rank_cap},
                    {"reconstruction_residual",
                     svd.reconstruction_residual},
                    {"left_orthogonality_residual",
                     svd.left_orthogonality_residual},
                     {"right_orthogonality_residual",
                      svd.right_orthogonality_residual},
                     {"diagnostics_measured", svd.diagnostics_measured},
                     {"fingerprint", svd.fingerprint}});
             }
             receipts.push_back(
                 {{"backend_identity", receipt.backend_identity},
                  {"source_partition_fingerprint",
                   receipt.source_partition_fingerprint},
                  {"target_partition_fingerprint",
                   receipt.target_partition_fingerprint},
                   {"preflight_upper_bound_bytes",
                    receipt.preflight_upper_bound_bytes},
                   {"preflight_upper_bound_kind",
                    receipt.preflight_upper_bound_kind ==
                            sam::distributed::RegroupPreflightUpperBoundKind::
                                kHardTotalBudgetCeiling
                        ? "hard-total-budget-ceiling"
                        : "planned-conservative-peak"},
                   {"svd_evidence", std::move(evidence)}});
           }
           return receipts;
         }()},
        {"resumed", resume}},
        memory_bytes_per_rank,
        completed_with_warnings,
        std::move(performance_profile), std::move(performance_profile_details),
        std::move(performance_profile_sha256)};
    if (result.native_final_receipt()) {
      artifacts.native_checkpoint = std::make_shared<
          const sam::distributed::NativeCheckpointV1Receipt>(
              *result.native_final_receipt());
      artifacts.run_manifest_fragment["final_checkpoint_format"] = "SAMNCP1";
      artifacts.run_manifest_fragment["final_gauge"] = "right-canonical-normalized";
      artifacts.run_manifest_fragment["checkpoint_integrity"] =
          options.checkpoint_strict_readback ? "strict-readback" : "streaming-chunk-sha256";
    }
    if (options.execution_extension != nullptr) {
      artifacts.run_manifest_fragment["execution_extension_fingerprint"] =
          options.execution_extension->fingerprint();
    }
    if (command.mps_output != sam::distributed::MpsOutputPolicy::kFull) {
      artifacts.diagnostics["rollback_checkpoint_policy"] = {
          {"rollback_layer_is_scientific_cutoff", true},
          {"intermediate_checkpoint_guaranteed", false},
          {"available_intermediate_paths", nlohmann::ordered_json::array()}};
      for (const auto& path : artifacts.layer_checkpoints) {
        artifacts.diagnostics["rollback_checkpoint_policy"]["available_intermediate_paths"].push_back(path.string());
      }
    }
    artifacts.run_manifest_fragment["checkpoint_payload_backend"] =
        checkpoint_payload_backend == sam::platform::CheckpointPayloadBackend::kPosix
            ? "posix-pwrite-v1"
            : "mpi-io-v1";
    if (complete_context) {
      const auto &context = prepared_validation.complete_context();
      artifacts.run_manifest_fragment["context_fingerprint"] =
          context.fingerprint();
      artifacts.run_manifest_fragment["inventory_fingerprint"] =
          context.inventory().fingerprint();
      artifacts.run_manifest_fragment["allocation_version"] =
          context.quota().allocation_version();
      artifacts.run_manifest_fragment["placement_fingerprint"] =
          context.placement().fingerprint();
      artifacts.run_manifest_fragment["thread_selection_identity"] =
          prepared_validation.thread_selection().selection_identity;
      if (thread_preflight.has_value()) {
        artifacts.run_manifest_fragment["thread_decision"] =
            *thread_decision;
        artifacts.run_manifest_fragment["thread_context_fingerprint"] =
            thread_preflight->thread_context_fingerprint();
        artifacts.run_manifest_fragment["thread_catalog_sha256"] =
            thread_preflight->catalog_sha256();
        artifacts.run_manifest_fragment["thread_launch_plan_sha256"] =
            thread_preflight->launch_plan_sha256();
      }
      artifacts.run_manifest_fragment["shared_filesystem_evidence_sha256"] =
          context.shared_filesystem().evidence_sha256;
    }
    return {{0, summary.str()}, std::move(artifacts)};
  }

  SamDistributedCliOutcome Inspect(const SamDistributedCliCommand &command) {
    const auto decoded = sam::distributed::DecodeCanonicalDistributedCheckpointV2(
        ReadAgreedProductBytes(options.world, command.checkpoint_path));
    std::ostringstream summary;
    summary << "SAM_OK status=INSPECT generation=" << decoded.header.generation
            << " completed_layers="
            << decoded.header.identity.completed_layer_count
            << " blocks=" << decoded.header.logical_blocks.size()
            << " chunks=" << decoded.header.logical_chunks.size()
            << " writer_ranks=" << decoded.header.provenance.writer_world_size
            << " norm_generation="
            << sam::distributed::NormEvidenceGeneration(
                   decoded.header.norm_evidence);
    return {0, summary.str()};
  }

#if !defined(SAM_PRODUCT_RUNTIME_DISABLE_DENSE_VALIDATION)
  SamDistributedCliOutcome ValidateOverlap(
      const SamDistributedCliCommand &command) {
    if (command.max_sites == 0 || !command.max_fidelity_error.has_value()) {
      throw sam::local::LocalInputError(
          "overlap validation requires explicit bounds");
    }
    const auto circuit = ReadCircuit(options.world, command.circuit_path);
    const auto decoded = sam::distributed::DecodeCanonicalDistributedCheckpointV2(
        ReadAgreedProductBytes(options.world, command.checkpoint_path));
    if (decoded.header.identity.source_circuit_fingerprint !=
            circuit.fingerprint ||
        decoded.header.identity.completed_layer_count != circuit.layers.size()) {
      throw sam::local::LocalInputError(
          "overlap checkpoint does not represent the complete circuit");
    }

    std::optional<sam::validation::NormalizedDenseOverlap> evidence;
    int local_status = 0;
    try {
      const auto exact = sam::reference::EvolveDense(circuit, command.max_sites);
      const auto candidate =
          sam::validation::ReconstructDistributedCheckpointDense(
              decoded, command.max_sites);
      evidence = sam::validation::CompareNormalizedDenseStates(
          exact.amplitudes, candidate.amplitudes,
          *command.max_fidelity_error);
    } catch (const std::bad_alloc &) {
      local_status = 1;
    } catch (const sam::local::ResourceLimit &) {
      local_status = 1;
    } catch (...) {
      local_status = 2;
    }
    int global_status = 0;
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
        [&]() noexcept { return MPI_Allreduce(&local_status, &global_status, 1, MPI_INT, MPI_MAX,
                             options.world); }),
               "MPI_Allreduce(overlap validation status) failed");
    if (global_status == 1) {
      throw sam::local::ResourceLimit(
          "bounded overlap validation exceeds available resources");
    }
    if (global_status != 0 || !evidence.has_value()) {
      throw sam::local::NumericalFailure(
          "bounded overlap validation could not produce evidence");
    }
    double minimum_error = 0.0;
    double maximum_error = 0.0;
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
        [&]() noexcept { return MPI_Allreduce(&evidence->fidelity_error, &minimum_error, 1,
                             MPI_DOUBLE, MPI_MIN, options.world); }),
               "MPI_Allreduce(overlap minimum) failed");
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
        [&]() noexcept { return MPI_Allreduce(&evidence->fidelity_error, &maximum_error, 1,
                             MPI_DOUBLE, MPI_MAX, options.world); }),
               "MPI_Allreduce(overlap maximum) failed");
    if (minimum_error != maximum_error) {
      throw sam::local::InternalFault(
          "normalized overlap differs across MPI ranks");
    }
    std::ostringstream summary;
    summary << std::setprecision(17)
            << (evidence->accepted ? "SAM_OK" : "SAM_VALIDATION_FAILED")
            << " status=DONE_WITH_EXTERNAL_VALIDATION_PENDING"
            << " fidelity_error=" << evidence->fidelity_error
            << " max_fidelity_error=" << *command.max_fidelity_error
            << " sites=" << circuit.num_sites << " ranks=" << size;
    return {evidence->accepted ? 0 : 4, summary.str()};
  }
#endif

  SamDistributedProductRuntimeOptions options;
  std::size_t rank = 0;
  std::size_t size = 0;
};

SamDistributedProductRuntime::SamDistributedProductRuntime(
    SamDistributedProductRuntimeOptions options)
    : impl_(std::make_unique<Impl>(std::move(options))) {}
SamDistributedProductRuntime::~SamDistributedProductRuntime() = default;
SamDistributedProductRuntime::SamDistributedProductRuntime(
    SamDistributedProductRuntime &&) noexcept = default;
SamDistributedProductRuntime &SamDistributedProductRuntime::operator=(
    SamDistributedProductRuntime &&) noexcept = default;

std::size_t SamDistributedProductRuntime::logical_rank() const noexcept {
  return impl_->rank;
}

std::size_t SamDistributedProductRuntime::logical_size() const noexcept {
  return impl_->size;
}

void SamDistributedProductRuntime::AgreeCommand(
    const std::uint64_t fingerprint) {
  std::uint64_t effective_fingerprint = fingerprint;
  if (impl_->options.execution_extension != nullptr) {
    HashString(&effective_fingerprint, "sam.deployment-extension.v1");
    HashWord(&effective_fingerprint,
             impl_->options.execution_extension->fingerprint());
  }
  std::uint64_t minimum = 0;
  std::uint64_t maximum = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
        [&]() noexcept { return MPI_Allreduce(&effective_fingerprint, &minimum, 1, MPI_UINT64_T, MPI_MIN,
                           impl_->options.world); }),
             "MPI_Allreduce(command minimum) failed");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
        [&]() noexcept { return MPI_Allreduce(&effective_fingerprint, &maximum, 1, MPI_UINT64_T, MPI_MAX,
                           impl_->options.world); }),
             "MPI_Allreduce(command maximum) failed");
  if (minimum != maximum) {
    throw sam::local::LocalInputError(
        "distributed command differs across MPI ranks");
  }
}

SamDistributedCliOutcome SamDistributedProductRuntime::Execute(
    const SamDistributedCliCommand &command) {
  switch (command.kind) {
    case SamDistributedCliCommandKind::kRun:
      return impl_->ExecuteRun(command, false, nullptr, nullptr, nullptr)
          .command_outcome;
    case SamDistributedCliCommandKind::kResume:
      return impl_->ExecuteRun(command, true, nullptr, nullptr, nullptr)
          .command_outcome;
    case SamDistributedCliCommandKind::kInspect:
      return impl_->Inspect(command);
    case SamDistributedCliCommandKind::kValidateOverlap:
#if defined(SAM_PRODUCT_RUNTIME_DISABLE_DENSE_VALIDATION)
      throw sam::local::LocalInputError(
          "overlap validation is not linked into this product entry");
#else
      return impl_->ValidateOverlap(command);
#endif
  }
  throw sam::local::InternalFault("unknown product command kind");
}

SamStage6ProductRunOutcome SamDistributedProductRuntime::ExecuteStage6Run(
    const SamDistributedCliCommand &command,
    const sam::ResolvedCircuit &resolved_circuit,
    const sam::CircuitIrV2Adaptation &adaptation,
    const sam::distributed::DynamicPartitionSchedule
        *dynamic_partition_schedule) {
  if (command.kind != SamDistributedCliCommandKind::kRun &&
      command.kind != SamDistributedCliCommandKind::kResume) {
    throw std::invalid_argument("Stage 6 product entrypoint requires run or resume");
  }
  sam::ValidateResolvedCircuitObject(resolved_circuit);
  sam::ValidateCircuitIrV2Adaptation(resolved_circuit, adaptation);
  return impl_->ExecuteRun(
      command, command.kind == SamDistributedCliCommandKind::kResume,
      &adaptation.lowering_lineage, &adaptation.circuit_ir.fingerprint,
      dynamic_partition_schedule);
}

}  // namespace sam::app
