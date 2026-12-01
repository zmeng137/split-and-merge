#include "distributed/distributed_svd_backend.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <optional>

namespace sam::distributed {
#if defined(SAM_DISTRIBUTED_PLANNING_TEST_HOOKS)
namespace test_support { void BeforeSvdPlanningAllocation(); }
#endif
namespace {

constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

void HashByte(std::uint64_t *hash, std::uint8_t value) {
  *hash ^= value;
  *hash *= kFnvPrime;
}

void HashU64(std::uint64_t *hash, std::uint64_t value) {
  for (std::size_t index = 0; index < sizeof(std::uint64_t); ++index) {
    HashByte(hash, static_cast<std::uint8_t>(value & 0xffU));
    value >>= 8U;
  }
}

void HashSize(std::uint64_t *hash, std::size_t value) {
  HashU64(hash, static_cast<std::uint64_t>(value));
}

void HashString(std::uint64_t *hash, const std::string &value) {
  HashSize(hash, value.size());
  for (const unsigned char character : value) {
    HashByte(hash, character);
  }
}

void HashSizes(std::uint64_t *hash,
               const std::vector<std::size_t> &values) {
  HashSize(hash, values.size());
  for (const std::size_t value : values) {
    HashSize(hash, value);
  }
}

std::size_t AxisBlockCyclicCount(std::size_t extent, std::size_t tile,
                                 std::size_t coordinate,
                                 std::size_t grid_extent) {
  const std::size_t full_tiles = extent / tile;
  const std::size_t partial_tile = extent % tile;
  const std::size_t assigned_full_tiles =
      full_tiles / grid_extent +
      (full_tiles % grid_extent > coordinate ? 1 : 0);
  std::size_t result =
      sam::local::CheckedMultiply({assigned_full_tiles, tile});
  if (partial_tile != 0 && full_tiles % grid_extent == coordinate) {
    result = sam::local::CheckedAdd({result, partial_tile});
  }
  return result;
}

void RequireLegacySvdRankIndexing(
    const std::vector<std::size_t> &rank_order,
    LegacySvdRankIndexingGuard guard =
        LegacySvdRankIndexingGuard::kRequireCompactZeroBased) {
  if (guard == LegacySvdRankIndexingGuard::kOpaqueRankToProcessSlot) {
    return;
  }
  if (guard != LegacySvdRankIndexingGuard::kRequireCompactZeroBased) {
    throw sam::local::LocalInputError("unknown legacy SVD rank guard");
  }
  for (std::size_t expected = 0; expected < rank_order.size(); ++expected) {
    bool found = false;
    for (const std::size_t rank : rank_order) {
      if (rank != expected) continue;
      if (found) {
        throw sam::local::LocalInputError(
            "legacy SVD requires compact zero-based rank IDs");
      }
      found = true;
    }
    if (!found) {
      throw sam::local::LocalInputError(
          "legacy SVD requires compact zero-based rank IDs");
    }
  }
}

std::size_t ProcessSlot(const std::vector<std::size_t> &rank_order,
                        std::size_t logical_rank) {
  const auto found =
      std::find(rank_order.begin(), rank_order.end(), logical_rank);
  if (found == rank_order.end()) {
    throw sam::local::LocalInputError(
        "logical rank is absent from the process-grid rank order");
  }
  return static_cast<std::size_t>(found - rank_order.begin());
}

void RequireValidBlockCyclicLayout(
    const std::array<std::size_t, 2> &global_shape,
    const std::array<std::size_t, 2> &process_grid,
    const std::array<std::size_t, 2> &tile_shape,
    const std::vector<std::size_t> &rank_order) {
  if (global_shape[0] == 0 || global_shape[1] == 0 ||
      process_grid[0] == 0 || process_grid[1] == 0 ||
      tile_shape[0] == 0 || tile_shape[1] == 0 ||
      process_grid[0] >
          std::numeric_limits<std::size_t>::max() / process_grid[1]) {
    throw sam::local::LocalInputError(
        "distributed matrix layout is invalid");
  }
  const std::size_t process_count = process_grid[0] * process_grid[1];
  if (rank_order.size() != process_count) {
    throw sam::local::LocalInputError(
        "distributed matrix layout is invalid");
  }
  std::vector<std::size_t> sorted = rank_order;
  std::sort(sorted.begin(), sorted.end());
  if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
    throw sam::local::LocalInputError(
        "distributed matrix rank order contains duplicates");
  }
}

bool KnownProviderKind(DistributedSvdProviderKind kind) {
  switch (kind) {
    case DistributedSvdProviderKind::kScalapack:
    case DistributedSvdProviderKind::kSlate:
    case DistributedSvdProviderKind::kNativeMpiKml:
    case DistributedSvdProviderKind::kCustom:
      return true;
    default:
      return false;
  }
}

bool KnownReadiness(DistributedSvdReadiness readiness) {
  return readiness == DistributedSvdReadiness::kInterfaceOnly ||
         readiness == DistributedSvdReadiness::kPlatformVerified;
}

DistributedSvdCapabilities InterfaceCapabilities(
    DistributedSvdProviderKind kind, std::string backend_id,
    std::string provider_version, std::string build_manifest) {
  return {kind,
          std::move(backend_id),
          std::move(provider_version),
          std::move(build_manifest),
          "",
          DistributedSvdReadiness::kInterfaceOnly,
          DistributedSvdIntegerAbi::kLp64,
          sizeof(sam::Complex),
          alignof(sam::Complex),
          true,
          true,
          true};
}

}  // namespace

DistributedMatrixShardView::DistributedMatrixShardView(
    const FactorizationLayout *layout, std::size_t logical_rank,
    const std::vector<sam::Complex> *local_payload,
    std::shared_ptr<const std::vector<sam::Complex>> shared_payload_owner)
    : layout_(layout),
      logical_rank_(logical_rank),
      local_payload_(local_payload),
      shared_payload_owner_(std::move(shared_payload_owner)) {}

const FactorizationLayout &DistributedMatrixShardView::layout() const noexcept {
  return *layout_;
}

std::size_t DistributedMatrixShardView::logical_rank() const noexcept {
  return logical_rank_;
}

const std::vector<sam::Complex> &
DistributedMatrixShardView::local_payload() const noexcept {
  return *local_payload_;
}

const std::shared_ptr<const std::vector<sam::Complex>> &
DistributedMatrixShardView::shared_payload_owner() const noexcept {
  return shared_payload_owner_;
}

DistributedSvdExecutionPlan::DistributedSvdExecutionPlan(
    DistributedSvdCapabilities capabilities,
    const FactorizationLayout &layout,
    std::vector<std::size_t> input_elements_per_rank,
    std::vector<std::size_t> u_elements_per_rank,
    std::vector<std::size_t> vh_elements_per_rank,
    std::size_t per_rank_budget_bytes,
    DistributedSvdResourceEstimate estimate,
    LegacySvdRankIndexingGuard guard,
    DistributedSvdInputLifetime input_lifetime,
    std::size_t vector_rank, std::uint64_t fingerprint)
    : capabilities_(std::move(capabilities)),
      process_group_id_(layout.process_group_id()),
      input_layout_fingerprint_(layout.fingerprint()),
      global_shape_(layout.global_matrix_shape()),
      process_grid_(layout.process_grid()),
      tile_shape_(layout.tile_shape()),
      rank_order_(layout.rank_order()),
      full_rank_(std::min(global_shape_[0], global_shape_[1])),
      vector_rank_(vector_rank),
      input_elements_per_rank_(std::move(input_elements_per_rank)),
      u_elements_per_rank_(std::move(u_elements_per_rank)),
      vh_elements_per_rank_(std::move(vh_elements_per_rank)),
      per_rank_budget_bytes_(per_rank_budget_bytes),
      estimate_(estimate),
      rank_indexing_guard_(guard),
      input_lifetime_(input_lifetime),
      fingerprint_(fingerprint) {}

const std::string &DistributedSvdExecutionPlan::backend_id() const noexcept {
  return capabilities_.backend_id;
}
const std::string &DistributedSvdExecutionPlan::provider_version()
    const noexcept {
  return capabilities_.provider_version;
}
const std::string &DistributedSvdExecutionPlan::build_manifest()
    const noexcept {
  return capabilities_.build_manifest;
}
const std::string &DistributedSvdExecutionPlan::validation_manifest()
    const noexcept {
  return capabilities_.validation_manifest;
}
const std::string &DistributedSvdExecutionPlan::process_group_id()
    const noexcept {
  return process_group_id_;
}
std::uint64_t DistributedSvdExecutionPlan::input_layout_fingerprint()
    const noexcept {
  return input_layout_fingerprint_;
}
std::array<std::size_t, 2> DistributedSvdExecutionPlan::global_shape()
    const noexcept {
  return global_shape_;
}
std::array<std::size_t, 2> DistributedSvdExecutionPlan::process_grid()
    const noexcept {
  return process_grid_;
}
std::array<std::size_t, 2> DistributedSvdExecutionPlan::tile_shape()
    const noexcept {
  return tile_shape_;
}
const std::vector<std::size_t> &DistributedSvdExecutionPlan::rank_order()
    const noexcept {
  return rank_order_;
}
std::size_t DistributedSvdExecutionPlan::vector_rank() const noexcept { return vector_rank_; }
std::size_t DistributedSvdExecutionPlan::full_rank() const noexcept {
  return full_rank_;
}
const std::vector<std::size_t> &
DistributedSvdExecutionPlan::input_elements_per_rank() const noexcept {
  return input_elements_per_rank_;
}
const std::vector<std::size_t> &
DistributedSvdExecutionPlan::u_elements_per_rank() const noexcept {
  return u_elements_per_rank_;
}
const std::vector<std::size_t> &
DistributedSvdExecutionPlan::vh_elements_per_rank() const noexcept {
  return vh_elements_per_rank_;
}
std::size_t DistributedSvdExecutionPlan::per_rank_budget_bytes()
    const noexcept {
  return per_rank_budget_bytes_;
}
DistributedSvdInputLifetime DistributedSvdExecutionPlan::input_lifetime()
    const noexcept {
  return input_lifetime_;
}
const DistributedSvdResourceEstimate &DistributedSvdExecutionPlan::estimate()
    const noexcept {
  return estimate_;
}

std::size_t DistributedSvdExecutionPlan::process_slot(
    std::size_t logical_rank) const {
  return ProcessSlot(rank_order_, logical_rank);
}

LegacySvdRankIndexingGuard
DistributedSvdExecutionPlan::rank_indexing_guard() const noexcept {
  return rank_indexing_guard_;
}
std::uint64_t DistributedSvdExecutionPlan::fingerprint() const noexcept {
  return fingerprint_;
}

DistributedSvdResult::DistributedSvdResult(
    std::string backend_id, std::uint64_t plan_fingerprint,
    std::size_t logical_rank, std::vector<sam::Complex> local_u,
    std::vector<double> singular_values,
    std::vector<sam::Complex> local_vh,
    std::uint64_t local_u_checksum, std::uint64_t local_vh_checksum,
    std::size_t vector_rank)
    : backend_id_(std::move(backend_id)),
      plan_fingerprint_(plan_fingerprint),
      logical_rank_(logical_rank),
      vector_rank_(vector_rank),
      local_u_(std::move(local_u)),
      singular_values_(std::move(singular_values)),
      local_vh_(std::move(local_vh)),
      local_u_checksum_(local_u_checksum),
      local_vh_checksum_(local_vh_checksum) {}

std::size_t DistributedSvdResult::vector_rank() const noexcept { return vector_rank_; }
const std::string &DistributedSvdResult::backend_id() const noexcept {
  return backend_id_;
}
std::uint64_t DistributedSvdResult::plan_fingerprint() const noexcept {
  return plan_fingerprint_;
}
std::size_t DistributedSvdResult::logical_rank() const noexcept {
  return logical_rank_;
}
const std::vector<sam::Complex> &DistributedSvdResult::local_u()
    const noexcept {
  return local_u_;
}
const std::vector<double> &DistributedSvdResult::singular_values()
    const noexcept {
  return singular_values_;
}
const std::vector<sam::Complex> &DistributedSvdResult::local_vh()
    const noexcept {
  return local_vh_;
}
std::vector<sam::Complex> DistributedSvdResult::TakeLocalU() noexcept {
  return std::move(local_u_);
}
std::vector<double> DistributedSvdResult::TakeSingularValues() noexcept {
  return std::move(singular_values_);
}
std::vector<sam::Complex> DistributedSvdResult::TakeLocalVh() noexcept {
  return std::move(local_vh_);
}
std::uint64_t DistributedSvdResult::local_u_checksum() const noexcept {
  return local_u_checksum_;
}
std::uint64_t DistributedSvdResult::local_vh_checksum() const noexcept {
  return local_vh_checksum_;
}

DistributedSvdBackend::DistributedSvdBackend(
    DistributedSvdCapabilities capabilities,
    DistributedSvdProviderFunctions functions)
    : capabilities_(std::move(capabilities)), functions_(std::move(functions)) {}

const DistributedSvdCapabilities &DistributedSvdBackend::capabilities()
    const noexcept {
  return capabilities_;
}

bool DistributedSvdBackend::supports_leading_vectors() const noexcept {
  return functions_.supports_leading_vectors;
}
bool DistributedSvdBackend::supports_consuming_factorization() const noexcept {
  return static_cast<bool>(functions_.factorize_consuming);
}

void DistributedSvdBackend::SetPlanningGuard(
    std::size_t maximum_peak_bytes,
    std::function<void(std::exception_ptr)> agreement) {
  if (maximum_peak_bytes == 0 || !agreement) {
    throw sam::local::LocalInputError("planning guard requires a limit and consensus");
  }
  maximum_planned_peak_bytes_ = maximum_peak_bytes;
  planning_agreement_ = std::move(agreement);
}

DistributedSvdExecutionPlan DistributedSvdBackend::Plan(
    const FactorizationLayout &layout,
    std::size_t per_rank_budget_bytes,
    LegacySvdRankIndexingGuard guard,
    DistributedSvdInputLifetime input_lifetime, std::size_t maximum_vector_rank) const {
  const std::size_t world_size = layout.rank_order().size();
  const auto shape = layout.global_matrix_shape();
  const auto grid = layout.process_grid();
  const auto tile = layout.tile_shape();
  const std::size_t full_rank = std::min(shape[0], shape[1]);
  const std::size_t vector_rank = maximum_vector_rank == 0
      ? full_rank : std::min(maximum_vector_rank, full_rank);
  std::vector<std::size_t> input_counts, u_counts, vh_counts;
  DistributedSvdEstimateRequest request{};
  std::exception_ptr preparation_failure;
  try {
    if (vector_rank < full_rank && !supports_leading_vectors())
      throw sam::local::LocalInputError("distributed SVD provider does not support leading vectors");
    RequireLegacySvdRankIndexing(layout.rank_order(), guard);
    if (capabilities_.readiness !=
        DistributedSvdReadiness::kPlatformVerified) {
      throw DistributedBackendUnavailable(
          "distributed SVD backend is not platform verified");
    }
    if (per_rank_budget_bytes == 0) {
      throw sam::local::LocalInputError(
          "distributed SVD per-rank budget must be positive");
    }
    if (input_lifetime ==
            DistributedSvdInputLifetime::kConsumedAfterProviderCopy &&
        !supports_consuming_factorization()) {
      throw sam::local::LocalInputError(
          "distributed SVD provider does not support consuming input");
    }
#if defined(SAM_DISTRIBUTED_PLANNING_TEST_HOOKS)
    test_support::BeforeSvdPlanningAllocation();
#endif
    input_counts.resize(world_size);
    u_counts.resize(world_size);
    vh_counts.resize(world_size);
    for (std::size_t slot = 0; slot < world_size; ++slot) {
      const std::size_t logical_rank = layout.rank_order()[slot];
      input_counts[slot] = BlockCyclicLocalElementCount(
          shape, grid, tile, layout.rank_order(), logical_rank);
      u_counts[slot] = BlockCyclicLocalElementCount(
          {shape[0], vector_rank}, grid, tile, layout.rank_order(), logical_rank);
      vh_counts[slot] = BlockCyclicLocalElementCount(
          {vector_rank, shape[1]}, grid, tile, layout.rank_order(), logical_rank);
    }
    request = {
        shape,
        grid,
        tile,
        world_size,
        *std::max_element(input_counts.begin(), input_counts.end()),
        *std::max_element(u_counts.begin(), u_counts.end()),
        *std::max_element(vh_counts.begin(), vh_counts.end()),
        per_rank_budget_bytes,
        input_lifetime, vector_rank < full_rank ? vector_rank : 0};
  } catch (...) {
    preparation_failure = std::current_exception();
  }
  if (planning_agreement_) planning_agreement_(preparation_failure);
  if (preparation_failure) std::rethrow_exception(preparation_failure);
  std::optional<DistributedSvdExecutionPlan> result;
  std::exception_ptr result_failure;
  try {
    const DistributedSvdResourceEstimate estimate = functions_.estimate(request);
    if (maximum_planned_peak_bytes_ != 0 &&
        estimate.total_peak_bytes_per_rank > maximum_planned_peak_bytes_) {
      throw sam::local::ResourceLimit("SVD estimate exceeds frozen task allowance");
    }
    const std::size_t checked_total = sam::local::CheckedAdd(
        {estimate.resident_bytes_per_rank, estimate.temporary_bytes_per_rank,
         estimate.output_bytes_per_rank,
         estimate.communication_staging_bytes_per_rank,
         estimate.safety_reserve_bytes_per_rank});
    if (checked_total != estimate.total_peak_bytes_per_rank) {
      throw sam::local::InternalFault(
          "distributed SVD resource estimate total is inconsistent");
    }
    if (checked_total > per_rank_budget_bytes) {
      throw sam::local::ResourceLimit(
          "distributed SVD resource estimate " +
          std::to_string(checked_total) + " exceeds per-rank budget " +
          std::to_string(per_rank_budget_bytes) + " for matrix " +
          std::to_string(shape[0]) + "x" + std::to_string(shape[1]) +
          ", grid " + std::to_string(grid[0]) + "x" +
          std::to_string(grid[1]) + ", tile " +
          std::to_string(tile[0]) + "x" + std::to_string(tile[1]));
    }

    std::uint64_t fingerprint = kFnvOffset;
    HashString(&fingerprint, "sam.distributed_svd_plan.v1");
    HashString(&fingerprint, capabilities_.backend_id);
    HashString(&fingerprint, capabilities_.provider_version);
    HashString(&fingerprint, capabilities_.build_manifest);
    HashString(&fingerprint, capabilities_.validation_manifest);
    HashString(&fingerprint, layout.process_group_id());
    HashU64(&fingerprint, layout.fingerprint());
    HashSize(&fingerprint, shape[0]);
    HashSize(&fingerprint, shape[1]);
    HashSize(&fingerprint, grid[0]);
    HashSize(&fingerprint, grid[1]);
    HashSize(&fingerprint, tile[0]);
    HashSize(&fingerprint, tile[1]);
    HashSizes(&fingerprint, layout.rank_order());
    HashSizes(&fingerprint, input_counts);
    HashSizes(&fingerprint, u_counts);
    HashSizes(&fingerprint, vh_counts);
    HashSize(&fingerprint, per_rank_budget_bytes);
    HashSize(&fingerprint, estimate.resident_bytes_per_rank);
    HashSize(&fingerprint, estimate.temporary_bytes_per_rank);
    HashSize(&fingerprint, estimate.output_bytes_per_rank);
    HashSize(&fingerprint, estimate.communication_staging_bytes_per_rank);
    HashSize(&fingerprint, estimate.safety_reserve_bytes_per_rank);
    HashSize(&fingerprint, estimate.total_peak_bytes_per_rank);
    HashU64(&fingerprint, static_cast<std::uint64_t>(guard));
    HashU64(&fingerprint, static_cast<std::uint64_t>(input_lifetime));
    if (vector_rank < full_rank) {
      HashString(&fingerprint, "leading-vectors-v1");
      HashSize(&fingerprint, vector_rank);
    }
    result.emplace(DistributedSvdExecutionPlan(
        capabilities_, layout, std::move(input_counts), std::move(u_counts),
        std::move(vh_counts), per_rank_budget_bytes, estimate, guard,
        input_lifetime, vector_rank, fingerprint));
  } catch (...) {
    result_failure = std::current_exception();
  }
  if (planning_agreement_) planning_agreement_(result_failure);
  if (result_failure) std::rethrow_exception(result_failure);
  return std::move(*result);
}

DistributedSvdResult DistributedSvdBackend::Factorize(
    const DistributedMatrixShardView &matrix,
    const DistributedSvdExecutionPlan &plan,
    sam::local::ActualSvdCallObserver &observer) const {
  if (plan.input_lifetime() != DistributedSvdInputLifetime::kBorrowed) {
    throw sam::local::LocalInputError(
        "borrowed distributed SVD received a consuming plan");
  }
  ValidateFactorizationInput(matrix, plan);
  observer.BeforeBackendSvd(sam::local::ExactFactorizationMethod::kDirectSvd,
                            plan.global_shape()[0], plan.global_shape()[1]);
  return FactorizePrepared(matrix, plan, observer);
}

void DistributedSvdBackend::ValidateFactorizationInput(
    const DistributedMatrixShardView &matrix,
    const DistributedSvdExecutionPlan &plan) const {
  RequireLegacySvdRankIndexing(matrix.layout().rank_order(),
                               plan.rank_indexing_guard_);
  RequireLegacySvdRankIndexing(plan.rank_order(), plan.rank_indexing_guard_);
  if (capabilities_.readiness !=
      DistributedSvdReadiness::kPlatformVerified) {
    throw DistributedBackendUnavailable(
        "distributed SVD backend is not platform verified");
  }
  const auto &layout = matrix.layout();
  if ((plan.vector_rank() < plan.full_rank() && !supports_leading_vectors()) ||
      plan.backend_id() != capabilities_.backend_id ||
      plan.provider_version() != capabilities_.provider_version ||
      plan.build_manifest() != capabilities_.build_manifest ||
      plan.validation_manifest() != capabilities_.validation_manifest ||
      plan.process_group_id() != layout.process_group_id() ||
      plan.input_layout_fingerprint() != layout.fingerprint() ||
      plan.global_shape() != layout.global_matrix_shape() ||
      plan.process_grid() != layout.process_grid() ||
      plan.tile_shape() != layout.tile_shape() ||
      plan.rank_order() != layout.rank_order()) {
    throw sam::local::LocalInputError(
        "distributed SVD plan does not match backend or matrix layout");
  }
  const std::size_t logical_rank = matrix.logical_rank();
  const std::size_t slot = plan.process_slot(logical_rank);
  if (
      matrix.local_payload().size() !=
          plan.input_elements_per_rank()[slot]) {
    throw sam::local::LocalInputError(
        "distributed SVD view does not match plan rank payload");
  }
}

DistributedSvdResult DistributedSvdBackend::FactorizePrepared(
    const DistributedMatrixShardView &matrix,
    const DistributedSvdExecutionPlan &plan,
    sam::local::ActualSvdCallObserver &observer) const {
  if (plan.vector_rank() < plan.full_rank() && !supports_leading_vectors()) {
    throw sam::local::LocalInputError("distributed SVD provider does not support leading vectors");
  }
  if (plan.input_lifetime() != DistributedSvdInputLifetime::kBorrowed) {
    throw sam::local::LocalInputError(
        "prepared borrowed SVD received a consuming plan");
  }
  return ValidateFactorizationResult(
      functions_.factorize(matrix, plan), matrix.logical_rank(), plan,
      observer);
}

DistributedSvdResult DistributedSvdBackend::FactorizePreparedConsuming(
    LeasedBuffer<sam::Complex> matrix, std::size_t logical_rank,
    const DistributedSvdExecutionPlan &plan,
    sam::local::ActualSvdCallObserver &observer) const {
  if ((plan.vector_rank() < plan.full_rank() && !supports_leading_vectors()) ||
      plan.input_lifetime() !=
          DistributedSvdInputLifetime::kConsumedAfterProviderCopy ||
      !functions_.factorize_consuming) {
    throw sam::local::LocalInputError(
        "distributed SVD provider cannot consume this input");
  }
  const std::size_t slot = plan.process_slot(logical_rank);
  if (matrix.size() != plan.input_elements_per_rank()[slot]) {
    throw sam::local::LocalInputError(
        "consuming distributed SVD payload does not match its plan");
  }
  return ValidateFactorizationResult(
      functions_.factorize_consuming(
          std::move(matrix), logical_rank, plan),
      logical_rank, plan, observer);
}

DistributedSvdResult DistributedSvdBackend::ValidateFactorizationResult(
    DistributedSvdResult result, std::size_t logical_rank,
    const DistributedSvdExecutionPlan &plan,
    sam::local::ActualSvdCallObserver &observer) const {
  const std::size_t slot = plan.process_slot(logical_rank);
  if (result.backend_id() != plan.backend_id() ||
      result.plan_fingerprint() != plan.fingerprint() ||
      result.logical_rank() != logical_rank ||
      result.vector_rank() != plan.vector_rank() ||
      result.local_u().size() != plan.u_elements_per_rank()[slot] ||
      result.local_vh().size() != plan.vh_elements_per_rank()[slot] ||
      result.singular_values().size() != plan.full_rank() ||
      result.local_u_checksum() !=
          ComputeComplex128Checksum(result.local_u()) ||
      result.local_vh_checksum() !=
          ComputeComplex128Checksum(result.local_vh())) {
    throw sam::local::InternalFault(
        "distributed SVD provider result binding is invalid");
  }
  double previous = std::numeric_limits<double>::infinity();
  for (const double value : result.singular_values()) {
    if (!std::isfinite(value) || value < 0.0 || value > previous) {
      throw sam::local::NumericalFailure(
          "distributed SVD provider returned an invalid spectrum");
    }
    previous = value;
  }
  observer.AfterBackendSvd(sam::local::ExactFactorizationMethod::kDirectSvd,
                           plan.full_rank());
  return result;
}

DistributedSvdBackendSet::DistributedSvdBackendSet(
    std::vector<std::unique_ptr<DistributedSvdBackend>> backends)
    : backends_(std::move(backends)) {}

const std::vector<std::unique_ptr<DistributedSvdBackend>> &
DistributedSvdBackendSet::backends() const noexcept {
  return backends_;
}

const DistributedSvdBackend *DistributedSvdBackendSet::Find(
    const std::string_view backend_id) const noexcept {
  for (const auto &backend : backends_) {
    if (std::string_view(backend->capabilities().backend_id) == backend_id) {
      return backend.get();
    }
  }
  return nullptr;
}

BlockCyclicLocalMatrixShape BuildBlockCyclicLocalMatrixShape(
    std::array<std::size_t, 2> global_shape,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t> &rank_order,
    std::size_t logical_rank) {
  RequireValidBlockCyclicLayout(global_shape, process_grid, tile_shape,
                                rank_order);
  const auto found = std::find(rank_order.begin(), rank_order.end(),
                               logical_rank);
  if (found == rank_order.end()) {
    throw sam::local::LocalInputError(
        "logical rank is absent from distributed matrix layout");
  }
  const std::size_t slot = static_cast<std::size_t>(found - rank_order.begin());
  const std::size_t process_row = slot / process_grid[1];
  const std::size_t process_column = slot % process_grid[1];
  const std::size_t local_rows = AxisBlockCyclicCount(
      global_shape[0], tile_shape[0], process_row, process_grid[0]);
  const std::size_t local_columns = AxisBlockCyclicCount(
      global_shape[1], tile_shape[1], process_column, process_grid[1]);
  return {local_rows, local_columns};
}

BlockCyclicElementLocation LocateBlockCyclicElement(
    std::array<std::size_t, 2> global_shape,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t> &rank_order, std::size_t global_row,
    std::size_t global_column) {
  RequireValidBlockCyclicLayout(global_shape, process_grid, tile_shape,
                                rank_order);
  if (global_row >= global_shape[0] || global_column >= global_shape[1]) {
    throw sam::local::LocalInputError(
        "global coordinate is absent from distributed matrix layout");
  }
  const std::size_t row_tile_index = global_row / tile_shape[0];
  const std::size_t column_tile_index = global_column / tile_shape[1];
  const std::size_t process_row = row_tile_index % process_grid[0];
  const std::size_t process_column = column_tile_index % process_grid[1];
  const std::size_t local_row =
      (row_tile_index / process_grid[0]) * tile_shape[0] +
      global_row % tile_shape[0];
  const std::size_t local_column =
      (column_tile_index / process_grid[1]) * tile_shape[1] +
      global_column % tile_shape[1];
  const std::size_t logical_rank =
      rank_order[process_row * process_grid[1] + process_column];
  const auto local_shape = BuildBlockCyclicLocalMatrixShape(
      global_shape, process_grid, tile_shape, rank_order, logical_rank);
  return {logical_rank,
          sam::local::CheckedAdd(
              {sam::local::CheckedMultiply({local_row, local_shape.columns}),
               local_column})};
}

std::size_t BlockCyclicLocalElementCount(
    std::array<std::size_t, 2> global_shape,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t> &rank_order,
    std::size_t logical_rank) {
  const auto shape = BuildBlockCyclicLocalMatrixShape(
      global_shape, process_grid, tile_shape, rank_order, logical_rank);
  return sam::local::CheckedMultiply({shape.rows, shape.columns});
}

DistributedMatrixShardView BuildDistributedMatrixShardView(
    const FactorizationLayout &layout, std::size_t logical_rank,
    const std::vector<sam::Complex> &local_payload) {
  const std::size_t expected = BlockCyclicLocalElementCount(
      layout.global_matrix_shape(), layout.process_grid(), layout.tile_shape(),
      layout.rank_order(), logical_rank);
  if (local_payload.size() != expected) {
    throw sam::local::LocalInputError(
        "rank-local distributed matrix payload size mismatch");
  }
  return DistributedMatrixShardView(&layout, logical_rank, &local_payload,
                                    nullptr);
}

DistributedMatrixShardView BuildDistributedMatrixShardView(
    const FactorizationLayout &layout, std::size_t logical_rank,
    std::shared_ptr<const std::vector<sam::Complex>> local_payload) {
  if (local_payload == nullptr) {
    throw sam::local::LocalInputError(
        "rank-local distributed matrix payload owner is null");
  }
  const std::size_t expected = BlockCyclicLocalElementCount(
      layout.global_matrix_shape(), layout.process_grid(), layout.tile_shape(),
      layout.rank_order(), logical_rank);
  if (local_payload->size() != expected) {
    throw sam::local::LocalInputError(
        "rank-local distributed matrix payload size mismatch");
  }
  const auto *payload = local_payload.get();
  return DistributedMatrixShardView(&layout, logical_rank, payload,
                                    std::move(local_payload));
}

DistributedSvdResult BuildDistributedSvdResult(
    const DistributedSvdExecutionPlan &plan, std::size_t logical_rank,
    std::vector<sam::Complex> local_u,
    std::vector<double> singular_values,
    std::vector<sam::Complex> local_vh) {
  return BuildDistributedSvdResult(
      plan, logical_rank, std::move(local_u), std::move(singular_values),
      std::move(local_vh), plan.rank_indexing_guard());
}

DistributedSvdResult BuildDistributedSvdResult(
    const DistributedSvdExecutionPlan &plan, std::size_t logical_rank,
    std::vector<sam::Complex> local_u,
    std::vector<double> singular_values,
    std::vector<sam::Complex> local_vh,
    LegacySvdRankIndexingGuard guard) {
  RequireLegacySvdRankIndexing(plan.rank_order(), guard);
  if (guard != plan.rank_indexing_guard()) {
    throw sam::local::LocalInputError(
        "distributed SVD result rank-indexing mode is inconsistent");
  }
  const std::size_t slot = plan.process_slot(logical_rank);
  if (local_u.size() != plan.u_elements_per_rank()[slot] ||
      local_vh.size() != plan.vh_elements_per_rank()[slot] ||
      singular_values.size() != plan.full_rank()) {
    throw sam::local::LocalInputError(
        "distributed SVD result does not match execution plan");
  }
  double previous = std::numeric_limits<double>::infinity();
  for (const double value : singular_values) {
    if (!std::isfinite(value) || value < 0.0 || value > previous) {
      throw sam::local::NumericalFailure(
          "distributed SVD returned an invalid singular spectrum");
    }
    previous = value;
  }
  const auto u_checksum = ComputeComplex128Checksum(local_u);
  const auto vh_checksum = ComputeComplex128Checksum(local_vh);
  return DistributedSvdResult(
      plan.backend_id(), plan.fingerprint(), logical_rank, std::move(local_u),
      std::move(singular_values), std::move(local_vh), u_checksum,
      vh_checksum, plan.vector_rank());
}

DistributedSvdBackend BuildDistributedSvdBackend(
    DistributedSvdCapabilities capabilities,
    DistributedSvdProviderFunctions functions) {
  if (!KnownProviderKind(capabilities.kind) ||
      !KnownReadiness(capabilities.readiness) ||
      capabilities.backend_id.empty() || capabilities.provider_version.empty() ||
      capabilities.build_manifest.empty() ||
      capabilities.integer_abi != DistributedSvdIntegerAbi::kLp64 ||
      capabilities.complex128_bytes != sizeof(sam::Complex) ||
      capabilities.complex128_alignment != alignof(sam::Complex) ||
      !capabilities.supports_economy_complex_svd ||
      !capabilities.supports_block_cyclic_layout ||
      !capabilities.supports_exact_workspace_estimate) {
    throw sam::local::LocalInputError(
        "distributed SVD capability is incompatible");
  }
  if (capabilities.readiness == DistributedSvdReadiness::kInterfaceOnly) {
    if (!capabilities.validation_manifest.empty() ||
        functions.estimate != nullptr || functions.factorize != nullptr) {
      throw sam::local::LocalInputError(
          "interface-only distributed backend cannot be executable");
    }
  } else if (capabilities.validation_manifest.empty() ||
      !functions.estimate || !functions.factorize) {
    throw sam::local::LocalInputError(
        "verified distributed backend lacks platform evidence or functions");
  }
  return DistributedSvdBackend(std::move(capabilities), std::move(functions));
}

DistributedSvdBackend BuildScalapackDistributedSvdBackend(
    std::string provider_version, std::string build_manifest) {
  return BuildDistributedSvdBackend(
      InterfaceCapabilities(DistributedSvdProviderKind::kScalapack,
                            "scalapack", std::move(provider_version),
                            std::move(build_manifest)),
      {nullptr, nullptr});
}

DistributedSvdBackend BuildSlateDistributedSvdBackend(
    std::string provider_version, std::string build_manifest) {
  return BuildDistributedSvdBackend(
      InterfaceCapabilities(DistributedSvdProviderKind::kSlate, "slate",
                            std::move(provider_version),
                            std::move(build_manifest)),
      {nullptr, nullptr});
}

DistributedSvdBackend BuildNativeMpiKmlDistributedSvdBackend(
    std::string provider_version, std::string build_manifest) {
  return BuildDistributedSvdBackend(
      InterfaceCapabilities(DistributedSvdProviderKind::kNativeMpiKml,
                            "native-mpi-kml", std::move(provider_version),
                            std::move(build_manifest)),
      {nullptr, nullptr});
}

DistributedSvdBackend BuildCustomDistributedSvdBackend(
    DistributedSvdCapabilities capabilities,
    DistributedSvdProviderFunctions functions) {
  if (capabilities.kind != DistributedSvdProviderKind::kCustom) {
    throw sam::local::LocalInputError(
        "custom distributed SVD adapter has the wrong provider kind");
  }
  return BuildDistributedSvdBackend(std::move(capabilities), functions);
}

DistributedSvdBackendSet BuildDistributedSvdBackendSet(
    std::vector<std::unique_ptr<DistributedSvdBackend>> backends) {
  if (std::any_of(backends.begin(), backends.end(),
                  [](const auto &backend) { return backend == nullptr; })) {
    throw sam::local::LocalInputError(
        "distributed backend set contains a null backend");
  }
  std::sort(backends.begin(), backends.end(),
            [](const auto &left, const auto &right) {
              return left->capabilities().backend_id <
                     right->capabilities().backend_id;
            });
  for (std::size_t index = 0; index < backends.size(); ++index) {
    if (index != 0 && backends[index - 1]->capabilities().backend_id ==
                          backends[index]->capabilities().backend_id) {
      throw sam::local::LocalInputError(
          "duplicate distributed SVD backend identifier");
    }
  }
  return DistributedSvdBackendSet(std::move(backends));
}

}  // namespace sam::distributed
