#include "distributed/distributed_orthogonalization.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>
#include <utility>

namespace sam::distributed {
namespace {

constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

void HashByte(std::uint64_t *hash, std::uint8_t value) {
  *hash ^= value;
  *hash *= kFnvPrime;
}

void HashU64(std::uint64_t *hash, std::uint64_t value) {
  for (std::size_t index = 0; index < 8; ++index) {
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

bool KnownSide(FactorizationSide side) {
  return side == FactorizationSide::kLeftBoundaryQr ||
         side == FactorizationSide::kRightBoundaryLq;
}

bool KnownStorage(TriangularFactorStorage storage) {
  return storage == TriangularFactorStorage::kReplicated ||
         storage == TriangularFactorStorage::kBlockCyclic;
}

bool KnownReadiness(OrthogonalizationReadiness readiness) {
  return readiness == OrthogonalizationReadiness::kInterfaceOnly ||
         readiness == OrthogonalizationReadiness::kPlatformVerified;
}

void ValidateFinitePayload(const std::vector<sam::Complex> &payload,
                           const char *message) {
  for (const auto &value : payload) {
    if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
      throw sam::local::NumericalFailure(message);
    }
  }
}

void RequirePlanBinding(const OrthogonalizationCapabilities &capabilities,
                        const OrthogonalizationPlan &plan) {
  if (plan.backend_id() != capabilities.backend_id ||
      plan.provider_version() != capabilities.provider_version ||
      plan.build_manifest() != capabilities.build_manifest ||
      plan.validation_manifest() != capabilities.validation_manifest) {
    throw sam::local::LocalInputError(
        "orthogonalization plan does not match provider");
  }
}

std::size_t ProcessSlot(const std::vector<std::size_t> &rank_order,
                        std::size_t logical_rank) {
  const auto found =
      std::find(rank_order.begin(), rank_order.end(), logical_rank);
  if (found == rank_order.end()) {
    throw sam::local::LocalInputError(
        "logical rank is absent from the orthogonalization process grid");
  }
  return static_cast<std::size_t>(found - rank_order.begin());
}

}  // namespace

OrthogonalizationPlan::OrthogonalizationPlan(
    OrthogonalizationCapabilities capabilities,
    const FactorizationLayout &layout,
    std::vector<ReductionTreeEdge> reduction_tree,
    TriangularFactorStorage triangular_storage,
    std::array<std::size_t, 2> implicit_shape,
    std::array<std::size_t, 2> triangular_shape,
    std::vector<std::size_t> input_elements_per_rank,
    std::vector<std::size_t> implicit_elements_per_rank,
    std::vector<std::size_t> triangular_elements_per_rank,
    std::size_t per_rank_budget_bytes,
    OrthogonalizationResourceEstimate estimate,
    std::vector<OrthogonalizationResourceEstimate> rank_estimates,
    std::uint64_t fingerprint)
    : capabilities_(std::move(capabilities)),
      side_(layout.side()),
      process_group_id_(layout.process_group_id()),
      input_layout_fingerprint_(layout.fingerprint()),
      global_shape_(layout.global_matrix_shape()),
      process_grid_(layout.process_grid()),
      tile_shape_(layout.tile_shape()),
      rank_order_(layout.rank_order()),
      reduction_tree_(std::move(reduction_tree)),
      triangular_storage_(triangular_storage),
      implicit_shape_(implicit_shape),
      triangular_shape_(triangular_shape),
      input_elements_per_rank_(std::move(input_elements_per_rank)),
      implicit_elements_per_rank_(std::move(implicit_elements_per_rank)),
      triangular_elements_per_rank_(
          std::move(triangular_elements_per_rank)),
      per_rank_budget_bytes_(per_rank_budget_bytes),
      estimate_(estimate),
      rank_estimates_(std::move(rank_estimates)),
      fingerprint_(fingerprint) {}

const std::string &OrthogonalizationPlan::backend_id() const noexcept {
  return capabilities_.backend_id;
}
const std::string &OrthogonalizationPlan::provider_version() const noexcept {
  return capabilities_.provider_version;
}
const std::string &OrthogonalizationPlan::build_manifest() const noexcept {
  return capabilities_.build_manifest;
}
const std::string &OrthogonalizationPlan::validation_manifest()
    const noexcept {
  return capabilities_.validation_manifest;
}
FactorizationSide OrthogonalizationPlan::side() const noexcept {
  return side_;
}
const std::string &OrthogonalizationPlan::process_group_id() const noexcept {
  return process_group_id_;
}
std::uint64_t OrthogonalizationPlan::input_layout_fingerprint()
    const noexcept {
  return input_layout_fingerprint_;
}
std::array<std::size_t, 2> OrthogonalizationPlan::global_shape()
    const noexcept {
  return global_shape_;
}
std::array<std::size_t, 2> OrthogonalizationPlan::process_grid()
    const noexcept {
  return process_grid_;
}
std::array<std::size_t, 2> OrthogonalizationPlan::tile_shape()
    const noexcept {
  return tile_shape_;
}
const std::vector<std::size_t> &OrthogonalizationPlan::rank_order()
    const noexcept {
  return rank_order_;
}
const std::vector<ReductionTreeEdge> &OrthogonalizationPlan::reduction_tree()
    const noexcept {
  return reduction_tree_;
}
TriangularFactorStorage OrthogonalizationPlan::triangular_storage()
    const noexcept {
  return triangular_storage_;
}
std::array<std::size_t, 2> OrthogonalizationPlan::implicit_shape()
    const noexcept {
  return implicit_shape_;
}
std::array<std::size_t, 2> OrthogonalizationPlan::triangular_shape()
    const noexcept {
  return triangular_shape_;
}
const std::vector<std::size_t> &
OrthogonalizationPlan::input_elements_per_rank() const noexcept {
  return input_elements_per_rank_;
}
const std::vector<std::size_t> &
OrthogonalizationPlan::implicit_elements_per_rank() const noexcept {
  return implicit_elements_per_rank_;
}
const std::vector<std::size_t> &
OrthogonalizationPlan::triangular_elements_per_rank() const noexcept {
  return triangular_elements_per_rank_;
}
std::size_t OrthogonalizationPlan::per_rank_budget_bytes() const noexcept {
  return per_rank_budget_bytes_;
}
const OrthogonalizationResourceEstimate &OrthogonalizationPlan::estimate()
    const noexcept {
  return estimate_;
}
const std::vector<OrthogonalizationResourceEstimate> &
OrthogonalizationPlan::rank_estimates() const noexcept {
  return rank_estimates_;
}

std::size_t OrthogonalizationPlan::process_slot(
    std::size_t logical_rank) const {
  return ProcessSlot(rank_order_, logical_rank);
}
std::uint64_t OrthogonalizationPlan::fingerprint() const noexcept {
  return fingerprint_;
}

DistributedImplicitOrthogonalFactor::DistributedImplicitOrthogonalFactor(
    std::uint64_t plan_fingerprint, std::size_t logical_rank,
    std::array<std::size_t, 2> global_shape,
    std::vector<sam::Complex> local_payload, std::uint64_t checksum)
    : plan_fingerprint_(plan_fingerprint),
      logical_rank_(logical_rank),
      global_shape_(global_shape),
      local_payload_(std::move(local_payload)),
      checksum_(checksum) {}

std::uint64_t DistributedImplicitOrthogonalFactor::plan_fingerprint()
    const noexcept {
  return plan_fingerprint_;
}
std::size_t DistributedImplicitOrthogonalFactor::logical_rank()
    const noexcept {
  return logical_rank_;
}
std::array<std::size_t, 2>
DistributedImplicitOrthogonalFactor::global_shape() const noexcept {
  return global_shape_;
}
const std::vector<sam::Complex> &
DistributedImplicitOrthogonalFactor::local_payload() const noexcept {
  return local_payload_;
}
std::uint64_t DistributedImplicitOrthogonalFactor::checksum() const noexcept {
  return checksum_;
}

DistributedTriangularFactor::DistributedTriangularFactor(
    std::uint64_t plan_fingerprint, std::size_t logical_rank,
    std::string process_group_id, FactorizationSide side,
    TriangularFactorStorage storage,
    std::array<std::size_t, 2> global_shape,
    std::vector<sam::Complex> local_payload, std::uint64_t checksum)
    : plan_fingerprint_(plan_fingerprint),
      logical_rank_(logical_rank),
      process_group_id_(std::move(process_group_id)),
      side_(side),
      storage_(storage),
      global_shape_(global_shape),
      local_payload_(std::move(local_payload)),
      checksum_(checksum) {}

std::uint64_t DistributedTriangularFactor::plan_fingerprint()
    const noexcept {
  return plan_fingerprint_;
}
std::size_t DistributedTriangularFactor::logical_rank() const noexcept {
  return logical_rank_;
}
const std::string &DistributedTriangularFactor::process_group_id()
    const noexcept {
  return process_group_id_;
}
FactorizationSide DistributedTriangularFactor::side() const noexcept {
  return side_;
}
TriangularFactorStorage DistributedTriangularFactor::storage() const noexcept {
  return storage_;
}
std::array<std::size_t, 2> DistributedTriangularFactor::global_shape()
    const noexcept {
  return global_shape_;
}
const std::vector<sam::Complex> &
DistributedTriangularFactor::local_payload() const noexcept {
  return local_payload_;
}
std::uint64_t DistributedTriangularFactor::checksum() const noexcept {
  return checksum_;
}

DistributedOrthogonalizationResult::DistributedOrthogonalizationResult(
    std::string backend_id,
    DistributedImplicitOrthogonalFactor implicit_factor,
    DistributedTriangularFactor triangular_factor)
    : backend_id_(std::move(backend_id)),
      implicit_factor_(std::move(implicit_factor)),
      triangular_factor_(std::move(triangular_factor)) {}

const std::string &DistributedOrthogonalizationResult::backend_id()
    const noexcept {
  return backend_id_;
}
const DistributedImplicitOrthogonalFactor &
DistributedOrthogonalizationResult::implicit_factor() const noexcept {
  return implicit_factor_;
}
const DistributedTriangularFactor &
DistributedOrthogonalizationResult::triangular_factor() const noexcept {
  return triangular_factor_;
}

std::vector<sam::Complex>
DistributedOrthogonalizationResult::TakeImplicitLocalPayload() noexcept {
  return std::move(implicit_factor_.local_payload_);
}

std::vector<sam::Complex>
DistributedOrthogonalizationResult::TakeTriangularLocalPayload() noexcept {
  return std::move(triangular_factor_.local_payload_);
}

RankLocalBackTransformResult::RankLocalBackTransformResult(
    std::uint64_t plan_fingerprint, std::size_t logical_rank,
    std::vector<sam::Complex> local_payload, std::uint64_t checksum)
    : plan_fingerprint_(plan_fingerprint),
      logical_rank_(logical_rank),
      local_payload_(std::move(local_payload)),
      checksum_(checksum) {}

std::uint64_t RankLocalBackTransformResult::plan_fingerprint()
    const noexcept {
  return plan_fingerprint_;
}
std::size_t RankLocalBackTransformResult::logical_rank() const noexcept {
  return logical_rank_;
}
const std::vector<sam::Complex> &
RankLocalBackTransformResult::local_payload() const {
  if(output_layout_.enabled()) throw sam::local::LocalInputError("physical output cannot be read as a compact matrix");
  return local_payload_;
}
std::uint64_t RankLocalBackTransformResult::checksum() const noexcept {
  return checksum_;
}

DistributedOrthogonalizationBackend::DistributedOrthogonalizationBackend(
    OrthogonalizationCapabilities capabilities,
    OrthogonalizationProviderFunctions functions)
    : capabilities_(std::move(capabilities)), functions_(std::move(functions)) {}

const OrthogonalizationCapabilities &
DistributedOrthogonalizationBackend::capabilities() const noexcept {
  return capabilities_;
}

std::vector<ReductionTreeEdge> BuildDeterministicReductionTree(
    const std::vector<std::size_t> &rank_order) {
  if (rank_order.empty()) {
    throw sam::local::LocalInputError(
        "orthogonalization rank order must be nonempty");
  }
  std::unordered_set<std::size_t> unique;
  for (const std::size_t rank : rank_order) {
    if (!unique.insert(rank).second) {
      throw sam::local::LocalInputError(
          "orthogonalization rank order contains duplicates");
    }
  }
  std::vector<ReductionTreeEdge> result;
  result.reserve(rank_order.size() - 1);
  std::vector<std::size_t> active = rank_order;
  std::size_t level = 0;
  while (active.size() > 1) {
    std::vector<std::size_t> survivors;
    survivors.reserve((active.size() + 1) / 2);
    std::size_t ordinal = 0;
    for (std::size_t index = 0; index < active.size(); index += 2) {
      if (index + 1 == active.size()) {
        survivors.push_back(active[index]);
        continue;
      }
      result.push_back(
          {level, ordinal, active[index], active[index + 1]});
      survivors.push_back(active[index]);
      ++ordinal;
    }
    active = std::move(survivors);
    ++level;
  }
  return result;
}

OrthogonalizationPlan DistributedOrthogonalizationBackend::Plan(
    const FactorizationLayout &layout,
    TriangularFactorStorage triangular_storage,
    std::size_t per_rank_budget_bytes) const {
  if (capabilities_.readiness !=
      OrthogonalizationReadiness::kPlatformVerified) {
    throw DistributedBackendUnavailable(
        "distributed orthogonalization backend is not platform verified");
  }
  if (!KnownSide(layout.side()) || !KnownStorage(triangular_storage) ||
      per_rank_budget_bytes == 0 ||
      (layout.side() == FactorizationSide::kLeftBoundaryQr &&
       !capabilities_.supports_tsqr) ||
      (layout.side() == FactorizationSide::kRightBoundaryLq &&
       !capabilities_.supports_tslq)) {
    throw sam::local::LocalInputError(
        "distributed orthogonalization request is incompatible");
  }

  const auto shape = layout.global_matrix_shape();
  const auto grid = layout.process_grid();
  const auto tile = layout.tile_shape();
  const std::size_t rank = std::min(shape[0], shape[1]);
  const std::array<std::size_t, 2> implicit_shape =
      layout.side() == FactorizationSide::kLeftBoundaryQr
          ? std::array<std::size_t, 2>{shape[0], rank}
          : std::array<std::size_t, 2>{rank, shape[1]};
  const std::array<std::size_t, 2> triangular_shape =
      layout.side() == FactorizationSide::kLeftBoundaryQr
          ? std::array<std::size_t, 2>{rank, shape[1]}
          : std::array<std::size_t, 2>{shape[0], rank};
  const std::size_t world_size = layout.rank_order().size();
  std::vector<std::size_t> input_counts(world_size);
  std::vector<std::size_t> implicit_counts(world_size);
  std::vector<std::size_t> triangular_counts(world_size);
  const std::size_t replicated_triangular = sam::local::CheckedMultiply(
      {triangular_shape[0], triangular_shape[1]});
  for (std::size_t slot = 0; slot < world_size; ++slot) {
    const std::size_t logical_rank = layout.rank_order()[slot];
    input_counts[slot] = BlockCyclicLocalElementCount(
        shape, grid, tile, layout.rank_order(), logical_rank);
    implicit_counts[slot] = BlockCyclicLocalElementCount(
        implicit_shape, grid, tile, layout.rank_order(), logical_rank);
    triangular_counts[slot] =
        triangular_storage == TriangularFactorStorage::kReplicated
            ? replicated_triangular
            : BlockCyclicLocalElementCount(
                  triangular_shape, grid, tile, layout.rank_order(),
                  logical_rank);
  }
  auto tree = BuildDeterministicReductionTree(layout.rank_order());
  const OrthogonalizationEstimateRequest request{
      layout.side(),
      shape,
      grid,
      tile,
      world_size,
      tree.size(),
      *std::max_element(input_counts.begin(), input_counts.end()),
      *std::max_element(implicit_counts.begin(), implicit_counts.end()),
      *std::max_element(triangular_counts.begin(), triangular_counts.end()),
      per_rank_budget_bytes,
      layout.rank_order(),
      input_counts,
      implicit_counts,
      triangular_counts};
  std::vector<OrthogonalizationResourceEstimate> rank_estimates;
  if (functions_.rank_memory) {
    rank_estimates = functions_.rank_memory(request);
  } else {
    rank_estimates.assign(world_size, functions_.estimate(request));
  }
  if (rank_estimates.size() != world_size) {
    throw sam::local::InternalFault(
        "orthogonalization rank-memory vector has the wrong size");
  }
  for (std::size_t rank = 0; rank < world_size; ++rank) {
    const auto &rank_estimate = rank_estimates[rank];
    const std::size_t minimum_resident_bytes = sam::local::CheckedMultiply(
        {input_counts[rank], sizeof(sam::Complex)});
    const std::size_t minimum_implicit_bytes = sam::local::CheckedMultiply(
        {implicit_counts[rank], sizeof(sam::Complex)});
    const std::size_t minimum_triangular_bytes = sam::local::CheckedMultiply(
        {triangular_counts[rank], sizeof(sam::Complex)});
    if (rank_estimate.resident_bytes_per_rank < minimum_resident_bytes ||
        rank_estimate.implicit_factor_bytes_per_rank < minimum_implicit_bytes ||
        rank_estimate.triangular_factor_bytes_per_rank <
            minimum_triangular_bytes) {
      throw sam::local::InternalFault(
          "orthogonalization rank-memory estimate omits required storage");
    }
    const std::size_t checked_total = sam::local::CheckedAdd(
        {rank_estimate.resident_bytes_per_rank,
         rank_estimate.temporary_bytes_per_rank,
         rank_estimate.communication_staging_bytes_per_rank,
         rank_estimate.implicit_factor_bytes_per_rank,
         rank_estimate.triangular_factor_bytes_per_rank,
         rank_estimate.back_transform_staging_bytes_per_rank,
         rank_estimate.safety_reserve_bytes_per_rank});
    if (checked_total != rank_estimate.total_peak_bytes_per_rank) {
      throw sam::local::InternalFault(
          "orthogonalization rank-memory total is inconsistent");
    }
    if (checked_total > per_rank_budget_bytes) {
      throw sam::local::ResourceLimit(
          "orthogonalization rank-memory estimate exceeds per-rank budget");
    }
  }
  const auto maximum_rank = std::max_element(
      rank_estimates.begin(), rank_estimates.end(),
      [](const auto &left, const auto &right) {
        return left.total_peak_bytes_per_rank < right.total_peak_bytes_per_rank;
      });
  const OrthogonalizationResourceEstimate estimate = *maximum_rank;

  std::uint64_t fingerprint = kFnvOffset;
  HashString(&fingerprint, "sam.orthogonalization_plan.v2");
  HashString(&fingerprint, capabilities_.backend_id);
  HashString(&fingerprint, capabilities_.provider_version);
  HashString(&fingerprint, capabilities_.build_manifest);
  HashString(&fingerprint, capabilities_.validation_manifest);
  HashSize(&fingerprint, static_cast<std::size_t>(layout.side()));
  HashString(&fingerprint, layout.process_group_id());
  HashU64(&fingerprint, layout.fingerprint());
  for (const auto value : shape) HashSize(&fingerprint, value);
  for (const auto value : grid) HashSize(&fingerprint, value);
  for (const auto value : tile) HashSize(&fingerprint, value);
  HashSizes(&fingerprint, layout.rank_order());
  HashSize(&fingerprint, static_cast<std::size_t>(triangular_storage));
  for (const auto &edge : tree) {
    HashSize(&fingerprint, edge.level);
    HashSize(&fingerprint, edge.ordinal);
    HashSize(&fingerprint, edge.receiver_rank);
    HashSize(&fingerprint, edge.sender_rank);
  }
  HashSizes(&fingerprint, input_counts);
  HashSizes(&fingerprint, implicit_counts);
  HashSizes(&fingerprint, triangular_counts);
  HashSize(&fingerprint, per_rank_budget_bytes);
  HashSize(&fingerprint, estimate.resident_bytes_per_rank);
  HashSize(&fingerprint, estimate.temporary_bytes_per_rank);
  HashSize(&fingerprint, estimate.communication_staging_bytes_per_rank);
  HashSize(&fingerprint, estimate.implicit_factor_bytes_per_rank);
  HashSize(&fingerprint, estimate.triangular_factor_bytes_per_rank);
  HashSize(&fingerprint, estimate.back_transform_staging_bytes_per_rank);
  HashSize(&fingerprint, estimate.safety_reserve_bytes_per_rank);
  HashSize(&fingerprint, estimate.total_peak_bytes_per_rank);
  for (const auto &rank_estimate : rank_estimates) {
    HashSize(&fingerprint, rank_estimate.resident_bytes_per_rank);
    HashSize(&fingerprint, rank_estimate.temporary_bytes_per_rank);
    HashSize(&fingerprint,
             rank_estimate.communication_staging_bytes_per_rank);
    HashSize(&fingerprint, rank_estimate.implicit_factor_bytes_per_rank);
    HashSize(&fingerprint, rank_estimate.triangular_factor_bytes_per_rank);
    HashSize(&fingerprint,
             rank_estimate.back_transform_staging_bytes_per_rank);
    HashSize(&fingerprint, rank_estimate.safety_reserve_bytes_per_rank);
    HashSize(&fingerprint, rank_estimate.total_peak_bytes_per_rank);
  }
  return OrthogonalizationPlan(
      capabilities_, layout, std::move(tree), triangular_storage,
      implicit_shape, triangular_shape, std::move(input_counts),
      std::move(implicit_counts), std::move(triangular_counts),
      per_rank_budget_bytes, estimate, std::move(rank_estimates), fingerprint);
}

DistributedOrthogonalizationResult
DistributedOrthogonalizationBackend::Factorize(
    const DistributedMatrixShardView &matrix,
    const OrthogonalizationPlan &plan) const {
  ValidateFactorizationInput(matrix, plan);
  return FactorizePrepared(matrix, plan);
}

void DistributedOrthogonalizationBackend::ValidateFactorizationInput(
    const DistributedMatrixShardView &matrix,
    const OrthogonalizationPlan &plan) const {
  if (capabilities_.readiness !=
      OrthogonalizationReadiness::kPlatformVerified) {
    throw DistributedBackendUnavailable(
        "distributed orthogonalization backend is not platform verified");
  }
  RequirePlanBinding(capabilities_, plan);
  const auto &layout = matrix.layout();
  if (plan.side() != layout.side() ||
      plan.process_group_id() != layout.process_group_id() ||
      plan.input_layout_fingerprint() != layout.fingerprint() ||
      plan.global_shape() != layout.global_matrix_shape() ||
      plan.process_grid() != layout.process_grid() ||
      plan.tile_shape() != layout.tile_shape() ||
      plan.rank_order() != layout.rank_order() ||
      ProcessSlot(plan.rank_order(), matrix.logical_rank()) >=
          plan.rank_order().size() ||
      matrix.local_payload().size() !=
          plan.input_elements_per_rank()[
              plan.process_slot(matrix.logical_rank())]) {
    throw sam::local::LocalInputError(
        "orthogonalization input does not match execution plan");
  }
}

DistributedOrthogonalizationResult
DistributedOrthogonalizationBackend::FactorizePrepared(
    const DistributedMatrixShardView &matrix,
    const OrthogonalizationPlan &plan) const {
  auto result = functions_.factorize(matrix, plan);
  const std::size_t logical_rank = matrix.logical_rank();
  const std::size_t slot = plan.process_slot(logical_rank);
  const auto &implicit = result.implicit_factor();
  const auto &triangular = result.triangular_factor();
  if (result.backend_id() != plan.backend_id() ||
      implicit.plan_fingerprint() != plan.fingerprint() ||
      triangular.plan_fingerprint() != plan.fingerprint() ||
      implicit.logical_rank() != logical_rank ||
      triangular.logical_rank() != logical_rank ||
      implicit.global_shape() != plan.implicit_shape() ||
      triangular.global_shape() != plan.triangular_shape() ||
      triangular.side() != plan.side() ||
      triangular.storage() != plan.triangular_storage() ||
      implicit.local_payload().size() !=
          plan.implicit_elements_per_rank()[slot] ||
      triangular.local_payload().size() !=
          plan.triangular_elements_per_rank()[slot]) {
    throw sam::local::InternalFault(
        "orthogonalization provider result binding is invalid");
  }
  // The private result builder validated and checksummed these owned payloads.
  // Their public access is immutable; retain binding checks without rescanning.
  return result;
}

ValidatedOrthogonalizationApplyInput::ValidatedOrthogonalizationApplyInput(
    const DistributedOrthogonalizationBackend* backend,
    const DistributedImplicitOrthogonalFactor* implicit,
    const RankLocalBackTransformInput* input,const OrthogonalizationPlan* plan) noexcept
    :backend_(backend),implicit_(implicit),input_(input),plan_(plan) {}
ValidatedOrthogonalizationApplyInput::ValidatedOrthogonalizationApplyInput(
    ValidatedOrthogonalizationApplyInput&& other) noexcept
    :backend_(std::exchange(other.backend_,nullptr)),
     implicit_(std::exchange(other.implicit_,nullptr)),
     input_(std::exchange(other.input_,nullptr)),plan_(std::exchange(other.plan_,nullptr)) {}
ValidatedOrthogonalizationApplyInput& ValidatedOrthogonalizationApplyInput::operator=(
    ValidatedOrthogonalizationApplyInput&& other) noexcept {
  if(this!=&other) {
    backend_=std::exchange(other.backend_,nullptr);implicit_=std::exchange(other.implicit_,nullptr);
    input_=std::exchange(other.input_,nullptr);plan_=std::exchange(other.plan_,nullptr);
  }
  return *this;
}

ValidatedOrthogonalizationApplyInput DistributedOrthogonalizationBackend::ValidateApplyInput(
    const DistributedImplicitOrthogonalFactor &implicit_factor,
    const RankLocalBackTransformInput &input,const OrthogonalizationPlan &plan) const {
  if (capabilities_.readiness != OrthogonalizationReadiness::kPlatformVerified) {
    throw DistributedBackendUnavailable(
        "distributed orthogonalization backend is not platform verified");
  }
  RequirePlanBinding(capabilities_, plan);
  if (input.plan_fingerprint() != plan.fingerprint() ||
      input.logical_rank() != implicit_factor.logical_rank() ||
      implicit_factor.plan_fingerprint() != plan.fingerprint() ||
      ProcessSlot(plan.rank_order(), implicit_factor.logical_rank()) >= plan.rank_order().size() ||
      implicit_factor.global_shape() != plan.implicit_shape() ||
      implicit_factor.local_payload().size() !=
          plan.implicit_elements_per_rank()[plan.process_slot(implicit_factor.logical_rank())]) {
    throw sam::local::LocalInputError("implicit orthogonal factor does not match apply plan");
  }
#if defined(SAM_ORTHOGONALIZATION_DEEP_DIAGNOSTICS)
  // Local tests deliberately violate the immutable-Q contract with const_cast.
  if (implicit_factor.checksum() != ComputeComplex128Checksum(implicit_factor.local_payload()))
    throw sam::local::LocalInputError("implicit orthogonal factor does not match apply plan");
#endif
  // Recheck a borrowed input's shape/count at the actual readiness boundary.
  const auto checked=BuildRankLocalBackTransformInput(plan,input.logical_rank(),
      input.input_global_shape(),input.output_global_shape(),input.local_payload(),input.output_layout());
  if(checked.expected_output_elements()!=input.expected_output_elements())
    throw sam::local::LocalInputError("back-transform expected output count changed");
  if(input.output_layout().enabled() && !supports_physical_output())
    throw sam::local::LocalInputError("provider does not support physical output packing");
  ValidateFinitePayload(input.local_payload(),"back-transform input is nonfinite");
  return ValidatedOrthogonalizationApplyInput(this,&implicit_factor,&input,&plan);
}

RankLocalBackTransformResult DistributedOrthogonalizationBackend::ApplyPrepared(
    ValidatedOrthogonalizationApplyInput preparation) const {
  if(preparation.backend_!=this || !preparation.implicit_ || !preparation.input_ || !preparation.plan_)
    throw sam::local::LocalInputError("back-transform readiness authority is absent or belongs to another backend");
  const auto& implicit_factor=*preparation.implicit_;
  const auto& input=*preparation.input_;const auto& plan=*preparation.plan_;
  auto result = functions_.apply(implicit_factor, input, plan);
  if (result.plan_fingerprint() != plan.fingerprint() ||
      result.logical_rank() != implicit_factor.logical_rank() ||
      result.local_element_count() != input.expected_output_elements() ||
      result.output_layout().left_bond != input.output_layout().left_bond ||
      result.output_layout().active_extent != input.output_layout().active_extent ||
      result.output_layout().right_bond != input.output_layout().right_bond) {
    throw sam::local::InternalFault("back-transform provider result binding is invalid");
  }
  // BuildRankLocalBackTransformResult already validated this immutable payload.
  return result;
}

RankLocalBackTransformResult DistributedOrthogonalizationBackend::Apply(
    const DistributedImplicitOrthogonalFactor &implicit_factor,
    const RankLocalBackTransformInput &input,const OrthogonalizationPlan &plan) const {
  return ApplyPrepared(ValidateApplyInput(implicit_factor,input,plan));
}

std::vector<sam::Complex> RankLocalBackTransformResult::TakeLocalPayload() && noexcept {
  plan_fingerprint_=0;checksum_=0;
  logical_rank_=std::numeric_limits<std::size_t>::max();
  std::vector<sam::Complex> result;result.swap(local_payload_);return result;
}
std::vector<OrthogonalizationApplyResourceEstimate>
DistributedOrthogonalizationBackend::RankApplyMemory(
    const OrthogonalizationPlan &plan,
    const std::array<std::size_t, 2> input_global_shape,
    const std::array<std::size_t, 2> output_global_shape) const {
  RequirePlanBinding(capabilities_, plan);
  const auto implicit_shape = plan.implicit_shape();
  const bool shape_valid =
      plan.side() == FactorizationSide::kLeftBoundaryQr
          ? input_global_shape[0] == implicit_shape[1] &&
                output_global_shape ==
                    std::array<std::size_t, 2>{implicit_shape[0],
                                               input_global_shape[1]}
          : input_global_shape[1] == implicit_shape[0] &&
                output_global_shape ==
                    std::array<std::size_t, 2>{input_global_shape[0],
                                               implicit_shape[1]};
  if (!shape_valid || input_global_shape[0] == 0 ||
      input_global_shape[1] == 0) {
    throw sam::local::LocalInputError(
        "orthogonalization Apply memory geometry is incompatible");
  }
  std::vector<OrthogonalizationApplyResourceEstimate> result;
  if (functions_.apply_memory) {
    result = functions_.apply_memory(plan, input_global_shape,
                                     output_global_shape);
  } else {
    result.resize(plan.rank_order().size());
    for (std::size_t slot = 0; slot < plan.rank_order().size(); ++slot) {
      const std::size_t logical_rank = plan.rank_order()[slot];
      const std::size_t input_elements = BlockCyclicLocalElementCount(
          input_global_shape, plan.process_grid(), plan.tile_shape(),
          plan.rank_order(), logical_rank);
      const std::size_t output_elements = BlockCyclicLocalElementCount(
          output_global_shape, plan.process_grid(), plan.tile_shape(),
          plan.rank_order(), logical_rank);
      const std::size_t implicit_bytes = sam::local::CheckedMultiply(
          {plan.implicit_elements_per_rank()[slot],
           sizeof(sam::Complex)});
      const std::size_t input_bytes = sam::local::CheckedMultiply(
          {input_elements, sizeof(sam::Complex)});
      const std::size_t output_bytes = sam::local::CheckedMultiply(
          {output_elements, sizeof(sam::Complex)});
      result[slot] = {
          implicit_bytes, input_bytes, output_bytes,
          sam::local::CheckedAdd({implicit_bytes, input_bytes, output_bytes})};
    }
  }
  if (result.size() != plan.rank_order().size()) {
    throw sam::local::InternalFault(
        "orthogonalization Apply memory vector has the wrong size");
  }
  for (const auto &rank : result) {
    if (sam::local::CheckedAdd({rank.implicit_conversion_bytes,
                                rank.input_conversion_bytes,
                                rank.output_work_bytes}) !=
        rank.total_staging_bytes) {
      throw sam::local::InternalFault(
          "orthogonalization Apply memory total is inconsistent");
    }
  }
  return result;
}

RankLocalBackTransformInput::RankLocalBackTransformInput(
    const std::uint64_t plan_fingerprint,
    const std::array<std::size_t, 2> input_global_shape,
    const std::array<std::size_t, 2> output_global_shape,
    const std::size_t logical_rank,
    const std::vector<sam::Complex> *const local_payload,
    const std::size_t expected_output_elements, const BackTransformOutputLayout output_layout)
    : plan_fingerprint_(plan_fingerprint),
      input_global_shape_(input_global_shape),
      output_global_shape_(output_global_shape),
      logical_rank_(logical_rank),
      local_payload_(local_payload),
      expected_output_elements_(expected_output_elements), output_layout_(output_layout) {}

std::uint64_t RankLocalBackTransformInput::plan_fingerprint() const noexcept {
  return plan_fingerprint_;
}

std::array<std::size_t, 2>
RankLocalBackTransformInput::input_global_shape() const noexcept {
  return input_global_shape_;
}

std::array<std::size_t, 2>
RankLocalBackTransformInput::output_global_shape() const noexcept {
  return output_global_shape_;
}

std::size_t RankLocalBackTransformInput::logical_rank() const noexcept {
  return logical_rank_;
}

const std::vector<sam::Complex> &
RankLocalBackTransformInput::local_payload() const noexcept {
  return *local_payload_;
}

std::size_t
RankLocalBackTransformInput::expected_output_elements() const noexcept {
  return expected_output_elements_;
}

DistributedOrthogonalizationResult BuildDistributedOrthogonalizationResult(
    const OrthogonalizationPlan &plan, std::size_t logical_rank,
    std::vector<sam::Complex> local_implicit,
    std::vector<sam::Complex> local_triangular) {
  const std::size_t slot = plan.process_slot(logical_rank);
  if (
      local_implicit.size() !=
          plan.implicit_elements_per_rank()[slot] ||
      local_triangular.size() !=
          plan.triangular_elements_per_rank()[slot]) {
    throw sam::local::LocalInputError(
        "orthogonalization result does not match execution plan");
  }
  ValidateFinitePayload(local_implicit,
                        "orthogonalization implicit factor is nonfinite");
  ValidateFinitePayload(local_triangular,
                        "orthogonalization triangular factor is nonfinite");
  const auto implicit_checksum = ComputeComplex128Checksum(local_implicit);
  const auto triangular_checksum =
      ComputeComplex128Checksum(local_triangular);
  return DistributedOrthogonalizationResult(
      plan.backend_id(),
      DistributedImplicitOrthogonalFactor(
          plan.fingerprint(), logical_rank, plan.implicit_shape(),
          std::move(local_implicit), implicit_checksum),
      DistributedTriangularFactor(
          plan.fingerprint(), logical_rank, plan.process_group_id(), plan.side(),
          plan.triangular_storage(), plan.triangular_shape(),
          std::move(local_triangular), triangular_checksum));
}

RankLocalBackTransformResult BuildRankLocalBackTransformResult(
    const OrthogonalizationPlan &plan, std::size_t logical_rank,
    std::vector<sam::Complex> local_payload,
    std::size_t expected_output_elements) {
  if (ProcessSlot(plan.rank_order(), logical_rank) >=
          plan.rank_order().size() ||
      local_payload.size() != expected_output_elements) {
    throw sam::local::LocalInputError(
        "rank-local back-transform result has the wrong size");
  }
  ValidateFinitePayload(local_payload, "back-transform output is nonfinite");
  const auto checksum = ComputeComplex128Checksum(local_payload);
  return RankLocalBackTransformResult(
      plan.fingerprint(), logical_rank, std::move(local_payload), checksum);
}

std::size_t RankLocalBackTransformResult::local_element_count() const {
  std::size_t n=local_payload_.size();
  for(const auto& p:output_pieces_) n=sam::local::CheckedAdd({n,p.size()});
  return n;
}
std::vector<std::vector<sam::Complex>> RankLocalBackTransformResult::TakeOutputPieces() && noexcept {
  plan_fingerprint_=0;checksum_=0;output_layout_={};
  logical_rank_=std::numeric_limits<std::size_t>::max();
  return std::move(output_pieces_);
}
std::uint64_t ComputeBackTransformPiecesChecksum(const std::vector<std::vector<sam::Complex>>& pieces) {
  std::uint64_t hash=UINT64_C(14695981039346656037);
  const auto word=[&](std::uint64_t value){for(unsigned s=0;s<64;s+=8){hash^=(value>>s)&255;hash*=UINT64_C(1099511628211);}};
  word(pieces.size());
  for(const auto& p:pieces){
    std::uint64_t checksum=0;
    if(!TryComputeFiniteComplex128Checksum(p,&checksum))
      throw sam::local::NumericalFailure("back-transform physical output is nonfinite");
    word(p.size());word(checksum);
  }
  return hash;
}
RankLocalBackTransformResult BuildPackedRankLocalBackTransformResult(
    const OrthogonalizationPlan& plan,std::size_t rank,std::array<std::size_t,2> shape,
    std::vector<std::vector<sam::Complex>> pieces,BackTransformOutputLayout layout) {
  const auto packing=BackTransformOutputPlan::Create(layout,plan.side(),shape,
      plan.process_grid(),plan.tile_shape(),plan.rank_order(),rank);
  if(pieces.size()!=packing.piece_count())throw sam::local::LocalInputError("physical output piece count differs");
  for(std::size_t i=0;i<pieces.size();++i){
    if(pieces[i].size()!=packing.piece_elements(i))throw sam::local::LocalInputError("physical output piece size differs");
  }
  RankLocalBackTransformResult result(plan.fingerprint(),rank,{},ComputeBackTransformPiecesChecksum(pieces));
  result.output_layout_=layout;result.output_pieces_=std::move(pieces);return result;
}

RankLocalBackTransformInput BuildRankLocalBackTransformInput(
    const OrthogonalizationPlan &plan, const std::size_t logical_rank,
    const std::array<std::size_t, 2> input_global_shape,
    const std::array<std::size_t, 2> output_global_shape,
    const std::vector<sam::Complex> &local_payload, const BackTransformOutputLayout output_layout) {
  const auto implicit_shape = plan.implicit_shape();
  const bool shape_matches =
      plan.side() == FactorizationSide::kLeftBoundaryQr
          ? input_global_shape[0] == implicit_shape[1] &&
                output_global_shape ==
                    std::array<std::size_t, 2>{implicit_shape[0],
                                               input_global_shape[1]}
          : plan.side() == FactorizationSide::kRightBoundaryLq &&
                input_global_shape[1] == implicit_shape[0] &&
                output_global_shape ==
                    std::array<std::size_t, 2>{input_global_shape[0],
                                               implicit_shape[1]};
  if (!shape_matches ||
      ProcessSlot(plan.rank_order(), logical_rank) >=
          plan.rank_order().size()) {
    throw sam::local::LocalInputError(
        "rank-local back-transform shapes do not match the plan");
  }
  const std::size_t expected_input_elements =
      BlockCyclicLocalElementCount(
          input_global_shape, plan.process_grid(), plan.tile_shape(),
          plan.rank_order(), logical_rank);
  const std::size_t expected_output_elements =
      BlockCyclicLocalElementCount(
          output_global_shape, plan.process_grid(), plan.tile_shape(),
          plan.rank_order(), logical_rank);
  if (local_payload.size() != expected_input_elements) {
    throw sam::local::LocalInputError(
        "rank-local back-transform payload has the wrong size");
  }
  if(output_layout.enabled())
    ValidateBackTransformOutputLayout(output_layout,plan.side(),output_global_shape,
        plan.process_grid(),plan.tile_shape(),plan.rank_order(),logical_rank);
  else if(output_layout.left_bond || output_layout.right_bond)
    throw sam::local::LocalInputError("disabled output layout contains physical dimensions");
  return RankLocalBackTransformInput(
      plan.fingerprint(), input_global_shape, output_global_shape,
      logical_rank, &local_payload, expected_output_elements,output_layout);
}

DistributedOrthogonalizationBackend
BuildDistributedOrthogonalizationBackend(
    OrthogonalizationCapabilities capabilities,
    OrthogonalizationProviderFunctions functions) {
  if (!KnownReadiness(capabilities.readiness) ||
      capabilities.backend_id.empty() || capabilities.provider_version.empty()
      || capabilities.build_manifest.empty() || !capabilities.supports_tsqr ||
      !capabilities.supports_tslq || !capabilities.supports_implicit_apply ||
      !capabilities.supports_exact_workspace_estimate) {
    throw sam::local::LocalInputError(
        "distributed orthogonalization capability is incompatible");
  }
  if (capabilities.readiness ==
      OrthogonalizationReadiness::kInterfaceOnly) {
    if (!capabilities.validation_manifest.empty() ||
        functions.estimate || functions.factorize || functions.apply ||
        functions.rank_memory) {
      throw sam::local::LocalInputError(
          "interface-only orthogonalization backend cannot execute");
    }
  } else if (capabilities.validation_manifest.empty() ||
             !functions.estimate || !functions.factorize ||
             !functions.apply) {
    throw sam::local::LocalInputError(
        "verified orthogonalization backend lacks evidence or functions");
  }
  return DistributedOrthogonalizationBackend(
      std::move(capabilities), std::move(functions));
}

DistributedOrthogonalizationBackend
BuildInterfaceOnlyDistributedOrthogonalizationBackend(
    std::string backend_id, std::string provider_version,
    std::string build_manifest) {
  return BuildDistributedOrthogonalizationBackend(
      {std::move(backend_id), std::move(provider_version),
       std::move(build_manifest), "",
       OrthogonalizationReadiness::kInterfaceOnly,
       true, true, true, true},
      {nullptr, nullptr, nullptr});
}

}  // namespace sam::distributed
