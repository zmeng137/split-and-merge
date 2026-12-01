#include "distributed/distributed_core_construction.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <cmath>
#include <cstring>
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
  for (const unsigned char character : value) HashByte(hash, character);
}

void HashDouble(std::uint64_t *hash, double value) {
  static_assert(sizeof(double) == sizeof(std::uint64_t));
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  HashU64(hash, bits);
}

std::uint64_t SpectrumChecksum(const std::vector<double> &values) {
  std::uint64_t hash = kFnvOffset;
  HashSize(&hash, values.size());
  for (const double value : values) HashDouble(&hash, value);
  return hash;
}

std::uint64_t GateChecksum(const sam::Matrix4 &gate) {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.matrix4.input-major.v1");
  for (const auto &value : gate) {
    HashDouble(&hash, value.real());
    HashDouble(&hash, value.imag());
  }
  return hash;
}

bool KnownReadiness(CoreConstructionReadiness readiness) {
  return readiness == CoreConstructionReadiness::kInterfaceOnly ||
         readiness == CoreConstructionReadiness::kPlatformVerified;
}

void ValidateSpectrum(const std::vector<double> &values,
                      std::size_t expected) {
  if (values.size() != expected) {
    throw sam::local::LocalInputError(
        "middle Schmidt spectrum has the wrong dimension");
  }
  for (const double value : values) {
    if (!std::isfinite(value) || value < 0.0) {
      throw sam::local::NumericalFailure(
          "middle Schmidt spectrum is invalid");
    }
  }
}

void ValidateGate(const sam::Matrix4 &gate) {
  for (const auto &value : gate) {
    if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
      throw sam::local::NumericalFailure("two-site gate is nonfinite");
    }
  }
}

void ValidateComplexPayload(const std::vector<sam::Complex> &payload,
                            const char *message) {
  for (const auto &value : payload) {
    if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
      throw sam::local::NumericalFailure(message);
    }
  }
}

std::size_t MaximumFactorCount(const OrthogonalizationPlan &plan) {
  return *std::max_element(plan.triangular_elements_per_rank().begin(),
                           plan.triangular_elements_per_rank().end());
}

}  // namespace

CoreConstructionPlan::CoreConstructionPlan(
    CoreConstructionCapabilities capabilities,
    const FactorizationLayout &destination,
    const OrthogonalizationPlan &left,
    const OrthogonalizationPlan &right,
    std::uint64_t middle_lambda_checksum,
    std::uint64_t gate_checksum,
    std::size_t chi_middle,
    std::array<std::size_t, 2> core_shape,
    std::vector<std::size_t> core_elements_per_rank,
    std::size_t per_rank_budget_bytes,
    CoreConstructionResourceEstimate estimate,
    std::vector<CoreConstructionResourceEstimate> rank_estimates,
    std::uint64_t fingerprint)
    : capabilities_(std::move(capabilities)),
      process_group_id_(destination.process_group_id()),
      destination_layout_fingerprint_(destination.fingerprint()),
      left_plan_fingerprint_(left.fingerprint()),
      right_plan_fingerprint_(right.fingerprint()),
      middle_lambda_checksum_(middle_lambda_checksum),
      gate_checksum_(gate_checksum),
      chi_middle_(chi_middle),
      left_process_grid_(left.process_grid()),
      left_tile_shape_(left.tile_shape()),
      left_rank_order_(left.rank_order()),
      right_process_grid_(right.process_grid()),
      right_tile_shape_(right.tile_shape()),
      right_rank_order_(right.rank_order()),
      core_shape_(core_shape),
      process_grid_(destination.process_grid()),
      tile_shape_(destination.tile_shape()),
      rank_order_(destination.rank_order()),
      core_elements_per_rank_(std::move(core_elements_per_rank)),
      per_rank_budget_bytes_(per_rank_budget_bytes),
      estimate_(estimate),
      rank_estimates_(std::move(rank_estimates)),
      fingerprint_(fingerprint) {}

const std::string &CoreConstructionPlan::backend_id() const noexcept {
  return capabilities_.backend_id;
}
const std::string &CoreConstructionPlan::provider_version() const noexcept {
  return capabilities_.provider_version;
}
const std::string &CoreConstructionPlan::build_manifest() const noexcept {
  return capabilities_.build_manifest;
}
const std::string &CoreConstructionPlan::validation_manifest()
    const noexcept {
  return capabilities_.validation_manifest;
}
const std::string &CoreConstructionPlan::process_group_id() const noexcept {
  return process_group_id_;
}
std::uint64_t CoreConstructionPlan::destination_layout_fingerprint()
    const noexcept {
  return destination_layout_fingerprint_;
}
std::uint64_t CoreConstructionPlan::left_plan_fingerprint() const noexcept {
  return left_plan_fingerprint_;
}
std::uint64_t CoreConstructionPlan::right_plan_fingerprint() const noexcept {
  return right_plan_fingerprint_;
}
std::uint64_t CoreConstructionPlan::middle_lambda_checksum() const noexcept {
  return middle_lambda_checksum_;
}
std::uint64_t CoreConstructionPlan::gate_checksum() const noexcept {
  return gate_checksum_;
}
std::size_t CoreConstructionPlan::chi_middle() const noexcept {
  return chi_middle_;
}
std::array<std::size_t, 2> CoreConstructionPlan::left_process_grid()
    const noexcept {
  return left_process_grid_;
}
std::array<std::size_t, 2> CoreConstructionPlan::left_tile_shape()
    const noexcept {
  return left_tile_shape_;
}
const std::vector<std::size_t> &CoreConstructionPlan::left_rank_order()
    const noexcept {
  return left_rank_order_;
}
std::array<std::size_t, 2> CoreConstructionPlan::right_process_grid()
    const noexcept {
  return right_process_grid_;
}
std::array<std::size_t, 2> CoreConstructionPlan::right_tile_shape()
    const noexcept {
  return right_tile_shape_;
}
const std::vector<std::size_t> &CoreConstructionPlan::right_rank_order()
    const noexcept {
  return right_rank_order_;
}
std::array<std::size_t, 2> CoreConstructionPlan::core_shape() const noexcept {
  return core_shape_;
}
std::array<std::size_t, 2> CoreConstructionPlan::process_grid()
    const noexcept {
  return process_grid_;
}
std::array<std::size_t, 2> CoreConstructionPlan::tile_shape() const noexcept {
  return tile_shape_;
}
const std::vector<std::size_t> &CoreConstructionPlan::rank_order()
    const noexcept {
  return rank_order_;
}
const std::vector<std::size_t> &
CoreConstructionPlan::core_elements_per_rank() const noexcept {
  return core_elements_per_rank_;
}
std::size_t CoreConstructionPlan::per_rank_budget_bytes() const noexcept {
  return per_rank_budget_bytes_;
}
const CoreConstructionResourceEstimate &CoreConstructionPlan::estimate()
    const noexcept {
  return estimate_;
}
const std::vector<CoreConstructionResourceEstimate> &
CoreConstructionPlan::rank_estimates() const noexcept {
  return rank_estimates_;
}
std::uint64_t CoreConstructionPlan::fingerprint() const noexcept {
  return fingerprint_;
}

DistributedCoreShard::DistributedCoreShard(
    std::string backend_id, std::uint64_t plan_fingerprint,
    std::size_t logical_rank, std::array<std::size_t, 2> global_shape,
    std::vector<sam::Complex> local_payload, std::uint64_t checksum)
    : backend_id_(std::move(backend_id)),
      plan_fingerprint_(plan_fingerprint),
      logical_rank_(logical_rank),
      global_shape_(global_shape),
      local_payload_(
          std::make_shared<const std::vector<sam::Complex>>(
              std::move(local_payload))),
      checksum_(checksum) {}

const std::string &DistributedCoreShard::backend_id() const noexcept {
  return backend_id_;
}
std::uint64_t DistributedCoreShard::plan_fingerprint() const noexcept {
  return plan_fingerprint_;
}
std::size_t DistributedCoreShard::logical_rank() const noexcept {
  return logical_rank_;
}
std::array<std::size_t, 2> DistributedCoreShard::global_shape()
    const noexcept {
  return global_shape_;
}
const std::vector<sam::Complex> &DistributedCoreShard::local_payload()
    const noexcept {
  return *local_payload_;
}
const std::shared_ptr<const std::vector<sam::Complex>> &
DistributedCoreShard::shared_local_payload() const noexcept {
  return local_payload_;
}
std::uint64_t DistributedCoreShard::checksum() const noexcept {
  return checksum_;
}

DistributedCoreConstructionBackend::DistributedCoreConstructionBackend(
    CoreConstructionCapabilities capabilities,
    CoreConstructionProviderFunctions functions)
    : capabilities_(std::move(capabilities)), functions_(std::move(functions)) {}

const CoreConstructionCapabilities &
DistributedCoreConstructionBackend::capabilities() const noexcept {
  return capabilities_;
}

CoreConstructionPlan DistributedCoreConstructionBackend::Plan(
    const sam::resource::CrossBlockFactorizationShape &shape,
    const OrthogonalizationPlan &left,
    const OrthogonalizationPlan &right,
    const std::vector<double> &middle_lambda,
    const sam::Matrix4 &gate,
    const FactorizationLayout &destination,
    std::size_t per_rank_budget_bytes) const {
  if (capabilities_.readiness != CoreConstructionReadiness::kPlatformVerified) {
    throw DistributedBackendUnavailable(
        "distributed core-construction backend is not platform verified");
  }
  ValidateSpectrum(middle_lambda, shape.chi_middle());
  ValidateGate(gate);
  const std::array<std::size_t, 2> core_shape{
      shape.core_rows(), shape.core_columns()};
  const std::array<std::size_t, 2> expected_left{
      shape.left_thin_rank(),
      sam::local::CheckedMultiply({std::size_t{2}, shape.chi_middle()})};
  const std::array<std::size_t, 2> expected_right{
      sam::local::CheckedMultiply({std::size_t{2}, shape.chi_middle()}),
      shape.right_thin_rank()};
  if (per_rank_budget_bytes == 0 || left.fingerprint() == 0 ||
      right.fingerprint() == 0 ||
      left.side() != FactorizationSide::kLeftBoundaryQr ||
      right.side() != FactorizationSide::kRightBoundaryLq ||
      left.triangular_shape() != expected_left ||
      right.triangular_shape() != expected_right ||
      left.process_group_id() != destination.process_group_id() ||
      right.process_group_id() != destination.process_group_id() ||
      left.rank_order() != destination.rank_order() ||
      right.rank_order() != destination.rank_order() ||
      destination.global_matrix_shape() != core_shape) {
    throw sam::local::LocalInputError(
        "core construction inputs do not match certified factorization shape");
  }
  std::vector<std::size_t> core_counts(destination.rank_order().size());
  for (const std::size_t logical_rank : destination.rank_order()) {
    core_counts[logical_rank] = BlockCyclicLocalElementCount(
        core_shape, destination.process_grid(), destination.tile_shape(),
        destination.rank_order(), logical_rank);
  }
  const CoreConstructionEstimateRequest request{
      core_shape,
      destination.process_grid(),
      destination.tile_shape(),
      destination.rank_order().size(),
      shape.chi_middle(),
      MaximumFactorCount(left),
      MaximumFactorCount(right),
      *std::max_element(core_counts.begin(), core_counts.end()),
      per_rank_budget_bytes,
      destination.rank_order(),
      left.triangular_elements_per_rank(),
      right.triangular_elements_per_rank(),
      core_counts};
  const std::size_t world_size = destination.rank_order().size();
  std::vector<CoreConstructionResourceEstimate> rank_estimates;
  if (functions_.rank_memory) {
    rank_estimates = functions_.rank_memory(request);
  } else {
    rank_estimates.assign(world_size, functions_.estimate(request));
  }
  if (rank_estimates.size() != world_size) {
    throw sam::local::InternalFault(
        "core-construction rank-memory vector has the wrong size");
  }
  for (std::size_t rank = 0; rank < world_size; ++rank) {
    const auto &rank_estimate = rank_estimates[rank];
    const std::size_t minimum_resident_bytes = sam::local::CheckedAdd(
        {sam::local::CheckedMultiply(
             {request.left_elements_per_rank[rank], sizeof(sam::Complex)}),
         sam::local::CheckedMultiply(
             {request.right_elements_per_rank[rank], sizeof(sam::Complex)}),
         sam::local::CheckedMultiply({request.chi_middle, sizeof(double)}),
         sam::local::CheckedMultiply(
             {std::size_t{16}, sizeof(sam::Complex)})});
    const std::size_t minimum_output_bytes = sam::local::CheckedMultiply(
        {request.core_elements_per_rank[rank], sizeof(sam::Complex)});
    if (rank_estimate.resident_bytes_per_rank < minimum_resident_bytes ||
        rank_estimate.output_bytes_per_rank < minimum_output_bytes) {
      throw sam::local::InternalFault(
          "core-construction rank-memory estimate omits required storage");
    }
    const std::size_t checked_total = sam::local::CheckedAdd(
        {rank_estimate.resident_bytes_per_rank,
         rank_estimate.temporary_bytes_per_rank,
         rank_estimate.communication_staging_bytes_per_rank,
         rank_estimate.output_bytes_per_rank,
         rank_estimate.safety_reserve_bytes_per_rank});
    if (checked_total != rank_estimate.total_peak_bytes_per_rank) {
      throw sam::local::InternalFault(
          "core-construction rank-memory total is inconsistent");
    }
    if (checked_total > per_rank_budget_bytes) {
      throw sam::local::ResourceLimit(
          "core-construction rank-memory estimate exceeds per-rank budget");
    }
  }
  const auto maximum_rank = std::max_element(
      rank_estimates.begin(), rank_estimates.end(),
      [](const auto &left_estimate, const auto &right_estimate) {
        return left_estimate.total_peak_bytes_per_rank <
               right_estimate.total_peak_bytes_per_rank;
      });
  const CoreConstructionResourceEstimate estimate = *maximum_rank;
  const auto lambda_checksum = SpectrumChecksum(middle_lambda);
  const auto gate_checksum = GateChecksum(gate);
  std::uint64_t fingerprint = kFnvOffset;
  HashString(&fingerprint, "sam.core_construction_plan.v2");
  HashString(&fingerprint, capabilities_.backend_id);
  HashString(&fingerprint, capabilities_.provider_version);
  HashString(&fingerprint, capabilities_.build_manifest);
  HashString(&fingerprint, capabilities_.validation_manifest);
  HashString(&fingerprint, destination.process_group_id());
  HashU64(&fingerprint, destination.fingerprint());
  HashU64(&fingerprint, left.fingerprint());
  HashU64(&fingerprint, right.fingerprint());
  HashU64(&fingerprint, lambda_checksum);
  HashU64(&fingerprint, gate_checksum);
  HashSize(&fingerprint, shape.chi_middle());
  for (const auto value : core_shape) HashSize(&fingerprint, value);
  for (const auto value : left.process_grid()) HashSize(&fingerprint, value);
  for (const auto value : left.tile_shape()) HashSize(&fingerprint, value);
  for (const auto value : left.rank_order()) HashSize(&fingerprint, value);
  for (const auto value : right.process_grid()) HashSize(&fingerprint, value);
  for (const auto value : right.tile_shape()) HashSize(&fingerprint, value);
  for (const auto value : right.rank_order()) HashSize(&fingerprint, value);
  for (const auto value : destination.process_grid()) HashSize(&fingerprint, value);
  for (const auto value : destination.tile_shape()) HashSize(&fingerprint, value);
  for (const auto value : destination.rank_order()) HashSize(&fingerprint, value);
  for (const auto value : core_counts) HashSize(&fingerprint, value);
  HashSize(&fingerprint, per_rank_budget_bytes);
  HashSize(&fingerprint, estimate.resident_bytes_per_rank);
  HashSize(&fingerprint, estimate.temporary_bytes_per_rank);
  HashSize(&fingerprint, estimate.communication_staging_bytes_per_rank);
  HashSize(&fingerprint, estimate.output_bytes_per_rank);
  HashSize(&fingerprint, estimate.safety_reserve_bytes_per_rank);
  HashSize(&fingerprint, estimate.total_peak_bytes_per_rank);
  for (const auto &rank_estimate : rank_estimates) {
    HashSize(&fingerprint, rank_estimate.resident_bytes_per_rank);
    HashSize(&fingerprint, rank_estimate.temporary_bytes_per_rank);
    HashSize(&fingerprint,
             rank_estimate.communication_staging_bytes_per_rank);
    HashSize(&fingerprint, rank_estimate.output_bytes_per_rank);
    HashSize(&fingerprint, rank_estimate.safety_reserve_bytes_per_rank);
    HashSize(&fingerprint, rank_estimate.total_peak_bytes_per_rank);
  }
  return CoreConstructionPlan(
      capabilities_, destination, left, right, lambda_checksum, gate_checksum,
      shape.chi_middle(), core_shape, std::move(core_counts),
      per_rank_budget_bytes, estimate, std::move(rank_estimates), fingerprint);
}

DistributedCoreShard DistributedCoreConstructionBackend::Construct(
    const DistributedTriangularFactor &left,
    const std::vector<double> &middle_lambda,
    const sam::Matrix4 &gate,
    const DistributedTriangularFactor &right,
    const CoreConstructionPlan &plan,
    std::size_t logical_rank) const {
  if (capabilities_.readiness != CoreConstructionReadiness::kPlatformVerified) {
    throw DistributedBackendUnavailable(
        "distributed core-construction backend is not platform verified");
  }
  ValidateSpectrum(middle_lambda, plan.chi_middle());
  ValidateGate(gate);
  if (plan.backend_id() != capabilities_.backend_id ||
      plan.provider_version() != capabilities_.provider_version ||
      plan.build_manifest() != capabilities_.build_manifest ||
      plan.validation_manifest() != capabilities_.validation_manifest ||
      plan.left_plan_fingerprint() != left.plan_fingerprint() ||
      plan.right_plan_fingerprint() != right.plan_fingerprint() ||
      plan.process_group_id() != left.process_group_id() ||
      plan.process_group_id() != right.process_group_id() ||
      plan.middle_lambda_checksum() != SpectrumChecksum(middle_lambda) ||
      plan.gate_checksum() != GateChecksum(gate) ||
      logical_rank >= plan.rank_order().size() ||
      left.logical_rank() != logical_rank || right.logical_rank() != logical_rank ||
      left.checksum() != ComputeComplex128Checksum(left.local_payload()) ||
      right.checksum() != ComputeComplex128Checksum(right.local_payload())) {
    throw sam::local::LocalInputError(
        "core-construction call does not match immutable plan");
  }
  auto result = functions_.construct(
      left, middle_lambda, gate, right, plan, logical_rank);
  if (result.backend_id() != plan.backend_id() ||
      result.plan_fingerprint() != plan.fingerprint() ||
      result.logical_rank() != logical_rank ||
      result.global_shape() != plan.core_shape() ||
      result.local_payload().size() !=
          plan.core_elements_per_rank()[logical_rank] ||
      result.checksum() != ComputeComplex128Checksum(result.local_payload())) {
    throw sam::local::InternalFault(
        "core-construction provider result binding is invalid");
  }
  ValidateComplexPayload(result.local_payload(),
                         "constructed core shard is nonfinite");
  return result;
}

DistributedCoreShard BuildDistributedCoreShard(
    const CoreConstructionPlan &plan, std::size_t logical_rank,
    std::vector<sam::Complex> local_payload) {
  if (logical_rank >= plan.rank_order().size() ||
      local_payload.size() != plan.core_elements_per_rank()[logical_rank]) {
    throw sam::local::LocalInputError(
        "core shard does not match construction plan");
  }
  ValidateComplexPayload(local_payload, "constructed core shard is nonfinite");
  const auto checksum = ComputeComplex128Checksum(local_payload);
  return DistributedCoreShard(
      plan.backend_id(), plan.fingerprint(), logical_rank, plan.core_shape(),
      std::move(local_payload), checksum);
}

DistributedCoreConstructionBackend BuildDistributedCoreConstructionBackend(
    CoreConstructionCapabilities capabilities,
    CoreConstructionProviderFunctions functions) {
  if (!KnownReadiness(capabilities.readiness) ||
      capabilities.backend_id.empty() || capabilities.provider_version.empty()
      || capabilities.build_manifest.empty() ||
      !capabilities.supports_block_cyclic_core ||
      !capabilities.supports_exact_workspace_estimate) {
    throw sam::local::LocalInputError(
        "distributed core-construction capability is incompatible");
  }
  if (capabilities.readiness == CoreConstructionReadiness::kInterfaceOnly) {
    if (!capabilities.validation_manifest.empty() ||
        functions.estimate || functions.construct || functions.rank_memory) {
      throw sam::local::LocalInputError(
          "interface-only core-construction backend cannot execute");
    }
  } else if (capabilities.validation_manifest.empty() ||
             !functions.estimate || !functions.construct) {
    throw sam::local::LocalInputError(
        "verified core-construction backend lacks evidence or functions");
  }
  return DistributedCoreConstructionBackend(
      std::move(capabilities), std::move(functions));
}

DistributedCoreConstructionBackend
BuildInterfaceOnlyDistributedCoreConstructionBackend(
    std::string backend_id, std::string provider_version,
    std::string build_manifest) {
  return BuildDistributedCoreConstructionBackend(
      {std::move(backend_id), std::move(provider_version),
       std::move(build_manifest), "",
       CoreConstructionReadiness::kInterfaceOnly, true, true},
      {nullptr, nullptr});
}

}  // namespace sam::distributed
