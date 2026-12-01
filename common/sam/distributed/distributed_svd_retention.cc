#include "distributed/distributed_svd_retention.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <cstring>
#include <cmath>
#include <utility>

namespace sam::distributed {
namespace {

constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

void HashByte(std::uint64_t *hash, const std::uint8_t value) {
  *hash ^= value;
  *hash *= kFnvPrime;
}

void HashU64(std::uint64_t *hash, std::uint64_t value) {
  for (std::size_t index = 0; index < sizeof(value); ++index) {
    HashByte(hash, static_cast<std::uint8_t>(value & 0xffU));
    value >>= 8U;
  }
}

void HashSize(std::uint64_t *hash, const std::size_t value) {
  HashU64(hash, static_cast<std::uint64_t>(value));
}

void HashSizes(std::uint64_t *hash,
               const std::vector<std::size_t> &values) {
  HashSize(hash, values.size());
  for (const std::size_t value : values) {
    HashSize(hash, value);
  }
}

void HashDouble(std::uint64_t *hash, const double value) {
  std::uint64_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  HashU64(hash, bits);
}

void HashSpectrumBits(std::uint64_t *hash,
                      const std::vector<std::uint64_t> &values) {
  HashSize(hash, values.size());
  for (const std::uint64_t value : values) {
    HashU64(hash, value);
  }
}

bool SpectrumMatches(const std::vector<std::uint64_t> &expected,
                     const std::vector<double> &values) {
  if (expected.size() != values.size()) {
    return false;
  }
  for (std::size_t index = 0; index < values.size(); ++index) {
    double value = values[index];
    if (value == 0.0) {
      value = 0.0;
    }
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if (bits != expected[index]) {
      return false;
    }
  }
  return true;
}

struct RetentionPlanParts {
  std::vector<std::size_t> u_elements;
  std::vector<std::size_t> vh_elements;
  std::vector<std::size_t> resident_bytes;
  std::uint64_t fingerprint;
};

RetentionPlanParts BuildRetentionPlanParts(
    const DistributedSvdExecutionPlan &source_plan,
    const sam::local::TruncationDecision &decision,
    const std::optional<sam::local::TruncationConfig> &config,
    const DistributedSvdRetentionMode mode) {
  if (source_plan.vector_rank() != source_plan.full_rank()) {
    throw sam::local::LocalInputError(
        "distributed retention requires complete singular vectors");
  }
  if (decision.full_rank() != source_plan.full_rank()) {
    throw sam::local::LocalInputError(
        "distributed retention spectrum does not match source SVD rank");
  }
  const auto global_shape = source_plan.global_shape();
  const auto process_grid = source_plan.process_grid();
  const auto tile_shape = source_plan.tile_shape();
  const auto &rank_order = source_plan.rank_order();
  const std::size_t retained_rank = decision.retained_rank();
  std::vector<std::size_t> u_elements(rank_order.size());
  std::vector<std::size_t> vh_elements(rank_order.size());
  std::vector<std::size_t> resident_bytes(rank_order.size());
  for (const std::size_t logical_rank : rank_order) {
    const auto u_shape = BuildBlockCyclicLocalMatrixShape(
        {global_shape[0], retained_rank}, process_grid, tile_shape, rank_order,
        logical_rank);
    const auto vh_shape = BuildBlockCyclicLocalMatrixShape(
        {retained_rank, global_shape[1]}, process_grid, tile_shape, rank_order,
        logical_rank);
    u_elements[logical_rank] =
        sam::local::CheckedMultiply({u_shape.rows, u_shape.columns});
    vh_elements[logical_rank] =
        sam::local::CheckedMultiply({vh_shape.rows, vh_shape.columns});
    resident_bytes[logical_rank] = sam::local::CheckedAdd(
        {sam::local::CheckedMultiply(
             {sam::local::CheckedAdd(
                  {u_elements[logical_rank], vh_elements[logical_rank]}),
              sizeof(sam::Complex)}),
         sam::local::CheckedMultiply({retained_rank, sizeof(double)})});
  }

  std::uint64_t fingerprint = kFnvOffset;
  const char version[] = "sam.distributed_svd_retention.v1";
  for (const unsigned char character : version) {
    HashByte(&fingerprint, character);
  }
  HashU64(&fingerprint, source_plan.fingerprint());
  HashU64(&fingerprint, static_cast<std::uint64_t>(mode));
  HashSize(&fingerprint, global_shape[0]);
  HashSize(&fingerprint, global_shape[1]);
  HashSize(&fingerprint, process_grid[0]);
  HashSize(&fingerprint, process_grid[1]);
  HashSize(&fingerprint, tile_shape[0]);
  HashSize(&fingerprint, tile_shape[1]);
  HashSizes(&fingerprint, rank_order);
  HashSize(&fingerprint, retained_rank);
  HashU64(&fingerprint,
          static_cast<std::uint64_t>(decision.kind()));
  HashSpectrumBits(&fingerprint, decision.source_spectrum_bits());
  HashU64(&fingerprint, config.has_value() ? 1U : 0U);
  if (config.has_value()) {
    HashSize(&fingerprint, config->dmax);
    HashDouble(&fingerprint, config->trunc_tol);
    if(config->fixed_rank)HashU64(&fingerprint,UINT64_C(0x424f4e444f4e4c59));
  }
  HashSizes(&fingerprint, u_elements);
  HashSizes(&fingerprint, vh_elements);
  HashSizes(&fingerprint, resident_bytes);
  return {std::move(u_elements), std::move(vh_elements),
          std::move(resident_bytes), fingerprint};
}

}  // namespace

DistributedSvdRetentionPlan::DistributedSvdRetentionPlan(
    const DistributedSvdRetentionMode mode,
    const DistributedSvdExecutionPlan &source_plan,
    sam::local::TruncationDecision decision,
    std::optional<sam::local::TruncationConfig> config,
    std::vector<std::size_t> u_elements_per_rank,
    std::vector<std::size_t> vh_elements_per_rank,
    std::vector<std::size_t> resident_bytes_per_rank,
    const std::uint64_t fingerprint)
    : mode_(mode),
      source_plan_fingerprint_(source_plan.fingerprint()),
      global_shape_(source_plan.global_shape()),
      process_grid_(source_plan.process_grid()),
      tile_shape_(source_plan.tile_shape()),
      rank_order_(source_plan.rank_order()),
      decision_(std::move(decision)),
      config_(config),
      u_elements_per_rank_(std::move(u_elements_per_rank)),
      vh_elements_per_rank_(std::move(vh_elements_per_rank)),
      resident_bytes_per_rank_(std::move(resident_bytes_per_rank)),
      fingerprint_(fingerprint) {}

DistributedSvdRetentionMode DistributedSvdRetentionPlan::mode()
    const noexcept {
  return mode_;
}

std::uint64_t DistributedSvdRetentionPlan::source_plan_fingerprint()
    const noexcept {
  return source_plan_fingerprint_;
}

const sam::local::TruncationDecision &DistributedSvdRetentionPlan::decision()
    const noexcept {
  return decision_;
}

const std::optional<sam::local::TruncationConfig> &
DistributedSvdRetentionPlan::config() const noexcept {
  return config_;
}

const std::vector<std::size_t> &
DistributedSvdRetentionPlan::u_elements_per_rank() const noexcept {
  return u_elements_per_rank_;
}

const std::vector<std::size_t> &
DistributedSvdRetentionPlan::vh_elements_per_rank() const noexcept {
  return vh_elements_per_rank_;
}

const std::vector<std::size_t> &
DistributedSvdRetentionPlan::resident_bytes_per_rank() const noexcept {
  return resident_bytes_per_rank_;
}

std::uint64_t DistributedSvdRetentionPlan::fingerprint() const noexcept {
  return fingerprint_;
}

DistributedRetainedSvdResult::DistributedRetainedSvdResult(
    std::string backend_id, const std::uint64_t source_plan_fingerprint,
    const std::uint64_t retention_plan_fingerprint,
    const std::size_t logical_rank, std::vector<sam::Complex> local_u,
    std::vector<double> singular_values,
    std::vector<sam::Complex> local_vh,
    sam::local::TruncationDecision decision,
    const std::uint64_t local_u_checksum,
    const std::uint64_t local_vh_checksum,
    sam::local::MemoryReservation resident_reservation)
    : resident_reservation_(std::move(resident_reservation)),
      backend_id_(std::move(backend_id)),
      source_plan_fingerprint_(source_plan_fingerprint),
      retention_plan_fingerprint_(retention_plan_fingerprint),
      logical_rank_(logical_rank),
      local_u_(std::move(local_u)),
      singular_values_(std::move(singular_values)),
      local_vh_(std::move(local_vh)),
      decision_(std::move(decision)),
      local_u_checksum_(local_u_checksum),
      local_vh_checksum_(local_vh_checksum) {}

DistributedRetainedSvdResult::DistributedRetainedSvdResult(
    DistributedRetainedSvdResult &&other) noexcept
    : resident_reservation_(std::move(other.resident_reservation_)),
      backend_id_(std::move(other.backend_id_)),
      source_plan_fingerprint_(other.source_plan_fingerprint_),
      retention_plan_fingerprint_(other.retention_plan_fingerprint_),
      logical_rank_(other.logical_rank_),
      local_u_(std::move(other.local_u_)),
      singular_values_(std::move(other.singular_values_)),
      local_vh_(std::move(other.local_vh_)),
      decision_(std::move(other.decision_)),
      local_u_checksum_(other.local_u_checksum_),
      local_vh_checksum_(other.local_vh_checksum_) {}

DistributedRetainedSvdResult &DistributedRetainedSvdResult::operator=(
    DistributedRetainedSvdResult &&other) noexcept {
  if (this != &other) {
    backend_id_ = std::move(other.backend_id_);
    source_plan_fingerprint_ = other.source_plan_fingerprint_;
    retention_plan_fingerprint_ = other.retention_plan_fingerprint_;
    logical_rank_ = other.logical_rank_;
    local_u_ = std::move(other.local_u_);
    singular_values_ = std::move(other.singular_values_);
    local_vh_ = std::move(other.local_vh_);
    decision_ = std::move(other.decision_);
    local_u_checksum_ = other.local_u_checksum_;
    local_vh_checksum_ = other.local_vh_checksum_;
    resident_reservation_ = std::move(other.resident_reservation_);
  }
  return *this;
}

const std::string &DistributedRetainedSvdResult::backend_id() const noexcept {
  return backend_id_;
}

std::uint64_t DistributedRetainedSvdResult::source_plan_fingerprint()
    const noexcept {
  return source_plan_fingerprint_;
}

std::uint64_t DistributedRetainedSvdResult::retention_plan_fingerprint()
    const noexcept {
  return retention_plan_fingerprint_;
}

std::size_t DistributedRetainedSvdResult::logical_rank() const noexcept {
  return logical_rank_;
}

const std::vector<sam::Complex> &DistributedRetainedSvdResult::local_u()
    const noexcept {
  return local_u_;
}

const std::vector<double> &DistributedRetainedSvdResult::singular_values()
    const noexcept {
  return singular_values_;
}

const std::vector<sam::Complex> &DistributedRetainedSvdResult::local_vh()
    const noexcept {
  return local_vh_;
}

const sam::local::TruncationDecision &
DistributedRetainedSvdResult::decision() const noexcept {
  return decision_;
}

std::uint64_t DistributedRetainedSvdResult::local_u_checksum() const noexcept {
  return local_u_checksum_;
}

std::uint64_t DistributedRetainedSvdResult::local_vh_checksum() const noexcept {
  return local_vh_checksum_;
}

DistributedSvdRetentionPlan PlanTruncatedDistributedSvdRetention(
    const DistributedSvdExecutionPlan &source_plan,
    const std::vector<double> &singular_values,
    const sam::local::TruncationConfig &config) {
  auto decision = sam::local::SelectTruncation(singular_values, config);
  const std::optional<sam::local::TruncationConfig> stored_config{config};
  auto parts = BuildRetentionPlanParts(
      source_plan, decision, stored_config,
      DistributedSvdRetentionMode::kTruncatedNormalized);
  return DistributedSvdRetentionPlan(
      DistributedSvdRetentionMode::kTruncatedNormalized, source_plan,
      std::move(decision), stored_config, std::move(parts.u_elements),
      std::move(parts.vh_elements), std::move(parts.resident_bytes),
      parts.fingerprint);
}

DistributedSvdRetentionPlan PlanExactDistributedSvdRetention(
    const DistributedSvdExecutionPlan &source_plan,
    const std::vector<double> &singular_values) {
  auto decision = sam::local::MakeExactRetentionDecision(singular_values);
  auto parts = BuildRetentionPlanParts(
      source_plan, decision, std::nullopt,
      DistributedSvdRetentionMode::kExactPreserveScale);
  return DistributedSvdRetentionPlan(
      DistributedSvdRetentionMode::kExactPreserveScale, source_plan,
      std::move(decision), std::nullopt, std::move(parts.u_elements),
      std::move(parts.vh_elements), std::move(parts.resident_bytes),
      parts.fingerprint);
}

DistributedRetainedSvdResult RetainDistributedSvdResult(
    const DistributedSvdResult &full_rank_result,
    const DistributedSvdRetentionPlan &retention_plan,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  if (ledger == nullptr) {
    throw sam::local::LocalInputError(
        "distributed retention requires a memory ledger");
  }
  if (full_rank_result.vector_rank() != retention_plan.decision_.full_rank()) {
    throw sam::local::LocalInputError(
        "distributed retention requires complete singular vectors");
  }
  if (full_rank_result.plan_fingerprint() !=
      retention_plan.source_plan_fingerprint_) {
    throw sam::local::LocalInputError(
        "distributed retention result belongs to another SVD plan");
  }
  const std::size_t logical_rank = full_rank_result.logical_rank();
  if (logical_rank >= retention_plan.rank_order_.size() ||
      logical_rank >= retention_plan.resident_bytes_per_rank_.size()) {
    throw sam::local::LocalInputError(
        "distributed retention result has an invalid logical rank");
  }
  if (!SpectrumMatches(retention_plan.decision_.source_spectrum_bits(),
                       full_rank_result.singular_values())) {
    throw sam::local::LocalInputError(
        "distributed retention decision belongs to another spectrum");
  }
  const auto kind = retention_plan.decision_.kind();
  if ((retention_plan.mode_ ==
           DistributedSvdRetentionMode::kTruncatedNormalized &&
       kind != sam::local::RetentionDecisionKind::kTruncatedNormalized) ||
      (retention_plan.mode_ ==
           DistributedSvdRetentionMode::kExactPreserveScale &&
       kind != sam::local::RetentionDecisionKind::kExactFullRank)) {
    throw sam::local::InternalFault(
        "distributed retention mode and decision kind disagree");
  }

  const std::size_t full_rank = retention_plan.decision_.full_rank();
  const std::size_t retained_rank = retention_plan.decision_.retained_rank();
  const auto full_u_shape = BuildBlockCyclicLocalMatrixShape(
      {retention_plan.global_shape_[0], full_rank},
      retention_plan.process_grid_, retention_plan.tile_shape_,
      retention_plan.rank_order_, logical_rank);
  const auto retained_u_shape = BuildBlockCyclicLocalMatrixShape(
      {retention_plan.global_shape_[0], retained_rank},
      retention_plan.process_grid_, retention_plan.tile_shape_,
      retention_plan.rank_order_, logical_rank);
  const auto full_vh_shape = BuildBlockCyclicLocalMatrixShape(
      {full_rank, retention_plan.global_shape_[1]},
      retention_plan.process_grid_, retention_plan.tile_shape_,
      retention_plan.rank_order_, logical_rank);
  const auto retained_vh_shape = BuildBlockCyclicLocalMatrixShape(
      {retained_rank, retention_plan.global_shape_[1]},
      retention_plan.process_grid_, retention_plan.tile_shape_,
      retention_plan.rank_order_, logical_rank);
  const std::size_t full_u_elements = sam::local::CheckedMultiply(
      {full_u_shape.rows, full_u_shape.columns});
  const std::size_t full_vh_elements = sam::local::CheckedMultiply(
      {full_vh_shape.rows, full_vh_shape.columns});
  const std::size_t retained_u_elements = sam::local::CheckedMultiply(
      {retained_u_shape.rows, retained_u_shape.columns});
  const std::size_t retained_vh_elements = sam::local::CheckedMultiply(
      {retained_vh_shape.rows, retained_vh_shape.columns});
  const std::size_t retained_bytes = sam::local::CheckedAdd(
      {sam::local::CheckedMultiply(
           {sam::local::CheckedAdd(
                {retained_u_elements, retained_vh_elements}),
            sizeof(sam::Complex)}),
       sam::local::CheckedMultiply({retained_rank, sizeof(double)})});
  if (full_rank_result.local_u().size() != full_u_elements ||
      full_rank_result.local_vh().size() != full_vh_elements ||
      retention_plan.u_elements_per_rank_[logical_rank] !=
          retained_u_elements ||
      retention_plan.vh_elements_per_rank_[logical_rank] !=
          retained_vh_elements ||
      retention_plan.resident_bytes_per_rank_[logical_rank] !=
          retained_bytes) {
    throw sam::local::InternalFault(
        "distributed retention local shape binding is inconsistent");
  }

  sam::local::MemoryReservation resident =
      ledger->ReserveResident(retained_bytes);
  std::vector<sam::Complex> local_u;
  local_u.reserve(retained_u_elements);
  for (std::size_t row = 0; row < full_u_shape.rows; ++row) {
    const auto begin = full_rank_result.local_u().begin() +
                       row * full_u_shape.columns;
    local_u.insert(local_u.end(), begin,
                   begin + retained_u_shape.columns);
  }
  std::vector<sam::Complex> local_vh;
  local_vh.reserve(retained_vh_elements);
  local_vh.insert(local_vh.end(), full_rank_result.local_vh().begin(),
                  full_rank_result.local_vh().begin() + retained_vh_elements);
  std::vector<double> singular_values;
  singular_values.reserve(retained_rank);
  const long double scale =
      retention_plan.mode_ ==
              DistributedSvdRetentionMode::kTruncatedNormalized
          ? retention_plan.decision_.renormalization_factor()
          : 1.0L;
  for (std::size_t index = 0; index < retained_rank; ++index) {
    const double value = static_cast<double>(
        static_cast<long double>(full_rank_result.singular_values()[index]) *
        scale);
    if (!std::isfinite(value) || value < 0.0) {
      throw sam::local::NumericalFailure(
          "distributed retained singular value is invalid");
    }
    singular_values.push_back(value);
  }
  const std::uint64_t u_checksum = ComputeComplex128Checksum(local_u);
  const std::uint64_t vh_checksum = ComputeComplex128Checksum(local_vh);
  return DistributedRetainedSvdResult(
      full_rank_result.backend_id(), retention_plan.source_plan_fingerprint_,
      retention_plan.fingerprint_, logical_rank, std::move(local_u),
      std::move(singular_values), std::move(local_vh),
      retention_plan.decision_, u_checksum, vh_checksum, std::move(resident));
}

}  // namespace sam::distributed
