#include "distributed/persistent_factorization_slice.h"
#include "distributed/resident_spectator_factors.h"
#include "distributed/persistent_matrix_compatibility.h"

#include "benchmark/performance_profile.h"
#include "distributed/persistent_matrix_redistribution.h"
#include "distributed/persistent_stage_memory_plan.h"
#include "local/local_errors.h"
#include "local/truncation_policy.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <variant>

namespace sam::distributed {

namespace detail {

/// Exclusive in-place scaling of a transient Task-4B factorization matrix.
class PersistentFactorizationMatrixAccess final {
 public:
  static PersistentSchmidtStorage Schmidt(LeasedBuffer<double> values,
                                         std::uint64_t checksum) {
    const auto size = values.size();
    return PersistentSchmidtStorage(true, size, 0, std::move(values), checksum);
  }
  static void RestoreLeftGamma(PersistentDistributedMatrix *matrix,
                               const std::vector<double> &lambda, bool allow_zero) {
    if (matrix == nullptr || lambda.size() !=
        matrix->source_layout().global_shape().extents()[0]) {
      throw sam::local::LocalInputError("matrix Gamma restoration dimension mismatch");
    }
    for (const auto value : lambda) {
      if (!std::isfinite(value) || (allow_zero ? value < 0.0 : value <= 0.0))
        throw sam::local::LocalInputError("matrix Gamma restoration has invalid Lambda");
    }
    for (std::size_t offset = 0; offset < matrix->local_payload_.size(); ++offset) {
      const auto coordinate = LocateBlockCyclicMatrixLocalElementV1(
          matrix->layout(), matrix->logical_rank(), offset);
      const auto tensor = MatrixCoordinateToTensorCoordinate(matrix->matrix_view(),
          {coordinate.global_row, coordinate.global_column});
      const auto weight = lambda[tensor[0]];
      const auto value = weight == 0.0 ? sam::Complex{} : matrix->local_payload_[offset] / weight;
      if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
        throw sam::local::NumericalFailure("matrix Gamma restoration is nonfinite");
      matrix->local_payload_[offset] = value;
    }
    matrix->local_payload_digest_ = BitwiseComplexDigest(
        matrix->local_payload_.data(), matrix->local_payload_.size());
  }
  static LeasedBuffer<sam::Complex> TakeLocalPayload(
      PersistentDistributedMatrix *matrix) {
    if (matrix == nullptr) {
      throw sam::local::LocalInputError(
          "persistent factorization matrix is absent");
    }
    matrix->local_payload_digest_ = 0;
    return std::move(matrix->local_payload_);
  }

  static void MultiplyByLeftLambda(
      PersistentDistributedMatrix *matrix,
      const std::vector<double> &lambda) {
    if (matrix == nullptr ||
        lambda.size() !=
            matrix->source_layout().global_shape().extents()[0] ||
        matrix->local_payload_.size() !=
            matrix->layout().local_shape(matrix->logical_rank()).element_count) {
      throw sam::local::LocalInputError(
          "persistent factorization matrix scaling is inconsistent");
    }
    for (std::size_t offset = 0; offset < matrix->local_payload_.size();
         ++offset) {
      const auto coordinate = LocateBlockCyclicMatrixLocalElementV1(
          matrix->layout(), matrix->logical_rank(), offset);
      const auto tensor_coordinate = MatrixCoordinateToTensorCoordinate(
          matrix->matrix_view(),
          {coordinate.global_row, coordinate.global_column});
      const auto scaled =
          matrix->local_payload_[offset] * lambda[tensor_coordinate[0]];
      if (!std::isfinite(scaled.real()) || !std::isfinite(scaled.imag())) {
        throw sam::local::NumericalFailure(
            "persistent left-Lambda scaling produced a nonfinite value");
      }
      matrix->local_payload_[offset] = scaled;
    }
    matrix->local_payload_digest_ = BitwiseComplexDigest(
        matrix->local_payload_.data(), matrix->local_payload_.size());
  }
};

}  // namespace detail

namespace {

constexpr std::uint64_t kEvent = UINT64_C(0x5053464143543031);

class SliceObserver final : public sam::local::ActualSvdCallObserver {
 public:
  void BeforeBackendSvd(sam::local::ExactFactorizationMethod,
                        std::size_t, std::size_t) override {
    if (before_) {
      throw sam::local::InternalFault(
          "persistent SVD observer entered twice");
    }
    before_ = true;
  }
  void AfterBackendSvd(sam::local::ExactFactorizationMethod,
                       std::size_t) noexcept override {
    after_ = true;
  }
  bool complete() const noexcept { return before_ && after_; }

 private:
  bool before_ = false;
  bool after_ = false;
};

DistributedFailureRecord FailureForCurrentException(
    const CollectiveTransport &transport, std::uint64_t phase) noexcept {
  try {
    throw;
  } catch (const sam::local::ResourceLimit &) {
    return BuildDistributedFailure(DistributedFailureCode::kResource,
                                   transport.logical_rank(), kEvent, phase);
  } catch (const std::bad_alloc &) {
    return BuildDistributedFailure(DistributedFailureCode::kResource,
                                   transport.logical_rank(), kEvent, phase);
  } catch (const sam::local::NumericalFailure &) {
    return BuildDistributedFailure(DistributedFailureCode::kNonFinite,
                                   transport.logical_rank(), kEvent, phase);
  } catch (const sam::local::LocalInputError &) {
    return BuildDistributedFailure(DistributedFailureCode::kShape,
                                   transport.logical_rank(), kEvent, phase);
  } catch (...) {
    return BuildDistributedFailure(DistributedFailureCode::kBackend,
                                   transport.logical_rank(), kEvent, phase);
  }
}

[[noreturn]] void ThrowFailure(const DistributedFailureRecord &failure) {
  const std::string location =
      " at phase " + std::to_string(failure.phase_ordinal()) +
      " on logical rank " + std::to_string(failure.logical_rank());
  switch (failure.code()) {
    case DistributedFailureCode::kResource:
      throw sam::local::ResourceLimit(
          "persistent factorization resource failure" + location);
    case DistributedFailureCode::kNonFinite:
      throw sam::local::NumericalFailure(
          "persistent factorization nonfinite failure" + location);
    case DistributedFailureCode::kShape:
    case DistributedFailureCode::kProtocolMismatch:
      throw sam::local::LocalInputError(
          "persistent factorization protocol failure" + location);
    case DistributedFailureCode::kBackend:
    case DistributedFailureCode::kTransportFatal:
      throw sam::local::InternalFault(
          "persistent factorization backend failure" + location);
    case DistributedFailureCode::kNone:
      break;
  }
  throw sam::local::InternalFault(
      "persistent factorization invalid failure");
}

template <typename Function>
void Agreed(CollectiveTransport &transport, std::uint64_t schedule,
            std::uint64_t generation, std::uint64_t phase,
            Function &&function) {
  auto status = NoDistributedFailure();
  std::exception_ptr local_exception;
  try {
    std::forward<Function>(function)();
  } catch (...) {
    local_exception = std::current_exception();
    status = FailureForCurrentException(transport, phase);
  }
  const auto key = BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(), schedule, kEvent, phase,
       generation});
  const auto agreed = transport.Agree(key, status);
  if (!agreed.ok()) {
    // Preserve the originating rank's typed diagnostic after every rank has
    // completed the same agreement. Other ranks still throw the canonical
    // shared failure, so collective control flow remains symmetric.
    if (local_exception != nullptr &&
        (transport.logical_size() == 1 ||
         agreed.logical_rank() == transport.logical_rank())) {
      std::rethrow_exception(local_exception);
    }
    ThrowFailure(agreed);
  }
}

std::size_t CommonProviderBudget(CollectiveTransport &transport,
                                 std::uint64_t schedule,
                                 std::uint64_t generation,
                                 std::size_t local_budget) {
  const auto key = BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(), schedule, kEvent, 2,
       generation});
  const auto budgets = transport.ExchangeFixedWords(
      key, {static_cast<std::uint64_t>(local_budget)}, 1);
  if (budgets.size() != transport.logical_size() || budgets.empty()) {
    throw sam::local::InternalFault(
        "persistent factorization budget exchange has the wrong width");
  }
  const auto minimum = *std::min_element(budgets.begin(), budgets.end());
  if (minimum == 0 || minimum > std::numeric_limits<std::size_t>::max()) {
    throw sam::local::ResourceLimit(
        "persistent factorization has no common provider budget");
  }
  return static_cast<std::size_t>(minimum);
}

std::uint64_t SpectrumChecksum(const std::vector<double> &values) noexcept;

template <class Source>
void ValidateRequest(const Source &source,
                     const PersistentFactorizationRequest &request,
                     const std::shared_ptr<sam::local::MemoryLedger> &ledger,
                     const CollectiveTransport &transport) {
  if (request.matrix_view == nullptr || ledger == nullptr ||
      !std::isfinite(request.tolerance) || request.tolerance < 0.0 ||
      request.tolerance >= 1.0 ||
      request.maximum_redistribution_message_elements == 0 ||
      request.successor_generation !=
          source.layout().identity().generation() + UINT64_C(1) ||
      request.matrix_view->source_layout_fingerprint() !=
          source.layout().fingerprint() ||
      request.matrix_view->source_identity_fingerprint() !=
          source.layout().identity().fingerprint() ||
      request.matrix_view->source_generation() !=
          source.layout().identity().generation() ||
      request.matrix_view->rank_order().size() !=
          source.layout().rank_order().size() ||
      transport.logical_rank() != source.logical_rank() ||
      transport.logical_size() != source.layout().rank_order().size() ||
      source.layout().process_grid()[0] != 1 ||
      source.layout().process_grid()[2] != 1) {
    throw sam::local::LocalInputError(
        "persistent factorization request is invalid");
  }
  if (request.chi_max.has_value() && *request.chi_max == 0) {
    throw sam::local::LocalInputError(
        "persistent factorization chi_max must be positive");
  }
  switch (request.lambda_absorption) {
    case LambdaAbsorptionMode::kNone:
      if (request.absorbed_lambda != nullptr) {
        throw sam::local::LocalInputError(
            "persistent factorization received an unused Lambda");
      }
      break;
    case LambdaAbsorptionMode::kLeft:
      if (request.absorbed_lambda == nullptr ||
          request.absorbed_lambda->size() !=
              source.layout().global_shape().extents()[0]) {
        throw sam::local::LocalInputError(
            "persistent left Lambda dimension is inconsistent");
      }
      for (const auto value : *request.absorbed_lambda) {
        if (!std::isfinite(value) || (request.fixed_rank ? value < 0.0 : value <= 0.0)) {
          throw sam::local::LocalInputError(
              "persistent left Lambda has an invalid value");
        }
      }
      break;
    case LambdaAbsorptionMode::kRight:
      throw sam::local::LocalInputError(
          "persistent right Lambda absorption is unsupported");
  }
}

template <class Source>
void ValidateRequestAgreement(
    const PersistentFactorizationRequest &request,
    const Source &source,
    CollectiveTransport &transport, std::uint64_t schedule) {
  const auto mode =
      static_cast<std::uint64_t>(request.lambda_absorption);
  const auto size = request.absorbed_lambda == nullptr
                        ? UINT64_C(0)
                        : static_cast<std::uint64_t>(
                              request.absorbed_lambda->size());
  const auto checksum = request.absorbed_lambda == nullptr
                            ? UINT64_C(0)
                             : SpectrumChecksum(*request.absorbed_lambda);
  const auto maximum_message_elements = static_cast<std::uint64_t>(
      request.maximum_redistribution_message_elements);
  const auto key = BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(), schedule, kEvent, 90,
       source.layout().identity().generation()});
  std::uint64_t tolerance_bits = 0;
  static_assert(sizeof(tolerance_bits) == sizeof(request.tolerance));
  std::memcpy(&tolerance_bits, &request.tolerance, sizeof(tolerance_bits));
  // Retention changes both output dimensions and the subsequent collective
  // phases. Agree on scientific controls before planning or moving payloads.
  const FixedMetadataWords expected{
      mode, size, checksum, maximum_message_elements,
      static_cast<std::uint64_t>(request.chi_max.has_value()),
      static_cast<std::uint64_t>(request.chi_max.value_or(0)), tolerance_bits,
      static_cast<std::uint64_t>(request.fixed_rank)};
  const auto words = transport.ExchangeFixedWords(key, expected, expected.size());
  if (words.size() != sam::local::CheckedMultiply(
          {transport.logical_size(), expected.size()})) {
    throw sam::local::InternalFault(
        "persistent factorization agreement has the wrong width");
  }
  for (std::size_t index = 0; index < words.size(); ++index) {
    if (words[index] != expected[index % expected.size()]) {
      throw sam::local::LocalInputError(
          "persistent factorization request differs across ranks");
    }
  }
}

// Route identity uses one agreed ceiling, while each plan keeps its own ledger
// for actual metadata and execution admissions. Compute this outside any
// allocation-bearing plan-builder lambda because the exchange is collective.
std::size_t CommonRouteMetadataBudget(
    CollectiveTransport &transport, std::uint64_t schedule,
    std::uint64_t generation,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  FixedMetadataWords local;
  Agreed(transport, schedule, generation, 91, [&] {
    if (ledger == nullptr)
      throw sam::local::LocalInputError("route metadata ledger is absent");
    local = {static_cast<std::uint64_t>(
        ledger->available_headroom().available_workspace_bytes)};
  });
  const auto budgets = transport.ExchangeFixedWords(BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(), schedule, kEvent, 92, generation}), local, 1);
  std::size_t common = 0;
  Agreed(transport, schedule, generation, 93, [&] {
    if (budgets.empty() || budgets.size() != transport.logical_size())
      throw sam::local::LocalInputError("route metadata budget width differs");
    const auto minimum = *std::min_element(budgets.begin(), budgets.end());
    if (minimum == 0 || minimum > std::numeric_limits<std::size_t>::max())
      throw sam::local::ResourceLimit("route metadata has no common budget");
    common = static_cast<std::size_t>(minimum);
  });
  return common;
}
PersistentRedistributionLimits Limits(
    const PersistentTensorLayoutV1 &layout,
    std::size_t maximum_message_elements, std::size_t common_metadata_budget,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  return {layout.rank_order().size(), maximum_message_elements,
          common_metadata_budget,
          sam::local::CheckedAdd(
              {layout.global_shape().element_count(),
               layout.rank_order().size(), 1}),
          ledger};
}

PersistentMatrixRedistributionPlan Redistribution(
    const PersistentTensorLayoutV1 &layout, const MatrixViewPlanV1 &view,
    std::uint64_t event, std::size_t base, CollectiveTransport &transport,
    std::size_t maximum_message_elements, std::size_t common_metadata_budget,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  return PlanPersistentTensorToMatrix(
      layout, view,
      {transport.process_group_fingerprint(), event, base,
       transport.logical_rank()},
       Limits(layout, maximum_message_elements, common_metadata_budget, ledger), &transport);
}

std::size_t ComplexBytes(std::size_t elements) {
  return sam::local::CheckedMultiply({elements, sizeof(sam::Complex)});
}

std::size_t DoubleBytes(std::size_t elements) {
  return sam::local::CheckedMultiply({elements, sizeof(double)});
}

PersistentStageRankMemory PhaseMemory(
    std::size_t already_charged_resident_bytes,
    std::size_t new_resident_bytes, std::size_t new_workspace_bytes) {
  return {already_charged_resident_bytes, new_resident_bytes,
          new_workspace_bytes,
          sam::local::CheckedAdd({already_charged_resident_bytes,
                                  new_resident_bytes,
                                  new_workspace_bytes})};
}

std::size_t SizeWord(std::uint64_t value) {
  if (value > std::numeric_limits<std::size_t>::max()) {
    throw sam::local::ResourceLimit(
        "persistent stage memory word exceeds size_t");
  }
  return static_cast<std::size_t>(value);
}

PersistentStageMemoryPlan BuildCollectiveStageMemoryPlan(
    const std::vector<PersistentStageRankMemory> &local_phases,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport, std::uint64_t schedule,
    std::uint64_t generation, std::uint64_t phase) {
  if (local_phases.empty() || ledger == nullptr) {
    throw sam::local::LocalInputError(
        "persistent factorization stage phases are invalid");
  }
  const auto headroom = ledger->available_headroom();
  const auto used = sam::local::CheckedAdd(
      {ledger->resident_bytes(), ledger->workspace_bytes()});
  const auto budget = headroom.available_total_bytes.has_value()
                          ? sam::local::CheckedAdd(
                                {used, *headroom.available_total_bytes})
                          : sam::local::CheckedAdd(
                                {used, headroom.available_resident_bytes,
                                 headroom.available_workspace_bytes});
  std::vector<std::uint64_t> words;
  words.reserve(2 + 4 * local_phases.size());
  words.push_back(local_phases.size());
  words.push_back(budget);
  for (const auto &entry : local_phases) {
    words.push_back(entry.already_charged_resident_bytes);
    words.push_back(entry.new_resident_bytes);
    words.push_back(entry.new_workspace_bytes);
    words.push_back(entry.simultaneous_peak_bytes);
  }
  const auto key = BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(), schedule, kEvent, phase,
       generation});
  const auto gathered =
      transport.ExchangeFixedWords(key, words, words.size());
  if (gathered.size() != transport.logical_size() * words.size()) {
    throw sam::local::InternalFault(
        "persistent stage memory exchange has the wrong width");
  }
  std::vector<std::vector<PersistentStageRankMemory>> phases(
      local_phases.size(),
      std::vector<PersistentStageRankMemory>(transport.logical_size()));
  std::vector<std::size_t> budgets(transport.logical_size());
  for (std::size_t slot = 0; slot < transport.logical_size(); ++slot) {
    const std::size_t base = slot * words.size();
    if (gathered[base] != local_phases.size()) {
      throw sam::local::LocalInputError(
          "persistent stage phase count differs across ranks");
    }
    budgets[slot] = SizeWord(gathered[base + 1]);
    for (std::size_t index = 0; index < local_phases.size(); ++index) {
      const std::size_t offset = base + 2 + 4 * index;
      phases[index][slot] =
          {SizeWord(gathered[offset]), SizeWord(gathered[offset + 1]),
           SizeWord(gathered[offset + 2]),
           SizeWord(gathered[offset + 3])};
    }
  }
  return BuildPersistentStageMemoryPlan(std::move(phases),
                                        std::move(budgets));
}

std::size_t SvdProviderWorkspace(
    const DistributedSvdResourceEstimate &estimate) {
  return sam::local::CheckedAdd(
      {estimate.temporary_bytes_per_rank,
       estimate.communication_staging_bytes_per_rank,
       estimate.safety_reserve_bytes_per_rank});
}

std::size_t OrthogonalizationProviderWorkspace(
    const OrthogonalizationResourceEstimate &estimate) {
  return sam::local::CheckedAdd(
      {estimate.temporary_bytes_per_rank,
       estimate.communication_staging_bytes_per_rank,
       estimate.safety_reserve_bytes_per_rank});
}

std::vector<std::size_t> SitesForComponents(
    const PersistentTensorLayoutV1 &source,
    const std::vector<MatrixIndexComponent> &components) {
  std::vector<std::size_t> sites;
  const auto &bit_map = source.identity().local_site_to_physical_bit();
  const auto &physical_sites = source.identity().ordered_physical_sites();
  for (const auto &component : components) {
    if (component.kind != MatrixIndexComponentKind::kPhysicalBitRange) continue;
    for (std::size_t delta = 0; delta < component.physical_bit_count; ++delta) {
      const std::size_t bit = component.physical_bit_begin + delta;
      const auto found = std::find(bit_map.begin(), bit_map.end(), bit);
      if (found == bit_map.end()) {
        throw sam::local::LocalInputError(
            "factorization matrix view uses an unauthenticated physical bit");
      }
      const std::size_t local =
          static_cast<std::size_t>(found - bit_map.begin());
      sites.push_back(physical_sites[local]);
    }
  }
  return sites;
}

std::vector<std::size_t> SequentialBits(std::size_t count) {
  std::vector<std::size_t> bits(count);
  std::iota(bits.begin(), bits.end(), std::size_t{0});
  return bits;
}

PersistentTensorLayoutV1 FactorTensorLayout(
    const PersistentTensorLayoutV1 &source,
    const std::vector<std::size_t> &sites,
    std::array<std::size_t, 3> shape, std::uint64_t generation,
    bool right_factor) {
  const auto &identity = source.identity();
  const auto factor_identity = BuildPersistentMpsTensorIdentity(
      {right_factor ? identity.tensor_id() ^ UINT64_C(0x8000000000000000)
                    : identity.tensor_id(),
       identity.partition_fingerprint(),
       right_factor ? identity.block_id() ^ UINT64_C(0x4000000000000000)
                    : identity.block_id(),
       generation, PersistentMpsObjectKind::kGamma, sites,
       SequentialBits(sites.size())});
  const auto grid = source.process_grid();
  if (grid[0] != 1 || grid[2] != 1) {
    throw sam::local::LocalInputError(
        "persistent factor output requires complete bond axes");
  }
  std::array<std::size_t, 3> tile{};
  for (std::size_t axis = 0; axis < tile.size(); ++axis) {
    tile[axis] = 1 + (shape[axis] - 1) / grid[axis];
  }
  return BuildCanonicalPersistentTensorLayoutV1(
      factor_identity,
      BuildTensorShape({shape[0], shape[1], shape[2]},
                       DistributedScalarType::kComplex128),
      tile, grid, source.process_group_id(),
      source.rank_order());
}

std::shared_ptr<const MatrixViewPlanV1> FactorView(
    const PersistentTensorLayoutV1 &layout, bool left_factor,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t> &rank_order) {
  std::vector<MatrixIndexComponent> rows;
  std::vector<MatrixIndexComponent> columns;
  const auto physical_bits =
      layout.identity().ordered_physical_sites().size();
  if (left_factor) {
    rows.push_back({MatrixIndexComponentKind::kLeftBond, 0, 0});
    // Keep the factor's physical index in the same little-endian bit order as
    // the source split view.  Appending one-bit components would make bit 0
    // the most significant component and silently reverse every multi-bit
    // factor during matrix-to-tensor redistribution.
    rows.push_back(
        {MatrixIndexComponentKind::kPhysicalBitRange, 0, physical_bits});
    columns.push_back({MatrixIndexComponentKind::kRightBond, 0, 0});
  } else {
    rows.push_back({MatrixIndexComponentKind::kLeftBond, 0, 0});
    columns.push_back(
        {MatrixIndexComponentKind::kPhysicalBitRange, 0, physical_bits});
    columns.push_back({MatrixIndexComponentKind::kRightBond, 0, 0});
  }
  const auto view = BuildMatrixViewPlanV1(
      layout,
      {layout.fingerprint(), layout.identity().generation(),
       layout.identity().fingerprint(), std::move(rows), std::move(columns),
       process_grid, tile_shape, rank_order});
  return std::make_shared<const MatrixViewPlanV1>(view);
}

LeasedBuffer<sam::Complex> RetainedFactor(
    const std::vector<sam::Complex> &full,
    std::array<std::size_t, 2> full_shape,
    std::array<std::size_t, 2> retained_shape,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t> &rank_order,
    std::size_t logical_rank,
    sam::local::MemoryReservation reservation) {
  if (retained_shape[0] > full_shape[0] ||
      retained_shape[1] > full_shape[1]) {
    throw sam::local::LocalInputError(
        "retained distributed factor is not a prefix of the full factor");
  }
  const auto full_local = BuildBlockCyclicLocalMatrixShape(
      full_shape, process_grid, tile_shape, rank_order, logical_rank);
  const auto retained_local = BuildBlockCyclicLocalMatrixShape(
      retained_shape, process_grid, tile_shape, rank_order, logical_rank);
  const auto full_count = sam::local::CheckedMultiply(
      {full_local.rows, full_local.columns});
  const auto count = sam::local::CheckedMultiply(
      {retained_local.rows, retained_local.columns});
  if (full.size() != full_count) {
    throw sam::local::LocalInputError(
        "full distributed factor local payload size is inconsistent");
  }
  if (retained_local.rows > full_local.rows ||
      retained_local.columns > full_local.columns) {
    throw sam::local::InternalFault(
        "retained distributed factor local shape is inconsistent");
  }
  LeasedBuffer<sam::Complex> result(std::move(reservation), count);
  if (result.empty()) return result;
  for (std::size_t row = 0; row < retained_local.rows; ++row) {
    const auto source_offset =
        sam::local::CheckedMultiply({row, full_local.columns});
    const auto destination_offset =
        sam::local::CheckedMultiply({row, retained_local.columns});
    std::copy_n(full.data() + source_offset, retained_local.columns,
                result.data() + destination_offset);
  }
  return result;
}

PersistentDistributedTensor InverseFactor(
    LeasedBuffer<sam::Complex> local_factor,
    const PersistentMatrixRedistributionPlan &plan,
    std::uint64_t successor_generation,
    PersistentStageReservation *reservation,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  if (reservation == nullptr) {
    throw sam::local::LocalInputError(
        "inverse factor requires a stage reservation");
  }
  auto matrix = BuildPersistentDistributedMatrixFromProviderResult(
      plan, std::move(local_factor), ledger);
  const auto candidate_bytes = ComplexBytes(plan.local_element_count(
      PersistentRedistributionDirection::kTensorToMatrix));
  auto result = ExecuteMatrixToPersistentTensor(
      matrix, plan, successor_generation, ledger, transport,
      PersistentRedistributionReservation{
          reservation->ClaimResident(candidate_bytes),
          reservation->ClaimWorkspace(plan.execution_workspace_bytes())});
  result.local_payload().MakePersistent();
  return result;
}

void RestoreLeftGamma(
    PersistentDistributedTensor *left,
    const std::vector<double> &lambda) {
  if (left == nullptr ||
      lambda.size() != left->layout().global_shape().extents()[0]) {
    throw sam::local::LocalInputError(
        "persistent left Gamma restoration is inconsistent");
  }
  const auto tile_count = PersistentLocalTensorTileCount(
      left->layout(), left->logical_rank());
  if (tile_count > 1) {
    throw sam::local::InternalFault(
        "persistent left Gamma owns more than one local tile");
  }
  if (tile_count == 0) {
    if (!left->local_payload().empty()) {
      throw sam::local::InternalFault(
          "idle persistent left Gamma has a local payload");
    }
    return;
  }
  const auto tile = PersistentLocalTensorTileAt(
      left->layout(), left->logical_rank(), 0);
  for (std::size_t left_bond = 0; left_bond < tile.extent[0]; ++left_bond) {
    const auto global_left = tile.begin[0] + left_bond;
    for (std::size_t physical = 0; physical < tile.extent[1]; ++physical) {
      for (std::size_t right_bond = 0; right_bond < tile.extent[2];
           ++right_bond) {
        const auto location = LocatePersistentTensorElementV1(
            left->layout(),
            {global_left, tile.begin[1] + physical,
             tile.begin[2] + right_bond});
        if (location.owner_rank != left->logical_rank() ||
            location.local_payload_offset >= left->local_payload().size()) {
          throw sam::local::InternalFault(
              "persistent left Gamma local coordinate is inconsistent");
        }
        const auto restored = lambda[global_left] == 0.0 ? sam::Complex{} :
            left->local_payload()[location.local_payload_offset] /
            lambda[global_left];
        if (!std::isfinite(restored.real()) ||
            !std::isfinite(restored.imag())) {
          throw sam::local::NumericalFailure(
              "persistent left Gamma restoration produced a nonfinite value");
        }
        left->local_payload()[location.local_payload_offset] = restored;
      }
    }
  }
}

std::uint64_t SpectrumChecksum(const std::vector<double> &values) noexcept {
  std::uint64_t hash = UINT64_C(14695981039346656037);
  for (double value : values) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    hash ^= bits;
    hash *= UINT64_C(1099511628211);
  }
  return hash == 0 ? UINT64_C(1) : hash;
}

struct PersistentFactorOutputs final {
  PersistentDistributedTensor left;
  LeasedBuffer<double> lambda;
  PersistentDistributedTensor right;
  std::size_t retained_rank;
  double discarded_weight;
  std::uint64_t lambda_checksum;
};

template <class Source>
PersistentFactorOutputs BuildPersistentFactorOutputs(
    const Source &source,
    const PersistentFactorizationRequest &request,
    const std::array<std::size_t, 2> &grid,
    const std::array<std::size_t, 2> &tile,
    const std::vector<std::size_t> &ranks, const std::size_t full_rank,
    const std::size_t /* provider_slot */, const std::uint64_t schedule,
    const std::uint64_t generation, const std::size_t common_metadata_budget,
    LeasedBuffer<sam::Complex> local_u,
    LeasedBuffer<double> lambda, LeasedBuffer<sam::Complex> local_vh,
    const sam::local::TruncationDecision &decision,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  const std::size_t retained = decision.retained_rank();
  const auto left_sites =
      SitesForComponents(source.layout(), request.matrix_view->row_components());
  const auto right_sites = SitesForComponents(
      source.layout(), request.matrix_view->column_components());
  const auto source_shape = source.layout().global_shape().extents();
  const std::size_t left_physical =
      sam::local::CheckedPowerOfTwo(left_sites.size());
  const std::size_t right_physical =
      sam::local::CheckedPowerOfTwo(right_sites.size());
  std::optional<PersistentTensorLayoutV1> left_layout;
  std::optional<PersistentTensorLayoutV1> right_layout;
  std::shared_ptr<const MatrixViewPlanV1> left_view;
  std::shared_ptr<const MatrixViewPlanV1> right_view;
  std::optional<PersistentMatrixRedistributionPlan> left_plan;
  std::optional<PersistentMatrixRedistributionPlan> right_plan;
  Agreed(transport, schedule, generation, 30, [&] {
    const auto built_left_layout = FactorTensorLayout(
        source.layout(), left_sites,
        {source_shape[0], left_physical, retained}, generation, false);
    const auto built_right_layout = FactorTensorLayout(
        source.layout(), right_sites,
        {retained, right_physical, source_shape[2]}, generation, true);
    left_layout.emplace(built_left_layout);
    right_layout.emplace(built_right_layout);
    left_view = FactorView(*left_layout, true, grid, tile, ranks);
    right_view = FactorView(*right_layout, false, grid, tile, ranks);
    left_plan.emplace(Redistribution(
        *left_layout, *left_view, kEvent ^ schedule ^ UINT64_C(0x11), 200,
        transport, request.maximum_redistribution_message_elements, common_metadata_budget, ledger));
    right_plan.emplace(Redistribution(
        *right_layout, *right_view, kEvent ^ schedule ^ UINT64_C(0x22), 300,
        transport, request.maximum_redistribution_message_elements, common_metadata_budget, ledger));
    if (!left_plan->ready()) ThrowFailure(left_plan->local_preflight_status());
    if (!right_plan->ready()) {
      ThrowFailure(right_plan->local_preflight_status());
    }
  });
  std::vector<PersistentStageRankMemory> inverse_phases;
  Agreed(transport, schedule, generation, 31, [&] {
    const auto output_bytes = sam::local::CheckedAdd(
        {ComplexBytes(left_plan->local_element_count(
             PersistentRedistributionDirection::kTensorToMatrix)),
         ComplexBytes(right_plan->local_element_count(
             PersistentRedistributionDirection::kTensorToMatrix))});
    inverse_phases = {PhaseMemory(
        ledger->resident_bytes(), output_bytes,
        std::max(left_plan->execution_workspace_bytes(),
                 right_plan->execution_workspace_bytes()))};
  });
  const auto inverse_memory_plan = BuildCollectiveStageMemoryPlan(
      inverse_phases, ledger, transport, schedule, generation, 32);
  auto inverse_reservation = ReservePersistentStageMemory(
      inverse_memory_plan, transport.logical_rank(), ledger, transport);
  auto left = [&] {
    sam::benchmark::ScopedPerformanceRegion region(
        performance_profile,
        sam::benchmark::PerformanceRegion::kSvdLeftInverseRedistribution);
    return InverseFactor(std::move(local_u), *left_plan,
                         request.successor_generation, &inverse_reservation,
                         transport, ledger);
  }();
  auto right = [&] {
    sam::benchmark::ScopedPerformanceRegion region(
        performance_profile,
        sam::benchmark::PerformanceRegion::kSvdRightInverseRedistribution);
    return InverseFactor(std::move(local_vh), *right_plan,
                         request.successor_generation, &inverse_reservation,
                         transport, ledger);
  }();
  const auto commit_begin =
      performance_profile == nullptr ? 0 : performance_profile->Now();
  Agreed(transport, schedule, generation, 33, [&] {
    if (request.lambda_absorption == LambdaAbsorptionMode::kLeft) {
      RestoreLeftGamma(&left, *request.absorbed_lambda);
    }
  });
  const auto lambda_checksum = SpectrumChecksum(lambda.values());
  if (performance_profile != nullptr) {
    performance_profile->RecordRegion(
        sam::benchmark::PerformanceRegion::kSvdSliceCommit, commit_begin,
        performance_profile->Now());
  }
  return {std::move(left), std::move(lambda), std::move(right), retained,
          retained == full_rank ? 0.0
                                : decision.relative_discarded_weight(),
          lambda_checksum};
}

}  // namespace

PersistentSchmidtStorage::PersistentSchmidtStorage(
    bool replicated, std::size_t global_size, std::size_t local_begin,
    LeasedBuffer<double> local_values, std::uint64_t checksum) noexcept
    : replicated_(replicated),
      global_size_(global_size),
      local_begin_(local_begin),
      local_values_(std::move(local_values)),
      checksum_(checksum) {}
bool PersistentSchmidtStorage::replicated() const noexcept {
  return replicated_;
}
std::size_t PersistentSchmidtStorage::global_size() const noexcept {
  return global_size_;
}
std::size_t PersistentSchmidtStorage::local_begin() const noexcept {
  return local_begin_;
}
const std::vector<double> &PersistentSchmidtStorage::local_values()
    const noexcept {
  return local_values_.values();
}
std::uint64_t PersistentSchmidtStorage::checksum() const noexcept {
  return checksum_;
}

PersistentSvdSuccessor ExecutePersistentSvdSlice(
    const PersistentDistributedTensor &source,
    const PersistentFactorizationRequest &request,
    const DistributedSvdBackend &backend, CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  const auto view = BuildPersistentDistributedTensorView(source);
  return ExecutePersistentSvdSlice(
      view, request, backend, transport, ledger, performance_profile);
}

namespace {
struct SliceSource {
  const PersistentDistributedTensorView *tensor;
  PersistentDistributedMatrix *matrix;
  const PersistentTensorLayoutV1 &layout() const {
    return tensor ? tensor->layout() : matrix->source_layout();
  }
  std::size_t logical_rank() const {
    return tensor ? tensor->logical_rank() : matrix->logical_rank();
  }
};
using SliceResult = std::variant<PersistentSvdSuccessor, PersistentSvdMatrixSuccessor>;
SliceResult ExecuteSvdSlice(
    const SliceSource &source, bool retain_matrices,
    const PersistentFactorizationRequest &request,
    const DistributedSvdBackend &backend, CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  const std::uint64_t schedule = request.matrix_view == nullptr
                                     ? UINT64_C(1)
                                     : request.matrix_view->fingerprint();
  Agreed(transport, schedule, source.layout().identity().generation(), 0, [&] {
    ValidateRequest(source, request, ledger, transport);
    if (request.side != FactorizationSide::kRegroupSplit) {
      throw sam::local::LocalInputError(
          "persistent SVD slice requires regroup-split side");
    }
  });
  ValidateRequestAgreement(request, source, transport, schedule);
  const auto generation = source.layout().identity().generation();
  const auto common_metadata_budget = CommonRouteMetadataBudget(transport, schedule, generation, ledger);
  const bool consuming_input = backend.supports_consuming_factorization();
  std::optional<FactorizationLayout> layout;
  std::size_t local_budget = 0;
  Agreed(transport, schedule, generation, 1, [&] {
    const auto built_layout = BuildFactorizationLayout(
        *request.matrix_view, source.layout().identity().block_id(),
        request.side);
    layout.emplace(built_layout);
    const auto headroom = ledger->available_headroom();
    local_budget = headroom.available_total_bytes.value_or(
        sam::local::CheckedAdd({headroom.available_resident_bytes,
                                headroom.available_workspace_bytes}));
  });
  const auto budget = CommonProviderBudget(
      transport, schedule, generation, local_budget);
  auto local_plan = PrepareDistributedSvdPlanLocal(
      backend, *layout, budget,
      consuming_input
          ? DistributedSvdInputLifetime::kConsumedAfterProviderCopy
          : DistributedSvdInputLifetime::kBorrowed,
      backend.supports_leading_vectors() ? request.chi_max.value_or(0) : 0);
  Agreed(transport, schedule, generation, 3, [&] {
    if (!local_plan.ready()) {
      std::rethrow_exception(local_plan.local_exception());
    }
  });
  const auto plan =
      FinalizeDistributedSvdPlanCollective(backend, std::move(local_plan));
  const auto slot = plan.process_slot(transport.logical_rank());
  std::optional<PersistentMatrixRedistributionPlan> input_redistribution;
  Agreed(transport, schedule, generation, 4, [&] {
    input_redistribution.emplace(Redistribution(
        source.layout(), *request.matrix_view, kEvent ^ schedule, 100,
        transport, request.maximum_redistribution_message_elements, common_metadata_budget, ledger));
    if (!input_redistribution->ready()) {
      ThrowFailure(input_redistribution->local_preflight_status());
    }
  });

  std::optional<PersistentDistributedMatrix> matrix;
  if (source.matrix != nullptr) {
    bool compatible = false;
    FixedMetadataWords decision;
    Agreed(transport, schedule, generation, 5, [&] {
      const auto &from = source.matrix->matrix_view();
      const auto &to = input_redistribution->matrix_view();
      const auto &a = source.matrix->layout();
      if (source.matrix->process_group_fingerprint() !=
              transport.process_group_fingerprint() ||
          a.process_group_size() != transport.logical_size() ||
          !source.matrix->local_payload().BelongsTo(ledger) ||
          source.matrix->local_payload().memory_kind() !=
              sam::local::MemoryKind::kResident)
        throw sam::local::LocalInputError("SVD matrix input has a different execution authority");
      compatible = a.rank_order() == input_redistribution->matrix_layout().rank_order() &&
          a.process_group_id() == input_redistribution->matrix_layout().process_group_id() &&
          SamePersistentMatrixLocalPacking(from,to);
      decision = {from.fingerprint(), input_redistribution->common_fingerprint(),
                  static_cast<std::uint64_t>(compatible)};
    });
    const auto key = BuildCollectiveOperationKey(
        {transport.process_group_fingerprint(), schedule, kEvent, 6, generation});
    const auto all = transport.ExchangeFixedWords(key, decision, decision.size());
    Agreed(transport, schedule, generation, 7, [&] {
      if (all.size() != sam::local::CheckedMultiply(
              {transport.logical_size(), decision.size()}))
        throw sam::local::LocalInputError("SVD matrix reuse decision width differs");
      for (std::size_t i = 0; i < all.size(); ++i)
        if (all[i] != decision[i % decision.size()])
          throw sam::local::LocalInputError("SVD matrix reuse decisions differ across ranks");
    });
    if (compatible) {
      Agreed(transport, schedule, generation, 8, [&] {
        // This validates semantic identity, every world owner and the complete
        // finite/digest contract before moving the existing resident lease.
        matrix.emplace(RebindPersistentDistributedMatrixOwners(
            std::move(*source.matrix), *input_redistribution, {}, {}));
      });
    } else {
      matrix.emplace(ExecutePersistentMatrixToMatrix(
          *source.matrix, *input_redistribution, ledger, transport));
      // Release the old unpublished payload before provider admission.
      auto released =
          detail::PersistentFactorizationMatrixAccess::TakeLocalPayload(source.matrix);
    }
  }
  std::size_t input_bytes = 0;
  std::size_t u_bytes = 0;
  std::size_t vh_bytes = 0;
  std::size_t spectrum_bytes = 0;
  std::size_t provider_workspace = 0;
  std::size_t additional_provider_workspace = 0;
  std::vector<PersistentStageRankMemory> provider_phases;
  Agreed(transport, schedule, generation, 10, [&] {
    input_bytes = ComplexBytes(
        input_redistribution->matrix_layout()
            .local_shape(transport.logical_rank())
            .element_count);
    u_bytes = ComplexBytes(plan.u_elements_per_rank()[slot]);
    vh_bytes = ComplexBytes(plan.vh_elements_per_rank()[slot]);
    spectrum_bytes = DoubleBytes(plan.full_rank());
    provider_workspace = SvdProviderWorkspace(plan.estimate());
    additional_provider_workspace = consuming_input
                                        ? (provider_workspace > input_bytes
                                               ? provider_workspace - input_bytes
                                               : 0)
                                        : provider_workspace;
    const auto already = ledger->resident_bytes();
    provider_phases = {
        PhaseMemory(already, source.matrix ? 0 : input_bytes,
                    source.matrix ? 0 : input_redistribution->execution_workspace_bytes()),
        PhaseMemory(already,
                    sam::local::CheckedAdd(
                        {source.matrix ? 0 : input_bytes, u_bytes, vh_bytes, spectrum_bytes}),
                    additional_provider_workspace)};
  });
  const auto provider_memory_plan = BuildCollectiveStageMemoryPlan(
      provider_phases, ledger, transport, schedule, generation, 11);
  std::optional<PersistentStageReservation> provider_reservation;
  provider_reservation.emplace(ReservePersistentStageMemory(
      provider_memory_plan, transport.logical_rank(), ledger, transport));
  if (source.tensor != nullptr) {
    sam::benchmark::ScopedPerformanceRegion region(
        performance_profile,
        sam::benchmark::PerformanceRegion::kSvdTensorToMatrix);
    matrix.emplace(ExecutePersistentTensorToMatrix(
        *source.tensor, *input_redistribution, ledger, transport,
        PersistentRedistributionReservation{
            provider_reservation->ClaimResident(input_bytes),
            provider_reservation->ClaimWorkspace(
                input_redistribution->execution_workspace_bytes())}));
  }

  std::optional<sam::local::MemoryReservation> u_claim;
  std::optional<sam::local::MemoryReservation> vh_claim;
  std::optional<sam::local::MemoryReservation> spectrum_claim;
  std::optional<sam::local::MemoryReservation> provider_workspace_claim;
  Agreed(transport, schedule, generation, 12, [&] {
    u_claim.emplace(provider_reservation->ClaimResident(u_bytes));
    vh_claim.emplace(provider_reservation->ClaimResident(vh_bytes));
    spectrum_claim.emplace(
        provider_reservation->ClaimResident(spectrum_bytes));
    if (additional_provider_workspace != 0) {
      provider_workspace_claim.emplace(
          provider_reservation->ClaimWorkspace(
              additional_provider_workspace));
    }
    if (request.lambda_absorption == LambdaAbsorptionMode::kLeft) {
      detail::PersistentFactorizationMatrixAccess::MultiplyByLeftLambda(
          &*matrix, *request.absorbed_lambda);
    }
  });
  const auto matrix_view = BuildDistributedMatrixShardView(
      *layout, transport.logical_rank(), matrix->local_payload().values());
  SliceObserver observer;
  auto local_factor = [&] {
    sam::benchmark::ScopedPerformanceRegion region(
        performance_profile,
        sam::benchmark::PerformanceRegion::kSvdProviderPrepare);
    auto prepared = PrepareDistributedSvdFactorizationLocal(
        backend, matrix_view, plan, observer);
    Agreed(transport, schedule, generation, 13, [&] {
      if (!prepared.ready()) {
        std::rethrow_exception(prepared.local_exception());
      }
    });
    return prepared;
  }();
  std::optional<DistributedSvdResult> full;
  std::exception_ptr provider_exception;
  try {
    if (consuming_input) {
      auto provider_input =
          detail::PersistentFactorizationMatrixAccess::TakeLocalPayload(
              &*matrix);
      matrix.reset();
      full.emplace(backend.FactorizePreparedConsuming(
          std::move(provider_input), transport.logical_rank(), plan,
          observer));
    } else {
      full.emplace(ExecuteDistributedSvdFactorizationCollective(
          backend, std::move(local_factor)));
    }
  } catch (...) {
    provider_exception = std::current_exception();
  }
  provider_workspace_claim.reset();
  Agreed(transport, schedule, generation, 14, [&] {
    if (provider_exception != nullptr) {
      std::rethrow_exception(provider_exception);
    }
  });
  std::optional<LeasedBuffer<sam::Complex>> full_u;
  std::optional<LeasedBuffer<sam::Complex>> full_vh;
  std::optional<LeasedBuffer<double>> full_spectrum;
  Agreed(transport, schedule, generation, 15, [&] {
    if (!observer.complete()) {
      throw sam::local::InternalFault(
          "persistent SVD observer did not complete");
    }
    auto u_values = full->TakeLocalU();
    auto vh_values = full->TakeLocalVh();
    auto singular_values = full->TakeSingularValues();
    full_u.emplace(std::move(*u_claim), std::move(u_values));
    full_vh.emplace(std::move(*vh_claim), std::move(vh_values));
    full_spectrum.emplace(std::move(*spectrum_claim),
                          std::move(singular_values));
    full_u->MakePersistent();
    full_vh->MakePersistent();
    full_spectrum->MakePersistent();
  });
  u_claim.reset();
  vh_claim.reset();
  spectrum_claim.reset();
  matrix.reset();
  provider_reservation.reset();

  const auto retention_begin =
      performance_profile == nullptr ? 0 : performance_profile->Now();
  std::optional<sam::local::TruncationDecision> decision;
  Agreed(transport, schedule, generation, 16, [&] {
    decision.emplace(sam::local::SelectTruncation(
        full_spectrum->values(),
        {request.chi_max.value_or(plan.full_rank()), request.tolerance, request.fixed_rank}));
    if (decision->retained_rank() > plan.vector_rank()) {
      throw sam::local::InternalFault(
          "persistent SVD retained rank exceeds provider vector prefix");
    }
  });
  const std::size_t retained = decision->retained_rank();
  const auto global = plan.global_shape();
  const auto grid = plan.process_grid();
  const auto tile = plan.tile_shape();
  const auto &ranks = plan.rank_order();
  std::optional<LeasedBuffer<sam::Complex>> local_u;
  std::optional<LeasedBuffer<sam::Complex>> local_vh;
  std::optional<LeasedBuffer<double>> lambda;
  if (retained == plan.vector_rank()) {
    // The complete spectrum authenticates the truncation decision even when
    // the provider only backtransforms the leading chi_max vectors. Keep its
    // capacity charged while shortening the small replicated lambda in place.
    local_u.emplace(std::move(*full_u));
    local_vh.emplace(std::move(*full_vh));
    lambda.emplace(std::move(*full_spectrum));
    lambda->values().resize(retained);
    if (retained < plan.full_rank()) {
      for (auto &value : *lambda) {
        value *= static_cast<double>(decision->renormalization_factor());
      }
    }
  } else {
    const auto retained_u_elements = BlockCyclicLocalElementCount(
        {global[0], retained}, grid, tile, ranks, transport.logical_rank());
    const auto retained_vh_elements = BlockCyclicLocalElementCount(
        {retained, global[1]}, grid, tile, ranks,
        transport.logical_rank());
    std::vector<PersistentStageRankMemory> retention_phases;
    Agreed(transport, schedule, generation, 17, [&] {
      retention_phases = {PhaseMemory(
          ledger->resident_bytes(),
          sam::local::CheckedAdd(
              {ComplexBytes(retained_u_elements),
               ComplexBytes(retained_vh_elements), DoubleBytes(retained)}),
          0)};
    });
    const auto retention_memory_plan = BuildCollectiveStageMemoryPlan(
        retention_phases, ledger, transport, schedule, generation, 18);
    auto retention_reservation = ReservePersistentStageMemory(
        retention_memory_plan, transport.logical_rank(), ledger, transport);
    Agreed(transport, schedule, generation, 19, [&] {
      auto retained_u_claim = retention_reservation.ClaimResident(
          ComplexBytes(retained_u_elements));
      auto retained_vh_claim = retention_reservation.ClaimResident(
          ComplexBytes(retained_vh_elements));
      auto lambda_claim =
          retention_reservation.ClaimResident(DoubleBytes(retained));
      local_u.emplace(RetainedFactor(
          full_u->values(), {global[0], plan.vector_rank()},
          {global[0], retained}, grid, tile, ranks,
          transport.logical_rank(), std::move(retained_u_claim)));
      local_vh.emplace(RetainedFactor(
          full_vh->values(), {plan.vector_rank(), global[1]},
          {retained, global[1]}, grid, tile, ranks,
          transport.logical_rank(), std::move(retained_vh_claim)));
      lambda.emplace(std::move(lambda_claim), retained);
      std::copy_n(full_spectrum->begin(), retained, lambda->begin());
      for (auto &value : *lambda) {
        value *= static_cast<double>(decision->renormalization_factor());
      }
      local_u->MakePersistent();
      local_vh->MakePersistent();
      lambda->MakePersistent();
    });
    full_u.reset();
    full_vh.reset();
    full_spectrum.reset();
  }
  if (performance_profile != nullptr) {
    performance_profile->RecordRegion(
        sam::benchmark::PerformanceRegion::kSvdRetention, retention_begin,
        performance_profile->Now());
  }

  if (retain_matrices) {
    std::optional<PersistentDistributedMatrix> left;
    std::optional<PersistentDistributedMatrix> right;
    Agreed(transport, schedule, generation, 30, [&] {
      const auto left_sites = SitesForComponents(source.layout(), request.matrix_view->row_components());
      const auto right_sites = SitesForComponents(source.layout(), request.matrix_view->column_components());
      const auto shape = source.layout().global_shape().extents();
      const auto left_layout = FactorTensorLayout(source.layout(), left_sites,
          {shape[0], sam::local::CheckedPowerOfTwo(left_sites.size()), retained},
          request.successor_generation, false);
      const auto right_layout = FactorTensorLayout(source.layout(), right_sites,
          {retained, sam::local::CheckedPowerOfTwo(right_sites.size()), shape[2]},
          request.successor_generation, true);
      const auto left_view = FactorView(left_layout, true, grid, tile, ranks);
      const auto right_view = FactorView(right_layout, false, grid, tile, ranks);
      const auto left_plan = Redistribution(left_layout, *left_view,
          kEvent ^ schedule ^ UINT64_C(0x11), 200, transport,
          request.maximum_redistribution_message_elements, common_metadata_budget, ledger);
      const auto right_plan = Redistribution(right_layout, *right_view,
          kEvent ^ schedule ^ UINT64_C(0x22), 300, transport,
          request.maximum_redistribution_message_elements, common_metadata_budget, ledger);
      if (!left_plan.ready()) ThrowFailure(left_plan.local_preflight_status());
      if (!right_plan.ready()) ThrowFailure(right_plan.local_preflight_status());
      left.emplace(BuildPersistentDistributedMatrixFromProviderResult(left_plan, std::move(*local_u), ledger));
      right.emplace(BuildPersistentDistributedMatrixFromProviderResult(right_plan, std::move(*local_vh), ledger));
      if (request.lambda_absorption == LambdaAbsorptionMode::kLeft)
        detail::PersistentFactorizationMatrixAccess::RestoreLeftGamma(&*left, *request.absorbed_lambda, request.fixed_rank);
    });
    const auto checksum = SpectrumChecksum(lambda->values());
    return PersistentSvdMatrixSuccessor{std::move(*left),
        detail::PersistentFactorizationMatrixAccess::Schmidt(std::move(*lambda), checksum),
        std::move(*right), retained,
        retained == plan.full_rank() ? 0.0 : decision->relative_discarded_weight()};
  }
  auto output = BuildPersistentFactorOutputs(
      source, request, grid, tile, ranks, plan.full_rank(), slot,
      schedule, generation, common_metadata_budget, std::move(*local_u), std::move(*lambda),
      std::move(*local_vh), *decision, transport, ledger,
      performance_profile);
  return PersistentSvdSuccessor{std::move(output.left),
          detail::PersistentFactorizationMatrixAccess::Schmidt(
              std::move(output.lambda), output.lambda_checksum),
          std::move(output.right), output.retained_rank,
          output.discarded_weight};
}

}  // namespace

PersistentSvdSuccessor ExecutePersistentSvdSlice(
    const PersistentDistributedTensorView &source,
    const PersistentFactorizationRequest &request,
    const DistributedSvdBackend &backend, CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  return std::get<PersistentSvdSuccessor>(ExecuteSvdSlice(
      {&source, nullptr}, false, request, backend, transport, ledger, performance_profile));
}

PersistentSvdMatrixSuccessor ExecutePersistentSvdMatrixSlice(
    const PersistentDistributedTensorView &source,
    const PersistentFactorizationRequest &request,
    const DistributedSvdBackend &backend, CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  return std::get<PersistentSvdMatrixSuccessor>(ExecuteSvdSlice(
      {&source, nullptr}, true, request, backend, transport, ledger, performance_profile));
}

PersistentSvdMatrixSuccessor ExecutePersistentSvdMatrixSlice(
    PersistentDistributedMatrix &&source,
    const PersistentFactorizationRequest &request,
    const DistributedSvdBackend &backend, CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  auto owned = std::move(source);
  return std::get<PersistentSvdMatrixSuccessor>(ExecuteSvdSlice(
      {nullptr, &owned}, true, request, backend, transport, ledger, performance_profile));
}
PersistentQrLqSuccessor ExecutePersistentQrOrLqSlice(
    const PersistentDistributedTensor &source,
    const PersistentFactorizationRequest &request,
    DistributedOrthogonalizationBackend &backend,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  const auto view = BuildPersistentDistributedTensorView(source);
  return ExecutePersistentQrOrLqSlice(
      view, request, backend, transport, ledger, performance_profile);
}

PersistentQrLqSuccessor ExecutePersistentQrOrLqSlice(
    const PersistentDistributedTensorView &source,
    const PersistentFactorizationRequest &request,
    DistributedOrthogonalizationBackend &backend,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  static_cast<void>(performance_profile);
  const std::uint64_t schedule = request.matrix_view == nullptr
                                     ? UINT64_C(1)
                                     : request.matrix_view->fingerprint();
  Agreed(transport, schedule, source.layout().identity().generation(), 0, [&] {
    ValidateRequest(source, request, ledger, transport);
    if (request.side != FactorizationSide::kLeftBoundaryQr &&
        request.side != FactorizationSide::kRightBoundaryLq) {
      throw sam::local::LocalInputError(
          "persistent orthogonalization slice has the wrong side");
    }
    if (request.chi_max.has_value()) {
      throw sam::local::LocalInputError(
          "persistent orthogonalization does not accept chi_max");
    }
  });
  ValidateRequestAgreement(request, source, transport, schedule);
  const auto generation = source.layout().identity().generation();
  const auto common_metadata_budget = CommonRouteMetadataBudget(transport, schedule, generation, ledger);
  std::optional<FactorizationLayout> layout;
  std::size_t local_budget = 0;
  Agreed(transport, schedule, generation, 1, [&] {
    const auto built_layout = BuildFactorizationLayout(
        *request.matrix_view, source.layout().identity().block_id(),
        request.side);
    layout.emplace(built_layout);
    const auto headroom = ledger->available_headroom();
    local_budget = headroom.available_total_bytes.value_or(
        sam::local::CheckedAdd({headroom.available_resident_bytes,
                                headroom.available_workspace_bytes}));
  });
  const auto budget = CommonProviderBudget(
      transport, schedule, generation, local_budget);
  auto local_plan = PrepareDistributedOrthogonalizationPlanLocal(
      backend, *layout, budget);
  Agreed(transport, schedule, generation, 3, [&] {
    if (!local_plan.ready()) {
      std::rethrow_exception(local_plan.local_exception());
    }
  });
  const auto plan = FinalizeDistributedOrthogonalizationPlanCollective(
      backend, std::move(local_plan));
  const auto slot = plan.process_slot(transport.logical_rank());
  std::optional<PersistentMatrixRedistributionPlan> input_redistribution;
  Agreed(transport, schedule, generation, 4, [&] {
    input_redistribution.emplace(Redistribution(
        source.layout(), *request.matrix_view, kEvent ^ schedule, 100,
        transport, request.maximum_redistribution_message_elements, common_metadata_budget, ledger));
    if (!input_redistribution->ready()) {
      ThrowFailure(input_redistribution->local_preflight_status());
    }
  });

  std::size_t input_bytes = 0;
  std::size_t implicit_bytes = 0;
  std::size_t triangular_bytes = 0;
  std::size_t provider_workspace = 0;
  std::vector<PersistentStageRankMemory> provider_phases;
  Agreed(transport, schedule, generation, 10, [&] {
    input_bytes = ComplexBytes(
        input_redistribution->matrix_layout()
            .local_shape(transport.logical_rank())
            .element_count);
    implicit_bytes =
        ComplexBytes(plan.implicit_elements_per_rank()[slot]);
    triangular_bytes =
        ComplexBytes(plan.triangular_elements_per_rank()[slot]);
    provider_workspace = OrthogonalizationProviderWorkspace(
        plan.rank_estimates()[slot]);
    const auto already = ledger->resident_bytes();
    provider_phases = {
        PhaseMemory(already, input_bytes,
                    input_redistribution->execution_workspace_bytes()),
        PhaseMemory(already,
                    sam::local::CheckedAdd(
                        {input_bytes, implicit_bytes, triangular_bytes}),
                    provider_workspace)};
  });
  const auto provider_memory_plan = BuildCollectiveStageMemoryPlan(
      provider_phases, ledger, transport, schedule, generation, 11);
  std::optional<PersistentStageReservation> provider_reservation;
  provider_reservation.emplace(ReservePersistentStageMemory(
      provider_memory_plan, transport.logical_rank(), ledger, transport));
  std::optional<PersistentDistributedMatrix> matrix;
  matrix.emplace(ExecutePersistentTensorToMatrix(
      source, *input_redistribution, ledger, transport,
      PersistentRedistributionReservation{
          provider_reservation->ClaimResident(input_bytes),
          provider_reservation->ClaimWorkspace(
              input_redistribution->execution_workspace_bytes())}));
  std::optional<sam::local::MemoryReservation> implicit_claim;
  std::optional<sam::local::MemoryReservation> triangular_claim;
  std::optional<sam::local::MemoryReservation> provider_workspace_claim;
  Agreed(transport, schedule, generation, 12, [&] {
    implicit_claim.emplace(
        provider_reservation->ClaimResident(implicit_bytes));
    triangular_claim.emplace(
        provider_reservation->ClaimResident(triangular_bytes));
    provider_workspace_claim.emplace(
        provider_reservation->ClaimWorkspace(provider_workspace));
  });
  const auto matrix_view = BuildDistributedMatrixShardView(
      *layout, transport.logical_rank(), matrix->local_payload().values());
  auto local_factor = PrepareDistributedOrthogonalizationFactorizationLocal(
      backend, matrix_view, plan);
  Agreed(transport, schedule, generation, 13, [&] {
    if (!local_factor.ready()) {
      std::rethrow_exception(local_factor.local_exception());
    }
  });
  std::optional<DistributedOrthogonalizationResult> factors;
  std::exception_ptr provider_exception;
  try {
    factors.emplace(
        ExecuteDistributedOrthogonalizationFactorizationCollective(
            backend, std::move(local_factor)));
  } catch (...) {
    provider_exception = std::current_exception();
  }
  provider_workspace_claim.reset();
  Agreed(transport, schedule, generation, 14, [&] {
    if (provider_exception != nullptr) {
      std::rethrow_exception(provider_exception);
    }
  });
  std::optional<LeasedBuffer<sam::Complex>> implicit;
  std::optional<LeasedBuffer<sam::Complex>> triangular;
  Agreed(transport, schedule, generation, 15, [&] {
    auto implicit_values = factors->TakeImplicitLocalPayload();
    auto triangular_values = factors->TakeTriangularLocalPayload();
    implicit.emplace(std::move(*implicit_claim),
                     std::move(implicit_values));
    triangular.emplace(std::move(*triangular_claim),
                       std::move(triangular_values));
    implicit->MakePersistent();
    triangular->MakePersistent();
  });
  implicit_claim.reset();
  triangular_claim.reset();
  matrix.reset();
  provider_reservation.reset();

  const bool qr = request.side == FactorizationSide::kLeftBoundaryQr;
  const auto sites = SitesForComponents(
      source.layout(), qr ? request.matrix_view->row_components()
                          : request.matrix_view->column_components());
  const auto source_shape = source.layout().global_shape().extents();
  const std::size_t physical = sam::local::CheckedPowerOfTwo(sites.size());
  const std::size_t rank =
      std::min(plan.global_shape()[0], plan.global_shape()[1]);
  std::optional<PersistentTensorLayoutV1> boundary_layout;
  std::shared_ptr<const MatrixViewPlanV1> boundary_view;
  std::optional<PersistentMatrixRedistributionPlan> boundary_plan;
  Agreed(transport, schedule, generation, 30, [&] {
    const auto built_boundary_layout = FactorTensorLayout(
        source.layout(), sites,
        qr ? std::array<std::size_t, 3>{source_shape[0], physical, rank}
           : std::array<std::size_t, 3>{rank, physical, source_shape[2]},
        generation, !qr);
    boundary_layout.emplace(built_boundary_layout);
    boundary_view = FactorView(
        *boundary_layout, qr, plan.process_grid(), plan.tile_shape(),
        plan.rank_order());
    boundary_plan.emplace(Redistribution(
        *boundary_layout, *boundary_view,
        kEvent ^ schedule ^ UINT64_C(0x33), 200, transport,
        request.maximum_redistribution_message_elements, common_metadata_budget, ledger));
    if (!boundary_plan->ready()) {
      ThrowFailure(boundary_plan->local_preflight_status());
    }
  });
  std::vector<PersistentStageRankMemory> inverse_phases;
  Agreed(transport, schedule, generation, 31, [&] {
    inverse_phases = {PhaseMemory(
        ledger->resident_bytes(),
        ComplexBytes(boundary_plan->local_element_count(
            PersistentRedistributionDirection::kTensorToMatrix)),
        boundary_plan->execution_workspace_bytes())};
  });
  const auto inverse_memory_plan = BuildCollectiveStageMemoryPlan(
      inverse_phases, ledger, transport, schedule, generation, 32);
  auto inverse_reservation = ReservePersistentStageMemory(
      inverse_memory_plan, transport.logical_rank(), ledger, transport);
  auto boundary = InverseFactor(
      std::move(*implicit), *boundary_plan,
      request.successor_generation, &inverse_reservation, transport, ledger);
  return {std::move(boundary), std::move(*triangular),
          plan.triangular_shape(), request.side};
}

ResidentSpectatorFactors::ResidentSpectatorFactors(
    std::unique_ptr<const OrthogonalizationPlan> plan,
    DistributedOrthogonalizationResult factors,
    sam::local::MemoryReservation implicit,sam::local::MemoryReservation triangular,
    sam::local::MemoryReservation metadata,std::uint64_t active,
    std::uint64_t layout,std::uint64_t generation,std::uint64_t digest,
    std::size_t rank) noexcept
    :implicit_lease_(std::move(implicit)),triangular_lease_(std::move(triangular)),
     metadata_lease_(std::move(metadata)),plan_(std::move(plan)),
     factors_(std::move(factors)),active_(active),source_layout_(layout),
     generation_(generation),digest_(digest),rank_(rank) {}

void ResidentSpectatorFactors::ValidateSource(
    const PersistentDistributedTensorView& source,
    const ActiveBitsFactorizationPlan& active) const {
  if(!plan_ || source.layout().fingerprint()!=source_layout_ ||
      source.layout().identity().generation()!=generation_ ||
      source.logical_rank()!=rank_ || active.fingerprint()!=active_ ||
      active.matrix_view().source_layout_fingerprint()!=source_layout_ ||
      BitwiseComplexDigest(source.local_payload().data(),source.local_payload().size())!=digest_)
    throw sam::local::LocalInputError("resident spectator source has changed");
}

ResidentSpectatorFactors PrepareResidentSpectatorFactors(
    const PersistentDistributedTensorView& source,const ActiveBitsFactorizationPlan& active,
    const ResidentSpectatorSettings& settings,const DistributedOrthogonalizationBackend& backend,
    CollectiveTransport& transport,const std::shared_ptr<sam::local::MemoryLedger>& ledger) {
  const auto schedule=settings.schedule_fingerprint;
  const auto generation=source.layout().identity().generation();
  std::optional<sam::local::MemoryReservation> metadata_claim;
  std::uint64_t source_digest=0;
  FixedMetadataWords expected;
  std::size_t local_budget=0;
  Agreed(transport,schedule,generation,0,[&]{
    const auto& view=active.matrix_view();
    const auto side=active.factorization_layout().side();
    if(!ledger || !schedule || !settings.maximum_message_elements ||
        !settings.maximum_metadata_bytes || source.logical_rank()!=transport.logical_rank() ||
        source.layout().rank_order().size()!=transport.logical_size() ||
        view.rank_order().size()!=transport.logical_size() ||
        view.source_layout_fingerprint()!=source.layout().fingerprint() ||
        view.source_identity_fingerprint()!=source.layout().identity().fingerprint() ||
        view.source_generation()!=generation || active.spectator_positions().empty() ||
        (side!=FactorizationSide::kLeftBoundaryQr && side!=FactorizationSide::kRightBoundaryLq))
      throw sam::local::LocalInputError("resident spectator preparation has invalid source or settings");
    const auto& qaxes=side==FactorizationSide::kLeftBoundaryQr?view.row_components():view.column_components();
    for(const auto& axis:qaxes)
      if(axis.kind!=MatrixIndexComponentKind::kPhysicalBitRange)
        throw sam::local::LocalInputError("resident spectator Q must contain physical spectator indices only");
    metadata_claim.emplace(ledger->ReserveResident(settings.maximum_metadata_bytes));
    source_digest=BitwiseComplexDigest(source.local_payload().data(),source.local_payload().size());
    expected={active.fingerprint(),view.fingerprint(),source.layout().fingerprint(),
              static_cast<std::uint64_t>(settings.maximum_message_elements)};
    const auto headroom=ledger->available_headroom();
    local_budget=headroom.available_total_bytes.value_or(sam::local::CheckedAdd(
        {headroom.available_resident_bytes,headroom.available_workspace_bytes}));
  });
  const auto agreed_words=transport.ExchangeFixedWords(BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(),schedule,kEvent,90,generation}),expected,expected.size());
  Agreed(transport,schedule,generation,1,[&]{
    if(agreed_words.size()!=sam::local::CheckedMultiply({expected.size(),transport.logical_size()}))
      throw sam::local::LocalInputError("resident spectator agreement width differs");
    for(std::size_t i=0;i<agreed_words.size();++i)
      if(agreed_words[i]!=expected[i%expected.size()])
        throw sam::local::LocalInputError("resident spectator plan differs across ranks");
  });
  const auto common_metadata_budget=CommonRouteMetadataBudget(transport,schedule,generation,ledger);
  const auto budget=CommonProviderBudget(transport,schedule,generation,local_budget);
  auto local_plan=PrepareDistributedOrthogonalizationPlanLocal(backend,active.factorization_layout(),budget);
  Agreed(transport,schedule,generation,3,[&]{
    if(!local_plan.ready())std::rethrow_exception(local_plan.local_exception());
  });
  std::unique_ptr<const OrthogonalizationPlan> saved_plan;
  Agreed(transport,schedule,generation,4,[&]{
    const auto finalized=FinalizeDistributedOrthogonalizationPlanCollective(backend,std::move(local_plan));
    saved_plan=std::make_unique<const OrthogonalizationPlan>(finalized);
  });
  const auto& plan=*saved_plan;
  std::optional<PersistentMatrixRedistributionPlan> input_redistribution;
  Agreed(transport,schedule,generation,5,[&]{
    // Two live provider plans plus bounded agreement/phase control metadata.
    const auto one=sam::local::CheckedAdd({sizeof(OrthogonalizationPlan),
        plan.backend_id().capacity()+1,plan.provider_version().capacity()+1,
        plan.build_manifest().capacity()+1,plan.validation_manifest().capacity()+1,
        plan.process_group_id().capacity()+1,
        sam::local::CheckedMultiply({plan.rank_order().capacity(),sizeof(std::size_t)}),
        sam::local::CheckedMultiply({plan.reduction_tree().capacity(),sizeof(ReductionTreeEdge)}),
        sam::local::CheckedMultiply({plan.input_elements_per_rank().capacity(),sizeof(std::size_t)}),
        sam::local::CheckedMultiply({plan.implicit_elements_per_rank().capacity(),sizeof(std::size_t)}),
        sam::local::CheckedMultiply({plan.triangular_elements_per_rank().capacity(),sizeof(std::size_t)}),
        sam::local::CheckedMultiply({plan.rank_estimates().capacity(),sizeof(OrthogonalizationResourceEstimate)})});
    if(sam::local::CheckedAdd({sam::local::CheckedMultiply({one,2}),4096,
          sam::local::CheckedMultiply({transport.logical_size(),256})})>settings.maximum_metadata_bytes)
      throw sam::local::ResourceLimit("resident spectator metadata exceeds its reservation");
    input_redistribution.emplace(Redistribution(source.layout(),active.matrix_view(),
        kEvent^schedule,100,transport,settings.maximum_message_elements,common_metadata_budget,ledger));
    if(!input_redistribution->ready())ThrowFailure(input_redistribution->local_preflight_status());
  });
  const auto slot=plan.process_slot(transport.logical_rank());
  std::size_t input_bytes = 0;
  std::size_t implicit_bytes = 0;
  std::size_t triangular_bytes = 0;
  std::size_t provider_workspace = 0;
  std::vector<PersistentStageRankMemory> provider_phases;
  Agreed(transport, schedule, generation, 10, [&] {
    input_bytes = ComplexBytes(
        input_redistribution->matrix_layout()
            .local_shape(transport.logical_rank())
            .element_count);
    implicit_bytes =
        ComplexBytes(plan.implicit_elements_per_rank()[slot]);
    triangular_bytes =
        ComplexBytes(plan.triangular_elements_per_rank()[slot]);
    provider_workspace = OrthogonalizationProviderWorkspace(
        plan.rank_estimates()[slot]);
    const auto already = ledger->resident_bytes();
    provider_phases = {
        PhaseMemory(already, input_bytes,
                    input_redistribution->execution_workspace_bytes()),
        PhaseMemory(already,
                    sam::local::CheckedAdd(
                        {input_bytes, implicit_bytes, triangular_bytes}),
                    provider_workspace)};
  });
  const auto provider_memory_plan = BuildCollectiveStageMemoryPlan(
      provider_phases, ledger, transport, schedule, generation, 11);
  std::optional<PersistentStageReservation> provider_reservation;
  provider_reservation.emplace(ReservePersistentStageMemory(
      provider_memory_plan, transport.logical_rank(), ledger, transport));
  std::optional<PersistentDistributedMatrix> matrix;
  matrix.emplace(ExecutePersistentTensorToMatrix(
      source, *input_redistribution, ledger, transport,
      PersistentRedistributionReservation{
          provider_reservation->ClaimResident(input_bytes),
          provider_reservation->ClaimWorkspace(
              input_redistribution->execution_workspace_bytes())}));
  std::optional<sam::local::MemoryReservation> implicit_claim;
  std::optional<sam::local::MemoryReservation> triangular_claim;
  std::optional<sam::local::MemoryReservation> provider_workspace_claim;
  std::unique_ptr<const DistributedMatrixShardView> matrix_view;
  Agreed(transport, schedule, generation, 12, [&] {
    implicit_claim.emplace(
        provider_reservation->ClaimResident(implicit_bytes));
    triangular_claim.emplace(
        provider_reservation->ClaimResident(triangular_bytes));
    provider_workspace_claim.emplace(
        provider_reservation->ClaimWorkspace(provider_workspace));
    matrix_view.reset(new DistributedMatrixShardView(BuildDistributedMatrixShardView(
        active.factorization_layout(),transport.logical_rank(),matrix->local_payload().values())));
  });
  auto local_factor = PrepareDistributedOrthogonalizationFactorizationLocal(
      backend, *matrix_view, plan);
  Agreed(transport, schedule, generation, 13, [&] {
    if (!local_factor.ready()) {
      std::rethrow_exception(local_factor.local_exception());
    }
  });
  std::optional<DistributedOrthogonalizationResult> factors;
  std::exception_ptr provider_exception;
  try {
    factors.emplace(
        ExecuteDistributedOrthogonalizationFactorizationCollective(
            backend, std::move(local_factor)));
  } catch (...) {
    provider_exception = std::current_exception();
  }
  provider_workspace_claim.reset();
  Agreed(transport, schedule, generation, 14, [&] {
    if (provider_exception != nullptr) {
      std::rethrow_exception(provider_exception);
    }
  });

  Agreed(transport,schedule,generation,15,[&]{
    if(ComplexBytes(factors->implicit_factor().local_payload().capacity())>implicit_claim->bytes() ||
        ComplexBytes(factors->triangular_factor().local_payload().capacity())>triangular_claim->bytes())
      throw sam::local::ResourceLimit("resident spectator provider exceeded admitted output capacity");
    if(source_digest!=BitwiseComplexDigest(source.local_payload().data(),source.local_payload().size()))
      throw sam::local::LocalInputError("resident spectator provider changed source");
    implicit_claim->MakePersistent();triangular_claim->MakePersistent();metadata_claim->MakePersistent();
  });
  matrix.reset();provider_reservation.reset();
  return ResidentSpectatorFactors(std::move(saved_plan),std::move(*factors),
      std::move(*implicit_claim),std::move(*triangular_claim),std::move(*metadata_claim),
      active.fingerprint(),source.layout().fingerprint(),generation,source_digest,
      transport.logical_rank());
}

}  // namespace sam::distributed
