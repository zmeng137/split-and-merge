#include "distributed/forward_factorization_redistribution.h"

#include "distributed/matrix_view_plan.h"
#include "distributed/persistent_mps_state_bridge.h"
#include "local/local_errors.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <optional>
#include <utility>

namespace sam::distributed {
namespace {

enum class PreparedSupport : std::uint64_t {
  kLegacyCompatibility = 0,
  kPreparedPersistent = 1,
  kResourceFailure = 2,
  kInternalFailure = 3,
};

CollectiveOperationKey NextPayloadOperation(
    const CollectiveOperationKey &operation) {
  if (operation.phase_ordinal() ==
      std::numeric_limits<std::uint64_t>::max()) {
    throw sam::local::ResourceLimit(
        "forward redistribution phase ordinal is exhausted");
  }
  return BuildCollectiveOperationKey(
      {operation.process_group_fingerprint(),
       operation.schedule_fingerprint(), operation.event_id(),
       operation.phase_ordinal() + UINT64_C(1),
       operation.state_generation()});
}

std::size_t AvailableMetadataBytes(
    const std::shared_ptr<sam::local::MemoryLedger> &ledger);

PreparedSupport ProbePreparedSupport(
    const DistributedBlockMps &source, const GateLayout &source_layout,
    const FactorizationLayout &destination,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    const CollectiveTransport &transport, std::size_t target_local_position,
    std::optional<PersistentDistributedTensorView> *persistent_source,
    std::optional<MatrixViewPlanV1> *matrix_view,
    std::size_t *metadata_bytes) noexcept {
  if (ledger == nullptr ||
      !SupportsPreparedFixedTranscript(
          transport.fixed_transcript_batch_capability())) {
    return PreparedSupport::kLegacyCompatibility;
  }
  try {
    persistent_source->emplace(BuildPersistentGateBlockReadView(
        source, source_layout, destination.source_block_id()));
    const auto &layout = persistent_source->value().layout();
    const bool physical_axis = layout.process_grid()[1] > 1;
    const auto &physical_bits = layout.identity().local_site_to_physical_bit();
    if (target_local_position >= physical_bits.size()) {
      throw sam::local::LocalInputError("gate endpoint position is out of range");
    }
    const auto boundary_endpoint =
        destination.side() == FactorizationSide::kLeftBoundaryQr
            ? physical_bits.size() - 1
            : std::size_t{0};
    // Keep the boundary convention only when it selects the requested bit.
    // Gate endpoints use local-position (least-significant-bit first) order.
    const auto view = physical_axis || physical_bits[target_local_position] != boundary_endpoint
        ? BuildGateEndpointMatrixViewPlanV1(layout, destination, target_local_position)
        : BuildBoundaryMatrixViewPlanV1(layout, destination);
    matrix_view->emplace(view);
    *metadata_bytes = AvailableMetadataBytes(ledger);
    return PreparedSupport::kPreparedPersistent;
  } catch (const sam::local::LocalInputError &) {
    return PreparedSupport::kLegacyCompatibility;
  } catch (const sam::local::ResourceLimit &) {
    return PreparedSupport::kResourceFailure;
  } catch (const std::bad_alloc &) {
    return PreparedSupport::kResourceFailure;
  } catch (...) {
    return PreparedSupport::kInternalFailure;
  }
}

ForwardRedistributionMode SelectMode(
    const PreparedSupport local_support,
    const CollectiveOperationKey &support_operation,
    CollectiveTransport &transport, std::size_t *metadata_bytes) {
  const auto words = transport.ExchangeFixedWords(
      support_operation,
      {static_cast<std::uint64_t>(local_support), *metadata_bytes}, 2);
  bool prepared = true;
  bool resource_failure = false;
  bool internal_failure = false;
  auto common_metadata_bytes = std::numeric_limits<std::size_t>::max();
  for (std::size_t index = 0; index < words.size(); index += 2) {
    const auto word = words[index];
    common_metadata_bytes = std::min(common_metadata_bytes,
        static_cast<std::size_t>(words[index + 1]));
    prepared = prepared &&
               word == static_cast<std::uint64_t>(
                           PreparedSupport::kPreparedPersistent);
    resource_failure = resource_failure ||
                       word == static_cast<std::uint64_t>(
                                   PreparedSupport::kResourceFailure);
    internal_failure = internal_failure ||
                       word == static_cast<std::uint64_t>(
                                   PreparedSupport::kInternalFailure) ||
                       word > static_cast<std::uint64_t>(
                                  PreparedSupport::kInternalFailure);
  }
  if (internal_failure) {
    throw sam::local::InternalFault(
        "forward redistribution prepared support probe failed");
  }
  if (resource_failure) {
    throw sam::local::ResourceLimit(
        "forward redistribution prepared support probe exhausted resources");
  }
  // Storage may be uneven. Routing limits are part of the common transcript.
  *metadata_bytes = common_metadata_bytes;
  return prepared ? ForwardRedistributionMode::kPreparedPersistent
                  : ForwardRedistributionMode::kLegacyCompatibility;
}

std::size_t AvailableMetadataBytes(
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  const auto headroom = ledger->available_headroom();
  std::size_t available = headroom.available_workspace_bytes;
  if (headroom.available_total_bytes.has_value()) {
    available = std::min(available, *headroom.available_total_bytes);
  }
  return std::max(available, std::size_t{1});
}

void ValidatePersistentResult(
    const PersistentDistributedMatrix &matrix,
    const FactorizationLayout &destination) {
  const auto &layout = matrix.layout();
  if (layout.global_shape() != destination.global_matrix_shape() ||
      layout.process_grid() != destination.process_grid() ||
      layout.tile_shape() != destination.tile_shape() ||
      layout.process_group_id() != destination.process_group_id() ||
      layout.rank_order() != destination.rank_order() ||
      layout.storage_order() !=
          PersistentMatrixStorageOrder::kCompactRowMajor ||
      matrix.local_payload().size() !=
          layout.local_shape(matrix.logical_rank()).element_count) {
    throw sam::local::InternalFault(
        "prepared forward matrix disagrees with factorization layout");
  }
}

}  // namespace

ForwardFactorizationMatrix::ForwardFactorizationMatrix(
    Storage storage, const ForwardRedistributionMode mode,
    const std::size_t resident_bytes,
    const std::size_t workspace_bytes) noexcept
    : storage_(std::move(storage)),
      mode_(mode),
      resident_bytes_(resident_bytes),
      workspace_bytes_(workspace_bytes) {}

ForwardFactorizationMatrix::ForwardFactorizationMatrix(
    ForwardFactorizationMatrix &&) noexcept = default;

ForwardFactorizationMatrix &ForwardFactorizationMatrix::operator=(
    ForwardFactorizationMatrix &&) noexcept = default;

const std::vector<sam::Complex> &
ForwardFactorizationMatrix::local_payload() const noexcept {
  const auto *persistent = std::get_if<PersistentDistributedMatrix>(&storage_);
  if (persistent != nullptr) return persistent->local_payload().values();
  return std::get<RankLocalRedistributedMatrix>(storage_).local_payload();
}

ForwardRedistributionMode ForwardFactorizationMatrix::mode() const noexcept {
  return mode_;
}

std::size_t ForwardFactorizationMatrix::resident_bytes() const noexcept {
  return resident_bytes_;
}

std::size_t ForwardFactorizationMatrix::workspace_bytes() const noexcept {
  return workspace_bytes_;
}

ForwardFactorizationMatrix ExecuteForwardFactorizationRedistribution(
    const DistributedBlockMps &source, const GateLayout &source_layout,
    const FactorizationLayout &destination,
    const RedistributionPlan &legacy_plan,
    const CollectiveOperationKey &operation,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport,
    ForwardRedistributionObservation *observation) {
  std::optional<PersistentDistributedTensorView> prepared_source;
  std::optional<MatrixViewPlanV1> prepared_view;
  std::size_t metadata_bytes = 0;
  const auto local_support =
      ProbePreparedSupport(source, source_layout, destination, ledger,
                           transport, legacy_plan.target_local_position(),
                           &prepared_source, &prepared_view, &metadata_bytes);
  const auto mode = SelectMode(local_support, operation, transport, &metadata_bytes);
  const auto payload_operation = NextPayloadOperation(operation);

  if (mode == ForwardRedistributionMode::kLegacyCompatibility) {
    auto matrix = ExecuteDistributedRedistribution(
        source, source_layout, destination, legacy_plan, payload_operation,
        ledger, transport);
    const auto destination_bytes = sam::local::CheckedMultiply(
        {matrix.local_payload().size(), sizeof(sam::Complex)});
    const auto workspace_bytes = sam::local::CheckedAdd(
        {destination_bytes, legacy_plan.peak_staging_bytes_per_rank()});
    if (observation != nullptr) {
      *observation = {mode, {}, matrix.local_payload().size(), 0,
                      workspace_bytes};
    }
    return ForwardFactorizationMatrix(
        ForwardFactorizationMatrix::Storage{std::move(matrix)}, mode, 0,
        workspace_bytes);
  }

  // Reuse the authenticated views prepared before the support agreement.
  const auto &persistent_source = prepared_source.value();
  const auto &matrix_view = prepared_view.value();
  if (payload_operation.phase_ordinal() >
      static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw sam::local::ResourceLimit(
        "forward redistribution phase exceeds local size limits");
  }
  const PersistentRedistributionLimits limits{
      transport.logical_size(), legacy_plan.max_chunk_elements(),
      metadata_bytes,
      sam::local::CheckedAdd(
          {persistent_source.layout().global_shape().element_count(),
           transport.logical_size(), std::size_t{1}}),
      ledger};
  const auto plan = PlanPersistentTensorToMatrix(
      persistent_source.layout(), matrix_view,
      {transport.process_group_fingerprint(), payload_operation.event_id(),
       static_cast<std::size_t>(payload_operation.phase_ordinal()),
       transport.logical_rank()},
      limits, &transport);
  PersistentRedistributionExecutionObservation persistent_observation{};
  auto matrix = ExecutePersistentTensorToMatrix(
      persistent_source, plan, ledger, transport, std::nullopt,
      &persistent_observation);
  ValidatePersistentResult(matrix, destination);
  const auto resident_bytes = matrix.local_payload().reserved_bytes();
  const auto workspace_bytes = sam::local::CheckedAdd(
      {plan.charged_metadata_bytes(), plan.execution_workspace_bytes()});
  if (observation != nullptr) {
    *observation = {mode, persistent_observation.batch,
                    matrix.local_payload().size(), resident_bytes,
                    workspace_bytes};
  }
  return ForwardFactorizationMatrix(
      ForwardFactorizationMatrix::Storage{std::move(matrix)}, mode,
      resident_bytes, workspace_bytes);
}

}  // namespace sam::distributed
