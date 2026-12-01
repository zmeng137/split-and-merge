#include "distributed/persistent_tensor_merge.h"
#include "benchmark/compute_probe.h"

#include "distributed/collective_transcript.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sam::distributed {

namespace detail {

/// Exclusive mutation seam for the transient left merge matrix. It scales
/// each locally owned global column and immediately refreshes the digest.
class PersistentTensorMergeMatrixAccess final {
 public:
  static void MultiplyColumns(PersistentDistributedMatrix *matrix,
                              const std::vector<double> &lambda) {
    if (matrix == nullptr ||
        matrix->layout().global_shape()[1] != lambda.size() ||
        matrix->local_payload_.size() !=
            matrix->layout().local_shape(matrix->logical_rank()).element_count) {
      throw sam::local::LocalInputError(
          "persistent merge Lambda does not match the left matrix");
    }
    for (std::size_t offset = 0; offset < matrix->local_payload_.size();
         ++offset) {
      const auto coordinate = LocateBlockCyclicMatrixLocalElementV1(
          matrix->layout(), matrix->logical_rank(), offset);
      const auto value = matrix->local_payload_[offset] *
                         lambda[coordinate.global_column];
      if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
        throw sam::local::NumericalFailure(
            "persistent merge Lambda scaling produced a nonfinite value");
      }
      matrix->local_payload_[offset] = value;
    }
    matrix->local_payload_digest_ = BitwiseComplexDigest(
        matrix->local_payload_.data(), matrix->local_payload_.size());
  }

  static LeasedBuffer<sam::Complex> TakePayload(
      PersistentDistributedMatrix *matrix) {
    if (matrix == nullptr || matrix->resident_ledger_ == nullptr ||
        matrix->local_payload_.memory_kind() !=
            sam::local::MemoryKind::kResident ||
        matrix->local_payload_.size() !=
            matrix->layout().local_shape(matrix->logical_rank()).element_count) {
      throw sam::local::LocalInputError(
          "persistent merge cannot consume an invalid matrix payload");
    }
    matrix->local_payload_digest_ = BitwiseComplexDigest(nullptr, 0);
    return std::move(matrix->local_payload_);
  }
};

/// Releases an owned temporary fragment after both redistribution reads have
/// completed. Borrowed tensors are never passed through this seam.
class PersistentTensorMergeOwnedTensorAccess final {
 public:
  static void ReleasePayload(PersistentDistributedTensor *tensor) noexcept {
    if (tensor == nullptr) return;
    auto released = std::move(tensor->local_payload_);
    static_cast<void>(released);
  }
};

}  // namespace detail

namespace {

constexpr std::uint64_t kMergeControlEvent =
    UINT64_C(0x504d455247453031);

DistributedFailureRecord FailureForCurrentException(
    const CollectiveTransport &transport, std::size_t phase) noexcept {
  try {
    throw;
  } catch (const sam::local::ResourceLimit &) {
    return BuildDistributedFailure(DistributedFailureCode::kResource,
                                   transport.logical_rank(),
                                   kMergeControlEvent, phase);
  } catch (const std::bad_alloc &) {
    return BuildDistributedFailure(DistributedFailureCode::kResource,
                                   transport.logical_rank(),
                                   kMergeControlEvent, phase);
  } catch (const sam::local::NumericalFailure &) {
    return BuildDistributedFailure(DistributedFailureCode::kNonFinite,
                                   transport.logical_rank(),
                                   kMergeControlEvent, phase);
  } catch (const sam::local::LocalInputError &) {
    return BuildDistributedFailure(DistributedFailureCode::kShape,
                                   transport.logical_rank(),
                                   kMergeControlEvent, phase);
  } catch (...) {
    return BuildDistributedFailure(DistributedFailureCode::kBackend,
                                   transport.logical_rank(),
                                   kMergeControlEvent, phase);
  }
}

[[noreturn]] void ThrowFailure(const DistributedFailureRecord &failure,
                               const char *local_detail = nullptr) {
  const auto phase = std::to_string(failure.phase_ordinal());
  const auto rank = std::to_string(failure.logical_rank()) +
      (local_detail == nullptr ? std::string{} : ": " + std::string(local_detail));
  switch (failure.code()) {
    case DistributedFailureCode::kResource:
      throw sam::local::ResourceLimit(
          "persistent merge resource failure at phase " + phase +
          " on rank " + rank);
    case DistributedFailureCode::kNonFinite:
      throw sam::local::NumericalFailure(
          "persistent merge numerical failure at phase " + phase +
          " on rank " + rank);
    case DistributedFailureCode::kShape:
    case DistributedFailureCode::kProtocolMismatch:
      throw sam::local::LocalInputError(
          "persistent merge protocol failure at phase " + phase +
          " on rank " + rank);
    case DistributedFailureCode::kBackend:
    case DistributedFailureCode::kTransportFatal:
      throw sam::local::InternalFault(
          "persistent merge backend failure at phase " + phase +
          " on rank " + rank);
    case DistributedFailureCode::kNone:
      break;
  }
  throw sam::local::InternalFault("persistent merge invalid failure state");
}

template <typename Function>
void Agreed(CollectiveTransport &transport, std::uint64_t schedule,
            std::uint64_t generation, std::size_t phase,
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
      {transport.process_group_fingerprint(), schedule, kMergeControlEvent,
       phase, generation});
  const auto agreed = transport.Agree(key, status);
  if (!agreed.ok()) {
    if (transport.logical_size() == 1 && local_exception != nullptr) {
      std::rethrow_exception(local_exception);
    }
    // Preserve the originating rank's explanation after the collective has
    // completed; peers retain the agreed category, rank and phase.
    if (local_exception != nullptr) {
      try {
        std::rethrow_exception(local_exception);
      } catch (const std::exception &error) {
        ThrowFailure(agreed, error.what());
      } catch (...) {
      }
    }
    ThrowFailure(agreed);
  }
}

bool IsComponent(const MatrixIndexComponent &component,
                 MatrixIndexComponentKind kind, std::size_t begin,
                 std::size_t count) noexcept {
  return component.kind == kind && component.physical_bit_begin == begin &&
         component.physical_bit_count == count;
}

bool CanonicalPhysicalBits(const PersistentMpsTensorIdentity &identity,
                           std::size_t physical_extent) {
  const auto &bits = identity.local_site_to_physical_bit();
  if (bits.size() != identity.ordered_physical_sites().size() ||
      sam::local::CheckedPowerOfTwo(bits.size()) != physical_extent) {
    return false;
  }
  for (std::size_t index = 0; index < bits.size(); ++index) {
    if (bits[index] != index) return false;
  }
  return true;
}

bool LeftViewConvention(const MatrixViewPlanV1 &view,
                        std::size_t physical_bits) noexcept {
  const auto &rows = view.row_components();
  const auto &columns = view.column_components();
  return rows.size() == 2 && columns.size() == 1 &&
         IsComponent(rows[0], MatrixIndexComponentKind::kLeftBond, 0, 0) &&
         IsComponent(rows[1], MatrixIndexComponentKind::kPhysicalBitRange, 0,
                     physical_bits) &&
         IsComponent(columns[0], MatrixIndexComponentKind::kRightBond, 0, 0);
}

bool RightViewConvention(const MatrixViewPlanV1 &view,
                         std::size_t physical_bits) noexcept {
  const auto &rows = view.row_components();
  const auto &columns = view.column_components();
  return rows.size() == 1 && columns.size() == 2 &&
         IsComponent(rows[0], MatrixIndexComponentKind::kLeftBond, 0, 0) &&
         IsComponent(columns[0], MatrixIndexComponentKind::kPhysicalBitRange,
                     0, physical_bits) &&
         IsComponent(columns[1], MatrixIndexComponentKind::kRightBond, 0, 0);
}

bool TargetViewConvention(const MatrixViewPlanV1 &view,
                          std::size_t left_bits,
                          std::size_t right_bits) noexcept {
  const auto &rows = view.row_components();
  const auto &columns = view.column_components();
  return rows.size() == 2 && columns.size() == 2 &&
         IsComponent(rows[0], MatrixIndexComponentKind::kLeftBond, 0, 0) &&
         IsComponent(rows[1], MatrixIndexComponentKind::kPhysicalBitRange, 0,
                     left_bits) &&
         IsComponent(columns[0], MatrixIndexComponentKind::kPhysicalBitRange,
                     left_bits, right_bits) &&
         IsComponent(columns[1], MatrixIndexComponentKind::kRightBond, 0, 0);
}

std::uint64_t LambdaDigest(const std::vector<double> &values) noexcept {
  std::uint64_t hash = UINT64_C(14695981039346656037);
  for (const double value : values) {
    std::uint64_t word = 0;
    static_assert(sizeof(word) == sizeof(value));
    std::memcpy(&word, &value, sizeof(word));
    for (unsigned shift = 0; shift < 64; shift += 8) {
      hash ^= (word >> shift) & UINT64_C(0xff);
      hash *= UINT64_C(1099511628211);
    }
  }
  return hash == 0 ? UINT64_C(1) : hash;
}

void ValidateRequest(
    const PersistentTensorLayoutV1 &left_layout,
    std::size_t left_rank,
    const PersistentTensorLayoutV1 &right_layout,
    std::size_t right_rank,
    const PersistentTensorMergeRequest &request,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    const CollectiveTransport &transport) {
  if (request.target_seed_layout != nullptr &&
      (transport.logical_size() != left_layout.rank_order().size() ||
       transport.logical_size() != right_layout.rank_order().size() ||
       transport.logical_size() != request.target_seed_layout->rank_order().size() ||
       left_layout.process_grid() != right_layout.process_grid() ||
       left_layout.process_grid() != request.target_seed_layout->process_grid())) {
    throw sam::local::LocalInputError(
        "persistent merge tensor group mismatch: expected_ranks=" +
        std::to_string(transport.logical_size()) + " left_ranks=" +
        std::to_string(left_layout.rank_order().size()) + " right_ranks=" +
        std::to_string(right_layout.rank_order().size()) + " target_ranks=" +
        std::to_string(request.target_seed_layout->rank_order().size()));
  }
  if (request.left_matrix_view == nullptr ||
      request.right_matrix_view == nullptr ||
      request.target_seed_layout == nullptr ||
      request.target_matrix_view == nullptr ||
      request.middle_lambda == nullptr || ledger == nullptr ||
      request.redistribution_limits.metadata_ledger.get() != ledger.get() ||
      request.gemm_per_rank_budget_bytes == 0 ||
      transport.logical_rank() != left_rank ||
      transport.logical_rank() != right_rank ||
      request.redistribution_limits.process_group_size !=
          transport.logical_size() ||
      left_layout.process_group_id() != right_layout.process_group_id() ||
      left_layout.process_group_id() !=
          request.target_seed_layout->process_group_id() ||
      request.target_seed_layout->identity().generation() ==
          std::numeric_limits<std::uint64_t>::max() ||
      left_layout.identity().partition_fingerprint() !=
          right_layout.identity().partition_fingerprint() ||
      request.successor_generation !=
          request.target_seed_layout->identity().generation() + UINT64_C(1)) {
    throw sam::local::LocalInputError("persistent merge request is invalid");
  }
  const auto &left_shape = left_layout.global_shape().extents();
  const auto &right_shape = right_layout.global_shape().extents();
  const auto &target_shape =
      request.target_seed_layout->global_shape().extents();
  const auto left_bits =
      left_layout.identity().ordered_physical_sites().size();
  const auto right_bits =
      right_layout.identity().ordered_physical_sites().size();
  const auto &lambda = *request.middle_lambda;
  if (left_shape.size() != 3 || right_shape.size() != 3 ||
      target_shape.size() != 3 || left_shape[2] != right_shape[0] ||
      lambda.size() != left_shape[2] ||
      target_shape != std::vector<std::size_t>{
                          left_shape[0],
                          sam::local::CheckedMultiply(
                              {left_shape[1], right_shape[1]}),
                          right_shape[2]} ||
      !CanonicalPhysicalBits(left_layout.identity(), left_shape[1]) ||
      !CanonicalPhysicalBits(right_layout.identity(), right_shape[1]) ||
      !CanonicalPhysicalBits(request.target_seed_layout->identity(),
                             target_shape[1]) ||
      left_layout.tile_shape()[0] != left_shape[0] ||
      left_layout.tile_shape()[2] != left_shape[2] ||
      left_layout.tile_counts()[0] != 1 ||
      left_layout.tile_counts()[2] != 1 ||
      right_layout.tile_shape()[0] != right_shape[0] ||
      right_layout.tile_shape()[2] != right_shape[2] ||
      right_layout.tile_counts()[0] != 1 ||
      right_layout.tile_counts()[2] != 1 ||
      request.target_seed_layout->tile_shape()[0] != target_shape[0] ||
      request.target_seed_layout->tile_shape()[2] != target_shape[2] ||
      request.target_seed_layout->tile_counts()[0] != 1 ||
      request.target_seed_layout->tile_counts()[2] != 1 ||
      left_layout.process_grid()[0] != 1 ||
      left_layout.process_grid()[2] != 1 ||
      left_layout.identity().object_kind() !=
          PersistentMpsObjectKind::kGamma ||
      right_layout.identity().object_kind() !=
          PersistentMpsObjectKind::kGamma ||
      request.target_seed_layout->identity().object_kind() !=
          PersistentMpsObjectKind::kGamma) {
    throw sam::local::LocalInputError(
        "persistent merge tensor geometry is invalid");
  }
  std::vector<std::size_t> combined_sites =
      left_layout.identity().ordered_physical_sites();
  const auto &right_sites = right_layout.identity().ordered_physical_sites();
  combined_sites.insert(combined_sites.end(), right_sites.begin(),
                        right_sites.end());
  if (combined_sites !=
          request.target_seed_layout->identity().ordered_physical_sites() ||
      request.left_matrix_view->source_layout_fingerprint() !=
          left_layout.fingerprint() ||
      request.right_matrix_view->source_layout_fingerprint() !=
          right_layout.fingerprint() ||
      request.target_matrix_view->source_layout_fingerprint() !=
          request.target_seed_layout->fingerprint() ||
      !LeftViewConvention(*request.left_matrix_view, left_bits) ||
      !RightViewConvention(*request.right_matrix_view, right_bits) ||
      !TargetViewConvention(*request.target_matrix_view, left_bits,
                            right_bits) ||
      request.left_matrix_view->process_grid() !=
          request.right_matrix_view->process_grid() ||
      request.left_matrix_view->process_grid() !=
          request.target_matrix_view->process_grid() ||
      request.left_matrix_view->matrix_tile_shape() !=
          request.right_matrix_view->matrix_tile_shape() ||
      request.left_matrix_view->matrix_tile_shape() !=
          request.target_matrix_view->matrix_tile_shape() ||
      request.left_matrix_view->rank_order() !=
          request.right_matrix_view->rank_order() ||
      request.left_matrix_view->rank_order() !=
          request.target_matrix_view->rank_order() ||
      request.left_matrix_view->rank_order().size() !=
          transport.logical_size()) {
    throw sam::local::LocalInputError(
        "persistent merge matrix convention is invalid");
  }
  for (const double value : lambda) {
    if (!std::isfinite(value) || value <= 0.0) {
      throw sam::local::LocalInputError(
          "persistent merge Lambda must be finite and positive");
    }
  }
  for (const auto &operation : {request.left_operation,
                                request.right_operation,
                                request.target_operation}) {
    if (operation.process_group_fingerprint !=
            transport.process_group_fingerprint() ||
        operation.logical_rank != transport.logical_rank()) {
      throw sam::local::LocalInputError(
          "persistent merge operation identity is invalid");
    }
  }
  if (request.left_operation.event_id == request.right_operation.event_id ||
      request.left_operation.event_id == request.target_operation.event_id ||
      request.right_operation.event_id == request.target_operation.event_id ||
      request.left_operation.event_id == kMergeControlEvent ||
      request.right_operation.event_id == kMergeControlEvent ||
      request.target_operation.event_id == kMergeControlEvent ||
      request.control_base_phase_ordinal >
          std::numeric_limits<std::size_t>::max() - 5) {
    throw sam::local::LocalInputError(
        "persistent merge redistribution events must be distinct");
  }
}

void RequireRankAgreement(const PersistentTensorMergeRequest &request,
                          CollectiveTransport &transport,
                          std::uint64_t schedule,
                          std::uint64_t generation) {
  const FixedMetadataWords local{
      request.left_matrix_view->fingerprint(),
      request.right_matrix_view->fingerprint(),
      request.target_seed_layout->fingerprint(),
      request.target_matrix_view->fingerprint(),
      static_cast<std::uint64_t>(request.middle_lambda->size()),
      LambdaDigest(*request.middle_lambda),
      static_cast<std::uint64_t>(request.gemm_per_rank_budget_bytes)};
  const std::size_t phase = request.control_base_phase_ordinal + 1;
  const auto key = BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(), schedule, kMergeControlEvent,
       phase, generation});
  const auto all = transport.ExchangeFixedWords(key, local, local.size());
  if (all.size() != local.size() * transport.logical_size()) {
    throw sam::local::InternalFault(
        "persistent merge rank agreement width is invalid");
  }
  for (std::size_t rank = 0; rank < transport.logical_size(); ++rank) {
    if (!std::equal(local.begin(), local.end(),
                    all.begin() + static_cast<std::ptrdiff_t>(
                                      rank * local.size()))) {
      throw sam::local::LocalInputError(
          "persistent merge ranks received different immutable inputs");
    }
  }
}

}  // namespace

namespace {

struct MergeInput final {
  const PersistentDistributedTensorView* view;
  const PersistentDistributedTensor* tensor;
};

PersistentDistributedTensorView PrepareMergeInput(const MergeInput& input) {
  if((input.view==nullptr)==(input.tensor==nullptr))
    throw sam::local::LocalInputError("persistent merge input authority is invalid");
  if(input.tensor) return BuildPersistentDistributedTensorView(*input.tensor);
  return BuildPersistentDistributedTensorView(input.view->layout(),
      input.view->logical_rank(),input.view->local_payload());
}

PersistentDistributedMatrix ExecuteMergeMatrices(
    PersistentDistributedMatrix &&left_matrix,
    PersistentDistributedMatrix &&right_matrix,
    const PersistentMatrixRedistributionPlan &target_plan,
    const PersistentTensorMergeRequest &request,
    const DistributedGemmBackend &gemm_backend,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport, std::uint64_t schedule,
    std::uint64_t generation) {
  Agreed(transport, schedule, generation,
         request.control_base_phase_ordinal + 3, [&] {
           detail::PersistentTensorMergeMatrixAccess::MultiplyColumns(
               &left_matrix, *request.middle_lambda);
         });

  const auto gemm_plan = PlanDistributedGemmConsuming(
      gemm_backend, left_matrix.layout(), right_matrix.layout(),
      target_plan.matrix_layout(), request.gemm_per_rank_budget_bytes);
  std::optional<LeasedBuffer<sam::Complex>> output_payload;
  std::optional<sam::local::MemoryReservation> provider_workspace;
  Agreed(transport, schedule, generation,
         request.control_base_phase_ordinal + 4, [&] {
           output_payload.emplace(
               ledger,
               target_plan.matrix_layout()
                   .local_shape(transport.logical_rank())
                   .element_count);
           const std::size_t workspace_bytes = sam::local::CheckedAdd(
               {gemm_plan.estimate().temporary_bytes_per_rank,
                gemm_plan.estimate().safety_reserve_bytes_per_rank});
           if (workspace_bytes != 0) {
             provider_workspace.emplace(
                 ledger->ReserveWorkspace(workspace_bytes));
           }
         });
  auto left_payload =
      detail::PersistentTensorMergeMatrixAccess::TakePayload(&left_matrix);
  auto right_payload =
      detail::PersistentTensorMergeMatrixAccess::TakePayload(&right_matrix);
  ExecuteDistributedGemmConsuming(
      gemm_backend, gemm_plan, transport.logical_rank(),
      std::move(left_payload), std::move(right_payload), &*output_payload);
  provider_workspace.reset();

  std::optional<PersistentDistributedMatrix> output_matrix;
  Agreed(transport, schedule, generation,
         request.control_base_phase_ordinal + 5, [&] {
           output_matrix.emplace(
               BuildPersistentDistributedMatrixFromProviderResult(
                   target_plan, std::move(*output_payload), ledger));
         });
  return std::move(*output_matrix);
}

PersistentDistributedTensor ExecutePersistentTensorMergeImpl(
    const MergeInput& left_input,
    const MergeInput& right_input,
    PersistentDistributedTensor *left_owner,
    PersistentDistributedTensor *right_owner,
    const PersistentTensorMergeRequest &request,
    const DistributedGemmBackend &gemm_backend,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport) {
  sam::benchmark::ScopedComputeProbeRegion probe(
      sam::benchmark::ComputeProbeRegion::kPersistentMergeExecution);
  const std::uint64_t schedule = request.target_matrix_view == nullptr
                                     ? UINT64_C(1)
                                     : request.target_matrix_view->fingerprint();
  const std::uint64_t generation =
      request.target_seed_layout == nullptr
          ? UINT64_C(1)
          : request.target_seed_layout->identity().generation();
  std::optional<PersistentDistributedTensorView> prepared_left,prepared_right;
  Agreed(transport, schedule, generation,
         request.control_base_phase_ordinal, [&] {
#if defined(SAM_PERSISTENT_TENSOR_MERGE_TEST_HOOKS)
           test_support::BeforePersistentTensorMergeEntry();
#endif
           // Every overload prepares checked views inside the same existing
           // subgroup agreement, before any rank can enter redistribution.
           prepared_left.emplace(PrepareMergeInput(left_input));
           prepared_right.emplace(PrepareMergeInput(right_input));
           const auto& left=*prepared_left;
           const auto& right=*prepared_right;
           ValidateRequest(left.layout(), left.logical_rank(), right.layout(),
                           right.logical_rank(), request, ledger, transport);
           if ((left_owner != nullptr &&
                &left_owner->local_payload().values() !=
                    &left.local_payload()) ||
               (right_owner != nullptr &&
                &right_owner->local_payload().values() !=
                    &right.local_payload()) ||
               (left_owner != nullptr && left_owner == right_owner)) {
             throw sam::local::LocalInputError(
                 "persistent merge consuming owner does not match its view");
           }
         });
  const auto& left=*prepared_left;
  const auto& right=*prepared_right;
  RequireRankAgreement(request, transport, schedule, generation);

  std::optional<PersistentMatrixRedistributionPlan> left_plan;
  std::optional<PersistentMatrixRedistributionPlan> right_plan;
  std::optional<PersistentMatrixRedistributionPlan> target_plan;
  Agreed(transport, schedule, generation,
         request.control_base_phase_ordinal + 2, [&] {
           left_plan.emplace(PlanPersistentTensorToMatrix(
               left.layout(), *request.left_matrix_view,
               request.left_operation, request.redistribution_limits, &transport));
           right_plan.emplace(PlanPersistentTensorToMatrix(
               right.layout(), *request.right_matrix_view,
               request.right_operation, request.redistribution_limits, &transport));
           target_plan.emplace(PlanPersistentTensorToMatrix(
               *request.target_seed_layout, *request.target_matrix_view,
               request.target_operation, request.redistribution_limits, &transport));
           if (!left_plan->ready() || !right_plan->ready() ||
               !target_plan->ready()) {
             throw sam::local::LocalInputError(
                 "persistent merge redistribution plan is not ready");
           }
         });

  std::optional<PersistentDistributedMatrix> left_matrix;
  std::optional<PersistentDistributedMatrix> right_matrix;
  left_matrix.emplace(ExecutePersistentTensorToMatrix(
      left, *left_plan, ledger, transport));
  right_matrix.emplace(ExecutePersistentTensorToMatrix(
      right, *right_plan, ledger, transport));
  detail::PersistentTensorMergeOwnedTensorAccess::ReleasePayload(left_owner);
  detail::PersistentTensorMergeOwnedTensorAccess::ReleasePayload(right_owner);
  auto output_matrix = ExecuteMergeMatrices(
      std::move(*left_matrix), std::move(*right_matrix), *target_plan,
      request, gemm_backend, ledger, transport, schedule, generation);
  return ExecuteMatrixToPersistentTensorConsuming(
      std::move(output_matrix), *target_plan, request.successor_generation,
      ledger, transport);
}

}  // namespace

PersistentDistributedMatrix ExecutePersistentMatrixMerge(
    PersistentDistributedMatrix &&left,
    PersistentDistributedMatrix &&right,
    const PersistentTensorMergeRequest &request,
    const DistributedGemmBackend &gemm_backend,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport) {
  sam::benchmark::ScopedComputeProbeRegion probe(
      sam::benchmark::ComputeProbeRegion::kPersistentMergeExecution);
  const auto schedule = request.target_matrix_view == nullptr
                            ? UINT64_C(1) : request.target_matrix_view->fingerprint();
  const auto generation = request.target_seed_layout == nullptr
                            ? UINT64_C(1) : request.target_seed_layout->identity().generation();
  Agreed(transport, schedule, generation,
         request.control_base_phase_ordinal, [&] {
           ValidateRequest(left.source_layout(), left.logical_rank(),
                           right.source_layout(), right.logical_rank(),
                           request, ledger, transport);
           if (&left == &right) {
             throw sam::local::LocalInputError("matrix merge requires two distinct owners");
           }
           const auto validate = [&](const PersistentDistributedMatrix &matrix,
                                     const MatrixViewPlanV1 &view) {
             const auto &plan = matrix.redistribution_plan();
             if (!plan.ready() || matrix.matrix_view().fingerprint() != view.fingerprint() ||
                 matrix.source_generation() != view.source_generation() ||
                 matrix.source_identity().fingerprint() != view.source_identity_fingerprint() ||
                 matrix.source_layout().fingerprint() != view.source_layout_fingerprint() ||
                 matrix.layout().fingerprint() != plan.matrix_layout().fingerprint() ||
                 matrix.process_group_fingerprint() != transport.process_group_fingerprint() ||
                 plan.operation().logical_rank != transport.logical_rank() ||
                 matrix.local_payload().size() != matrix.layout().local_shape(matrix.logical_rank()).element_count ||
                 matrix.local_payload().memory_kind() != sam::local::MemoryKind::kResident ||
                 !matrix.local_payload().BelongsTo(ledger)) {
               throw sam::local::LocalInputError("matrix merge operand authority is invalid");
             }
             for (const auto value : matrix.local_payload()) {
               if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
                 throw sam::local::NumericalFailure("matrix merge input is nonfinite");
             }
             if (BitwiseComplexDigest(matrix.local_payload().data(), matrix.local_payload().size()) !=
                 matrix.local_payload_digest())
               throw sam::local::LocalInputError("matrix merge input digest is stale");
           };
           validate(left, *request.left_matrix_view);
           validate(right, *request.right_matrix_view);
         });
  RequireRankAgreement(request, transport, schedule, generation);
  std::optional<PersistentMatrixRedistributionPlan> target_plan;
  Agreed(transport, schedule, generation,
         request.control_base_phase_ordinal + 2, [&] {
           // Build the authenticated semantic output before execution. The
           // GEMM writes this exact geometry; no result bytes are relabelled.
           const auto successor = BuildPersistentTensorLayoutSuccessorV1(
               *request.target_seed_layout, request.successor_generation);
           const auto &seed_view = *request.target_matrix_view;
           const auto successor_view = BuildMatrixViewPlanV1(successor,
               {successor.fingerprint(), successor.identity().generation(),
                successor.identity().fingerprint(), seed_view.row_components(),
                seed_view.column_components(), seed_view.process_grid(),
                seed_view.matrix_tile_shape(), seed_view.rank_order()});
           target_plan.emplace(PlanPersistentTensorToMatrix(successor, successor_view,
               request.target_operation, request.redistribution_limits, &transport));
           if (!target_plan->ready())
             throw sam::local::LocalInputError("matrix merge output plan is not ready");
         });
  return ExecuteMergeMatrices(std::move(left), std::move(right), *target_plan,
      request, gemm_backend, ledger, transport, schedule, generation);
}

PersistentDistributedTensor ExecutePersistentTensorMerge(
    const PersistentDistributedTensorView &left,
    const PersistentDistributedTensorView &right,
    const PersistentTensorMergeRequest &request,
    const DistributedGemmBackend &gemm_backend,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport) {
  return ExecutePersistentTensorMergeImpl(
      {&left,nullptr}, {&right,nullptr}, nullptr, nullptr, request, gemm_backend, ledger,
      transport);
}

PersistentDistributedTensor ExecutePersistentTensorMerge(
    const PersistentDistributedTensor &left,
    const PersistentDistributedTensor &right,
    const PersistentTensorMergeRequest &request,
    const DistributedGemmBackend &gemm_backend,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport) {
  return ExecutePersistentTensorMergeImpl(
      {nullptr,&left}, {nullptr,&right}, nullptr, nullptr, request, gemm_backend,
      ledger, transport);
}

PersistentDistributedTensor ExecutePersistentTensorMergeConsuming(
    PersistentDistributedTensor &&left,
    PersistentDistributedTensor &&right,
    const PersistentTensorMergeRequest &request,
    const DistributedGemmBackend &gemm_backend,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport) {
  return ExecutePersistentTensorMergeImpl(
      {nullptr,&left}, {nullptr,&right}, &left, &right, request, gemm_backend, ledger,
      transport);
}

}  // namespace sam::distributed
