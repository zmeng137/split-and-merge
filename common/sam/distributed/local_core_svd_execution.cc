#include "distributed/local_core_svd_execution.h"

#include "distributed/collective_transport.h"
#include "distributed/distributed_core_construction.h"
#include "distributed/distributed_orthogonalization.h"
#include "distributed/distributed_svd_backend.h"
#include "distributed/fixed_partition_execution_schedule.h"
#include "local/exact_factorization.h"
#include "local/local_errors.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>

namespace sam::distributed {

class LocalCoreAgreementAccess final {
 public:
  static LocalCoreSvdResourceFailure MakeResourceFailure(
      const LocalCoreSvdResourceFailureKind kind,
      const std::uint64_t phase_ordinal) {
    return LocalCoreSvdResourceFailure(
        kind, phase_ordinal, "local core SVD resource agreement failed");
  }
};

namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);
constexpr std::uint64_t kMetadataMagic = UINT64_C(0x53414d4c43535644);
constexpr std::uint64_t kMetadataVersion = 1;
constexpr std::size_t kMetadataPrefixWords = 14;

void HashByte(std::uint64_t *hash, const std::uint8_t value) noexcept {
  *hash ^= value;
  *hash *= kFnvPrime;
}

void HashU64(std::uint64_t *hash, std::uint64_t value) noexcept {
  for (std::size_t index = 0; index < sizeof(value); ++index) {
    HashByte(hash, static_cast<std::uint8_t>(value & UINT64_C(0xff)));
    value >>= 8U;
  }
}

void HashSize(std::uint64_t *hash, const std::size_t value) noexcept {
  HashU64(hash, static_cast<std::uint64_t>(value));
}

void HashString(std::uint64_t *hash, const std::string &value) noexcept {
  HashSize(hash, value.size());
  for (const unsigned char character : value) HashByte(hash, character);
}

void HashSizes(std::uint64_t *hash,
               const std::vector<std::size_t> &values) noexcept {
  HashSize(hash, values.size());
  for (const std::size_t value : values) HashSize(hash, value);
}

std::uint64_t DoubleBits(double value) noexcept {
  if (value == 0.0) value = 0.0;
  std::uint64_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

double DoubleFromBits(const std::uint64_t bits) noexcept {
  double value = 0.0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

std::uint64_t MetadataDigest(const FixedMetadataWords &words,
                             const std::size_t count) noexcept {
  std::uint64_t digest = kFnvOffset;
  for (std::size_t index = 0; index < count; ++index) {
    HashU64(&digest, words[index]);
  }
  return digest;
}

CollectiveOperationKey OperationKey(
    const FixedPartitionExecutionSchedule &schedule,
    const CollectiveTransport &transport, const std::uint64_t event_id,
    const std::uint64_t phase_ordinal) {
  return BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(), schedule.fingerprint(), event_id,
       phase_ordinal, schedule.state_generation()});
}

void ValidateStaticBinding(
    const DistributedCoreShard &local_core,
    const FixedPartitionExecutionSchedule &schedule,
    const FactorizationLayout &core_layout,
    const CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  if (ledger == nullptr) {
    throw sam::local::LocalInputError(
        "local core SVD requires a memory ledger");
  }
  const auto *gather = schedule.local_core_gather();
  const auto shape = core_layout.global_matrix_shape();
  const auto &left_plan = schedule.left_orthogonalization();
  const auto &right_plan = schedule.right_orthogonalization();
  const std::size_t left_core_rows = left_plan.triangular_shape()[0];
  const std::size_t right_core_columns = right_plan.triangular_shape()[1];
  if (left_core_rows == 0 || right_core_columns == 0 ||
      shape[0] % left_core_rows != 0 ||
      shape[1] % right_core_columns != 0) {
    throw sam::local::InternalFault(
        "local core shape cannot be folded for its orthogonalization plans");
  }
  const auto &core_plan = schedule.core_construction();
  if (gather == nullptr || gather->max_chunk_elements() == 0 ||
      gather->root_logical_rank() >= core_layout.rank_order().size() ||
      gather->completion_event_id() != *schedule.events().local_core_gather ||
      core_layout.fingerprint() !=
          core_plan.destination_layout_fingerprint() ||
      core_plan.left_plan_fingerprint() !=
          schedule.left_orthogonalization().fingerprint() ||
      core_plan.right_plan_fingerprint() !=
          schedule.right_orthogonalization().fingerprint() ||
      core_plan.process_group_id() !=
          schedule.left_orthogonalization().process_group_id() ||
      core_plan.process_group_id() !=
          schedule.right_orthogonalization().process_group_id() ||
      core_layout.process_group_id() !=
          schedule.placement().process_group_id() ||
      core_layout.global_matrix_shape() != core_plan.core_shape() ||
      core_layout.process_grid() != core_plan.process_grid() ||
      core_layout.tile_shape() != core_plan.tile_shape() ||
      core_layout.rank_order() != core_plan.rank_order() ||
      local_core.plan_fingerprint() != core_plan.fingerprint() ||
      local_core.global_shape() != shape ||
      local_core.logical_rank() != transport.logical_rank() ||
      transport.logical_size() != core_layout.rank_order().size() ||
      transport.process_group_fingerprint() !=
          schedule.placement().fingerprint() ||
      local_core.logical_rank() >= core_layout.rank_order().size() ||
      local_core.local_payload().size() != BlockCyclicLocalElementCount(
          shape, core_layout.process_grid(), core_layout.tile_shape(),
          core_layout.rank_order(), local_core.logical_rank()) ||
      local_core.checksum() !=
          ComputeComplex128Checksum(local_core.local_payload())) {
    throw sam::local::LocalInputError(
        "local core SVD call does not match its frozen schedule");
  }
}

void ValidateGatherCoverage(
    const LocalCoreGatherPlan &gather,
    const FactorizationLayout &core_layout) {
  const auto shape = core_layout.global_matrix_shape();
  const std::size_t total =
      sam::local::CheckedMultiply({shape[0], shape[1]});
  if (gather.total_elements() != total) {
    throw sam::local::InternalFault(
        "local core gather total does not match the core shape");
  }
  std::size_t next_destination = 0;
  for (std::size_t index = 0; index < gather.chunks().size(); ++index) {
    const auto &chunk = gather.chunks()[index];
    const std::size_t source_size =
        chunk.source_logical_rank < core_layout.rank_order().size()
            ? BlockCyclicLocalElementCount(
                  shape, core_layout.process_grid(), core_layout.tile_shape(),
                  core_layout.rank_order(), chunk.source_logical_rank)
            : 0;
    if (chunk.ordinal != index || chunk.element_count == 0 ||
        chunk.element_count > gather.max_chunk_elements() ||
        chunk.destination_logical_rank != gather.root_logical_rank() ||
        chunk.source_logical_rank >= core_layout.rank_order().size() ||
        chunk.source_element_offset > source_size ||
        chunk.element_count > source_size - chunk.source_element_offset ||
        chunk.destination_element_offset != next_destination ||
        next_destination > total ||
        chunk.element_count > total - next_destination) {
      throw sam::local::InternalFault(
          "local core gather chunk is outside its frozen bounds");
    }
    for (std::size_t offset = 0; offset < chunk.element_count; ++offset) {
      const std::size_t destination = next_destination + offset;
      const auto expected = LocateBlockCyclicElement(
          shape, core_layout.process_grid(), core_layout.tile_shape(),
          core_layout.rank_order(), destination / shape[1],
          destination % shape[1]);
      if (expected.logical_rank != chunk.source_logical_rank ||
          expected.local_element_offset !=
              chunk.source_element_offset + offset) {
        throw sam::local::InternalFault(
            "local core gather coordinate coverage is inconsistent");
      }
    }
    next_destination =
        sam::local::CheckedAdd({next_destination, chunk.element_count});
  }
  if (next_destination != total) {
    throw sam::local::InternalFault(
        "local core gather omits destination elements");
  }
}

enum class ScatterView {
  kCoreU,
  kCoreVh,
  kLeftApply,
  kRightApply,
};

struct ScatterSegment {
  ScatterView view;
  std::size_t destination_logical_rank;
  std::size_t source_element_offset;
  std::size_t destination_element_offset;
  std::size_t element_count;
};

template <typename Emit>
void ForEachScatterSegment(
    const ScatterView view, const std::array<std::size_t, 2> shape,
    const std::array<std::size_t, 2> process_grid,
    const std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t> &rank_order,
    const std::size_t maximum_elements,
    Emit emit) {
  std::optional<ScatterSegment> pending;
  for (std::size_t row = 0; row < shape[0]; ++row) {
    for (std::size_t column = 0; column < shape[1]; ++column) {
      const auto destination = LocateBlockCyclicElement(
          shape, process_grid, tile_shape, rank_order, row, column);
      const std::size_t source_offset = sam::local::CheckedAdd(
          {sam::local::CheckedMultiply({row, shape[1]}), column});
      const bool extend = pending.has_value() &&
          pending->view == view &&
          pending->destination_logical_rank ==
              destination.logical_rank &&
          pending->element_count < maximum_elements &&
          pending->source_element_offset + pending->element_count ==
              source_offset &&
          pending->destination_element_offset + pending->element_count ==
              destination.local_element_offset;
      if (extend) {
        ++pending->element_count;
      } else {
        if (pending.has_value()) emit(*pending);
        pending.emplace(ScatterSegment{
            view, destination.logical_rank, source_offset,
            destination.local_element_offset, 1});
      }
    }
  }
  if (pending.has_value()) emit(*pending);
}

sam::local::TruncationDecision RebuildDecision(
    const std::vector<double> &spectrum,
    const std::optional<sam::local::TruncationConfig> &truncation) {
  return truncation.has_value()
             ? sam::local::SelectTruncation(spectrum, *truncation)
             : sam::local::MakeExactRetentionDecision(spectrum);
}

bool SameDecisionBinding(const sam::local::TruncationDecision &decision,
                         const std::uint64_t kind,
                         const std::uint64_t retained_rank,
                         const std::uint64_t renormalization_bits) {
  return static_cast<std::uint64_t>(decision.kind()) == kind &&
         decision.retained_rank() == retained_rank &&
         DoubleBits(static_cast<double>(decision.renormalization_factor())) ==
             renormalization_bits;
}

std::size_t ScatterSegmentCount(
    const ScatterView view, const std::array<std::size_t, 2> shape,
    const std::array<std::size_t, 2> process_grid,
    const std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t> &rank_order,
    const std::size_t maximum_elements) {
  std::size_t count = 0;
  ForEachScatterSegment(view, shape, process_grid, tile_shape, rank_order,
                        maximum_elements,
                        [&count](const ScatterSegment &) { ++count; });
  return count;
}

struct LocalCoreFailure {
  DistributedFailureRecord record = NoDistributedFailure();
  LocalCoreSvdResourceFailureKind resource_kind =
      LocalCoreSvdResourceFailureKind::kResourceRejected;
};

LocalCoreFailure CaptureLocalCoreFailure(const std::exception_ptr &exception,
                                         const std::size_t logical_rank,
                                         const std::uint64_t event_id,
                                         const std::uint64_t phase) {
  LocalCoreFailure failure;
  if (exception == nullptr) return failure;
  try {
    std::rethrow_exception(exception);
  } catch (const std::bad_alloc &) {
    failure.resource_kind = LocalCoreSvdResourceFailureKind::kAllocatorFailure;
    failure.record = BuildDistributedFailure(DistributedFailureCode::kResource,
                                             logical_rank, event_id, phase);
  } catch (const sam::local::ResourceLimit &) {
    failure.record = BuildDistributedFailure(DistributedFailureCode::kResource,
                                             logical_rank, event_id, phase);
  } catch (const sam::local::NumericalFailure &) {
    failure.record = BuildDistributedFailure(DistributedFailureCode::kBackend,
                                             logical_rank, event_id, phase);
  } catch (const sam::local::LocalInputError &) {
    failure.record = BuildDistributedFailure(DistributedFailureCode::kShape,
                                             logical_rank, event_id, phase);
  } catch (const sam::local::InternalFault &) {
    failure.record = BuildDistributedFailure(
        DistributedFailureCode::kProtocolMismatch, logical_rank, event_id,
        phase);
  } catch (...) {
    failure.record = BuildDistributedFailure(
        DistributedFailureCode::kTransportFatal, logical_rank, event_id,
        phase);
  }
  return failure;
}

void ThrowLocalCoreCanonicalFailure(const DistributedFailureRecord &record,
                                    const LocalCoreSvdResourceFailureKind kind) {
  switch (record.code()) {
    case DistributedFailureCode::kResource:
      throw LocalCoreAgreementAccess::MakeResourceFailure(
          kind, record.phase_ordinal());
    case DistributedFailureCode::kBackend:
    case DistributedFailureCode::kNonFinite:
      throw sam::local::NumericalFailure("local core SVD numerical agreement failed");
    case DistributedFailureCode::kShape:
      throw sam::local::LocalInputError("local core SVD input agreement failed");
    case DistributedFailureCode::kProtocolMismatch:
    case DistributedFailureCode::kTransportFatal:
      throw sam::local::InternalFault("local core SVD protocol agreement failed");
    case DistributedFailureCode::kNone:
      return;
  }
  throw sam::local::InternalFault("local core SVD unknown agreement failure");
}

void RequireLocalCoreAgreedSuccess(
    const FixedPartitionExecutionSchedule &schedule,
    CollectiveTransport &transport, const std::uint64_t event_id,
    const std::uint64_t phase, const LocalCoreFailure &local_failure,
    const char *context) {
  const auto agreed = transport.Agree(
      OperationKey(schedule, transport, event_id, phase), local_failure.record);
  if (agreed.ok()) return;
  LocalCoreSvdResourceFailureKind kind =
      LocalCoreSvdResourceFailureKind::kResourceRejected;
  if (agreed.code() == DistributedFailureCode::kResource) {
    const std::uint64_t local_kind =
        !local_failure.record.ok() &&
                local_failure.resource_kind ==
                    LocalCoreSvdResourceFailureKind::kAllocatorFailure
            ? 2U
            : 1U;
    const auto kinds = transport.ExchangeFixedWords(
        OperationKey(schedule, transport, event_id,
                     sam::local::CheckedAdd({phase, 1})),
        FixedMetadataWords{local_kind}, 1);
    const std::size_t expected = transport.logical_size();
    if (kinds.size() != expected ||
        agreed.logical_rank() >= expected ||
        (kinds[agreed.logical_rank()] != 1U &&
         kinds[agreed.logical_rank()] != 2U)) {
      throw sam::local::InternalFault(
          "local core SVD resource agreement classification is invalid");
    }
    kind = kinds[agreed.logical_rank()] == 2U
               ? LocalCoreSvdResourceFailureKind::kAllocatorFailure
               : LocalCoreSvdResourceFailureKind::kResourceRejected;
  }
  static_cast<void>(context);
  ThrowLocalCoreCanonicalFailure(agreed, kind);
}

}  // namespace

LocalCoreSvdMemoryPlan PlanLocalCoreSvdMemory(
    const FixedPartitionExecutionSchedule &schedule,
    const FactorizationLayout &core_layout,
    sam::local::ExactFactorizationBackend &backend) {
  const auto *gather = schedule.local_core_gather();
  if (gather == nullptr || gather->root_logical_rank() >=
                             core_layout.rank_order().size()) {
    throw sam::local::LocalInputError(
        "local core SVD memory plan requires a local gather schedule");
  }
  ValidateGatherCoverage(*gather, core_layout);
  const auto shape = core_layout.global_matrix_shape();
  const auto &left_plan = schedule.left_orthogonalization();
  const auto &right_plan = schedule.right_orthogonalization();
  const std::size_t full_rank = std::min(shape[0], shape[1]);
  const std::size_t left_rows = left_plan.triangular_shape()[0];
  const std::size_t right_columns = right_plan.triangular_shape()[1];
  if (left_rows == 0 || right_columns == 0 || shape[0] % left_rows != 0 ||
      shape[1] % right_columns != 0) {
    throw sam::local::InternalFault(
        "local core SVD memory plan has incompatible folded shapes");
  }
  const std::array<std::size_t, 2> left_apply_shape{
      left_rows, sam::local::CheckedMultiply({shape[0] / left_rows, full_rank})};
  const std::array<std::size_t, 2> right_apply_shape{
      sam::local::CheckedMultiply({shape[1] / right_columns, full_rank}),
      right_columns};
  const std::size_t words_per_rank =
      sam::local::CheckedAdd({kMetadataPrefixWords, full_rank, 1});
  const std::size_t local_metadata_bytes = sam::local::CheckedMultiply(
      {words_per_rank, sizeof(std::uint64_t)});
  const std::size_t exchanged_metadata_bytes = sam::local::CheckedMultiply(
      {core_layout.rank_order().size(), local_metadata_bytes});
  const std::size_t metadata_control_bytes = sam::local::CheckedAdd(
      {local_metadata_bytes, exchanged_metadata_bytes, local_metadata_bytes});
  const std::size_t decoded_spectrum_bytes = sam::local::CheckedMultiply(
      {full_rank, sizeof(double)});
  const std::size_t decision_snapshot_bytes = sam::local::CheckedMultiply(
      {full_rank, sizeof(std::uint64_t)});
  const std::size_t chunk_bytes = sam::local::CheckedMultiply(
      {gather->max_chunk_elements(), sizeof(sam::Complex)});
  const auto method = sam::local::ExactFactorizationMethod::kDirectSvd;
  const std::size_t backend_peak_bytes = backend.PeakWorkspaceBytes(
      method, shape[0], shape[1]);
  std::size_t backend_temporary_bytes = 0;
  bool backend_temporary_known = true;
  try {
    backend_temporary_bytes = backend.TemporaryWorkspaceBytes(
        method, shape[0], shape[1]);
  } catch (const sam::local::ResourceLimit &) {
    // The historical boundary permits an unavailable auxiliary query.  The
    // whole-call peak remains authoritative for execution; retain absence in
    // the fingerprint so it cannot alias a backend that explicitly reports 0.
    backend_temporary_known = false;
  }
  std::vector<LocalCoreSvdRankMemory> rank_memory;
  rank_memory.reserve(core_layout.rank_order().size());
  for (std::size_t rank = 0; rank < core_layout.rank_order().size(); ++rank) {
    const std::size_t local_u = BlockCyclicLocalElementCount(
        {shape[0], full_rank}, core_layout.process_grid(),
        core_layout.tile_shape(), core_layout.rank_order(), rank);
    const std::size_t local_vh = BlockCyclicLocalElementCount(
        {full_rank, shape[1]}, core_layout.process_grid(),
        core_layout.tile_shape(), core_layout.rank_order(), rank);
    const std::size_t local_left = BlockCyclicLocalElementCount(
        left_apply_shape, left_plan.process_grid(), left_plan.tile_shape(),
        left_plan.rank_order(), rank);
    const std::size_t local_right = BlockCyclicLocalElementCount(
        right_apply_shape, right_plan.process_grid(), right_plan.tile_shape(),
        right_plan.rank_order(), rank);
    const std::size_t rank_local_output = sam::local::CheckedAdd({
        sam::local::CheckedMultiply(
            {sam::local::CheckedAdd({local_u, local_vh, local_left, local_right}),
             sizeof(sam::Complex)}),
        decoded_spectrum_bytes,
        sam::local::CheckedMultiply(
            {core_layout.rank_order().size(), sizeof(std::size_t)}),
        core_layout.process_group_id().size(), decision_snapshot_bytes});
    const bool root = rank == gather->root_logical_rank();
    const std::size_t dense_input = root ? sam::local::CheckedMultiply(
        {gather->total_elements(), sizeof(sam::Complex)}) : 0;
    const std::size_t backend_workspace = root ? backend_peak_bytes : 0;
    const std::size_t full_factor_bytes = root ? sam::local::CheckedAdd({
        sam::local::CheckedMultiply({shape[0], full_rank, sizeof(sam::Complex)}),
        sam::local::CheckedMultiply({full_rank, shape[1], sizeof(sam::Complex)}),
        decoded_spectrum_bytes}) : 0;
    const std::size_t packed_scatter_bytes = root ? sam::local::CheckedAdd({
        sam::local::CheckedMultiply({shape[0], full_rank, sizeof(sam::Complex)}),
        sam::local::CheckedMultiply({full_rank, shape[1], sizeof(sam::Complex)})})
        : 0;
    const std::size_t gather_phase = root
        ? sam::local::CheckedAdd({dense_input, chunk_bytes}) : chunk_bytes;
    const std::size_t metadata_phase = sam::local::CheckedAdd({
        metadata_control_bytes, decoded_spectrum_bytes, decision_snapshot_bytes,
        full_factor_bytes});
    const std::size_t output_phase = sam::local::CheckedAdd({
        rank_local_output, full_factor_bytes, packed_scatter_bytes});
    const std::size_t transient_workspace = std::max(
        {gather_phase, backend_workspace, metadata_phase,
         sam::local::CheckedAdd({full_factor_bytes, packed_scatter_bytes})});
    const std::size_t communication =
        std::max(chunk_bytes, metadata_control_bytes);
    const std::size_t peak = std::max(
        {gather_phase, backend_workspace, metadata_phase, output_phase,
         rank_local_output});
    rank_memory.push_back({dense_input, backend_workspace, rank_local_output,
                           communication, transient_workspace, peak});
  }
  std::uint64_t fingerprint = kFnvOffset;
  HashU64(&fingerprint, schedule.fingerprint());
  HashU64(&fingerprint, core_layout.fingerprint());
  HashU64(&fingerprint, static_cast<std::uint64_t>(method));
  HashSize(&fingerprint, shape[0]);
  HashSize(&fingerprint, shape[1]);
  HashSize(&fingerprint, backend_peak_bytes);
  HashSize(&fingerprint, backend_temporary_known ? 1U : 0U);
  HashSize(&fingerprint, backend_temporary_bytes);
  HashSize(&fingerprint, gather->root_logical_rank());
  HashSize(&fingerprint, gather->max_chunk_elements());
  HashSize(&fingerprint, gather->total_elements());
  HashU64(&fingerprint, gather->completion_event_id());
  HashSize(&fingerprint, gather->chunks().size());
  for (const auto &chunk : gather->chunks()) {
    HashSize(&fingerprint, chunk.source_logical_rank);
    HashSize(&fingerprint, chunk.destination_logical_rank);
    HashSize(&fingerprint, chunk.source_element_offset);
    HashSize(&fingerprint, chunk.destination_element_offset);
    HashSize(&fingerprint, chunk.element_count);
    HashSize(&fingerprint, chunk.ordinal);
  }
  HashString(&fingerprint, core_layout.process_group_id());
  HashSizes(&fingerprint, core_layout.rank_order());
  HashSize(&fingerprint, core_layout.process_grid()[0]);
  HashSize(&fingerprint, core_layout.process_grid()[1]);
  HashSize(&fingerprint, core_layout.tile_shape()[0]);
  HashSize(&fingerprint, core_layout.tile_shape()[1]);
  HashU64(&fingerprint, left_plan.fingerprint());
  HashU64(&fingerprint, right_plan.fingerprint());
  HashSize(&fingerprint, rank_memory.size());
  for (const auto &memory : rank_memory) {
    HashSize(&fingerprint, memory.dense_input_bytes);
    HashSize(&fingerprint, memory.backend_workspace_bytes);
    HashSize(&fingerprint, memory.output_resident_bytes);
    HashSize(&fingerprint, memory.communication_staging_bytes);
    HashSize(&fingerprint, memory.transient_workspace_bytes);
    HashSize(&fingerprint, memory.peak_bytes);
  }
  return LocalCoreSvdMemoryPlan(std::move(rank_memory), fingerprint);
}

LocalRetainedCoreSvdResult::LocalRetainedCoreSvdResult(
    const std::uint64_t source_core_plan_fingerprint,
    const std::uint64_t schedule_fingerprint,
    const std::uint64_t core_layout_fingerprint,
    std::string process_group_id,
    const std::uint64_t left_orthogonalization_plan_fingerprint,
    const std::uint64_t right_orthogonalization_plan_fingerprint,
    const std::uint64_t fingerprint, const std::size_t logical_rank,
    const std::array<std::size_t, 2> global_shape,
    const std::array<std::size_t, 2> process_grid,
    const std::array<std::size_t, 2> tile_shape,
    std::vector<std::size_t> rank_order,
    std::vector<sam::Complex> local_u,
    std::vector<double> singular_values,
    std::vector<sam::Complex> local_vh,
    std::vector<sam::Complex> local_left_apply,
    std::vector<sam::Complex> local_right_apply,
    sam::local::TruncationDecision decision,
    const std::uint64_t local_u_checksum,
    const std::uint64_t local_vh_checksum,
    const std::uint64_t local_left_apply_checksum,
    const std::uint64_t local_right_apply_checksum,
    sam::local::MemoryReservation resident_reservation)
    : resident_reservation_(std::move(resident_reservation)),
      source_core_plan_fingerprint_(source_core_plan_fingerprint),
      schedule_fingerprint_(schedule_fingerprint),
      core_layout_fingerprint_(core_layout_fingerprint),
      process_group_id_(std::move(process_group_id)),
      left_orthogonalization_plan_fingerprint_(
          left_orthogonalization_plan_fingerprint),
      right_orthogonalization_plan_fingerprint_(
          right_orthogonalization_plan_fingerprint),
      fingerprint_(fingerprint),
      logical_rank_(logical_rank),
      global_shape_(global_shape),
      process_grid_(process_grid),
      tile_shape_(tile_shape),
      rank_order_(std::move(rank_order)),
      local_u_(std::move(local_u)),
      singular_values_(std::move(singular_values)),
      local_vh_(std::move(local_vh)),
      local_left_apply_(std::move(local_left_apply)),
      local_right_apply_(std::move(local_right_apply)),
      decision_(std::move(decision)),
      local_u_checksum_(local_u_checksum),
      local_vh_checksum_(local_vh_checksum),
      local_left_apply_checksum_(local_left_apply_checksum),
      local_right_apply_checksum_(local_right_apply_checksum) {}

LocalRetainedCoreSvdResult &LocalRetainedCoreSvdResult::operator=(
    LocalRetainedCoreSvdResult &&other) noexcept {
  if (this == &other) return *this;

  source_core_plan_fingerprint_ = other.source_core_plan_fingerprint_;
  schedule_fingerprint_ = other.schedule_fingerprint_;
  core_layout_fingerprint_ = other.core_layout_fingerprint_;
  process_group_id_ = std::move(other.process_group_id_);
  left_orthogonalization_plan_fingerprint_ =
      other.left_orthogonalization_plan_fingerprint_;
  right_orthogonalization_plan_fingerprint_ =
      other.right_orthogonalization_plan_fingerprint_;
  fingerprint_ = other.fingerprint_;
  logical_rank_ = other.logical_rank_;
  global_shape_ = other.global_shape_;
  process_grid_ = other.process_grid_;
  tile_shape_ = other.tile_shape_;
  rank_order_ = std::move(other.rank_order_);
  local_u_ = std::move(other.local_u_);
  singular_values_ = std::move(other.singular_values_);
  local_vh_ = std::move(other.local_vh_);
  local_left_apply_ = std::move(other.local_left_apply_);
  local_right_apply_ = std::move(other.local_right_apply_);
  decision_ = std::move(other.decision_);
  local_u_checksum_ = other.local_u_checksum_;
  local_vh_checksum_ = other.local_vh_checksum_;
  local_left_apply_checksum_ = other.local_left_apply_checksum_;
  local_right_apply_checksum_ = other.local_right_apply_checksum_;

  // The old lease must cover every old allocation until their move
  // assignments above have released those allocations.
  resident_reservation_ = std::move(other.resident_reservation_);
  return *this;
}

LocalRetainedCoreSvdResult ExecuteLocalCoreSvd(
    const DistributedCoreShard &local_core,
    const FixedPartitionExecutionSchedule &schedule,
    const FactorizationLayout &core_layout,
    const std::optional<sam::local::TruncationConfig> &truncation,
    sam::local::ExactFactorizationBackend &backend,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  try {
    const auto *gather_pointer = schedule.local_core_gather();
    if (gather_pointer == nullptr) {
      throw sam::local::LocalInputError(
          "local core SVD requires a local gather plan");
    }
    const auto &gather = *gather_pointer;
    const auto shape = core_layout.global_matrix_shape();
    const auto &left_plan = schedule.left_orthogonalization();
    const auto &right_plan = schedule.right_orthogonalization();
    const std::size_t left_core_rows = left_plan.triangular_shape()[0];
    const std::size_t right_core_columns = right_plan.triangular_shape()[1];
    const std::size_t left_physical_extent = shape[0] / left_core_rows;
    const std::size_t right_physical_extent = shape[1] / right_core_columns;
    const std::size_t full_rank = std::min(shape[0], shape[1]);
    const bool is_root = transport.logical_rank() == gather.root_logical_rank();
    std::optional<LocalCoreSvdMemoryPlan> memory_plan;
    std::optional<sam::local::MemoryReservation> workspace;
    std::vector<sam::Complex> dense_core;
    const std::size_t gather_agreement_base = sam::local::CheckedMultiply(
        {gather.chunks().size(), 3});
    const auto prepare_failure = [&] {
      std::exception_ptr exception;
      try {
        ValidateStaticBinding(local_core, schedule, core_layout, transport, ledger);
        ValidateGatherCoverage(gather, core_layout);
        memory_plan.emplace(PlanLocalCoreSvdMemory(schedule, core_layout, backend));
        const auto &memory = memory_plan->rank_memory().at(
            transport.logical_rank());
        workspace.emplace(ledger->ReserveWorkspace(
            memory.transient_workspace_bytes));
        if (is_root) dense_core.resize(gather.total_elements());
      } catch (...) {
        exception = std::current_exception();
      }
      return CaptureLocalCoreFailure(
          exception, transport.logical_rank(), gather.completion_event_id(),
          static_cast<std::uint64_t>(gather_agreement_base));
    }();
    RequireLocalCoreAgreedSuccess(
        schedule, transport, gather.completion_event_id(),
        static_cast<std::uint64_t>(gather_agreement_base), prepare_failure,
        "local core SVD pre-gather agreement failed");

    for (const auto &chunk : gather.chunks()) {
      const std::uint64_t agreement_phase = static_cast<std::uint64_t>(
          sam::local::CheckedAdd({gather.chunks().size(),
                                  sam::local::CheckedMultiply({2, chunk.ordinal})}));
      std::exception_ptr exception;
      try {
        const TransferIdentity identity{
            chunk.source_logical_rank, chunk.destination_logical_rank,
            chunk.ordinal, chunk.source_element_offset, chunk.element_count};
        std::optional<OutboundTransferFrameView> outbound;
        if (transport.logical_rank() == chunk.source_logical_rank) {
          const sam::Complex *payload =
              local_core.local_payload().data() + chunk.source_element_offset;
          outbound.emplace(OutboundTransferFrameView{
              identity, payload,
              BitwiseComplexDigest(payload, chunk.element_count)});
        }
        std::uint64_t sender_digest = 0;
        std::optional<InboundTransferFrameView> inbound;
        if (is_root) {
          inbound.emplace(InboundTransferFrameView{
              identity, dense_core.data() + chunk.destination_element_offset,
              &sender_digest});
        }
        transport.Exchange(
            OperationKey(schedule, transport, gather.completion_event_id(),
                         chunk.ordinal),
            outbound, inbound);
        if (is_root && sender_digest != BitwiseComplexDigest(
                                          dense_core.data() +
                                              chunk.destination_element_offset,
                                          chunk.element_count)) {
          throw sam::local::InternalFault(
              "local core gather sender digest mismatch");
        }
      } catch (...) {
        exception = std::current_exception();
      }
      RequireLocalCoreAgreedSuccess(
          schedule, transport, gather.completion_event_id(), agreement_phase,
          CaptureLocalCoreFailure(exception, transport.logical_rank(),
                                  gather.completion_event_id(), agreement_phase),
          "local core SVD gather agreement failed");
    }

    const auto max_scatter_segments = sam::local::CheckedAdd({
        ScatterSegmentCount(ScatterView::kCoreU, {shape[0], full_rank},
                            core_layout.process_grid(), core_layout.tile_shape(),
                            core_layout.rank_order(), gather.max_chunk_elements()),
        ScatterSegmentCount(ScatterView::kCoreVh, {full_rank, shape[1]},
                            core_layout.process_grid(), core_layout.tile_shape(),
                            core_layout.rank_order(), gather.max_chunk_elements()),
        ScatterSegmentCount(ScatterView::kLeftApply,
                            {left_core_rows, left_physical_extent * full_rank},
                            left_plan.process_grid(), left_plan.tile_shape(),
                            left_plan.rank_order(), gather.max_chunk_elements()),
        ScatterSegmentCount(ScatterView::kRightApply,
                            {right_physical_extent * full_rank, right_core_columns},
                            right_plan.process_grid(), right_plan.tile_shape(),
                            right_plan.rank_order(), gather.max_chunk_elements())});
    const std::uint64_t post_lapack_phase = static_cast<std::uint64_t>(
        sam::local::CheckedAdd({max_scatter_segments, 1}));
    std::optional<sam::local::ExactSvdResult> full;
    std::exception_ptr post_lapack_exception;
    try {
      if (is_root) {
        const sam::local::DenseMatrix core(
            shape[0], shape[1], std::move(dense_core));
        full.emplace(sam::local::ExecuteExactFactorization(
            core, sam::local::ExactFactorizationMethod::kDirectSvd, backend));
      }
    } catch (...) {
      post_lapack_exception = std::current_exception();
    }
    RequireLocalCoreAgreedSuccess(
        schedule, transport, schedule.events().core_svd, post_lapack_phase,
        CaptureLocalCoreFailure(post_lapack_exception, transport.logical_rank(),
                                schedule.events().core_svd, post_lapack_phase),
        "local core SVD post-LAPACK agreement failed");

    const std::size_t words_per_rank =
        sam::local::CheckedAdd({kMetadataPrefixWords, full_rank, 1});
    const std::uint64_t metadata_prepare_phase = static_cast<std::uint64_t>(
        sam::local::CheckedAdd({max_scatter_segments, 2}));
    const std::uint64_t metadata_decode_phase = static_cast<std::uint64_t>(
        sam::local::CheckedAdd({max_scatter_segments, 3}));
    std::optional<sam::local::TruncationDecision> decision;
    {
      FixedMetadataWords local_words;
      std::exception_ptr metadata_prepare_exception;
      try {
        local_words.assign(words_per_rank, 0);
        if (is_root) {
          const auto metadata_decision =
              RebuildDecision(full->singular_values(), truncation);
          local_words[0] = kMetadataMagic;
          local_words[1] = kMetadataVersion;
          local_words[2] = schedule.fingerprint();
          local_words[3] = core_layout.fingerprint();
          local_words[4] = local_core.plan_fingerprint();
          local_words[5] = gather.root_logical_rank();
          local_words[6] = full_rank;
          local_words[7] = static_cast<std::uint64_t>(metadata_decision.kind());
          local_words[8] = metadata_decision.retained_rank();
          local_words[9] = truncation.has_value() ? (truncation->fixed_rank ? 2U : 1U) : 0U;
          local_words[10] = truncation.has_value() ? truncation->dmax : 0U;
          local_words[11] =
              truncation.has_value() ? DoubleBits(truncation->trunc_tol) : 0U;
          local_words[12] = DoubleBits(static_cast<double>(
              metadata_decision.renormalization_factor()));
          local_words[13] = full_rank;
          for (std::size_t index = 0; index < full_rank; ++index) {
            local_words[kMetadataPrefixWords + index] =
                DoubleBits(full->singular_values()[index]);
          }
          local_words.back() = MetadataDigest(local_words, words_per_rank - 1);
        }
      } catch (...) {
        metadata_prepare_exception = std::current_exception();
      }
      RequireLocalCoreAgreedSuccess(
          schedule, transport, schedule.events().core_svd, metadata_prepare_phase,
          CaptureLocalCoreFailure(metadata_prepare_exception,
                                  transport.logical_rank(),
                                  schedule.events().core_svd,
                                  metadata_prepare_phase),
          "local core SVD metadata preparation agreement failed");

      std::exception_ptr metadata_decode_exception;
      try {
        const auto exchanged = transport.ExchangeFixedWords(
            OperationKey(schedule, transport, schedule.events().core_svd, 0),
            local_words, words_per_rank);
        if (exchanged.size() != sam::local::CheckedMultiply(
                                    {transport.logical_size(), words_per_rank})) {
          throw sam::local::InternalFault(
              "local core SVD metadata collective has the wrong size");
        }
        for (std::size_t rank = 0; rank < transport.logical_size(); ++rank) {
          if (rank == gather.root_logical_rank()) continue;
          const auto begin = exchanged.begin() + rank * words_per_rank;
          if (std::find_if(begin, begin + words_per_rank,
                           [](const std::uint64_t word) { return word != 0; }) !=
              begin + words_per_rank) {
            throw sam::local::InternalFault(
                "local core SVD metadata has multiple publishers");
          }
        }
        const auto root_begin =
            exchanged.begin() + gather.root_logical_rank() * words_per_rank;
        FixedMetadataWords canonical(root_begin, root_begin + words_per_rank);
        if (canonical.back() != MetadataDigest(canonical, words_per_rank - 1)) {
          throw sam::local::InternalFault(
              "local core SVD metadata digest mismatch");
        }
        if (canonical[0] != kMetadataMagic ||
            canonical[1] != kMetadataVersion ||
            canonical[2] != schedule.fingerprint() ||
            canonical[3] != core_layout.fingerprint() ||
            canonical[4] != local_core.plan_fingerprint() ||
            canonical[5] != gather.root_logical_rank() ||
            canonical[6] != full_rank || canonical[9] !=
                (truncation.has_value() ? (truncation->fixed_rank ? 2U : 1U) : 0U) ||
            canonical[10] != (truncation.has_value() ? truncation->dmax : 0U) ||
            canonical[11] != (truncation.has_value()
                                  ? DoubleBits(truncation->trunc_tol)
                                  : 0U) ||
            canonical[13] != full_rank) {
          throw sam::local::LocalInputError(
              "local core SVD metadata binding is inconsistent");
        }
        std::vector<double> source_spectrum;
        source_spectrum.reserve(full_rank);
        for (std::size_t index = 0; index < full_rank; ++index) {
          source_spectrum.push_back(
              DoubleFromBits(canonical[kMetadataPrefixWords + index]));
        }
        decision.emplace(RebuildDecision(source_spectrum, truncation));
        if (!SameDecisionBinding(*decision, canonical[7], canonical[8],
                                 canonical[12])) {
          throw sam::local::InternalFault(
              "local core SVD decision metadata is inconsistent");
        }
      } catch (...) {
        metadata_decode_exception = std::current_exception();
      }
      RequireLocalCoreAgreedSuccess(
          schedule, transport, schedule.events().core_svd, metadata_decode_phase,
          CaptureLocalCoreFailure(metadata_decode_exception,
                                  transport.logical_rank(),
                                  schedule.events().core_svd,
                                  metadata_decode_phase),
          "local core SVD metadata decode agreement failed");
    }

    const std::size_t retained_rank = decision->retained_rank();
    const auto left_apply_shape = std::array<std::size_t, 2>{
        left_core_rows,
        sam::local::CheckedMultiply({left_physical_extent, retained_rank})};
    const auto right_apply_shape = std::array<std::size_t, 2>{
        sam::local::CheckedMultiply({right_physical_extent, retained_rank}),
        right_core_columns};
    const std::size_t local_u_elements = BlockCyclicLocalElementCount(
        {shape[0], retained_rank}, core_layout.process_grid(),
        core_layout.tile_shape(), core_layout.rank_order(),
        transport.logical_rank());
    const std::size_t local_vh_elements = BlockCyclicLocalElementCount(
        {retained_rank, shape[1]}, core_layout.process_grid(),
        core_layout.tile_shape(), core_layout.rank_order(),
        transport.logical_rank());
    const std::size_t local_left_apply_elements = BlockCyclicLocalElementCount(
        left_apply_shape, left_plan.process_grid(), left_plan.tile_shape(),
        left_plan.rank_order(), transport.logical_rank());
    const std::size_t local_right_apply_elements = BlockCyclicLocalElementCount(
        right_apply_shape, right_plan.process_grid(), right_plan.tile_shape(),
        right_plan.rank_order(), transport.logical_rank());
    std::optional<sam::local::MemoryReservation> resident;
    std::vector<sam::Complex> local_u;
    std::vector<sam::Complex> local_vh;
    std::vector<sam::Complex> local_left_apply;
    std::vector<sam::Complex> local_right_apply;
    std::vector<double> retained_spectrum;
    std::vector<sam::Complex> dense_u;
    std::vector<sam::Complex> dense_vh;
    const std::uint64_t pre_scatter_phase = static_cast<std::uint64_t>(
        sam::local::CheckedAdd({max_scatter_segments, 4}));
    std::exception_ptr output_prepare_exception;
    try {
      const auto &memory = memory_plan->rank_memory().at(
          transport.logical_rank());
      resident.emplace(ledger->ReserveResident(memory.output_resident_bytes));
      local_u.resize(local_u_elements);
      local_vh.resize(local_vh_elements);
      local_left_apply.resize(local_left_apply_elements);
      local_right_apply.resize(local_right_apply_elements);
      retained_spectrum.reserve(retained_rank);
      const long double scale =
          decision->kind() ==
                  sam::local::RetentionDecisionKind::kTruncatedNormalized
              ? decision->renormalization_factor()
              : 1.0L;
      for (std::size_t index = 0; index < retained_rank; ++index) {
        const double value = static_cast<double>(
            static_cast<long double>(decision->source_spectrum_bits().size() ==
                                             full_rank
                                         ? DoubleFromBits(
                                               decision->source_spectrum_bits()[index])
                                         : 0.0) *
            scale);
        if (!std::isfinite(value) || value < 0.0) {
          throw sam::local::NumericalFailure(
              "local retained singular value is invalid");
        }
        retained_spectrum.push_back(value);
      }
      if (is_root) {
        dense_u.reserve(sam::local::CheckedMultiply({shape[0], retained_rank}));
        for (std::size_t row = 0; row < shape[0]; ++row) {
          for (std::size_t column = 0; column < retained_rank; ++column) {
            dense_u.push_back(full->u()(row, column));
          }
        }
        dense_vh.reserve(sam::local::CheckedMultiply({retained_rank, shape[1]}));
        for (std::size_t row = 0; row < retained_rank; ++row) {
          for (std::size_t column = 0; column < shape[1]; ++column) {
            dense_vh.push_back(full->vh()(row, column));
          }
        }
      }
    } catch (...) {
      output_prepare_exception = std::current_exception();
    }
    RequireLocalCoreAgreedSuccess(
        schedule, transport, schedule.events().core_svd, pre_scatter_phase,
        CaptureLocalCoreFailure(output_prepare_exception, transport.logical_rank(),
                                schedule.events().core_svd, pre_scatter_phase),
        "local core SVD pre-scatter agreement failed");

    auto destination_for = [&](const ScatterView view)
        -> std::vector<sam::Complex> & {
      switch (view) {
        case ScatterView::kCoreU:
          return local_u;
        case ScatterView::kCoreVh:
          return local_vh;
        case ScatterView::kLeftApply:
          return local_left_apply;
        case ScatterView::kRightApply:
          return local_right_apply;
      }
      throw sam::local::InternalFault("unknown local factor scatter view");
    };
    std::uint64_t phase = 0;
    const auto exchange_segment = [&](const ScatterSegment &segment) {
      ++phase;
      std::exception_ptr scatter_exception;
      try {
        const TransferIdentity identity{
            gather.root_logical_rank(), segment.destination_logical_rank,
            static_cast<std::size_t>(phase), segment.source_element_offset,
            segment.element_count};
        std::optional<OutboundTransferFrameView> outbound;
        if (is_root) {
          const bool uses_u = segment.view == ScatterView::kCoreU ||
                              segment.view == ScatterView::kLeftApply;
          const auto &source = uses_u ? dense_u : dense_vh;
          const sam::Complex *payload =
              source.data() + segment.source_element_offset;
          outbound.emplace(OutboundTransferFrameView{
              identity, payload,
              BitwiseComplexDigest(payload, segment.element_count)});
        }
        std::uint64_t sender_digest = 0;
        std::optional<InboundTransferFrameView> inbound;
        if (transport.logical_rank() == segment.destination_logical_rank) {
          auto &destination = destination_for(segment.view);
          inbound.emplace(InboundTransferFrameView{
              identity,
              destination.data() + segment.destination_element_offset,
              &sender_digest});
        }
        transport.Exchange(
            OperationKey(schedule, transport, schedule.events().core_svd, phase),
            outbound, inbound);
        if (inbound.has_value()) {
          const auto &destination = destination_for(segment.view);
          if (sender_digest != BitwiseComplexDigest(
                                   destination.data() +
                                       segment.destination_element_offset,
                                   segment.element_count)) {
            throw sam::local::InternalFault(
                "local core factor scatter sender digest mismatch");
          }
        }
      } catch (...) {
        scatter_exception = std::current_exception();
      }
      const std::uint64_t agreement_phase = static_cast<std::uint64_t>(
          sam::local::CheckedAdd({max_scatter_segments, 6,
                                  sam::local::CheckedMultiply({2, phase})}));
      RequireLocalCoreAgreedSuccess(
          schedule, transport, schedule.events().core_svd, agreement_phase,
          CaptureLocalCoreFailure(scatter_exception, transport.logical_rank(),
                                  schedule.events().core_svd, agreement_phase),
          "local core factor scatter agreement failed");
    };
    ForEachScatterSegment(
        ScatterView::kCoreU, {shape[0], retained_rank},
        core_layout.process_grid(), core_layout.tile_shape(),
        core_layout.rank_order(), gather.max_chunk_elements(), exchange_segment);
    ForEachScatterSegment(
        ScatterView::kCoreVh, {retained_rank, shape[1]},
        core_layout.process_grid(), core_layout.tile_shape(),
        core_layout.rank_order(), gather.max_chunk_elements(), exchange_segment);
    ForEachScatterSegment(
        ScatterView::kLeftApply, left_apply_shape, left_plan.process_grid(),
        left_plan.tile_shape(), left_plan.rank_order(),
        gather.max_chunk_elements(), exchange_segment);
    ForEachScatterSegment(
        ScatterView::kRightApply, right_apply_shape,
        right_plan.process_grid(), right_plan.tile_shape(),
        right_plan.rank_order(), gather.max_chunk_elements(), exchange_segment);

    std::optional<LocalRetainedCoreSvdResult> result;
    const std::uint64_t terminal_phase = static_cast<std::uint64_t>(
        sam::local::CheckedAdd({max_scatter_segments, 7,
                                sam::local::CheckedMultiply({2, max_scatter_segments})}));
    std::exception_ptr terminal_exception;
    try {
      full.reset();
      std::vector<sam::Complex>().swap(dense_u);
      std::vector<sam::Complex>().swap(dense_vh);
      workspace.reset();
      const std::uint64_t u_checksum = ComputeComplex128Checksum(local_u);
      const std::uint64_t vh_checksum = ComputeComplex128Checksum(local_vh);
      const std::uint64_t left_apply_checksum =
          ComputeComplex128Checksum(local_left_apply);
      const std::uint64_t right_apply_checksum =
          ComputeComplex128Checksum(local_right_apply);
      std::uint64_t fingerprint = kFnvOffset;
      HashU64(&fingerprint, local_core.plan_fingerprint());
      HashU64(&fingerprint, schedule.fingerprint());
      HashU64(&fingerprint, core_layout.fingerprint());
      HashString(&fingerprint, core_layout.process_group_id());
      HashU64(&fingerprint, left_plan.fingerprint());
      HashU64(&fingerprint, right_plan.fingerprint());
      HashSize(&fingerprint, transport.logical_rank());
      HashSize(&fingerprint, shape[0]);
      HashSize(&fingerprint, shape[1]);
      HashSizes(&fingerprint, core_layout.rank_order());
      HashSize(&fingerprint, retained_rank);
      for (const auto bits : decision->source_spectrum_bits()) {
        HashU64(&fingerprint, bits);
      }
      HashU64(&fingerprint, u_checksum);
      HashU64(&fingerprint, vh_checksum);
      HashU64(&fingerprint, left_apply_checksum);
      HashU64(&fingerprint, right_apply_checksum);
      result = LocalRetainedCoreSvdResult(
          local_core.plan_fingerprint(), schedule.fingerprint(),
          core_layout.fingerprint(), core_layout.process_group_id(),
          left_plan.fingerprint(), right_plan.fingerprint(), fingerprint,
          transport.logical_rank(), shape, core_layout.process_grid(),
          core_layout.tile_shape(), core_layout.rank_order(), std::move(local_u),
          std::move(retained_spectrum), std::move(local_vh),
          std::move(local_left_apply), std::move(local_right_apply),
          std::move(*decision), u_checksum, vh_checksum, left_apply_checksum,
          right_apply_checksum, std::move(*resident));
    } catch (...) {
      terminal_exception = std::current_exception();
    }
    RequireLocalCoreAgreedSuccess(
        schedule, transport, schedule.events().core_svd, terminal_phase,
        CaptureLocalCoreFailure(terminal_exception, transport.logical_rank(),
                                schedule.events().core_svd, terminal_phase),
        "local core SVD terminal result agreement failed");
    static_assert(std::is_nothrow_move_constructible_v<LocalRetainedCoreSvdResult>);
    static_assert(std::is_nothrow_move_assignable_v<LocalRetainedCoreSvdResult>);
    return std::move(*result);
  } catch (const std::bad_alloc &) {
    throw LocalCoreAgreementAccess::MakeResourceFailure(
        LocalCoreSvdResourceFailureKind::kAllocatorFailure, 1);
  }
}

}  // namespace sam::distributed
