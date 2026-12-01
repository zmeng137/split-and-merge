#include "distributed/distributed_within_block_gate_executor.h"
#include "benchmark/compute_probe.h"
#include "platform/worker_cpu_affinity.h"
#include "benchmark/live_probe.h"
#include "benchmark/native_operation_profile.h"

#include "benchmark/performance_profile.h"
#include "distributed/collective_transport.h"
#include "distributed/collective_transcript.h"
#include "distributed/distributed_layer_wave_transaction.h"
#include "distributed/distributed_tensor_ownership_index.h"
#include "distributed/within_block_gate_geometry.h"
#include "distributed/gate_route_packing.h"
#include "local/batched_matrix4_kernel.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace sam::distributed {
namespace {

#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
thread_local std::size_t staging_zero_elements_for_test = 0;
#endif

constexpr std::size_t kMaximumWithinBlockTranscriptWindow = 4;
// Compatibility-only offline estimate; native execution rechecks actual cost.
constexpr std::size_t kLegacyTranscriptRequestBytesPerFrame = 1024;
constexpr std::size_t kTranscriptWavePanelControlBytes = 512;

std::size_t PanelTranscriptWindow(std::size_t route_count) noexcept {
  return std::max(
      std::size_t{1},
      std::min(kMaximumWithinBlockTranscriptWindow, route_count));
}

std::size_t MaximumPreparedPanelWindow(
    const std::vector<DistributedWithinBlockPanel> &panels,
    const std::vector<std::size_t> &task_ordinals,
    const std::vector<bool> &task_is_fully_local) {
  std::size_t width = 0;
  for (const auto &panel : panels) {
    const auto found = std::find(task_ordinals.begin(), task_ordinals.end(),
                                 panel.task_ordinal());
    const auto index = static_cast<std::size_t>(found - task_ordinals.begin());
    if (index >= task_is_fully_local.size()) {
      throw sam::local::LocalInputError("within-block panel task is stale");
    }
    if (!task_is_fully_local[index]) {
      width = std::max(width, PanelTranscriptWindow(panel.route_count()));
    }
  }
  return width;
}

std::size_t WorkingSlotCount(
    const DistributedWithinBlockGateOptions &options,
    std::size_t route_count,
    std::size_t fully_local_spectator_task_count) noexcept {
  const auto routed_slots = route_count == 0 ? 0 : options.panel_slot_count;
  const auto local_slots = std::min(
      fully_local_spectator_task_count, options.fully_local_workers + 1);
  return std::max(routed_slots, local_slots);
}

void HashByte(std::uint64_t *hash, std::uint8_t byte) noexcept {
  *hash ^= byte;
  *hash *= UINT64_C(1099511628211);
}

void HashWord(std::uint64_t *hash, std::uint64_t word) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    HashByte(hash, static_cast<std::uint8_t>(word >> shift));
  }
}

std::size_t InputBasisCount(const DistributedPlannedTask &task) {
  switch (task.kind()) {
    case DistributedLayerTaskKind::kWithinBlockOneSite:
      return 2;
    case DistributedLayerTaskKind::kWithinBlockTwoSite:
      return 4;
    case DistributedLayerTaskKind::kCrossBlockTwoSite:
      break;
  }
  throw sam::local::LocalInputError(
      "within-block wave cannot contain a cross-block task");
}

const LogicalTensorShard &BlockShapeShard(
    const DistributedBlockMps &state, std::size_t block_id) {
  const auto found = std::find_if(
      state.manifest().begin(), state.manifest().end(),
      [&](const auto &shard) { return shard.block_id() == block_id; });
  if (found == state.manifest().end()) {
    throw sam::local::LocalInputError(
        "within-block task names an unknown block");
  }
  return *found;
}

std::size_t TaskBlockId(const DistributedPlannedTask &task) {
  if (const auto *one =
          std::get_if<sam::local::AuthenticatedLocalOneSiteTask>(
              &task.authenticated_task())) {
    return one->block_id();
  }
  if (const auto *two =
          std::get_if<sam::local::AuthenticatedLocalTwoSiteTask>(
              &task.authenticated_task())) {
    return two->block_id();
  }
  throw sam::local::LocalInputError(
      "within-block task has the wrong authenticated type");
}

std::array<std::size_t, 3> CoordinateFromLocalOffset(
    const TensorIndexRange &range, std::size_t local_offset) {
  if (local_offset >= range.element_count() || range.extent().size() != 3) {
    throw sam::local::InternalFault(
        "within-block panel output offset is invalid");
  }
  std::array<std::size_t, 3> coordinate{};
  for (std::size_t reverse = 3; reverse != 0; --reverse) {
    const std::size_t axis = reverse - 1;
    coordinate[axis] =
        range.begin()[axis] + local_offset % range.extent()[axis];
    local_offset /= range.extent()[axis];
  }
  return coordinate;
}

std::size_t SourcePhysical(const DistributedPlannedTask &task,
                           std::size_t output_physical,
                           std::size_t input_basis) {
  if (const auto *one =
          std::get_if<sam::local::AuthenticatedLocalOneSiteTask>(
              &task.authenticated_task())) {
    const auto local = one->endpoint().local_position();
    const auto mask = std::size_t{1} << local;
    return (output_physical & ~mask) | (input_basis << local);
  }
  const auto *two =
      std::get_if<sam::local::AuthenticatedLocalTwoSiteTask>(
          &task.authenticated_task());
  if (two == nullptr) {
    throw sam::local::InternalFault(
        "within-block task source basis is invalid");
  }
  const auto first = two->first_endpoint().local_position();
  const auto second = two->second_endpoint().local_position();
  const auto first_mask = std::size_t{1} << first;
  const auto second_mask = std::size_t{1} << second;
  return (output_physical & ~first_mask & ~second_mask) |
         (((input_basis >> 1) & 1U) << first) |
         ((input_basis & 1U) << second);
}

sam::Complex GateElement(const DistributedPlannedTask &task,
                         std::size_t input_basis,
                         std::size_t output_physical) {
  if (const auto *one =
          std::get_if<sam::local::AuthenticatedLocalOneSiteTask>(
              &task.authenticated_task())) {
    const auto output =
        (output_physical >> one->endpoint().local_position()) & 1U;
    return one->matrix()[input_basis * 2 + output];
  }
  const auto *two =
      std::get_if<sam::local::AuthenticatedLocalTwoSiteTask>(
          &task.authenticated_task());
  if (two == nullptr) {
    throw sam::local::InternalFault(
        "within-block task gate basis is invalid");
  }
  const auto output_first =
      (output_physical >> two->first_endpoint().local_position()) & 1U;
  const auto output_second =
      (output_physical >> two->second_endpoint().local_position()) & 1U;
  return two->matrix()[input_basis * 4 +
                       2 * output_first + output_second];
}

const LocalTensorShard &FindLocalShard(const DistributedBlockMps &state,
                                       std::size_t shard_id) {
  const auto found = std::find_if(
      state.local_shards().begin(), state.local_shards().end(),
      [&](const auto &shard) { return shard.logical().shard_id() == shard_id; });
  if (found == state.local_shards().end()) {
    throw sam::local::InternalFault(
        "within-block source shard is not locally owned");
  }
  return *found;
}

struct LocalCandidate {
  std::size_t manifest_ordinal;
  std::size_t shard_id;
  std::vector<sam::Complex> payload;
  sam::local::MemoryReservation reservation;
  std::uint64_t checksum = 0;
  bool validated = false;
};

sam::benchmark::NativeOperationMetadata WithinBlockApplyMetadata(
    const DistributedBlockMps &state, const DistributedLayerPlan &layer,
    const DistributedPlannedTask &task, const char *kind,
    const char *detail) {
  sam::benchmark::NativeOperationMetadata metadata;
  metadata.frontend_boundaries = true;
  metadata.kind = kind;
  metadata.layer = layer.layer_ordinal();
  metadata.ordinal = task.occurrence_ordinal();
  metadata.block = TaskBlockId(task);
  metadata.source_block = metadata.block;
  metadata.selection_reason = detail;
  metadata.physical_sites =
      &state.partition_identity()->ordered_blocks()
           .at(task.touched_block_indices().front()).physical_site_ids;
  return metadata;
}

bool HasLocalApplyCandidate(const DistributedBlockMps &state,
                           const DistributedPlannedTask &task,
                           const std::vector<LocalCandidate> &candidates) {
  const auto block_id = TaskBlockId(task);
  // Only existing candidate identities are inspected; no payload is read.
  return std::any_of(candidates.begin(), candidates.end(),
                     [&](const auto &candidate) {
    return state.manifest()[candidate.manifest_ordinal].block_id() == block_id &&
           !candidate.payload.empty();
  });
}

#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
bool DiagnosticEnabled(
    const DistributedWithinBlockGateTestHooks *hooks) noexcept {
  return hooks != nullptr && hooks->record_diagnostic != nullptr;
}

void RecordDiagnostic(
    const DistributedWithinBlockGateTestHooks *hooks,
    const DistributedWithinBlockDiagnosticPhase phase,
    const std::size_t task_ordinal, const std::size_t calls,
    const std::size_t elements, const std::uint64_t begin,
    const std::uint64_t end) noexcept {
  if (hooks == nullptr || hooks->record_diagnostic == nullptr) return;
  hooks->record_diagnostic(
      hooks->context,
      {phase, task_ordinal, calls, elements, begin, end});
}

struct PendingArithmeticDiagnostics final {
  struct Entry final {
    DistributedWithinBlockDiagnosticPhase phase =
        DistributedWithinBlockDiagnosticPhase::kCount;
    std::size_t task_ordinal = 0;
    std::size_t call_count = 0;
    std::size_t element_count = 0;
    std::uint64_t begin_nanoseconds = 0;
    std::uint64_t end_nanoseconds = 0;
  };

  explicit PendingArithmeticDiagnostics(const std::size_t capacity)
      : entries(capacity) {}

  void Add(const DistributedWithinBlockDiagnosticPhase phase,
           const std::size_t task_ordinal, const std::size_t call_count,
           const std::size_t element_count, const std::uint64_t begin,
           const std::uint64_t end) {
    if (size == entries.size()) {
      throw sam::local::InternalFault(
          "within-block diagnostic event capacity is too small");
    }
    entries[size++] =
        {phase, task_ordinal, call_count, element_count, begin, end};
  }

  void RequireComplete() const {
    if (size != entries.size()) {
      throw sam::local::InternalFault(
          "within-block diagnostic event capacity is too large");
    }
  }

  void Flush(const DistributedWithinBlockGateTestHooks *hooks) const noexcept {
    for (std::size_t index = 0; index < size; ++index) {
      const auto &entry = entries[index];
      RecordDiagnostic(hooks, entry.phase, entry.task_ordinal,
                       entry.call_count, entry.element_count,
                       entry.begin_nanoseconds, entry.end_nanoseconds);
    }
  }

  std::vector<Entry> entries;
  std::size_t size = 0;
};

std::size_t CanonicalTaskOrdinalForBlock(
    const DistributedLayerPlan &layer,
    const std::vector<std::size_t> &task_ordinals,
    const std::size_t block_id) {
  for (const auto task_ordinal : task_ordinals) {
    if (TaskBlockId(layer.TaskInCanonicalOrder(task_ordinal)) == block_id) {
      return task_ordinal;
    }
  }
  throw sam::local::InternalFault(
      "within-block diagnostic block has no canonical task");
}

std::size_t LocalTaskElementCount(const DistributedBlockMps &state,
                                  const DistributedPlannedTask &task) {
  std::size_t elements = 0;
  const auto block_id = TaskBlockId(task);
  for (const auto &shard : state.manifest()) {
    if (shard.owner_rank() == state.logical_rank() &&
        shard.block_id() == block_id) {
      elements = sam::local::CheckedAdd(
          {elements, shard.logical_range().element_count()});
    }
  }
  return elements;
}
#endif

LocalCandidate &FindCandidate(std::vector<LocalCandidate> *candidates,
                              std::size_t manifest_ordinal) {
  const auto found = std::find_if(
      candidates->begin(), candidates->end(), [&](const auto &candidate) {
        return candidate.manifest_ordinal == manifest_ordinal;
      });
  if (found == candidates->end()) {
    throw sam::local::InternalFault(
        "within-block destination candidate is missing");
  }
  return *found;
}

DistributedFailureCode FailureCodeForCurrentException() noexcept {
  try {
    throw;
  } catch (const sam::local::NumericalFailure &) {
    return DistributedFailureCode::kNonFinite;
  } catch (const sam::local::ResourceLimit &) {
    return DistributedFailureCode::kResource;
  } catch (const std::bad_alloc &) {
    return DistributedFailureCode::kResource;
  } catch (...) {
    return DistributedFailureCode::kProtocolMismatch;
  }
}

[[noreturn]] void ThrowFailure(const DistributedFailureRecord &failure) {
  switch (failure.code()) {
    case DistributedFailureCode::kResource:
      throw sam::local::ResourceLimit(
          "within-block distributed gate resource failure");
    case DistributedFailureCode::kNonFinite:
    case DistributedFailureCode::kBackend:
      throw sam::local::NumericalFailure(
          "within-block distributed gate numerical failure");
    case DistributedFailureCode::kNone:
      throw sam::local::InternalFault(
          "attempted to throw successful within-block agreement");
    default:
      throw sam::local::InternalFault(
          "within-block distributed gate protocol failure");
  }
}

void RequireAgreedSuccess(const DistributedFailureRecord &local,
                          const DistributedFailureRecord &agreed) {
  if (agreed.ok()) {
    if (!local.ok()) {
      throw sam::local::InternalFault(
          "within-block agreement accepted a local failure");
    }
    return;
  }
  ThrowFailure(agreed);
}

void RetainFirstFailure(DistributedFailureRecord *sticky,
                        const DistributedFailureRecord &candidate) {
  if (sticky == nullptr) {
    throw sam::local::InternalFault(
        "within-block sticky failure destination is missing");
  }
  if (sticky->ok() && !candidate.ok()) *sticky = candidate;
}

CollectiveOperationKey PhaseKey(
    const CollectiveTransport &transport,
    const DistributedWithinBlockGateExecutionPlan &plan,
    std::size_t phase) {
  return BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(), plan.fingerprint(),
       plan.event_id(), phase, plan.source_generation()});
}

std::uint64_t SourceRouteFingerprint(
    const DistributedWithinBlockSourceRoute &route) noexcept {
  std::uint64_t fingerprint = UINT64_C(14695981039346656037);
  HashWord(&fingerprint, UINT64_C(0x53414d5752475431));
  HashWord(&fingerprint, route.panel_ordinal);
  HashWord(&fingerprint, route.source_logical_rank);
  HashWord(&fingerprint, route.destination_logical_rank);
  HashWord(&fingerprint, route.source_shard_ordinal);
  HashWord(&fingerprint, route.source_local_offset);
  HashWord(&fingerprint, route.staging_offset);
  HashWord(&fingerprint, route.element_count);
  HashWord(&fingerprint, route.source_checksum);
  HashWord(&fingerprint, route.destination_checksum);
  return fingerprint;
}

std::size_t LogicalShardDynamicBytes(const LogicalTensorShard &shard) {
  return sam::local::CheckedAdd(
      {sam::local::CheckedMultiply(
           {shard.global_shape().extents().size(), sizeof(std::size_t)}),
       sam::local::CheckedMultiply(
           {shard.logical_range().begin().size(), sizeof(std::size_t)}),
       sam::local::CheckedMultiply(
           {shard.logical_range().extent().size(), sizeof(std::size_t)}),
       shard.process_group_id().size()});
}

std::size_t ManifestStorageBytes(
    const std::vector<LogicalTensorShard> &manifest) {
  std::size_t bytes = sam::local::CheckedMultiply(
      {manifest.size(), sizeof(LogicalTensorShard)});
  for (const auto &shard : manifest) {
    bytes = sam::local::CheckedAdd(
        {bytes, LogicalShardDynamicBytes(shard)});
  }
  return bytes;
}

std::size_t PartitionStorageBytes(const DistributedBlockMps &state) {
  const auto &partition = *state.partition_identity();
  std::size_t bytes = sam::local::CheckedAdd(
      {sizeof(DistributedPartitionIdentity),
       partition.source_circuit_fingerprint().size(),
       sam::local::CheckedMultiply(
           {partition.ordered_blocks().size(),
            sizeof(DistributedPartitionBlockInput)})});
  for (const auto &block : partition.ordered_blocks()) {
    bytes = sam::local::CheckedAdd(
        {bytes,
         sam::local::CheckedMultiply(
             {block.physical_site_ids.size(), sizeof(std::size_t)})});
  }
  return bytes;
}

std::size_t SharedOwnerControlBytes() noexcept {
  // MemoryLedger accounts logical algorithm storage rather than allocator
  // headers.  One shared-owner allowance represents the separately owned
  // reference-count control for an immutable allocation.
  return sizeof(std::shared_ptr<const void>);
}

std::size_t ReplacementStorageControlBytes(
    std::size_t replacement_count) {
  const auto per_replacement = sam::local::CheckedAdd(
      {sizeof(std::vector<sam::Complex>),
       sizeof(sam::local::MemoryReservation), SharedOwnerControlBytes()});
  return sam::local::CheckedMultiply(
      {replacement_count, per_replacement});
}

std::size_t PlanControlBytes(const DistributedBlockMps &state,
                             std::size_t task_count,
                             std::size_t panel_count,
                             std::size_t route_count) {
  const auto block_count = state.partition_identity()->ordered_blocks().size();
  const auto ownership_bytes = sam::local::CheckedAdd(
      {sizeof(DistributedTensorOwnershipIndex),
       ManifestStorageBytes(state.manifest()),
       sam::local::CheckedMultiply({block_count, sizeof(std::size_t)}),
       sam::local::CheckedMultiply(
           {block_count, sizeof(std::vector<std::size_t>)}),
       sam::local::CheckedMultiply(
           {state.manifest().size(), sizeof(std::size_t)}),
       SharedOwnerControlBytes()});
  // vector<bool> rounds to storage words; one word per flag is a portable
  // conservative bound even for a one-task wave.
  const auto task_flag_bytes = sam::local::CheckedMultiply(
      {task_count, sizeof(std::size_t)});
  return sam::local::CheckedAdd(
      {sizeof(DistributedWithinBlockGateExecutionPlan), ownership_bytes,
       sam::local::CheckedMultiply(
           {task_count, std::size_t{2}, sizeof(std::size_t)}),
       task_flag_bytes,
       sam::local::CheckedMultiply(
           {panel_count, sizeof(DistributedWithinBlockPanel)}),
       sam::local::CheckedMultiply(
           {route_count, sizeof(DistributedWithinBlockSourceRoute)}),
       sam::local::CheckedMultiply(
           {state.world_size(), sizeof(DistributedWithinBlockRankMemory)})});
}

std::size_t TransactionControlBytes(
    const DistributedBlockMps &state,
    const std::vector<std::size_t> &replaced_block_ids,
    std::size_t logical_rank, std::size_t replacement_count) {
  std::size_t local_shard_bytes = 0;
  std::size_t maximum_shard_bytes = 0;
  std::size_t local_shard_count = 0;
  for (const auto &shard : state.manifest()) {
    const auto shard_bytes = sam::local::CheckedAdd(
        {sizeof(LogicalTensorShard), LogicalShardDynamicBytes(shard)});
    maximum_shard_bytes = std::max(maximum_shard_bytes, shard_bytes);
    if (shard.owner_rank() == logical_rank) {
      local_shard_bytes = sam::local::CheckedAdd(
          {local_shard_bytes, shard_bytes});
      ++local_shard_count;
    }
  }
  return sam::local::CheckedAdd(
      {sizeof(DistributedLayerWaveTransaction),
       state.source_circuit_fingerprint().size(),
       state.process_group_id().size(),
       ManifestStorageBytes(state.manifest()), maximum_shard_bytes,
       sam::local::CheckedMultiply(
           {local_shard_count, sizeof(LocalTensorShard)}),
       local_shard_bytes,
       ReplacementStorageControlBytes(replacement_count),
       PartitionStorageBytes(state),
       sam::local::CheckedMultiply(
           {state.bonds().size(), sizeof(DistributedSchmidtBond)}),
       sam::local::CheckedMultiply(
           {replaced_block_ids.size(), sizeof(std::size_t)}),
       sam::local::CheckedMultiply(
           {replacement_count, sizeof(std::size_t)})});
}

// Planning caches are destroyed before candidate execution starts. Both phases
// retain the immutable plan, but their other workspaces do not coexist.
std::size_t CompleteWaveWorkspace(const DistributedWithinBlockRankMemory& memory) {
  return std::max(memory.planning_workspace_bytes, sam::local::CheckedAdd(
      {memory.staging_workspace_bytes, memory.panel_slot_workspace_bytes,
       memory.safety_workspace_bytes}));
}
std::vector<DistributedWithinBlockRankMemory> BuildRankMemoryAuthority(
    const DistributedBlockMps &state,
    const std::vector<std::size_t> &replaced_block_ids,
    DistributedWithinBlockGateOptions options, std::size_t task_count,
    std::size_t panel_count, std::size_t route_count,
    std::size_t maximum_prepared_window,
    bool has_spectator_major_work,
    std::size_t fully_local_spectator_task_count,
    std::optional<std::size_t> native_window_bytes,
    std::size_t planning_workspace_bytes) {
  const auto world_size = state.world_size();
  const auto working_slot_count = WorkingSlotCount(
      options, route_count, fully_local_spectator_task_count);
  std::vector<std::size_t> source_resident(world_size, 0);
  std::vector<std::size_t> candidate_resident(world_size, 0);
  std::vector<std::size_t> replacement_count(world_size, 0);
  for (const auto &shard : state.manifest()) {
    const auto owner = shard.owner_rank();
    const auto bytes = sam::local::CheckedMultiply(
        {shard.logical_range().element_count(), sizeof(sam::Complex)});
    source_resident[owner] =
        sam::local::CheckedAdd({source_resident[owner], bytes});
    if (std::find(replaced_block_ids.begin(), replaced_block_ids.end(),
                  shard.block_id()) != replaced_block_ids.end()) {
      candidate_resident[owner] =
          sam::local::CheckedAdd({candidate_resident[owner], bytes});
      ++replacement_count[owner];
    }
  }
  std::size_t replicated_bond_bytes = 0;
  for (const auto &bond : state.bonds()) {
    replicated_bond_bytes = sam::local::CheckedAdd(
        {replicated_bond_bytes,
         sam::local::CheckedMultiply(
             {bond.singular_values().size(), sizeof(double)})});
  }

  const auto staging_bytes =
      working_slot_count == 0
          ? 0
          : sam::local::CheckedMultiply(
                {has_spectator_major_work ? std::size_t{3}
                                          : std::size_t{2},
                 options.maximum_panel_elements,
                 sizeof(sam::Complex)});
  const auto panel_slot_workspace_bytes =
      working_slot_count <= 1
          ? 0
          : sam::local::CheckedMultiply(
              {working_slot_count - 1,
                  has_spectator_major_work ? std::size_t{2}
                                           : std::size_t{1},
                 options.maximum_panel_elements, sizeof(sam::Complex)});
  const auto local_words_bytes = sam::local::CheckedMultiply(
      {state.manifest().size(), std::size_t{2}, sizeof(std::uint64_t)});
  const auto gathered_words_bytes = sam::local::CheckedMultiply(
      {world_size, local_words_bytes});
  const auto checksum_bytes = sam::local::CheckedMultiply(
      {state.manifest().size(), sizeof(std::uint64_t)});
  const auto worker_bytes = sam::local::CheckedAdd(
      {sam::local::CheckedMultiply(
           {options.fully_local_workers, sizeof(std::thread)}),
       sam::local::CheckedMultiply(
           {options.fully_local_workers, sizeof(std::exception_ptr)}),
       sam::local::CheckedMultiply(
           {options.panel_compute_workers, sizeof(std::thread)}),
       sam::local::CheckedMultiply(
           {options.panel_compute_workers, sizeof(std::exception_ptr)})});
  const auto plan_control_bytes =
      PlanControlBytes(state, task_count, panel_count, route_count);
  const auto transcript_batch_dynamic_bytes = FixedTranscriptBatchDynamicStorageBytes(world_size);
  const auto transcript_workspace_bytes =
      route_count == 0
          ? 0
          : sam::local::CheckedAdd(
                {FixedTranscriptWaveAggregateStorageBytes(world_size, panel_count),
                 sam::local::CheckedMultiply(
                     {panel_count,
                      sam::local::CheckedAdd(
                          {kTranscriptWavePanelControlBytes,
                           transcript_batch_dynamic_bytes})}),
                 sam::local::CheckedMultiply(
                     {route_count, sizeof(std::size_t)}),
                 sam::local::CheckedMultiply(
                     {route_count, sizeof(std::uint64_t)}),
                 sam::local::CheckedMultiply(
                     {route_count, sizeof(std::uint8_t)})});
  const auto request_workspace_bytes = native_window_bytes.value_or(
      sam::local::CheckedMultiply(
          {maximum_prepared_window, kLegacyTranscriptRequestBytesPerFrame}));

  std::vector<DistributedWithinBlockRankMemory> result;
  result.reserve(world_size);
  for (std::size_t rank = 0; rank < world_size; ++rank) {
    source_resident[rank] = sam::local::CheckedAdd(
        {source_resident[rank], replicated_bond_bytes});
    const auto execution_control_bytes = sam::local::CheckedAdd(
        {sam::local::CheckedMultiply(
             {replacement_count[rank], sizeof(LocalCandidate)}),
         sam::local::CheckedMultiply(
             {replacement_count[rank],
              sizeof(DistributedLayerWaveReplacementInput) +
                  2 * sizeof(std::uint64_t) + sizeof(void *)}),
         route_count == 0 ? 0 : GateRoutePackingScratchBytes(),
         worker_bytes, local_words_bytes, gathered_words_bytes,
         checksum_bytes});
    const auto transaction_control_bytes = TransactionControlBytes(
        state, replaced_block_ids, rank, replacement_count[rank]);
    DistributedWithinBlockRankMemory memory{};
    memory.source_resident_bytes = source_resident[rank];
    memory.candidate_resident_bytes = candidate_resident[rank];
    memory.staging_workspace_bytes = staging_bytes;
    memory.plan_control_bytes = plan_control_bytes;
    memory.execution_control_bytes = execution_control_bytes;
    memory.transaction_control_bytes = transaction_control_bytes;
    memory.transcript_workspace_bytes = transcript_workspace_bytes;
    memory.request_workspace_bytes = request_workspace_bytes;
    memory.panel_slot_workspace_bytes = panel_slot_workspace_bytes;
    memory.safety_workspace_bytes = sam::local::CheckedAdd(
        {memory.plan_control_bytes, memory.execution_control_bytes,
         memory.transaction_control_bytes,
         memory.transcript_workspace_bytes, memory.request_workspace_bytes});
    memory.planning_workspace_bytes = sam::local::CheckedAdd(
        {plan_control_bytes, planning_workspace_bytes});
    memory.complete_resident_bytes = sam::local::CheckedAdd(
        {memory.source_resident_bytes, memory.candidate_resident_bytes});
    memory.complete_workspace_bytes = CompleteWaveWorkspace(memory);

    result.push_back(memory);
  }
  return result;
}

struct PreparedWithinBlockGate final {
  std::size_t basis_count;
  std::size_t first_output_bit;
  std::size_t second_output_bit;
  const sam::Complex *input_major_matrix;
};

PreparedWithinBlockGate PrepareWithinBlockGate(
    const DistributedPlannedTask &task) {
  if (const auto *one =
          std::get_if<sam::local::AuthenticatedLocalOneSiteTask>(
              &task.authenticated_task())) {
    return {2, one->endpoint().local_position(), 0, one->matrix().data()};
  }
  if (const auto *two =
          std::get_if<sam::local::AuthenticatedLocalTwoSiteTask>(
              &task.authenticated_task())) {
    return {4, two->first_endpoint().local_position(),
            two->second_endpoint().local_position(), two->matrix().data()};
  }
  throw sam::local::LocalInputError(
      "within-block panel cannot prepare a cross-block task");
}

std::size_t PreparedOutputBasis(const PreparedWithinBlockGate &gate,
                                const std::size_t physical) noexcept {
  const auto first = (physical >> gate.first_output_bit) & 1U;
  if (gate.basis_count == 2) return first;
  return 2 * first + ((physical >> gate.second_output_bit) & 1U);
}

bool CoordinateIsInRange(const TensorIndexRange &range,
                         const std::array<std::size_t, 3> &coordinate) {
  if (range.begin().size() != 3 || range.extent().size() != 3) return false;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    if (coordinate[axis] < range.begin()[axis] ||
        coordinate[axis] - range.begin()[axis] >= range.extent()[axis]) {
      return false;
    }
  }
  return true;
}

std::size_t LocalOffsetFromCoordinate(
    const TensorIndexRange &range,
    const std::array<std::size_t, 3> &coordinate) {
  if (!CoordinateIsInRange(range, coordinate)) {
    throw sam::local::InternalFault(
        "within-block group coordinate is outside destination shard");
  }
  return ((coordinate[0] - range.begin()[0]) * range.extent()[1] +
          coordinate[1] - range.begin()[1]) *
             range.extent()[2] +
         coordinate[2] - range.begin()[2];
}

// Immutable task/traversal geometry. Group expansion is shared by all bases.
struct PreparedSpectatorCoordinates final {
  std::size_t right_extent;
  std::size_t groups_per_left;
  std::size_t group_count;
  std::array<std::size_t, 4> gate_masks;
  std::array<std::size_t, std::numeric_limits<std::size_t>::digits> spectator_masks{};
  std::size_t spectator_bits = 0;

  std::array<std::array<std::size_t, 3>, 4> Coordinates(std::size_t group) const {
    if (group >= group_count) {
      throw sam::local::InternalFault("within-block spectator group ordinal is invalid");
    }
    const auto within_left = group % groups_per_left;
    const auto spectator = within_left / right_extent;
    std::size_t physical = 0;
    for (std::size_t bit = 0; bit < spectator_bits; ++bit)
      if ((spectator >> bit) & 1U) physical |= spectator_masks[bit];
    std::array<std::array<std::size_t, 3>, 4> result;
    for (std::size_t basis = 0; basis < 4; ++basis)
      result[basis] = {group / groups_per_left, physical | gate_masks[basis],
                       within_left % right_extent};
    return result;
  }
};

PreparedSpectatorCoordinates PrepareSpectatorCoordinates(
    const PreparedWithinBlockGate &gate, const TensorShape &shape) {
  if (gate.basis_count != 4 || shape.rank() != 3) {
    throw sam::local::InternalFault(
        "within-block spectator group identity is invalid");
  }
  const auto &extent = shape.extents();
  const auto physical_extent = extent[1];
  if (physical_extent < 4 ||
      (physical_extent & (physical_extent - 1)) != 0 ||
      gate.first_output_bit == gate.second_output_bit ||
      gate.first_output_bit >= std::numeric_limits<std::size_t>::digits ||
      gate.second_output_bit >= std::numeric_limits<std::size_t>::digits ||
      (std::size_t{1} << gate.first_output_bit) >= physical_extent ||
      (std::size_t{1} << gate.second_output_bit) >= physical_extent) {
    throw sam::local::InternalFault(
        "within-block spectator group physical shape is invalid");
  }
  const auto spectator_extent = physical_extent / 4;
  const auto groups_per_left =
      sam::local::CheckedMultiply({spectator_extent, extent[2]});
  const auto first_mask = std::size_t{1} << gate.first_output_bit;
  const auto second_mask = std::size_t{1} << gate.second_output_bit;
  PreparedSpectatorCoordinates prepared{extent[2], groups_per_left,
      sam::local::CheckedMultiply({extent[0], groups_per_left}),
      {0, second_mask, first_mask, first_mask | second_mask}, {}, 0};
  for (std::size_t physical_bit = 0;
       (std::size_t{1} << physical_bit) < physical_extent;
       ++physical_bit) {
    if (physical_bit != gate.first_output_bit &&
        physical_bit != gate.second_output_bit)
      prepared.spectator_masks[prepared.spectator_bits++] = std::size_t{1} << physical_bit;
  }
  return prepared;
}

// Shared layouts bind (compute shard, anchor basis) in the otherwise unused
// output offset word. The planner checks overflow and hashes the full binding.
std::size_t SharedAnchorBasis(const DistributedWithinBlockPanel &panel) noexcept {
  return panel.output_local_offset() % 4;
}
std::size_t SharedComputeShard(const DistributedWithinBlockPanel &panel) noexcept {
  return panel.output_local_offset() / 4;
}

template <typename Visitor>
std::size_t VisitActiveSpectatorGroups(
    const DistributedWithinBlockPanel &panel,
    const DistributedPlannedTask &task,
    const LogicalTensorShard &destination, Visitor &&visitor,
    sam::benchmark::ComputeProbeSampleBatch *samples = nullptr) {
  std::size_t active = 0;
  const auto prepare_begin = samples == nullptr ? 0 :
      samples->Begin(sam::benchmark::ComputeProbeRegion::kPackingCoordinates);
  const auto prepared = PrepareSpectatorCoordinates(
      PrepareWithinBlockGate(task), destination.global_shape());
  if (samples != nullptr) samples->End(
      sam::benchmark::ComputeProbeRegion::kPackingCoordinates, prepare_begin);
  const auto end = sam::local::CheckedAdd(
      {panel.first_group_ordinal(), panel.group_span_count()});
  for (std::size_t group = panel.first_group_ordinal(); group < end; ++group) {
    const auto coordinate_begin = samples == nullptr ? 0 :
        samples->Begin(sam::benchmark::ComputeProbeRegion::kPackingCoordinates);
    const auto coordinates = prepared.Coordinates(group);
    if (samples != nullptr) samples->End(
        sam::benchmark::ComputeProbeRegion::kPackingCoordinates, coordinate_begin);
    bool touches_destination = false;
    for (std::size_t output = 0; output < 4; ++output) {
      touches_destination =
          touches_destination ||
          CoordinateIsInRange(
              destination.logical_range(),
              coordinates[output]);
    }
    if (panel.layout() == DistributedWithinBlockPanelLayout::kSharedSpectatorGather)
      touches_destination = CoordinateIsInRange(destination.logical_range(), coordinates[SharedAnchorBasis(panel)]);
    if (!touches_destination) continue;
    visitor(coordinates, active++);
  }
  if (active != panel.active_group_count()) {
    throw sam::local::InternalFault(
        "within-block spectator panel active count is stale");
  }
  return active;
}

void ApplyPreparedWithinBlockPanel(
    const PreparedWithinBlockGate &gate,
    const TensorIndexRange &destination_range,
    const std::size_t output_local_offset,
    const std::size_t output_element_count,
    const std::vector<sam::Complex> &staging,
    std::vector<sam::Complex> *candidate
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
    ,
    const std::size_t task_ordinal,
    PendingArithmeticDiagnostics *diagnostics
#endif
    ) {
  if (candidate == nullptr || destination_range.extent().size() != 3 ||
      destination_range.begin().size() != 3 ||
      output_local_offset > destination_range.element_count() ||
      output_element_count >
          destination_range.element_count() - output_local_offset ||
      output_local_offset > candidate->size() ||
      output_element_count > candidate->size() - output_local_offset ||
      output_element_count >
          std::numeric_limits<std::size_t>::max() / gate.basis_count ||
      staging.size() < output_element_count * gate.basis_count) {
    throw sam::local::LocalInputError(
        "within-block prepared panel bounds are invalid");
  }
  if (output_element_count == 0) return;

  const auto right_extent = destination_range.extent()[2];
  const auto physical_extent = destination_range.extent()[1];
  std::size_t right_offset = output_local_offset % right_extent;
  std::size_t physical =
      destination_range.begin()[1] +
      (output_local_offset / right_extent) % physical_extent;
  const auto physical_end =
      destination_range.begin()[1] + physical_extent;
  std::size_t completed = 0;
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
  const auto arithmetic_begin = diagnostics == nullptr
                                    ? 0
                                    : sam::benchmark::SteadyClockNanoseconds();
#endif
  while (completed < output_element_count) {
    const auto run = std::min(output_element_count - completed,
                              right_extent - right_offset);
    const auto output_basis = PreparedOutputBasis(gate, physical);
    for (std::size_t within_run = 0; within_run < run; ++within_run) {
      const auto output = completed + within_run;
      const auto *input = staging.data() + output * gate.basis_count;
      sam::Complex value{};
      value += input[0] * gate.input_major_matrix[output_basis];
      value += input[1] *
               gate.input_major_matrix[gate.basis_count + output_basis];
      if (gate.basis_count == 4) {
        value += input[2] * gate.input_major_matrix[8 + output_basis];
        value += input[3] * gate.input_major_matrix[12 + output_basis];
      }
      if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
        throw sam::local::NumericalFailure(
            "within-block panel produced a nonfinite value");
      }
      (*candidate)[output_local_offset + output] = value;
    }
    completed += run;
    right_offset = 0;
    if (++physical == physical_end) {
      physical = destination_range.begin()[1];
    }
  }
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
  if (diagnostics != nullptr && gate.basis_count == 2) {
    diagnostics->Add(
        DistributedWithinBlockDiagnosticPhase::kOneSiteArithmetic,
        task_ordinal, 1, output_element_count, arithmetic_begin,
        sam::benchmark::SteadyClockNanoseconds());
  }
#endif
}

using ContiguousMatrix4Kernel = decltype(&sam::local::ApplyInputMajorMatrix4Contiguous);

void ComputePanel(const DistributedWithinBlockPanel &panel,
                  const DistributedPlannedTask &task,
                  const std::vector<LogicalTensorShard> &manifest,
                  const std::vector<sam::Complex> &staging,
                  std::vector<sam::Complex> *transformed,
                  std::vector<LocalCandidate> *candidates,
                  ContiguousMatrix4Kernel matrix4_kernel
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
                  ,
                  PendingArithmeticDiagnostics *diagnostics
#endif
                  ) {
  auto &candidate =
      FindCandidate(candidates, panel.destination_shard_ordinal());
  const auto &destination = manifest[panel.destination_shard_ordinal()];
  if (panel.layout() == DistributedWithinBlockPanelLayout::kSharedSpectatorScatter) {
    const auto &leader = manifest.at(SharedComputeShard(panel));
    const auto prepared = PrepareSpectatorCoordinates(PrepareWithinBlockGate(task), destination.global_shape());
    std::size_t packed = 0;
    const auto end = sam::local::CheckedAdd({panel.first_group_ordinal(),panel.group_span_count()});
    for (auto group = panel.first_group_ordinal(); group < end; ++group) {
      const auto coordinates = prepared.Coordinates(group);
      if (!CoordinateIsInRange(leader.logical_range(),coordinates[SharedAnchorBasis(panel)])) continue;
      for (const auto &coordinate : coordinates)
        if (CoordinateIsInRange(destination.logical_range(),coordinate))
          candidate.payload[LocalOffsetFromCoordinate(destination.logical_range(),coordinate)] = staging.at(packed++);
    }
    if (packed != panel.output_element_count()) throw sam::local::InternalFault("shared gate scatter count is stale");
    return;
  }
  const auto gate = PrepareWithinBlockGate(task);
  if (gate.basis_count != panel.input_basis_count()) {
    throw sam::local::InternalFault(
        "within-block prepared gate basis is stale");
  }
  if ((panel.layout() == DistributedWithinBlockPanelLayout::kSpectatorMajorGroups ||
       panel.layout() == DistributedWithinBlockPanelLayout::kSharedSpectatorGather)) {
    const auto element_count = sam::local::CheckedMultiply(
        {panel.active_group_count(), std::size_t{4}});
    if (gate.basis_count != 4 || transformed == nullptr ||
        staging.size() < element_count || transformed->size() < element_count) {
      throw sam::local::InternalFault(
          "within-block spectator panel workspace is stale");
    }
    const auto *matrix = std::get_if<sam::local::AuthenticatedLocalTwoSiteTask>(
        &task.authenticated_task());
    if (matrix == nullptr) {
      throw sam::local::InternalFault(
          "within-block spectator panel gate type is stale");
    }
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
    const auto arithmetic_begin = diagnostics == nullptr
                                      ? 0
                                      : sam::benchmark::SteadyClockNanoseconds();
#endif
    matrix4_kernel(
        matrix->matrix(), staging.data(), panel.active_group_count(),
        transformed->data());
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
    if (diagnostics != nullptr) {
      diagnostics->Add(
          DistributedWithinBlockDiagnosticPhase::kMatrix4Arithmetic,
          panel.task_ordinal(), 1, panel.active_group_count(), arithmetic_begin,
          sam::benchmark::SteadyClockNanoseconds());
    }
#endif
    VisitActiveSpectatorGroups(
        panel, task, destination,
        [&](const auto &coordinates, const std::size_t active) {
          for (std::size_t output = 0; output < 4; ++output) {
            const auto &coordinate = coordinates[output];
            if (!CoordinateIsInRange(destination.logical_range(), coordinate)) {
              continue;
            }
            candidate.payload[LocalOffsetFromCoordinate(
                destination.logical_range(), coordinate)] =
                (*transformed)[4 * active + output];
          }
        });
    return;
  }
  ApplyPreparedWithinBlockPanel(
      gate, destination.logical_range(), panel.output_local_offset(),
      panel.output_element_count(), staging, &candidate.payload
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
      ,
      panel.task_ordinal(), diagnostics
#endif
      );
}

void ComputeFullyLocalSpectatorTask(
    const DistributedBlockMps &state,
    const DistributedPlannedTask &task,
    std::vector<sam::Complex> *staging,
    std::vector<sam::Complex> *transformed,
    std::vector<LocalCandidate> *candidates,
    ContiguousMatrix4Kernel matrix4_kernel
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
    ,
    const std::size_t task_ordinal,
    PendingArithmeticDiagnostics *diagnostics
#endif
    ) {
  const auto *two =
      std::get_if<sam::local::AuthenticatedLocalTwoSiteTask>(
          &task.authenticated_task());
  if (two == nullptr || staging == nullptr || transformed == nullptr ||
      staging->size() < 4 || transformed->size() < 4) {
    throw sam::local::InternalFault(
        "within-block local spectator task workspace is invalid");
  }
  const auto group_capacity = std::min(staging->size(), transformed->size()) / 4;
  const auto gate = PrepareWithinBlockGate(task);
  const auto first_mask = std::size_t{1} << gate.first_output_bit;
  const auto second_mask = std::size_t{1} << gate.second_output_bit;
  const std::array<std::size_t, 4> gate_masks{
      0, second_mask, first_mask, first_mask | second_mask};
  for (std::size_t shard_ordinal = 0;
       shard_ordinal < state.manifest().size(); ++shard_ordinal) {
    const auto &shard = state.manifest()[shard_ordinal];
    if (shard.block_id() != two->block_id() ||
        shard.owner_rank() != state.logical_rank()) {
      continue;
    }
    auto &candidate = FindCandidate(candidates, shard_ordinal);
    const auto &source = FindLocalShard(state, shard.shard_id());
    const auto &range = shard.logical_range();
    const auto global_physical_extent = shard.global_shape().extents()[1];
    const auto first = two->first_endpoint().local_position();
    const auto second = two->second_endpoint().local_position();
    const auto compress_physical = [&](const std::size_t physical) {
      std::size_t compressed = 0;
      std::size_t compressed_bit = 0;
      for (std::size_t physical_bit = 0;
           (std::size_t{1} << physical_bit) < global_physical_extent;
           ++physical_bit) {
        if (physical_bit == first || physical_bit == second) continue;
        compressed |= ((physical >> physical_bit) & 1U) << compressed_bit++;
      }
      return compressed;
    };
    const auto expand_physical = [&](const std::size_t compressed) {
      std::size_t physical = 0;
      std::size_t compressed_bit = 0;
      for (std::size_t physical_bit = 0;
           (std::size_t{1} << physical_bit) < global_physical_extent;
           ++physical_bit) {
        if (physical_bit == first || physical_bit == second) continue;
        physical |= ((compressed >> compressed_bit++) & 1U) << physical_bit;
      }
      return physical;
    };
    const auto spectator_begin = compress_physical(range.begin()[1]);
    const auto spectator_extent = range.extent()[1] / 4;
    const auto group_count = sam::local::CheckedMultiply(
        {range.extent()[0], spectator_extent, range.extent()[2]});
    const auto group_coordinate = [&](std::size_t group) {
      const auto right = group % range.extent()[2];
      group /= range.extent()[2];
      const auto spectator = group % spectator_extent;
      const auto left = group / spectator_extent;
      return std::array<std::size_t, 3>{
          range.begin()[0] + left,
          expand_physical(spectator_begin + spectator),
          range.begin()[2] + right};
    };
    for (std::size_t group_begin = 0; group_begin < group_count;
         group_begin += group_capacity) {
      const auto batch_count =
          std::min(group_capacity, group_count - group_begin);
      for (std::size_t group = 0; group < batch_count; ++group) {
        const auto base = group_coordinate(group_begin + group);
        for (std::size_t input = 0; input < 4; ++input) {
          auto coordinate = base;
          coordinate[1] = base[1] | gate_masks[input];
          (*staging)[4 * group + input] =
              source.payload()[LocalOffsetFromCoordinate(range, coordinate)];
        }
      }
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
      const auto arithmetic_begin =
          diagnostics == nullptr ? 0
                                 : sam::benchmark::SteadyClockNanoseconds();
#endif
      matrix4_kernel(
          two->matrix(), staging->data(), batch_count, transformed->data());
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
      if (diagnostics != nullptr) {
        diagnostics->Add(
            DistributedWithinBlockDiagnosticPhase::kMatrix4Arithmetic,
            task_ordinal, 1, batch_count, arithmetic_begin,
            sam::benchmark::SteadyClockNanoseconds());
      }
#endif
      for (std::size_t group = 0; group < batch_count; ++group) {
        const auto base = group_coordinate(group_begin + group);
        for (std::size_t output = 0; output < 4; ++output) {
          auto coordinate = base;
          coordinate[1] = base[1] | gate_masks[output];
          candidate.payload[LocalOffsetFromCoordinate(range, coordinate)] =
              (*transformed)[4 * group + output];
        }
      }
    }
  }
}

bool TaskOrbitsStayWithinShards(
    const DistributedBlockMps &state,
    const DistributedPlannedTask &task, std::size_t block_id);

/// Applies a panel whose complete one-site orbits lie inside its source shard.
/// Physical bit zero is the first tensor-axis site. Aligned physical ranges
/// place each input pair one half-period apart in the local row-major payload,
/// including shards with nonzero global left, physical, or right origins.
void ComputeLocalOneSitePanel(
    const TensorIndexRange &range, const std::vector<sam::Complex> &source,
    const sam::Matrix2 &matrix, std::size_t target_bit,
    std::size_t begin, std::size_t count,
    std::vector<sam::Complex> *candidate) {
  const auto half_period = sam::local::CheckedMultiply(
      {std::size_t{1} << target_bit, range.extent()[2]});
  const auto period = sam::local::CheckedMultiply({std::size_t{2}, half_period});
  const auto end = begin + count;
  while (begin < end) {
    const auto within_half = begin % half_period;
    const auto output_bit = (begin / half_period) % 2;
    const auto input_zero = begin - begin % period + within_half;
    const auto segment = std::min(end - begin, half_period - within_half);
    const auto gate_zero = matrix[output_bit];
    const auto gate_one = matrix[2 + output_bit];
    for (std::size_t offset = 0; offset < segment; ++offset) {
      sam::Complex value{};
      value += source[input_zero + offset] * gate_zero;
      value += source[input_zero + half_period + offset] * gate_one;
      if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
        throw sam::local::NumericalFailure(
            "within-block local task produced a nonfinite value");
      }
      (*candidate)[begin + offset] = value;
    }
    begin += segment;
  }
}

void ComputeFullyLocalTask(
    const DistributedBlockMps &state,
    const DistributedPlannedTask &task,
    const DistributedTensorOwnershipIndex &ownership,
    std::size_t task_ordinal,
    const std::vector<DistributedWithinBlockPanel> &panels,
    std::vector<sam::Complex> *staging,
    std::vector<sam::Complex> *transformed,
    std::vector<LocalCandidate> *candidates,
    ContiguousMatrix4Kernel matrix4_kernel
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
    ,
    PendingArithmeticDiagnostics *diagnostics
#endif
    ) {
  if (InputBasisCount(task) == 4 && staging != nullptr &&
      transformed != nullptr &&
      TaskOrbitsStayWithinShards(state, task, TaskBlockId(task))) {
    ComputeFullyLocalSpectatorTask(
        state, task, staging, transformed, candidates, matrix4_kernel
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
        ,
        task_ordinal, diagnostics
#endif
        );
    return;
  }
  const auto *one = std::get_if<sam::local::AuthenticatedLocalOneSiteTask>(
      &task.authenticated_task());
  const bool direct_one_site = one != nullptr &&
      TaskOrbitsStayWithinShards(state, task, one->block_id());
  const auto one_site_matrix = direct_one_site ? one->matrix() : sam::Matrix2{};
  for (const auto &panel : panels) {
    if (panel.task_ordinal() != task_ordinal) continue;
    if (panel.destination_logical_rank() != state.logical_rank()) continue;
    auto &candidate =
        FindCandidate(candidates, panel.destination_shard_ordinal());
    const auto &destination = state.manifest()[panel.destination_shard_ordinal()];
    if (panel.layout() ==
            DistributedWithinBlockPanelLayout::kSpectatorMajorGroups &&
        staging != nullptr && transformed != nullptr) {
      const auto element_count = sam::local::CheckedMultiply(
          {panel.active_group_count(), std::size_t{4}});
      const auto *two = std::get_if<sam::local::AuthenticatedLocalTwoSiteTask>(
          &task.authenticated_task());
      if (two == nullptr || staging->size() < element_count ||
          transformed->size() < element_count) {
        throw sam::local::InternalFault(
            "within-block local spectator workspace is stale");
      }
      // Several disjoint shards can own outputs of the same local gate orbit.
      // Only the shard containing basis zero computes it; this task owns every
      // candidate for its block, so scattering to sibling local shards cannot
      // race another task. Filter into the already admitted panel buffers.
      std::size_t owned_groups = 0;
      VisitActiveSpectatorGroups(
          panel, task, destination,
          [&](const auto &coordinates, const std::size_t) {
            if (!CoordinateIsInRange(destination.logical_range(), coordinates[0]))
              return;
            if (owned_groups >= panel.active_group_count()) {
              throw sam::local::InternalFault(
                  "within-block local spectator count exceeds its panel");
            }
            for (std::size_t input = 0; input < 4; ++input) {
              const auto source = ownership.LocateRankThree(
                  destination.block_id(), coordinates[input]);
              if (source.logical_rank != state.logical_rank()) {
                throw sam::local::InternalFault(
                    "within-block local task source ownership is stale");
              }
              const auto &source_shard = FindLocalShard(
                  state, state.manifest()[source.shard_ordinal].shard_id());
              (*staging)[4 * owned_groups + input] =
                  source_shard.payload()[source.local_offset];
            }
            ++owned_groups;
          });
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
      const auto arithmetic_begin = diagnostics == nullptr
          ? 0 : sam::benchmark::SteadyClockNanoseconds();
#endif
      if (owned_groups != 0)
        matrix4_kernel(two->matrix(), staging->data(), owned_groups,
                       transformed->data());
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
      if (diagnostics != nullptr) {
        // One record per admitted panel, including empty filtered panels;
        // call_count zero explicitly records that no arithmetic ran there.
        diagnostics->Add(
            DistributedWithinBlockDiagnosticPhase::kMatrix4Arithmetic,
            task_ordinal, owned_groups == 0 ? 0 : 1, owned_groups,
            arithmetic_begin, sam::benchmark::SteadyClockNanoseconds());
      }
#endif
      std::size_t scattered_groups = 0;
      VisitActiveSpectatorGroups(
          panel, task, destination,
          [&](const auto &coordinates, const std::size_t) {
            if (!CoordinateIsInRange(destination.logical_range(), coordinates[0]))
              return;
            if (scattered_groups >= owned_groups) {
              throw sam::local::InternalFault(
                  "within-block local spectator scatter count is stale");
            }
            for (std::size_t output = 0; output < 4; ++output) {
              const auto target = ownership.LocateRankThree(
                  destination.block_id(), coordinates[output]);
              if (target.logical_rank != state.logical_rank()) {
                throw sam::local::InternalFault(
                    "within-block local task output ownership is stale");
              }
              const auto value = (*transformed)[4 * scattered_groups + output];
              if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
                throw sam::local::NumericalFailure(
                    "within-block local task produced a nonfinite value");
              }
              FindCandidate(candidates, target.shard_ordinal)
                  .payload[target.local_offset] = value;
            }
            ++scattered_groups;
          });
      if (scattered_groups != owned_groups) {
        throw sam::local::InternalFault(
            "within-block local spectator outputs are incomplete");
      }
      continue;
    }
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
    const auto arithmetic_begin = diagnostics == nullptr
                                      ? 0
                                      : sam::benchmark::SteadyClockNanoseconds();
#endif
    if (direct_one_site) {
      const auto &source = FindLocalShard(state, destination.shard_id());
      ComputeLocalOneSitePanel(
          destination.logical_range(), source.payload(), one_site_matrix,
          one->endpoint().local_position(), panel.output_local_offset(),
          panel.output_element_count(), &candidate.payload);
    } else {
      for (std::size_t output = 0; output < panel.output_element_count();
           ++output) {
        const auto coordinate = CoordinateFromLocalOffset(
            destination.logical_range(), panel.output_local_offset() + output);
        sam::Complex value{};
        for (std::size_t input = 0; input < panel.input_basis_count(); ++input) {
          auto source_coordinate = coordinate;
          source_coordinate[1] = SourcePhysical(task, coordinate[1], input);
          const auto source =
              ownership.LocateRankThree(destination.block_id(), source_coordinate);
          const auto &source_shard =
              FindLocalShard(state, state.manifest()[source.shard_ordinal].shard_id());
          value += source_shard.payload()[source.local_offset] *
                   GateElement(task, input, coordinate[1]);
        }
        if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
          throw sam::local::NumericalFailure(
              "within-block local task produced a nonfinite value");
        }
        candidate.payload[panel.output_local_offset() + output] = value;
      }
    }
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
    if (diagnostics != nullptr &&
        task.kind() == DistributedLayerTaskKind::kWithinBlockOneSite) {
      diagnostics->Add(
          DistributedWithinBlockDiagnosticPhase::kOneSiteArithmetic,
          task_ordinal, 1, panel.output_element_count(), arithmetic_begin,
          sam::benchmark::SteadyClockNanoseconds());
    }
#endif
  }
}

bool TaskOrbitsStayWithinShards(
    const DistributedBlockMps &state,
    const DistributedPlannedTask &task, std::size_t block_id) {
  std::size_t maximum_local_position = 0;
  if (const auto *one =
          std::get_if<sam::local::AuthenticatedLocalOneSiteTask>(
              &task.authenticated_task())) {
    maximum_local_position = one->endpoint().local_position();
  } else if (const auto *two =
                 std::get_if<sam::local::AuthenticatedLocalTwoSiteTask>(
                     &task.authenticated_task())) {
    maximum_local_position =
        std::max(two->first_endpoint().local_position(),
                 two->second_endpoint().local_position());
  } else {
    throw sam::local::InternalFault(
        "within-block locality task type is stale");
  }
  if (maximum_local_position + 1 <
      std::numeric_limits<std::size_t>::digits) {
    const auto period = std::size_t{1} << (maximum_local_position + 1);
    bool found = false;
    bool aligned = true;
    for (const auto &destination : state.manifest()) {
      if (destination.block_id() != block_id) continue;
      found = true;
      aligned = aligned &&
                destination.logical_range().begin()[1] % period == 0 &&
                destination.logical_range().extent()[1] % period == 0;
    }
    return found && aligned;
  }
  return false;
}

#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
std::size_t PanelArithmeticEventCapacity(
    const DistributedWithinBlockPanel &panel,
    const DistributedPlannedTask &task) noexcept {
  return panel.layout() ==
                     DistributedWithinBlockPanelLayout::kSpectatorMajorGroups ||
                 panel.layout() == DistributedWithinBlockPanelLayout::kSharedSpectatorGather ||
                 InputBasisCount(task) == 2
             ? 1
             : 0;
}

std::size_t FullyLocalArithmeticEventCapacity(
    const DistributedBlockMps &state, const DistributedPlannedTask &task,
    const std::size_t task_ordinal,
    const std::vector<DistributedWithinBlockPanel> &panels,
    const std::vector<sam::Complex> *staging,
    const std::vector<sam::Complex> *transformed) {
  if (InputBasisCount(task) == 4 && staging != nullptr &&
      transformed != nullptr &&
      TaskOrbitsStayWithinShards(state, task, TaskBlockId(task))) {
    if (staging->size() < 4 || transformed->size() < 4) {
      throw sam::local::InternalFault(
          "within-block diagnostic spectator workspace is invalid");
    }
    const auto group_capacity =
        std::min(staging->size(), transformed->size()) / 4;
    std::size_t capacity = 0;
    for (const auto &shard : state.manifest()) {
      if (shard.block_id() != TaskBlockId(task) ||
          shard.owner_rank() != state.logical_rank()) {
        continue;
      }
      const auto &range = shard.logical_range();
      const auto group_count = sam::local::CheckedMultiply(
          {range.extent()[0], range.extent()[1] / 4, range.extent()[2]});
      capacity = sam::local::CheckedAdd(
          {capacity, group_count / group_capacity +
                         (group_count % group_capacity != 0 ? 1U : 0U)});
    }
    return capacity;
  }

  std::size_t capacity = 0;
  for (const auto &panel : panels) {
    if (panel.task_ordinal() != task_ordinal ||
        panel.destination_logical_rank() != state.logical_rank()) {
      continue;
    }
    const bool matrix4_kernel =
        panel.layout() ==
            DistributedWithinBlockPanelLayout::kSpectatorMajorGroups &&
        staging != nullptr && transformed != nullptr;
    if (matrix4_kernel ||
        task.kind() == DistributedLayerTaskKind::kWithinBlockOneSite) {
      capacity = sam::local::CheckedAdd({capacity, std::size_t{1}});
    }
  }
  return capacity;
}
#endif

template <typename Visitor>
std::size_t VisitPackedRouteElements(
    const DistributedWithinBlockPanel &panel,
    const DistributedPlannedTask &task,
    const std::vector<LogicalTensorShard> &manifest,
    const DistributedTensorOwnershipIndex & /*ownership*/,
    std::size_t source_shard_ordinal, Visitor &&visitor) {
  sam::benchmark::ComputeProbeSampleBatch samples;
  if (source_shard_ordinal >= manifest.size()) {
    throw sam::local::InternalFault(
        "within-block packed route source shard is invalid");
  }
  const auto &destination = manifest[panel.destination_shard_ordinal()];
  const auto &source_shard = manifest[source_shard_ordinal];
  if (source_shard.block_id() != destination.block_id()) {
    throw sam::local::InternalFault(
        "within-block packed route block is invalid");
  }
  const auto &source_range = source_shard.logical_range();
  const auto prepared = PrepareWithinBlockGate(task);
  const auto &shape = destination.global_shape().extents();
  const GateOrbitGeometry orbit({shape[0], shape[1], shape[2]},
      prepared.first_output_bit, prepared.second_output_bit, prepared.basis_count);
  if (panel.layout() == DistributedWithinBlockPanelLayout::kSharedSpectatorGather ||
      panel.layout() == DistributedWithinBlockPanelLayout::kSharedSpectatorScatter) {
    const bool scatter = panel.layout() == DistributedWithinBlockPanelLayout::kSharedSpectatorScatter;
    const auto &leader_range = scatter ? source_range : destination.logical_range();
    std::size_t active = 0, packed = 0;
    const auto end = sam::local::CheckedAdd({panel.first_group_ordinal(),panel.group_span_count()});
    for (auto group = panel.first_group_ordinal(); group < end; ++group) {
      if (!CoordinateIsInRange(leader_range,orbit.Coordinate(group,SharedAnchorBasis(panel)))) continue;
      for (std::size_t basis = 0; basis < 4; ++basis) {
        const auto coordinate = orbit.Coordinate(group,basis);
        if (!CoordinateIsInRange(scatter ? destination.logical_range() : source_range,coordinate)) continue;
        const DistributedTensorElementOwner source{source_shard.owner_rank(),source_shard_ordinal,
            scatter ? 4*active+basis : LocalOffsetFromCoordinate(source_range,coordinate)};
        visitor(source,scatter ? packed : 4*active+basis,packed);
        ++packed;
      }
      ++active;
    }
    return packed;
  }
  const bool spectator = (panel.layout() == DistributedWithinBlockPanelLayout::kSpectatorMajorGroups ||
         panel.layout() == DistributedWithinBlockPanelLayout::kSharedSpectatorGather);
  return VisitGateRoutePacking(orbit, destination.logical_range(), source_range, spectator,
      spectator ? panel.first_group_ordinal() : panel.output_local_offset(),
      spectator ? panel.group_span_count() : panel.output_element_count(),
      [&](const auto &coordinate, std::size_t staging, std::size_t packed) {
        sam::benchmark::ScopedSampledComputeProbeRegion movement(
            samples, sam::benchmark::ComputeProbeRegion::kPackingMovement);
        const DistributedTensorElementOwner source{
            source_shard.owner_rank(), source_shard_ordinal,
            LocalOffsetFromCoordinate(source_range, coordinate)};
        visitor(source, staging, packed);
      });
}

std::size_t TranscriptPhaseCount(const std::size_t logical_size) noexcept {
  if (logical_size <= 1) return 0;
  return logical_size % 2 == 0 ? logical_size - 1 : logical_size;
}

std::optional<std::size_t> TranscriptPeer(
    const std::size_t logical_size, const std::size_t phase,
    const std::size_t logical_rank) noexcept {
  if (logical_size <= 1 || logical_rank >= logical_size ||
      phase >= TranscriptPhaseCount(logical_size)) {
    return std::nullopt;
  }
  const auto participants =
      logical_size % 2 == 0 ? logical_size : logical_size + 1;
  const auto fixed = participants - 1;
  std::size_t peer = fixed;
  if (logical_rank == phase) {
    peer = fixed;
  } else if (logical_rank == fixed) {
    peer = phase;
  } else {
    const auto ring = participants - 1;
    const auto twice_phase = phase >= ring - phase
                                 ? phase - (ring - phase)
                                 : phase + phase;
    peer = twice_phase >= logical_rank
               ? twice_phase - logical_rank
               : ring - (logical_rank - twice_phase);
  }
  return peer < logical_size ? std::optional<std::size_t>(peer)
                             : std::nullopt;
}

std::uint64_t PanelTranscriptFingerprint(
    const DistributedWithinBlockGateExecutionPlan &plan,
    const DistributedWithinBlockPanel &panel,
    const std::uint64_t tag) noexcept {
  std::uint64_t hash = UINT64_C(1469598103934665603);
  HashWord(&hash, tag);
  HashWord(&hash, plan.fingerprint());
  HashWord(&hash, panel.fingerprint());
  HashWord(&hash, panel.ordinal());
  return hash == 0 ? UINT64_C(1) : hash;
}

class WithinBlockPanelTranscriptProvider final
    : public FixedTranscriptFrameProvider {
 public:
  WithinBlockPanelTranscriptProvider(
      const DistributedWithinBlockGateExecutionPlan &plan,
      const DistributedWithinBlockPanel &panel,
      const CollectiveTranscriptIntentV1 &intent,
      const std::size_t logical_rank, const std::size_t logical_size,
      const std::vector<std::size_t> &route_offsets,
      std::vector<sam::Complex> *transfer,
      std::vector<std::uint64_t> *sender_digests,
      const DistributedPlannedTask *task,
      const std::vector<LogicalTensorShard> *manifest,
      const DistributedTensorOwnershipIndex *ownership,
      std::vector<sam::Complex> *staging,
      std::vector<std::uint8_t> *progressively_unpacked
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
      ,
      const DistributedWithinBlockGateTestHooks *test_hooks) noexcept
#else
      ) noexcept
#endif
      : plan_(plan),
        panel_(panel),
        intent_fingerprint_(intent.fingerprint()),
        logical_rank_(logical_rank),
        logical_size_(logical_size),
        route_offsets_(route_offsets),
        transfer_(transfer),
        sender_digests_(sender_digests),
        task_(task),
        manifest_(manifest),
        ownership_(ownership),
        staging_(staging),
        progressively_unpacked_(progressively_unpacked)
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
        ,
        test_hooks_(test_hooks) {}
#else
        {}
#endif

  std::uint64_t provider_contract_fingerprint() const noexcept override {
    return PanelTranscriptFingerprint(
        plan_, panel_, UINT64_C(0x57425450524f5631));
  }

  std::size_t phase_count() const noexcept override {
    return TranscriptPhaseCount(logical_size_);
  }

  bool valid_for(const CollectiveTranscriptIntentV1 &intent,
                 const std::size_t logical_rank) const noexcept override {
    if (logical_rank != logical_rank_ ||
        intent.fingerprint() != intent_fingerprint_ ||
        intent.process_group_fingerprint() == 0 ||
        intent.logical_size() != logical_size_ ||
        intent.schedule_fingerprint() !=
            PanelTranscriptFingerprint(
                plan_, panel_, UINT64_C(0x5742545343484431)) ||
        intent.provider_contract_fingerprint() !=
            provider_contract_fingerprint() ||
        intent.event_id() != plan_.event_id() ||
        intent.state_generation() != plan_.source_generation() ||
        intent.symmetric_phase_count() != phase_count() ||
        intent.maximum_frame_elements() != plan_.maximum_panel_elements() ||
        intent.maximum_rounds() != panel_.route_count() ||
        transfer_ == nullptr || sender_digests_ == nullptr || task_ == nullptr ||
        manifest_ == nullptr || ownership_ == nullptr || staging_ == nullptr ||
        progressively_unpacked_ == nullptr ||
        route_offsets_.size() != panel_.route_count() ||
        sender_digests_->size() != panel_.route_count() ||
        progressively_unpacked_->size() != panel_.route_count()) {
      return false;
    }
    for (std::size_t relative = 0; relative < panel_.route_count();
         ++relative) {
      const auto &route = plan_.routes()[panel_.first_route_ordinal() + relative];
      if (route_offsets_[relative] > transfer_->size() ||
          route.element_count > transfer_->size() - route_offsets_[relative]) {
        return false;
      }
    }
    return true;
  }

  std::size_t local_phase_repeat_count(
      const std::size_t phase) const noexcept override {
    const auto peer = TranscriptPeer(logical_size_, phase, logical_rank_);
    if (!peer.has_value()) return 0;
    return std::max(RouteCount(*peer, true), RouteCount(*peer, false));
  }

  FixedTranscriptRoundFrameView frame(
      const std::size_t phase, const std::size_t repeat,
      const std::size_t peer_logical_rank) const noexcept override {
    FixedTranscriptRoundFrameView result;
    const auto expected = TranscriptPeer(logical_size_, phase, logical_rank_);
    if (!expected.has_value() || *expected != peer_logical_rank) return result;

    const auto outbound_relative = FindRoute(peer_logical_rank, repeat, true);
    if (outbound_relative.has_value()) {
      const auto route_ordinal =
          panel_.first_route_ordinal() + *outbound_relative;
      const auto &route = plan_.routes()[route_ordinal];
      const auto offset = route_offsets_[*outbound_relative];
      const auto *payload = transfer_->data() + offset;
      result.outbound = OutboundTransferFrameView{
          {route.source_logical_rank, route.destination_logical_rank,
           route_ordinal, 0, route.element_count},
          payload, BitwiseComplexDigest(payload, route.element_count)};
    }

    const auto inbound_relative = FindRoute(peer_logical_rank, repeat, false);
    if (inbound_relative.has_value()) {
      const auto route_ordinal =
          panel_.first_route_ordinal() + *inbound_relative;
      const auto &route = plan_.routes()[route_ordinal];
      const auto offset = route_offsets_[*inbound_relative];
      result.inbound = InboundTransferFrameView{
          {route.source_logical_rank, route.destination_logical_rank,
           route_ordinal, 0, route.element_count},
          transfer_->data() + offset,
          &(*sender_digests_)[*inbound_relative]};
    }
    return result;
  }

  DistributedFailureCode OnInboundFrameComplete(
      const std::size_t phase, const std::size_t repeat,
      const std::size_t peer_logical_rank) const noexcept override {
    const auto expected = TranscriptPeer(logical_size_, phase, logical_rank_);
    const auto relative = FindRoute(peer_logical_rank, repeat, false);
    if (!expected.has_value() || *expected != peer_logical_rank ||
        !relative.has_value() || *relative >= route_offsets_.size()) {
      return DistributedFailureCode::kProtocolMismatch;
    }
    const auto route_ordinal = panel_.first_route_ordinal() + *relative;
    const auto &route = plan_.routes()[route_ordinal];
    const auto offset = route_offsets_[*relative];
    if (route.source_logical_rank == route.destination_logical_rank ||
        route.destination_logical_rank != logical_rank_ ||
        offset > transfer_->size() ||
        route.element_count > transfer_->size() - offset) {
      return DistributedFailureCode::kProtocolMismatch;
    }
    try {
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
      if (test_hooks_ != nullptr &&
          test_hooks_->after_payload_exchange != nullptr) {
        test_hooks_->after_payload_exchange(
            test_hooks_->context, logical_rank_, route.source_logical_rank,
            route.destination_logical_rank, offset, transfer_);
      }
#endif
      if (BitwiseComplexDigest(transfer_->data() + offset,
                               route.element_count) !=
          (*sender_digests_)[*relative]) {
        return DistributedFailureCode::kProtocolMismatch;
      }
      const auto unpacked = VisitPackedRouteElements(
          panel_, *task_, *manifest_, *ownership_,
          route.source_shard_ordinal,
          [&](const auto &, const std::size_t staging_offset,
              const std::size_t packed_offset) {
            (*staging_)[staging_offset] =
                (*transfer_)[offset + packed_offset];
          });
      if (unpacked != route.element_count) {
        return DistributedFailureCode::kProtocolMismatch;
      }
      (*progressively_unpacked_)[*relative] = 1;
      return DistributedFailureCode::kNone;
    } catch (...) {
      return FailureCodeForCurrentException();
    }
  }

 private:
  std::size_t RouteCount(const std::size_t peer,
                         const bool outbound) const noexcept {
    std::size_t count = 0;
    for (std::size_t relative = 0; relative < panel_.route_count();
         ++relative) {
      const auto &route = plan_.routes()[panel_.first_route_ordinal() + relative];
      if ((outbound && route.source_logical_rank == logical_rank_ &&
           route.destination_logical_rank == peer) ||
          (!outbound && route.source_logical_rank == peer &&
           route.destination_logical_rank == logical_rank_)) {
        ++count;
      }
    }
    return count;
  }

  std::optional<std::size_t> FindRoute(
      const std::size_t peer, const std::size_t repeat,
      const bool outbound) const noexcept {
    std::size_t matched = 0;
    for (std::size_t relative = 0; relative < panel_.route_count();
         ++relative) {
      const auto &route = plan_.routes()[panel_.first_route_ordinal() + relative];
      const bool selected =
          outbound
              ? route.source_logical_rank == logical_rank_ &&
                    route.destination_logical_rank == peer
              : route.source_logical_rank == peer &&
                    route.destination_logical_rank == logical_rank_;
      if (selected && matched++ == repeat) return relative;
    }
    return std::nullopt;
  }

  const DistributedWithinBlockGateExecutionPlan &plan_;
  const DistributedWithinBlockPanel &panel_;
  std::uint64_t intent_fingerprint_;
  std::size_t logical_rank_;
  std::size_t logical_size_;
  const std::vector<std::size_t> &route_offsets_;
  std::vector<sam::Complex> *transfer_;
  std::vector<std::uint64_t> *sender_digests_;
  const DistributedPlannedTask *task_;
  const std::vector<LogicalTensorShard> *manifest_;
  const DistributedTensorOwnershipIndex *ownership_;
  std::vector<sam::Complex> *staging_;
  std::vector<std::uint8_t> *progressively_unpacked_;
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
  const DistributedWithinBlockGateTestHooks *test_hooks_;
#endif
};

struct PreparedWithinBlockWavePanel final {
  PreparedWithinBlockWavePanel(
      const std::size_t panel_ordinal_in,
      const std::size_t staging_slot_in,
      CollectiveTranscriptIntentV1 intent_in)
      : panel_ordinal(panel_ordinal_in),
        staging_slot(staging_slot_in),
        intent(std::move(intent_in)) {}

  std::size_t panel_ordinal;
  std::size_t staging_slot;
  CollectiveTranscriptIntentV1 intent;
  std::vector<std::size_t> route_offsets;
  std::vector<std::uint64_t> sender_digests;
  std::vector<std::uint8_t> progressively_unpacked;
  std::unique_ptr<WithinBlockPanelTranscriptProvider> provider;
  std::optional<FixedTranscriptBatchWorkspace> workspace;
};

}  // namespace

#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
std::size_t WithinBlockStagingZeroElementsForTest() noexcept {
  return staging_zero_elements_for_test;
}

void ApplyPreparedWithinBlockPanelForTesting(
    const DistributedPlannedTask &task,
    const TensorIndexRange &destination_range,
    const std::size_t output_local_offset,
    const std::size_t output_element_count,
    const std::vector<sam::Complex> &staging,
    std::vector<sam::Complex> *candidate) {
  ApplyPreparedWithinBlockPanel(
      PrepareWithinBlockGate(task), destination_range, output_local_offset,
      output_element_count, staging, candidate, 0, nullptr);
}
std::array<std::array<std::size_t, 3>, 4> SpectatorCoordinatesForTesting(
    const DistributedPlannedTask &task, const TensorShape &shape,
    const std::size_t group) {
  return PrepareSpectatorCoordinates(PrepareWithinBlockGate(task), shape).Coordinates(group);
}
#endif

DistributedLayerLiveGenerationBinding::
    DistributedLayerLiveGenerationBinding(
        std::uint64_t state_generation, std::uint64_t layer_fingerprint,
        std::uint64_t wave_fingerprint) noexcept
    : state_generation_(state_generation),
      layer_fingerprint_(layer_fingerprint),
      wave_fingerprint_(wave_fingerprint) {}

std::uint64_t DistributedLayerLiveGenerationBinding::state_generation()
    const noexcept {
  return state_generation_;
}

std::uint64_t DistributedLayerLiveGenerationBinding::layer_fingerprint()
    const noexcept {
  return layer_fingerprint_;
}

std::uint64_t DistributedLayerLiveGenerationBinding::wave_fingerprint()
    const noexcept {
  return wave_fingerprint_;
}

DistributedWithinBlockPanel::DistributedWithinBlockPanel(
    std::size_t ordinal, std::size_t task_ordinal,
    std::size_t destination_shard_ordinal,
    std::size_t destination_logical_rank,
    std::size_t output_local_offset, std::size_t output_element_count,
    std::size_t input_basis_count, std::size_t first_route_ordinal,
    std::size_t route_count, DistributedWithinBlockPanelLayout layout,
    std::size_t first_group_ordinal, std::size_t group_span_count,
    std::size_t active_group_count, std::uint64_t fingerprint) noexcept
    : ordinal_(ordinal),
      task_ordinal_(task_ordinal),
      destination_shard_ordinal_(destination_shard_ordinal),
      destination_logical_rank_(destination_logical_rank),
      output_local_offset_(output_local_offset),
      output_element_count_(output_element_count),
      input_basis_count_(input_basis_count),
      first_route_ordinal_(first_route_ordinal),
      route_count_(route_count),
      layout_(layout),
      first_group_ordinal_(first_group_ordinal),
      group_span_count_(group_span_count),
      active_group_count_(active_group_count),
      fingerprint_(fingerprint) {}

std::size_t DistributedWithinBlockPanel::ordinal() const noexcept {
  return ordinal_;
}
std::size_t DistributedWithinBlockPanel::task_ordinal() const noexcept {
  return task_ordinal_;
}
std::size_t
DistributedWithinBlockPanel::destination_shard_ordinal() const noexcept {
  return destination_shard_ordinal_;
}
std::size_t
DistributedWithinBlockPanel::destination_logical_rank() const noexcept {
  return destination_logical_rank_;
}
std::size_t DistributedWithinBlockPanel::output_local_offset() const noexcept {
  return output_local_offset_;
}
std::size_t DistributedWithinBlockPanel::output_element_count() const noexcept {
  return output_element_count_;
}
std::size_t DistributedWithinBlockPanel::input_basis_count() const noexcept {
  return input_basis_count_;
}
std::size_t DistributedWithinBlockPanel::first_route_ordinal() const noexcept {
  return first_route_ordinal_;
}
std::size_t DistributedWithinBlockPanel::route_count() const noexcept {
  return route_count_;
}
DistributedWithinBlockPanelLayout DistributedWithinBlockPanel::layout()
    const noexcept {
  return layout_;
}
std::size_t DistributedWithinBlockPanel::first_group_ordinal() const noexcept {
  return first_group_ordinal_;
}
std::size_t DistributedWithinBlockPanel::group_span_count() const noexcept {
  return group_span_count_;
}
std::size_t DistributedWithinBlockPanel::active_group_count() const noexcept {
  return active_group_count_;
}
std::uint64_t DistributedWithinBlockPanel::fingerprint() const noexcept {
  return fingerprint_;
}

DistributedWithinBlockGateExecutionPlan::
    DistributedWithinBlockGateExecutionPlan(
        std::uint64_t source_generation,
        std::uint64_t partition_fingerprint,
        std::uint64_t layer_fingerprint, std::uint64_t wave_fingerprint,
        std::uint64_t fingerprint, DistributedWithinBlockGateOptions options,
        std::shared_ptr<const DistributedTensorOwnershipIndex> ownership,
        std::vector<std::size_t> task_ordinals,
        std::vector<std::size_t> replaced_block_ids,
        std::vector<bool> task_is_fully_local,
        std::vector<DistributedWithinBlockPanel> panels,
        std::vector<DistributedWithinBlockSourceRoute> routes,
        std::vector<DistributedWithinBlockRankMemory> rank_memory,
        bool certified_native_window)
    : source_generation_(source_generation),
      partition_fingerprint_(partition_fingerprint),
      layer_fingerprint_(layer_fingerprint),
      wave_fingerprint_(wave_fingerprint),
      fingerprint_(fingerprint),
      options_(options),
      ownership_(std::move(ownership)),
      task_ordinals_(std::move(task_ordinals)),
      replaced_block_ids_(std::move(replaced_block_ids)),
      task_is_fully_local_(std::move(task_is_fully_local)),
      panels_(std::move(panels)),
      routes_(std::move(routes)),
      rank_memory_(std::move(rank_memory)),
      certified_native_window_(certified_native_window) {}

std::uint64_t DistributedWithinBlockGateExecutionPlan::source_generation()
    const noexcept { return source_generation_; }
std::uint64_t DistributedWithinBlockGateExecutionPlan::layer_fingerprint()
    const noexcept { return layer_fingerprint_; }
std::uint64_t DistributedWithinBlockGateExecutionPlan::wave_fingerprint()
    const noexcept { return wave_fingerprint_; }
std::uint64_t DistributedWithinBlockGateExecutionPlan::fingerprint()
    const noexcept { return fingerprint_; }
std::uint64_t DistributedWithinBlockGateExecutionPlan::event_id()
    const noexcept { return options_.event_id; }
std::size_t DistributedWithinBlockGateExecutionPlan::maximum_panel_elements()
    const noexcept { return options_.maximum_panel_elements; }
std::size_t DistributedWithinBlockGateExecutionPlan::panel_compute_workers()
    const noexcept { return options_.panel_compute_workers; }
std::size_t DistributedWithinBlockGateExecutionPlan::fully_local_workers()
    const noexcept { return options_.fully_local_workers; }
std::size_t DistributedWithinBlockGateExecutionPlan::panel_slot_count()
    const noexcept { return options_.panel_slot_count; }
std::size_t DistributedWithinBlockGateExecutionPlan::task_count() const noexcept {
  return task_ordinals_.size();
}
std::size_t DistributedWithinBlockGateExecutionPlan::panel_count() const noexcept {
  return panels_.size();
}
const std::vector<std::size_t> &
DistributedWithinBlockGateExecutionPlan::task_ordinals() const noexcept {
  return task_ordinals_;
}
const std::vector<std::size_t> &
DistributedWithinBlockGateExecutionPlan::replaced_block_ids() const noexcept {
  return replaced_block_ids_;
}
const std::vector<DistributedWithinBlockPanel> &
DistributedWithinBlockGateExecutionPlan::panels() const noexcept {
  return panels_;
}
const std::vector<DistributedWithinBlockSourceRoute> &
DistributedWithinBlockGateExecutionPlan::routes() const noexcept {
  return routes_;
}
const std::vector<DistributedWithinBlockRankMemory> &
DistributedWithinBlockGateExecutionPlan::rank_memory() const noexcept {
  return rank_memory_;
}

template <class T>
class GatePlanningSequence final {
 public:
  GatePlanningSequence(bool materialize, std::size_t capacity)
      : materialize_(materialize) { if (materialize) values_.reserve(capacity); }
  void push_back(T value) {
    count_ = sam::local::CheckedAdd({count_, std::size_t{1}});
    if (materialize_) values_.push_back(std::move(value));
    else last_ = std::move(value);
  }
  std::size_t size() const noexcept { return count_; }
  T &back() { return materialize_ ? values_.back() : *last_; }
  auto begin() const { return values_.begin(); }
  auto end() const { return values_.end(); }
  std::vector<T> Release() { return std::move(values_); }
 private:
  bool materialize_;
  std::size_t count_ = 0;
  std::vector<T> values_;
  std::optional<T> last_;
};

// One selection attempt owns its immutable geometry. Budget retries share it;
// no cached reference or payload authority escapes into a later state generation.
class WithinBlockGatePlanner final {
 public:
  DistributedWithinBlockGateExecutionPlan Build(
      const DistributedBlockMps &, const DistributedLayerPlan &,
      const DistributedExecutionWave &, DistributedWithinBlockGateOptions,
      const DistributedLayerLiveGenerationBinding *, const CollectiveTransport *,
      bool materialize = true);
 private:
  struct TaskGeometry {
    std::unique_ptr<WithinBlockGateGeometry> index;
    bool fully_local;
  };
  // Only independent destination panels of the same gate may be permuted.
  // Compare both schedules using the already frozen source routes; no element
  // enumeration or payload allocation belongs in this scheduling pass.
  static void SchedulePanels(std::vector<DistributedWithinBlockPanel> *panels,
      std::vector<DistributedWithinBlockSourceRoute> *routes,
      std::size_t shard_count, std::size_t world_size) {
    if (panels->size() < 2 || routes->empty()) return;
    std::vector<std::size_t> order(panels->size());
    std::vector<std::size_t> first(shard_count);
    std::vector<std::size_t> ready(world_size);
    for (std::size_t begin = 0; begin < panels->size();) {
      std::size_t end = begin + 1;
      while (end < panels->size() &&
             (*panels)[end].task_ordinal() == (*panels)[begin].task_ordinal()) ++end;
      if ((*panels)[begin].layout() == DistributedWithinBlockPanelLayout::kSharedSpectatorGather) {
        // Schedule complete gather/scatter bundles. A fixed 32-bundle window
        // bounds the greedy search, so scheduling cannot become quadratic in
        // tensor size. Reuse the already-admitted order and rank-ready arrays.
        const auto advance = [&](const DistributedWithinBlockPanel &panel) {
          auto finish = ready[panel.destination_logical_rank()];
          bool remote = false;
          for (std::size_t r = 0; r < panel.route_count(); ++r) {
            const auto &route = (*routes)[panel.first_route_ordinal()+r];
            finish = std::max(finish,ready[route.source_logical_rank]);
            remote |= route.source_logical_rank != route.destination_logical_rank;
          }
          if (!remote) return;
          ++finish;
          ready[panel.destination_logical_rank()] = finish;
          for (std::size_t r = 0; r < panel.route_count(); ++r)
            ready[(*routes)[panel.first_route_ordinal()+r].source_logical_rank] = finish;
        };
        std::fill(ready.begin(),ready.end(),0);
        for (auto i = begin; i < end; ++i) advance((*panels)[i]);
        const auto canonical_depth = *std::max_element(ready.begin(),ready.end());
        std::fill(ready.begin(),ready.end(),0);
        std::fill(order.begin()+begin,order.begin()+end,panels->size());
        for (auto window = begin; window < end;) {
          auto window_end = window + 1;
          std::size_t bundles = 1;
          while (window_end < end) {
            if ((*panels)[window_end].layout() == DistributedWithinBlockPanelLayout::kSharedSpectatorGather && ++bundles > 32) break;
            ++window_end;
          }
          auto next = window;
          while (next < window_end) {
            auto selected = window_end;
            auto earliest = std::numeric_limits<std::size_t>::max();
            for (auto i = window; i < window_end; ++i) {
              const auto &panel = (*panels)[i];
              if (order[i] != panels->size() || panel.layout() != DistributedWithinBlockPanelLayout::kSharedSpectatorGather) continue;
              auto available = ready[panel.destination_logical_rank()];
              for (std::size_t r = 0; r < panel.route_count(); ++r)
                available = std::max(available,ready[(*routes)[panel.first_route_ordinal()+r].source_logical_rank]);
              if (available < earliest) {earliest = available; selected = i;}
            }
            if (selected == window_end) throw sam::local::InternalFault("shared gate bundle schedule is incomplete");
            auto stop = selected + 1;
            while (stop < window_end && (*panels)[stop].layout() == DistributedWithinBlockPanelLayout::kSharedSpectatorScatter) ++stop;
            for (auto i = selected; i < stop; ++i) {order[i] = next++; advance((*panels)[i]);}
          }
          window = window_end;
        }
        if (*std::max_element(ready.begin(),ready.end()) < canonical_depth) {
          std::sort(panels->begin()+begin,panels->begin()+end,
              [&](const auto &a,const auto &b) {return order[a.ordinal()] < order[b.ordinal()];});
          for (auto i = begin; i < end; ++i) {
            auto &panel = (*panels)[i];
            if (panel.ordinal_ == i) continue;
            panel.ordinal_ = i;
            HashWord(&panel.fingerprint_,UINT64_C(0x5742534841524431));
            HashWord(&panel.fingerprint_,i);
            for (std::size_t r = 0; r < panel.route_count(); ++r) {
              auto &route = (*routes)[panel.first_route_ordinal()+r];
              route.panel_ordinal = i;
              route.fingerprint = SourceRouteFingerprint(route);
              HashWord(&panel.fingerprint_,route.fingerprint);
            }
          }
        }
        begin = end;
        continue;
      }
      if (end - begin < 2 || (*panels)[begin].input_basis_count() != 4 ||
          (*panels)[begin].route_count() == 0) {
        begin = end;
        continue;
      }
      std::fill(first.begin(), first.end(), panels->size());
      for (std::size_t i = begin; i < end; ++i) {
        order[i] = i;
        const auto shard = (*panels)[i].destination_shard_ordinal();
        first[shard] = std::min(first[shard], i);
      }
      const auto earlier = [&](const auto &a, const auto &b) {
        const auto a_round = a.ordinal() - first[a.destination_shard_ordinal()];
        const auto b_round = b.ordinal() - first[b.destination_shard_ordinal()];
        return a_round != b_round ? a_round < b_round
            : a.destination_shard_ordinal() < b.destination_shard_ordinal();
      };
      std::sort(order.begin() + begin, order.begin() + end,
          [&](auto a, auto b) { return earlier((*panels)[a], (*panels)[b]); });
      const auto depth = [&](bool interleaved) {
        std::fill(ready.begin(), ready.end(), 0);
        std::size_t result = 0;
        for (std::size_t i = begin; i < end; ++i) {
          const auto &panel = (*panels)[interleaved ? order[i] : i];
          auto finish = ready[panel.destination_logical_rank()];
          bool remote = false;
          for (std::size_t relative = 0; relative < panel.route_count(); ++relative) {
            const auto &route = (*routes)[panel.first_route_ordinal() + relative];
            remote = remote || route.source_logical_rank != route.destination_logical_rank;
            finish = std::max(finish, ready[route.source_logical_rank]);
          }
          if (!remote) continue;
          ++finish;
          ready[panel.destination_logical_rank()] = finish;
          for (std::size_t relative = 0; relative < panel.route_count(); ++relative)
            ready[(*routes)[panel.first_route_ordinal() + relative].source_logical_rank] = finish;
          result = std::max(result, finish);
        }
        return result;
      };
      // This graph measure is a deterministic guard, not a latency estimate.
      // Equal/worse interleaving keeps the canonical order and its identities.
      if (depth(true) < depth(false)) {
        std::sort(panels->begin() + begin, panels->begin() + end, earlier);
        for (std::size_t i = begin; i < end; ++i) {
          auto &panel = (*panels)[i];
          if (panel.ordinal_ == i) continue;
          panel.ordinal_ = i;
          HashWord(&panel.fingerprint_, UINT64_C(0x574252524f524431));
          HashWord(&panel.fingerprint_, i);
          for (std::size_t relative = 0; relative < panel.route_count(); ++relative) {
            auto &route = (*routes)[panel.first_route_ordinal() + relative];
            route.panel_ordinal = i;
            route.fingerprint = SourceRouteFingerprint(route);
            HashWord(&panel.fingerprint_, route.fingerprint);
          }
        }
      }
      begin = end;
    }
  }
  std::shared_ptr<const DistributedTensorOwnershipIndex> ownership_;
  std::vector<std::pair<std::size_t, TaskGeometry>> geometry_;
  std::size_t counted_panel_elements_ = 0, counted_panels_ = 0, counted_routes_ = 0;

};

DistributedWithinBlockGateExecutionPlan
WithinBlockGatePlanner::Build(
    const DistributedBlockMps &state, const DistributedLayerPlan &layer,
    const DistributedExecutionWave &wave,
    DistributedWithinBlockGateOptions options,
    const DistributedLayerLiveGenerationBinding *live_binding,
    const CollectiveTransport *transport, bool materialize) {
  const auto expected_generation =
      live_binding == nullptr ? layer.source_generation()
                              : live_binding->state_generation();
  const bool live_binding_is_valid =
      live_binding == nullptr ||
      (live_binding->layer_fingerprint() == layer.fingerprint() &&
       live_binding->wave_fingerprint() == wave.fingerprint() &&
       expected_generation >= layer.source_generation());
  if (!state.formal_bound() ||
      state.source_circuit_fingerprint() != layer.circuit_fingerprint() ||
      !live_binding_is_valid ||
      state.state_generation() != expected_generation ||
      state.partition_identity()->fingerprint() !=
          layer.partition_fingerprint() ||
      options.maximum_panel_elements == 0 ||
      options.panel_compute_workers > 1 ||
      options.fully_local_workers > 1 ||
      (options.panel_slot_count != 1 && options.panel_slot_count != 2) ||
      (options.panel_slot_count == 2 &&
       options.panel_compute_workers == 0) ||
      options.event_id == 0 ||
      wave.task_ordinals().empty()) {
    throw sam::local::LocalInputError(
        "within-block wave planning identity is invalid");
  }
  if (materialize && counted_panel_elements_ != options.maximum_panel_elements)
    (void)Build(state, layer, wave, options, live_binding, transport, false);
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
  DistributedWithinBlockPlannerStatistics planner_statistics;
  planner_statistics.plan_builds = 1;
  planner_statistics.materialized_plans = materialize ? 1 : 0;
#endif
  if (!ownership_) {
    sam::benchmark::ScopedComputeProbeRegion probe(
        sam::benchmark::ComputeProbeRegion::kPlanningOwnership, state.manifest().size());
    // Construct directly: the immutable index deliberately deletes moves.
    // C++17 copy elision avoids a second manifest/index allocation.
    ownership_ = std::shared_ptr<const DistributedTensorOwnershipIndex>(
        new DistributedTensorOwnershipIndex(BuildDistributedTensorOwnershipIndex(
            state.manifest(), state.world_size(), state.state_generation())));
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
    ++planner_statistics.ownership_builds;
#endif
  }
  const auto &ownership = ownership_;
  std::vector<std::size_t> task_ordinals;
  std::vector<std::size_t> replaced_blocks;
  std::vector<bool> task_is_fully_local;
  task_ordinals.reserve(wave.task_ordinals().size());
  replaced_blocks.reserve(wave.task_ordinals().size());
  task_is_fully_local.reserve(wave.task_ordinals().size());
  geometry_.reserve(wave.task_ordinals().size());
  GatePlanningSequence<DistributedWithinBlockPanel> panels(materialize, counted_panels_);
  GatePlanningSequence<DistributedWithinBlockSourceRoute> routes(materialize, counted_routes_);
  bool current_fully_local = false, has_spectator_major_work = false;
  std::size_t maximum_prepared_window = 0;
  const auto emit_panel = [&](DistributedWithinBlockPanel panel) {
    has_spectator_major_work = has_spectator_major_work ||
        (panel.layout() == DistributedWithinBlockPanelLayout::kSpectatorMajorGroups ||
         panel.layout() == DistributedWithinBlockPanelLayout::kSharedSpectatorGather);
    if (!current_fully_local)
      maximum_prepared_window = std::max(maximum_prepared_window,
                                         PanelTranscriptWindow(panel.route_count()));
    panels.push_back(std::move(panel));
  };
  std::uint64_t fingerprint = UINT64_C(14695981039346656037);
  HashWord(&fingerprint, layer.fingerprint());
  HashWord(&fingerprint, wave.fingerprint());
  HashWord(&fingerprint, ownership->fingerprint());
  HashWord(&fingerprint, options.maximum_panel_elements);
  HashWord(&fingerprint, options.panel_compute_workers);
  HashWord(&fingerprint, options.fully_local_workers);
  HashWord(&fingerprint, options.panel_slot_count);
  HashWord(&fingerprint, options.event_id);

  sam::benchmark::ComputeProbeSampleBatch samples;
  sam::benchmark::ScopedComputeProbeRegion indices_probe(
      sam::benchmark::ComputeProbeRegion::kPlanningIndices,
      wave.task_ordinals().size());
  for (const auto task_ordinal : wave.task_ordinals()) {
    const auto &task = layer.TaskInCanonicalOrder(task_ordinal);
    const auto basis_count = InputBasisCount(task);
    if (basis_count > options.maximum_panel_elements ||
        task.touched_block_indices().size() != 1) {
      throw sam::local::LocalInputError(
          "within-block wave task or panel bound is invalid");
    }
    const auto block_id = TaskBlockId(task);
    if (std::find(replaced_blocks.begin(), replaced_blocks.end(), block_id) !=
        replaced_blocks.end()) {
      throw sam::local::LocalInputError(
          "within-block wave tasks must touch disjoint blocks");
    }
    const auto &shape = BlockShapeShard(state, block_id).global_shape();
    const auto block_index = task.touched_block_indices().front();
    const auto site_count =
        state.partition_identity()->ordered_blocks().at(block_index)
            .physical_site_ids.size();
    if (shape.rank() != 3 || site_count >=
                                 std::numeric_limits<std::size_t>::digits ||
        shape.extents()[1] != (std::size_t{1} << site_count)) {
      throw sam::local::LocalInputError(
          "within-block task physical shape is inconsistent");
    }
    task_ordinals.push_back(task_ordinal);
    replaced_blocks.push_back(block_id);
    const bool spectator_major = basis_count == 4;
    auto geometry = std::find_if(geometry_.begin(), geometry_.end(),
        [task_ordinal](const auto &entry) { return entry.first == task_ordinal; });
    if (geometry == geometry_.end()) {
      const auto prepared_gate = PrepareWithinBlockGate(task);
      auto index = std::make_unique<WithinBlockGateGeometry>(state.manifest(), block_id,
          GateOrbitGeometry({shape.extents()[0], shape.extents()[1], shape.extents()[2]},
              prepared_gate.first_output_bit, prepared_gate.second_output_bit, basis_count));
      const bool local = TaskOrbitsStayWithinShards(state, task, block_id) || index->FullyLocal();
      geometry_.emplace_back(task_ordinal, TaskGeometry{std::move(index), local});
      geometry = std::prev(geometry_.end());
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
      ++planner_statistics.geometry_builds;
#endif
    }
    const auto &task_geometry = *geometry->second.index;
    const bool fully_local = geometry->second.fully_local;
    current_fully_local = fully_local;
    const auto output_per_panel = options.maximum_panel_elements / basis_count;
    if (spectator_major && fully_local &&
        TaskOrbitsStayWithinShards(state, task, block_id)) {
      for (std::size_t shard_ordinal = 0;
           shard_ordinal < state.manifest().size(); ++shard_ordinal) {
        const auto &shard = state.manifest()[shard_ordinal];
        if (shard.block_id() != block_id) continue;
        for (std::size_t begin = 0;
             begin < shard.logical_range().element_count();
             begin += options.maximum_panel_elements) {
          const auto output_count = std::min(
              options.maximum_panel_elements,
              shard.logical_range().element_count() - begin);
          std::uint64_t panel_fingerprint = fingerprint;
          HashWord(&panel_fingerprint, panels.size());
          HashWord(&panel_fingerprint, task.fingerprint());
          HashWord(&panel_fingerprint, shard_ordinal);
          HashWord(&panel_fingerprint, shard.owner_rank());
          HashWord(&panel_fingerprint, begin);
          HashWord(&panel_fingerprint, output_count);
          HashWord(&panel_fingerprint, basis_count);
          HashWord(&panel_fingerprint, static_cast<std::uint64_t>(
                                           DistributedWithinBlockPanelLayout::
                                               kSpectatorMajorGroups));
          emit_panel(DistributedWithinBlockPanel(
              panels.size(), task_ordinal, shard_ordinal, shard.owner_rank(),
              begin, output_count, basis_count, routes.size(), 0,
              DistributedWithinBlockPanelLayout::kSpectatorMajorGroups, 0, 0,
              0, panel_fingerprint));
          HashWord(&fingerprint, panel_fingerprint);
        }
      }
      task_is_fully_local.push_back(true);
      HashWord(&fingerprint, task.fingerprint());
      HashWord(&fingerprint, block_id);
      HashWord(&fingerprint, 1);
      continue;
    }
    if (spectator_major && !fully_local && task_geometry.SharedInputProfitable()) {
      const bool rotate_anchor = task_geometry.SeparateBasisOwners();
      const auto group_count = sam::local::CheckedMultiply({shape.extents()[0],shape.extents()[1]/4,shape.extents()[2]});
      for (std::size_t leader = 0; leader < state.manifest().size(); ++leader) {
        const auto &leader_shard = state.manifest()[leader];
        if (leader_shard.block_id() != block_id) continue;
        for (std::size_t begin = 0; begin < group_count;) {
          const auto count = std::min(output_per_panel,group_count-begin);
          const auto anchor = rotate_anchor ? (begin / output_per_panel) % 4 : 0;
          const auto summary = task_geometry.SharedGather(leader,begin,count,anchor);
          if (summary.active_groups) {
            const auto emit_shared = [&](std::size_t destination, std::size_t outputs,
                                         DistributedWithinBlockPanelLayout layout) {
              const auto &dest = state.manifest()[destination];
              std::uint64_t pf = fingerprint;
              for (auto word : {panels.size(),task_ordinal,leader,destination,begin,count,outputs,anchor,
                                static_cast<std::size_t>(layout)}) HashWord(&pf,word);
              const auto first_route = routes.size();
              const auto emit_route = [&](std::size_t source, std::size_t elements) {
                const auto &src = state.manifest()[source];
                routes.push_back(DistributedWithinBlockSourceRoute{panels.size(),src.owner_rank(),
                    dest.owner_rank(),source,0,0,elements,src.checksum(),dest.checksum(),0});
                routes.back().fingerprint = SourceRouteFingerprint(routes.back());
                HashWord(&pf,routes.back().fingerprint);
              };
              if (layout == DistributedWithinBlockPanelLayout::kSharedSpectatorGather) {
                for (const auto &r : summary.routes) emit_route(r.shard_ordinal,r.count);
              } else emit_route(leader,outputs);
              emit_panel(DistributedWithinBlockPanel(panels.size(),task_ordinal,destination,dest.owner_rank(),
                  sam::local::CheckedAdd({sam::local::CheckedMultiply({leader,std::size_t{4}}),anchor}),outputs,basis_count,first_route,routes.size()-first_route,layout,begin,count,
                  summary.active_groups,pf));
              HashWord(&fingerprint,pf);
            };
            emit_shared(leader,summary.outputs,DistributedWithinBlockPanelLayout::kSharedSpectatorGather);
            for (std::size_t destination = 0; destination < state.manifest().size(); ++destination) {
              if (destination == leader || state.manifest()[destination].block_id() != block_id) continue;
              const auto outputs = task_geometry.SharedOutputs(leader,destination,begin,count,anchor);
              if (outputs) emit_shared(destination,outputs,DistributedWithinBlockPanelLayout::kSharedSpectatorScatter);
            }
          }
          begin += count;
        }
      }
    } else if (spectator_major) {
      sam::benchmark::ScopedSampledComputeProbeRegion spectator_probe(
          samples, sam::benchmark::ComputeProbeRegion::kPlanningSpectatorGrouping);
      const auto group_count = sam::local::CheckedMultiply(
          {shape.extents()[0], shape.extents()[1] / 4, shape.extents()[2]});
      for (std::size_t shard_ordinal = 0; shard_ordinal < state.manifest().size(); ++shard_ordinal) {
        const auto &shard = state.manifest()[shard_ordinal];
        if (shard.block_id() != block_id) continue;
        for (std::size_t begin_group = 0; begin_group < group_count;) {
          const auto group_span = std::min(output_per_panel, group_count - begin_group);
          const auto panel_begin = begin_group;
          begin_group += group_span;
          const auto summary = task_geometry.SpectatorPanel(shard_ordinal, panel_begin, group_span);
          if (summary.active_groups == 0) continue;
          std::uint64_t panel_fingerprint = fingerprint;
          HashWord(&panel_fingerprint, panels.size());
          HashWord(&panel_fingerprint, task.fingerprint());
          HashWord(&panel_fingerprint, shard_ordinal);
          HashWord(&panel_fingerprint, shard.owner_rank());
          HashWord(&panel_fingerprint, summary.outputs);
          HashWord(&panel_fingerprint, basis_count);
          HashWord(&panel_fingerprint, static_cast<std::uint64_t>(
                                           DistributedWithinBlockPanelLayout::
                                               kSpectatorMajorGroups));
          HashWord(&panel_fingerprint, panel_begin);
          HashWord(&panel_fingerprint, group_span);
          HashWord(&panel_fingerprint, summary.active_groups);
          const auto first_route_ordinal = routes.size();
          for (const auto &pending_route : summary.routes) {
            const auto &source_shard =
                state.manifest()[pending_route.shard_ordinal];
            routes.push_back(DistributedWithinBlockSourceRoute{
                panels.size(), pending_route.owner,
                shard.owner_rank(), pending_route.shard_ordinal, 0, 0,
                pending_route.count, source_shard.checksum(),
                shard.checksum(), 0});
            routes.back().fingerprint = SourceRouteFingerprint(routes.back());
            HashWord(&panel_fingerprint, routes.back().fingerprint);
          }
          const auto route_count = routes.size() - first_route_ordinal;
          emit_panel(DistributedWithinBlockPanel(
              panels.size(), task_ordinal, shard_ordinal, shard.owner_rank(),
              0, summary.outputs, basis_count, first_route_ordinal,
              route_count,
              DistributedWithinBlockPanelLayout::kSpectatorMajorGroups,
              panel_begin, group_span,
              summary.active_groups, panel_fingerprint));
          HashWord(&fingerprint, panel_fingerprint);
        }
      }
    } else {
      for (std::size_t shard_ordinal = 0;
           shard_ordinal < state.manifest().size(); ++shard_ordinal) {
        const auto &shard = state.manifest()[shard_ordinal];
        if (shard.block_id() != block_id) continue;
      for (std::size_t begin = 0;
           begin < shard.logical_range().element_count();
           begin += output_per_panel) {
        const auto output_count = std::min(
            output_per_panel,
            shard.logical_range().element_count() - begin);
        std::uint64_t panel_fingerprint = fingerprint;
        HashWord(&panel_fingerprint, panels.size());
        HashWord(&panel_fingerprint, task.fingerprint());
        HashWord(&panel_fingerprint, shard_ordinal);
        HashWord(&panel_fingerprint, shard.owner_rank());
        HashWord(&panel_fingerprint, begin);
        HashWord(&panel_fingerprint, output_count);
        HashWord(&panel_fingerprint, basis_count);
        const auto first_route_ordinal = routes.size();
        if (!fully_local) {
          const auto summary = task_geometry.OutputPanel(shard_ordinal, begin, output_count);
          for (const auto &route : summary.routes) {
            const auto &source = state.manifest()[route.shard_ordinal];
            routes.push_back(DistributedWithinBlockSourceRoute{panels.size(), route.owner,
                shard.owner_rank(), route.shard_ordinal, 0, 0, route.count,
                source.checksum(), shard.checksum(), 0});
            routes.back().fingerprint = SourceRouteFingerprint(routes.back());
            HashWord(&panel_fingerprint, routes.back().fingerprint);
          }
        }
        const auto route_count = routes.size() - first_route_ordinal;
        emit_panel(DistributedWithinBlockPanel(
            panels.size(), task_ordinal, shard_ordinal, shard.owner_rank(),
            begin, output_count, basis_count, first_route_ordinal, route_count,
            DistributedWithinBlockPanelLayout::kOutputMajor, 0, 0, 0,
            panel_fingerprint));
        HashWord(&fingerprint, panel_fingerprint);
      }
      }
    }
    task_is_fully_local.push_back(fully_local);
    HashWord(&fingerprint, task.fingerprint());
    HashWord(&fingerprint, block_id);
    HashWord(&fingerprint, fully_local ? 1 : 0);
  }
  std::size_t fully_local_spectator_task_count = 0;
  for (std::size_t task_index = 0; task_index < task_ordinals.size();
       ++task_index) {
    if (task_is_fully_local[task_index] &&
        InputBasisCount(layer.TaskInCanonicalOrder(
            task_ordinals[task_index])) == 4) {
      ++fully_local_spectator_task_count;
    }
  }
  std::size_t geometry_bytes = sam::local::CheckedAdd({sizeof(*this),
      sam::local::CheckedMultiply({geometry_.capacity(), sizeof(decltype(geometry_)::value_type)}),
      sizeof(panels), sizeof(routes)});
  std::size_t summary_bytes = 0;
  for (const auto &entry : geometry_) {
    geometry_bytes = sam::local::CheckedAdd({geometry_bytes, entry.second.index->StorageBytes()});
    summary_bytes = std::max(summary_bytes, entry.second.index->PanelStorageBytes());
  }
  geometry_bytes = sam::local::CheckedAdd({geometry_bytes, summary_bytes,
      sam::local::CheckedMultiply({state.world_size(), std::size_t{3}, sizeof(std::size_t)})});
  // The materialized scheduling pass holds three size_t vectors. Count-only
  // admission reserves the same upper bound before any candidate is executed.
  geometry_bytes = sam::local::CheckedAdd({geometry_bytes,
      std::size_t{3} * sizeof(std::vector<std::size_t>),
      sam::local::CheckedMultiply({sam::local::CheckedAdd(
          {panels.size(), state.manifest().size(), state.world_size()}), sizeof(std::size_t)})});
  auto scheduled_panels = panels.Release();
  auto scheduled_routes = routes.Release();
  if (materialize) {
    SchedulePanels(&scheduled_panels, &scheduled_routes,
                   state.manifest().size(), state.world_size());
    HashWord(&fingerprint, UINT64_C(0x57425252504c4e31));
    for (const auto &panel : scheduled_panels) HashWord(&fingerprint, panel.fingerprint());
  }
  if (!materialize) {
    counted_panel_elements_ = options.maximum_panel_elements;
    counted_panels_ = panels.size();
    counted_routes_ = routes.size();
  }
  const auto native_window_bytes = maximum_prepared_window == 0
      ? std::optional<std::size_t>{0}
      : transport == nullptr ? std::nullopt
      : transport->FixedTranscriptWaveWindowStorageBytes(
            options.maximum_panel_elements, maximum_prepared_window);
  auto rank_memory = BuildRankMemoryAuthority(
      state, replaced_blocks, options, task_ordinals.size(), panels.size(),
      routes.size(), maximum_prepared_window, has_spectator_major_work,
      fully_local_spectator_task_count, native_window_bytes, geometry_bytes);
  sam::benchmark::ScopedComputeProbeRegion fingerprint_probe(
      sam::benchmark::ComputeProbeRegion::kPlanningRoutingFingerprint,
      routes.size());
  HashWord(&fingerprint, routes.size());
  for (const auto &route : scheduled_routes) HashWord(&fingerprint, route.fingerprint);
  HashWord(&fingerprint, rank_memory.size());
  HashWord(&fingerprint, native_window_bytes.has_value() ? 1 : 0);
  for (const auto &memory : rank_memory) {
    HashWord(&fingerprint, memory.source_resident_bytes);
    HashWord(&fingerprint, memory.candidate_resident_bytes);
    HashWord(&fingerprint, memory.staging_workspace_bytes);
    HashWord(&fingerprint, memory.plan_control_bytes);
    HashWord(&fingerprint, memory.execution_control_bytes);
    HashWord(&fingerprint, memory.transaction_control_bytes);
    HashWord(&fingerprint, memory.transcript_workspace_bytes);
    HashWord(&fingerprint, memory.request_workspace_bytes);
    HashWord(&fingerprint, memory.panel_slot_workspace_bytes);
    HashWord(&fingerprint, memory.safety_workspace_bytes);
    HashWord(&fingerprint, memory.planning_workspace_bytes);
    HashWord(&fingerprint, memory.complete_resident_bytes);
    HashWord(&fingerprint, memory.complete_workspace_bytes);
  }
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
  if (options.test_hooks != nullptr &&
      options.test_hooks->record_planner_statistics != nullptr) {
    options.test_hooks->record_planner_statistics(
        options.test_hooks->context, planner_statistics);
  }
#endif
  return DistributedWithinBlockGateExecutionPlan(
      state.state_generation(),
      state.partition_identity()->fingerprint(),
      layer.fingerprint(), wave.fingerprint(), fingerprint, options,
      ownership,
      std::move(task_ordinals), std::move(replaced_blocks),
      std::move(task_is_fully_local), std::move(scheduled_panels), std::move(scheduled_routes),
      std::move(rank_memory), native_window_bytes.has_value());
}

DistributedWithinBlockGateExecutionPlan
PlanDistributedWithinBlockGateWave(
    const DistributedBlockMps &state, const DistributedLayerPlan &layer,
    const DistributedExecutionWave &wave, DistributedWithinBlockGateOptions options,
    const DistributedLayerLiveGenerationBinding *live_binding,
    const CollectiveTransport *transport) {
  WithinBlockGatePlanner planner;
  return planner.Build(state, layer, wave, options, live_binding, transport);
}

DistributedWithinBlockGateExecutionPlan
PlanMemoryBoundedDistributedWithinBlockGateWave(
    const DistributedBlockMps &state, const DistributedLayerPlan &layer,
    const DistributedExecutionWave &wave,
    DistributedWithinBlockGateOptions compatibility_options,
    const std::size_t hard_memory_budget_bytes_per_rank,
    const DistributedLayerLiveGenerationBinding *live_binding,
    const CollectiveTransport *transport) {
  if (hard_memory_budget_bytes_per_rank == 0) {
    return PlanDistributedWithinBlockGateWave(
        state, layer, wave, compatibility_options, live_binding, transport);
  }
  constexpr std::size_t kMaximumAutomaticPanelElements = 1U << 20U;
  const auto compatibility_panel =
      compatibility_options.maximum_panel_elements;
  const auto requested_panel_slots = compatibility_options.panel_slot_count;
  if (compatibility_panel == 0 ||
      (requested_panel_slots != 1 && requested_panel_slots != 2) ||
      compatibility_panel > kMaximumAutomaticPanelElements) {
    throw sam::local::LocalInputError(
        "automatic within-block panel compatibility bound is invalid");
  }

  const auto fits_budget = [&](
                               const DistributedWithinBlockGateExecutionPlan
                                   &candidate) {
    return std::all_of(
        candidate.rank_memory().begin(), candidate.rank_memory().end(),
        [&](const DistributedWithinBlockRankMemory &memory) {
          return memory.complete_resident_bytes <=
                     hard_memory_budget_bytes_per_rank &&
                 memory.complete_workspace_bytes <=
                     hard_memory_budget_bytes_per_rank -
                         memory.complete_resident_bytes;
        });
  };
  WithinBlockGatePlanner planner;
  const auto select_largest =
      [&](DistributedWithinBlockGateOptions candidate_options)
      -> std::optional<DistributedWithinBlockGateExecutionPlan> {
    std::size_t candidate_panel = kMaximumAutomaticPanelElements;
    for (;;) {
      candidate_options.maximum_panel_elements = candidate_panel;
      // Destroy count-only metadata before allocating the admitted plan.
      const bool fits = fits_budget(planner.Build(
          state, layer, wave, candidate_options, live_binding, transport, false));
      if (fits) return planner.Build(
          state, layer, wave, candidate_options, live_binding, transport);
      if (candidate_panel == compatibility_panel) return std::nullopt;
      candidate_panel /= 2;
      if (candidate_panel < compatibility_panel) {
        candidate_panel = compatibility_panel;
      }
    }
  };

  if (requested_panel_slots == 2 &&
      compatibility_options.panel_compute_workers == 1) {
    auto candidate_options = compatibility_options;
    candidate_options.panel_slot_count = 2;
    auto pipelined = select_largest(candidate_options);
    if (pipelined.has_value()) return std::move(*pipelined);
  }
  auto one_slot_options = compatibility_options;
  one_slot_options.panel_slot_count = 1;
  auto selected = select_largest(one_slot_options);
  if (selected.has_value()) return std::move(*selected);
  throw sam::local::ResourceLimit(
      "within-block compatibility panel exceeds the common rank memory budget");
}

void ExecuteAndCommitDistributedWithinBlockGateWave(
    DistributedBlockMps *state, const DistributedLayerPlan &layer,
    const DistributedWithinBlockGateExecutionPlan &plan,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  sam::benchmark::ComputeProbeSampleBatch samples;
  auto preflight = NoDistributedFailure();
  static_assert(sizeof(DistributedLayerWaveTransaction::OwnedReplacement) <=
                    sizeof(DistributedLayerWaveReplacementInput) +
                        2 * sizeof(std::uint64_t) + sizeof(void *),
                "owned candidate exceeds planned control memory");
  std::vector<LocalCandidate> candidates;
  std::vector<DistributedLayerWaveTransaction::OwnedReplacement> replacements;
  std::optional<sam::local::MemoryReservation> workspace_reservation;
  std::array<std::vector<sam::Complex>, 2> staging_slots;
  std::array<std::vector<sam::Complex>, 2> transformed_slots;
  std::vector<sam::Complex> transfer;
  std::vector<std::unique_ptr<PreparedWithinBlockWavePanel>>
      prepared_transcript_panels;
  std::vector<FixedTranscriptWavePreparationView> prepared_wave_views;
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
  const bool diagnostic_enabled = DiagnosticEnabled(plan.options_.test_hooks);
#endif
  try {
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
    if (plan.options_.test_hooks != nullptr &&
        plan.options_.test_hooks->before_preflight != nullptr) {
      plan.options_.test_hooks->before_preflight(
          plan.options_.test_hooks->context, transport.logical_rank());
    }
#endif
    if (state == nullptr || ledger == nullptr ||
        state->state_generation() != plan.source_generation_ ||
        layer.fingerprint() != plan.layer_fingerprint_ ||
        state->partition_identity() == nullptr ||
        state->partition_identity()->fingerprint() !=
            plan.partition_fingerprint_ ||
        plan.ownership_ == nullptr ||
        !plan.ownership_->MatchesManifest(
            state->manifest(), state->world_size(),
            state->state_generation()) ||
        state->logical_rank() != transport.logical_rank() ||
        state->world_size() != transport.logical_size() ||
        plan.rank_memory_.size() != state->world_size()) {
      throw sam::local::LocalInputError(
          "within-block wave execution identity is stale");
    }
    if (transport.logical_size() > 1 &&
        !SupportsPreparedFixedTranscript(
            transport.fixed_transcript_batch_capability())) {
      throw sam::local::LocalInputError(
          "multi-rank within-block execution requires prepared fixed transcript");
    }
    const auto &memory = plan.rank_memory_[state->logical_rank()];
    const auto maximum_prepared_window = MaximumPreparedPanelWindow(
        plan.panels_, plan.task_ordinals_, plan.task_is_fully_local_);
    const auto native_window_bytes = maximum_prepared_window == 0
        ? std::optional<std::size_t>{0}
        : transport.FixedTranscriptWaveWindowStorageBytes(
              plan.maximum_panel_elements(), maximum_prepared_window);
    if ((plan.certified_native_window_ && !native_window_bytes.has_value()) ||
        (native_window_bytes.has_value() &&
         *native_window_bytes > memory.request_workspace_bytes)) {
      throw sam::local::ResourceLimit(
          "within-block native window exceeds its admitted workspace");
    }
    const bool has_spectator_major_work = std::any_of(
        plan.panels_.begin(), plan.panels_.end(), [](const auto &panel) {
          return (panel.layout() == DistributedWithinBlockPanelLayout::kSpectatorMajorGroups ||
                  panel.layout() == DistributedWithinBlockPanelLayout::kSharedSpectatorGather);
        });
    std::size_t fully_local_spectator_task_count = 0;
    for (std::size_t task_index = 0;
         task_index < plan.task_ordinals_.size(); ++task_index) {
      if (plan.task_is_fully_local_[task_index] &&
          InputBasisCount(layer.TaskInCanonicalOrder(
              plan.task_ordinals_[task_index])) == 4) {
        ++fully_local_spectator_task_count;
      }
    }
    const auto working_slot_count = WorkingSlotCount(
        plan.options_, plan.routes_.size(),
        fully_local_spectator_task_count);
    if (memory.complete_resident_bytes !=
            sam::local::CheckedAdd({memory.source_resident_bytes,
                                    memory.candidate_resident_bytes}) ||
        memory.planning_workspace_bytes < memory.plan_control_bytes ||
        memory.complete_workspace_bytes != CompleteWaveWorkspace(memory) ||

        memory.safety_workspace_bytes !=
            sam::local::CheckedAdd({memory.plan_control_bytes,
                                    memory.execution_control_bytes,
                                    memory.transaction_control_bytes,
                                    memory.transcript_workspace_bytes,
                                    memory.request_workspace_bytes}) ||
        memory.staging_workspace_bytes !=
            (working_slot_count == 0
                 ? 0
                 : sam::local::CheckedMultiply(
                       {has_spectator_major_work ? std::size_t{3}
                                                 : std::size_t{2},
                        plan.options_.maximum_panel_elements,
                        sizeof(sam::Complex)})) ||
        memory.panel_slot_workspace_bytes !=
            (working_slot_count <= 1
                 ? 0
                 : sam::local::CheckedMultiply(
                       {working_slot_count - 1,
                        has_spectator_major_work ? std::size_t{2}
                                                 : std::size_t{1},
                        plan.options_.maximum_panel_elements,
                        sizeof(sam::Complex)})) ||
        state->local_resident_bytes() != memory.source_resident_bytes) {
      throw sam::local::LocalInputError(
          "within-block wave memory authority is stale");
    }
    std::size_t local_replacement_count = 0;
    for (const auto &logical : state->manifest()) {
      if (logical.owner_rank() == state->logical_rank() &&
          std::find(plan.replaced_block_ids_.begin(),
                    plan.replaced_block_ids_.end(), logical.block_id()) !=
              plan.replaced_block_ids_.end()) {
        ++local_replacement_count;
      }
    }
    {
      sam::benchmark::ScopedPerformanceRegion candidate_allocation_profile(
          performance_profile,
          sam::benchmark::PerformanceRegion::
              kWithinBlockCandidateAllocation);
      candidates.reserve(local_replacement_count);
      replacements.reserve(local_replacement_count);
      std::size_t candidate_bytes = 0;
      for (std::size_t ordinal = 0; ordinal < state->manifest().size();
           ++ordinal) {
        const auto &logical = state->manifest()[ordinal];
        if (logical.owner_rank() != state->logical_rank() ||
            std::find(plan.replaced_block_ids_.begin(),
                      plan.replaced_block_ids_.end(), logical.block_id()) ==
                plan.replaced_block_ids_.end()) {
          continue;
        }
        const auto bytes = sam::local::CheckedMultiply(
            {logical.logical_range().element_count(), sizeof(sam::Complex)});
        candidate_bytes = sam::local::CheckedAdd({candidate_bytes, bytes});
        auto reservation = ledger->ReserveResident(bytes);
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
        const auto allocation_begin =
            diagnostic_enabled ? sam::benchmark::SteadyClockNanoseconds() : 0;
#endif
        candidates.push_back(
            {ordinal, logical.shard_id(),
             std::vector<sam::Complex>(logical.logical_range().element_count()),
             std::move(reservation)});
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
        if (diagnostic_enabled) {
          const auto allocation_end =
              sam::benchmark::SteadyClockNanoseconds();
          RecordDiagnostic(
              plan.options_.test_hooks,
              DistributedWithinBlockDiagnosticPhase::
                  kCandidateAllocationAndZeroing,
              CanonicalTaskOrdinalForBlock(
                  layer, plan.task_ordinals_, logical.block_id()),
              1, logical.logical_range().element_count(), allocation_begin,
              allocation_end);
        }
#endif
      }
      if (candidate_bytes != memory.candidate_resident_bytes) {
        throw sam::local::LocalInputError(
            "within-block candidate memory authority is stale");
      }
      workspace_reservation.emplace(
          ledger->ReserveWorkspace(memory.complete_workspace_bytes));
      if (!plan.routes_.empty() || has_spectator_major_work) {
        for (std::size_t slot = 0;
             slot < working_slot_count; ++slot) {
          staging_slots[slot].resize(plan.options_.maximum_panel_elements);
          if (has_spectator_major_work) {
            transformed_slots[slot].resize(
                plan.options_.maximum_panel_elements);
          }
        }
        transfer.resize(plan.options_.maximum_panel_elements);
      }
    }
    if (SupportsPreparedFixedTranscript(
            transport.fixed_transcript_batch_capability())) {
      prepared_transcript_panels.reserve(plan.panels_.size());
      for (std::size_t panel_ordinal = 0;
           panel_ordinal < plan.panels_.size(); ++panel_ordinal) {
        const auto &panel = plan.panels_[panel_ordinal];
        const auto task_index = static_cast<std::size_t>(
            std::find(plan.task_ordinals_.begin(), plan.task_ordinals_.end(),
                      panel.task_ordinal()) -
            plan.task_ordinals_.begin());
        if (task_index >= plan.task_is_fully_local_.size() ||
            plan.task_is_fully_local_[task_index]) {
          continue;
        }
        if (working_slot_count == 0) {
          throw sam::local::InternalFault(
              "within-block transcript has no staging slot");
        }
        const auto base_phase = sam::local::CheckedAdd(
            {std::size_t{1}, sam::local::CheckedMultiply(
                                 {prepared_transcript_panels.size(),
                                  std::size_t{2}})});
        auto intent = BuildCollectiveTranscriptIntentV1(
            {transport.process_group_fingerprint(), transport.logical_size(),
             PanelTranscriptFingerprint(
                 plan, panel, UINT64_C(0x5742545343484431)),
             PanelTranscriptFingerprint(
                 plan, panel, UINT64_C(0x57425450524f5631)),
             plan.event_id(), plan.source_generation(), base_phase,
             TranscriptPhaseCount(transport.logical_size()),
             plan.maximum_panel_elements(), panel.route_count(),
             PanelTranscriptWindow(panel.route_count())});
        auto prepared = std::make_unique<PreparedWithinBlockWavePanel>(
            panel_ordinal,
            prepared_transcript_panels.size() % working_slot_count,
            std::move(intent));
        prepared->route_offsets.resize(panel.route_count());
        prepared->sender_digests.resize(panel.route_count());
        prepared->progressively_unpacked.resize(panel.route_count());
        std::size_t transfer_offset = 0;
        for (std::size_t relative = 0; relative < panel.route_count();
             ++relative) {
          const auto route_ordinal = panel.first_route_ordinal() + relative;
          const auto &route = plan.routes_[route_ordinal];
          prepared->route_offsets[relative] = transfer_offset;
          transfer_offset = sam::local::CheckedAdd(
              {transfer_offset, route.element_count});
        }
        if (transfer_offset > transfer.size()) {
          throw sam::local::InternalFault(
              "within-block wave transcript workspace is stale");
        }
        const auto &task =
            layer.TaskInCanonicalOrder(panel.task_ordinal());
        prepared->provider =
            std::make_unique<WithinBlockPanelTranscriptProvider>(
                plan, panel, prepared->intent, transport.logical_rank(),
                transport.logical_size(), prepared->route_offsets, &transfer,
                &prepared->sender_digests, &task, &state->manifest(),
                plan.ownership_.get(),
                &staging_slots[prepared->staging_slot],
                &prepared->progressively_unpacked
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
                ,
                plan.options_.test_hooks
#endif
                );
        prepared->workspace.emplace(PrepareFixedTranscriptBatchWorkspace(
            prepared->intent, *prepared->provider,
            transport.logical_rank()));
        prepared_transcript_panels.push_back(std::move(prepared));
      }
      prepared_wave_views.reserve(prepared_transcript_panels.size());
      for (auto &prepared : prepared_transcript_panels) {
        prepared_wave_views.push_back(
            {&prepared->intent, &*prepared->workspace});
      }
    }
  } catch (...) {
    preflight = BuildDistributedFailure(
        FailureCodeForCurrentException(), transport.logical_rank(),
        plan.event_id(), 0);
  }
  RequireAgreedSuccess(preflight,
                       transport.Agree(PhaseKey(transport, plan, 0), preflight));

  std::unique_ptr<PreparedFixedTranscriptWaveSession> prepared_wave_session;
  if (!prepared_transcript_panels.empty()) {
    const auto begin =
        performance_profile == nullptr ? 0 : performance_profile->Now();
    auto prepared_wave =
        transport.PrepareFixedTranscriptWave(prepared_wave_views);
    const auto end =
        performance_profile == nullptr ? 0 : performance_profile->Now();
    if (performance_profile != nullptr) {
      performance_profile->RecordRegion(
          sam::benchmark::PerformanceRegion::kWithinBlockProtocol, begin, end);
    }
    if (prepared_wave.local_status.ok() && prepared_wave.session == nullptr) {
      prepared_wave.local_status = BuildDistributedFailure(
          DistributedFailureCode::kProtocolMismatch, transport.logical_rank(),
          plan.event_id(), 1);
    }
    if (!prepared_wave.local_status.ok()) {
      ThrowFailure(prepared_wave.local_status);
    }
    prepared_wave_session = std::move(prepared_wave.session);
    for (auto &panel : prepared_transcript_panels) panel->workspace.reset();
  }

  const auto &ownership = *plan.ownership_;
  std::size_t phase = 1;
  std::size_t next_staging_slot = 0;
  auto wave_status = NoDistributedFailure();
  bool panel_worker_pending = false;
  std::thread panel_worker;
  std::exception_ptr panel_worker_failure;
  bool panel_worker_timed = false;
  std::uint64_t panel_worker_begin = 0;
  std::uint64_t panel_worker_end = 0;
  // One scope spans this rank's panels for a task. Worker completion is only
  // observed after an existing join; never publish from the worker thread.
  std::optional<sam::benchmark::NativeOperationScope> panel_operation;
  std::size_t panel_operation_task_ordinal = 0;
  std::size_t current_panel_task_ordinal = 0;
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
  std::size_t panel_worker_task_ordinal = 0;
#endif
  const auto finish_panel_worker = [&] {
    if (!panel_worker_pending) return;
    if (panel_worker.joinable()) {
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
      const auto join_begin =
          diagnostic_enabled ? sam::benchmark::SteadyClockNanoseconds() : 0;
#endif
      panel_worker.join();
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
      if (diagnostic_enabled) {
        RecordDiagnostic(
            plan.options_.test_hooks,
            DistributedWithinBlockDiagnosticPhase::kJoinWait,
            panel_worker_task_ordinal, 1, 0, join_begin,
            sam::benchmark::SteadyClockNanoseconds());
      }
#endif
    }
    if (performance_profile != nullptr && panel_worker_timed) {
      performance_profile->RecordRegion(
          sam::benchmark::PerformanceRegion::kWithinBlockGateArithmetic,
          panel_worker_begin, panel_worker_end);
      performance_profile->RecordRegion(
          sam::benchmark::PerformanceRegion::kWithinBlockWorkerArithmetic,
          panel_worker_begin, panel_worker_end);
    }
    auto panel_status = NoDistributedFailure();
    if (panel_worker_failure != nullptr) {
      if (panel_operation) panel_operation->MarkFailed();
      try {
        std::rethrow_exception(panel_worker_failure);
      } catch (...) {
        panel_status = BuildDistributedFailure(
            FailureCodeForCurrentException(), transport.logical_rank(),
            plan.event_id(), phase);
      }
    }
    panel_worker_pending = false;
    panel_worker_failure = nullptr;
    panel_worker_timed = false;
    RetainFirstFailure(&wave_status, panel_status);
    if (panel_operation &&
        panel_operation_task_ordinal != current_panel_task_ordinal) {
      if (!wave_status.ok()) panel_operation->MarkFailed();
      panel_operation.reset();
    }
    ++phase;
  };
  std::size_t prepared_transcript_panel_index = 0;
  try {
    for (const auto &panel : plan.panels_) {
    current_panel_task_ordinal = panel.task_ordinal();
    if (!panel_worker_pending && panel_operation &&
        panel_operation_task_ordinal != current_panel_task_ordinal) {
      if (!wave_status.ok()) panel_operation->MarkFailed();
      panel_operation.reset();
    }
    const auto task_index = static_cast<std::size_t>(
        std::find(plan.task_ordinals_.begin(), plan.task_ordinals_.end(),
                  panel.task_ordinal()) -
        plan.task_ordinals_.begin());
    if (plan.task_is_fully_local_[task_index]) continue;
    const bool shared = panel.layout() == DistributedWithinBlockPanelLayout::kSharedSpectatorGather ||
        panel.layout() == DistributedWithinBlockPanelLayout::kSharedSpectatorScatter;
    if (plan.options_.panel_slot_count == 1 || shared) finish_panel_worker();
    const auto &task = layer.TaskInCanonicalOrder(panel.task_ordinal());
    auto &staging = staging_slots[next_staging_slot];
    auto &transformed = transformed_slots[shared ? 0 : next_staging_slot];
    // Sources pack into transfer; only this panel's destination consumes staging.
    if (transport.logical_rank() == panel.destination_logical_rank()) {
      std::fill(staging.begin(), staging.end(), sam::Complex{});
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
      staging_zero_elements_for_test += staging.size();
#endif
    }
    if (SupportsPreparedFixedTranscript(
            transport.fixed_transcript_batch_capability())) {
      if (prepared_transcript_panel_index >=
          prepared_transcript_panels.size()) {
        throw sam::local::InternalFault(
            "within-block wave transcript count is stale");
      }
      const auto session_panel_ordinal = prepared_transcript_panel_index;
      auto &prepared =
          *prepared_transcript_panels[prepared_transcript_panel_index++];
      if (&panel != &plan.panels_[prepared.panel_ordinal] ||
          prepared.staging_slot != next_staging_slot ||
          prepared.provider == nullptr ||
          prepared_wave_session == nullptr || prepared.workspace.has_value()) {
        throw sam::local::InternalFault(
            "within-block wave transcript binding is stale");
      }
      const auto &intent = prepared.intent;
      auto &route_offsets = prepared.route_offsets;
      auto &sender_digests = prepared.sender_digests;
      auto &progressively_unpacked = prepared.progressively_unpacked;
      auto batch_preflight = NoDistributedFailure();
      try {
        sam::benchmark::ScopedPerformanceRegion pack_profile(
            performance_profile,
            sam::benchmark::PerformanceRegion::kWithinBlockPack);
        for (std::size_t relative = 0; relative < panel.route_count();
             ++relative) {
          const auto route_ordinal = panel.first_route_ordinal() + relative;
          const auto &route = plan.routes_[route_ordinal];
          if (transport.logical_rank() != route.source_logical_rank) continue;
          const LocalTensorShard *source_shard_address = nullptr;
          {
            sam::benchmark::ScopedSampledComputeProbeRegion locate_probe(
                samples, sam::benchmark::ComputeProbeRegion::kPackingLocate, 1);
            source_shard_address = &FindLocalShard(
                *state,
                state->manifest()[route.source_shard_ordinal].shard_id());
          }
          const auto &source_shard = *source_shard_address;
          if (route.source_logical_rank ==
              route.destination_logical_rank) {
            sam::benchmark::ScopedSampledComputeProbeRegion copy_probe(
                samples, sam::benchmark::ComputeProbeRegion::kPackingCopy,
                route.element_count);
            const auto visited = VisitPackedRouteElements(
                panel, task, state->manifest(), ownership,
                route.source_shard_ordinal,
                [&](const auto &source, std::size_t staging_offset,
                    std::size_t) {
                  staging[staging_offset] =
                      (panel.layout() == DistributedWithinBlockPanelLayout::kSharedSpectatorScatter
                          ? transformed.at(source.local_offset) : source_shard.payload()[source.local_offset]);
                });
            if (visited != route.element_count) {
              throw sam::local::InternalFault(
                  "within-block local packed route count is stale");
            }
            continue;
          }
          const auto offset = route_offsets[relative];
          sam::benchmark::ScopedSampledComputeProbeRegion copy_probe(
              samples, sam::benchmark::ComputeProbeRegion::kPackingCopy,
              route.element_count);
          const auto packed = VisitPackedRouteElements(
              panel, task, state->manifest(), ownership,
              route.source_shard_ordinal,
              [&](const auto &source, std::size_t,
                  std::size_t packed_offset) {
                transfer[offset + packed_offset] =
                    (panel.layout() == DistributedWithinBlockPanelLayout::kSharedSpectatorScatter
                          ? transformed.at(source.local_offset) : source_shard.payload()[source.local_offset]);
              });
          if (packed != route.element_count) {
            throw sam::local::InternalFault(
                "within-block outbound packed route count is stale");
          }
        }
      } catch (...) {
        batch_preflight = BuildDistributedFailure(
            FailureCodeForCurrentException(), transport.logical_rank(),
            plan.event_id(), phase);
      }
      RetainFirstFailure(&wave_status, batch_preflight);
      const auto batch_begin = performance_profile == nullptr
                                   ? 0
                                   : performance_profile->Now();
      auto batch = transport.ExchangePreparedFixedTranscriptWavePanel(
          *prepared_wave_session, session_panel_ordinal, intent,
          *prepared.provider);
      if (batch.local_status.ok() && !batch.transcript.has_value()) {
        batch.local_status = BuildDistributedFailure(
            DistributedFailureCode::kProtocolMismatch,
            transport.logical_rank(), plan.event_id(),
            intent.base_phase_ordinal() + UINT64_C(1));
      }
      const auto batch_end = performance_profile == nullptr
                                 ? 0
                                 : performance_profile->Now();
      if (performance_profile != nullptr) {
        performance_profile->RecordRegion(
            sam::benchmark::PerformanceRegion::kWithinBlockProtocol,
            batch_begin, batch_end);
        performance_profile->RecordRegionBytes(
            sam::benchmark::PerformanceRegion::kWithinBlockPayload,
            batch_begin, batch_end, batch.statistics.outbound_payload_bytes,
            batch.statistics.inbound_payload_bytes);
      }
      phase = std::max(
          phase, static_cast<std::size_t>(intent.base_phase_ordinal() +
                                          UINT64_C(2)));
      RetainFirstFailure(&wave_status, batch.local_status);

      auto receipt = NoDistributedFailure();
      if (wave_status.ok()) {
        try {
        sam::benchmark::ScopedPerformanceRegion unpack_profile(
            performance_profile,
            sam::benchmark::PerformanceRegion::kWithinBlockUnpackValidate);
        for (std::size_t relative = 0; relative < panel.route_count();
             ++relative) {
          const auto route_ordinal = panel.first_route_ordinal() + relative;
          const auto &route = plan.routes_[route_ordinal];
          if (route.source_logical_rank ==
                  route.destination_logical_rank ||
              transport.logical_rank() !=
                  route.destination_logical_rank) {
            continue;
          }
          if (progressively_unpacked[relative] != 0) continue;
          const auto offset = route_offsets[relative];
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
          if (plan.options_.test_hooks != nullptr &&
              plan.options_.test_hooks->after_payload_exchange != nullptr) {
            plan.options_.test_hooks->after_payload_exchange(
                plan.options_.test_hooks->context, transport.logical_rank(),
                route.source_logical_rank,
                route.destination_logical_rank, offset, &transfer);
          }
#endif
          const auto digest = BitwiseComplexDigest(
              transfer.data() + offset, route.element_count);
          if (digest != sender_digests[relative]) {
            receipt = BuildDistributedFailure(
                DistributedFailureCode::kProtocolMismatch,
                transport.logical_rank(), plan.event_id(), phase);
            break;
          }
          sam::benchmark::ScopedSampledComputeProbeRegion copy_probe(
              samples, sam::benchmark::ComputeProbeRegion::kPackingCopy,
              route.element_count);
          const auto unpacked = VisitPackedRouteElements(
              panel, task, state->manifest(), ownership,
              route.source_shard_ordinal,
              [&](const auto &, std::size_t staging_offset,
                  std::size_t packed_offset) {
                staging[staging_offset] = transfer[offset + packed_offset];
              });
          if (unpacked != route.element_count) {
            throw sam::local::InternalFault(
                "within-block inbound packed route count is stale");
          }
        }
        } catch (...) {
          receipt = BuildDistributedFailure(
              FailureCodeForCurrentException(), transport.logical_rank(),
              plan.event_id(), phase);
        }
      }
      RetainFirstFailure(&wave_status, receipt);
      ++phase;
    } else {
      for (std::size_t relative = 0; relative < panel.route_count();
           ++relative) {
        const auto route_ordinal = panel.first_route_ordinal() + relative;
        const auto &route = plan.routes_[route_ordinal];
        const auto destination_rank = route.destination_logical_rank;
        const auto payload_key = PhaseKey(transport, plan, phase++);
        std::optional<OutboundTransferFrameView> outbound;
        std::optional<InboundTransferFrameView> inbound;
        std::uint64_t sender_digest = 0;
        {
        sam::benchmark::ScopedPerformanceRegion pack_profile(
            performance_profile,
            sam::benchmark::PerformanceRegion::kWithinBlockPack);
        if (route.source_logical_rank == destination_rank) {
          if (transport.logical_rank() == route.source_logical_rank) {
            const LocalTensorShard *source_shard_address = nullptr;
            {
              sam::benchmark::ScopedSampledComputeProbeRegion locate_probe(
                  samples, sam::benchmark::ComputeProbeRegion::kPackingLocate, 1);
              source_shard_address = &FindLocalShard(
                  *state,
                  state->manifest()[route.source_shard_ordinal].shard_id());
            }
            const auto &source_shard = *source_shard_address;
            sam::benchmark::ScopedSampledComputeProbeRegion copy_probe(
                samples, sam::benchmark::ComputeProbeRegion::kPackingCopy,
                route.element_count);
            const auto visited = VisitPackedRouteElements(
                panel, task, state->manifest(), ownership,
                route.source_shard_ordinal,
                [&](const auto &source, std::size_t staging_offset,
                    std::size_t) {
                  staging[staging_offset] =
                      (panel.layout() == DistributedWithinBlockPanelLayout::kSharedSpectatorScatter
                          ? transformed.at(source.local_offset) : source_shard.payload()[source.local_offset]);
                });
            if (visited != route.element_count) {
              throw sam::local::InternalFault(
                  "within-block local packed route count is stale");
            }
          }
        } else {
          if (transport.logical_rank() == route.source_logical_rank) {
            const LocalTensorShard *source_shard_address = nullptr;
            {
              sam::benchmark::ScopedSampledComputeProbeRegion locate_probe(
                  samples, sam::benchmark::ComputeProbeRegion::kPackingLocate, 1);
              source_shard_address = &FindLocalShard(
                  *state,
                  state->manifest()[route.source_shard_ordinal].shard_id());
            }
            const auto &source_shard = *source_shard_address;
            sam::benchmark::ScopedSampledComputeProbeRegion copy_probe(
                samples, sam::benchmark::ComputeProbeRegion::kPackingCopy,
                route.element_count);
            const auto packed = VisitPackedRouteElements(
                panel, task, state->manifest(), ownership,
                route.source_shard_ordinal,
                [&](const auto &source, std::size_t,
                    std::size_t packed_offset) {
                  transfer[packed_offset] =
                      (panel.layout() == DistributedWithinBlockPanelLayout::kSharedSpectatorScatter
                          ? transformed.at(source.local_offset) : source_shard.payload()[source.local_offset]);
                });
            if (packed != route.element_count) {
              throw sam::local::InternalFault(
                  "within-block outbound packed route count is stale");
            }
            outbound = OutboundTransferFrameView{
                {route.source_logical_rank, destination_rank, route_ordinal,
                 0, route.element_count},
                transfer.data(),
                BitwiseComplexDigest(transfer.data(), route.element_count)};
          }
          if (transport.logical_rank() == destination_rank) {
            inbound = InboundTransferFrameView{
                {route.source_logical_rank, destination_rank, route_ordinal,
                 0, route.element_count},
                transfer.data(), &sender_digest};
          }
        }
        }
        const auto payload_begin = performance_profile == nullptr
                                       ? 0
                                       : performance_profile->Now();
        transport.Exchange(payload_key, outbound, inbound);
        const auto payload_end = performance_profile == nullptr
                                     ? 0
                                     : performance_profile->Now();
        if (performance_profile != nullptr) {
          const auto payload_bytes = sam::local::CheckedMultiply(
              {route.element_count, sizeof(sam::Complex)});
          performance_profile->RecordRegion(
              sam::benchmark::PerformanceRegion::kWithinBlockProtocol,
              payload_begin, payload_end);
          performance_profile->RecordRegionBytes(
              sam::benchmark::PerformanceRegion::kWithinBlockPayload,
              payload_begin, payload_end,
              outbound.has_value() ? payload_bytes : 0,
              inbound.has_value() ? payload_bytes : 0);
        }
        sam::benchmark::ScopedPerformanceRegion unpack_profile(
            performance_profile,
            sam::benchmark::PerformanceRegion::kWithinBlockUnpackValidate);
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
        if (plan.options_.test_hooks != nullptr &&
            plan.options_.test_hooks->after_payload_exchange != nullptr) {
          plan.options_.test_hooks->after_payload_exchange(
              plan.options_.test_hooks->context, transport.logical_rank(),
              route.source_logical_rank, destination_rank, 0, &transfer);
        }
#endif
        auto receipt = NoDistributedFailure();
        if (route.source_logical_rank != destination_rank &&
            transport.logical_rank() == destination_rank) {
          const auto digest =
              BitwiseComplexDigest(transfer.data(), route.element_count);
          if (digest != sender_digest) {
            receipt = BuildDistributedFailure(
                DistributedFailureCode::kProtocolMismatch,
                transport.logical_rank(), plan.event_id(), phase);
          } else {
            sam::benchmark::ScopedSampledComputeProbeRegion copy_probe(
                samples, sam::benchmark::ComputeProbeRegion::kPackingCopy,
                route.element_count);
            const auto unpacked = VisitPackedRouteElements(
                panel, task, state->manifest(), ownership,
                route.source_shard_ordinal,
                [&](const auto &, std::size_t staging_offset,
                    std::size_t packed_offset) {
                  staging[staging_offset] = transfer[packed_offset];
                });
            if (unpacked != route.element_count) {
              throw sam::local::InternalFault(
                  "within-block inbound packed route count is stale");
            }
          }
        }
        RetainFirstFailure(&wave_status, receipt);
        ++phase;
      }
    }

      finish_panel_worker();
      if (wave_status.ok() &&
          transport.logical_rank() == panel.destination_logical_rank() &&
          !panel_operation) {
        panel_operation_task_ordinal = panel.task_ordinal();
        panel_operation.emplace(WithinBlockApplyMetadata(
            *state, layer, task, "apply_panels",
            plan.options_.panel_compute_workers == 0
                ? "local_task_panels_including_scatter"
                : "local_task_panels_dispatch_through_join_including_scatter"));
      }
      if (plan.options_.panel_compute_workers == 0) {
        auto panel_status = NoDistributedFailure();
        if (wave_status.ok() &&
            transport.logical_rank() == panel.destination_logical_rank()) {
          try {
            sam::benchmark::ScopedPerformanceRegion arithmetic_profile(
                performance_profile,
                sam::benchmark::PerformanceRegion::
                    kWithinBlockGateArithmetic);
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
            if (plan.options_.test_hooks != nullptr &&
                plan.options_.test_hooks->before_worker != nullptr) {
              plan.options_.test_hooks->before_worker(
                  plan.options_.test_hooks->context,
                  transport.logical_rank(), panel.task_ordinal());
            }
#endif
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
            std::optional<PendingArithmeticDiagnostics>
                arithmetic_diagnostics;
            if (diagnostic_enabled) {
              arithmetic_diagnostics.emplace(
                  PanelArithmeticEventCapacity(panel, task));
            }
            const auto useful_begin =
                diagnostic_enabled ? sam::benchmark::SteadyClockNanoseconds()
                                   : 0;
#endif
            ComputePanel(panel, task, state->manifest(), staging,
                         &transformed,
                         &candidates, plan.options_.worker_cpu_roles != nullptr
                             ? &sam::local::ApplyInputMajorMatrix4ContiguousSerial
                             : &sam::local::ApplyInputMajorMatrix4Contiguous
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
                         ,
                         diagnostic_enabled ? &*arithmetic_diagnostics
                                            : nullptr
#endif
                         );
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
            if (diagnostic_enabled) {
              const auto useful_end =
                  sam::benchmark::SteadyClockNanoseconds();
              arithmetic_diagnostics->RequireComplete();
              RecordDiagnostic(
                  plan.options_.test_hooks,
                  DistributedWithinBlockDiagnosticPhase::kMainUseful,
                  panel.task_ordinal(), 1, panel.output_element_count(),
                  useful_begin, useful_end);
              arithmetic_diagnostics->Flush(plan.options_.test_hooks);
            }
#endif
          } catch (...) {
            if (panel_operation) panel_operation->MarkFailed();
            panel_status = BuildDistributedFailure(
                FailureCodeForCurrentException(), transport.logical_rank(),
                plan.event_id(), phase);
          }
        }
        RetainFirstFailure(&wave_status, panel_status);
        ++phase;
      } else {
        panel_worker_pending = true;
        if (wave_status.ok() &&
            transport.logical_rank() == panel.destination_logical_rank()) {
        const auto *panel_address = &panel;
        const auto *task_address = &task;
        const auto *staging_address = &staging;
        auto *transformed_address = &transformed;
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
        const auto logical_rank = transport.logical_rank();
        if (diagnostic_enabled) {
          panel_worker_task_ordinal = panel.task_ordinal();
        }
#endif
        panel_worker_failure = nullptr;
        panel_worker_timed = false;
        try {
          panel_worker = std::thread(
              [&, panel_address, task_address, staging_address,
               transformed_address
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
               , logical_rank
#endif
               ] {
                try {
                  sam::platform::ApplyOrdinaryWorkerCpuPolicy(
                      plan.options_.worker_cpu_roles,
                      plan.options_.worker_cpu_reservation, 0);
                  sam::benchmark::ScopedComputeProbeWorker worker_probe("panel_worker",
                      plan.options_.worker_cpu_roles ? std::optional<std::size_t>{plan.options_.worker_cpu_roles->worker_cpu(0)} : std::nullopt);
                  sam::benchmark::ObserveLiveAffinity("within_block_panel");
                  if (performance_profile != nullptr) {
                    panel_worker_begin = performance_profile->Now();
                    panel_worker_timed = true;
                  }
                  if (!worker_probe.ready())
                    throw sam::local::InternalFault("compute probe worker affinity failed");
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
                  if (plan.options_.test_hooks != nullptr &&
                      plan.options_.test_hooks->before_worker != nullptr) {
                    plan.options_.test_hooks->before_worker(
                        plan.options_.test_hooks->context, logical_rank,
                        panel_address->task_ordinal());
                  }
#endif
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
                  std::optional<PendingArithmeticDiagnostics>
                      arithmetic_diagnostics;
                  if (diagnostic_enabled) {
                    arithmetic_diagnostics.emplace(
                        PanelArithmeticEventCapacity(*panel_address,
                                                     *task_address));
                  }
                  const auto useful_begin =
                      diagnostic_enabled
                          ? sam::benchmark::SteadyClockNanoseconds()
                          : 0;
#endif
                  ComputePanel(*panel_address, *task_address,
                               state->manifest(), *staging_address,
                               transformed_address,
                               &candidates,
                               plan.options_.worker_cpu_roles != nullptr
                                   ? &sam::local::ApplyInputMajorMatrix4ContiguousSerial
                                   : &sam::local::ApplyInputMajorMatrix4Contiguous
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
                               ,
                               diagnostic_enabled ? &*arithmetic_diagnostics
                                                  : nullptr
#endif
                               );
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
                  if (diagnostic_enabled) {
                    const auto useful_end =
                        sam::benchmark::SteadyClockNanoseconds();
                    arithmetic_diagnostics->RequireComplete();
                    RecordDiagnostic(
                        plan.options_.test_hooks,
                        DistributedWithinBlockDiagnosticPhase::kWorkerUseful,
                        panel_address->task_ordinal(), 1,
                        panel_address->output_element_count(), useful_begin,
                        useful_end);
                    arithmetic_diagnostics->Flush(plan.options_.test_hooks);
                  }
#endif
                } catch (...) {
                  panel_worker_failure = std::current_exception();
                }
                if (performance_profile != nullptr) {
                  panel_worker_end = performance_profile->Now();
                }
              });
        } catch (...) {
          panel_worker_failure = std::current_exception();
        }
      }
      }
      next_staging_slot =
          (next_staging_slot + 1) % plan.options_.panel_slot_count;
    }
    if (prepared_transcript_panel_index !=
        prepared_transcript_panels.size()) {
      RetainFirstFailure(
          &wave_status,
          BuildDistributedFailure(DistributedFailureCode::kProtocolMismatch,
                                  transport.logical_rank(), plan.event_id(),
                                  phase));
    }
    finish_panel_worker();
    if (panel_operation && !wave_status.ok()) panel_operation->MarkFailed();
    panel_operation.reset();
    phase = std::max(
        phase, sam::local::CheckedAdd(
                   {std::size_t{1},
                    sam::local::CheckedMultiply(
                        {prepared_transcript_panels.size(),
                         std::size_t{2}})}));
  } catch (...) {
    if (panel_worker.joinable()) {
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
      const auto join_begin =
          diagnostic_enabled ? sam::benchmark::SteadyClockNanoseconds() : 0;
#endif
      panel_worker.join();
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
      if (diagnostic_enabled) {
        RecordDiagnostic(
            plan.options_.test_hooks,
            DistributedWithinBlockDiagnosticPhase::kJoinWait,
            panel_worker_task_ordinal, 1, 0, join_begin,
            sam::benchmark::SteadyClockNanoseconds());
      }
#endif
    }
    throw;
  }

  auto worker_status = NoDistributedFailure();
  if (wave_status.ok()) {
    try {
    {
      sam::benchmark::ScopedPerformanceRegion local_tasks_profile(
          performance_profile,
          sam::benchmark::PerformanceRegion::kWithinBlockLocalTasks);
      const auto compute_fully_local = [&](const std::size_t task_index,
                                           const std::size_t scratch_slot,
                                           [[maybe_unused]] const bool worker
                                           ) {
        std::optional<sam::benchmark::NativeOperationScope> apply_operation;
        if (!worker) {
          const auto &task =
              layer.TaskInCanonicalOrder(plan.task_ordinals_[task_index]);
          if (HasLocalApplyCandidate(*state, task, candidates)) {
            apply_operation.emplace(WithinBlockApplyMetadata(
                *state, layer, task, "apply", "local_fully_local_task"));
          }
        }
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
        if (plan.options_.test_hooks != nullptr &&
            plan.options_.test_hooks->before_worker != nullptr) {
          plan.options_.test_hooks->before_worker(
              plan.options_.test_hooks->context, state->logical_rank(),
              plan.task_ordinals_[task_index]);
        }
        std::optional<PendingArithmeticDiagnostics> arithmetic_diagnostics;
        if (diagnostic_enabled) {
          const auto &diagnostic_task =
              layer.TaskInCanonicalOrder(plan.task_ordinals_[task_index]);
          const auto *diagnostic_staging =
              scratch_slot < staging_slots.size()
                  ? &staging_slots[scratch_slot]
                  : nullptr;
          const auto *diagnostic_transformed =
              scratch_slot < transformed_slots.size()
                  ? &transformed_slots[scratch_slot]
                  : nullptr;
          arithmetic_diagnostics.emplace(FullyLocalArithmeticEventCapacity(
              *state, diagnostic_task, plan.task_ordinals_[task_index],
              plan.panels_, diagnostic_staging, diagnostic_transformed));
        }
        const auto useful_begin =
            diagnostic_enabled ? sam::benchmark::SteadyClockNanoseconds() : 0;
#endif
        ComputeFullyLocalTask(
            *state,
            layer.TaskInCanonicalOrder(plan.task_ordinals_[task_index]),
            ownership, plan.task_ordinals_[task_index], plan.panels_,
            scratch_slot < staging_slots.size()
                ? &staging_slots[scratch_slot]
                : nullptr,
            scratch_slot < transformed_slots.size()
                ? &transformed_slots[scratch_slot]
                : nullptr,
            &candidates,
            plan.options_.worker_cpu_roles != nullptr
                ? &sam::local::ApplyInputMajorMatrix4ContiguousSerial
                : &sam::local::ApplyInputMajorMatrix4Contiguous
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
            ,
            diagnostic_enabled ? &*arithmetic_diagnostics : nullptr
#endif
            );
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
        if (diagnostic_enabled) {
          const auto useful_end = sam::benchmark::SteadyClockNanoseconds();
          arithmetic_diagnostics->RequireComplete();
          const auto &task =
              layer.TaskInCanonicalOrder(plan.task_ordinals_[task_index]);
          RecordDiagnostic(
              plan.options_.test_hooks,
              worker ? DistributedWithinBlockDiagnosticPhase::kWorkerUseful
                     : DistributedWithinBlockDiagnosticPhase::kMainUseful,
              plan.task_ordinals_[task_index], 1,
              LocalTaskElementCount(*state, task), useful_begin, useful_end);
          arithmetic_diagnostics->Flush(plan.options_.test_hooks);
        }
#endif
      };
      if (plan.options_.fully_local_workers == 0) {
        for (std::size_t task_index = 0;
             task_index < plan.task_ordinals_.size(); ++task_index) {
          if (plan.task_is_fully_local_[task_index]) {
            compute_fully_local(task_index, 0, false);
          }
        }
      } else {
        std::size_t task_begin = 0;
        while (task_begin < plan.task_ordinals_.size()) {
          // The validated execution policy admits at most one local worker.
          // Its scope stays on the main thread while the main task is nested.
          std::optional<sam::benchmark::NativeOperationScope> worker_operation;
          std::vector<std::thread> workers;
          std::vector<std::exception_ptr> failures;
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
          std::vector<std::size_t> worker_task_ordinals;
#endif
          workers.reserve(plan.options_.fully_local_workers);
          failures.resize(plan.options_.fully_local_workers);
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
          if (diagnostic_enabled) {
            worker_task_ordinals.reserve(plan.options_.fully_local_workers);
          }
#endif
          std::size_t launched = 0;
          for (; task_begin < plan.task_ordinals_.size() &&
                 launched < plan.options_.fully_local_workers;
               ++task_begin) {
            if (!plan.task_is_fully_local_[task_begin]) continue;
            const auto slot = launched++;
            const auto &task =
                layer.TaskInCanonicalOrder(plan.task_ordinals_[task_begin]);
            if (HasLocalApplyCandidate(*state, task, candidates)) {
              worker_operation.emplace(WithinBlockApplyMetadata(
                  *state, layer, task, "apply_worker_dispatch_join",
                  "local_fully_local_task_dispatch_through_join"));
            }
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
            if (diagnostic_enabled) {
              worker_task_ordinals.push_back(plan.task_ordinals_[task_begin]);
            }
#endif
            workers.emplace_back([&, task_begin, slot] {
              try {
                sam::platform::ApplyOrdinaryWorkerCpuPolicy(
                    plan.options_.worker_cpu_roles,
                    plan.options_.worker_cpu_reservation, slot);
                sam::benchmark::ScopedComputeProbeWorker worker_probe(
                    "fully_local_worker",
                    plan.options_.worker_cpu_roles ? std::optional<std::size_t>{plan.options_.worker_cpu_roles->worker_cpu(slot)} : std::nullopt);
                sam::benchmark::ObserveLiveAffinity("within_block_local");
                if (!worker_probe.ready())
                  throw sam::local::InternalFault("compute probe worker affinity failed");
                compute_fully_local(task_begin, slot, true);
              } catch (...) {
                failures[slot] = std::current_exception();
              }
            });
          }
          while (task_begin < plan.task_ordinals_.size() &&
                 !plan.task_is_fully_local_[task_begin]) {
            ++task_begin;
          }
          std::exception_ptr main_failure;
          if (task_begin < plan.task_ordinals_.size()) {
            try {
              compute_fully_local(task_begin++,
                                  plan.options_.fully_local_workers, false);
            } catch (...) {
              main_failure = std::current_exception();
            }
          }
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
          if (diagnostic_enabled) {
            for (std::size_t worker_index = 0; worker_index < workers.size();
                 ++worker_index) {
              const auto join_begin =
                  sam::benchmark::SteadyClockNanoseconds();
              workers[worker_index].join();
              RecordDiagnostic(
                  plan.options_.test_hooks,
                  DistributedWithinBlockDiagnosticPhase::kJoinWait,
                  worker_task_ordinals[worker_index], 1, 0, join_begin,
                  sam::benchmark::SteadyClockNanoseconds());
            }
          } else {
            for (auto &worker : workers) worker.join();
          }
#else
          for (auto &worker : workers) worker.join();
#endif
          if (worker_operation) {
            if (failures.front() != nullptr) worker_operation->MarkFailed();
            worker_operation.reset();
          }
          if (main_failure != nullptr) std::rethrow_exception(main_failure);
          for (const auto &failure : failures) {
            if (failure != nullptr) std::rethrow_exception(failure);
          }
        }
      }
    }
    {
      sam::benchmark::ScopedPerformanceRegion candidate_validation_profile(
          performance_profile,
          sam::benchmark::PerformanceRegion::
              kWithinBlockCandidateValidation);
      for (auto &candidate : candidates) {
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
        const auto validation_begin =
            diagnostic_enabled ? sam::benchmark::SteadyClockNanoseconds() : 0;
#endif
        replacements.emplace_back(
            *state, DistributedLayerWaveReplacementInput{
                        candidate.shard_id, std::move(candidate.payload),
                        std::move(candidate.reservation)});
        candidate.checksum = replacements.back().checksum;
        candidate.validated = true;
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
        if (diagnostic_enabled) {
          const auto validation_end =
              sam::benchmark::SteadyClockNanoseconds();
          const auto &logical = state->manifest()[candidate.manifest_ordinal];
          RecordDiagnostic(
              plan.options_.test_hooks,
              DistributedWithinBlockDiagnosticPhase::kCandidateValidation,
              CanonicalTaskOrdinalForBlock(
                  layer, plan.task_ordinals_, logical.block_id()),
              1, replacements.back().payload.size(), validation_begin, validation_end);
        }
#endif
      }
    }
    } catch (...) {
      worker_status = BuildDistributedFailure(
          FailureCodeForCurrentException(), transport.logical_rank(),
          plan.event_id(), phase);
    }
  }
  RetainFirstFailure(&wave_status, worker_status);
  const auto wave_terminal_status =
      !wave_status.ok() &&
              wave_status.logical_rank() == transport.logical_rank()
          ? BuildDistributedFailure(
                wave_status.code(), transport.logical_rank(),
                plan.event_id(), phase)
          : NoDistributedFailure();
  const auto wave_terminal_key = PhaseKey(transport, plan, phase++);
  RequireAgreedSuccess(
      wave_terminal_status,
      transport.Agree(wave_terminal_key, wave_terminal_status));

  std::vector<std::uint64_t> local_words;
  std::vector<std::uint64_t> gathered;
  std::vector<std::uint64_t> checksums;
  {
  sam::benchmark::ScopedPerformanceRegion metadata_profile(
      performance_profile,
      sam::benchmark::PerformanceRegion::kWithinBlockMetadata);
  auto metadata_preparation = NoDistributedFailure();
  try {
    local_words.assign(
        sam::local::CheckedMultiply(
            {state->manifest().size(), std::size_t{2}}),
        0);
    for (const auto &candidate : candidates) {
      if (!candidate.validated) {
        throw sam::local::InternalFault(
            "within-block candidate checksum was not validated");
      }
      local_words[2 * candidate.manifest_ordinal] = 1;
      local_words[2 * candidate.manifest_ordinal + 1] =
          candidate.checksum;
    }
    for (std::size_t ordinal = 0; ordinal < state->manifest().size();
         ++ordinal) {
      if (state->manifest()[ordinal].owner_rank() == state->logical_rank() &&
          std::find(plan.replaced_block_ids_.begin(),
                    plan.replaced_block_ids_.end(),
                    state->manifest()[ordinal].block_id()) ==
              plan.replaced_block_ids_.end()) {
        local_words[2 * ordinal] = 1;
        local_words[2 * ordinal + 1] = state->manifest()[ordinal].checksum();
      }
    }
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
    if (plan.options_.test_hooks != nullptr &&
        plan.options_.test_hooks->mutate_checksum_words != nullptr) {
      plan.options_.test_hooks->mutate_checksum_words(
          plan.options_.test_hooks->context, transport.logical_rank(),
          &local_words);
    }
#endif
  } catch (...) {
    metadata_preparation = BuildDistributedFailure(
        FailureCodeForCurrentException(), transport.logical_rank(),
        plan.event_id(), phase);
  }
  const auto metadata_preparation_key = PhaseKey(transport, plan, phase++);
  RequireAgreedSuccess(
      metadata_preparation,
      transport.Agree(metadata_preparation_key, metadata_preparation));

  auto metadata_status = NoDistributedFailure();
  try {
    gathered = transport.ExchangeFixedWords(
        PhaseKey(transport, plan, phase++), local_words,
        local_words.size());
  } catch (...) {
    metadata_status = BuildDistributedFailure(
        FailureCodeForCurrentException(), transport.logical_rank(),
        plan.event_id(), phase);
  }
  const auto metadata_terminal_key = PhaseKey(transport, plan, phase++);
  RequireAgreedSuccess(metadata_status,
                       transport.Agree(metadata_terminal_key, metadata_status));

  auto decode_status = NoDistributedFailure();
  try {
    checksums.assign(state->manifest().size(), 0);
    const auto words_per_rank = local_words.size();
    if (gathered.size() !=
        sam::local::CheckedMultiply({state->world_size(), words_per_rank})) {
      throw sam::local::InternalFault(
          "within-block checksum metadata size is invalid");
    }
    for (std::size_t ordinal = 0; ordinal < state->manifest().size();
         ++ordinal) {
      const auto owner = state->manifest()[ordinal].owner_rank();
      for (std::size_t rank = 0; rank < state->world_size(); ++rank) {
        const auto valid = gathered[rank * words_per_rank + 2 * ordinal];
        if (valid != (rank == owner ? 1U : 0U)) {
          throw sam::local::InternalFault(
              "within-block checksum metadata owner is invalid");
        }
      }
      checksums[ordinal] =
          gathered[owner * words_per_rank + 2 * ordinal + 1];
    }
  } catch (...) {
    decode_status = BuildDistributedFailure(
        FailureCodeForCurrentException(), transport.logical_rank(),
        plan.event_id(), phase);
  }
  const auto decode_key = PhaseKey(transport, plan, phase++);
  RequireAgreedSuccess(decode_status,
                       transport.Agree(decode_key, decode_status));
  }

  std::optional<DistributedLayerWaveTransaction> transaction;
  {
  sam::benchmark::ScopedPerformanceRegion transaction_profile(
      performance_profile,
      sam::benchmark::PerformanceRegion::kWithinBlockTransaction);
  auto transaction_status = NoDistributedFailure();
  try {
    transaction.emplace(DistributedLayerWaveTransaction::AssembleOwned(
        *state, plan.replaced_block_ids_, std::move(replacements), checksums,
        plan.wave_fingerprint_, ledger));
  } catch (...) {
    transaction_status = BuildDistributedFailure(
        FailureCodeForCurrentException(), transport.logical_rank(),
        plan.event_id(), phase);
  }
  const auto transaction_key = PhaseKey(transport, plan, phase++);
  RequireAgreedSuccess(transaction_status,
                       transport.Agree(transaction_key, transaction_status));
  }
  sam::benchmark::ScopedPerformanceRegion commit_profile(
      performance_profile,
      sam::benchmark::PerformanceRegion::kWithinBlockCommit);
  CommitDistributedLayerWaveTransaction(
      state, std::move(*transaction), transport, plan.event_id());
}

}  // namespace sam::distributed
