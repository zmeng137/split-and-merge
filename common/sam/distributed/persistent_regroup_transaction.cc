#include "distributed/persistent_regroup_transaction.h"
#include "distributed/persistent_regroup_operations.h"
#include "distributed/regroup_svd_event.h"
#include "distributed/persistent_matrix_compatibility.h"
#include "distributed/persistent_tensor_packing.h"
#include "benchmark/compute_probe.h"
#include "benchmark/native_operation_profile.h"

#include "distributed/distributed_product_state_bootstrap.h"
#include "distributed/matrix_view_plan.h"
#include "distributed/persistent_factorization_slice.h"
#include "distributed/persistent_matrix_redistribution.h"
#include "distributed/persistent_mps_state_bridge.h"
#include "distributed/persistent_tensor_merge.h"
#include "local/local_errors.h"
#include "local/regrouping_plan.h"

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
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <type_traits>
#include <vector>

namespace sam::distributed {

namespace detail {
// This builder is defined in the transaction TU only. The private seal owns
// the finished payload from the checksum agreement through candidate adoption.
class PersistentRegroupStateBuilder {
 public:
  using Payload = DistributedBlockMps::ValidatedRegroupPayload;
  using Shard = DistributedBlockMps::ValidatedRegroupShardInput;
  static Payload Seal(LeasedBuffer<sam::Complex> payload,
                      const LogicalTensorShard& identity,
                      const std::shared_ptr<sam::local::MemoryLedger>& ledger) {
    return DistributedBlockMps::SealRegroupPayload(std::move(payload), identity, ledger);
  }
  static DistributedBlockMps Create(
      DistributedPartitionIdentityInput partition, std::uint64_t generation,
      std::size_t rank, std::size_t world, std::vector<LogicalTensorShard> manifest,
      std::vector<Shard> payloads,
      std::vector<LeasedDistributedSchmidtBondInput> bonds,
      const std::shared_ptr<sam::local::MemoryLedger>& ledger) {
    return DistributedBlockMps::CreateFormalSealed(
        std::move(partition), generation, rank, world, std::move(manifest),
        std::move(payloads), std::move(bonds), ledger);
  }
};
}  // namespace detail

#ifdef SAM_PERSISTENT_REGROUP_TRANSACTION_TEST_HOOKS
namespace test_support {
namespace {
thread_local PersistentRegroupTransactionFaultProbe g_fault_probe = nullptr;
}  // namespace

void SetPersistentRegroupTransactionFaultProbe(
    PersistentRegroupTransactionFaultProbe probe) noexcept {
  g_fault_probe = probe;
}

void FirePersistentRegroupTransactionFaultProbe(
    PersistentRegroupTransactionFaultPoint point,
    std::size_t operation_index) {
  if (g_fault_probe != nullptr) g_fault_probe(point, operation_index);
}

}  // namespace test_support
#endif

namespace {

constexpr std::uint64_t kTransactionEvent =
    UINT64_C(0x5052475250545831);
constexpr std::uint64_t kMergeEventBase =
    UINT64_C(0x5052474d45524700);
constexpr std::uint64_t kRelayoutAgreementEvent =
    UINT64_C(0x505247524c594131);
constexpr std::uint64_t kRelayoutDataEvent =
    UINT64_C(0x505247524c594431);
constexpr std::uint64_t kRelayoutDecisionEvent =
    UINT64_C(0x505247524c594332);
constexpr std::uint64_t kPlacementEvent =
    UINT64_C(0x505247504c414331);
constexpr std::uint64_t kOperationPreparationEvent =
    UINT64_C(0x5052474f50525031);
constexpr std::size_t kPlacementWorkspaceBaseBytes = 1U << 20;
constexpr std::size_t kPlacementWorkspaceBytesPerRank = 1U << 16;

std::uint64_t Nonzero(std::uint64_t value) noexcept {
  return value == 0 ? UINT64_C(1) : value;
}

void HashWord(std::uint64_t *hash, std::uint64_t word) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    *hash ^= (word >> shift) & UINT64_C(0xff);
    *hash *= UINT64_C(1099511628211);
  }
}

std::uint64_t EvidenceFingerprint(const RegroupSvdEvidence &value) noexcept {
  std::uint64_t hash = UINT64_C(14695981039346656037);
  HashWord(&hash, value.event_index);
  HashWord(&hash, value.full_rank);
  HashWord(&hash, value.retained_rank);
  std::uint64_t weight = 0;
  static_assert(sizeof(weight) == sizeof(value.relative_discarded_weight));
  std::memcpy(&weight, &value.relative_discarded_weight, sizeof(weight));
  HashWord(&hash, weight);
  HashWord(&hash, value.tolerance_satisfied ? 1 : 0);
  HashWord(&hash, value.hit_rank_cap ? 1 : 0);
  HashWord(&hash, value.diagnostics_measured ? 1 : 0);
  return Nonzero(hash);
}

DistributedFailureRecord FailureForCurrentException(
    const CollectiveTransport &transport, std::uint64_t event,
    std::size_t phase) noexcept {
  try {
    throw;
  } catch (const sam::local::ResourceLimit &) {
    return BuildDistributedFailure(DistributedFailureCode::kResource,
                                   transport.logical_rank(),
                                   event, phase);
  } catch (const std::bad_alloc &) {
    return BuildDistributedFailure(DistributedFailureCode::kResource,
                                   transport.logical_rank(),
                                   event, phase);
  } catch (const sam::local::NumericalFailure &) {
    return BuildDistributedFailure(DistributedFailureCode::kNonFinite,
                                   transport.logical_rank(),
                                   event, phase);
  } catch (const sam::local::LocalInputError &) {
    return BuildDistributedFailure(DistributedFailureCode::kShape,
                                   transport.logical_rank(),
                                   event, phase);
  } catch (...) {
    return BuildDistributedFailure(DistributedFailureCode::kBackend,
                                   transport.logical_rank(),
                                   event, phase);
  }
}

std::string FailureMessage(const char *base,
                           const DistributedFailureRecord &failure,
                           const char *local_detail) {
  std::string message = base;
  message += ": logical_rank=" + std::to_string(failure.logical_rank());
  message += " event=" + std::to_string(failure.event_id());
  message += " phase=" + std::to_string(failure.phase_ordinal());
  if (local_detail != nullptr) message += ": " + std::string(local_detail);
  return message;
}

[[noreturn]] void ThrowFailure(const DistributedFailureRecord &failure,
                               const char *local_detail = nullptr) {
  switch (failure.code()) {
    case DistributedFailureCode::kResource:
      throw sam::local::ResourceLimit(
          FailureMessage("persistent regroup transaction resource failure",
                         failure, local_detail));
    case DistributedFailureCode::kNonFinite:
      throw sam::local::NumericalFailure(
          FailureMessage("persistent regroup transaction numerical failure",
                         failure, local_detail));
    case DistributedFailureCode::kShape:
    case DistributedFailureCode::kProtocolMismatch:
      throw sam::local::LocalInputError(
          FailureMessage("persistent regroup transaction protocol failure",
                         failure, local_detail));
    case DistributedFailureCode::kBackend:
    case DistributedFailureCode::kTransportFatal:
      throw sam::local::InternalFault(
          FailureMessage("persistent regroup transaction backend failure",
                         failure, local_detail));
    case DistributedFailureCode::kNone:
      break;
  }
  throw sam::local::InternalFault(
      "persistent regroup transaction has an invalid failure record");
}

template <typename Function>
void AgreedForEvent(CollectiveTransport &transport, std::uint64_t schedule,
                    std::uint64_t event, std::uint64_t generation,
                    std::size_t phase, Function &&function) {
  auto status = NoDistributedFailure();
  std::exception_ptr local_exception;
  try {
    std::forward<Function>(function)();
  } catch (...) {
    local_exception = std::current_exception();
    status = FailureForCurrentException(transport, event, phase);
  }
  const auto key = BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(), schedule, event, phase,
       generation});
  const auto shared = transport.Agree(key, status);
  if (shared.ok()) return;
  if (transport.logical_size() == 1 && local_exception != nullptr) {
    std::rethrow_exception(local_exception);
  }
  if (local_exception != nullptr) {
    try {
      std::rethrow_exception(local_exception);
    } catch (const sam::local::LocalInputError &error) {
      ThrowFailure(shared, error.what());
    } catch (...) {
    }
  }
  ThrowFailure(shared);
}

template <typename Function>
void Agreed(CollectiveTransport &transport, std::uint64_t schedule,
            std::uint64_t generation, std::size_t phase,
            Function &&function) {
  AgreedForEvent(transport, schedule, kTransactionEvent, generation, phase,
                 std::forward<Function>(function));
}

std::vector<std::size_t> CanonicalRanks(std::size_t size) {
  std::vector<std::size_t> ranks(size);
  std::iota(ranks.begin(), ranks.end(), std::size_t{0});
  return ranks;
}

std::array<std::size_t, 2> BalancedGrid(std::size_t size) {
  std::size_t rows = static_cast<std::size_t>(
      std::sqrt(static_cast<long double>(size)));
  while (rows > 1 && size % rows != 0) --rows;
  return {rows, size / rows};
}

std::size_t CeilDivide(std::size_t value, std::size_t divisor) {
  return 1 + (value - 1) / divisor;
}

void ValidatePersistentRegroupOrdinalBounds(
    std::size_t source_block_count, std::size_t refinement_count) {
  constexpr auto maximum = std::numeric_limits<std::size_t>::max();
  static_assert(maximum >= 5002);
  // Every split evidence ordinal is below refinement_count - source blocks.
  // Every target is placed once and otherwise merges count - 1 times, so the
  // operation index never exceeds refinement_count. Independent event
  // namespaces use injective 2-, 6-, and 8-phase strides.
  if (refinement_count < source_block_count ||
      source_block_count > maximum - std::size_t{2000} ||
      refinement_count >
          (maximum - std::size_t{1}) / std::size_t{2} ||
      refinement_count >
          (maximum - std::size_t{5}) / std::size_t{6} ||
      refinement_count >
          (maximum - std::size_t{7}) / std::size_t{8}) {
    throw sam::local::ResourceLimit(
        "persistent regroup dynamic phase ordinal overflow");
  }
}

struct PlacementCapacities final {
  std::vector<std::size_t> resident;
  std::vector<std::size_t> workspace;
  std::vector<std::size_t> total;
};

std::size_t PlacementWorkspaceGuardBytes(std::size_t logical_size) {
  return sam::local::CheckedAdd(
      {kPlacementWorkspaceBaseBytes,
       sam::local::CheckedMultiply(
           {logical_size, kPlacementWorkspaceBytesPerRank})});
}

std::size_t PeakRelayoutMatrixResidentBytes(
    const TensorShape &shape, std::size_t active_count) {
  const auto &tensor = shape.extents();
  return sam::local::CheckedMultiply(
      {CeilDivide(tensor[1], active_count), tensor[0], tensor[2],
       sizeof(sam::Complex)});
}

// Relayout distributes the physical axis, just like persistent MPS storage.
// Putting a unit boundary bond on a balanced matrix grid leaves half its ranks
// empty and can double the per-rank bridge, despite adequate aggregate memory.
std::shared_ptr<const MatrixViewPlanV1> RelayoutView(
    const PersistentTensorLayoutV1 &layout,
    const std::vector<std::size_t> &ranks) {
  const auto &shape = layout.global_shape().extents();
  const auto bits = layout.identity().ordered_physical_sites().size();
  const auto value = BuildMatrixViewPlanV1(
      layout,
      {layout.fingerprint(), layout.identity().generation(),
       layout.identity().fingerprint(),
       {{MatrixIndexComponentKind::kPhysicalBitRange, 0, bits}},
       {{MatrixIndexComponentKind::kLeftBond, 0, 0},
        {MatrixIndexComponentKind::kRightBond, 0, 0}},
       {ranks.size(), 1},
       {CeilDivide(shape[1], ranks.size()),
        sam::local::CheckedMultiply({shape[0], shape[2]})}, ranks});
  return std::make_shared<const MatrixViewPlanV1>(value);
}

std::vector<std::size_t> ResidentAffinityBytes(
    const PersistentTensorLayoutV1 &layout, std::size_t logical_size) {
  std::vector<std::size_t> affinity(logical_size, 0);
  for (std::size_t rank = 0; rank < logical_size; ++rank) {
    const auto count = PersistentLocalTensorTileCount(layout, rank);
    for (std::size_t tile = 0; tile < count; ++tile) {
      const auto range = PersistentLocalTensorTileAt(layout, rank, tile);
      affinity[rank] = sam::local::CheckedAdd(
          {affinity[rank],
           sam::local::CheckedMultiply(
               {range.element_count, sizeof(sam::Complex)})});
    }
  }
  return affinity;
}

std::vector<PersistentTensorPlacementSourceRange> ResidentSourceRanges(
    const PersistentTensorLayoutV1 &layout, std::size_t logical_size) {
  std::vector<PersistentTensorPlacementSourceRange> ranges;
  ranges.reserve(layout.total_tile_count());
  for (std::size_t rank = 0; rank < logical_size; ++rank) {
    const auto count = PersistentLocalTensorTileCount(layout, rank);
    for (std::size_t tile = 0; tile < count; ++tile) {
      const auto range = PersistentLocalTensorTileAt(layout, rank, tile);
      ranges.push_back({rank, range.begin, range.extent});
    }
  }
  return ranges;
}

std::vector<std::size_t> PlacementRankOrder(
    const PersistentTensorLayoutV1 &source, std::size_t logical_size) {
  std::vector<bool> seen(logical_size, false);
  std::vector<std::size_t> ranks;
  ranks.reserve(logical_size);
  for (const auto rank : source.rank_order()) {
    if (rank >= logical_size || seen[rank]) {
      throw sam::local::LocalInputError(
          "persistent placement source rank order is invalid");
    }
    seen[rank] = true;
    ranks.push_back(rank);
  }
  for (std::size_t rank = 0; rank < logical_size; ++rank) {
    if (!seen[rank]) ranks.push_back(rank);
  }
  return ranks;
}

bool SameTensorShape(const TensorShape &left,
                     const TensorShape &right) noexcept {
  return left.scalar_type() == right.scalar_type() &&
         left.extents() == right.extents();
}

bool SamePlacementGeometry(const PersistentTensorLayoutV1 &left,
                           const PersistentTensorLayoutV1 &right) noexcept {
  return SameTensorShape(left.global_shape(), right.global_shape()) &&
         left.tile_shape() == right.tile_shape() &&
         left.process_grid() == right.process_grid() &&
         left.process_group_id() == right.process_group_id() &&
         left.rank_order() == right.rank_order();
}

PlacementCapacities GatherPlacementCapacities(
    const CollectiveReplicatedRegroupOptions &options,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    std::uint64_t schedule, std::uint64_t source_generation,
    std::size_t operation_index) {
  const auto phase =
      sam::local::CheckedMultiply({operation_index, std::size_t{6}});
  std::optional<FixedMetadataWords> local_words;
  AgreedForEvent(transport, schedule, kPlacementEvent, source_generation,
                 phase, [&] {
           const auto headroom = ledger->available_headroom();
           const auto charged = sam::local::CheckedAdd(
               {ledger->resident_bytes(), ledger->workspace_bytes()});
           const auto option_total =
               charged >= options.memory_bytes_per_rank
                   ? 0
                   : options.memory_bytes_per_rank - charged;
           const auto available_total =
               headroom.available_total_bytes.has_value()
                   ? std::min(option_total,
                              *headroom.available_total_bytes)
                   : option_total;
           local_words.emplace(FixedMetadataWords{
               static_cast<std::uint64_t>(
                   headroom.available_resident_bytes),
               static_cast<std::uint64_t>(
                   headroom.available_workspace_bytes),
               static_cast<std::uint64_t>(available_total)});
         });
  const auto key = BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(), schedule, kPlacementEvent,
       phase + 1, source_generation});
  const auto gathered =
      transport.ExchangeFixedWords(key, *local_words, 3);

  std::optional<PlacementCapacities> capacities;
  AgreedForEvent(transport, schedule, kPlacementEvent, source_generation,
                 phase + 2, [&] {
           const auto expected = sam::local::CheckedMultiply(
               {transport.logical_size(), std::size_t{3}});
           if (gathered.size() != expected) {
             throw sam::local::LocalInputError(
                 "persistent placement capacity exchange width is invalid");
           }
           capacities.emplace();
           capacities->resident.reserve(transport.logical_size());
           capacities->workspace.reserve(transport.logical_size());
           capacities->total.reserve(transport.logical_size());
           for (std::size_t rank = 0; rank < transport.logical_size();
                ++rank) {
             const auto base = 3 * rank;
             for (std::size_t field = 0; field < 3; ++field) {
               if (gathered[base + field] >
                   static_cast<std::uint64_t>(
                       std::numeric_limits<std::size_t>::max())) {
                 throw sam::local::ResourceLimit(
                     "persistent placement capacity exceeds size_t");
               }
             }
             capacities->resident.push_back(
                 static_cast<std::size_t>(gathered[base]));
             capacities->workspace.push_back(
                 static_cast<std::size_t>(gathered[base + 1]));
             capacities->total.push_back(
                 static_cast<std::size_t>(gathered[base + 2]));
           }
         });
  return std::move(*capacities);
}

PersistentTensorPlacementRequest BuildProductionPlacementRequest(
    const PersistentTensorLayoutV1 &source,
    PlacementCapacities capacities, std::size_t logical_size) {
  auto ranks = PlacementRankOrder(source, logical_size);
  std::vector<std::size_t> no_fixed_stage(logical_size, 0);
  std::vector<std::size_t> resident_stage(logical_size + 1, 0);
  std::vector<std::size_t> workspace_stage(logical_size + 1, 0);
  const auto workspace_guard = PlacementWorkspaceGuardBytes(logical_size);
  for (std::size_t active = 1; active <= logical_size; ++active) {
    resident_stage[active] = PeakRelayoutMatrixResidentBytes(
        source.global_shape(), active);
  }
  PersistentTensorPlacementRequest request{
      source.identity(),
      source.global_shape(),
      source.process_group_id(),
      std::move(ranks),
      std::move(capacities.total),
      std::move(no_fixed_stage),
      source.global_shape().byte_count(),
      source.rank_order().size() > 1,
      true};
  request.per_rank_affinity_bytes =
      ResidentAffinityBytes(source, logical_size);
  request.per_rank_source_ranges =
      ResidentSourceRanges(source, logical_size);
  request.per_rank_available_resident_bytes =
      std::move(capacities.resident);
  request.per_rank_available_workspace_bytes =
      std::move(capacities.workspace);
  request.per_active_rank_resident_stage_bytes =
      std::move(resident_stage);
  request.per_active_rank_workspace_stage_bytes =
      std::move(workspace_stage);
  request.all_rank_workspace_stage_bytes = workspace_guard;
  request.rank_count_policy =
      PersistentRankCountPolicy::kMinimizeCommunication;
  request.partition_policy =
      PersistentTensorPartitionPolicy::kPhysicalAxisOnly;
  return request;
}

std::array<std::size_t, 2> SquareSvdTile(
    const std::array<std::size_t, 2> &matrix,
    const std::array<std::size_t, 2> &grid) {
  // Netlib ScaLAPACK PZGESVD requires the same block size on both matrix
  // axes.  Its workspace also grows with that block size, so letting a short
  // 512-row axis select a 512x512 tile creates a gigabyte-scale temporary for
  // wide regroup matrices.  Cap the tile while preserving the smaller-axis
  // and process-grid bounds.
  constexpr std::size_t kMaximumPzgesvdTile = 128;
  const std::size_t block =
      std::min({kMaximumPzgesvdTile, CeilDivide(matrix[0], grid[0]),
                CeilDivide(matrix[1], grid[1])});
  return {block, block};
}

#ifdef SAM_PERSISTENT_REGROUP_TRANSACTION_TEST_HOOKS
std::array<std::size_t, 2> PersistentRegroupSvdTileForTestImpl(
    const std::array<std::size_t, 2> &matrix,
    const std::array<std::size_t, 2> &grid) {
  return SquareSvdTile(matrix, grid);
}
#endif

void ValidateKernelLayout(const std::optional<RegroupKernelLayout>& kernel,
                          std::size_t rank_count, bool square_tile) {
  if (!kernel) return;
  const auto& grid = kernel->process_grid;
  const auto& tile = kernel->tile;
  if (grid[0] == 0 || grid[1] == 0 || tile[0] == 0 || tile[1] == 0 ||
      sam::local::CheckedMultiply({grid[0], grid[1]}) != rank_count ||
      (square_tile && tile[0] != tile[1])) {
    throw sam::local::LocalInputError("regroup kernel layout is invalid");
  }
}

std::shared_ptr<const MatrixViewPlanV1> SplitView(
    const PersistentTensorLayoutV1 &layout, std::size_t cut,
    const std::vector<std::size_t> &ranks,
    const std::optional<RegroupKernelLayout>& kernel_layout) {
  ValidateKernelLayout(kernel_layout, ranks.size(), true);
  const auto bits = layout.identity().ordered_physical_sites().size();
  const auto shape = layout.global_shape().extents();
  if (cut == 0 || cut >= bits) {
    throw sam::local::LocalInputError(
        "persistent regroup split cut is outside its source block");
  }
  const std::array<std::size_t, 2> matrix{
      sam::local::CheckedMultiply(
          {shape[0], sam::local::CheckedPowerOfTwo(cut)}),
      sam::local::CheckedMultiply(
          {sam::local::CheckedPowerOfTwo(bits - cut), shape[2]})};
  const auto grid = kernel_layout ? kernel_layout->process_grid
                                  : BalancedGrid(ranks.size());
  const auto tile = kernel_layout ? kernel_layout->tile
                                  : SquareSvdTile(matrix, grid);
  const auto view = BuildMatrixViewPlanV1(
      layout,
      {layout.fingerprint(), layout.identity().generation(),
       layout.identity().fingerprint(),
       {{MatrixIndexComponentKind::kLeftBond, 0, 0},
        {MatrixIndexComponentKind::kPhysicalBitRange, 0, cut}},
       {{MatrixIndexComponentKind::kPhysicalBitRange, cut, bits - cut},
        {MatrixIndexComponentKind::kRightBond, 0, 0}},
       grid, tile, ranks});
  return std::make_shared<const MatrixViewPlanV1>(view);
}

using Fragment = PersistentRegroupFragment;

struct RegroupOperationContext {
  std::uint64_t schedule = 0;
  std::uint64_t generation = 0;
};

RegroupOperationContext PrepareFragmentOperation(
    const Fragment& fragment, std::size_t operation_index,
    CollectiveTransport& transport) {
  RegroupOperationContext context;
  AgreedForEvent(transport, transport.process_group_fingerprint(),
                 kOperationPreparationEvent, 0, operation_index, [&] {
    const auto& layout = fragment.Layout();
    context = {layout.identity().partition_fingerprint(),
               layout.identity().generation()};
  });
  return context;
}

struct Boundary final {
  explicit Boundary(LeasedBuffer<double> input) : values(std::move(input)) {}
  Boundary(Boundary &&) noexcept = default;
  Boundary &operator=(Boundary &&) noexcept = default;
  Boundary(const Boundary &) = delete;
  Boundary &operator=(const Boundary &) = delete;
  LeasedBuffer<double> values;
};

Boundary CopyBoundary(
    const std::vector<double> &values,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  LeasedBuffer<double> copy(ledger, values.size());
  std::copy(values.begin(), values.end(), copy.begin());
  return Boundary(std::move(copy));
}

std::shared_ptr<const MatrixViewPlanV1> MergeView(
    const PersistentTensorLayoutV1 &layout, int kind,
    std::size_t left_bits, std::array<std::size_t, 2> grid,
    std::array<std::size_t, 2> tile,
    const std::vector<std::size_t> &ranks);

PersistentDistributedTensor RelayoutFragment(
    Fragment source_fragment,
    const PersistentTensorLayoutV1 &planned_target_layout,
    std::size_t workspace_guard_bytes,
    std::size_t matrix_resident_bound_bytes,
    std::size_t operation_index,
    const CollectiveReplicatedRegroupOptions &options,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    std::uint64_t schedule, std::uint64_t source_generation) {
  std::optional<PersistentDistributedTensorView> source;
  std::shared_ptr<const PersistentTensorLayoutV1> target_layout;
  std::shared_ptr<const MatrixViewPlanV1> source_view;
  std::shared_ptr<const MatrixViewPlanV1> target_view;
  std::optional<PersistentMatrixRedistributionPlan> source_plan;
  std::optional<PersistentMatrixRedistributionPlan> target_plan;
  FixedMetadataWords local_decision;
  bool same_geometry = false;
  std::uint64_t successor_generation = 0;
  const auto agreement_phase =
      sam::local::CheckedMultiply({operation_index, std::size_t{4}});
  const auto data_phase =
      sam::local::CheckedMultiply({operation_index, std::size_t{8}});
  AgreedForEvent(transport, schedule, kRelayoutAgreementEvent,
                 source_generation, agreement_phase, [&] {
#ifdef SAM_PERSISTENT_REGROUP_TRANSACTION_TEST_HOOKS
           test_support::FirePersistentRegroupTransactionFaultProbe(
               test_support::PersistentRegroupTransactionFaultPoint::
                   kBeforeRelayout,
               operation_index);
#endif
           source.emplace(source_fragment.View());
           const auto &ranks = planned_target_layout.rank_order();
           if (source->layout().identity().generation() ==
                   std::numeric_limits<std::uint64_t>::max()) {
             throw sam::local::ResourceLimit(
                 "persistent regroup relayout generation overflow");
           }
           successor_generation =
               source->layout().identity().generation() + 1;
           if (planned_target_layout.identity().fingerprint() !=
                   source->layout().identity().fingerprint() ||
               !SameTensorShape(planned_target_layout.global_shape(),
                                source->layout().global_shape()) ||
               planned_target_layout.process_group_id() !=
                   source->layout().process_group_id() ||
               ranks.empty() ||
               source->logical_rank() != transport.logical_rank() ||
               ledger == nullptr || options.transfer_tile_elements == 0 ||
               options.memory_bytes_per_rank == 0) {
             throw sam::local::LocalInputError(
                 "persistent regroup selected layout mismatches source");
           }
           for (const auto rank : source->layout().rank_order()) {
             if (rank >= transport.logical_size()) {
               throw sam::local::LocalInputError(
                   "persistent regroup source rank is outside its group");
             }
           }
           for (const auto rank : ranks) {
             if (rank >= transport.logical_size()) {
               throw sam::local::LocalInputError(
                   "persistent regroup target rank is outside its group");
             }
           }
           target_layout =
               std::make_shared<const PersistentTensorLayoutV1>(
                   planned_target_layout);
           same_geometry =
               SamePersistentTensorPacking(source->layout(), *target_layout);
           local_decision = {source->layout().fingerprint(),
                             target_layout->fingerprint(),
                             same_geometry ? UINT64_C(1) : UINT64_C(0),
                             source_fragment.owned.has_value() ? UINT64_C(1) : UINT64_C(0)};
         });
  const auto decision_key = BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(), schedule, kRelayoutDecisionEvent,
       operation_index, source_generation});
  const auto decisions =
      transport.ExchangeFixedWords(decision_key, local_decision, 4);
  AgreedForEvent(transport, schedule, kRelayoutAgreementEvent,
                 source_generation, agreement_phase + 1, [&] {
    if (decisions.size() != sam::local::CheckedMultiply(
                                {transport.logical_size(), std::size_t{4}})) {
      throw sam::local::LocalInputError(
          "persistent relayout decision width is invalid");
    }
    for (std::size_t rank = 0; rank < transport.logical_size(); ++rank) {
      for (std::size_t field = 0; field < local_decision.size(); ++field) {
        if (decisions[rank * 4 + field] != local_decision[field]) {
          throw sam::local::LocalInputError(
              "persistent relayout decision diverged");
        }
      }
    }
  });
  if (same_geometry) {
    std::optional<PersistentDistributedTensor> candidate;
    AgreedForEvent(transport, schedule, kRelayoutAgreementEvent,
                   source_generation, agreement_phase + 2, [&] {
      const auto& values = source->local_payload();
      for (const auto& value : values) {
        if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
          throw sam::local::NumericalFailure(
              "persistent relayout source is nonfinite");
        }
      }
      const auto bytes =
          sam::local::CheckedMultiply({values.size(), sizeof(sam::Complex)});
      const bool moving=source_fragment.owned.has_value();
      if(moving && (!source_fragment.owned->local_payload().BelongsTo(ledger) ||
          source_fragment.owned->local_payload().memory_kind()!=sam::local::MemoryKind::kResident))
        throw sam::local::LocalInputError("persistent relayout owned lease differs from resident ledger");
      if (sam::local::CheckedAdd({ledger->resident_bytes(),
                                 ledger->workspace_bytes(), moving ? 0 : bytes}) >
          options.memory_bytes_per_rank) {
        throw sam::local::ResourceLimit(
            "persistent relayout copy exceeds memory budget");
      }
      // Unpublished owned storage transfers its existing lease. Formal borrowed
      // sources still need an independent candidate until transaction commit.
      auto payload = moving ? std::move(source_fragment.owned->local_payload()) :
          LeasedBuffer<sam::Complex>(ledger, values.size());
      if (!moving && bytes != 0) std::memcpy(payload.data(), values.data(), bytes);
      const auto successor = BuildPersistentTensorLayoutSuccessorV1(
          *target_layout, successor_generation);
      candidate.emplace(BuildPersistentDistributedTensor(
          successor, transport.logical_rank(), std::move(payload)));
    });
    return std::move(*candidate);
  }
  AgreedForEvent(transport, schedule, kRelayoutAgreementEvent,
                 source_generation, agreement_phase + 2, [&] {
           const auto &ranks = target_layout->rank_order();
           source_view = RelayoutView(source->layout(), ranks);
           target_view = RelayoutView(*target_layout, ranks);
           auto limits = PersistentRedistributionLimits{
               transport.logical_size(), options.transfer_tile_elements,
               options.memory_bytes_per_rank,
               sam::local::CheckedAdd(
                   {source->layout().global_shape().element_count(),
                    ranks.size(), 1}),
               ledger};
           // Both plans coexist; splitting the guard bounds their metadata
           // plus either execution workspace without increasing placement.
           limits.maximum_workspace_bytes = workspace_guard_bytes / 2;
           source_plan.emplace(PlanPersistentTensorToMatrix(
               source->layout(), *source_view,
               {transport.process_group_fingerprint(), kRelayoutDataEvent,
                data_phase,
                transport.logical_rank()},
               limits, &transport));
           target_plan.emplace(PlanPersistentTensorToMatrix(
               *target_layout, *target_view,
               {transport.process_group_fingerprint(), kRelayoutDataEvent,
                data_phase + 4,
                transport.logical_rank()},
               limits, &transport));
           if (!source_plan->ready() || !target_plan->ready()) {
             throw sam::local::LocalInputError(
                 "persistent regroup relayout plan is not ready");
           }
           const auto actual_workspace = sam::local::CheckedAdd(
               {source_plan->charged_metadata_bytes(),
                target_plan->charged_metadata_bytes(),
                std::max(source_plan->execution_workspace_bytes(),
                         target_plan->execution_workspace_bytes())});
           if (actual_workspace > workspace_guard_bytes) {
             throw sam::local::ResourceLimit(
                 "persistent regroup workspace exceeds placement guard");
           }
           const auto local_matrix =
               source_plan->matrix_layout().local_shape(
                   transport.logical_rank());
           const auto local_matrix_bytes = sam::local::CheckedMultiply(
               {local_matrix.element_count, sizeof(sam::Complex)});
           if (local_matrix_bytes > matrix_resident_bound_bytes) {
             throw sam::local::InternalFault(
                 "persistent regroup matrix exceeds placement bound");
           }
         });
  auto matrix = ExecutePersistentTensorToMatrix(
      *source, *source_plan, ledger, transport);
  std::optional<PersistentDistributedMatrix> rebound;
  AgreedForEvent(transport, schedule, kRelayoutAgreementEvent,
                 source_generation, agreement_phase + 3, [&] {
           rebound.emplace(RebindPersistentDistributedMatrixPlan(
               std::move(matrix), *target_plan));
         });
  return ExecuteMatrixToPersistentTensor(
      *rebound, *target_plan, successor_generation, ledger, transport);
}

PersistentDistributedTensor PlaceFinalFragment(
    Fragment source_fragment, std::size_t operation_index,
    const CollectiveReplicatedRegroupOptions &options,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    std::uint64_t schedule, std::uint64_t source_generation) {
  sam::benchmark::ScopedComputeProbeRegion probe(
      sam::benchmark::ComputeProbeRegion::kPersistentPlacement);
  const auto capacities = GatherPlacementCapacities(
      options, transport, ledger, schedule, source_generation,
      operation_index);
  std::optional<PersistentDistributedTensorView> source;
  std::shared_ptr<const PersistentTensorLayoutV1> target_layout;
  std::size_t workspace_guard = 0;
  std::size_t matrix_resident_bound = 0;
  const auto placement_phase =
      sam::local::CheckedMultiply({operation_index, std::size_t{6}});
  AgreedForEvent(transport, schedule, kPlacementEvent, source_generation,
                 placement_phase + 3, [&] {
           source.emplace(source_fragment.View());
           workspace_guard =
               PlacementWorkspaceGuardBytes(transport.logical_size());
           try {
             auto request = BuildProductionPlacementRequest(
                 source->layout(), capacities, transport.logical_size());
             const auto plan =
                 PlanPersistentTensorPlacement(std::move(request));
             const auto selected = BuildPersistentTensorLayoutV1(plan);
             matrix_resident_bound = PeakRelayoutMatrixResidentBytes(
                 selected.global_shape(), selected.rank_order().size());
             target_layout =
                 std::make_shared<const PersistentTensorLayoutV1>(selected);
           } catch (const sam::local::ResourceLimit &) {
             if (!source_fragment.owned.has_value()) throw;
             matrix_resident_bound = PeakRelayoutMatrixResidentBytes(
                 source->layout().global_shape(),
                 source->layout().rank_order().size());
             target_layout =
                 std::make_shared<const PersistentTensorLayoutV1>(
                     source->layout());
           }
         });
  const bool no_copy =
      source_fragment.owned.has_value() &&
      SamePlacementGeometry(source_fragment.owned->layout(), *target_layout);
  const FixedMetadataWords local_decision{
      target_layout->fingerprint(), source->layout().fingerprint(),
      source_fragment.owned.has_value() ? UINT64_C(1) : UINT64_C(0),
      no_copy ? UINT64_C(1) : UINT64_C(0)};
  const auto decision_key = BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(), schedule, kPlacementEvent,
       placement_phase + 4, source_generation});
  const auto decisions =
      transport.ExchangeFixedWords(decision_key, local_decision, 4);
  AgreedForEvent(transport, schedule, kPlacementEvent, source_generation,
                 placement_phase + 5, [&] {
                   const auto expected = sam::local::CheckedMultiply(
                       {transport.logical_size(), std::size_t{4}});
                   if (decisions.size() != expected) {
                     throw sam::local::LocalInputError(
                         "persistent placement decision width is invalid");
                   }
                   for (std::size_t rank = 1;
                        rank < transport.logical_size(); ++rank) {
                     const auto base = 4 * rank;
                     for (std::size_t field = 0; field < 4; ++field) {
                       if (decisions[base + field] != decisions[field]) {
                         throw sam::local::LocalInputError(
                             "persistent placement decision diverged");
                       }
                     }
                   }
                 });
  if (no_copy) {
    return std::move(*source_fragment.owned);
  }
  return RelayoutFragment(
      std::move(source_fragment), *target_layout, workspace_guard,
      matrix_resident_bound, operation_index, options, transport, ledger,
      schedule, source_generation);
}

std::shared_ptr<const MatrixViewPlanV1> MergeView(
    const PersistentTensorLayoutV1 &layout, int kind,
    std::size_t left_bits, const std::array<std::size_t, 2> grid,
    const std::array<std::size_t, 2> tile,
    const std::vector<std::size_t> &ranks) {
  const auto bits = layout.identity().ordered_physical_sites().size();
  std::vector<MatrixIndexComponent> rows;
  std::vector<MatrixIndexComponent> columns;
  if (kind == 0) {
    rows = {{MatrixIndexComponentKind::kLeftBond, 0, 0},
            {MatrixIndexComponentKind::kPhysicalBitRange, 0, bits}};
    columns = {{MatrixIndexComponentKind::kRightBond, 0, 0}};
  } else if (kind == 1) {
    rows = {{MatrixIndexComponentKind::kLeftBond, 0, 0}};
    columns = {{MatrixIndexComponentKind::kPhysicalBitRange, 0, bits},
               {MatrixIndexComponentKind::kRightBond, 0, 0}};
  } else {
    rows = {{MatrixIndexComponentKind::kLeftBond, 0, 0},
            {MatrixIndexComponentKind::kPhysicalBitRange, 0, left_bits}};
    columns = {{MatrixIndexComponentKind::kPhysicalBitRange, left_bits,
                bits - left_bits},
               {MatrixIndexComponentKind::kRightBond, 0, 0}};
  }
  const auto value = BuildMatrixViewPlanV1(
      layout,
      {layout.fingerprint(), layout.identity().generation(),
       layout.identity().fingerprint(), std::move(rows), std::move(columns),
       grid, tile, ranks});
  return std::make_shared<const MatrixViewPlanV1>(value);
}

PersistentTensorLayoutV1 MergeTargetLayout(
    const PersistentTensorLayoutV1 &left,
    const PersistentTensorLayoutV1 &right,
    std::uint64_t generation, std::uint64_t tensor_id,
    const std::vector<std::size_t> &ranks) {
  auto sites = left.identity().ordered_physical_sites();
  const auto &right_sites =
      right.identity().ordered_physical_sites();
  sites.insert(sites.end(), right_sites.begin(), right_sites.end());
  std::vector<std::size_t> bits(sites.size());
  std::iota(bits.begin(), bits.end(), std::size_t{0});
  const auto &left_shape = left.global_shape().extents();
  const auto &right_shape = right.global_shape().extents();
  const std::array<std::size_t, 3> shape{
      left_shape[0],
      sam::local::CheckedMultiply({left_shape[1], right_shape[1]}),
      right_shape[2]};
  const auto identity = BuildPersistentMpsTensorIdentity(
      {tensor_id, left.identity().partition_fingerprint(), tensor_id,
       generation, PersistentMpsObjectKind::kGamma, std::move(sites),
       std::move(bits)});
  return BuildCanonicalPersistentTensorLayoutV1(
      identity,
      BuildTensorShape({shape[0], shape[1], shape[2]},
                       DistributedScalarType::kComplex128),
      {shape[0], CeilDivide(shape[1], ranks.size()), shape[2]},
      {1, ranks.size(), 1}, left.process_group_id(), ranks);
}

template<bool RetainMatrix = false>
std::conditional_t<RetainMatrix, Fragment, PersistentDistributedTensor> MergeFragments(
    Fragment &left_fragment, Fragment &right_fragment,
    const std::vector<double>& middle, std::size_t operation_index,
    const CollectiveReplicatedRegroupOptions &options,
    const DistributedGemmBackend &backend, CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    std::uint64_t schedule, std::uint64_t source_generation,
    const std::optional<RegroupKernelLayout>& kernel_layout = std::nullopt) {
  sam::benchmark::ScopedComputeProbeRegion probe(
      sam::benchmark::ComputeProbeRegion::kPersistentMerge);
  const PersistentTensorLayoutV1* left=nullptr;
  const PersistentTensorLayoutV1* right=nullptr;
  std::optional<PersistentDistributedTensorView> left_view,right_view;
  std::optional<PersistentTensorMergeRequest> request;
  Agreed(transport, schedule, source_generation, 3000 + operation_index, [&] {
#ifdef SAM_PERSISTENT_REGROUP_TRANSACTION_TEST_HOOKS
    test_support::FirePersistentRegroupTransactionFaultProbe(
        test_support::PersistentRegroupTransactionFaultPoint::kBeforeMerge,
        operation_index);
#endif
    left=&left_fragment.Layout();
    right=&right_fragment.Layout();
    if constexpr(!RetainMatrix) {
      left_view.emplace(left_fragment.View());
      right_view.emplace(right_fragment.View());
    }
    const auto ranks = CanonicalRanks(transport.logical_size());
    const auto left_shape = (*left).global_shape().extents();
    const auto right_shape = (*right).global_shape().extents();
    const std::size_t left_bits =
        (*left).identity().ordered_physical_sites().size();
    const std::array<std::size_t, 2> a_shape{
        sam::local::CheckedMultiply({left_shape[0], left_shape[1]}),
        left_shape[2]};
    const std::array<std::size_t, 2> b_shape{
        right_shape[0],
        sam::local::CheckedMultiply({right_shape[1], right_shape[2]})};
    const std::array<std::size_t, 2> c_shape{a_shape[0], b_shape[1]};
    ValidateKernelLayout(kernel_layout, ranks.size(), false);
    const auto grid = kernel_layout ? kernel_layout->process_grid
                                    : BalancedGrid(ranks.size());
    // Bound the common block size by the contracted dimensions as well as the
    // largest matrix. Otherwise a wide output can leave A's only column block
    // on one process column (and symmetrically B on one process row).
    const std::array<std::size_t, 2> fallback_tile{
        std::min(
            CeilDivide(std::max({a_shape[0], b_shape[0], c_shape[0]}),
                       grid[0]),
            CeilDivide(b_shape[0], grid[0])),
        std::min(
            CeilDivide(std::max({a_shape[1], b_shape[1], c_shape[1]}),
                       grid[1]),
            CeilDivide(a_shape[1], grid[1]))};
    const auto tile = kernel_layout ? kernel_layout->tile : fallback_tile;
    const auto generation =
        std::max((*left).identity().generation(),
                 (*right).identity().generation());
    if (generation == std::numeric_limits<std::uint64_t>::max() ||
        operation_index >
            (std::numeric_limits<std::uint64_t>::max() - kMergeEventBase) / 3) {
      throw sam::local::ResourceLimit(
          "persistent regroup private generation or event overflow");
    }
    const auto target_value = MergeTargetLayout(
        *left, *right, generation,
        UINT64_C(0x7000000000000000) + operation_index, ranks);
    const auto target =
        std::make_shared<const PersistentTensorLayoutV1>(target_value);
    const auto lambda = std::make_shared<const std::vector<double>>(
        middle);
    const std::size_t maximum_routes = sam::local::CheckedAdd(
        {target->global_shape().element_count(), ranks.size(), 1});
    const auto event = kMergeEventBase + 3 * operation_index;
    request.emplace(PersistentTensorMergeRequest{
        MergeView((*left), 0, 0, grid, tile, ranks),
        MergeView((*right), 1, 0, grid, tile, ranks),
        target,
        MergeView(*target, 2, left_bits, grid, tile, ranks),
        lambda,
        {transport.process_group_fingerprint(), event, 10,
         transport.logical_rank()},
        {transport.process_group_fingerprint(), event + 1, 30,
         transport.logical_rank()},
        {transport.process_group_fingerprint(), event + 2, 50,
         transport.logical_rank()},
        {transport.logical_size(), options.transfer_tile_elements,
         options.memory_bytes_per_rank, maximum_routes, ledger},
        options.memory_bytes_per_rank,
        generation + UINT64_C(1),
        70});
  });
  std::optional<sam::benchmark::NativeOperationScope> merge_operation;
  if(sam::benchmark::factor_stage_observer.publish){
    sam::benchmark::NativeOperationMetadata metadata;
    metadata.frontend_boundaries=true;metadata.kind="merge";
    metadata.layer=options.layer_ordinal;metadata.ordinal=operation_index;
    metadata.block=request->target_seed_layout->identity().block_id();
    metadata.source_block=left->identity().block_id();
    metadata.input_shape=request->left_matrix_view->global_matrix_shape();
    metadata.output_shape=request->target_matrix_view->global_matrix_shape();
    metadata.grid=request->target_matrix_view->process_grid();
    metadata.tile=request->target_matrix_view->matrix_tile_shape()[0];
    metadata.owner_ranks=transport.logical_size();
    metadata.physical_sites=&request->target_seed_layout->identity().ordered_physical_sites();
    metadata.selection_reason="left_operand_to_merged_matrix_including_routes_and_publication";
    merge_operation.emplace(metadata);
  }
  if constexpr(RetainMatrix) {
    std::optional<PersistentMatrixRedistributionPlan> lp,rp;
    Agreed(transport,schedule,source_generation,3100+operation_index,[&] {
      lp.emplace(PlanPersistentTensorToMatrix(*left,*request->left_matrix_view,
          request->left_operation,request->redistribution_limits,&transport));
      rp.emplace(PlanPersistentTensorToMatrix(*right,*request->right_matrix_view,
          request->right_operation,request->redistribution_limits,&transport));
      if(!lp->ready() || !rp->ready())
        throw sam::local::ResourceLimit("matrix merge operand plan is not ready");
    });
    auto lm=MatricizePersistentRegroupFragment(std::move(left_fragment),*lp,ledger,transport);
    auto rm=MatricizePersistentRegroupFragment(std::move(right_fragment),*rp,ledger,transport);
    return Fragment::OwnMatrix(ExecutePersistentMatrixMerge(std::move(lm),std::move(rm),
        *request,backend,ledger,transport));
  } else {
    if (left_fragment.owned.has_value() && right_fragment.owned.has_value()) {
      return ExecutePersistentTensorMergeConsuming(
          std::move(*left_fragment.owned), std::move(*right_fragment.owned),
          *request, backend, ledger, transport);
    }
    return ExecutePersistentTensorMerge(*left_view,*right_view,
        *request,backend,ledger,transport);
  }
}

template<bool RetainMatrix = false>
std::conditional_t<RetainMatrix, PersistentRegroupMatrixSplitResult, PersistentRegroupSplitResult> SplitChain(
    const PersistentDistributedTensorView& source,
    const std::vector<std::size_t>& segment_widths,
    const std::vector<double>* preceding_lambda,
    std::size_t first_evidence_index,
    const CollectiveReplicatedRegroupOptions& options,
    const DistributedSvdBackend& distributed_svd, CollectiveTransport& transport,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger,
    sam::benchmark::PerformanceProfileRecorder* performance_profile,
    const std::optional<RegroupKernelLayout>& kernel_layout,
    std::uint64_t schedule, std::uint64_t source_generation) {
  std::conditional_t<RetainMatrix, PersistentRegroupMatrixSplitResult, PersistentRegroupSplitResult> result;
  std::vector<std::size_t> ranks;
  Agreed(transport, schedule, source_generation, 49, [&] {
    std::size_t sites = 0;
    for (auto width : segment_widths) {
      if (width == 0) {
        throw sam::local::LocalInputError("regroup split segment is empty");
      }
      sites = sam::local::CheckedAdd({sites, width});
    }
    if (segment_widths.size() < 2 ||
        sites != source.layout().identity().ordered_physical_sites().size()) {
      throw sam::local::LocalInputError("regroup split chain does not cover source");
    }
    ValidatePersistentRegroupOrdinalBounds(1, segment_widths.size());
    if (first_evidence_index >
        std::numeric_limits<std::size_t>::max() - 1000 - segment_widths.size()) {
      throw sam::local::ResourceLimit("regroup split evidence ordinal overflow");
    }
    result.fragments.reserve(segment_widths.size());
    result.boundaries.reserve(segment_widths.size() - 1);
    result.evidence.reserve(segment_widths.size() - 1);
    ranks = CanonicalRanks(transport.logical_size());
  });
  Fragment current = Fragment::Borrow(source);
  std::size_t profile_site_begin=0;
  for (std::size_t segment = 0;
       segment + 1 < segment_widths.size(); ++segment) {
    const auto event_index = first_evidence_index + result.evidence.size();
    sam::benchmark::ScopedComputeProbeRegion split_probe(
        sam::benchmark::ComputeProbeRegion::kPersistentSplit);
    const std::size_t cut = segment_widths[segment];
    std::optional<PersistentDistributedTensorView> current_view;

    std::shared_ptr<const MatrixViewPlanV1> matrix_view;
    std::shared_ptr<const std::vector<double>> absorbed;
    std::optional<PersistentFactorizationRequest> request;
    std::size_t full_rank = 0;
    Agreed(transport, schedule, source_generation,
           100 + event_index, [&] {
#ifdef SAM_PERSISTENT_REGROUP_TRANSACTION_TEST_HOOKS
             test_support::FirePersistentRegroupTransactionFaultProbe(
                 test_support::PersistentRegroupTransactionFaultPoint::
                     kBeforeSplit,
                 event_index);
#endif
             matrix_view = SplitView(current.Layout(), cut, ranks, kernel_layout);
             if(!current.matrix) current_view.emplace(current.View());
             const auto shape = matrix_view->global_matrix_shape();
             full_rank = std::min(shape[0], shape[1]);
             const auto* previous = result.boundaries.empty()
                   ? preceding_lambda : &result.boundaries.back().values();
             if (previous != nullptr) {
               absorbed = std::make_shared<const std::vector<double>>(
                   *previous);
             }
             if (current.Layout().identity().generation() ==
                 std::numeric_limits<std::uint64_t>::max()) {
               throw sam::local::ResourceLimit(
                   "persistent regroup split generation overflow");
             }
             request.emplace(PersistentFactorizationRequest{
                 matrix_view,
                 FactorizationSide::kRegroupSplit,
                 absorbed == nullptr ? LambdaAbsorptionMode::kNone
                                     : LambdaAbsorptionMode::kLeft,
                 options.truncation_tolerance,
                 options.chi_max,
                  current.Layout().identity().generation() +
                      UINT64_C(1),
                  absorbed,
                  options.transfer_tile_elements, options.fixed_rank});
           });
    auto split = [&] {
      std::optional<sam::benchmark::NativeOperationScope> split_operation;
      if(sam::benchmark::factor_stage_observer.publish){
        sam::benchmark::NativeOperationMetadata metadata;
        metadata.frontend_boundaries=true;metadata.kind="split";
        metadata.layer=options.layer_ordinal;metadata.ordinal=event_index;
        metadata.block=current.Layout().identity().block_id();
        metadata.source_block=source.layout().identity().block_id();
        metadata.input_shape=matrix_view->global_matrix_shape();
        metadata.grid=matrix_view->process_grid();
        metadata.tile=matrix_view->matrix_tile_shape()[0];
        metadata.owner_ranks=transport.logical_size();
        // The immutable source outlives consumed intermediate matrices.
        metadata.physical_sites=&source.layout().identity().ordered_physical_sites();
        metadata.physical_site_begin=profile_site_begin;
        metadata.selection_reason="regroup_split_including_routes_output_shape_is_left_factor";
        split_operation.emplace(metadata);
      }
      auto value=[&] {
        if constexpr(RetainMatrix) {
          if(current.matrix) return ExecutePersistentSvdMatrixSlice(
              std::move(*current.matrix),*request,distributed_svd,transport,ledger,performance_profile);
          return ExecutePersistentSvdMatrixSlice(*current_view,*request,
              distributed_svd,transport,ledger,performance_profile);
        } else {
          return ExecutePersistentSvdSlice(*current_view,*request,
              distributed_svd,transport,ledger,performance_profile);
        }
      }();
      if(split_operation)split_operation->SetOutputShape({matrix_view->global_matrix_shape()[0],value.retained_rank});
      return value;
    }();
    Agreed(transport, schedule, source_generation,
           1000 + event_index, [&] {
#ifdef SAM_PERSISTENT_REGROUP_TRANSACTION_TEST_HOOKS
             test_support::FirePersistentRegroupTransactionFaultProbe(
                 test_support::PersistentRegroupTransactionFaultPoint::
                     kAfterSplit,
                 event_index);
#endif
             auto boundary =
                 CopyBoundary(split.lambda.local_values(), ledger);
             const bool tolerance_satisfied =
                 options.fixed_rank || split.discarded_weight <= options.truncation_tolerance;
             const bool hit_rank_cap =
                 (options.fixed_rank || !tolerance_satisfied) && options.chi_max.has_value() &&
                 *options.chi_max < full_rank;
             RegroupSvdEvidence record{
                 event_index,
                 full_rank,
                 split.retained_rank,
                 split.discarded_weight,
                 tolerance_satisfied,
                 hit_rank_cap,
                 std::sqrt(std::max(0.0, split.discarded_weight)),
                 0.0,
                 0.0,
                  0,
                  false};
             record.fingerprint = EvidenceFingerprint(record);
             const auto& event_sites =
                 current.Layout().identity().ordered_physical_sites();
             const auto event_shape = matrix_view->global_matrix_shape();
             EmitRegroupSvdEvent(record,
                 {schedule, source_generation,
                  transport.process_group_fingerprint(),
                  current.Layout().identity().fingerprint(),
                  event_sites.front(), event_sites.back(), event_sites.size(),
                  event_shape[0], event_shape[1], options.truncation_tolerance,
                  options.chi_max.value_or(0)}, transport.logical_rank());
             result.evidence.push_back(record);
             if constexpr(RetainMatrix)
               result.fragments.push_back(Fragment::OwnMatrix(std::move(split.left_gamma)));
             else result.fragments.push_back(std::move(split.left_gamma));
             result.boundaries.push_back(std::move(boundary.values));
             if constexpr(RetainMatrix) current=Fragment::OwnMatrix(std::move(split.right_gamma));
             else current=Fragment::Own(std::move(split.right_gamma));
           });
    profile_site_begin+=cut;
  }
  if constexpr(RetainMatrix) result.fragments.push_back(std::move(current));
  else result.fragments.push_back(std::move(*current.owned));
  return result;
}

std::vector<std::size_t> OrderedSites(const DistributedBlockMps &state) {
  std::vector<std::size_t> sites;
  for (const auto &block : state.partition_identity()->ordered_blocks()) {
    sites.insert(sites.end(), block.physical_site_ids.begin(),
                 block.physical_site_ids.end());
  }
  return sites;
}

}  // namespace

#ifdef SAM_PERSISTENT_REGROUP_TRANSACTION_TEST_HOOKS
namespace test_support {

std::array<std::size_t, 2> PersistentRegroupSvdTileForTest(
    const std::array<std::size_t, 2> &matrix,
    const std::array<std::size_t, 2> &grid) {
  return PersistentRegroupSvdTileForTestImpl(matrix, grid);
}

}  // namespace test_support
#endif

PersistentDistributedMatrix MatricizePersistentRegroupFragment(
    PersistentRegroupFragment source,const PersistentMatrixRedistributionPlan& target,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger,CollectiveTransport& transport) {
  const auto event=target.operation().event_id ^ UINT64_C(0x4d41545246524147);
  bool matrix=false,compatible=false;
  std::optional<PersistentDistributedTensorView> tensor_view;
  std::array<std::uint64_t,4> decision{};
  AgreedForEvent(transport,event,kOperationPreparationEvent,0,0,[&] {
    const auto& semantic=source.Layout();
    if(!target.ready() || !ledger ||
       target.operation().process_group_fingerprint!=transport.process_group_fingerprint() ||
       target.operation().logical_rank!=transport.logical_rank() ||
       target.limits().process_group_size!=transport.logical_size() ||
       semantic.identity().fingerprint()!=target.source_layout().identity().fingerprint() ||
       !SameTensorShape(semantic.global_shape(),target.source_layout().global_shape()))
      throw sam::local::LocalInputError("fragment matrix plan changed semantic identity");
    matrix=source.matrix.has_value();
    if(!matrix) tensor_view.emplace(source.View());
    if(matrix) {
      if(source.matrix->process_group_fingerprint()!=transport.process_group_fingerprint() ||
         source.matrix->logical_rank()!=transport.logical_rank() ||
         source.matrix->layout().process_group_size()!=transport.logical_size() ||
         !source.matrix->local_payload().BelongsTo(ledger) ||
         source.matrix->local_payload().memory_kind()!=sam::local::MemoryKind::kResident)
        throw sam::local::LocalInputError("fragment matrix belongs to another placement or ledger");
      const auto& from=source.matrix->matrix_view();
      const auto& to=target.matrix_view();
      compatible=from.process_group_id()==to.process_group_id() &&
          from.rank_order()==to.rank_order() &&
          SamePersistentMatrixLocalPacking(from,to);
    }
    decision={semantic.fingerprint(),target.common_fingerprint(),matrix,compatible};
  });
  const auto key=BuildCollectiveOperationKey({transport.process_group_fingerprint(),
      event,kOperationPreparationEvent,1,0});
  const auto all=transport.ExchangeFixedWords(key,
      FixedMetadataWords(decision.begin(),decision.end()),4);
  AgreedForEvent(transport,event,kOperationPreparationEvent,0,2,[&] {
    if(all.size()!=sam::local::CheckedMultiply({transport.logical_size(),std::size_t{4}}))
      throw sam::local::LocalInputError("fragment matrix decision width differs");
    for(std::size_t i=0;i<all.size();++i)
      if(all[i]!=decision[i%4]) throw sam::local::LocalInputError("fragment matrix decisions diverged");
  });
  if(!matrix) {
    std::optional<PersistentMatrixRedistributionPlan> forward;
    AgreedForEvent(transport,event,kOperationPreparationEvent,0,3,[&] {
      const auto& layout=source.Layout();
      const auto& v=target.matrix_view();
      const auto view=BuildMatrixViewPlanV1(layout,
          {layout.fingerprint(),layout.identity().generation(),layout.identity().fingerprint(),
           v.row_components(),v.column_components(),v.process_grid(),v.matrix_tile_shape(),v.rank_order()});
      forward.emplace(PlanPersistentTensorToMatrix(layout,view,target.operation(),target.limits(),&transport));
      if(!forward->ready()) throw sam::local::ResourceLimit("formal operand matrix plan is not ready");
    });
    auto value=ExecutePersistentTensorToMatrix(*tensor_view,*forward,ledger,transport);
    std::optional<PersistentDistributedMatrix> rebound;
    AgreedForEvent(transport,event,kOperationPreparationEvent,0,4,[&] {
      rebound.emplace(RebindPersistentDistributedMatrixOwners(std::move(value),target,{},{}));
    });
    return std::move(*rebound);
  }
  if(!compatible) return ExecutePersistentMatrixToMatrix(*source.matrix,target,ledger,transport);
  std::optional<PersistentDistributedMatrix> result;
  AgreedForEvent(transport,event,kOperationPreparationEvent,0,3,[&] {
    result.emplace(RebindPersistentDistributedMatrixOwners(std::move(*source.matrix),target,{},{}));
  });
  return std::move(*result);
}

PersistentRegroupSplitResult ExecutePersistentRegroupSplitChain(
    const PersistentDistributedTensorView& source,
    const std::vector<std::size_t>& segment_widths,
    const std::vector<double>* preceding_lambda,
    std::size_t first_evidence_index,
    const CollectiveReplicatedRegroupOptions& options,
    const DistributedSvdBackend& backend, CollectiveTransport& transport,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger,
    sam::benchmark::PerformanceProfileRecorder* performance_profile,
    const std::optional<RegroupKernelLayout>& kernel_layout) {
  return SplitChain(source, segment_widths, preceding_lambda,
                    first_evidence_index, options, backend, transport, ledger,
                    performance_profile, kernel_layout,
                    source.layout().identity().partition_fingerprint(),
                    source.layout().identity().generation());
}

PersistentDistributedTensor ExecutePersistentRegroupMerge(
    PersistentRegroupFragment left, PersistentRegroupFragment right,
    const std::vector<double>& middle_lambda, std::size_t operation_index,
    const CollectiveReplicatedRegroupOptions& options,
    const DistributedGemmBackend& backend, CollectiveTransport& transport,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger,
    const std::optional<RegroupKernelLayout>& kernel_layout) {
  const auto context = PrepareFragmentOperation(left, operation_index, transport);
  return MergeFragments(
      left, right, middle_lambda, operation_index, options, backend, transport,
      ledger, context.schedule, context.generation, kernel_layout);
}

PersistentRegroupMatrixSplitResult ExecutePersistentRegroupMatrixSplitChain(
    const PersistentDistributedTensorView& source,
    const std::vector<std::size_t>& segment_widths,
    const std::vector<double>* preceding_lambda,
    std::size_t first_evidence_index,
    const CollectiveReplicatedRegroupOptions& options,
    const DistributedSvdBackend& backend, CollectiveTransport& transport,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger,
    sam::benchmark::PerformanceProfileRecorder* performance_profile,
    const std::optional<RegroupKernelLayout>& kernel_layout) {
  return SplitChain<true>(source, segment_widths, preceding_lambda,
                    first_evidence_index, options, backend, transport, ledger,
                    performance_profile, kernel_layout,
                    source.layout().identity().partition_fingerprint(),
                    source.layout().identity().generation());
}

PersistentRegroupFragment ExecutePersistentRegroupMatrixMerge(
    PersistentRegroupFragment left, PersistentRegroupFragment right,
    const std::vector<double>& middle_lambda, std::size_t operation_index,
    const CollectiveReplicatedRegroupOptions& options,
    const DistributedGemmBackend& backend, CollectiveTransport& transport,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger,
    const std::optional<RegroupKernelLayout>& kernel_layout) {
  const auto context = PrepareFragmentOperation(left, operation_index, transport);
  return MergeFragments<true>(
      left, right, middle_lambda, operation_index, options, backend, transport,
      ledger, context.schedule, context.generation, kernel_layout);
}

PersistentDistributedTensor RelayoutPersistentRegroupTensor(
    const PersistentDistributedTensorView& source,
    const PersistentTensorLayoutV1& target_layout, std::size_t operation_index,
    const CollectiveReplicatedRegroupOptions& options,
    CollectiveTransport& transport,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger) {
  return RelayoutPersistentRegroupFragment(Fragment::Borrow(source), target_layout,
      operation_index, options, transport, ledger);
}

PersistentDistributedTensor RelayoutPersistentRegroupFragment(
    PersistentRegroupFragment source,
    const PersistentTensorLayoutV1& target_layout, std::size_t operation_index,
    const CollectiveReplicatedRegroupOptions& options,
    CollectiveTransport& transport,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger) {
  RegroupOperationContext context;
  std::size_t workspace_guard = 0;
  std::size_t matrix_bound = 0;
  AgreedForEvent(transport, transport.process_group_fingerprint(),
                 kOperationPreparationEvent, 0, operation_index, [&] {
    const auto& layout=source.Layout();
    if(source.matrix && (source.matrix->process_group_fingerprint()!=transport.process_group_fingerprint() ||
        source.matrix->logical_rank()!=transport.logical_rank() ||
        source.matrix->layout().process_group_size()!=transport.logical_size() || !ledger ||
        !source.matrix->local_payload().BelongsTo(ledger)))
      throw sam::local::LocalInputError("final matrix belongs to another placement or ledger");
    (void)sam::local::CheckedMultiply({operation_index,std::size_t{8}});
    (void)sam::local::CheckedAdd({static_cast<std::size_t>(kRelayoutDataEvent),operation_index});
    context={layout.identity().partition_fingerprint(),layout.identity().generation()};
    workspace_guard = PlacementWorkspaceGuardBytes(transport.logical_size());
    matrix_bound = PeakRelayoutMatrixResidentBytes(
        target_layout.global_shape(), target_layout.rank_order().size());
  });
  const FixedMetadataWords storage_decision{source.matrix.has_value() ? UINT64_C(1) : UINT64_C(0),
      source.Layout().fingerprint()};
  const auto storage_key=BuildCollectiveOperationKey({transport.process_group_fingerprint(),
      kOperationPreparationEvent,kRelayoutDecisionEvent,operation_index,0});
  const auto storage_all=transport.ExchangeFixedWords(storage_key,storage_decision,2);
  AgreedForEvent(transport,kOperationPreparationEvent,kRelayoutDecisionEvent,0,operation_index,[&] {
    if(storage_all.size()!=sam::local::CheckedMultiply({transport.logical_size(),std::size_t{2}}))
      throw sam::local::LocalInputError("final fragment storage decision width differs");
    for(std::size_t i=0;i<storage_all.size();++i)
      if(storage_all[i]!=storage_decision[i%2])
        throw sam::local::LocalInputError("final fragment storage decisions diverged");
  });
  if(source.matrix) {
    std::optional<PersistentMatrixRedistributionPlan> inverse;
    AgreedForEvent(transport,context.schedule,kRelayoutAgreementEvent,context.generation,
                   operation_index,[&] {
#ifdef SAM_PERSISTENT_REGROUP_TRANSACTION_TEST_HOOKS
      test_support::FirePersistentRegroupTransactionFaultProbe(
          test_support::PersistentRegroupTransactionFaultPoint::kBeforeRelayout,operation_index);
#endif
      const auto& matrix=*source.matrix;
      if(target_layout.identity().fingerprint()!=source.Layout().identity().fingerprint() ||
         !SameTensorShape(target_layout.global_shape(),source.Layout().global_shape()) ||
         context.generation==std::numeric_limits<std::uint64_t>::max())
        throw sam::local::LocalInputError("matrix final placement changed semantic identity");
      const auto& v=matrix.matrix_view();
      const auto view=BuildMatrixViewPlanV1(target_layout,
          {target_layout.fingerprint(),target_layout.identity().generation(),
           target_layout.identity().fingerprint(),v.row_components(),v.column_components(),
           v.process_grid(),v.matrix_tile_shape(),v.rank_order()});
      inverse.emplace(PlanPersistentTensorToMatrix(target_layout,view,
          {transport.process_group_fingerprint(),kRelayoutDataEvent+operation_index,100,
           transport.logical_rank()},
          {transport.logical_size(),options.transfer_tile_elements,options.memory_bytes_per_rank,
           sam::local::CheckedAdd({target_layout.global_shape().element_count(),transport.logical_size(),1}),ledger},
          &transport));
      if(!inverse->ready()) throw sam::local::ResourceLimit("matrix final placement plan is not ready");
    });
    std::optional<PersistentDistributedMatrix> rebound;
    AgreedForEvent(transport,context.schedule,kRelayoutAgreementEvent,context.generation,
                   operation_index+1,[&] {
      rebound.emplace(RebindPersistentDistributedMatrixOwners(std::move(*source.matrix),*inverse,{},{}));
    });
    return ExecuteMatrixToPersistentTensorConsuming(std::move(*rebound),*inverse,
        context.generation+1,ledger,transport);
  }
  return RelayoutFragment(
      std::move(source), target_layout,
      workspace_guard, matrix_bound,
      operation_index, options, transport, ledger,
      context.schedule, context.generation);
}

PersistentDistributedTensor PlacePersistentRegroupFragment(
    PersistentRegroupFragment source, std::size_t operation_index,
    const CollectiveReplicatedRegroupOptions& options,
    CollectiveTransport& transport,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger) {
  const auto context = PrepareFragmentOperation(source, operation_index, transport);
  return PlaceFinalFragment(
      std::move(source), operation_index, options, transport, ledger,
      context.schedule, context.generation);
}

CollectiveReplicatedRegroupReceipt ExecutePersistentRegroupTransaction(
    DistributedBlockMps *state,
    const MaterializedColumnPartition &target_partition,
    const CollectiveReplicatedRegroupOptions &options,
    const DistributedSvdBackend &distributed_svd,
    const DistributedGemmBackend &distributed_gemm,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  sam::benchmark::ScopedComputeProbeRegion transaction_probe(
      sam::benchmark::ComputeProbeRegion::kPersistentTransaction);
  const std::uint64_t source_generation =
      state == nullptr ? 0 : state->state_generation();
  std::uint64_t schedule =
      state == nullptr || !state->formal_bound()
          ? UINT64_C(1)
          : state->partition_identity()->fingerprint();
  if (options.task_executor != nullptr) {
    HashWord(&schedule, options.task_executor->fingerprint());
  }
  std::optional<sam::local::RegroupingPlan> plan;
  std::uint64_t source_partition_fingerprint = 0;
  std::uint64_t target_partition_generation = 0;
  std::vector<std::size_t> source_sizes;
  std::vector<std::size_t> target_sizes;
  std::vector<Fragment> fragments;
  std::vector<Boundary> boundaries;
  std::vector<RegroupSvdEvidence> evidence;
  std::vector<PersistentDistributedTensor> targets;
  std::vector<std::uint64_t> local_checksums;
  std::vector<DistributedPartitionBlockInput> target_blocks;
  std::vector<LogicalTensorShard> target_manifest;
  std::vector<std::vector<std::size_t>> local_shard_ids;
  std::vector<std::size_t> checksum_offsets;
  std::vector<detail::PersistentRegroupStateBuilder::Shard> target_payloads;
  std::vector<std::vector<std::optional<detail::PersistentRegroupStateBuilder::Payload>>> sealed_targets;
  std::vector<LeasedDistributedSchmidtBondInput> target_bonds;
  Agreed(transport, schedule, source_generation, 0, [&] {
    if (state == nullptr || ledger == nullptr || !state->formal_bound() ||
        state->partition_identity() == nullptr ||
        transport.logical_size() <= 1 ||
        state->world_size() != transport.logical_size() ||
        state->logical_rank() != transport.logical_rank() ||
        state->process_group_id().empty() ||
        target_partition.ordered_blocks.empty() ||
        target_partition.site_order != OrderedSites(*state) ||
        !std::isfinite(options.truncation_tolerance) ||
        options.truncation_tolerance < 0.0 ||
        options.truncation_tolerance >= 1.0 ||
        (options.chi_max.has_value() && *options.chi_max == 0) ||
        options.memory_bytes_per_rank == 0 ||
        options.transfer_tile_elements == 0 ||
        distributed_svd.capabilities().readiness !=
            DistributedSvdReadiness::kPlatformVerified) {
      throw sam::local::LocalInputError(
          "persistent regroup transaction input is invalid");
    }
    if (options.task_executor != nullptr &&
        (options.task_executor->fingerprint() == 0 ||
         options.task_executor->backend_identity() == nullptr ||
         *options.task_executor->backend_identity() == 0)) {
      throw sam::local::LocalInputError("regroup task executor identity is invalid");
    }
    if (state->partition_generation() ==
        std::numeric_limits<std::uint64_t>::max()) {
      throw sam::local::ResourceLimit(
          "persistent regroup partition generation overflow");
    }
    source_partition_fingerprint =
        state->partition_identity()->partition_fingerprint();
    target_partition_generation = state->partition_generation() + UINT64_C(1);
    source_sizes.reserve(
        state->partition_identity()->ordered_blocks().size());
    target_sizes.reserve(target_partition.ordered_blocks.size());
    for (const auto &block : state->partition_identity()->ordered_blocks()) {
      source_sizes.push_back(block.physical_site_ids.size());
    }
    for (const auto &block : target_partition.ordered_blocks) {
      target_sizes.push_back(block.size());
    }
    plan.emplace(sam::local::BuildRegroupingPlan(source_sizes, target_sizes));
#ifdef SAM_PERSISTENT_REGROUP_TRANSACTION_TEST_HOOKS
    test_support::FirePersistentRegroupTransactionFaultProbe(
        test_support::PersistentRegroupTransactionFaultPoint::kPreparation,
        0);
#endif
    const std::size_t refinement_count = plan->refinement_partition().size();
    const std::size_t target_count = plan->target_merges().size();
    ValidatePersistentRegroupOrdinalBounds(
        source_sizes.size(), refinement_count);
    fragments.reserve(refinement_count);
    boundaries.reserve(refinement_count - 1);
    evidence.reserve(refinement_count - source_sizes.size());
    targets.reserve(target_count);
    local_checksums.assign(
        sam::local::CheckedMultiply({std::size_t{2}, target_count}), 0);
    target_blocks.reserve(target_count);
    target_manifest.reserve(sam::local::CheckedMultiply(
        {target_count, transport.logical_size()}));
    local_shard_ids.resize(target_count);
    checksum_offsets.resize(target_count+1);
    target_payloads.reserve(target_count);
    sealed_targets.resize(target_count);
    target_bonds.reserve(target_count - 1);
  });

  if (options.task_executor != nullptr) {
    std::optional<PersistentRegroupTaskResults> computed;
    Agreed(transport, schedule, source_generation, 48, [&] {
      computed.emplace(options.task_executor->Execute(
          *state, target_partition, *plan, options, transport, ledger,
          performance_profile));
    });
    Agreed(transport, schedule, source_generation, 1, [&] {
      if (computed->targets.size() != plan->target_merges().size() ||
          computed->boundaries.size() + 1 != plan->refinement_partition().size() ||
          computed->evidence.size() !=
              plan->refinement_partition().size() - source_sizes.size()) {
        throw sam::local::InternalFault("regroup task results are incomplete");
      }
      for (std::size_t i = 0; i < computed->evidence.size(); ++i) {
        if (computed->evidence[i].event_index != i) {
          throw sam::local::InternalFault("regroup task evidence order is invalid");
        }
      }
      targets = std::move(computed->targets);
      evidence = std::move(computed->evidence);
      for (auto& boundary : computed->boundaries) {
        boundaries.emplace_back(std::move(boundary));
      }
    });
  } else {
    const auto &source_blocks = state->partition_identity()->ordered_blocks();
    for (const auto &source_split : plan->source_splits()) {
      const auto &source_block =
          source_blocks.at(source_split.source_block_index);
      std::optional<Fragment> source_fragment;
      Agreed(transport, schedule, source_generation,
             50 + source_split.source_block_index, [&] {
               source_fragment.emplace(Fragment::Borrow(
                   BuildPersistentMpsBlockReadView(*state,
                                                   source_block.block_id)));
             });
      Fragment current = std::move(*source_fragment);
      if (source_split.refinement_segments.size() == 1) {
        fragments.push_back(std::move(current));
      } else {
        const auto* preceding =
            boundaries.empty() ? nullptr : &boundaries.back().values.values();
        auto split = SplitChain(
            current.View(), source_split.refinement_segments, preceding,
            evidence.size(), options, distributed_svd, transport, ledger,
            performance_profile, std::nullopt, schedule, source_generation);
        for (auto& fragment : split.fragments) {
          fragments.push_back(Fragment::Own(std::move(fragment)));
        }
        for (auto& boundary : split.boundaries) {
          boundaries.emplace_back(std::move(boundary));
        }
        evidence.insert(evidence.end(), split.evidence.begin(), split.evidence.end());
      }
      if (source_split.source_block_index + 1 < source_blocks.size()) {
        std::optional<Boundary> boundary;
        Agreed(transport, schedule, source_generation,
               2000 + source_split.source_block_index, [&] {
                 boundary.emplace(CopyBoundary(
                     state->bonds()
                         .at(source_split.source_block_index)
                         .singular_values(),
                     ledger));
               });
        boundaries.push_back(std::move(*boundary));
      }
    }
    Agreed(transport, schedule, source_generation, 1, [&] {
      if (fragments.size() != plan->refinement_partition().size() ||
          boundaries.size() + 1 != fragments.size()) {
        throw sam::local::InternalFault(
            "persistent regroup refinement is incomplete");
      }
    });

    std::size_t merge_operation = 0;
    for (const auto &merge : plan->target_merges()) {
      Agreed(transport, schedule, source_generation,
             2500 + merge.refinement_begin, [&] {
               if (merge.refinement_count == 0 ||
                   merge.refinement_begin >= fragments.size() ||
                   merge.refinement_count >
                       fragments.size() - merge.refinement_begin) {
                 throw sam::local::InternalFault(
                     "persistent regroup target merge is invalid");
               }
             });
      Fragment current = std::move(fragments.at(merge.refinement_begin));
      for (std::size_t offset = 1; offset < merge.refinement_count; ++offset) {
        const std::size_t right_index = merge.refinement_begin + offset;
        auto merged = MergeFragments(
            current, fragments.at(right_index), boundaries.at(right_index - 1).values.values(),
            merge_operation++, options, distributed_gemm, transport, ledger,
            schedule, source_generation);
        current = Fragment::Own(std::move(merged));
      }
      targets.push_back(PlaceFinalFragment(
          std::move(current), merge_operation++, options, transport, ledger,
          schedule, source_generation));
    }
  }

  sam::benchmark::ScopedComputeProbeRegion metadata_probe(
      sam::benchmark::ComputeProbeRegion::kPersistentMetadataCommit);
  FixedMetadataWords layout_words;
  Agreed(transport, schedule, source_generation, 79, [&] {
    for(const auto& tensor:targets) layout_words.push_back(tensor.layout().fingerprint());
  });
  const auto layouts=transport.ExchangeFixedWords(BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(),schedule,kTransactionEvent,80,source_generation}),
      layout_words,layout_words.size());
  Agreed(transport, schedule, source_generation, 2, [&] {
#ifdef SAM_PERSISTENT_REGROUP_TRANSACTION_TEST_HOOKS
    test_support::FirePersistentRegroupTransactionFaultProbe(
        test_support::PersistentRegroupTransactionFaultPoint::kMetadata, 0);
#endif
    if(layouts.size()!=sam::local::CheckedMultiply({transport.logical_size(),layout_words.size()}))
      throw sam::local::InternalFault("regroup publication layout agreement width differs");
    for(std::size_t i=0;i<layouts.size();++i)
      if(layouts[i]!=layout_words[i%layout_words.size()])
        throw sam::local::InternalFault("regroup publication layouts differ across ranks");
    std::size_t total_shards=0;
    checksum_offsets[0]=0;
    for(std::size_t target=0;target<targets.size();++target) {
      const auto& layout=targets[target].layout();
      if(targets[target].logical_rank()!=transport.logical_rank() ||
          layout.process_group_id()!=state->process_group_id())
        throw sam::local::InternalFault("regroup publication rank or process group differs");
      const auto& sites=layout.identity().ordered_physical_sites();
      const auto& bits=layout.identity().local_site_to_physical_bit();
      if(sites!=target_partition.ordered_blocks.at(target) ||
          layout.tile_counts()[0]!=1 || layout.tile_counts()[2]!=1 ||
          layout.process_grid()[0]!=1 || layout.process_grid()[2]!=1)
        throw sam::local::InternalFault("regroup publication requires canonical physical pieces");
      for(std::size_t i=0;i<bits.size();++i)
        if(bits[i]!=i) throw sam::local::InternalFault("regroup publication changed physical bit order");
      for(const auto rank:layout.rank_order())
        if(rank>=transport.logical_size())
          throw sam::local::InternalFault("regroup publication owner is outside the world");
      total_shards=sam::local::CheckedAdd({total_shards,layout.total_tile_count()});
      if(total_shards>kMaxLogicalTensorShards)
        throw sam::local::ResourceLimit("regroup publication exceeds the formal shard limit");
      const auto slots=1+(layout.total_tile_count()-1)/layout.rank_order().size();
      checksum_offsets[target+1]=sam::local::CheckedAdd(
          {checksum_offsets[target],sam::local::CheckedMultiply({std::size_t{2},slots})});
    }
    local_checksums.assign(checksum_offsets.back(),0);
    for(std::size_t target=0;target<targets.size();++target) {
      auto& tensor=targets[target];
      const auto local_tiles=PersistentLocalTensorTileCount(tensor.layout(),transport.logical_rank());
      sealed_targets[target].resize(local_tiles);
      local_shard_ids[target].assign(local_tiles,0);
      const auto payload_elements=tensor.local_payload().size();
      std::size_t covered=0;
      for(std::size_t i=0;i<local_tiles;++i) {
        const auto tile=PersistentLocalTensorTileAt(tensor.layout(),transport.logical_rank(),i);
        if(tile.local_payload_offset!=covered || covered>payload_elements ||
            tile.element_count>payload_elements-covered)
          throw sam::local::InternalFault("regroup publication local piece is outside its payload");
        const auto range=BuildTensorIndexRange(tensor.layout().global_shape(),
            {tile.begin[0],tile.begin[1],tile.begin[2]},
            {tile.extent[0],tile.extent[1],tile.extent[2]});
        const auto identity=BuildLogicalTensorShard({1,target,state->state_generation(),
            tensor.layout().global_shape(),range,state->process_group_id(),transport.logical_rank(),0});
        if(local_tiles==1) {
          covered=tile.element_count;
          sealed_targets[target][i].emplace(detail::PersistentRegroupStateBuilder::Seal(
              std::move(tensor.local_payload()),identity,ledger));
        } else {
          LeasedBuffer<sam::Complex> piece(ledger,tile.element_count);
          std::copy_n(tensor.local_payload().begin()+covered,tile.element_count,piece.begin());
          covered=sam::local::CheckedAdd({covered,tile.element_count});
          sealed_targets[target][i].emplace(detail::PersistentRegroupStateBuilder::Seal(
              std::move(piece),identity,ledger));
        }
#ifdef SAM_PERSISTENT_REGROUP_TRANSACTION_TEST_HOOKS
        test_support::FirePersistentRegroupTransactionFaultProbe(
            test_support::PersistentRegroupTransactionFaultPoint::kAfterPublicationPiece,i);
#endif
        const auto base=checksum_offsets[target]+2*i;
        local_checksums[base]=1;
        local_checksums[base+1]=sealed_targets[target][i]->checksum();
      }
      if(covered!=payload_elements)
        throw sam::local::InternalFault("regroup publication payload coverage differs");
      if(local_tiles>1) tensor.local_payload()=LeasedBuffer<sam::Complex>(ledger,0);
    }
  });
  const auto checksum_key = BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(), schedule, kTransactionEvent, 3,
       source_generation});
  const auto all_checksums = transport.ExchangeFixedWords(
      checksum_key, local_checksums, local_checksums.size());

  std::uint64_t target_partition_fingerprint = 0;
  Agreed(transport, schedule, source_generation, 4, [&] {
    const auto checksum_words = sam::local::CheckedMultiply(
        {transport.logical_size(), local_checksums.size()});
    if (all_checksums.size() != checksum_words) {
      throw sam::local::InternalFault(
          "persistent regroup checksum exchange width is invalid");
    }
    std::size_t shard_id = 1;
    for (std::size_t target = 0; target < targets.size(); ++target) {
      const auto &layout = targets[target].layout();
      const auto &sites = layout.identity().ordered_physical_sites();
      if (sites != target_partition.ordered_blocks.at(target) ||
          layout.tile_counts()[0] != 1 || layout.tile_counts()[2] != 1) {
        throw sam::local::InternalFault(
            "persistent regroup target layout disagrees with partition");
      }
      const auto slots=(checksum_offsets[target+1]-checksum_offsets[target])/2;
      for(std::size_t rank=0;rank<transport.logical_size();++rank) {
        const auto used=PersistentLocalTensorTileCount(layout,rank);
        for(std::size_t slot=used;slot<slots;++slot) {
          const auto base=sam::local::CheckedAdd({
              sam::local::CheckedMultiply({rank,local_checksums.size()}),
              checksum_offsets[target],sam::local::CheckedMultiply({std::size_t{2},slot})});
          if(all_checksums.at(base)!=0 || all_checksums.at(base+1)!=0)
            throw sam::local::InternalFault("regroup checksum record outside declared local pieces");
        }
      }
      target_blocks.push_back({target, sites});
      for (std::size_t physical_tile = 0;
           physical_tile < layout.tile_counts()[1]; ++physical_tile) {
        const auto tile = LocatePersistentTensorTile(
            layout, {{0, physical_tile, 0}});
        const std::size_t base = sam::local::CheckedAdd(
            {sam::local::CheckedMultiply(
                 {tile.owner_rank, local_checksums.size()}),
             checksum_offsets[target],
             sam::local::CheckedMultiply({std::size_t{2},
                 physical_tile/layout.rank_order().size()})});
        if (all_checksums.at(base) != 1) {
          throw sam::local::InternalFault(
              "persistent regroup target owner omitted its checksum");
        }
        const auto range = BuildTensorIndexRange(
            layout.global_shape(),
            {tile.begin[0], tile.begin[1], tile.begin[2]},
            {tile.extent[0], tile.extent[1], tile.extent[2]});
        const auto logical = BuildLogicalTensorShard(
            {shard_id, target, state->state_generation(),
             layout.global_shape(), range, state->process_group_id(),
             tile.owner_rank, all_checksums.at(base + 1)});
        target_manifest.push_back(logical);
        if (tile.owner_rank == transport.logical_rank()) {
          local_shard_ids[target].at(physical_tile/layout.rank_order().size()) = shard_id;
        }
        shard_id =
            sam::local::CheckedAdd({shard_id, std::size_t{1}});
      }
    }
    target_partition_fingerprint =
        ComputeDistributedBootstrapPartitionFingerprint(
            state->source_circuit_fingerprint(), target_partition_generation,
            target_blocks);
  });

  Agreed(transport, schedule, source_generation, 5, [&] {
    for (std::size_t target = 0; target < targets.size(); ++target) {
      for(std::size_t i=0;i<sealed_targets[target].size();++i) {
        if(!sealed_targets[target][i] || !local_shard_ids[target][i])
          throw sam::local::InternalFault("persistent regroup local piece has no target shard");
        target_payloads.push_back({local_shard_ids[target][i],
            std::move(*sealed_targets[target][i])});
      }
      if (target + 1 < targets.size()) {
        const auto &merge = plan->target_merges().at(target);
        const std::size_t boundary =
            merge.refinement_begin + merge.refinement_count - 1;
        target_bonds.push_back(
            {target, target + 1, std::move(boundaries.at(boundary).values)});
      }
    }
  });

  std::optional<DistributedBlockMps> candidate;
  Agreed(transport, schedule, source_generation, 6, [&] {
    candidate.emplace(detail::PersistentRegroupStateBuilder::Create(
        {target_partition_fingerprint, target_partition_generation,
         state->source_circuit_fingerprint(), target_blocks},
        state->state_generation(), state->logical_rank(), state->world_size(),
        std::move(target_manifest), std::move(target_payloads),
        std::move(target_bonds), ledger));
  });
  Agreed(transport, schedule, source_generation, 7, [&] {
#ifdef SAM_PERSISTENT_REGROUP_TRANSACTION_TEST_HOOKS
    test_support::FirePersistentRegroupTransactionFaultProbe(
        test_support::PersistentRegroupTransactionFaultPoint::kFinalReadiness,
        0);
#endif
    if (!candidate.has_value() ||
        candidate->partition_generation() != target_partition_generation ||
        candidate->state_generation() != state->state_generation()) {
      throw sam::local::InternalFault(
          "persistent regroup candidate readiness is invalid");
    }
  });
  *state = std::move(*candidate);
  return {options.task_executor == nullptr
              ? kPersistentShardedRegroupBackend
              : options.task_executor->backend_identity(),
          source_partition_fingerprint,
          target_partition_fingerprint,
          options.memory_bytes_per_rank,
          std::move(evidence),
          RegroupPreflightUpperBoundKind::kHardTotalBudgetCeiling};
}

}  // namespace sam::distributed
