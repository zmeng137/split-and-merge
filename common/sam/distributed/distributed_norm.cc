#include "distributed/distributed_norm.h"

#include "benchmark/performance_profile.h"
#include "local/complex_gemm_backend.h"
#include "local/norm_panel.h"
#include "local/local_errors.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <optional>
#include <utility>

namespace sam::distributed {
namespace {

#if defined(SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS) && \
    SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS == 1
thread_local std::size_t g_norm_shape_failure_countdown =
    std::numeric_limits<std::size_t>::max();

void MaybeFailNormShapeAllocationForTest() {
  if (g_norm_shape_failure_countdown ==
      std::numeric_limits<std::size_t>::max()) {
    return;
  }
  if (g_norm_shape_failure_countdown == 0) {
    g_norm_shape_failure_countdown = std::numeric_limits<std::size_t>::max();
    throw std::bad_alloc();
  }
  --g_norm_shape_failure_countdown;
}
#endif

constexpr std::uint64_t kFnvOffset = 1469598103934665603ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
constexpr std::uint64_t kNormAlgorithmIdentity = 0x53414d4e4f524d32ULL;
constexpr std::uint64_t kNormPlanningIdentity = 0x53414d4e4f524d50ULL;
constexpr std::uint64_t kNormMemoryPlanningIdentity =
    0x53414d4e4f524d4dULL;

void HashWord(std::uint64_t word, std::uint64_t *hash) noexcept {
  for (unsigned shift = 0; shift != 64; shift += 8) {
    *hash ^= static_cast<std::uint8_t>(word >> shift);
    *hash *= kFnvPrime;
  }
}

void HashString(const std::string &value, std::uint64_t *hash) noexcept {
  HashWord(value.size(), hash);
  for (const unsigned char byte : value) {
    *hash ^= byte;
    *hash *= kFnvPrime;
  }
}

std::uint64_t DoubleBits(double value) noexcept {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

bool Finite(const Complex &value) noexcept {
  return std::isfinite(value.real()) && std::isfinite(value.imag());
}

const LocalTensorShard *FindLocalShard(const DistributedBlockMps &state,
                                       std::size_t shard_id) noexcept {
  const auto found = std::find_if(
      state.local_shards().begin(), state.local_shards().end(),
      [&](const LocalTensorShard &candidate) {
        return candidate.logical().shard_id() == shard_id;
      });
  return found == state.local_shards().end() ? nullptr : &*found;
}

bool RankOwnsAnyShard(
    const std::vector<const LogicalTensorShard *> &shards,
    std::size_t logical_rank) noexcept {
  return std::any_of(shards.begin(), shards.end(),
                     [logical_rank](const LogicalTensorShard *shard) {
                       return shard->owner_rank() == logical_rank;
                     });
}

std::vector<const LogicalTensorShard *> BlockShards(
    const DistributedBlockMps &state, std::size_t block_id) {
  std::vector<const LogicalTensorShard *> result;
  for (const auto &shard : state.manifest()) {
    if (shard.block_id() == block_id) result.push_back(&shard);
  }
  if (result.empty()) {
    throw sam::local::InternalFault("norm block has no logical shards");
  }
  return result;
}

std::size_t SelectBlockOwner(
    const std::vector<const LogicalTensorShard *> &shards,
    std::size_t logical_size) {
  // Production regroup normally supplies one complete shard. Recovery and
  // focused tests may supply several; choose the rank that already owns the
  // most data and break ties by the lowest logical rank.
  std::vector<std::size_t> elements(logical_size, 0);
  for (const auto *shard : shards) {
    elements.at(shard->owner_rank()) = sam::local::CheckedAdd(
        {elements.at(shard->owner_rank()),
         shard->logical_range().element_count()});
  }
  return static_cast<std::size_t>(
      std::distance(elements.begin(),
                    std::max_element(elements.begin(), elements.end())));
}

struct LocalNormTopology final {
  std::vector<std::vector<const LogicalTensorShard *>> block_shards;
  std::vector<std::size_t> block_owners;
  bool protocol_mismatch = false;
  bool nonfinite = false;
};

struct LocalNormWorkspace final {
  std::size_t max_assembled = 0;
  std::size_t max_wire = 0;
  std::size_t max_environment = 0;
  std::size_t max_next = 0;
  std::size_t max_panel = 0;
  std::size_t bytes = 0;
};

LocalNormTopology PrepareLocalNormTopology(
    const DistributedBlockMps &state,
    const std::vector<CanonicalNormBlockShape> &shapes,
    const std::size_t logical_rank, const std::size_t logical_size) {
  if (logical_rank >= logical_size) {
    throw sam::local::LocalInputError(
        "norm topology rank binding is invalid");
  }
  LocalNormTopology result;
  result.block_shards.reserve(shapes.size());
  result.block_owners.reserve(shapes.size());
  for (const auto &shape : shapes) {
    auto shards = BlockShards(state, shape.block_id);
    result.block_owners.push_back(SelectBlockOwner(shards, logical_size));
    result.block_shards.push_back(std::move(shards));
  }
  for (const auto &logical : state.manifest()) {
    if (logical.owner_rank() != logical_rank) continue;
    const auto *local = FindLocalShard(state, logical.shard_id());
    if (local == nullptr ||
        local->payload().size() != logical.logical_range().element_count() ||
        ComputeComplex128Checksum(local->payload()) != logical.checksum()) {
      result.protocol_mismatch = true;
      continue;
    }
    if (!std::all_of(local->payload().begin(), local->payload().end(),
                     Finite)) {
      result.nonfinite = true;
    }
  }
  return result;
}

LocalNormWorkspace MeasureLocalNormWorkspace(
    const LocalNormTopology &topology,
    const std::vector<CanonicalNormBlockShape> &shapes,
    const std::vector<DistributedNormBlockExecutionKind> &execution_kinds,
    const std::size_t transfer_tile_elements,
    const std::size_t logical_rank) {
  if (transfer_tile_elements == 0 ||
      topology.block_shards.size() != shapes.size() ||
      topology.block_owners.size() != shapes.size() ||
      execution_kinds.size() != shapes.size()) {
    throw sam::local::LocalInputError(
        "norm workspace geometry input is invalid");
  }
  LocalNormWorkspace result;
  for (std::size_t block_index = 0; block_index < shapes.size();
       ++block_index) {
    const auto &shape = shapes[block_index];
    const auto owner = topology.block_owners[block_index];
    const std::size_t batch =
        std::min(shape.physical_dimension, transfer_tile_elements);
    if (execution_kinds[block_index] ==
        DistributedNormBlockExecutionKind::kPhysicalSlicePartial) {
      bool participates = false;
      for (const auto *shard : topology.block_shards[block_index]) {
        participates = participates || shard->owner_rank() == logical_rank;
      }
      if (participates) {
        const auto environment_elements =
            sam::local::CheckedMultiply({shape.chi_left, shape.chi_left});
        const auto partial_elements =
            sam::local::CheckedMultiply({shape.chi_right, shape.chi_right});
        const auto panel_elements = sam::local::CheckedMultiply(
            {shape.chi_left, batch, shape.chi_right});
        result.max_environment =
            std::max(result.max_environment, environment_elements);
        result.max_next = std::max(result.max_next, partial_elements);
        result.max_panel = std::max(result.max_panel, panel_elements);
        result.max_wire = std::max(
            {result.max_wire, environment_elements, partial_elements,
             panel_elements});
      }
      if (owner == logical_rank) {
        result.max_assembled = std::max(
            result.max_assembled,
            sam::local::CheckedMultiply({shape.chi_right, shape.chi_right}));
      }
      continue;
    }
    if (owner == logical_rank) {
      result.max_assembled = std::max(
          result.max_assembled,
          sam::local::CheckedMultiply(
              {shape.chi_left, batch, shape.chi_right}));
      result.max_wire = std::max(
          result.max_wire,
          sam::local::CheckedMultiply({shape.chi_left, shape.chi_left}));
      result.max_environment = std::max(
          {result.max_environment,
           sam::local::CheckedMultiply({shape.chi_left, shape.chi_left}),
           sam::local::CheckedMultiply({shape.chi_right, shape.chi_right})});
      result.max_next = std::max(
          result.max_next,
          sam::local::CheckedMultiply({shape.chi_right, shape.chi_right}));
      result.max_panel = std::max(
          result.max_panel,
          sam::local::CheckedMultiply(
              {shape.chi_left, batch, shape.chi_right}));
    }
    for (const auto *shard : topology.block_shards[block_index]) {
      if (owner != logical_rank && shard->owner_rank() != logical_rank) {
        continue;
      }
      const auto &extent = shard->logical_range().extent();
      result.max_wire = std::max(
          result.max_wire,
          sam::local::CheckedMultiply(
              {extent[0], std::min(extent[1], batch), extent[2]}));
    }
  }
  const std::size_t elements = sam::local::CheckedAdd(
      {result.max_assembled, result.max_wire, result.max_environment,
       result.max_next,
       sam::local::CheckedMultiply({std::size_t{4}, result.max_panel})});
  result.bytes =
      sam::local::CheckedMultiply({elements, sizeof(Complex)});
  return result;
}

struct PhysicalIntersection final {
  std::size_t begin;
  std::size_t count;
  std::size_t element_count;
};

PhysicalIntersection IntersectPhysicalTile(
    const LogicalTensorShard &shard, std::size_t tile_begin,
    std::size_t tile_count) {
  const auto &range = shard.logical_range();
  const auto &begin = range.begin();
  const auto &extent = range.extent();
  const std::size_t tile_end =
      sam::local::CheckedAdd({tile_begin, tile_count});
  const std::size_t shard_end =
      sam::local::CheckedAdd({begin[1], extent[1]});
  const std::size_t intersection_begin = std::max(tile_begin, begin[1]);
  const std::size_t intersection_end = std::min(tile_end, shard_end);
  if (intersection_begin >= intersection_end) {
    return {intersection_begin, 0, 0};
  }
  const std::size_t count = intersection_end - intersection_begin;
  return {intersection_begin, count,
          sam::local::CheckedMultiply({extent[0], count, extent[2]})};
}

void PackShardPhysicalIntersection(
    const LogicalTensorShard &shard, const std::vector<Complex> &payload,
    const PhysicalIntersection &intersection,
    std::vector<Complex> *packed) {
  const auto &range = shard.logical_range();
  const auto &begin = range.begin();
  const auto &extent = range.extent();
  if (payload.size() != range.element_count() || packed == nullptr ||
      packed->size() < intersection.element_count ||
      intersection.begin < begin[1] ||
      intersection.count > extent[1] ||
      intersection.begin - begin[1] > extent[1] - intersection.count) {
    throw sam::local::InternalFault("norm shard packing shape is invalid");
  }
  const std::size_t local_physical = intersection.begin - begin[1];
  const std::size_t row_elements = sam::local::CheckedMultiply(
      {intersection.count, extent[2]});
  std::size_t destination = 0;
  for (std::size_t left = 0; left < extent[0]; ++left) {
    const std::size_t source = sam::local::CheckedMultiply(
        {sam::local::CheckedAdd(
             {sam::local::CheckedMultiply({left, extent[1]}),
              local_physical}),
         extent[2]});
    std::copy_n(payload.begin() + source, row_elements,
                packed->begin() + destination);
    destination += row_elements;
  }
}

void CopyPackedIntersectionIntoPanel(
    const LogicalTensorShard &shard,
    const PhysicalIntersection &intersection, std::size_t tile_begin,
    std::size_t tile_count, const std::vector<Complex> &packed,
    std::vector<Complex> *panel) {
  const auto &global = shard.global_shape().extents();
  const auto &begin = shard.logical_range().begin();
  const auto &extent = shard.logical_range().extent();
  const std::size_t panel_elements =
      sam::local::CheckedMultiply({global[0], tile_count, global[2]});
  if (packed.size() < intersection.element_count || panel == nullptr ||
      panel->size() < panel_elements || intersection.begin < tile_begin ||
      intersection.begin - tile_begin > tile_count - intersection.count) {
    throw sam::local::InternalFault("norm panel copy shape is invalid");
  }
  std::size_t source = 0;
  for (std::size_t left = 0; left < extent[0]; ++left) {
    for (std::size_t physical = 0; physical < intersection.count; ++physical) {
      const std::size_t destination = sam::local::CheckedAdd(
          {sam::local::CheckedMultiply(
               {sam::local::CheckedAdd(
                    {sam::local::CheckedMultiply(
                         {begin[0] + left, tile_count}),
                     intersection.begin - tile_begin + physical}),
                global[2]}),
           begin[2]});
      std::copy_n(packed.begin() + source, extent[2],
                  panel->begin() + destination);
      source += extent[2];
    }
  }
}

void TransferPayload(std::size_t source, std::size_t destination,
                     std::size_t element_count, std::size_t frame_ordinal,
                     const std::vector<Complex> *source_payload,
                     std::vector<Complex> *destination_workspace,
                     const DistributedNormPlan &plan,
                     const CommittedGenerationSnapshot &snapshot,
                     CollectiveTransport *transport,
                     std::uint64_t *phase_ordinal,
                     bool *local_protocol_mismatch) {
  if (source == destination || transport == nullptr || phase_ordinal == nullptr ||
      local_protocol_mismatch == nullptr) {
    throw sam::local::InternalFault("norm block transfer input is invalid");
  }
  if (*phase_ordinal == std::numeric_limits<std::uint64_t>::max()) {
    throw sam::local::ResourceLimit("norm collective phase overflows");
  }
  const auto key = BuildCollectiveOperationKey(CollectiveOperationKeyInput{
      transport->process_group_fingerprint(), plan.runtime_fingerprint(),
      kNormAlgorithmIdentity, (*phase_ordinal)++, snapshot.generation()});
  const TransferIdentity identity{source, destination, frame_ordinal, 0,
                                  element_count};
  std::optional<OutboundTransferFrameView> outbound;
  std::optional<InboundTransferFrameView> inbound;
  std::uint64_t received_digest = 0;
  if (transport->logical_rank() == source) {
    if (source_payload == nullptr || source_payload->size() < element_count) {
      throw sam::local::InternalFault("norm source payload is unavailable");
    }
    outbound = OutboundTransferFrameView{
        identity, source_payload->data(),
        BitwiseComplexDigest(source_payload->data(), element_count)};
  }
  if (transport->logical_rank() == destination) {
    if (destination_workspace == nullptr ||
        destination_workspace->size() < element_count) {
      throw sam::local::InternalFault(
          "norm destination workspace is unavailable");
    }
    inbound = InboundTransferFrameView{identity,
                                       destination_workspace->data(),
                                       &received_digest};
  }
  transport->Exchange(key, outbound, inbound);
  if (transport->logical_rank() == destination &&
      received_digest != BitwiseComplexDigest(destination_workspace->data(),
                                               element_count)) {
    *local_protocol_mismatch = true;
  }
}

void ContractBlockPanelMatrixized(const std::vector<Complex>& panel,
    const CanonicalNormBlockShape& shape,std::size_t physical_count,
    const std::vector<Complex>& environment,bool first_panel,
    std::vector<Complex>* next,std::vector<Complex>* x,std::vector<Complex>* y,
    std::vector<Complex>* x2,std::vector<Complex>* y2) {
  sam::local::ContractNormPanel(panel,shape.chi_left,shape.chi_right,physical_count,
      environment,first_panel,next,x,y,x2,y2);
}
using sam::local::ApplyNormSchmidtWeights;

std::vector<CanonicalNormBlockShape> ValidateShapes(
    const DistributedBlockMps &state) {
#if defined(SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS) && \
    SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS == 1
  MaybeFailNormShapeAllocationForTest();
#endif
  std::vector<CanonicalNormBlockShape> shapes;
  const auto &blocks = state.partition_identity()->ordered_blocks();
  shapes.reserve(blocks.size());
  std::size_t previous_right = 1;
  for (const auto &block : blocks) {
    const LogicalTensorShard *first = nullptr;
    for (const auto &shard : state.manifest()) {
      if (shard.block_id() != block.block_id) continue;
      if (first == nullptr) first = &shard;
      if (shard.global_shape().extents() !=
          first->global_shape().extents()) {
        throw sam::local::LocalInputError(
            "norm block shards disagree on global shape");
      }
    }
    if (first == nullptr || first->global_shape().rank() != 3) {
      throw sam::local::LocalInputError(
          "norm requires one rank-three tensor per block");
    }
    const auto &extent = first->global_shape().extents();
    if (extent[0] != previous_right) {
      throw sam::local::LocalInputError(
          "norm adjacent block dimensions disagree");
    }
    shapes.push_back({block.block_id, extent[0], extent[1], extent[2]});
    previous_right = extent[2];
  }
  if (shapes.empty() || shapes.front().chi_left != 1 ||
      shapes.back().chi_right != 1 ||
      state.bonds().size() + 1 != shapes.size()) {
    throw sam::local::LocalInputError(
        "norm requires open boundaries and all adjacent bonds");
  }
  for (std::size_t index = 0; index < state.bonds().size(); ++index) {
    const auto &bond = state.bonds()[index];
    if (bond.left_block_id() != shapes[index].block_id ||
        bond.right_block_id() != shapes[index + 1].block_id ||
        bond.singular_values().size() != shapes[index].chi_right) {
      throw sam::local::LocalInputError(
          "norm Schmidt bond shape is inconsistent");
    }
  }
  return shapes;
}

std::uint64_t ArithmeticFingerprint(
    const DistributedBlockMps &state,
    const std::vector<CanonicalNormBlockShape> &shapes) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashWord(kNormAlgorithmIdentity, &hash);
  HashString(state.source_circuit_fingerprint(), &hash);
  HashWord(state.partition_identity()->partition_fingerprint(), &hash);
  HashWord(state.partition_generation(), &hash);
  HashWord(shapes.size(), &hash);
  for (const auto &shape : shapes) {
    HashWord(shape.block_id, &hash);
    HashWord(shape.chi_left, &hash);
    HashWord(shape.physical_dimension, &hash);
    HashWord(shape.chi_right, &hash);
  }
  for (const auto &bond : state.bonds()) {
    HashWord(bond.left_block_id(), &hash);
    HashWord(bond.right_block_id(), &hash);
    HashWord(bond.singular_values().size(), &hash);
    for (const auto value : bond.singular_values()) {
      HashWord(DoubleBits(value), &hash);
    }
  }
  return hash;
}

std::vector<DistributedNormBlockExecutionKind> SelectBlockExecutionKinds(
    const DistributedBlockMps &state,
    const std::vector<CanonicalNormBlockShape> &shapes,
    const std::size_t logical_size) {
  std::vector<DistributedNormBlockExecutionKind> kinds;
  kinds.reserve(shapes.size());
  std::size_t environment_owner = 0;
  bool first_block = true;
  for (const auto &shape : shapes) {
    const auto shards = BlockShards(state, shape.block_id);
    const std::size_t owner = SelectBlockOwner(shards, logical_size);
    if (first_block) {
      environment_owner = owner;
      first_block = false;
    }
    bool full_bonds = true;
    std::vector<std::array<std::size_t, 3>> intervals;
    std::vector<bool> participates(logical_size, false);
    std::size_t remote_tensor_elements = 0;
    for (const auto *shard : shards) {
      const auto &begin = shard->logical_range().begin();
      const auto &extent = shard->logical_range().extent();
      full_bonds = full_bonds && begin[0] == 0 && begin[2] == 0 &&
                   extent[0] == shape.chi_left &&
                   extent[2] == shape.chi_right;
      intervals.push_back({begin[1], extent[1], shard->owner_rank()});
      participates.at(shard->owner_rank()) = true;
      if (shard->owner_rank() != owner) {
        remote_tensor_elements = sam::local::CheckedAdd(
            {remote_tensor_elements, shard->logical_range().element_count()});
      }
    }
    if (!full_bonds) {
      kinds.push_back(DistributedNormBlockExecutionKind::kOwnerGather);
      environment_owner = owner;
      continue;
    }
    std::sort(intervals.begin(), intervals.end(),
              [](const auto &left, const auto &right) {
                return left[0] < right[0];
              });
    std::size_t covered = 0;
    for (const auto &interval : intervals) {
      if (interval[1] == 0 || interval[0] != covered) {
        throw sam::local::LocalInputError(
            "norm physical slices overlap or leave a hole");
      }
      covered = sam::local::CheckedAdd({covered, interval[1]});
    }
    if (covered != shape.physical_dimension) {
      throw sam::local::LocalInputError(
          "norm physical slices do not cover the physical axis");
    }
    const std::size_t participant_count = static_cast<std::size_t>(
        std::count(participates.begin(), participates.end(), true));
    std::size_t partial_elements = 0;
    for (std::size_t rank = 0; rank < logical_size; ++rank) {
      if (!participates[rank]) continue;
      if (rank != environment_owner) {
        partial_elements = sam::local::CheckedAdd(
            {partial_elements,
             sam::local::CheckedMultiply({shape.chi_left, shape.chi_left})});
      }
      if (rank != owner) {
        partial_elements = sam::local::CheckedAdd(
            {partial_elements,
             sam::local::CheckedMultiply({shape.chi_right, shape.chi_right})});
      }
    }
    const std::size_t owner_gather_elements = sam::local::CheckedAdd(
        {remote_tensor_elements,
         environment_owner == owner
             ? 0
             : sam::local::CheckedMultiply(
                   {shape.chi_left, shape.chi_left})});
    const bool select_partial =
        participant_count > 1 && partial_elements <= owner_gather_elements;
    kinds.push_back(select_partial
                        ? DistributedNormBlockExecutionKind::
                              kPhysicalSlicePartial
                        : DistributedNormBlockExecutionKind::kOwnerGather);
    environment_owner = owner;
  }
  return kinds;
}

std::uint64_t RuntimeFingerprint(const DistributedBlockMps &state,
                                 const DistributedNormOptions &options,
                                 const CollectiveTransport &transport,
                                 const std::vector<
                                     DistributedNormBlockExecutionKind>
                                     &execution_kinds) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashWord(transport.process_group_fingerprint(), &hash);
  HashWord(transport.logical_size(), &hash);
  HashWord(options.output_tile_elements, &hash);
  HashWord(options.transfer_tile_elements, &hash);
  HashWord(DoubleBits(options.imaginary_absolute_tolerance), &hash);
  HashWord(DoubleBits(options.imaginary_relative_tolerance), &hash);
  HashWord(execution_kinds.size(), &hash);
  for (const auto kind : execution_kinds) {
    HashWord(static_cast<std::uint64_t>(kind), &hash);
  }
  for (const auto &shard : state.manifest()) {
    HashWord(shard.shard_id(), &hash);
    HashWord(shard.owner_rank(), &hash);
    HashString(shard.process_group_id(), &hash);
    for (const auto value : shard.logical_range().begin()) HashWord(value, &hash);
    for (const auto value : shard.logical_range().extent()) HashWord(value, &hash);
  }
  return hash;
}

void ValidateNormPlanningInputs(
    const CommittedGenerationSnapshot &snapshot,
    const DistributedNormOptions &options,
    const CollectiveTransport &transport) {
  if (options.output_tile_elements == 0 ||
      options.transfer_tile_elements == 0 ||
      !std::isfinite(options.imaginary_absolute_tolerance) ||
      !std::isfinite(options.imaginary_relative_tolerance) ||
      options.imaginary_absolute_tolerance < 0.0 ||
      options.imaginary_relative_tolerance < 0.0 ||
      transport.logical_rank() != snapshot.state().logical_rank() ||
      transport.logical_size() != snapshot.state().world_size()) {
    throw sam::local::LocalInputError(
        "distributed norm options are invalid");
  }
}

DistributedFailureCode NormPlanningFailureCode() noexcept {
  try {
    throw;
  } catch (const sam::local::ResourceLimit &) {
    return DistributedFailureCode::kResource;
  } catch (const std::bad_alloc &) {
    return DistributedFailureCode::kResource;
  } catch (const sam::local::NumericalFailure &) {
    return DistributedFailureCode::kNonFinite;
  } catch (const sam::local::LocalInputError &) {
    return DistributedFailureCode::kShape;
  } catch (...) {
    return DistributedFailureCode::kProtocolMismatch;
  }
}

[[noreturn]] void ThrowNormPlanningFailure(
    const DistributedFailureRecord &failure) {
  if (failure.code() == DistributedFailureCode::kResource) {
    throw sam::local::ResourceLimit("distributed norm planning failed");
  }
  if (failure.code() == DistributedFailureCode::kNonFinite) {
    throw sam::local::NumericalFailure("distributed norm planning failed");
  }
  if (failure.code() == DistributedFailureCode::kShape) {
    throw sam::local::LocalInputError("distributed norm planning failed");
  }
  throw sam::local::InternalFault("distributed norm planning failed");
}

std::uint64_t NormPlanningAttemptFingerprint(
    const CommittedGenerationSnapshot &snapshot,
    const DistributedNormOptions &options,
    const CollectiveTransport &transport) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashWord(kNormPlanningIdentity, &hash);
  HashWord(snapshot.canonical_identity_fingerprint(), &hash);
  HashWord(snapshot.generation(), &hash);
  HashWord(transport.process_group_fingerprint(), &hash);
  HashWord(transport.logical_size(), &hash);
  HashWord(options.output_tile_elements, &hash);
  HashWord(options.transfer_tile_elements, &hash);
  HashWord(DoubleBits(options.imaginary_absolute_tolerance), &hash);
  HashWord(DoubleBits(options.imaginary_relative_tolerance), &hash);
  return hash;
}

std::uint64_t NormPlanIdentityFingerprint(
    const DistributedNormPlan &plan) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashWord(kNormPlanningIdentity, &hash);
  HashWord(plan.arithmetic_fingerprint(), &hash);
  HashWord(plan.runtime_fingerprint(), &hash);
  HashWord(plan.block_shapes().size(), &hash);
  return hash;
}

}  // namespace

DistributedNormPlan::DistributedNormPlan(
    std::uint64_t snapshot_fingerprint, std::uint64_t generation,
    std::uint64_t process_group_fingerprint, std::size_t logical_rank,
    std::size_t logical_size, std::uint64_t arithmetic_fingerprint,
    std::uint64_t runtime_fingerprint,
    std::vector<CanonicalNormBlockShape> block_shapes,
    std::vector<DistributedNormBlockExecutionKind> block_execution_kinds,
    DistributedNormOptions options)
    : snapshot_fingerprint_(snapshot_fingerprint),
      generation_(generation),
      process_group_fingerprint_(process_group_fingerprint),
      logical_rank_(logical_rank),
      logical_size_(logical_size),
      arithmetic_fingerprint_(arithmetic_fingerprint),
      runtime_fingerprint_(runtime_fingerprint),
      block_shapes_(std::move(block_shapes)),
      block_execution_kinds_(std::move(block_execution_kinds)),
      options_(options) {}

std::uint64_t DistributedNormPlan::arithmetic_fingerprint() const noexcept {
  return arithmetic_fingerprint_;
}
std::uint64_t DistributedNormPlan::runtime_fingerprint() const noexcept {
  return runtime_fingerprint_;
}
const std::vector<CanonicalNormBlockShape> &
DistributedNormPlan::block_shapes() const noexcept {
  return block_shapes_;
}
const std::vector<DistributedNormBlockExecutionKind> &
DistributedNormPlan::block_execution_kinds() const noexcept {
  return block_execution_kinds_;
}
const DistributedNormOptions &DistributedNormPlan::options() const noexcept {
  return options_;
}

DistributedNormPlan PlanDistributedNorm(
    const CommittedGenerationSnapshot &snapshot,
    const DistributedNormOptions &options,
    CollectiveTransport &transport,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  sam::benchmark::ScopedPerformanceRegion plan_profile(
      performance_profile, sam::benchmark::PerformanceRegion::kNormPlan);
  const auto attempt_fingerprint =
      NormPlanningAttemptFingerprint(snapshot, options, transport);
  std::optional<DistributedNormPlan> plan;
  auto local_status = NoDistributedFailure();
  try {
    ValidateNormPlanningInputs(snapshot, options, transport);
    auto shapes = ValidateShapes(snapshot.state());
    const auto arithmetic = ArithmeticFingerprint(snapshot.state(), shapes);
    auto execution_kinds = SelectBlockExecutionKinds(
        snapshot.state(), shapes, transport.logical_size());
    const auto runtime = RuntimeFingerprint(snapshot.state(), options, transport,
                                            execution_kinds);
    plan.emplace(DistributedNormPlan(
        snapshot.canonical_identity_fingerprint(), snapshot.generation(),
        transport.process_group_fingerprint(), transport.logical_rank(),
        transport.logical_size(), arithmetic, runtime, std::move(shapes),
        std::move(execution_kinds),
        options));
  } catch (...) {
    local_status = BuildDistributedFailure(
        NormPlanningFailureCode(), transport.logical_rank(),
        kNormPlanningIdentity, 0);
  }

  const auto preparation_key = BuildCollectiveOperationKey(
      CollectiveOperationKeyInput{transport.process_group_fingerprint(),
                                  attempt_fingerprint, kNormPlanningIdentity, 0,
                                  snapshot.generation()});
  const auto agreed_preparation =
      transport.Agree(preparation_key, local_status);
  if (!agreed_preparation.ok()) {
    ThrowNormPlanningFailure(agreed_preparation);
  }
  if (!local_status.ok() || !plan.has_value()) {
    throw sam::local::InternalFault(
        "norm planning agreement accepted a local failure");
  }

  const auto identity_key = BuildCollectiveOperationKey(
      CollectiveOperationKeyInput{
          transport.process_group_fingerprint(),
          NormPlanIdentityFingerprint(*plan), kNormPlanningIdentity, 1,
          snapshot.generation()});
  const auto identity_status = NoDistributedFailure();
  const auto agreed_identity = transport.Agree(identity_key, identity_status);
  if (!agreed_identity.ok()) {
    throw sam::local::InternalFault(
        "distributed norm plan identity disagrees");
  }
  return std::move(*plan);
}

DistributedNormPlan PlanMemoryBoundedDistributedNorm(
    const CommittedGenerationSnapshot &snapshot,
    const DistributedNormOptions &preferred_options,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  sam::benchmark::ScopedPerformanceRegion plan_profile(
      performance_profile, sam::benchmark::PerformanceRegion::kNormPlan);
  const auto attempt_fingerprint =
      NormPlanningAttemptFingerprint(snapshot, preferred_options, transport);
  const auto memory_key = [&](const std::uint64_t phase) {
    return BuildCollectiveOperationKey(CollectiveOperationKeyInput{
        transport.process_group_fingerprint(), attempt_fingerprint,
        kNormMemoryPlanningIdentity, phase, snapshot.generation()});
  };

  std::size_t local_safe_tile = 0;
  std::size_t local_owner_gather_safe_tile = 0;
  std::size_t local_capacity = 0;
  auto local_status = NoDistributedFailure();
  try {
    if (ledger == nullptr) {
      throw sam::local::LocalInputError(
          "memory-bounded norm planning requires a memory ledger");
    }
    ValidateNormPlanningInputs(snapshot, preferred_options, transport);
    const auto shapes = ValidateShapes(snapshot.state());
    const auto execution_kinds = SelectBlockExecutionKinds(
        snapshot.state(), shapes, transport.logical_size());
    const auto topology = PrepareLocalNormTopology(
        snapshot.state(), shapes, transport.logical_rank(),
        transport.logical_size());
    if (topology.protocol_mismatch) {
      throw sam::local::InternalFault(
          "memory-bounded norm planning found an invalid local shard");
    }
    if (topology.nonfinite) {
      throw sam::local::NumericalFailure(
          "memory-bounded norm planning found a nonfinite local shard");
    }
    const auto headroom = ledger->available_headroom();
    local_capacity = headroom.available_total_bytes.has_value()
                         ? std::min(headroom.available_workspace_bytes,
                                    *headroom.available_total_bytes)
                         : headroom.available_workspace_bytes;
    const auto largest_physical = std::max_element(
        shapes.begin(), shapes.end(),
        [](const CanonicalNormBlockShape &left,
           const CanonicalNormBlockShape &right) {
          return left.physical_dimension < right.physical_dimension;
        })->physical_dimension;
    const auto largest_safe_tile = [&](const auto &kinds) {
      std::size_t low = 1;
      std::size_t high =
          std::min(preferred_options.transfer_tile_elements, largest_physical);
      if (MeasureLocalNormWorkspace(topology, shapes, kinds, low,
                                    transport.logical_rank())
              .bytes > local_capacity) {
        return std::size_t{0};
      }
      while (low < high) {
        const std::size_t middle = low + (high - low + 1) / 2;
        if (MeasureLocalNormWorkspace(topology, shapes, kinds, middle,
                                      transport.logical_rank())
                .bytes <= local_capacity) {
          low = middle;
        } else {
          high = middle - 1;
        }
      }
      return low;
    };
    local_safe_tile = largest_safe_tile(execution_kinds);
    const std::vector<DistributedNormBlockExecutionKind> owner_gather_kinds(
        shapes.size(), DistributedNormBlockExecutionKind::kOwnerGather);
    local_owner_gather_safe_tile = largest_safe_tile(owner_gather_kinds);
  } catch (...) {
    local_status = BuildDistributedFailure(
        NormPlanningFailureCode(), transport.logical_rank(),
        kNormMemoryPlanningIdentity, 0);
  }

  const auto agreed_preparation =
      transport.Agree(memory_key(0), local_status);
  if (!agreed_preparation.ok()) {
    ThrowNormPlanningFailure(agreed_preparation);
  }

  const FixedMetadataWords local_words{
      static_cast<std::uint64_t>(local_safe_tile),
      static_cast<std::uint64_t>(local_owner_gather_safe_tile),
      static_cast<std::uint64_t>(local_capacity)};
  const auto all_words = transport.ExchangeFixedWords(
      memory_key(1), local_words, local_words.size());
  std::size_t selected_tile = 0;
  std::size_t selected_owner_gather_tile = 0;
  bool use_owner_gather_fallback = false;
  local_status = NoDistributedFailure();
  try {
    const std::size_t expected_words = sam::local::CheckedMultiply(
        {transport.logical_size(), local_words.size()});
    if (all_words.size() != expected_words) {
      throw sam::local::InternalFault(
          "memory-bounded norm tile exchange has invalid width");
    }
    selected_tile = preferred_options.transfer_tile_elements;
    selected_owner_gather_tile = preferred_options.transfer_tile_elements;
    for (std::size_t rank = 0; rank < transport.logical_size(); ++rank) {
      const auto advertised = all_words[rank * local_words.size()];
      const auto owner_advertised =
          all_words[rank * local_words.size() + 1];
      if (advertised > preferred_options.transfer_tile_elements ||
          advertised > std::numeric_limits<std::size_t>::max() ||
          owner_advertised > preferred_options.transfer_tile_elements ||
          owner_advertised > std::numeric_limits<std::size_t>::max()) {
        throw sam::local::InternalFault(
            "memory-bounded norm tile exchange is invalid");
      }
      selected_tile = std::min(
          selected_tile, static_cast<std::size_t>(advertised));
      selected_owner_gather_tile = std::min(
          selected_owner_gather_tile,
          static_cast<std::size_t>(owner_advertised));
    }
    use_owner_gather_fallback = selected_tile == 0;
    if (use_owner_gather_fallback) selected_tile = selected_owner_gather_tile;
    if (selected_tile == 0) {
      local_status = BuildDistributedFailure(
          DistributedFailureCode::kResource, transport.logical_rank(),
          kNormMemoryPlanningIdentity, 2);
    }
  } catch (...) {
    local_status = BuildDistributedFailure(
        NormPlanningFailureCode(), transport.logical_rank(),
        kNormMemoryPlanningIdentity, 2);
  }
  const auto agreed_selection =
      transport.Agree(memory_key(2), local_status);
  if (!agreed_selection.ok()) {
    ThrowNormPlanningFailure(agreed_selection);
  }

  auto selected_options = preferred_options;
  selected_options.transfer_tile_elements = selected_tile;
  auto selected_plan =
      PlanDistributedNorm(snapshot, selected_options, transport,
                          performance_profile);
  if (use_owner_gather_fallback) {
    selected_plan.block_execution_kinds_.assign(
        selected_plan.block_shapes_.size(),
        DistributedNormBlockExecutionKind::kOwnerGather);
    selected_plan.runtime_fingerprint_ = RuntimeFingerprint(
        snapshot.state(), selected_options, transport,
        selected_plan.block_execution_kinds_);
  }
  const auto final_identity_key = BuildCollectiveOperationKey(
      CollectiveOperationKeyInput{transport.process_group_fingerprint(),
                                  NormPlanIdentityFingerprint(selected_plan),
                                  kNormMemoryPlanningIdentity, 3,
                                  snapshot.generation()});
  if (!transport.Agree(final_identity_key, NoDistributedFailure()).ok()) {
    throw sam::local::InternalFault(
        "memory-bounded norm fallback identity disagrees");
  }
  return selected_plan;
}

VerifiedDistributedNorm ComputeDistributedNorm(
    const CommittedGenerationSnapshot &snapshot,
    const DistributedNormPlan &plan, CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  const bool binding_ok =
      ledger != nullptr &&
      plan.snapshot_fingerprint_ ==
          snapshot.canonical_identity_fingerprint() &&
      plan.generation_ == snapshot.generation() &&
      plan.process_group_fingerprint_ ==
          transport.process_group_fingerprint() &&
      plan.logical_rank_ == transport.logical_rank() &&
      plan.logical_size_ == transport.logical_size();
  const auto binding_key =
      BuildCollectiveOperationKey(CollectiveOperationKeyInput{
          transport.process_group_fingerprint(), plan.runtime_fingerprint_,
          kNormAlgorithmIdentity, 0, snapshot.generation()});
  const auto binding_status =
      binding_ok
          ? NoDistributedFailure()
          : BuildDistributedFailure(DistributedFailureCode::kProtocolMismatch,
                                    transport.logical_rank(),
                                    kNormAlgorithmIdentity, 0);
  if (!transport.Agree(binding_key, binding_status).ok()) {
    throw sam::local::LocalInputError("distributed norm plan binding is stale");
  }

  std::optional<LocalNormTopology> topology;
  std::optional<LocalNormWorkspace> workspace;
  bool local_protocol_mismatch = false;
  bool local_nonfinite = false;
  bool local_resource = false;
  try {
    topology.emplace(PrepareLocalNormTopology(
        snapshot.state(), plan.block_shapes_, transport.logical_rank(),
        transport.logical_size()));
    workspace.emplace(MeasureLocalNormWorkspace(
        *topology, plan.block_shapes_, plan.block_execution_kinds_,
        plan.options_.transfer_tile_elements,
        transport.logical_rank()));
    local_protocol_mismatch = topology->protocol_mismatch;
    local_nonfinite = topology->nonfinite;
  } catch (const std::bad_alloc &) {
    local_resource = true;
  } catch (const sam::local::ResourceLimit &) {
    local_resource = true;
  } catch (...) {
    local_protocol_mismatch = true;
  }
  const auto preflight_key =
      BuildCollectiveOperationKey(CollectiveOperationKeyInput{
          transport.process_group_fingerprint(), plan.runtime_fingerprint_,
          kNormAlgorithmIdentity, 1, snapshot.generation()});
  const auto preflight_status =
      local_resource
          ? BuildDistributedFailure(DistributedFailureCode::kResource,
                                    transport.logical_rank(),
                                    kNormAlgorithmIdentity, 1)
          : local_protocol_mismatch
                ? BuildDistributedFailure(
                      DistributedFailureCode::kProtocolMismatch,
                      transport.logical_rank(), kNormAlgorithmIdentity, 1)
                : local_nonfinite
                      ? BuildDistributedFailure(
                            DistributedFailureCode::kNonFinite,
                            transport.logical_rank(), kNormAlgorithmIdentity,
                            1)
                      : NoDistributedFailure();
  const auto preflight_agreement =
      transport.Agree(preflight_key, preflight_status);
  if (!preflight_agreement.ok()) {
    if (preflight_agreement.code() == DistributedFailureCode::kResource) {
      throw sam::local::ResourceLimit("distributed norm preflight failed");
    }
    if (preflight_agreement.code() == DistributedFailureCode::kNonFinite) {
      throw sam::local::NumericalFailure(
          "distributed norm input contains a nonfinite value");
    }
    throw sam::local::InternalFault(
        "distributed norm shard preflight failed");
  }
  if (!topology.has_value() || !workspace.has_value()) {
    throw sam::local::InternalFault(
        "distributed norm preflight lost its local preparation");
  }
  const auto &block_shards = topology->block_shards;
  const auto &block_owners = topology->block_owners;
  const std::size_t max_assembled = workspace->max_assembled;
  const std::size_t max_wire = workspace->max_wire;
  const std::size_t max_environment = workspace->max_environment;
  const std::size_t max_next = workspace->max_next;
  const std::size_t max_panel = workspace->max_panel;
  const std::size_t workspace_bytes = workspace->bytes;
  std::optional<sam::local::MemoryReservation> reservation;
  std::vector<Complex> assembled;
  std::vector<Complex> wire;
  std::vector<Complex> environment;
  std::vector<Complex> next;
  std::vector<Complex> x;
  std::vector<Complex> y;
  std::vector<Complex> x2;
  std::vector<Complex> y2;
  bool allocation_ok = true;
  try {
    if (workspace_bytes != 0) {
      reservation.emplace(ledger->ReserveWorkspace(workspace_bytes));
    }
    assembled.resize(max_assembled);
    wire.resize(max_wire);
    environment.reserve(max_environment);
    next.resize(max_next);
    x.resize(max_panel);
    y.resize(max_panel);
    x2.resize(max_panel);
    y2.resize(max_panel);
  } catch (const std::exception &) {
    allocation_ok = false;
  }
  const auto allocation_key =
      BuildCollectiveOperationKey(CollectiveOperationKeyInput{
          transport.process_group_fingerprint(), plan.runtime_fingerprint_,
          kNormAlgorithmIdentity, 2, snapshot.generation()});
  const auto allocation_status =
      allocation_ok
          ? NoDistributedFailure()
          : BuildDistributedFailure(DistributedFailureCode::kResource,
                                    transport.logical_rank(),
                                    kNormAlgorithmIdentity, 2);
  if (!transport.Agree(allocation_key, allocation_status).ok()) {
    throw sam::local::ResourceLimit(
        "distributed norm workspace allocation was rejected");
  }

  std::uint64_t phase_ordinal = 3;
  std::size_t frame_ordinal = 0;
  std::size_t environment_owner = block_owners.front();
  if (transport.logical_rank() == environment_owner) {
    environment.assign(1, Complex{1.0, 0.0});
  }
  for (std::size_t block_index = 0;
       block_index < plan.block_shapes_.size(); ++block_index) {
    const auto &shape = plan.block_shapes_[block_index];
    const auto &shards = block_shards[block_index];
    const std::size_t owner = block_owners[block_index];
    bool block_protocol_mismatch = false;
    bool block_nonfinite = false;
    bool block_resource = false;
    const auto execution_kind = plan.block_execution_kinds_[block_index];
    if (execution_kind ==
        DistributedNormBlockExecutionKind::kPhysicalSlicePartial) {
      const std::size_t environment_elements =
          sam::local::CheckedMultiply({shape.chi_left, shape.chi_left});
      const std::size_t partial_elements =
          sam::local::CheckedMultiply({shape.chi_right, shape.chi_right});
      {
        sam::benchmark::ScopedPerformanceRegion environment_profile(
            performance_profile,
            sam::benchmark::PerformanceRegion::kNormEnvironmentDistribution);
        for (std::size_t rank = 0; rank < transport.logical_size(); ++rank) {
          if (!RankOwnsAnyShard(shards, rank) || rank == environment_owner) {
            continue;
          }
          const std::vector<Complex> *source =
              transport.logical_rank() == environment_owner ? &environment
                                                            : nullptr;
          TransferPayload(environment_owner, rank, environment_elements,
                          frame_ordinal++, source, &wire, plan, snapshot,
                          &transport, &phase_ordinal,
                          &block_protocol_mismatch);
          if (transport.logical_rank() == rank &&
              !block_protocol_mismatch) {
            environment.assign(wire.begin(),
                               wire.begin() + environment_elements);
          }
        }
      }

      const bool local_participant =
          RankOwnsAnyShard(shards, transport.logical_rank());
      if (local_participant && !block_protocol_mismatch) {
        std::fill_n(next.begin(), partial_elements, Complex{});
        bool first_local_panel = true;
        for (const auto *shard : shards) {
          if (shard->owner_rank() != transport.logical_rank()) continue;
          const auto *local =
              FindLocalShard(snapshot.state(), shard->shard_id());
          if (local == nullptr) {
            block_protocol_mismatch = true;
            continue;
          }
          const auto &begin = shard->logical_range().begin();
          const auto &extent = shard->logical_range().extent();
          const std::size_t physical_end =
              sam::local::CheckedAdd({begin[1], extent[1]});
          for (std::size_t tile_begin = begin[1];
               tile_begin < physical_end;) {
            const std::size_t tile_count = std::min(
                plan.options_.transfer_tile_elements,
                physical_end - tile_begin);
            try {
              {
                sam::benchmark::ScopedPerformanceRegion pack_profile(
                    performance_profile,
                    sam::benchmark::PerformanceRegion::kNormTensorPackTransfer);
                const auto intersection =
                    IntersectPhysicalTile(*shard, tile_begin, tile_count);
                PackShardPhysicalIntersection(*shard, local->payload(),
                                              intersection, &wire);
              }
              {
                sam::benchmark::ScopedPerformanceRegion contraction_profile(
                    performance_profile,
                    sam::benchmark::PerformanceRegion::kNormLocalContraction);
                ContractBlockPanelMatrixized(
                    wire, shape, tile_count, environment, first_local_panel,
                    &next, &x, &y, &x2, &y2);
              }
              first_local_panel = false;
            } catch (const std::bad_alloc &) {
              block_resource = true;
            } catch (const sam::local::ResourceLimit &) {
              block_resource = true;
            } catch (const sam::local::NumericalFailure &) {
              block_nonfinite = true;
            } catch (...) {
              block_protocol_mismatch = true;
            }
            tile_begin += tile_count;
          }
        }
        if (first_local_panel) block_protocol_mismatch = true;
      }

      if (transport.logical_rank() == owner) {
        std::fill_n(assembled.begin(), partial_elements, Complex{});
      }
      {
        sam::benchmark::ScopedPerformanceRegion reduction_profile(
            performance_profile,
            sam::benchmark::PerformanceRegion::kNormPartialReduction);
        for (std::size_t rank = 0; rank < transport.logical_size(); ++rank) {
          if (!RankOwnsAnyShard(shards, rank)) continue;
          const std::vector<Complex> *contribution = nullptr;
          if (rank == owner) {
            if (transport.logical_rank() == owner) contribution = &next;
          } else {
            TransferPayload(rank, owner, partial_elements, frame_ordinal++,
                            &next, &wire, plan, snapshot, &transport,
                            &phase_ordinal, &block_protocol_mismatch);
            if (transport.logical_rank() == owner) contribution = &wire;
          }
          if (transport.logical_rank() == owner && contribution != nullptr &&
              !block_protocol_mismatch && !block_resource &&
              !block_nonfinite) {
            for (std::size_t element = 0; element < partial_elements;
                 ++element) {
              assembled[element] += (*contribution)[element];
            }
          }
        }
      }
      if (transport.logical_rank() == owner && !block_protocol_mismatch &&
          !block_resource && !block_nonfinite) {
        try {
          std::copy_n(assembled.begin(), partial_elements, next.begin());
          const std::vector<double> *lambda =
              block_index < snapshot.state().bonds().size()
                  ? &snapshot.state()
                         .bonds()[block_index]
                         .singular_values()
                  : nullptr;
          sam::benchmark::ScopedPerformanceRegion schmidt_profile(
              performance_profile,
              sam::benchmark::PerformanceRegion::kNormSchmidt);
          ApplyNormSchmidtWeights(lambda, shape.chi_right, &next);
        } catch (const sam::local::NumericalFailure &) {
          block_nonfinite = true;
        } catch (...) {
          block_protocol_mismatch = true;
        }
      }
      if (transport.logical_rank() == environment_owner &&
          environment_owner != owner) {
        environment.clear();
      }
      environment_owner = owner;
    } else {
    if (environment_owner != owner) {
      sam::benchmark::ScopedPerformanceRegion environment_profile(
          performance_profile,
          sam::benchmark::PerformanceRegion::kNormEnvironmentDistribution);
      // Move the complete environment once at a block-owner boundary. The
      // old kernel routed individual environment entries inside nested loops.
      const std::size_t count =
          sam::local::CheckedMultiply({shape.chi_left, shape.chi_left});
      const std::vector<Complex> *source =
          transport.logical_rank() == environment_owner ? &environment
                                                        : nullptr;
      TransferPayload(environment_owner, owner, count, frame_ordinal++, source,
                      &wire, plan, snapshot, &transport, &phase_ordinal,
                      &block_protocol_mismatch);
      if (transport.logical_rank() == owner && !block_protocol_mismatch) {
        environment.assign(wire.begin(), wire.begin() + count);
      }
      if (transport.logical_rank() == environment_owner) environment.clear();
      environment_owner = owner;
    }

    const std::vector<double> *lambda =
        block_index < snapshot.state().bonds().size()
            ? &snapshot.state().bonds()[block_index].singular_values()
            : nullptr;
    const std::size_t batch = std::min(
        shape.physical_dimension, plan.options_.transfer_tile_elements);
    bool first_panel = true;
    for (std::size_t tile_begin = 0;
         tile_begin < shape.physical_dimension;) {
      const std::size_t tile_count =
          std::min(batch, shape.physical_dimension - tile_begin);
      const std::size_t panel_elements = sam::local::CheckedMultiply(
          {shape.chi_left, tile_count, shape.chi_right});
      if (transport.logical_rank() == owner) {
        std::fill_n(assembled.begin(), panel_elements, Complex{});
      }
      for (const auto *shard : shards) {
        sam::benchmark::ScopedPerformanceRegion pack_transfer_profile(
            performance_profile,
            sam::benchmark::PerformanceRegion::kNormTensorPackTransfer);
        const auto intersection =
            IntersectPhysicalTile(*shard, tile_begin, tile_count);
        if (intersection.count == 0) continue;
        const std::vector<Complex> *local_payload = nullptr;
        if (transport.logical_rank() == shard->owner_rank()) {
          const auto *local =
              FindLocalShard(snapshot.state(), shard->shard_id());
          local_payload = local == nullptr ? nullptr : &local->payload();
          try {
            if (local_payload == nullptr) {
              block_protocol_mismatch = true;
            } else {
              PackShardPhysicalIntersection(*shard, *local_payload,
                                            intersection, &wire);
            }
          } catch (const std::bad_alloc &) {
            block_resource = true;
          } catch (const sam::local::ResourceLimit &) {
            block_resource = true;
          } catch (...) {
            block_protocol_mismatch = true;
          }
        }
        if (shard->owner_rank() != owner) {
          TransferPayload(shard->owner_rank(), owner,
                          intersection.element_count, frame_ordinal++, &wire,
                          &wire, plan, snapshot,
                          &transport, &phase_ordinal,
                          &block_protocol_mismatch);
        }
        if (transport.logical_rank() == owner && !block_protocol_mismatch &&
            !block_resource) {
          try {
            CopyPackedIntersectionIntoPanel(
                *shard, intersection, tile_begin, tile_count, wire,
                &assembled);
          } catch (const std::bad_alloc &) {
            block_resource = true;
          } catch (const sam::local::ResourceLimit &) {
            block_resource = true;
          } catch (...) {
            block_protocol_mismatch = true;
          }
        }
      }
      if (transport.logical_rank() == owner && !block_protocol_mismatch &&
          !block_resource) {
        try {
          sam::benchmark::ScopedPerformanceRegion contraction_profile(
              performance_profile,
              sam::benchmark::PerformanceRegion::kNormLocalContraction);
          ContractBlockPanelMatrixized(
              assembled, shape, tile_count, environment, first_panel, &next,
              &x, &y, &x2, &y2);
        } catch (const std::bad_alloc &) {
          block_resource = true;
        } catch (const sam::local::ResourceLimit &) {
          block_resource = true;
        } catch (const sam::local::NumericalFailure &) {
          block_nonfinite = true;
        } catch (...) {
          block_protocol_mismatch = true;
        }
      }
      first_panel = false;
      tile_begin += tile_count;
    }
    if (transport.logical_rank() == owner && !block_protocol_mismatch &&
        !block_resource && !block_nonfinite) {
      try {
        sam::benchmark::ScopedPerformanceRegion schmidt_profile(
            performance_profile,
            sam::benchmark::PerformanceRegion::kNormSchmidt);
        ApplyNormSchmidtWeights(lambda, shape.chi_right, &next);
      } catch (const sam::local::NumericalFailure &) {
        block_nonfinite = true;
      } catch (...) {
        block_protocol_mismatch = true;
      }
    }
    }
    const auto block_key =
        BuildCollectiveOperationKey(CollectiveOperationKeyInput{
            transport.process_group_fingerprint(), plan.runtime_fingerprint_,
            kNormAlgorithmIdentity, phase_ordinal++, snapshot.generation()});
    const auto block_status =
        block_resource
            ? BuildDistributedFailure(DistributedFailureCode::kResource,
                                      transport.logical_rank(),
                                      kNormAlgorithmIdentity,
                                      block_key.phase_ordinal())
            : block_protocol_mismatch
                  ? BuildDistributedFailure(
                        DistributedFailureCode::kProtocolMismatch,
                        transport.logical_rank(), kNormAlgorithmIdentity,
                        block_key.phase_ordinal())
                  : block_nonfinite
                        ? BuildDistributedFailure(
                              DistributedFailureCode::kNonFinite,
                              transport.logical_rank(), kNormAlgorithmIdentity,
                              block_key.phase_ordinal())
                        : NoDistributedFailure();
    const auto block_agreement = transport.Agree(block_key, block_status);
    if (!block_agreement.ok()) {
      if (block_agreement.code() == DistributedFailureCode::kResource) {
        throw sam::local::ResourceLimit(
            "distributed norm block workspace failed");
      }
      if (block_agreement.code() == DistributedFailureCode::kNonFinite) {
        throw sam::local::NumericalFailure(
            "distributed norm produced a nonfinite environment");
      }
      throw sam::local::InternalFault(
          "distributed norm block transfer failed validation");
    }
    if (transport.logical_rank() == owner) {
      const std::size_t count =
          sam::local::CheckedMultiply({shape.chi_right, shape.chi_right});
      environment.assign(next.begin(), next.begin() + count);
    }
  }

  const std::size_t final_owner = block_owners.back();
  Complex local_final{};
  bool final_protocol_mismatch = false;
  if (transport.logical_rank() == final_owner) {
    if (environment.size() != 1) {
      final_protocol_mismatch = true;
    } else {
      local_final = environment.front();
    }
  }
  FixedMetadataWords final_words(2, 0);
  if (transport.logical_rank() == final_owner && !final_protocol_mismatch) {
    final_words[0] = DoubleBits(local_final.real());
    final_words[1] = DoubleBits(local_final.imag());
  }
  const auto final_transfer_key =
      BuildCollectiveOperationKey(CollectiveOperationKeyInput{
          transport.process_group_fingerprint(), plan.runtime_fingerprint_,
          kNormAlgorithmIdentity, phase_ordinal++, snapshot.generation()});
  std::vector<std::uint64_t> gathered;
  {
    sam::benchmark::ScopedPerformanceRegion partial_reduction_profile(
        performance_profile,
        sam::benchmark::PerformanceRegion::kNormPartialReduction);
    gathered = transport.ExchangeFixedWords(final_transfer_key, final_words, 2);
  }
  Complex final_value{};
  {
    sam::benchmark::ScopedPerformanceRegion final_verification_profile(
        performance_profile,
        sam::benchmark::PerformanceRegion::kNormFinalVerification);
    const std::size_t final_offset = final_owner * 2;
    double final_real = 0.0;
    double final_imaginary = 0.0;
    if (gathered.size() != transport.logical_size() * 2 ||
        final_offset + 1 >= gathered.size()) {
      final_protocol_mismatch = true;
    } else {
      std::memcpy(&final_real, &gathered[final_offset], sizeof(final_real));
      std::memcpy(&final_imaginary, &gathered[final_offset + 1],
                  sizeof(final_imaginary));
    }
    final_value = Complex{final_real, final_imaginary};
    const auto imaginary_limit =
        plan.options_.imaginary_absolute_tolerance +
        plan.options_.imaginary_relative_tolerance *
            std::abs(final_value.real());
    const bool final_ok =
        std::isfinite(final_value.real()) &&
        std::isfinite(final_value.imag()) && final_value.real() > 0.0 &&
        std::abs(final_value.imag()) <= imaginary_limit;
    const auto final_key =
        BuildCollectiveOperationKey(CollectiveOperationKeyInput{
            transport.process_group_fingerprint(), plan.runtime_fingerprint_,
            kNormAlgorithmIdentity, phase_ordinal++, snapshot.generation()});
    const auto final_status =
        final_protocol_mismatch
            ? BuildDistributedFailure(
                  DistributedFailureCode::kProtocolMismatch,
                  transport.logical_rank(), kNormAlgorithmIdentity,
                  final_key.phase_ordinal())
            : final_ok
                  ? NoDistributedFailure()
                  : BuildDistributedFailure(
                        DistributedFailureCode::kNonFinite,
                        transport.logical_rank(), kNormAlgorithmIdentity,
                        final_key.phase_ordinal());
    const auto final_agreement = transport.Agree(final_key, final_status);
    if (!final_agreement.ok()) {
      if (final_agreement.code() ==
          DistributedFailureCode::kProtocolMismatch) {
        throw sam::local::InternalFault(
            "distributed norm final transfer failed validation");
      }
      throw sam::local::NumericalFailure(
          "distributed norm final scalar failed scientific validation");
    }
  }
  return VerifiedDistributedNorm(
      snapshot.generation(), snapshot.canonical_identity_fingerprint(),
      plan.arithmetic_fingerprint_, final_value.real(),
      std::abs(final_value.imag()));
}

#if defined(SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS) && \
    SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS == 1
void detail::DistributedNormTestPeer::FailShapeAllocationAfter(
    std::size_t successful_calls) noexcept {
  g_norm_shape_failure_countdown = successful_calls;
}
#endif

}  // namespace sam::distributed
