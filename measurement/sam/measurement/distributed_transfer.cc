#include "measurement/distributed_transfer.h"

#include "local/local_errors.h"
#include "measurement/transfer_kernels.h"
#include "measurement/contraction_query_graph.h"
#include "measurement/fixed_environment_plan.h"
#include "measurement/initial_distribution_cache.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <new>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace sam::measurement {
namespace {

constexpr std::uint64_t kTransferEvent = UINT64_C(0x5354414745375401);

bool Finite(const sam::Complex value) noexcept {
  return std::isfinite(value.real()) && std::isfinite(value.imag());
}

std::uint64_t DoubleBits(const double value) noexcept {
  std::uint64_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value), "binary64 is required");
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

double BitsDouble(const std::uint64_t bits) noexcept {
  double value = 0.0;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

template <typename Function>
std::size_t ParallelSlots(const std::size_t slot_count,
                          const std::size_t requested_threads,
                          Function &&function) {
  if (slot_count == 0 || requested_threads == 0 ||
      requested_threads >
          static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw local::LocalInputError("batched transfer parallel shape is invalid");
  }
  std::vector<std::exception_ptr> failures(slot_count);
  std::size_t observed_threads = 1;
#if defined(_OPENMP)
#pragma omp parallel num_threads(static_cast<int>(requested_threads)) \
    if (requested_threads > 1)
  {
#pragma omp single
    { observed_threads = static_cast<std::size_t>(omp_get_num_threads()); }
#pragma omp for schedule(static)
    for (std::ptrdiff_t slot = 0;
         slot < static_cast<std::ptrdiff_t>(slot_count); ++slot) {
      try {
        function(static_cast<std::size_t>(slot));
      } catch (...) {
        failures[static_cast<std::size_t>(slot)] = std::current_exception();
      }
    }
  }
#else
  for (std::size_t slot = 0; slot < slot_count; ++slot) {
    try {
      function(slot);
    } catch (...) {
      failures[slot] = std::current_exception();
    }
  }
#endif
  for (const auto &failure : failures) {
    if (failure != nullptr) std::rethrow_exception(failure);
  }
  return observed_threads;
}

}  // namespace

struct DistributedTransfer::Impl final {
  struct Shard final {
    const distributed::LogicalTensorShard *logical;
    const std::vector<sam::Complex> *local_payload;
  };

  struct Block final {
    std::size_t block_id;
    std::vector<std::size_t> site_ids;
    std::size_t chi_left;
    std::size_t physical_dimension;
    std::size_t chi_right;
    std::size_t owner_rank;
    std::vector<Shard> shards;
    const std::vector<double> *following_schmidt;
  };

  Impl(const distributed::DistributedBlockMps &state_input,
       std::vector<std::size_t> bit_order_input,
       const TransferOptions options_input,
       distributed::CollectiveTransport &transport_input,
       std::shared_ptr<local::MemoryLedger> ledger_input,
       sam::benchmark::PerformanceProfileRecorder *performance_profile_input, bool right_canonical_input)
      : state(state_input),
        bit_order(std::move(bit_order_input)),
        options(options_input),
        transport(transport_input),
        ledger(std::move(ledger_input)),
        performance_profile(performance_profile_input),
        right_canonical(right_canonical_input) {
    ValidateAndBind();
  }

  const distributed::DistributedBlockMps &state;
  std::vector<std::size_t> bit_order;
  TransferOptions options;
  distributed::CollectiveTransport &transport;
  std::shared_ptr<local::MemoryLedger> ledger;
  sam::benchmark::PerformanceProfileRecorder *performance_profile;
  std::vector<Block> blocks;
  std::vector<OwnedRightEnvironment> right_environments;
  std::vector<local::MemoryReservation> right_environment_reservations;
  bool right_environments_ready = false;
  double sampling_norm=0;
  InitialDistributionCache initial_distribution;
  bool right_canonical = false;
  std::shared_ptr<bool> sampling_workspace_active =
      std::make_shared<bool>(false);
  mutable std::uint64_t phase = 0;
  std::uint64_t schedule_fingerprint = 0;

  distributed::CollectiveOperationKey Key() const {
    if (phase == std::numeric_limits<std::uint64_t>::max()) {
      throw local::ResourceLimit("measurement collective phase overflows");
    }
    return distributed::BuildCollectiveOperationKey(
        {transport.process_group_fingerprint(), schedule_fingerprint,
         kTransferEvent, phase++, state.state_generation()});
  }

  void RequireAgreement(
      const distributed::DistributedFailureRecord &agreed) const {
    if (agreed.ok()) return;
    if (agreed.code() == distributed::DistributedFailureCode::kResource) {
      throw local::ResourceLimit("distributed measurement resource failure");
    }
    if (agreed.code() == distributed::DistributedFailureCode::kNonFinite) {
      throw local::NumericalFailure("distributed measurement is nonfinite");
    }
    throw local::InternalFault("distributed measurement protocol failed");
  }

  template <typename Function>
  void RunAgreedLocal(Function &&function) const {
    auto local_status = distributed::NoDistributedFailure();
    try {
      std::forward<Function>(function)();
    } catch (const local::ResourceLimit &) {
      local_status = distributed::BuildDistributedFailure(
          distributed::DistributedFailureCode::kResource,
          transport.logical_rank(), kTransferEvent, phase);
    } catch (const std::bad_alloc &) {
      local_status = distributed::BuildDistributedFailure(
          distributed::DistributedFailureCode::kResource,
          transport.logical_rank(), kTransferEvent, phase);
    } catch (const local::NumericalFailure &) {
      local_status = distributed::BuildDistributedFailure(
          distributed::DistributedFailureCode::kNonFinite,
          transport.logical_rank(), kTransferEvent, phase);
    } catch (...) {
      local_status = distributed::BuildDistributedFailure(
          distributed::DistributedFailureCode::kProtocolMismatch,
          transport.logical_rank(), kTransferEvent, phase);
    }
    RequireAgreement(transport.Agree(Key(), local_status));
  }

  template <typename Function>
  void RunAgreedOnOwner(const std::size_t owner, Function &&function) const {
    RunAgreedLocal([&] {
      if (transport.logical_rank() == owner) {
        std::forward<Function>(function)();
      }
    });
  }

  void ValidateAndBind() {
    if (options.transfer_tile_elements == 0 ||
        !std::isfinite(options.negative_roundoff_absolute) ||
        !std::isfinite(options.hermitian_imag_absolute) ||
        !std::isfinite(options.hermitian_imag_relative) ||
        options.negative_roundoff_absolute < 0.0 ||
        options.hermitian_imag_absolute < 0.0 ||
        options.hermitian_imag_relative < 0.0) {
      throw local::LocalInputError("measurement transfer options are invalid");
    }
    if (ledger == nullptr || !state.formal_bound() ||
        state.partition_identity() == nullptr ||
        state.logical_rank() != transport.logical_rank() ||
        state.world_size() != transport.logical_size()) {
      throw local::LocalInputError(
          "measurement transfer state/runtime binding is invalid");
    }
    if (options.numerical_backend &&
        !options.numerical_backend->IsBound(state, ledger)) {
      throw local::LocalInputError("measurement numerical backend binding differs");
    }
    schedule_fingerprint = state.partition_identity()->fingerprint();
    if(options.verified_norm_squared) {
      sampling_norm=*options.verified_norm_squared;
      if(!std::isfinite(sampling_norm)||sampling_norm<=0)
        throw local::LocalInputError("verified sampling norm is invalid");
      schedule_fingerprint^=DoubleBits(sampling_norm);
    }

    std::unordered_set<std::size_t> active_sites;
    for (const auto &partition_block :
         state.partition_identity()->ordered_blocks()) {
      for (const auto site : partition_block.physical_site_ids) {
        if (!active_sites.insert(site).second) {
          throw local::LocalInputError(
              "measurement partition contains a duplicate site");
        }
      }
      if (state.native_storage()) {
        const auto ordinal = blocks.size();
        const auto &metadata = state.native_storage()->blocks().at(ordinal);
        const auto &shape = metadata.canonical_shape;
        if (metadata.block_id != partition_block.block_id ||
            shape[1] != local::CheckedPowerOfTwo(partition_block.physical_site_ids.size()) ||
            metadata.world_rank_by_grid_slot.empty()) {
          throw local::LocalInputError("native measurement block binding is invalid");
        }
        blocks.push_back({partition_block.block_id, partition_block.physical_site_ids,
                          shape[0], shape[1], shape[2],
                          metadata.world_rank_by_grid_slot.front(), {}, nullptr});
        continue;
      }
      const distributed::LogicalTensorShard *first = nullptr;
      std::vector<Shard> block_shards;
      std::vector<std::size_t> owned_elements(transport.logical_size(), 0);
      for (const auto &shard : state.manifest()) {
        if (shard.block_id() != partition_block.block_id) continue;
        if (first == nullptr) first = &shard;
        if (shard.global_shape().rank() != 3 ||
            shard.global_shape().extents() !=
                first->global_shape().extents()) {
          throw local::LocalInputError(
              "measurement block shards disagree on rank-three shape");
        }
        const auto &shape = shard.global_shape().extents();
        const auto &begin = shard.logical_range().begin();
        const auto &extent = shard.logical_range().extent();
        if (begin.size() != 3 || extent.size() != 3 || begin[0] != 0 ||
            begin[2] != 0 || extent[0] != shape[0] ||
            extent[2] != shape[2] || extent[1] == 0) {
          throw local::LocalInputError(
              "measurement requires physical-axis tensor shards");
        }
        const std::vector<sam::Complex> *local_payload = nullptr;
        if (shard.owner_rank() == state.logical_rank()) {
          for (const auto &local_shard : state.local_shards()) {
            if (local_shard.logical().shard_id() == shard.shard_id()) {
              if (local_payload != nullptr) {
                throw local::LocalInputError(
                    "measurement shard has duplicate local payloads");
              }
              local_payload = &local_shard.payload();
            }
          }
          if (local_payload == nullptr ||
              local_payload->size() != shard.logical_range().element_count()) {
              throw local::LocalInputError(
                  "measurement owner is missing its shard payload");
          }
        }
        owned_elements.at(shard.owner_rank()) = local::CheckedAdd(
            {owned_elements.at(shard.owner_rank()),
             shard.logical_range().element_count()});
        block_shards.push_back({&shard, local_payload});
      }
      if (first == nullptr) {
        throw local::LocalInputError("measurement block has no tensor shards");
      }
      const auto &shape = first->global_shape().extents();
      if (shape[1] !=
          local::CheckedPowerOfTwo(partition_block.physical_site_ids.size())) {
        throw local::LocalInputError(
            "measurement block physical dimension does not match its sites");
      }
      std::sort(block_shards.begin(), block_shards.end(),
                [](const Shard &left, const Shard &right) {
                  return left.logical->logical_range().begin()[1] <
                         right.logical->logical_range().begin()[1];
                });
      std::size_t physical_begin = 0;
      for (const auto &binding : block_shards) {
        const auto &range = binding.logical->logical_range();
        if (range.begin()[1] != physical_begin ||
            range.extent()[1] > shape[1] - physical_begin) {
          throw local::LocalInputError(
              "measurement physical shards have a gap or overlap");
        }
        physical_begin =
            local::CheckedAdd({physical_begin, range.extent()[1]});
      }
      if (physical_begin != shape[1]) {
        throw local::LocalInputError(
            "measurement physical shards do not cover the block");
      }
      const std::size_t owner = static_cast<std::size_t>(std::distance(
          owned_elements.begin(),
          std::max_element(owned_elements.begin(), owned_elements.end())));
      blocks.push_back({partition_block.block_id,
                        partition_block.physical_site_ids, shape[0], shape[1],
                        shape[2], owner, std::move(block_shards), nullptr});
    }
    if (blocks.empty() || blocks.front().chi_left != 1 ||
        blocks.back().chi_right != 1) {
      throw local::LocalInputError(
          "measurement canonical state must have scalar boundaries");
    }
    for (std::size_t index = 0; index + 1 < blocks.size(); ++index) {
      if (blocks[index].chi_right != blocks[index + 1].chi_left) {
        throw local::LocalInputError(
            "measurement adjacent virtual dimensions do not match");
      }
      const distributed::DistributedSchmidtBond *matching = nullptr;
      for (const auto &bond : state.bonds()) {
        if (bond.left_block_id() == blocks[index].block_id &&
            bond.right_block_id() == blocks[index + 1].block_id) {
          if (matching != nullptr) {
            throw local::LocalInputError(
                "measurement state has duplicate adjacent bonds");
          }
          matching = &bond;
        }
      }
      if (matching == nullptr ||
          matching->singular_values().size() != blocks[index].chi_right) {
        throw local::LocalInputError(
            "measurement adjacent Schmidt spectrum is missing");
      }
      blocks[index].following_schmidt = &matching->singular_values();
    }
    if (state.bonds().size() + 1 != blocks.size()) {
      throw local::LocalInputError(
          "measurement state has a non-adjacent Schmidt bond");
    }
    if (bit_order.size() != active_sites.size()) {
      throw local::LocalInputError(
          "measurement bit order does not cover every active site");
    }
    std::unordered_set<std::size_t> ordered;
    for (const auto site : bit_order) {
      if (active_sites.count(site) != 1 || !ordered.insert(site).second) {
        throw local::LocalInputError(
            "measurement bit order is not a site permutation");
      }
    }
  }

  std::size_t MaximumBoundaryElements(const bool density) const {
    std::size_t maximum = 1;
    for (const auto &block : blocks) {
      maximum = std::max(maximum, block.chi_left);
      maximum = std::max(maximum, block.chi_right);
    }
    return density ? local::CheckedMultiply({maximum, maximum}) : maximum;
  }

  std::size_t MaximumSliceElements() const {
    std::size_t maximum = 1;
    for (const auto &block : blocks) {
      maximum = std::max(
          maximum, local::CheckedMultiply({block.chi_left, block.chi_right}));
    }
    // Native gather keeps a local slice, its receive buffer and the owner sum.
    return state.native_storage() ? local::CheckedMultiply({maximum, 3}) : maximum;
  }

  local::MemoryReservation ReserveWorkspaceBytes(
      const std::size_t bytes) const {
    std::optional<local::MemoryReservation> reservation;
    auto local_status = distributed::NoDistributedFailure();
    try {
      reservation.emplace(ledger->ReserveWorkspace(bytes));
    } catch (const std::exception &) {
      local_status = distributed::BuildDistributedFailure(
          distributed::DistributedFailureCode::kResource,
          transport.logical_rank(), kTransferEvent, phase);
    }
    RequireAgreement(transport.Agree(Key(), local_status));
    if (!reservation.has_value()) {
      throw local::InternalFault(
          "measurement workspace agreement accepted a local failure");
    }
    return std::move(*reservation);
  }

  local::MemoryReservation ReserveBoundaryWorkspace(
      const bool density, const std::size_t retained_slices) const {
    const std::size_t elements = local::CheckedAdd(
        {local::CheckedMultiply({2, MaximumBoundaryElements(density)}),
         local::CheckedMultiply({local::CheckedAdd({retained_slices, density ? std::size_t{1} : std::size_t{0}}), MaximumSliceElements()})});
    return ReserveWorkspaceBytes(
        local::CheckedMultiply({elements, sizeof(sam::Complex)}));
  }

  local::MemoryReservation ReserveConditionalWorkspace(
      const Block &block) const {
    const std::size_t elements = local::CheckedAdd(
        {block.physical_dimension, MaximumBoundaryElements(false)});
    return ReserveWorkspaceBytes(
        local::CheckedMultiply({elements, sizeof(sam::Complex)}));
  }

  void CheckValues(const std::vector<sam::Complex> &values) const {
    for (const auto value : values) {
      if (!Finite(value)) {
        throw local::NumericalFailure(
            "measurement contraction produced a nonfinite value");
      }
    }
  }

  std::vector<sam::Complex> MoveVector(
      const std::size_t source, const std::size_t destination,
      const std::vector<sam::Complex> &values,
      const std::size_t expected_size) const {
    std::vector<sam::Complex> received;
    RunAgreedLocal([&] {
      if (transport.logical_rank() == source &&
          values.size() != expected_size) {
        throw local::InternalFault(
            "measurement sender boundary size is wrong");
      }
      if (transport.logical_rank() == destination) {
        if (source == destination) received = values;
        else received.assign(expected_size, {0.0, 0.0});
      }
    });
    if (source == destination) return received;
    const std::size_t frames =
        (expected_size + options.transfer_tile_elements - 1) /
        options.transfer_tile_elements;
    for (std::size_t frame = 0; frame < frames; ++frame) {
      const std::size_t offset = frame * options.transfer_tile_elements;
      const std::size_t count =
          std::min(options.transfer_tile_elements, expected_size - offset);
      const distributed::TransferIdentity identity{source, destination, frame,
                                                   offset, count};
      std::optional<distributed::OutboundTransferFrameView> outbound;
      std::optional<distributed::InboundTransferFrameView> inbound;
      std::uint64_t sender_digest = 0;
      if (transport.logical_rank() == source) {
        outbound = distributed::OutboundTransferFrameView{
            identity, values.data() + offset, 0};
      }
      if (transport.logical_rank() == destination) {
        inbound = distributed::InboundTransferFrameView{
            identity, received.data() + offset, &sender_digest};
      }
      const auto exchange_key = Key();
      transport.ExchangeValidatedPayload(exchange_key, outbound, inbound);
    }
    if (transport.logical_rank() == destination) return received;
    return {};
  }

  std::vector<sam::Complex> PhysicalSlice(
      const Block &block, const std::size_t physical,
      const std::optional<std::size_t> requested_owner = std::nullopt) const {
    const std::size_t destination = requested_owner.value_or(block.owner_rank);
    if (physical >= block.physical_dimension) {
      throw local::LocalInputError(
          "measurement physical slice is out of range");
    }
    if (state.native_storage()) {
      const std::size_t ordinal = static_cast<std::size_t>(&block - blocks.data());
      const std::size_t elements = local::CheckedMultiply({block.chi_left, block.chi_right});
      std::vector<sam::Complex> local_slice, result;
      RunAgreedLocal([&] {
        local_slice.assign(elements, {});
        for (std::size_t left = 0; left < block.chi_left; ++left)
          for (std::size_t right = 0; right < block.chi_right; ++right) {
            sam::Complex value{};
            if (state.native_storage()->ReadLocalCanonicalValue(
                    ordinal, (left * block.physical_dimension + physical) * block.chi_right + right,
                    &value)) local_slice[left * block.chi_right + right] = value;
          }
        CheckValues(local_slice);
        if (transport.logical_rank() == destination) result.assign(elements, {});
      });
      for (const auto source : state.native_storage()->blocks()[ordinal].world_rank_by_grid_slot) {
        auto incoming = MoveVector(source, destination, local_slice, elements);
        RunAgreedOnOwner(destination, [&] {
          for (std::size_t i = 0; i < elements; ++i) result[i] += incoming[i];
        });
      }
      return result;
    }
    const auto found = std::find_if(
        block.shards.begin(), block.shards.end(), [&](const Shard &binding) {
          const auto &range = binding.logical->logical_range();
          return range.begin()[1] <= physical &&
                 physical - range.begin()[1] < range.extent()[1];
        });
    if (found == block.shards.end()) {
      throw local::InternalFault(
          "measurement physical slice has no owning shard");
    }
    const std::size_t source = found->logical->owner_rank();
    const std::size_t elements =
        local::CheckedMultiply({block.chi_left, block.chi_right});
    std::vector<sam::Complex> source_values;
    RunAgreedLocal([&] {
      if (transport.logical_rank() != source) return;
      if (found->local_payload == nullptr) {
        throw local::InternalFault(
            "measurement physical slice payload is unavailable");
      }
      const auto &range = found->logical->logical_range();
      const std::size_t local_physical = physical - range.begin()[1];
      source_values.resize(elements);
      for (std::size_t left = 0; left < block.chi_left; ++left) {
        const std::size_t source_offset = local::CheckedMultiply(
            {local::CheckedAdd(
                 {local::CheckedMultiply({left, range.extent()[1]}),
                  local_physical}),
             block.chi_right});
        std::copy_n(found->local_payload->begin() + source_offset,
                    block.chi_right,
                    source_values.begin() + left * block.chi_right);
      }
    });
    if (source == destination) {
      return transport.logical_rank() == source
                 ? std::move(source_values)
                 : std::vector<sam::Complex>{};
    }
    return MoveVector(source, destination, source_values, elements);
  }

  std::vector<sam::Complex> BroadcastVector(
      const std::size_t source, std::vector<sam::Complex> source_values,
      const std::size_t expected_size) const {
    std::vector<sam::Complex> local_values;
    RunAgreedOnOwner(source, [&] {
      if (source_values.size() != expected_size) {
        throw local::InternalFault(
            "measurement broadcast source vector has the wrong size");
      }
    });
    for (std::size_t destination = 0; destination < transport.logical_size();
         ++destination) {
      if (destination == source) continue;
      auto delivered = MoveVector(source, destination, source_values,
                                  expected_size);
      if (transport.logical_rank() == destination) {
        local_values = std::move(delivered);
      }
    }
    if (transport.logical_rank() == source) {
      local_values = std::move(source_values);
    }
    return local_values;
  }

  sam::Complex BroadcastScalar(const std::size_t source,
                               const sam::Complex value) const {
    distributed::FixedMetadataWords local_words;
    RunAgreedLocal([&] { local_words.assign(2, 0); });
    if (transport.logical_rank() == source) {
      local_words[0] = DoubleBits(value.real());
      local_words[1] = DoubleBits(value.imag());
    }
    const auto words = transport.ExchangeFixedWords(Key(), local_words, 2);
    if (words.size() != transport.logical_size() * 2) {
      throw local::InternalFault(
          "measurement scalar broadcast returned the wrong size");
    }
    const sam::Complex result{BitsDouble(words[source * 2]),
                              BitsDouble(words[source * 2 + 1])};
    if (!Finite(result)) {
      throw local::NumericalFailure(
          "measurement scalar broadcast is nonfinite");
    }
    return result;
  }

  std::vector<sam::Complex> ContractBlockAmplitudeData(
      const Block &block, const std::vector<sam::Complex> &slice,
      const sam::Complex *prefix, const std::size_t prefix_size) const {
    if (prefix == nullptr || prefix_size != block.chi_left ||
        slice.size() !=
            local::CheckedMultiply({block.chi_left, block.chi_right})) {
      throw local::InternalFault(
          "measurement amplitude reached an invalid owner state");
    }
    std::vector<sam::Complex> next(block.chi_right, {0.0, 0.0});
    for (std::size_t mu = 0; mu < block.chi_left; ++mu) {
      for (std::size_t nu = 0; nu < block.chi_right; ++nu) {
        next[nu] +=
            prefix[mu] * slice[mu * block.chi_right + nu];
      }
    }
    if (block.following_schmidt != nullptr) {
      for (std::size_t nu = 0; nu < next.size(); ++nu) {
        next[nu] *= (*block.following_schmidt)[nu];
      }
    }
    CheckValues(next);
    return next;
  }

  std::vector<sam::Complex> ContractBlockAmplitude(
      const Block &block, const std::vector<sam::Complex> &slice,
      const std::vector<sam::Complex> &prefix) const {
    return ContractBlockAmplitudeData(block, slice, prefix.data(),
                                      prefix.size());
  }

  std::pair<std::size_t, sam::Complex> MapPhysicalIndex(
      const Block &block, const std::size_t input,
      const std::vector<SiteOperator> &operators) const {
    std::size_t output = input;
    sam::Complex coefficient{1.0, 0.0};
    for (const auto &site_operator : operators) {
      const auto found = std::find(block.site_ids.begin(), block.site_ids.end(),
                                   site_operator.site_id);
      if (found == block.site_ids.end()) continue;
      const std::size_t local_site =
          static_cast<std::size_t>(found - block.site_ids.begin());
      const std::size_t bit = (output >> local_site) & std::size_t{1};
      switch (site_operator.op) {
        case LocalSpinOp::kIdentity:
          break;
        case LocalSpinOp::kSx:
          output ^= std::size_t{1} << local_site;
          coefficient *= 0.5;
          break;
        case LocalSpinOp::kSy:
          output ^= std::size_t{1} << local_site;
          coefficient *= bit == 0 ? sam::Complex{0.0, 0.5}
                                  : sam::Complex{0.0, -0.5};
          break;
        case LocalSpinOp::kSz:
          coefficient *= bit == 0 ? 0.5 : -0.5;
          break;
      }
    }
    return {output, coefficient};
  }

  void AccumulateBlockExpectation(
      const Block &block, const std::vector<sam::Complex> &left,
      const std::vector<sam::Complex> &input_slice,
      const std::vector<sam::Complex> &mapped_slice,
      const sam::Complex coefficient,
      std::vector<sam::Complex> *next,
      std::vector<sam::Complex> *reusable_scratch = nullptr) const {
    std::vector<sam::Complex> scratch;
    detail::AccumulateExpectation(block.chi_left, block.chi_right, left,
        input_slice, mapped_slice, block.following_schmidt, coefficient,
        reusable_scratch == nullptr ? &scratch : reusable_scratch, next);
  }

  void AccumulateBlockRight(const Block &block,
                            const std::vector<sam::Complex> &right,
                            const std::vector<sam::Complex> &slice,
                            std::vector<sam::Complex> *next) const {
    std::vector<sam::Complex> scratch;
    detail::AccumulateRight(block.chi_left, block.chi_right, right, slice,
                           block.following_schmidt, &scratch, next);
  }
  const OwnedRightEnvironment &RightEnvironment(
      const std::size_t block_ordinal) const {
    const auto found = std::find_if(
        right_environments.begin(), right_environments.end(),
        [&](const OwnedRightEnvironment &environment) {
          return environment.block_ordinal == block_ordinal;
        });
    if (found == right_environments.end()) {
      throw local::InternalFault(
          "measurement owner is missing its right environment");
    }
    return *found;
  }
};

struct DistributedTransfer::SamplingWorkspace::State final {
  explicit State(std::shared_ptr<bool> active_input)
      : active(std::move(active_input)) {}

  ~State() {
    if (active != nullptr) *active = false;
  }

  std::optional<local::MemoryReservation> reservation;
  std::shared_ptr<bool> active;
};

DistributedTransfer::DistributedTransfer(
    const distributed::DistributedBlockMps &state,
    const std::vector<std::size_t> &bit_order_site_ids,
    const TransferOptions options,
    distributed::CollectiveTransport &transport,
    const std::shared_ptr<local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile,
    InternalTag, bool right_canonical)
    : impl_(new Impl(state, bit_order_site_ids, options, transport, ledger,
                     performance_profile, right_canonical)) {}

DistributedTransfer::DistributedTransfer(DistributedTransfer &&) noexcept =
    default;
DistributedTransfer &DistributedTransfer::operator=(
    DistributedTransfer &&) noexcept = default;
DistributedTransfer::~DistributedTransfer() = default;

DistributedTransfer::SamplingWorkspace::SamplingWorkspace(
    std::unique_ptr<State> state)
    : state_(std::move(state)) {}
DistributedTransfer::SamplingWorkspace::SamplingWorkspace(
    SamplingWorkspace &&) noexcept = default;
DistributedTransfer::SamplingWorkspace &
DistributedTransfer::SamplingWorkspace::operator=(SamplingWorkspace &&)
    noexcept = default;
DistributedTransfer::SamplingWorkspace::~SamplingWorkspace() = default;

sam::Complex DistributedTransfer::ContractAmplitude(
    const std::vector<std::size_t> &block_physical_indices) const {
  if (block_physical_indices.size() != impl_->blocks.size()) {
    throw local::LocalInputError(
        "amplitude requires one physical index per block");
  }
  auto workspace = impl_->ReserveBoundaryWorkspace(false, 1);
  std::vector<sam::Complex> prefix;
  impl_->RunAgreedOnOwner(impl_->blocks.front().owner_rank,
                          [&] { prefix = {{1.0, 0.0}}; });
  for (std::size_t ordinal = 0; ordinal < impl_->blocks.size(); ++ordinal) {
    const auto &block = impl_->blocks[ordinal];
    if (block_physical_indices[ordinal] >= block.physical_dimension) {
      throw local::LocalInputError("amplitude block physical index is invalid");
    }
    std::vector<sam::Complex> next;
    if(impl_->options.numerical_backend) {
      std::vector<std::size_t> physical;
      impl_->RunAgreedLocal([&]{physical={block_physical_indices[ordinal]};});
      next=impl_->options.numerical_backend->AdvancePrefixes(ordinal,block.owner_rank,physical,prefix,1);
      impl_->RunAgreedLocal([&]{
        if(next.size()!=(impl_->transport.logical_rank()==block.owner_rank?block.chi_right:0))
          throw local::InternalFault("measurement backend amplitude shape differs");
        impl_->CheckValues(next);
      });
    } else {
      auto slice=impl_->PhysicalSlice(block,block_physical_indices[ordinal]);
      impl_->RunAgreedOnOwner(block.owner_rank,[&]{next=impl_->ContractBlockAmplitude(block,slice,prefix);});
    }
    if (ordinal + 1 < impl_->blocks.size()) {
      next = impl_->MoveVector(block.owner_rank,
                               impl_->blocks[ordinal + 1].owner_rank,
                               std::move(next), block.chi_right);
    }
    prefix = std::move(next);
  }
  const std::size_t owner = impl_->blocks.back().owner_rank;
  const sam::Complex local_value =
      impl_->transport.logical_rank() == owner ? prefix.at(0)
                                               : sam::Complex{0.0, 0.0};
  return impl_->BroadcastScalar(owner, local_value);
}

sam::Complex DistributedTransfer::ContractExpectation(
    const std::vector<SiteOperator> &ordered_right_to_left) const {
  std::unordered_set<std::size_t> active(impl_->bit_order.begin(),
                                         impl_->bit_order.end());
  for (const auto &site_operator : ordered_right_to_left) {
    if (active.count(site_operator.site_id) != 1) {
      throw local::LocalInputError("spin operator site is inactive");
    }
  }
  auto workspace = impl_->ReserveBoundaryWorkspace(true, 2);
  std::vector<sam::Complex> left;
  impl_->RunAgreedOnOwner(impl_->blocks.front().owner_rank,
                          [&] { left = {{1.0, 0.0}}; });
  for (std::size_t ordinal = 0; ordinal < impl_->blocks.size(); ++ordinal) {
    const auto &block = impl_->blocks[ordinal];
    std::vector<sam::Complex> next;
    if(!impl_->options.numerical_backend)impl_->RunAgreedOnOwner(block.owner_rank, [&] {
      next.assign(block.chi_right * block.chi_right, {0.0, 0.0});
    });
    if(impl_->options.numerical_backend) {
      ContractionQuery query;
      std::vector<const ContractionQuery*> queries;
      std::vector<const std::vector<sam::Complex>*> inputs;
      std::vector<std::size_t> query_ids;
      impl_->RunAgreedLocal([&] {
        query={ContractionQuery::Kind::kExpectation,{},ordered_right_to_left};
        queries={&query};inputs={&left};
        query_ids={0};
      });
      auto values=impl_->options.numerical_backend->ContractBlock(ordinal,block.owner_rank,queries,inputs,0,query_ids);
      impl_->RunAgreedLocal([&] {
        if(values.size()!=1||values.front().size()!=(impl_->transport.logical_rank()==block.owner_rank ?
            local::CheckedMultiply({block.chi_right,block.chi_right}):0))
          throw local::InternalFault("measurement backend expectation shape differs");
        next=std::move(values.front());
      });
    } else for (std::size_t input = 0; input < block.physical_dimension; ++input) {
      const auto mapped =
          impl_->MapPhysicalIndex(block, input, ordered_right_to_left);
      auto input_slice = impl_->PhysicalSlice(block, input);
      auto mapped_slice =
          mapped.first == input
              ? input_slice
              : impl_->PhysicalSlice(block, mapped.first);
      impl_->RunAgreedOnOwner(block.owner_rank, [&] {
        impl_->AccumulateBlockExpectation(
            block, left, input_slice, mapped_slice, mapped.second, &next);
      });
    }
    impl_->RunAgreedOnOwner(block.owner_rank,
                            [&] { impl_->CheckValues(next); });
    if (ordinal + 1 < impl_->blocks.size()) {
      next = impl_->MoveVector(block.owner_rank,
                               impl_->blocks[ordinal + 1].owner_rank,
                               std::move(next),
                               block.chi_right * block.chi_right);
    }
    left = std::move(next);
  }
  const std::size_t owner = impl_->blocks.back().owner_rank;
  const sam::Complex local_value =
      impl_->transport.logical_rank() == owner ? left.at(0)
                                               : sam::Complex{0.0, 0.0};
  return impl_->BroadcastScalar(owner, local_value);
}

#include "measurement/contraction_graph_execution.inc"

ContractionBatchResult DistributedTransfer::ContractBatch(
    const std::vector<ContractionQuery> &queries,
    const std::vector<SamplingRankCapacity> &capacities,
    const std::size_t requested_maximum) const {
  ContractionBatchResult result;
  auto &evidence = result.execution;
  const auto rank = impl_->transport.logical_rank();
  const auto world = impl_->transport.logical_size();
  std::vector<std::size_t> last_blocks;
  std::vector<std::size_t> query_order;
  std::uint64_t fingerprint = UINT64_C(14695981039346656037);
  const auto hash_word = [&](const std::size_t word) {
    fingerprint = (fingerprint ^ word) * UINT64_C(1099511628211);
  };
  impl_->RunAgreedLocal([&] {
    if (capacities.size() != world) {
      throw local::LocalInputError("measurement capacities do not match ranks");
    }
    hash_word(queries.size()); hash_word(requested_maximum);
    hash_word(impl_->right_environments_ready);
    for (const auto &capacity : capacities) {
      if (capacity.worker_capacity == 0) {
        throw local::ResourceLimit("measurement rank has no workers");
      }
      hash_word(capacity.worker_capacity);
      hash_word(capacity.available_workspace_bytes);
    }
    last_blocks.resize(queries.size(), impl_->blocks.size() - 1);
    for (std::size_t q = 0; q < queries.size(); ++q) {
      const auto &query = queries[q];
      hash_word(static_cast<std::size_t>(query.kind));
      hash_word(query.physical_indices.size()); hash_word(query.operators.size());
      if (query.kind == ContractionQuery::Kind::kAmplitude) {
        if (!query.operators.empty() || query.physical_indices.size() != impl_->blocks.size()) {
          throw local::LocalInputError("amplitude batch query shape is invalid");
        }
        for (std::size_t b = 0; b < impl_->blocks.size(); ++b) {
          if (query.physical_indices[b] >= impl_->blocks[b].physical_dimension) {
            throw local::LocalInputError("amplitude batch physical index is invalid");
          }
          hash_word(query.physical_indices[b]);
        }
      } else if (query.kind == ContractionQuery::Kind::kExpectation) {
        if (!query.physical_indices.empty()) {
          throw local::LocalInputError("expectation query contains amplitude indices");
        }
        std::size_t last = 0;
        for (const auto &op : query.operators) {
          bool found = false;
          for (std::size_t b = 0; b < impl_->blocks.size(); ++b) {
            const auto &sites = impl_->blocks[b].site_ids;
            if (std::find(sites.begin(), sites.end(), op.site_id) != sites.end()) {
              last = std::max(last, b); found = true; break;
            }
          }
          if (!found || static_cast<unsigned>(op.op) > static_cast<unsigned>(LocalSpinOp::kSz)) {
            throw local::LocalInputError("expectation batch operator is invalid");
          }
          hash_word(op.site_id); hash_word(static_cast<std::size_t>(op.op));
        }
        last_blocks[q] = last;
      } else {
        throw local::LocalInputError("unknown measurement batch query kind");
      }
    }
    // Mix configuration and observable work even when the request lists all
    // configurations first. Results remain indexed by the original request.
    query_order.reserve(queries.size());
    std::size_t amplitude = 0, expectation = 0;
    while (query_order.size() < queries.size()) {
      while (amplitude < queries.size() && queries[amplitude].kind != ContractionQuery::Kind::kAmplitude) ++amplitude;
      if (amplitude < queries.size()) query_order.push_back(amplitude++);
      while (expectation < queries.size() && queries[expectation].kind != ContractionQuery::Kind::kExpectation) ++expectation;
      if (expectation < queries.size()) query_order.push_back(expectation++);
    }
  });
  // Fixed-query reuse is independent of a later sampling request. Retain the
  // full sweep if optional right-environment preparation was not admitted.
  if (!PrepareFixedEnvironments(queries, capacities[rank].available_workspace_bytes))
    std::fill(last_blocks.begin(), last_blocks.end(), impl_->blocks.size() - 1);
  const auto headroom = impl_->ledger->available_headroom();
  std::size_t available = std::min(headroom.available_workspace_bytes,
                                    capacities[rank].available_workspace_bytes);
  if (headroom.available_total_bytes) available = std::min(available, *headroom.available_total_bytes);
  if(impl_->options.numerical_backend)available=std::min(available,headroom.available_resident_bytes);
  distributed::FixedMetadataWords capacity_words;
  impl_->RunAgreedLocal([&] {
    capacity_words = {fingerprint, static_cast<std::uint64_t>(available)};
  });
  const auto words = impl_->transport.ExchangeFixedWords(impl_->Key(), capacity_words, 2);
  std::size_t memory_limit = available;
  impl_->RunAgreedLocal([&] {
    if (words.size() != world * 2) throw local::InternalFault("batch capacity transcript size mismatch");
    for (std::size_t r = 0; r < world; ++r) {
      if (words[2*r] != fingerprint) throw local::InternalFault("batch queries or capacities differ between ranks");
      memory_limit = std::min(memory_limit, static_cast<std::size_t>(words[2*r+1]));
    }
    result.values.resize(queries.size());
    evidence.query_count = queries.size();
    evidence.planned_threads_per_rank.assign(world, 1);
    evidence.observed_threads_per_rank.assign(world, 1);
  });
  if (queries.empty()) return result;
  if(impl_->options.numerical_backend &&
      impl_->options.numerical_backend->SupportsFusedClosures() &&
      (impl_->right_canonical || impl_->right_environments_ready) &&
      ContractGraph(queries,capacities,memory_limit,requested_maximum,result)) {
    return result;
  }
  const auto boundary = impl_->MaximumBoundaryElements(true);
  const auto slices = impl_->MaximumSliceElements();
  std::size_t maximum_operators = 0;
  for (const auto &q : queries) maximum_operators = std::max(maximum_operators, q.operators.size());
  const auto memory = FixedContractionMemoryPlan(queries.size(), impl_->blocks.size(),
      maximum_operators, boundary, slices, world);
  const auto fixed_bytes = memory.fixed_bytes;
  const auto key_bytes = memory.key_bytes;
  const auto slot_bytes = memory.slot_bytes;
  TransferBackendWorkspace backend_floor;
  impl_->RunAgreedLocal([&] {
    if(impl_->options.numerical_backend)backend_floor=impl_->options.numerical_backend->FixedWorkspaceFloor();
  });
  const auto admission_fixed=local::CheckedAdd({fixed_bytes,backend_floor.fixed_bytes});
  const auto admission_slot=local::CheckedAdd({slot_bytes,backend_floor.per_shot_bytes,backend_floor.per_result_bytes});
  const auto worker_limit = std::max_element(capacities.begin(), capacities.end(),
      [](const auto &a, const auto &b) { return a.worker_capacity < b.worker_capacity; })->worker_capacity;
  std::size_t batch_size = std::min(queries.size(), requested_maximum != 0 ? requested_maximum :
      local::CheckedMultiply({std::min(worker_limit, static_cast<std::size_t>(std::numeric_limits<int>::max())), std::size_t{4}}));
  batch_size = std::min(batch_size, memory_limit > admission_fixed ? (memory_limit-admission_fixed)/admission_slot : 0);
  if (batch_size == 0) throw local::ResourceLimit("measurement has no room for one contraction batch");
  evidence.maximum_batch_size = batch_size;
  evidence.workspace_bytes_per_rank = local::CheckedAdd({fixed_bytes, local::CheckedMultiply({batch_size,slot_bytes})});
  auto reservation = impl_->ReserveWorkspaceBytes(evidence.workspace_bytes_per_rank);
  // Cache only this immutable contraction invocation. All ranks retain identical
  // keys; numerical boundaries remain solely on the producing block's owner.
  // Reserve after admitting the active batch and leave most headroom for panels.
  const auto entry_bytes = local::CheckedAdd({local::CheckedMultiply({boundary,sizeof(sam::Complex)}),
      key_bytes,std::size_t{256}});
  const auto admitted = local::CheckedAdd({admission_fixed,local::CheckedMultiply({batch_size,admission_slot})});
  // Nodes already share prefixes inside one batch. Retaining another copy
  // only helps a later batch; otherwise it needlessly shrinks panel headroom.
  const auto cache_limit = impl_->options.numerical_backend && batch_size<queries.size() ? std::min(
      local::CheckedMultiply({queries.size(),impl_->blocks.size()}),
      (memory_limit-admitted)/4/entry_bytes) : std::size_t{0};
  evidence.prefix_cache_bytes_per_rank=local::CheckedMultiply({cache_limit,entry_bytes});
  auto cache_reservation=impl_->ReserveWorkspaceBytes(evidence.prefix_cache_bytes_per_rank);
  evidence.workspace_bytes_per_rank=local::CheckedAdd({evidence.workspace_bytes_per_rank,evidence.prefix_cache_bytes_per_rank});
  std::map<std::vector<std::size_t>,std::vector<sam::Complex>> prefix_cache;
  const auto prefix_key = [&](const ContractionQuery& q,const std::size_t block) {
    std::vector<std::size_t> key;key.reserve(key_bytes/sizeof(std::size_t));
    key.push_back(block);key.push_back(static_cast<std::size_t>(q.kind));
    if(q.kind==ContractionQuery::Kind::kAmplitude) {
      key.insert(key.end(),q.physical_indices.begin(),q.physical_indices.begin()+block+1);
    } else for(const auto& op:q.operators) {
      for(std::size_t b=0;b<=block;++b) {
        const auto& sites=impl_->blocks[b].site_ids;
        if(std::find(sites.begin(),sites.end(),op.site_id)!=sites.end()) {
          key.push_back(op.site_id);key.push_back(static_cast<std::size_t>(op.op));break;
        }
      }
    }
    return key;
  };
  for (std::size_t r = 0; r < world; ++r) {
    evidence.planned_threads_per_rank[r] = std::min({capacities[r].worker_capacity,
        impl_->options.numerical_backend?capacities[r].worker_capacity:batch_size,
        static_cast<std::size_t>(std::numeric_limits<int>::max())});
  }
  const auto run_slots = [&](const std::vector<std::size_t> &slots, const Impl::Block &block, const bool density, auto &&fn) {
    if (slots.empty()) return;
    // A tiny contraction should not pay for an OpenMP team. This estimate is
    // local arithmetic only; rank/thread admission remains the runtime's job.
    const long double work = static_cast<long double>(block.chi_left) * block.chi_right *
        (density ? block.chi_left + static_cast<long double>(block.chi_right) : 1.0L) * slots.size();
    const auto threads = work < 32768.0L ? std::size_t{1} :
        std::min(slots.size(), evidence.planned_threads_per_rank[rank]);
    const auto observed = ParallelSlots(slots.size(), threads,
        [&](const std::size_t s) { fn(slots[s]); });
    evidence.observed_threads_per_rank[rank] = std::max(evidence.observed_threads_per_rank[rank], observed);
  };
  struct Node final {
    std::size_t query;
    std::size_t parent;
    std::vector<sam::Complex> value;
    std::vector<sam::Complex> scratch;
    bool closed=false;
  };
  std::size_t completed_queries=0;
  if(impl_->options.numerical_backend){
    impl_->options.numerical_backend->SetFixedGraphContext(0,0);
    impl_->options.numerical_backend->SetFixedContext(0,queries.size());
  }
  for (std::size_t begin = 0; begin < queries.size(); begin += batch_size) {
    ++evidence.batch_count;
    const auto count = std::min(batch_size, queries.size()-begin);
    bool has_amplitude = false, has_expectation = false;
    for (std::size_t s=0;s<count;++s) {
      has_amplitude |= queries[query_order[begin+s]].kind == ContractionQuery::Kind::kAmplitude;
      has_expectation |= queries[query_order[begin+s]].kind == ContractionQuery::Kind::kExpectation;
    }
    if (has_amplitude && has_expectation) ++evidence.mixed_batch_count;
    std::vector<std::size_t> parents;
    std::vector<bool> finished;
    std::vector<std::vector<sam::Complex>> left;
    impl_->RunAgreedLocal([&] {
      parents.assign(count, 0);
      finished.assign(count, false);
      left.resize(1);
    });
    impl_->RunAgreedOnOwner(impl_->blocks.front().owner_rank, [&] { left[0]={{1.0,0.0}}; });
    for (std::size_t b = 0; b < impl_->blocks.size(); ++b) {
      const auto &block = impl_->blocks[b];
      std::vector<Node> nodes;
      std::vector<std::size_t> selected;
      impl_->RunAgreedLocal([&] {
        selected.assign(count, 0);
        std::map<std::vector<std::size_t>, std::size_t> unique;
        for (std::size_t s=0;s<count;++s) {
          if (finished[s]) continue;
          const auto &q=queries[query_order[begin+s]];
          std::vector<std::size_t> key{parents[s],static_cast<std::size_t>(q.kind)};
          if(q.kind==ContractionQuery::Kind::kAmplitude) key.push_back(q.physical_indices[b]);
          else for(const auto &op:q.operators) {
            if(std::find(block.site_ids.begin(),block.site_ids.end(),op.site_id)!=block.site_ids.end()) {
              key.push_back(op.site_id);key.push_back(static_cast<std::size_t>(op.op));
            }
          }
          auto inserted=unique.emplace(std::move(key),nodes.size());
          if(inserted.second)nodes.push_back({query_order[begin+s],parents[s],{},{}});
          selected[s]=inserted.first->second;
        }
      });
      if(nodes.empty())break;

      if (impl_->options.numerical_backend) {
        impl_->options.numerical_backend->SetFixedContext(completed_queries,queries.size());
        std::vector<const ContractionQuery*> block_queries;
        std::vector<const std::vector<sam::Complex>*> block_left;
        std::vector<std::size_t> query_ids,active;
        std::vector<bool> close;
        impl_->RunAgreedLocal([&] {
          for (std::size_t n=0;n<nodes.size();++n) {
            auto& node=nodes[n];
            const auto found=cache_limit ? prefix_cache.find(prefix_key(queries[node.query],b)) : prefix_cache.end();
            if(found!=prefix_cache.end()) {
              node.value=found->second;++evidence.prefix_cache_hits;continue;
            }
            // Do not discard a prefix still needed by an alias or later batch.
            node.closed=cache_limit==0&&impl_->options.numerical_backend->SupportsFusedClosures()&&
                queries[node.query].kind==ContractionQuery::Kind::kExpectation;
            for(std::size_t s=0;s<count;++s)if(!finished[s]&&selected[s]==n&&last_blocks[query_order[begin+s]]!=b)
              node.closed=false;
            close.push_back(node.closed);
            active.push_back(n);
            block_queries.push_back(&queries[node.query]);
            block_left.push_back(&left[node.parent]);
            query_ids.push_back(node.query);
          }
          evidence.unique_block_contractions+=active.size();
        });
        if(!active.empty()) {
          const std::vector<sam::Complex> empty_right;
          const std::vector<sam::Complex>* right=nullptr;
          const bool fuse=std::find(close.begin(),close.end(),true)!=close.end();
          if(fuse&&!impl_->right_canonical&&b+1<impl_->blocks.size())
            right=rank==block.owner_rank?&impl_->RightEnvironment(b).values:&empty_right;
          auto output=fuse?impl_->options.numerical_backend->ContractBlockAndClose(
              b,block.owner_rank,block_queries,block_left,begin,query_ids,close,right):
              impl_->options.numerical_backend->ContractBlock(
              b,block.owner_rank,block_queries,block_left,begin,query_ids);
          impl_->RunAgreedLocal([&] {
            if(output.size()!=active.size())
              throw local::InternalFault("measurement backend block count differs");
            for(std::size_t i=0;i<active.size();++i) {
              auto& node=nodes[active[i]];
              const auto elements=node.closed?std::size_t{1}:
                  queries[node.query].kind==ContractionQuery::Kind::kAmplitude ?
                  block.chi_right:local::CheckedMultiply({block.chi_right,block.chi_right});
              if(output[i].size()!=(rank==block.owner_rank?elements:0))
                throw local::InternalFault("measurement backend boundary shape differs");
              node.value=std::move(output[i]);
              if(prefix_cache.size()<cache_limit)
                prefix_cache.emplace(prefix_key(queries[node.query],b),node.value);
            }
            evidence.prefix_cache_entries=prefix_cache.size();
            evidence.observed_threads_per_rank[rank]=std::max(
                evidence.observed_threads_per_rank[rank],
                impl_->options.numerical_backend->observed_packing_threads());
          });
        }
      } else {
      evidence.unique_block_contractions+=nodes.size();
      std::vector<std::size_t> workers;
      std::map<std::size_t,std::vector<std::size_t>> expectation_groups;
      impl_->RunAgreedLocal([&] {
        if(impl_->state.native_storage()) workers=impl_->state.native_storage()->blocks()[b].world_rank_by_grid_slot;
        else for(const auto &shard:block.shards)workers.push_back(shard.logical->owner_rank());
        std::sort(workers.begin(),workers.end());workers.erase(std::unique(workers.begin(),workers.end()),workers.end());
        for(std::size_t n=0;n<nodes.size();++n) {
          const auto &q=queries[nodes[n].query];
          if(q.kind==ContractionQuery::Kind::kExpectation) {
            // Sx/Sy flip a fixed set of bits. Their phases are still computed
            // from each physical input, preserving same-site operator order.
            expectation_groups[impl_->MapPhysicalIndex(block,0,q.operators).first].push_back(n);
          }
        }
      });
      const bool participating=std::binary_search(workers.begin(),workers.end(),rank);
      // Only boundary environments are replicated over this block's owners.
      // The state itself stays borrowed in its original distributed layout.
      for(std::size_t p=0;p<left.size();++p) {
        std::size_t elements=0;
        for(const auto &node:nodes)if(node.parent==p) {
          elements=queries[node.query].kind==ContractionQuery::Kind::kAmplitude ? block.chi_left :
              local::CheckedMultiply({block.chi_left,block.chi_left});break;
        }
        for(const auto worker:workers)if(worker!=block.owner_rank) {
          auto incoming=impl_->MoveVector(block.owner_rank,worker,left[p],elements);
          if(rank==worker)left[p]=std::move(incoming);
        }
      }
      impl_->RunAgreedLocal([&] {
        if(participating)for(auto &node:nodes)node.value.assign(queries[node.query].kind==ContractionQuery::Kind::kAmplitude ?
            block.chi_right:local::CheckedMultiply({block.chi_right,block.chi_right}),{});
      });
      const auto physical_owner=[&](const std::size_t physical) {
        if(impl_->state.native_storage())return workers[physical%workers.size()];
        for(const auto &shard:block.shards) {
          const auto &range=shard.logical->logical_range();
          if(physical>=range.begin()[1]&&physical-range.begin()[1]<range.extent()[1])return shard.logical->owner_rank();
        }
        throw local::InternalFault("batch physical input has no owner");
      };
      const auto needed=[&](const std::size_t physical) {
        if(!expectation_groups.empty())return true;
        return std::any_of(nodes.begin(),nodes.end(),[&](const auto &node){return queries[node.query].physical_indices[b]==physical;});
      };
      std::vector<std::size_t> cursors;
      impl_->RunAgreedLocal([&] { cursors.assign(workers.size(), 0); });
      for(;;) {
        std::vector<std::size_t> physicals;
        impl_->RunAgreedLocal([&] {
          physicals.assign(workers.size(), block.physical_dimension);
          for(std::size_t w=0;w<workers.size();++w) {
            while(cursors[w]<block.physical_dimension) {
              const auto candidate=cursors[w]++;
              if(physical_owner(candidate)==workers[w]&&needed(candidate)){physicals[w]=candidate;break;}
            }
          }
        });
        if(std::all_of(physicals.begin(),physicals.end(),[&](auto p){return p==block.physical_dimension;}))break;
        std::vector<sam::Complex> input;
        std::size_t own_physical=block.physical_dimension;
        for(std::size_t w=0;w<workers.size();++w)if(physicals[w]<block.physical_dimension) {
          auto incoming=impl_->PhysicalSlice(block,physicals[w],workers[w]);++evidence.physical_slice_fetches;
          if(rank==workers[w]){input=std::move(incoming);own_physical=physicals[w];}
        }
        std::vector<std::size_t> amplitudes;
        impl_->RunAgreedLocal([&] {
          if(own_physical==block.physical_dimension)return;
          for(std::size_t n=0;n<nodes.size();++n) {
            const auto &q=queries[nodes[n].query];
            if(q.kind==ContractionQuery::Kind::kAmplitude&&q.physical_indices[b]==own_physical)amplitudes.push_back(n);
          }
          if(expectation_groups.empty())
            run_slots(amplitudes,block,false,[&](std::size_t n){nodes[n].value=impl_->ContractBlockAmplitude(block,input,left[nodes[n].parent]);});
        });
        for(const auto &group:expectation_groups) {
          std::vector<sam::Complex> mapped;
          if(group.first!=0)for(std::size_t w=0;w<workers.size();++w)if(physicals[w]<block.physical_dimension) {
            auto incoming=impl_->PhysicalSlice(block,physicals[w]^group.first,workers[w]);++evidence.physical_slice_fetches;
            if(rank==workers[w])mapped=std::move(incoming);
          }
          impl_->RunAgreedLocal([&] {
            if(own_physical==block.physical_dimension)return;
            std::vector<std::size_t> slots = group.second;
            if (&group == &*expectation_groups.begin()) slots.insert(slots.end(),amplitudes.begin(),amplitudes.end());
            run_slots(slots,block,true,[&](const std::size_t n) {
              if(queries[nodes[n].query].kind==ContractionQuery::Kind::kAmplitude) {
                nodes[n].value=impl_->ContractBlockAmplitude(block,input,left[nodes[n].parent]);
                return;
              }
              const auto coefficient=impl_->MapPhysicalIndex(block,own_physical,queries[nodes[n].query].operators).second;
              impl_->AccumulateBlockExpectation(block,left[nodes[n].parent],input,
                  group.first==0?input:mapped,coefficient,&nodes[n].value,&nodes[n].scratch);
            });
          });
        }
      }
      // Reduce contracted boundaries once per block, rather than returning
      // every physical slice to one global MPS owner for each requested pair.
      for(auto &node:nodes) {
        const auto elements=queries[node.query].kind==ContractionQuery::Kind::kAmplitude ?
            block.chi_right:local::CheckedMultiply({block.chi_right,block.chi_right});
        for(const auto source:workers)if(source!=block.owner_rank) {
          auto partial=impl_->MoveVector(source,block.owner_rank,node.value,elements);
          impl_->RunAgreedOnOwner(block.owner_rank,[&] {
            for(std::size_t i=0;i<elements;++i)node.value[i]+=partial[i];
          });
        }
      }
      }
      impl_->RunAgreedOnOwner(block.owner_rank,[&]{for(const auto &node:nodes)impl_->CheckValues(node.value);});
      std::map<std::size_t,sam::Complex> closed;
      for(std::size_t s=0;s<count;++s) {
        if(finished[s]||last_blocks[query_order[begin+s]]!=b)continue;
        const auto id=selected[s];auto found=closed.find(id);
        if(found==closed.end()) {
          sam::Complex value{};
          impl_->RunAgreedOnOwner(block.owner_rank,[&] {
            if(nodes[id].closed||queries[query_order[begin+s]].kind==ContractionQuery::Kind::kAmplitude)value=nodes[id].value.at(0);
            else if (!impl_->right_canonical && b+1<impl_->blocks.size()) {
              // Both boundaries use [ket,bra]. This is an elementwise bilinear
              // closure, without conjugation; the bra is already conjugated.
              // The right environment is immutable and charged to its owner.
              const auto& right=impl_->RightEnvironment(b).values;
              const auto& left_value=nodes[id].value;
              if(right.size()!=left_value.size())
                throw local::InternalFault("cached right closure shape differs");
              std::complex<long double> sum{};
              for(std::size_t j=0;j<right.size();++j)
                sum+=std::complex<long double>(left_value[j])*std::complex<long double>(right[j]);
              value={static_cast<double>(sum.real()),static_cast<double>(sum.imag())};
            } else for(std::size_t j=0;j<block.chi_right;++j)value+=nodes[id].value[j*block.chi_right+j];
            if(!Finite(value))throw local::NumericalFailure("batch closure is nonfinite");
          });
          const auto broadcast = impl_->BroadcastScalar(block.owner_rank, value);
          impl_->RunAgreedLocal([&] {
            closed.emplace(id, broadcast);
            if(!impl_->right_canonical && b+1<impl_->blocks.size())
              ++evidence.right_environment_closures;
            for(std::size_t alias=0;alias<count;++alias) {
              const auto query_id=query_order[begin+alias];
              if(finished[alias]||selected[alias]!=id||last_blocks[query_id]!=b)continue;
              result.values[query_id]=broadcast;finished[alias]=true;
              ++completed_queries;
              if(impl_->options.completed_query)impl_->options.completed_query(query_id,broadcast);
            }
          });
        }
      }
      if(b+1==impl_->blocks.size())break;
      std::vector<std::vector<sam::Complex>> next;
      std::vector<std::size_t> retained;
      impl_->RunAgreedLocal([&] {
        std::map<std::size_t,std::size_t> ids;
        for(std::size_t s=0;s<count;++s)if(!finished[s]) {
          auto inserted=ids.emplace(selected[s],retained.size());
          if(inserted.second)retained.push_back(selected[s]);
          parents[s]=inserted.first->second;
        }
        next.resize(retained.size());
      });
      for(std::size_t n=0;n<retained.size();++n) {
        auto &node=nodes[retained[n]];
        const auto size=queries[node.query].kind==ContractionQuery::Kind::kAmplitude ?
            block.chi_right:local::CheckedMultiply({block.chi_right,block.chi_right});
        if(block.owner_rank==impl_->blocks[b+1].owner_rank)next[n]=std::move(node.value);
        else next[n]=impl_->MoveVector(block.owner_rank,impl_->blocks[b+1].owner_rank,node.value,size);
      }
      left=std::move(next);
    }
  }
  distributed::FixedMetadataWords observed_words;
  impl_->RunAgreedLocal([&] {
    observed_words = {static_cast<std::uint64_t>(evidence.observed_threads_per_rank[rank])};
  });
  const auto observed=impl_->transport.ExchangeFixedWords(impl_->Key(), observed_words, 1);
  impl_->RunAgreedLocal([&] {
    if(observed.size()!=world)throw local::InternalFault("batch worker evidence size mismatch");
    for(std::size_t r=0;r<world;++r)evidence.observed_threads_per_rank[r]=observed[r];
    for(std::size_t q=0;q<queries.size();++q)
      if(queries[q].kind==ContractionQuery::Kind::kExpectation&&queries[q].operators.empty()) {
        const double norm=RequireHermitian(result.values[q]).real();
        if(norm>0)impl_->sampling_norm=norm;
      }
    if(impl_->options.numerical_backend) {
      if(completed_queries!=queries.size())throw local::InternalFault("fixed batch progress count differs");
      impl_->options.numerical_backend->SetFixedContext(completed_queries,queries.size());
      evidence.distributed_numerical_backend=true;
      evidence.numerical=impl_->options.numerical_backend->statistics();
    }
  });
  return result;
}

bool DistributedTransfer::PrepareFixedEnvironments(
    const std::vector<ContractionQuery>& queries,
    const std::size_t available_workspace_bytes) const {
  FixedEnvironmentPlan plan;
  bool admitted = false;
  distributed::FixedMetadataWords decision;
  impl_->RunAgreedLocal([&] {
    const auto site_block = [&](const std::size_t site) {
      for (std::size_t b=0; b<impl_->blocks.size(); ++b) {
        const auto& sites=impl_->blocks[b].site_ids;
        if (std::find(sites.begin(),sites.end(),site)!=sites.end()) return b;
      }
      return impl_->blocks.size();
    };
    plan=PlanFixedEnvironments(queries,impl_->blocks.size(),
        impl_->right_environments_ready,impl_->right_canonical,site_block);
    if (plan.build) {
      // This is optional admission before any payload work. Overflow or an
      // insufficient conservative bound skips the optimization on all ranks;
      // actual failures after construction starts retain normal fast failure.
      try {
        std::size_t resident=0,maximum_operators=0;
        for (const auto& block:impl_->blocks)
          if (block.owner_rank==impl_->transport.logical_rank())
            resident=local::CheckedAdd({resident,local::CheckedMultiply({
                block.chi_right,block.chi_right,sizeof(sam::Complex)})});
        for (const auto& query:queries)
          maximum_operators=std::max(maximum_operators,query.operators.size());
        const auto boundary=impl_->MaximumBoundaryElements(true);
        const auto slices=impl_->MaximumSliceElements();
        const auto fixed=FixedContractionMemoryPlan(queries.size(),
            impl_->blocks.size(),maximum_operators,boundary,slices,
            impl_->transport.logical_size());
        TransferBackendWorkspace floor,reverse_floor;
        if (impl_->options.numerical_backend) {
          floor=impl_->options.numerical_backend->FixedWorkspaceFloor();
          reverse_floor=impl_->options.numerical_backend->WorkspaceFloor();
        }
        const auto fixed_work=local::CheckedAdd({fixed.fixed_bytes,fixed.slot_bytes,
            floor.fixed_bytes,floor.per_shot_bytes,floor.per_result_bytes});
        // Same boundary/slice charge as OwnedRightEnvironments, plus its
        // backend's minimum panel while the environments remain resident.
        const auto reverse_work=local::CheckedAdd({local::CheckedMultiply({
            local::CheckedAdd({local::CheckedMultiply({2,boundary}),
                local::CheckedMultiply({2,slices})}),sizeof(sam::Complex)}),
            reverse_floor.fixed_bytes,reverse_floor.per_shot_bytes,
            reverse_floor.per_result_bytes});
        admitted=FixedEnvironmentMemoryFits(impl_->ledger->available_headroom(),
            resident,std::max(fixed_work,reverse_work),
            bool(impl_->options.numerical_backend),available_workspace_bytes);
      } catch (const local::ResourceLimit&) {
        admitted=false;
      }
    }
    const std::uint64_t flags=(plan.build?1U:0U)|(plan.available?2U:0U)|
        (impl_->right_environments_ready?4U:0U)|(impl_->right_canonical?8U:0U);
    decision={flags,admitted?UINT64_C(1):UINT64_C(0)};
  });
  const auto words=impl_->transport.ExchangeFixedWords(impl_->Key(),decision,2);
  impl_->RunAgreedLocal([&] {
    if (words.size()!=local::CheckedMultiply({impl_->transport.logical_size(),std::size_t{2}}))
      throw local::InternalFault("fixed environment decision transcript differs");
    for (std::size_t r=0;r<impl_->transport.logical_size();++r) {
      if (words[2*r]!=decision[0] || words[2*r+1]>1)
        throw local::InternalFault("fixed environment decisions differ between ranks");
      admitted=admitted && words[2*r+1]!=0;
    }
  });
  if (plan.available) return true;
  if (!plan.build || !admitted) return false;
  OwnedRightEnvironments();
  return true;
}

const std::vector<DistributedTransfer::OwnedRightEnvironment> &
DistributedTransfer::OwnedRightEnvironments() const {
  if (impl_->right_environments_ready) return impl_->right_environments;
  if (impl_->right_canonical) {
    impl_->right_environments_ready = true;
    return impl_->right_environments;
  }
  auto workspace = impl_->ReserveBoundaryWorkspace(true, 1);
  std::vector<local::MemoryReservation> reservations;
  auto local_status = distributed::NoDistributedFailure();
  try {
    const auto local_block_count = static_cast<std::size_t>(std::count_if(
        impl_->blocks.begin(), impl_->blocks.end(),
        [&](const Impl::Block &block) {
          return block.owner_rank == impl_->transport.logical_rank();
        }));
    impl_->right_environments.reserve(local_block_count);
    for (const auto &block : impl_->blocks) {
      if (block.owner_rank != impl_->transport.logical_rank()) continue;
      reservations.push_back(impl_->ledger->ReserveResident(
          local::CheckedMultiply({block.chi_right, block.chi_right,
                                  sizeof(sam::Complex)})));
    }
  } catch (const std::exception &) {
    reservations.clear();
    local_status = distributed::BuildDistributedFailure(
        distributed::DistributedFailureCode::kResource,
        impl_->transport.logical_rank(), kTransferEvent, impl_->phase);
  }
  impl_->RequireAgreement(impl_->transport.Agree(impl_->Key(), local_status));
  if (!local_status.ok()) {
    throw local::InternalFault(
        "right-environment agreement accepted a local failure");
  }
  impl_->right_environment_reservations = std::move(reservations);
  const std::size_t last = impl_->blocks.size() - 1;
  std::vector<sam::Complex> right;
  impl_->RunAgreedOnOwner(impl_->blocks[last].owner_rank,
                          [&] { right = {{1.0, 0.0}}; });
  for (std::size_t reverse = impl_->blocks.size(); reverse-- > 0;) {
    const auto &block = impl_->blocks[reverse];
    std::vector<sam::Complex> next;
    impl_->RunAgreedOnOwner(block.owner_rank, [&] {
      impl_->right_environments.push_back(
          {reverse, block.chi_right, block.chi_right, std::move(right)});
      if(!impl_->options.numerical_backend)
        next.assign(block.chi_left * block.chi_left, {0.0, 0.0});
    });
    if(reverse==0&&impl_->sampling_norm>0)break;
    if(impl_->options.numerical_backend) {
      const std::vector<sam::Complex> empty;
      const auto& source=impl_->transport.logical_rank()==block.owner_rank ?
          impl_->right_environments.back().values:empty;
      next=impl_->options.numerical_backend->ContractRight(reverse,block.owner_rank,source);
      impl_->RunAgreedLocal([&] {
        if(next.size()!=(impl_->transport.logical_rank()==block.owner_rank ?
            local::CheckedMultiply({block.chi_left,block.chi_left}):0))
          throw local::InternalFault("measurement backend right boundary shape differs");
      });
    } else for (std::size_t physical = 0; physical < block.physical_dimension;
         ++physical) {
      auto slice = impl_->PhysicalSlice(block, physical);
      impl_->RunAgreedOnOwner(block.owner_rank, [&] {
        impl_->AccumulateBlockRight(
            block, impl_->right_environments.back().values, slice, &next);
      });
    }
    impl_->RunAgreedOnOwner(block.owner_rank, [&] {
      impl_->CheckValues(next);
      right = std::move(next);
      if(reverse==0) {
        impl_->sampling_norm=RequireHermitian(right.at(0)).real();
        if(impl_->sampling_norm<=0)throw local::NumericalFailure("sampling state has zero mass");
      }
    });
    if (reverse != 0) {
      right = impl_->MoveVector(block.owner_rank,
                                impl_->blocks[reverse - 1].owner_rank,
                                std::move(right),
                                block.chi_left * block.chi_left);
    }
  }
  std::sort(impl_->right_environments.begin(),
            impl_->right_environments.end(),
            [](const OwnedRightEnvironment &left,
               const OwnedRightEnvironment &right_value) {
              return left.block_ordinal < right_value.block_ordinal;
            });
  impl_->right_environments_ready = true;
  return impl_->right_environments;
}

SamplingWorkspaceProfile DistributedTransfer::sampling_workspace_profile()
    const {
  std::size_t maximum_physical = 1;
  for (const auto &block : impl_->blocks) {
    maximum_physical =
        std::max(maximum_physical, block.physical_dimension);
  }
  const auto floor=impl_->options.numerical_backend ?
      impl_->options.numerical_backend->WorkspaceFloor():TransferBackendWorkspace{};
  return {impl_->MaximumBoundaryElements(false), maximum_physical,
          impl_->MaximumSliceElements(),
          impl_->transport.logical_size(),bool(impl_->options.numerical_backend),
          floor.fixed_bytes,floor.per_shot_bytes,SupportsStreamingSampling(),impl_->bit_order.size()};
}

std::vector<SamplingRankCapacity> DistributedTransfer::RefreshSamplingCapacities(
    const std::vector<SamplingRankCapacity>& capacities,
    const std::size_t minimum_batch_size) const {
  distributed::FixedMetadataWords local;
  const auto rank=impl_->transport.logical_rank(),world=impl_->transport.logical_size();
  impl_->RunAgreedLocal([&] {
    if(capacities.size()!=world)
      throw local::LocalInputError("sampling capacity rank count differs");
    if(!minimum_batch_size)throw local::LocalInputError("sampling minimum batch must be positive");
    if(SupportsStreamingSampling()&&impl_->right_environments_ready){
      const auto profile=sampling_workspace_profile();
      const auto minimum=local::CheckedAdd({SamplingWorkspaceBytes(profile,minimum_batch_size,1),
          profile.backend_fixed_bytes,local::CheckedMultiply({minimum_batch_size,profile.backend_bytes_per_shot})});
      auto& cache=impl_->initial_distribution;
      cache.Trim(impl_->ledger,minimum);
      const auto& first=impl_->blocks.front();
      if(rank==first.owner_rank&&!impl_->options.numerical_backend->SupportsRowSampling(0))
        cache.Prepare(impl_->ledger,impl_->state.state_generation(),impl_->sampling_norm,
            first.physical_dimension,minimum,capacities[rank].available_workspace_bytes);
    }
    const auto h=impl_->ledger->available_headroom();
    auto available=std::min(capacities[rank].available_workspace_bytes,h.available_workspace_bytes);
    if(h.available_total_bytes)available=std::min(available,*h.available_total_bytes);
    if(impl_->options.numerical_backend)available=std::min(available,h.available_resident_bytes);
    local={available};
  });
  const auto words=impl_->transport.ExchangeFixedWords(impl_->Key(),local,1);
  std::vector<SamplingRankCapacity> result;
  impl_->RunAgreedLocal([&] {
    if(words.size()!=world)throw local::InternalFault("sampling live capacity transcript differs");
    result=capacities;
    for(std::size_t r=0;r<world;++r) {
      if(words[r]>std::numeric_limits<std::size_t>::max())
        throw local::InternalFault("sampling live capacity does not fit size_t");
      result[r].available_workspace_bytes=static_cast<std::size_t>(words[r]);
    }
  });
  return result;
}

DistributedTransfer::SamplingWorkspace
DistributedTransfer::ReserveSamplingWorkspace(const std::size_t bytes) const {
  if (bytes == 0) {
    throw local::LocalInputError(
        "sampling workspace reservation must be positive");
  }
  impl_->RunAgreedLocal([&] {
    if (*impl_->sampling_workspace_active) {
      throw local::InternalFault(
          "sampling workspace reservation is already active");
    }
  });
  std::unique_ptr<SamplingWorkspace::State> state;
  impl_->RunAgreedLocal([&] {
    state = std::make_unique<SamplingWorkspace::State>(
        impl_->sampling_workspace_active);
  });
  auto reservation = impl_->ReserveWorkspaceBytes(bytes);
  state->reservation.emplace(std::move(reservation));
  *impl_->sampling_workspace_active = true;
  return SamplingWorkspace(std::move(state));
}

BatchedConditionalWeights
DistributedTransfer::BatchedConditionalBlockWeights(
    const std::size_t block_ordinal, const std::size_t batch_size,
    const std::vector<sam::Complex> &left_prefixes,
    const std::size_t threads_per_rank, const bool broadcast_values) const {
  if (!impl_->right_environments_ready ||
      block_ordinal >= impl_->blocks.size() || batch_size == 0 ||
      threads_per_rank == 0 ||
      threads_per_rank >
          static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw local::LocalInputError(
        "batched conditional weights require a valid prepared shape");
  }
  const auto &block = impl_->blocks[block_ordinal];
  const auto expected_prefixes =
      local::CheckedMultiply({batch_size, block.chi_left});
  impl_->RunAgreedLocal([&] {
    if (impl_->transport.logical_rank() == block.owner_rank &&
        left_prefixes.size() != expected_prefixes) {
      throw local::LocalInputError("conditional prefix shape is invalid");
    }
  });
  const auto encoded_elements =
      local::CheckedMultiply({batch_size, block.physical_dimension});
  const auto scratch_elements = local::CheckedMultiply(
      {threads_per_rank, impl_->MaximumBoundaryElements(false)});
  std::optional<local::MemoryReservation> workspace;
  if (!*impl_->sampling_workspace_active) {
    workspace.emplace(impl_->ReserveWorkspaceBytes(local::CheckedMultiply(
        {local::CheckedAdd({encoded_elements, scratch_elements,
                            impl_->MaximumSliceElements()}),
         sizeof(sam::Complex)})));
  }
  std::vector<sam::Complex> encoded;
  std::size_t observed_threads = 0;
  if(!impl_->options.numerical_backend)impl_->RunAgreedOnOwner(block.owner_rank, [&] {
    encoded.resize(encoded_elements);
  });
  if(impl_->options.numerical_backend) {
    const std::vector<sam::Complex> empty;
    const std::vector<sam::Complex>* environment=nullptr;
    if(!impl_->right_canonical) environment=impl_->transport.logical_rank()==block.owner_rank ?
        &impl_->RightEnvironment(block_ordinal).values:&empty;
    encoded=impl_->options.numerical_backend->ConditionalWeights(
        block_ordinal,block.owner_rank,batch_size,left_prefixes,environment,threads_per_rank);
    observed_threads=impl_->options.numerical_backend->observed_packing_threads();
    impl_->RunAgreedLocal([&] {
      if(encoded.size()!=(impl_->transport.logical_rank()==block.owner_rank?encoded_elements:0))
        throw local::InternalFault("measurement backend conditional shape differs");
    });
  } else for (std::size_t physical = 0; physical < block.physical_dimension;
       ++physical) {
    auto slice = impl_->PhysicalSlice(block, physical);
    impl_->RunAgreedOnOwner(block.owner_rank, [&] {
      const auto *environment = impl_->right_canonical ? nullptr : &impl_->RightEnvironment(block_ordinal);
      observed_threads = std::max(
          observed_threads, ParallelSlots(
                                batch_size, threads_per_rank,
                                [&](const std::size_t slot) {
            const auto advanced = impl_->ContractBlockAmplitudeData(
                block, slice,
                left_prefixes.data() + slot * block.chi_left,
                block.chi_left);
            sam::Complex weight{0.0, 0.0};
            if (impl_->right_canonical) {
              for (const auto value : advanced) weight += std::norm(value);
            } else for (std::size_t nu = 0; nu < block.chi_right; ++nu) {
              for (std::size_t nu_bra = 0; nu_bra < block.chi_right;
                   ++nu_bra) {
                weight += advanced[nu] * std::conj(advanced[nu_bra]) *
                          environment->values[nu * block.chi_right + nu_bra];
              }
            }
            encoded[slot * block.physical_dimension + physical] = weight;
                                }));
    });
  }
  impl_->RunAgreedOnOwner(block.owner_rank, [&] {
  for(auto& weight:encoded) {
    if(!Finite(weight))throw local::NumericalFailure("conditional weight is nonfinite");
    const double imaginary_limit=impl_->options.hermitian_imag_absolute+
        impl_->options.hermitian_imag_relative*std::abs(weight.real());
    if(std::abs(weight.imag())>imaginary_limit)
      throw local::NumericalFailure("conditional weight has a material imaginary component");
    weight={weight.real(),0.0};
  }
  for (std::size_t slot = 0; slot < batch_size; ++slot) {
    double denominator = 0.0;
    for (std::size_t physical = 0; physical < block.physical_dimension;
         ++physical) {
      denominator +=
          encoded[slot * block.physical_dimension + physical].real();
    }
    if (!std::isfinite(denominator)) {
      throw local::NumericalFailure("conditional weight total is nonfinite");
    }
    const double scale = std::max(1.0, denominator);
    for (std::size_t physical = 0; physical < block.physical_dimension;
         ++physical) {
      const auto index = slot * block.physical_dimension + physical;
      double weight = encoded[index].real();
      if (weight < 0.0) {
        if (weight < -impl_->options.negative_roundoff_absolute * scale) {
          throw local::NumericalFailure(
              "conditional weight is materially negative");
        }
        weight = 0.0;
      }
      encoded[index] = {weight, 0.0};
    }
  }
  });
  if (broadcast_values) {
    encoded = impl_->BroadcastVector(block.owner_rank, std::move(encoded),
                                     encoded_elements);
  }
  return {batch_size, block.physical_dimension, std::move(encoded),
          observed_threads};
}

bool DistributedTransfer::SupportsStreamingSampling() const noexcept {
  return impl_->options.numerical_backend&&impl_->options.numerical_backend->SupportsStreamingWeights()&&!impl_->right_canonical;
}

StreamedBlockChoices DistributedTransfer::SampleBlockStream(
    const std::size_t ordinal,const std::size_t batch,const std::vector<sam::Complex>& prefixes,
    const std::vector<double>& uniforms,const std::size_t threads,
    const std::vector<std::size_t>& prefix_groups,const std::size_t batch_begin) const {
  if(!SupportsStreamingSampling()||!impl_->right_environments_ready||ordinal>=impl_->blocks.size()||!batch||!threads)
    throw local::LocalInputError("streamed sampling requires a prepared backend");
  const auto& block=impl_->blocks[ordinal];const auto rank=impl_->transport.logical_rank();
  StreamedBlockChoices result;result.physical_dimension=block.physical_dimension;
  std::vector<std::size_t> shot_rows,representatives;
  std::vector<sam::Complex> compact_prefix;
  const std::vector<sam::Complex>* evaluated_prefix=&prefixes;
  std::optional<local::MemoryReservation> workspace;
  std::size_t backend_minimum=0;
  std::size_t rows=0;bool distributed_rows=false;
  // Group ids come from exact sampled histories, never a floating point hash.
  impl_->RunAgreedLocal([&]{
    // The first owner can differ from this block's owner. Trim on every rank
    // before client allocation, in the existing agreed validation phase.
    auto& backend=*impl_->options.numerical_backend;
    if(!backend.IsBound(impl_->state,impl_->ledger))
      throw local::LocalInputError("streamed sampling backend binding differs");
    const auto floor=backend.WorkspaceFloor();
    backend_minimum=local::CheckedAdd({floor.fixed_bytes,local::CheckedMultiply({batch,floor.per_shot_bytes})});
    const auto client=*impl_->sampling_workspace_active?0:local::CheckedMultiply({batch,std::size_t{512}});
    impl_->initial_distribution.Trim(impl_->ledger,local::CheckedAdd({backend_minimum,client}));
    if(client)workspace.emplace(impl_->ledger->ReserveWorkspace(client));
    if(!prefix_groups.empty()&&prefix_groups.size()!=batch)
      throw local::LocalInputError("sampling prefix group size differs");
    shot_rows.resize(batch);representatives.assign(batch,batch);
    for(std::size_t shot=0;shot<batch;++shot){
      const auto row=ordinal==0?0:(prefix_groups.empty()?shot:prefix_groups[shot]);
      if(row>=batch)throw local::LocalInputError("sampling prefix group outside batch");
      shot_rows[shot]=row;rows=std::max(rows,row+1);
      if(representatives[row]==batch)representatives[row]=shot;
    }
    for(std::size_t row=0;row<rows;++row)if(representatives[row]==batch)
      throw local::LocalInputError("sampling prefix groups are not dense");
    distributed_rows=impl_->options.numerical_backend->SupportsRowSampling(ordinal);
  });
  ConditionalCdfPolicy policy{ordinal==0?impl_->sampling_norm:1,
      impl_->options.negative_roundoff_absolute,impl_->options.hermitian_imag_absolute,
      impl_->options.hermitian_imag_relative};
  impl_->RunAgreedOnOwner(block.owner_rank,[&]{
    if(prefixes.size()!=local::CheckedMultiply({batch,block.chi_left})||uniforms.size()!=batch)
      throw local::LocalInputError("streamed prefix/uniform shape differs");
    if(ordinal==0){
      if(block.chi_left!=1)throw local::InternalFault("initial sampling boundary differs");
      for(const auto z:prefixes)if(z!=sam::Complex(1,0))throw local::LocalInputError("initial sampling prefix must be one");
    }
    bool identity=rows==batch;
    for(std::size_t row=0;identity&&row<rows;++row)identity=representatives[row]==row;
    if(!identity){
      compact_prefix.resize(local::CheckedMultiply({rows,block.chi_left}));
      for(std::size_t row=0;row<rows;++row)
        std::copy_n(prefixes.data()+representatives[row]*block.chi_left,block.chi_left,
            compact_prefix.data()+row*block.chi_left);
      evaluated_prefix=&compact_prefix;
    }
  });
  const std::vector<sam::Complex> empty;
  const auto& right=rank==block.owner_rank?impl_->RightEnvironment(ordinal).values:empty;
  auto& backend=*impl_->options.numerical_backend;
  backend.SetSamplingContext(batch_begin,batch,rows);
  ConditionalChoices choices;
  if(distributed_rows){
    choices=backend.SampleRows(ordinal,block.owner_rank,rows,*evaluated_prefix,&right,
        shot_rows,uniforms,policy,threads);
  }else{
    std::optional<StreamingConditionalCdf> cdf;
    impl_->RunAgreedOnOwner(block.owner_rank,[&]{
      std::vector<std::size_t> local_rows(rows);
      for(std::size_t row=0;row<rows;++row)local_rows[row]=row;
      cdf.emplace(block.physical_dimension,rows,local_rows,shot_rows,uniforms,policy);
    });
    sam::Complex cache_status{};
    if(ordinal==0){
      impl_->RunAgreedOnOwner(block.owner_rank,[&]{
        auto& cache=impl_->initial_distribution;
        const bool ready=cache.Ready(impl_->state.state_generation(),policy.mass,block.physical_dimension);
        const bool writing=!ready&&cache.Prepare(impl_->ledger,impl_->state.state_generation(),policy.mass,block.physical_dimension,backend_minimum);
        cache_status={ready?1.0:0.0,writing?1.0:0.0};
      });
      cache_status=impl_->BroadcastScalar(block.owner_rank,cache_status);
    }
    const bool cache_hit=cache_status.real()!=0,cache_write=cache_status.imag()!=0;
    std::size_t expected_begin=0;
    const auto consume=[&](std::size_t begin,std::size_t count,const sam::Complex* weights){
      if(begin!=expected_begin||count>block.physical_dimension-begin)
        throw local::InternalFault("conditional stream ordering differs");
      expected_begin+=count;
      const auto actual=ParallelCdfRows(rows,threads,[&](std::size_t row){
        for(std::size_t p=0;p<count;++p)cdf->Consume(row,begin+p,weights[p*rows+row]);
        if(expected_begin==block.physical_dimension)cdf->Finish(row);
      });
      backend.RecordCdfThreads(actual);
      if(cache_write)std::copy_n(weights,count,impl_->initial_distribution.values().data()+begin);
    };
    if(cache_hit){
      impl_->RunAgreedOnOwner(block.owner_rank,[&]{consume(0,block.physical_dimension,impl_->initial_distribution.values().data());});
      backend.RecordInitialDistributionCache(true);
    }else{
      backend.StreamConditionalWeights(ordinal,block.owner_rank,rows,*evaluated_prefix,&right,threads,consume);
      if(cache_write){
        impl_->RunAgreedOnOwner(block.owner_rank,[&]{
          if(expected_begin!=block.physical_dimension)throw local::InternalFault("initial distribution stream incomplete");
          impl_->initial_distribution.Commit();
        });
        backend.RecordInitialDistributionCache(false);
      }
    }
    impl_->RunAgreedOnOwner(block.owner_rank,[&]{choices=cdf->Take();});
  }
  impl_->RunAgreedOnOwner(block.owner_rank,[&]{
    result.indices.resize(batch);result.selected_masses=std::move(choices.masses);
    for(std::size_t shot=0;shot<batch;++shot){
      if(!choices.indices_plus_one[shot]||choices.indices_plus_one[shot]>block.physical_dimension)
        throw local::NumericalFailure("conditional stream did not choose a physical value");
      result.indices[shot]=static_cast<std::size_t>(choices.indices_plus_one[shot]-1);
    }
  });
  result.observed_threads=backend.observed_packing_threads();
  return result;
}

std::size_t DistributedTransfer::block_owner_rank(
    const std::size_t block_ordinal) const {
  return impl_->blocks.at(block_ordinal).owner_rank;
}

BatchedBlockPrefixes DistributedTransfer::BatchedAdvanceBlockPrefixes(
    const std::size_t block_ordinal, const std::size_t batch_size,
    const std::vector<std::size_t> &physical_indices,
    const std::vector<sam::Complex> &left_prefixes,
    const std::size_t threads_per_rank) const {
  return AdvanceBlockPrefixesImpl(block_ordinal, batch_size, physical_indices,
      left_prefixes, threads_per_rank, false);
}

BatchedBlockPrefixes DistributedTransfer::AdvanceBlockPrefixesImpl(
    const std::size_t block_ordinal, const std::size_t batch_size,
    const std::vector<std::size_t> &physical_indices,
    const std::vector<sam::Complex> &left_prefixes,
    const std::size_t threads_per_rank, const bool choices_broadcast,
    const std::vector<double>* selected_masses) const {
  if (block_ordinal >= impl_->blocks.size() || batch_size == 0 ||
      physical_indices.size() != batch_size || threads_per_rank == 0 ||
      threads_per_rank >
          static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw local::LocalInputError("batched sampled block shape is invalid");
  }
  const auto &block = impl_->blocks[block_ordinal];
  const auto expected_prefixes =
      local::CheckedMultiply({batch_size, block.chi_left});
  impl_->RunAgreedLocal([&] {
    for (const auto physical : physical_indices) {
      if (physical >= block.physical_dimension) {
        throw local::LocalInputError(
            "batched sampled physical index is invalid");
      }
    }
    if (impl_->transport.logical_rank() == block.owner_rank &&
        left_prefixes.size() != expected_prefixes) {
      throw local::LocalInputError("batched sampled prefix shape is invalid");
    }
  });
  if (!choices_broadcast) {
    distributed::FixedMetadataWords local_indices;
    impl_->RunAgreedLocal([&] {
      local_indices.reserve(physical_indices.size());
      for (const auto physical : physical_indices) {
        local_indices.push_back(static_cast<std::uint64_t>(physical));
      }
    });
    const auto all_indices = impl_->transport.ExchangeFixedWords(
        impl_->Key(), local_indices, local_indices.size());
    bool indices_match =
        all_indices.size() ==
        impl_->transport.logical_size() * local_indices.size();
    for (std::size_t rank = 0;
         indices_match && rank < impl_->transport.logical_size(); ++rank) {
      indices_match = std::equal(
          local_indices.begin(), local_indices.end(),
          all_indices.begin() + rank * local_indices.size());
    }
    const auto indices_status =
        indices_match
            ? distributed::NoDistributedFailure()
            : distributed::BuildDistributedFailure(
                  distributed::DistributedFailureCode::kProtocolMismatch,
                  impl_->transport.logical_rank(), kTransferEvent,
                  impl_->phase);
    impl_->RequireAgreement(
        impl_->transport.Agree(impl_->Key(), indices_status));
  }
  std::vector<std::size_t> unique_physical;
  impl_->RunAgreedLocal([&] {
    unique_physical = physical_indices;
  std::sort(unique_physical.begin(), unique_physical.end());
  unique_physical.erase(
      std::unique(unique_physical.begin(), unique_physical.end()),
      unique_physical.end());
  });
  const auto advanced_elements =
      local::CheckedMultiply({batch_size, block.chi_right});
  const auto scratch_elements = local::CheckedMultiply(
      {threads_per_rank, impl_->MaximumBoundaryElements(false)});
  std::optional<local::MemoryReservation> workspace;
  if (!*impl_->sampling_workspace_active) {
    const std::size_t value_bytes = local::CheckedMultiply(
        {local::CheckedAdd({advanced_elements, scratch_elements,
                            impl_->MaximumSliceElements()}),
         sizeof(sam::Complex)});
    const std::size_t transcript_bytes = local::CheckedMultiply(
        {batch_size,
         local::CheckedAdd(
             {impl_->transport.logical_size(), std::size_t{2}}),
         sizeof(std::uint64_t)});
    workspace.emplace(impl_->ReserveWorkspaceBytes(
        local::CheckedAdd({value_bytes, transcript_bytes})));
  }
  std::vector<sam::Complex> advanced;
  std::size_t observed_threads = 0;
  if(!impl_->options.numerical_backend)impl_->RunAgreedOnOwner(block.owner_rank, [&] {
    advanced.resize(advanced_elements);
  });
  if(impl_->options.numerical_backend) {
    advanced=impl_->options.numerical_backend->AdvancePrefixes(
        block_ordinal,block.owner_rank,physical_indices,left_prefixes,threads_per_rank);
    observed_threads=impl_->options.numerical_backend->observed_packing_threads();
    impl_->RunAgreedLocal([&] {
      if(advanced.size()!=(impl_->transport.logical_rank()==block.owner_rank?advanced_elements:0))
        throw local::InternalFault("measurement backend prefix shape differs");
      impl_->CheckValues(advanced);
      if(selected_masses&&impl_->transport.logical_rank()==block.owner_rank) {
        if(selected_masses->size()!=batch_size)throw local::LocalInputError("selected mass count differs");
        for(std::size_t slot=0;slot<batch_size;++slot) {
          const double mass=(*selected_masses)[slot];
          if(!std::isfinite(mass)||mass<=0)throw local::NumericalFailure("selected branch mass invalid");
          const double scale=std::sqrt(mass);
          for(std::size_t j=0;j<block.chi_right;++j){auto& z=advanced[slot*block.chi_right+j];z/=scale;
            if(!Finite(z))throw local::NumericalFailure("normalized sampling prefix nonfinite");}
        }
      }
    });
  } else for (const auto physical : unique_physical) {
    auto slice = impl_->PhysicalSlice(block, physical);
    impl_->RunAgreedOnOwner(block.owner_rank, [&] {
      observed_threads = std::max(
          observed_threads, ParallelSlots(
                                batch_size, threads_per_rank,
                                [&](const std::size_t slot) {
                                  if (physical_indices[slot] != physical) {
                                    return;
                                  }
                                  const auto next =
                                      impl_->ContractBlockAmplitudeData(
                                          block, slice,
                                          left_prefixes.data() +
                                              slot * block.chi_left,
                                          block.chi_left);
                                  std::copy(
                                      next.begin(), next.end(),
                                      advanced.begin() +
                                          static_cast<std::ptrdiff_t>(
                                              slot * block.chi_right));
                                }));
    });
  }
  if (block_ordinal + 1 < impl_->blocks.size()) {
    advanced = impl_->MoveVector(block.owner_rank,
                                 impl_->blocks[block_ordinal + 1].owner_rank,
                                 advanced, advanced_elements);
  }
  return {batch_size, block.chi_right, std::move(advanced),
          observed_threads};
}

#include "measurement/sampling_shared_prefix.inc"

std::vector<double> DistributedTransfer::ConditionalBlockWeights(
    const std::size_t block_ordinal,
    const std::vector<sam::Complex> &left_prefix) const {
  const auto batched =
      BatchedConditionalBlockWeights(block_ordinal, 1, left_prefix, 1);
  std::vector<double> result;
  result.reserve(batched.values.size());
  for (const auto value : batched.values) result.push_back(value.real());
  return result;
}

std::vector<sam::Complex> DistributedTransfer::AdvanceBlockPrefix(
    const std::size_t block_ordinal, const std::size_t physical_index,
    const std::vector<sam::Complex> &left_prefix) const {
  return BatchedAdvanceBlockPrefixes(block_ordinal, 1, {physical_index},
                                     left_prefix, 1)
      .values;
}

const std::vector<std::size_t> &DistributedTransfer::bit_order_site_ids()
    const noexcept {
  return impl_->bit_order;
}

std::size_t DistributedTransfer::block_count() const noexcept {
  return impl_->blocks.size();
}

const std::vector<std::size_t> &DistributedTransfer::block_site_ids(
    const std::size_t block_ordinal) const {
  if (block_ordinal >= impl_->blocks.size()) {
    throw local::LocalInputError("measurement block ordinal is invalid");
  }
  return impl_->blocks[block_ordinal].site_ids;
}

sam::Complex DistributedTransfer::RequireHermitian(
    const sam::Complex value) const {
  if (!Finite(value)) {
    throw local::NumericalFailure("Hermitian measurement is nonfinite");
  }
  const double limit = impl_->options.hermitian_imag_absolute +
                       impl_->options.hermitian_imag_relative *
                           std::abs(value.real());
  if (std::abs(value.imag()) > limit) {
    throw local::NumericalFailure(
        "Hermitian measurement has a material imaginary residual");
  }
  return {value.real(), 0.0};
}

}  // namespace sam::measurement
