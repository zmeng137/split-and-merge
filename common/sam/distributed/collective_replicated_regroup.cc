#include "distributed/collective_replicated_regroup.h"
#include "benchmark/compute_probe.h"

#include "distributed/distributed_product_state_bootstrap.h"
#include "distributed/distributed_svd_backend.h"
#include "distributed/distributed_svd_retention.h"
#include "distributed/execution_layout.h"
#include "distributed/regroup_fixed_transcript_vector_transfer.h"
#include "distributed/regroup_rank_planner.h"
#include "distributed/tensor_shard.h"
#include "local/dense_block_state.h"
#include "local/exact_regrouping.h"
#include "local/factorization_planner.h"
#include "local/lapack_factorization_backend.h"
#include "local/local_errors.h"
#include "local/regrouping_plan.h"
#include "local/regrouping_tensor_ops.h"
#include "local/split_factor_assembly.h"
#include "local/regrouping_transaction.h"
#include "local/truncation_ledger.h"
#include "local/truncation_policy.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sam::distributed {
namespace {

constexpr std::uint64_t kEvent = UINT64_C(0x44594e5245475250);
constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);
constexpr std::size_t kRoot = 0;
constexpr std::size_t kEvidenceWords = 10;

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

void HashWord(std::uint64_t *hash, const std::uint64_t word) noexcept {
  for (unsigned int shift = 0; shift < 64; shift += 8) {
    *hash = (*hash ^ ((word >> shift) & UINT64_C(0xff))) * kFnvPrime;
  }
}

std::uint64_t TextFingerprint(const std::string &text) noexcept {
  std::uint64_t hash = kFnvOffset;
  for (const unsigned char byte : text) {
    hash = (hash ^ byte) * kFnvPrime;
  }
  return hash;
}

std::uint64_t EvidenceFingerprint(const RegroupSvdEvidence &record) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashWord(&hash, record.event_index);
  HashWord(&hash, record.full_rank);
  HashWord(&hash, record.retained_rank);
  HashWord(&hash, DoubleBits(record.relative_discarded_weight));
  HashWord(&hash, record.tolerance_satisfied);
  HashWord(&hash, record.hit_rank_cap);
  HashWord(&hash, DoubleBits(record.reconstruction_residual));
  HashWord(&hash, DoubleBits(record.left_orthogonality_residual));
  HashWord(&hash, DoubleBits(record.right_orthogonality_residual));
  HashWord(&hash, record.diagnostics_measured ? UINT64_C(1) : UINT64_C(0));
  return hash;
}

DistributedFailureRecord FailureForCurrentException(
    const CollectiveTransport &transport, const std::uint64_t phase) noexcept {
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
    return BuildDistributedFailure(DistributedFailureCode::kProtocolMismatch,
                                   transport.logical_rank(), kEvent, phase);
  }
}

class Protocol final {
 public:
  Protocol(CollectiveTransport &transport, const std::uint64_t schedule,
           const std::uint64_t generation, const std::size_t tile_elements,
           const RegroupVectorTransferProtocol vector_transfer_protocol)
      : transport_(transport),
        schedule_(schedule),
        generation_(generation),
        tile_elements_(tile_elements),
        vector_transfer_protocol_(vector_transfer_protocol) {}

  template <typename Function>
  void Agreed(Function &&function) {
    auto status = NoDistributedFailure();
    std::exception_ptr local_exception;
    try {
      std::forward<Function>(function)();
    } catch (...) {
      local_exception = std::current_exception();
      status = FailureForCurrentException(transport_, phase_);
    }
    const auto agreed = transport_.Agree(Key(), status);
    if (!agreed.ok() && transport_.logical_size() == 1 &&
        local_exception != nullptr) {
      std::rethrow_exception(local_exception);
    }
    Require(agreed);
  }

  FixedMetadataWords BroadcastWords(const FixedMetadataWords &root_words,
                                    const std::size_t word_count) {
    return ShareWords(kRoot, root_words, word_count);
  }

  FixedMetadataWords ShareWords(const std::size_t source,
                                const FixedMetadataWords &source_words,
                                const std::size_t word_count) {
    FixedMetadataWords local;
    Agreed([&] {
      if (source >= transport_.logical_size()) {
        throw sam::local::LocalInputError(
            "regroup metadata source rank is invalid");
      }
      local.assign(word_count, 0);
      if (transport_.logical_rank() == source) {
        if (source_words.size() != word_count) {
          throw sam::local::InternalFault(
              "regroup metadata source has the wrong size");
        }
        local = source_words;
      }
    });
    const auto gathered =
        transport_.ExchangeFixedWords(Key(), local, word_count);
    FixedMetadataWords result;
    Agreed([&] {
      if (gathered.size() != transport_.logical_size() * word_count) {
        throw sam::local::InternalFault(
            "regroup metadata collective has the wrong size");
      }
      const auto begin = gathered.begin() +
                         static_cast<std::ptrdiff_t>(source * word_count);
      result.assign(begin,
                    begin + static_cast<std::ptrdiff_t>(word_count));
    });
    return result;
  }

  std::vector<sam::Complex> MoveVector(
      const std::size_t source, const std::size_t destination,
      const std::vector<sam::Complex> *source_values,
      const std::size_t expected_size) {
    if (source == destination ||
        vector_transfer_protocol_ ==
            RegroupVectorTransferProtocol::kLegacySingleFrame) {
      return MoveVectorLegacy(source, destination, source_values,
                              expected_size);
    }
    auto result = RunRegroupFixedTranscriptVectorTransfer(
        transport_, {schedule_, kEvent, generation_, phase_, source,
                     destination, source_values, expected_size,
                     tile_elements_});
    phase_ = result.next_phase_ordinal;
    Require(result.agreed_status);
    return std::move(result.destination_values);
  }

  std::vector<sam::Complex> MoveVectorLegacy(
      const std::size_t source, const std::size_t destination,
      const std::vector<sam::Complex> *source_values,
      const std::size_t expected_size) {
    std::vector<sam::Complex> received;
    Agreed([&] {
      if (source >= transport_.logical_size() ||
          destination >= transport_.logical_size() || expected_size == 0) {
        throw sam::local::LocalInputError(
            "regroup transfer identity is invalid");
      }
      if (transport_.logical_rank() == source &&
          (source_values == nullptr || source_values->size() != expected_size)) {
        throw sam::local::InternalFault(
            "regroup transfer source payload is incomplete");
      }
      if (transport_.logical_rank() == destination) {
        if (source == destination) {
          received = *source_values;
        } else {
          received.assign(expected_size, sam::Complex{});
        }
      }
    });
    if (source == destination) return received;

    const std::size_t frame_count =
        (expected_size + tile_elements_ - 1) / tile_elements_;
    for (std::size_t frame = 0; frame < frame_count; ++frame) {
      const std::size_t offset = frame * tile_elements_;
      const std::size_t count =
          std::min(tile_elements_, expected_size - offset);
      const TransferIdentity identity{source, destination, frame, offset,
                                      count};
      std::optional<OutboundTransferFrameView> outbound;
      std::optional<InboundTransferFrameView> inbound;
      std::uint64_t sender_digest = 0;
      if (transport_.logical_rank() == source) {
        outbound = OutboundTransferFrameView{
            identity, source_values->data() + offset,
            BitwiseComplexDigest(source_values->data() + offset, count)};
      }
      if (transport_.logical_rank() == destination) {
        inbound = InboundTransferFrameView{
            identity, received.data() + offset, &sender_digest};
      }
      transport_.Exchange(Key(), outbound, inbound);
      Agreed([&] {
        if (transport_.logical_rank() == destination &&
            sender_digest !=
                BitwiseComplexDigest(received.data() + offset, count)) {
          throw sam::local::InternalFault(
              "regroup transfer digest mismatch");
        }
      });
    }
    return received;
  }

  std::vector<sam::Complex> BroadcastVector(
      const std::vector<sam::Complex> *root_values,
      const std::size_t expected_size) {
    std::vector<sam::Complex> result;
    for (std::size_t destination = 0;
         destination < transport_.logical_size(); ++destination) {
      auto delivered = MoveVector(kRoot, destination, root_values,
                                  expected_size);
      if (transport_.logical_rank() == destination) {
        result = std::move(delivered);
      }
    }
    return result;
  }

 private:
  CollectiveOperationKey Key() {
    return BuildCollectiveOperationKey(
        {transport_.process_group_fingerprint(), schedule_, kEvent, phase_++,
         generation_});
  }

  [[noreturn]] void ThrowFailure(
      const DistributedFailureRecord &failure) const {
    if (failure.code() == DistributedFailureCode::kResource) {
      throw sam::local::ResourceLimit(
          "collective replicated regroup exceeded resources at phase " +
          std::to_string(failure.phase_ordinal()));
    }
    if (failure.code() == DistributedFailureCode::kNonFinite) {
      throw sam::local::NumericalFailure(
          "collective replicated regroup produced nonfinite data at phase " +
          std::to_string(failure.phase_ordinal()));
    }
    if (failure.code() == DistributedFailureCode::kShape) {
      throw sam::local::LocalInputError(
          "collective replicated regroup input is inconsistent at phase " +
          std::to_string(failure.phase_ordinal()));
    }
    throw sam::local::InternalFault(
        "collective replicated regroup protocol failed at phase " +
        std::to_string(failure.phase_ordinal()));
  }

  void Require(const DistributedFailureRecord &failure) const {
    if (!failure.ok()) ThrowFailure(failure);
  }

  CollectiveTransport &transport_;
  std::uint64_t schedule_;
  std::uint64_t generation_;
  std::size_t tile_elements_;
  RegroupVectorTransferProtocol vector_transfer_protocol_;
  std::uint64_t phase_ = 0;
};

const LogicalTensorShard &WholeShard(const DistributedBlockMps &state,
                                     const std::size_t block_id) {
  const LogicalTensorShard *result = nullptr;
  for (const auto &shard : state.manifest()) {
    if (shard.block_id() != block_id) continue;
    const auto &shape = shard.global_shape().extents();
    const auto &range = shard.logical_range();
    if (range.begin() != std::vector<std::size_t>(shape.size(), 0) ||
        range.extent() != shape || result != nullptr) {
      throw sam::local::LocalInputError(
          "replicated regroup requires one whole shard per block");
    }
    result = &shard;
  }
  if (result == nullptr || result->global_shape().rank() != 3) {
    throw sam::local::LocalInputError(
        "replicated regroup block tensor is missing");
  }
  return *result;
}

const std::vector<sam::Complex> *LocalPayload(
    const DistributedBlockMps &state, const LogicalTensorShard &logical) {
  for (const auto &local : state.local_shards()) {
    if (local.logical().shard_id() == logical.shard_id()) {
      return &local.payload();
    }
  }
  return nullptr;
}

std::size_t PreflightUpperBound(const DistributedBlockMps &state,
                                const std::size_t num_sites,
                                const std::size_t target_blocks) {
  std::size_t source_elements = 0;
  for (const auto &shard : state.manifest()) {
    source_elements = sam::local::CheckedAdd(
        {source_elements, shard.logical_range().element_count()});
  }
  const std::size_t full_state = sam::local::CheckedPowerOfTwo(num_sites);
  const std::size_t conservative_elements = sam::local::CheckedAdd(
      {sam::local::CheckedMultiply({source_elements, std::size_t{4}}),
       sam::local::CheckedMultiply(
           {full_state, std::max<std::size_t>(target_blocks, 1),
            std::size_t{8}})});
  return sam::local::CheckedMultiply(
      {conservative_elements, sizeof(sam::Complex)});
}

std::vector<std::size_t> OrderedSites(const DistributedBlockMps &state) {
  std::vector<std::size_t> result;
  for (const auto &block : state.partition_identity()->ordered_blocks()) {
    result.insert(result.end(), block.physical_site_ids.begin(),
                  block.physical_site_ids.end());
  }
  return result;
}

struct SerializedBlock final {
  std::vector<std::size_t> sites;
  std::size_t chi_left;
  std::size_t chi_right;
  std::vector<sam::Complex> payload;
  std::uint64_t checksum;
};

struct SerializedTarget final {
  std::vector<SerializedBlock> blocks;
  std::vector<std::vector<double>> bonds;
};

RegroupSvdEvidence MakeEvidence(const sam::local::SvdErrorRecord &record) {
  if (!record.has_metrics() ||
      record.event_kind() != sam::local::SvdEventKind::kRegroupSplit) {
    throw sam::local::InternalFault(
        "regroup returned incomplete SVD evidence");
  }
  RegroupSvdEvidence result{
      record.context().event_index,
      record.decision().full_rank(),
      record.decision().retained_rank(),
      record.decision().relative_discarded_weight(),
      record.decision().tolerance_satisfied(),
      record.decision().hit_dmax(),
      record.reconstruction_residual(),
      record.left_orthogonality_residual(),
      record.right_orthogonality_residual(),
      0};
  result.fingerprint = EvidenceFingerprint(result);
  return result;
}

FixedMetadataWords PackEvidence(
    const std::vector<RegroupSvdEvidence> &records) {
  FixedMetadataWords words(records.size() * kEvidenceWords, 0);
  for (std::size_t index = 0; index < records.size(); ++index) {
    const auto &record = records.at(index);
    const std::size_t base = index * kEvidenceWords;
    words.at(base) = record.event_index;
    words.at(base + 1) = record.full_rank;
    words.at(base + 2) = record.retained_rank;
    words.at(base + 3) = DoubleBits(record.relative_discarded_weight);
    words.at(base + 4) = record.tolerance_satisfied;
    words.at(base + 5) = record.hit_rank_cap;
    words.at(base + 6) = DoubleBits(record.reconstruction_residual);
    words.at(base + 7) = DoubleBits(record.left_orthogonality_residual);
    words.at(base + 8) = DoubleBits(record.right_orthogonality_residual);
    words.at(base + 9) = record.fingerprint;
  }
  return words;
}

std::vector<RegroupSvdEvidence> UnpackEvidence(
    const FixedMetadataWords &words) {
  if (words.size() % kEvidenceWords != 0) {
    throw sam::local::InternalFault("regroup evidence width is invalid");
  }
  std::vector<RegroupSvdEvidence> result;
  result.reserve(words.size() / kEvidenceWords);
  for (std::size_t base = 0; base < words.size(); base += kEvidenceWords) {
    RegroupSvdEvidence record{
        static_cast<std::size_t>(words.at(base)),
        static_cast<std::size_t>(words.at(base + 1)),
        static_cast<std::size_t>(words.at(base + 2)),
        BitsDouble(words.at(base + 3)),
        words.at(base + 4) != 0,
        words.at(base + 5) != 0,
        BitsDouble(words.at(base + 6)),
        BitsDouble(words.at(base + 7)),
        BitsDouble(words.at(base + 8)),
        words.at(base + 9)};
    if (!std::isfinite(record.relative_discarded_weight) ||
        !std::isfinite(record.reconstruction_residual) ||
        !std::isfinite(record.left_orthogonality_residual) ||
        !std::isfinite(record.right_orthogonality_residual) ||
        record.full_rank == 0 || record.retained_rank == 0 ||
        record.retained_rank > record.full_rank ||
        EvidenceFingerprint(record) != record.fingerprint) {
      throw sam::local::InternalFault(
          "regroup evidence failed collective validation");
    }
    result.push_back(record);
  }
  return result;
}

}  // namespace

CollectiveReplicatedRegroupReceipt ExecuteCollectiveReplicatedRegroup(
    DistributedBlockMps *state,
    const MaterializedColumnPartition &target_partition,
    const CollectiveReplicatedRegroupOptions &options,
    const sam::local::LocalMathBackend &local_math,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  if (state == nullptr) {
    throw sam::local::LocalInputError("regroup state is null");
  }
  const std::uint64_t schedule_fingerprint = TextFingerprint(
      target_partition.fingerprint + ":" +
      std::to_string(options.layer_ordinal));
  Protocol protocol(transport, schedule_fingerprint,
                    state->state_generation(), options.transfer_tile_elements,
                    options.vector_transfer_protocol);

  std::uint64_t source_partition_fingerprint = 0;
  std::size_t upper_bound = 0;
  protocol.Agreed([&] {
    if (ledger == nullptr || !state->formal_bound() ||
        state->partition_identity() == nullptr ||
        state->logical_rank() != transport.logical_rank() ||
        state->world_size() != transport.logical_size() ||
        options.transfer_tile_elements == 0 ||
        options.memory_bytes_per_rank == 0 ||
        !std::isfinite(options.truncation_tolerance) ||
        options.truncation_tolerance < 0.0 ||
        options.truncation_tolerance >= 1.0 ||
        (options.chi_max.has_value() && *options.chi_max == 0) ||
        options.pattern < 'A' ||
        options.pattern > 'D' || target_partition.ordered_blocks.empty() ||
        target_partition.site_order != OrderedSites(*state)) {
      throw sam::local::LocalInputError(
          "collective replicated regroup options are inconsistent");
    }
    source_partition_fingerprint =
        state->partition_identity()->partition_fingerprint();
    upper_bound = PreflightUpperBound(
        *state, target_partition.site_order.size(),
        target_partition.ordered_blocks.size());
    if (upper_bound > options.memory_bytes_per_rank) {
      throw sam::local::ResourceLimit(
          "replicated regroup preflight exceeds memory_bytes_per_rank");
    }
  });

  std::vector<sam::local::DenseBlockTensor> local_blocks;
  std::vector<sam::local::SchmidtBond> local_bonds;
  std::optional<sam::local::DenseBlockMps> dense_source;
  const auto &source_blocks = state->partition_identity()->ordered_blocks();
  if (transport.logical_rank() == kRoot) {
    local_blocks.reserve(source_blocks.size());
    local_bonds.reserve(state->bonds().size());
  }
  for (std::size_t ordinal = 0; ordinal < source_blocks.size(); ++ordinal) {
    const auto &block = source_blocks.at(ordinal);
    const auto &logical = WholeShard(*state, block.block_id);
    const auto &shape = logical.global_shape().extents();
    const auto *payload = LocalPayload(*state, logical);
    auto root_payload = protocol.MoveVector(
        logical.owner_rank(), kRoot, payload, logical.global_shape().element_count());
    protocol.Agreed([&] {
      if (transport.logical_rank() != kRoot) return;
      if (shape.at(1) !=
          sam::local::CheckedPowerOfTwo(block.physical_site_ids.size())) {
        throw sam::local::LocalInputError(
            "source physical dimension does not match its sites");
      }
      local_blocks.push_back(sam::local::DenseBlockTensor::FromData(
          {ordinal, block.physical_site_ids, shape.at(0), shape.at(2)},
          std::move(root_payload), ledger));
    });
  }
  protocol.Agreed([&] {
    if (transport.logical_rank() != kRoot) return;
    for (const auto &bond : state->bonds()) {
      local_bonds.push_back(sam::local::SchmidtBond::Create(
          bond.singular_values(), ledger));
    }
    dense_source.emplace(sam::local::DenseBlockMps::Create(
        target_partition.site_order.size(),
        state->source_circuit_fingerprint(), std::move(local_blocks),
        std::move(local_bonds)));
  });

  std::optional<sam::local::DenseBlockMps> dense_target;
  std::vector<RegroupSvdEvidence> root_evidence;
  protocol.Agreed([&] {
    if (transport.logical_rank() != kRoot) return;
    std::vector<std::size_t> source_sizes;
    std::vector<std::size_t> target_sizes;
    for (const auto &block : source_blocks) {
      source_sizes.push_back(block.physical_site_ids.size());
    }
    for (const auto &block : target_partition.ordered_blocks) {
      target_sizes.push_back(block.size());
    }
    sam::local::LapackExactFactorizationBackend backend(local_math);
    const auto plan =
        sam::local::BuildRegroupingPlan(source_sizes, target_sizes);
    const sam::local::ExactPlannerContext planner{
        options.memory_bytes_per_rank, sam::local::AllReferenceCapabilities(),
        sam::local::ReferenceAnalyticalProfile()};
    auto result = sam::local::RegroupTruncated(
        *dense_source, plan, planner,
        {options.chi_max.value_or(std::numeric_limits<std::size_t>::max()),
         options.truncation_tolerance, options.fixed_rank},
        {options.layer_ordinal + 1, options.layer_ordinal,
         options.layer_ordinal, options.pattern},
        backend, ledger);
    for (const auto &record : result.records()) {
      root_evidence.push_back(MakeEvidence(record));
    }
    dense_target.emplace(result.TakeState());
  });
  dense_source.reset();

  SerializedTarget serialized;
  protocol.Agreed([&] {
    if (transport.logical_rank() != kRoot) return;
    serialized.blocks.reserve(target_partition.ordered_blocks.size());
    for (std::size_t block = 0;
         block < target_partition.ordered_blocks.size(); ++block) {
      const auto &tensor = dense_target->block(block);
      std::vector<sam::Complex> payload(tensor.data().begin(),
                                        tensor.data().end());
      const auto checksum = ComputeComplex128Checksum(payload);
      serialized.blocks.push_back(
          {tensor.physical_sites(), tensor.chi_left(), tensor.chi_right(),
           std::move(payload), checksum});
      if (block < target_partition.ordered_blocks.size() - 1) {
        serialized.bonds.push_back(dense_target->bond(block).values());
      }
    }
  });
  dense_target.reset();

  const auto evidence_count_words = protocol.BroadcastWords(
      transport.logical_rank() == kRoot
          ? FixedMetadataWords{root_evidence.size()}
          : FixedMetadataWords{},
      1);
  const std::size_t evidence_count =
      static_cast<std::size_t>(evidence_count_words.front());
  const auto evidence_words = protocol.BroadcastWords(
      transport.logical_rank() == kRoot ? PackEvidence(root_evidence)
                                        : FixedMetadataWords{},
      sam::local::CheckedMultiply({evidence_count, kEvidenceWords}));
  std::vector<RegroupSvdEvidence> evidence;
  protocol.Agreed([&] { evidence = UnpackEvidence(evidence_words); });

  const std::size_t block_count = target_partition.ordered_blocks.size();
  const std::size_t metadata_words = sam::local::CheckedAdd(
      {std::size_t{2},
       sam::local::CheckedMultiply({block_count, std::size_t{5}}),
       target_partition.site_order.size()});
  FixedMetadataWords root_metadata;
  protocol.Agreed([&] {
    if (transport.logical_rank() != kRoot) return;
    root_metadata.reserve(metadata_words);
    root_metadata.push_back(block_count);
    root_metadata.push_back(state->partition_generation() + 1);
    for (std::size_t block = 0; block < block_count; ++block) {
      const auto &value = serialized.blocks.at(block);
      root_metadata.push_back(block);
      root_metadata.push_back(value.sites.size());
      root_metadata.push_back(value.chi_left);
      root_metadata.push_back(value.chi_right);
      root_metadata.push_back(value.checksum);
      for (const auto site : value.sites) root_metadata.push_back(site);
    }
    if (root_metadata.size() != metadata_words) {
      throw sam::local::InternalFault(
          "regroup successor metadata size is inconsistent");
    }
  });
  const auto metadata =
      protocol.BroadcastWords(root_metadata, metadata_words);

  std::vector<DistributedPartitionBlockInput> target_blocks;
  std::vector<LogicalTensorShard> target_manifest;
  std::vector<LocalTensorShardInput> target_payloads;
  std::vector<std::size_t> chi_lefts;
  std::vector<std::size_t> chi_rights;
  const std::uint64_t target_partition_generation = metadata.at(1);
  std::size_t cursor = 2;
  protocol.Agreed([&] {
    if (metadata.at(0) != block_count ||
        target_partition_generation != state->partition_generation() + 1) {
      throw sam::local::InternalFault(
          "regroup successor generation metadata is invalid");
    }
    target_blocks.reserve(block_count);
    target_manifest.reserve(block_count);
    chi_lefts.reserve(block_count);
    chi_rights.reserve(block_count);
  });
  for (std::size_t ordinal = 0; ordinal < block_count; ++ordinal) {
    const std::size_t block_id = metadata.at(cursor++);
    const std::size_t site_count = metadata.at(cursor++);
    const std::size_t chi_left = metadata.at(cursor++);
    const std::size_t chi_right = metadata.at(cursor++);
    const std::uint64_t checksum = metadata.at(cursor++);
    std::vector<std::size_t> sites;
    sites.reserve(site_count);
    for (std::size_t site = 0; site < site_count; ++site) {
      sites.push_back(metadata.at(cursor++));
    }
    const std::size_t physical = sam::local::CheckedPowerOfTwo(site_count);
    const std::size_t elements = sam::local::CheckedMultiply(
        {chi_left, physical, chi_right});
    const std::size_t owner = ordinal % transport.logical_size();
    const std::vector<sam::Complex> *root_payload = nullptr;
    if (transport.logical_rank() == kRoot) {
      root_payload = &serialized.blocks.at(ordinal).payload;
    }
    auto owner_payload =
        protocol.MoveVector(kRoot, owner, root_payload, elements);
    protocol.Agreed([&] {
      if (block_id != ordinal ||
          sites != target_partition.ordered_blocks.at(ordinal) ||
          chi_left == 0 || chi_right == 0 ||
          (transport.logical_rank() == owner &&
           ComputeComplex128Checksum(owner_payload) != checksum)) {
        throw sam::local::InternalFault(
            "regroup successor block metadata is invalid");
      }
      const auto shape = BuildTensorShape(
          {chi_left, physical, chi_right},
          DistributedScalarType::kComplex128);
      const auto range = BuildTensorIndexRange(
          shape, {0, 0, 0}, {chi_left, physical, chi_right});
      const auto logical = BuildLogicalTensorShard(
          {ordinal + 1, block_id, state->state_generation(), shape, range,
           state->process_group_id(), owner, checksum});
      target_manifest.push_back(logical);
      target_blocks.push_back({block_id, std::move(sites)});
      chi_lefts.push_back(chi_left);
      chi_rights.push_back(chi_right);
      if (transport.logical_rank() == owner) {
        target_payloads.push_back({ordinal + 1, std::move(owner_payload)});
      }
    });
  }
  protocol.Agreed([&] {
    if (cursor != metadata.size()) {
      throw sam::local::InternalFault(
          "regroup successor metadata has trailing words");
    }
  });
  serialized.blocks.clear();

  std::vector<DistributedSchmidtBondInput> target_bonds;
  target_bonds.reserve(block_count - 1);
  for (std::size_t bond = 0; bond + 1 < block_count; ++bond) {
    const std::size_t count = chi_rights.at(bond);
    const std::vector<sam::Complex> *root_values = nullptr;
    std::vector<sam::Complex> root_complex;
    protocol.Agreed([&] {
      if (chi_rights.at(bond) != chi_lefts.at(bond + 1)) {
        throw sam::local::InternalFault(
            "regroup successor adjacent dimensions disagree");
      }
      if (transport.logical_rank() == kRoot) {
        const auto &values = serialized.bonds.at(bond);
        if (values.size() != count) {
          throw sam::local::InternalFault(
              "regroup successor bond size is inconsistent");
        }
        root_complex.reserve(count);
        for (const double value : values) root_complex.push_back({value, 0.0});
        root_values = &root_complex;
      }
    });
    auto values = protocol.BroadcastVector(root_values, count);
    protocol.Agreed([&] {
      std::vector<double> real_values;
      real_values.reserve(values.size());
      for (const auto value : values) {
        if (!std::isfinite(value.real()) || value.imag() != 0.0 ||
            value.real() < 0.0) {
          throw sam::local::NumericalFailure(
              "regroup successor bond is invalid");
        }
        real_values.push_back(value.real());
      }
      target_bonds.push_back(
          {bond, bond + 1, std::move(real_values)});
    });
  }
  serialized.bonds.clear();

  const std::uint64_t target_partition_fingerprint =
      ComputeDistributedBootstrapPartitionFingerprint(
          state->source_circuit_fingerprint(), target_partition_generation,
          target_blocks);
  std::optional<DistributedBlockMps> successor;
  protocol.Agreed([&] {
    successor.emplace(DistributedBlockMps::CreateFormal(
        {target_partition_fingerprint, target_partition_generation,
         state->source_circuit_fingerprint(), target_blocks},
        state->state_generation(), state->logical_rank(), state->world_size(),
        std::move(target_manifest), std::move(target_payloads),
        std::move(target_bonds), ledger));
  });
  *state = std::move(*successor);

  return {kCollectiveReplicatedRegroupBackend,
          source_partition_fingerprint,
          target_partition_fingerprint,
          upper_bound,
          std::move(evidence)};
}

namespace {

struct DistributedFragmentDescriptor final {
  std::vector<std::size_t> sites;
  std::size_t chi_left;
  std::size_t chi_right;
  std::size_t owner;
};

struct DistributedTargetDescriptor final {
  std::vector<std::size_t> sites;
  std::size_t chi_left;
  std::size_t chi_right;
  std::size_t owner;
  std::uint64_t checksum;
};

class RegroupSvdObserver final : public sam::local::ActualSvdCallObserver {
 public:
  void BeforeBackendSvd(sam::local::ExactFactorizationMethod method,
                        std::size_t, std::size_t) override {
    if (method != sam::local::ExactFactorizationMethod::kDirectSvd ||
        before_ != 0) {
      throw sam::local::InternalFault(
          "distributed regroup SVD observer order is invalid");
    }
    ++before_;
  }

  void AfterBackendSvd(sam::local::ExactFactorizationMethod method,
                       std::size_t full_rank) noexcept override {
    if (method == sam::local::ExactFactorizationMethod::kDirectSvd &&
        full_rank != 0 && before_ == 1) {
      ++after_;
    }
  }

  bool complete() const noexcept { return before_ == 1 && after_ == 1; }

 private:
  std::size_t before_ = 0;
  std::size_t after_ = 0;
};

std::size_t BlockDistributedPreflightUpperBound(
    const DistributedBlockMps &state, const std::size_t num_sites,
    const std::size_t target_blocks) {
  const std::size_t replicated =
      PreflightUpperBound(state, num_sites, target_blocks);
  std::size_t maximum_block_elements = 0;
  for (const auto &shard : state.manifest()) {
    maximum_block_elements =
        std::max(maximum_block_elements,
                 shard.logical_range().element_count());
  }
  const std::size_t distributed_share =
      sam::local::CheckedAdd(
          {replicated, state.world_size() - 1}) /
      state.world_size();
  return sam::local::CheckedAdd(
      {distributed_share,
       sam::local::CheckedMultiply(
           {maximum_block_elements, sizeof(sam::Complex), std::size_t{12}})});
}

std::vector<sam::Complex> DistributeRegroupMatrix(
    const sam::local::DenseMatrix *source_matrix, const std::size_t source,
    const FactorizationLayout &layout, Protocol *protocol,
    CollectiveTransport *transport) {
  std::vector<sam::Complex> local;
  const auto shape = layout.global_matrix_shape();
  std::vector<std::vector<sam::Complex>> outbound_by_rank;
  protocol->Agreed([&] {
    if (transport->logical_rank() != source) return;
    if (source_matrix == nullptr || source_matrix->rows() != shape[0] ||
        source_matrix->columns() != shape[1]) {
      throw sam::local::InternalFault(
          "distributed regroup source matrix is unavailable");
    }
    outbound_by_rank = PackRegroupMatrixByRank(
        source_matrix->values(), shape, layout.process_grid(),
        layout.tile_shape(), layout.rank_order());
  });
  for (std::size_t destination = 0;
       destination < transport->logical_size(); ++destination) {
    const std::size_t count = BlockCyclicLocalElementCount(
        shape, layout.process_grid(), layout.tile_shape(),
        layout.rank_order(), destination);
    std::vector<sam::Complex> delivered;
    if (count != 0) {
      delivered = protocol->MoveVector(
          source, destination,
          transport->logical_rank() == source
              ? &outbound_by_rank.at(destination)
              : nullptr,
          count);
    }
    if (transport->logical_rank() == destination) {
      local = std::move(delivered);
    }
  }
  return local;
}

std::optional<sam::local::DenseMatrix> GatherRegroupFactor(
    const std::vector<sam::Complex> &local_factor,
    const std::vector<std::size_t> &elements_per_rank,
    const std::array<std::size_t, 2> global_shape,
    const FactorizationLayout &layout, const std::size_t destination,
    Protocol *protocol, CollectiveTransport *transport) {
  std::vector<std::vector<sam::Complex>> gathered;
  protocol->Agreed([&] {
    if (elements_per_rank.size() != transport->logical_size() ||
        local_factor.size() !=
            elements_per_rank.at(transport->logical_rank())) {
      throw sam::local::InternalFault(
          "distributed regroup factor shard shape is inconsistent");
    }
    if (transport->logical_rank() == destination) {
      gathered.resize(transport->logical_size());
    }
  });
  for (std::size_t source = 0; source < transport->logical_size(); ++source) {
    const std::size_t count = elements_per_rank.at(source);
    std::vector<sam::Complex> delivered;
    if (count != 0) {
      delivered = protocol->MoveVector(
          source, destination,
          transport->logical_rank() == source ? &local_factor : nullptr,
          count);
    }
    if (transport->logical_rank() == destination) {
      gathered.at(source) = std::move(delivered);
    }
  }
  std::optional<sam::local::DenseMatrix> result;
  protocol->Agreed([&] {
    if (transport->logical_rank() != destination) return;
    std::vector<sam::Complex> values(
        sam::local::CheckedMultiply({global_shape[0], global_shape[1]}));
    for (std::size_t row = 0; row < global_shape[0]; ++row) {
      for (std::size_t column = 0; column < global_shape[1]; ++column) {
        const auto location = LocateBlockCyclicElement(
            global_shape, layout.process_grid(), layout.tile_shape(),
            layout.rank_order(), row, column);
        values.at(row * global_shape[1] + column) =
            gathered.at(location.logical_rank)
                .at(location.local_element_offset);
      }
    }
    result.emplace(global_shape[0], global_shape[1], std::move(values));
  });
  return result;
}

double LeftOrthogonalityResidual(const sam::local::DenseMatrix &u) {
  long double squared = 0.0L;
  for (std::size_t left = 0; left < u.columns(); ++left) {
    for (std::size_t right = 0; right < u.columns(); ++right) {
      sam::Complex dot{};
      for (std::size_t row = 0; row < u.rows(); ++row) {
        dot += std::conj(u(row, left)) * u(row, right);
      }
      if (left == right) dot -= sam::Complex{1.0, 0.0};
      squared += std::norm(dot);
    }
  }
  return std::sqrt(static_cast<double>(squared));
}

double RightOrthogonalityResidual(const sam::local::DenseMatrix &vh) {
  long double squared = 0.0L;
  for (std::size_t upper = 0; upper < vh.rows(); ++upper) {
    for (std::size_t lower = 0; lower < vh.rows(); ++lower) {
      sam::Complex dot{};
      for (std::size_t column = 0; column < vh.columns(); ++column) {
        dot += vh(upper, column) * std::conj(vh(lower, column));
      }
      if (upper == lower) dot -= sam::Complex{1.0, 0.0};
      squared += std::norm(dot);
    }
  }
  return std::sqrt(static_cast<double>(squared));
}

RegroupSvdEvidence BuildDistributedEvidence(
    const std::size_t event_index,
    const sam::local::TruncationDecision &decision,
    const double reconstruction_residual,
    const double left_orthogonality_residual,
    const double right_orthogonality_residual) {
  RegroupSvdEvidence evidence{
      event_index,
      decision.full_rank(),
      decision.retained_rank(),
      decision.relative_discarded_weight(),
      decision.tolerance_satisfied(),
      decision.hit_dmax(),
      reconstruction_residual,
      left_orthogonality_residual,
      right_orthogonality_residual,
      0};
  evidence.fingerprint = EvidenceFingerprint(evidence);
  return evidence;
}

std::vector<double> PrefixSpectrum(const std::vector<double> &values,
                                   const std::size_t count) {
  if (count > values.size()) {
    throw sam::local::InternalFault(
        "distributed regroup retained spectrum exceeds full rank");
  }
  return std::vector<double>(values.begin(),
                             values.begin() +
                                 static_cast<std::ptrdiff_t>(count));
}

}  // namespace

CollectiveReplicatedRegroupReceipt ExecuteCollectiveRegroup(
    DistributedBlockMps *state,
    const MaterializedColumnPartition &target_partition,
    const CollectiveReplicatedRegroupOptions &options,
    const sam::local::LocalMathBackend &local_math,
    const DistributedSvdBackend *distributed_svd,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  if (transport.logical_size() == 1) {
    return ExecuteCollectiveReplicatedRegroup(
        state, target_partition, options, local_math, transport, ledger);
  }
  if (state == nullptr || distributed_svd == nullptr) {
    throw DistributedBackendUnavailable(
        "multi-rank regroup requires a distributed SVD backend");
  }
  const std::uint64_t schedule_fingerprint = TextFingerprint(
      target_partition.fingerprint + ":" +
      std::to_string(options.layer_ordinal) + ":block-distributed");
  Protocol protocol(transport, schedule_fingerprint,
                    state->state_generation(), options.transfer_tile_elements,
                    options.vector_transfer_protocol);

  std::uint64_t source_partition_fingerprint = 0;
  std::size_t upper_bound = 0;
  std::optional<sam::local::RegroupingPlan> regroup_plan;
  protocol.Agreed([&] {
    if (ledger == nullptr || !state->formal_bound() ||
        state->partition_identity() == nullptr ||
        state->logical_rank() != transport.logical_rank() ||
        state->world_size() != transport.logical_size() ||
        options.transfer_tile_elements == 0 ||
        options.memory_bytes_per_rank == 0 ||
        !std::isfinite(options.truncation_tolerance) ||
        options.truncation_tolerance < 0.0 ||
        options.truncation_tolerance >= 1.0 ||
        (options.chi_max.has_value() && *options.chi_max == 0) ||
        options.pattern < 'A' ||
        options.pattern > 'D' || target_partition.ordered_blocks.empty() ||
        target_partition.site_order != OrderedSites(*state) ||
        distributed_svd->capabilities().backend_id !=
            kBlockDistributedRegroupSvdBackend ||
        distributed_svd->capabilities().readiness !=
            DistributedSvdReadiness::kPlatformVerified) {
      throw sam::local::LocalInputError(
          "block-distributed regroup options are inconsistent");
    }
    source_partition_fingerprint =
        state->partition_identity()->partition_fingerprint();
    upper_bound = BlockDistributedPreflightUpperBound(
        *state, target_partition.site_order.size(),
        target_partition.ordered_blocks.size());
    if (upper_bound > options.memory_bytes_per_rank) {
      throw sam::local::ResourceLimit(
          "block-distributed regroup preflight exceeds memory_bytes_per_rank");
    }
    std::vector<std::size_t> source_sizes;
    std::vector<std::size_t> target_sizes;
    for (const auto &block : state->partition_identity()->ordered_blocks()) {
      source_sizes.push_back(block.physical_site_ids.size());
    }
    for (const auto &block : target_partition.ordered_blocks) {
      target_sizes.push_back(block.size());
    }
    regroup_plan.emplace(
        sam::local::BuildRegroupingPlan(source_sizes, target_sizes));
  });

  std::vector<std::size_t> rank_order(transport.logical_size());
  std::iota(rank_order.begin(), rank_order.end(), std::size_t{0});
  std::vector<std::optional<sam::local::DenseBlockTensor>> fragments;
  std::vector<DistributedFragmentDescriptor> fragment_descriptors;
  std::vector<std::vector<double>> refinement_bonds;
  std::vector<RegroupSvdEvidence> evidence;
  protocol.Agreed([&] {
    fragments.reserve(regroup_plan->refinement_partition().size());
    fragment_descriptors.reserve(
        regroup_plan->refinement_partition().size());
    if (regroup_plan->refinement_partition().size() > 1) {
      refinement_bonds.reserve(
          regroup_plan->refinement_partition().size() - 1);
    }
    evidence.reserve(regroup_plan->refinement_partition().size());
  });

  const auto &source_blocks = state->partition_identity()->ordered_blocks();
  for (const auto &source_split : regroup_plan->source_splits()) {
    const auto &source_block = source_blocks.at(source_split.source_block_index);
    const auto &logical = WholeShard(*state, source_block.block_id);
    const auto &source_shape = logical.global_shape().extents();
    const std::size_t owner = logical.owner_rank();
    const auto *source_payload = LocalPayload(*state, logical);
    std::optional<sam::local::DenseBlockTensor> current;
    std::vector<std::size_t> current_sites = source_block.physical_site_ids;
    std::size_t current_chi_left = source_shape.at(0);
    const std::size_t source_chi_right = source_shape.at(2);
    protocol.Agreed([&] {
      if (source_shape.at(1) !=
          sam::local::CheckedPowerOfTwo(current_sites.size())) {
        throw sam::local::LocalInputError(
            "block-distributed regroup source physical shape is invalid");
      }
      if (transport.logical_rank() == owner) {
        if (source_payload == nullptr ||
            source_payload->size() != logical.global_shape().element_count()) {
          throw sam::local::InternalFault(
              "block-distributed regroup source payload is unavailable");
        }
        current.emplace(sam::local::DenseBlockTensor::FromData(
            {fragments.size(), current_sites, current_chi_left,
             source_chi_right},
            *source_payload, ledger));
      }
    });

    for (std::size_t segment = 0;
         segment + 1 < source_split.refinement_segments.size(); ++segment) {
      const std::size_t cut = source_split.refinement_segments.at(segment);
      const bool has_left_schmidt = !fragment_descriptors.empty();
      std::optional<sam::local::DenseBlockTensor> centered;
      std::optional<sam::local::DenseMatrix> matrix;
      protocol.Agreed([&] {
        if (cut == 0 || cut >= current_sites.size()) {
          throw sam::local::InternalFault(
              "block-distributed regroup split cut is not internal");
        }
        if (transport.logical_rank() != owner) return;
        if (!current.has_value()) {
          throw sam::local::InternalFault(
              "block-distributed regroup current tensor is unavailable");
        }
        const sam::local::DenseBlockTensor *split_source = &*current;
        if (has_left_schmidt) {
          const auto bond = sam::local::SchmidtBond::Create(
              refinement_bonds.back(), ledger);
          centered.emplace(sam::local::AbsorbLeftSchmidtForRegroup(
              *current, bond, ledger, options.fixed_rank));
          split_source = &*centered;
        }
        matrix.emplace(sam::local::BlockToSplitMatrix(*split_source, cut));
      });

      const auto tensor_shape = BuildTensorShape(
          {current_chi_left,
           sam::local::CheckedPowerOfTwo(current_sites.size()),
           source_chi_right},
          DistributedScalarType::kComplex128);
      const std::array<std::size_t, 2> matrix_shape{
          sam::local::CheckedMultiply(
              {current_chi_left, sam::local::CheckedPowerOfTwo(cut)}),
          sam::local::CheckedMultiply(
              {sam::local::CheckedPowerOfTwo(current_sites.size() - cut),
               source_chi_right})};
      const auto rank_layout =
          PlanRegroupRankLayout(matrix_shape, transport.logical_size());
      const auto process_grid = rank_layout.process_grid;
      const auto tile = rank_layout.tile_shape;
      const auto layout = BuildRegroupSplitFactorizationLayout(
          "sam.regroup-split-layout.v1", state->process_group_id(),
          source_block.block_id, tensor_shape, cut, process_grid, tile,
          rank_order);
      const auto svd_plan =
          distributed_svd->Plan(layout, options.memory_bytes_per_rank);
      auto local_matrix = DistributeRegroupMatrix(
          transport.logical_rank() == owner ? &*matrix : nullptr, owner,
          layout, &protocol, &transport);
      const auto matrix_view = BuildDistributedMatrixShardView(
          layout, transport.logical_rank(), local_matrix);
      RegroupSvdObserver observer;
      const auto full =
          distributed_svd->Factorize(matrix_view, svd_plan, observer);
      protocol.Agreed([&] {
        if (!observer.complete()) {
          throw sam::local::InternalFault(
              "block-distributed regroup SVD observer is incomplete");
        }
      });
      const auto retention_plan = PlanTruncatedDistributedSvdRetention(
          svd_plan, full.singular_values(),
          {options.chi_max.value_or(std::numeric_limits<std::size_t>::max()),
           options.truncation_tolerance, options.fixed_rank});
      const auto retained =
          RetainDistributedSvdResult(full, retention_plan, ledger);
      const std::size_t retained_rank =
          retention_plan.decision().retained_rank();
      const std::array<std::size_t, 2> u_shape{matrix_shape[0],
                                               retained_rank};
      const std::array<std::size_t, 2> vh_shape{retained_rank,
                                                matrix_shape[1]};
      std::optional<sam::local::DenseMatrix> gathered_u;
      std::optional<sam::local::DenseMatrix> gathered_vh;
      {
        sam::benchmark::ScopedComputeProbeRegion gather_probe(
            sam::benchmark::ComputeProbeRegion::kRegroupFactorGather,
            retained_rank);
        gathered_u = GatherRegroupFactor(
            retained.local_u(), retention_plan.u_elements_per_rank(), u_shape,
            layout, owner, &protocol, &transport);
        gathered_vh = GatherRegroupFactor(
            retained.local_vh(), retention_plan.vh_elements_per_rank(),
            vh_shape, layout, owner, &protocol, &transport);
      }

      std::optional<sam::local::SplitFactorAssembly> split;
      std::optional<RegroupSvdEvidence> local_evidence;
      protocol.Agreed([&] {
        if (transport.logical_rank() != owner) return;
        if (!gathered_u.has_value() || !gathered_vh.has_value() ||
            !matrix.has_value()) {
          throw sam::local::InternalFault(
              "block-distributed regroup gathered factors are incomplete");
        }
        const auto raw_spectrum =
            PrefixSpectrum(full.singular_values(), retained_rank);
        const sam::local::ExactSvdResult raw(
            sam::local::DenseMatrix(gathered_u->rows(), gathered_u->columns(),
                                    gathered_u->values()),
            raw_spectrum,
            sam::local::DenseMatrix(gathered_vh->rows(),
                                    gathered_vh->columns(),
                                    gathered_vh->values()));
        double raw_residual = 0.0;
        {
          const auto reconstructed = [&] {
            sam::benchmark::ScopedComputeProbeRegion reconstruction_probe(
                sam::benchmark::ComputeProbeRegion::kRegroupReconstruction,
                retained_rank);
            return sam::local::Reconstruct(raw);
          }();
          sam::benchmark::ScopedComputeProbeRegion residual_probe(
              sam::benchmark::ComputeProbeRegion::kRegroupResidual);
          raw_residual =
              sam::local::RelativeResidual(*matrix, reconstructed);
        }
        double left_residual = 0.0;
        double right_residual = 0.0;
        {
          sam::benchmark::ScopedComputeProbeRegion orthogonality_probe(
              sam::benchmark::ComputeProbeRegion::kRegroupOrthogonality);
          left_residual = LeftOrthogonalityResidual(*gathered_u);
          right_residual = RightOrthogonalityResidual(*gathered_vh);
        }
        if (!std::isfinite(raw_residual) ||
            !std::isfinite(left_residual) ||
            !std::isfinite(right_residual)) {
          throw sam::local::NumericalFailure(
              "block-distributed regroup SVD evidence is non-finite");
        }
        const sam::local::ExactSvdResult normalized(
            std::move(*gathered_u), retained.singular_values(),
            std::move(*gathered_vh));
        const sam::local::DenseBlockTensor *split_source =
            centered.has_value() ? &*centered : &*current;
        {
          sam::benchmark::ScopedComputeProbeRegion assembly_probe(
              sam::benchmark::ComputeProbeRegion::kRegroupAssembly,
              retained_rank);
          split.emplace(sam::local::AssembleSplitFactors(
              *split_source, cut, fragments.size(), fragments.size() + 1,
              normalized, ledger));
        }
        local_evidence.emplace(BuildDistributedEvidence(
            evidence.size(), retention_plan.decision(), raw_residual,
            left_residual, right_residual));
      });
      FixedMetadataWords local_evidence_words;
      protocol.Agreed([&] {
        if (transport.logical_rank() == owner) {
          local_evidence_words = PackEvidence({*local_evidence});
        }
      });
      const auto shared_evidence_words =
          protocol.ShareWords(owner, local_evidence_words, kEvidenceWords);
      protocol.Agreed([&] {
        auto shared = UnpackEvidence(shared_evidence_words);
        if (shared.size() != 1 || shared.front().event_index != evidence.size()) {
          throw sam::local::InternalFault(
              "block-distributed regroup evidence order is invalid");
        }
        evidence.push_back(shared.front());
      });

      protocol.Agreed([&] {
        const auto middle = current_sites.begin() +
                            static_cast<std::ptrdiff_t>(cut);
        std::vector<std::size_t> left_sites(current_sites.begin(), middle);
        std::vector<std::size_t> right_sites(middle, current_sites.end());
        fragment_descriptors.push_back(
            {left_sites, current_chi_left, retained_rank, owner});
        if (transport.logical_rank() == owner) {
          auto left = split->TakeLeft();
          if (has_left_schmidt) {
            const auto bond = sam::local::SchmidtBond::Create(
                refinement_bonds.back(), ledger);
            sam::local::RemoveLeftSchmidtForRegroup(&left, bond, options.fixed_rank);
          }
          fragments.emplace_back(std::move(left));
          current = split->TakeRight();
        } else {
          fragments.emplace_back(std::nullopt);
        }
        refinement_bonds.push_back(retained.singular_values());
        current_sites = std::move(right_sites);
        current_chi_left = retained_rank;
      });
    }

    protocol.Agreed([&] {
      fragment_descriptors.push_back(
          {current_sites, current_chi_left, source_chi_right, owner});
      if (transport.logical_rank() == owner) {
        fragments.emplace_back(std::move(*current));
      } else {
        fragments.emplace_back(std::nullopt);
      }
      if (source_split.source_block_index + 1 < source_blocks.size()) {
        refinement_bonds.push_back(
            state->bonds().at(source_split.source_block_index)
                .singular_values());
      }
    });
  }

  protocol.Agreed([&] {
    if (fragments.size() != regroup_plan->refinement_partition().size() ||
        fragment_descriptors.size() != fragments.size() ||
        refinement_bonds.size() + 1 != fragments.size()) {
      throw sam::local::InternalFault(
          "block-distributed regroup refinement is inconsistent");
    }
  });

  std::vector<std::size_t> target_weights;
  std::vector<std::size_t> target_owners;
  protocol.Agreed([&] {
    target_weights.reserve(regroup_plan->target_merges().size());
    for (const auto &merge : regroup_plan->target_merges()) {
      if (merge.refinement_count == 0 ||
          merge.refinement_begin >= fragment_descriptors.size() ||
          merge.refinement_count >
              fragment_descriptors.size() - merge.refinement_begin) {
        throw sam::local::InternalFault(
            "block-distributed regroup target merge is invalid");
      }
      std::size_t sites = 0;
      for (std::size_t offset = 0; offset < merge.refinement_count; ++offset) {
        sites = sam::local::CheckedAdd(
            {sites, fragment_descriptors
                        .at(merge.refinement_begin + offset)
                        .sites.size()});
      }
      const auto &first =
          fragment_descriptors.at(merge.refinement_begin);
      const auto &last = fragment_descriptors.at(
          merge.refinement_begin + merge.refinement_count - 1);
      target_weights.push_back(sam::local::CheckedMultiply(
          {first.chi_left, sam::local::CheckedPowerOfTwo(sites),
           last.chi_right}));
    }
    target_owners = PlanBalancedRegroupOwners(
        target_weights, transport.logical_size());
  });

  std::vector<std::optional<sam::local::DenseBlockTensor>> target_tensors;
  std::vector<DistributedTargetDescriptor> target_descriptors;
  protocol.Agreed([&] {
    target_tensors.reserve(regroup_plan->target_merges().size());
    target_descriptors.reserve(regroup_plan->target_merges().size());
  });
  for (std::size_t target = 0;
       target < regroup_plan->target_merges().size(); ++target) {
    const auto &merge = regroup_plan->target_merges().at(target);
    const std::size_t owner = target_owners.at(target);
    std::optional<sam::local::DenseBlockTensor> merged;
    std::vector<std::size_t> target_sites;
    for (std::size_t offset = 0; offset < merge.refinement_count; ++offset) {
      const std::size_t index = merge.refinement_begin + offset;
      const auto &descriptor = fragment_descriptors.at(index);
      const std::size_t elements = sam::local::CheckedMultiply(
          {descriptor.chi_left,
           sam::local::CheckedPowerOfTwo(descriptor.sites.size()),
           descriptor.chi_right});
      const std::vector<sam::Complex> *source_values = nullptr;
      if (transport.logical_rank() == descriptor.owner) {
        if (!fragments.at(index).has_value()) {
          throw sam::local::InternalFault(
              "block-distributed regroup fragment owner lacks payload");
        }
        const sam::local::DenseBlockTensor &fragment = *fragments.at(index);
        source_values = &fragment.data();
      }
      auto delivered = protocol.MoveVector(descriptor.owner, owner,
                                           source_values, elements);
      protocol.Agreed([&] {
        target_sites.insert(target_sites.end(), descriptor.sites.begin(),
                            descriptor.sites.end());
        if (transport.logical_rank() != owner) return;
        auto part = sam::local::DenseBlockTensor::FromData(
            {index, descriptor.sites, descriptor.chi_left,
             descriptor.chi_right},
            std::move(delivered), ledger);
        if (!merged.has_value()) {
          merged.emplace(sam::local::CopyRegroupBlock(part, target, ledger));
        } else {
          const auto bond = sam::local::SchmidtBond::Create(
              refinement_bonds.at(index - 1), ledger);
          merged.emplace(sam::local::MergeBlocksExact(
              *merged, bond, part, target, ledger));
        }
      });
    }
    FixedMetadataWords checksum_words;
    protocol.Agreed([&] {
      if (transport.logical_rank() == owner) {
        const sam::local::DenseBlockTensor &value = *merged;
        checksum_words = {ComputeComplex128Checksum(value.data())};
      }
    });
    const auto shared_checksum = protocol.ShareWords(owner, checksum_words, 1);
    protocol.Agreed([&] {
      const auto &first = fragment_descriptors.at(merge.refinement_begin);
      const auto &last = fragment_descriptors.at(
          merge.refinement_begin + merge.refinement_count - 1);
      target_descriptors.push_back(
          {target_sites, first.chi_left, last.chi_right, owner,
           shared_checksum.front()});
      if (transport.logical_rank() == owner) {
        target_tensors.emplace_back(std::move(*merged));
      } else {
        target_tensors.emplace_back(std::nullopt);
      }
    });
  }

  const std::uint64_t target_partition_generation =
      state->partition_generation() + 1;
  std::vector<DistributedPartitionBlockInput> target_blocks;
  std::vector<LogicalTensorShard> target_manifest;
  std::vector<LocalTensorShardInput> target_payloads;
  std::vector<DistributedSchmidtBondInput> target_bonds;
  protocol.Agreed([&] {
    for (std::size_t target = 0; target < target_descriptors.size(); ++target) {
      const auto &descriptor = target_descriptors.at(target);
      if (descriptor.sites != target_partition.ordered_blocks.at(target)) {
        throw sam::local::InternalFault(
            "block-distributed regroup target sites are inconsistent");
      }
      const auto physical =
          sam::local::CheckedPowerOfTwo(descriptor.sites.size());
      const auto shape = BuildTensorShape(
          {descriptor.chi_left, physical, descriptor.chi_right},
          DistributedScalarType::kComplex128);
      const auto range = BuildTensorIndexRange(
          shape, {0, 0, 0},
          {descriptor.chi_left, physical, descriptor.chi_right});
      const auto logical = BuildLogicalTensorShard(
          {target + 1, target, state->state_generation(), shape, range,
           state->process_group_id(), descriptor.owner,
           descriptor.checksum});
      target_manifest.push_back(logical);
      target_blocks.push_back({target, descriptor.sites});
      if (transport.logical_rank() == descriptor.owner) {
        const sam::local::DenseBlockTensor &tensor = *target_tensors.at(target);
        target_payloads.push_back({target + 1, tensor.data()});
      }
      if (target + 1 < target_descriptors.size()) {
        const auto &merge = regroup_plan->target_merges().at(target);
        const std::size_t boundary =
            merge.refinement_begin + merge.refinement_count - 1;
        target_bonds.push_back(
            {target, target + 1, refinement_bonds.at(boundary)});
      }
    }
  });
  const std::uint64_t target_partition_fingerprint =
      ComputeDistributedBootstrapPartitionFingerprint(
          state->source_circuit_fingerprint(), target_partition_generation,
          target_blocks);
  std::optional<DistributedBlockMps> successor;
  protocol.Agreed([&] {
    successor.emplace(DistributedBlockMps::CreateFormal(
        {target_partition_fingerprint, target_partition_generation,
         state->source_circuit_fingerprint(), target_blocks},
        state->state_generation(), state->logical_rank(), state->world_size(),
        std::move(target_manifest), std::move(target_payloads),
        std::move(target_bonds), ledger));
  });
  *state = std::move(*successor);
  return {kCollectiveBlockDistributedRegroupBackend,
          source_partition_fingerprint,
          target_partition_fingerprint,
          upper_bound,
          std::move(evidence)};
}

}  // namespace sam::distributed
