#include "distributed/distributed_checkpoint_v2.h"

#include "local/local_errors.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <utility>

namespace {

constexpr std::uint64_t kCheckpointV2RecoveryEvent =
    0x53414d4450433252ULL;
constexpr std::uint64_t kV2RecoveryDecodePhase = 0;
constexpr std::uint64_t kV2RecoveryIdentityPreparationPhase = 1;
constexpr std::uint64_t kV2RecoveryIdentityExchangePhase = 2;
constexpr std::uint64_t kV2RecoveryIdentityCompletionPhase = 3;
constexpr std::uint64_t kV2RecoveryStatePhase = 4;

sam::distributed::CollectiveOperationKey RecoveryKey(
    const sam::distributed::CollectiveTransport &transport,
    const sam::distributed::RecoveryPlacementPlan &target,
    std::uint64_t phase) {
  return sam::distributed::BuildCollectiveOperationKey(
      sam::distributed::CollectiveOperationKeyInput{
          transport.process_group_fingerprint(), target.fingerprint(),
          kCheckpointV2RecoveryEvent, phase,
          target.expected_state_generation()});
}

sam::distributed::DistributedFailureCode FailureCode() noexcept {
  try {
    throw;
  } catch (const std::bad_alloc &) {
    return sam::distributed::DistributedFailureCode::kResource;
  } catch (const sam::local::ResourceLimit &) {
    return sam::distributed::DistributedFailureCode::kResource;
  } catch (const sam::local::NumericalFailure &) {
    return sam::distributed::DistributedFailureCode::kNonFinite;
  } catch (const sam::local::LocalInputError &) {
    return sam::distributed::DistributedFailureCode::kProtocolMismatch;
  } catch (...) {
    return sam::distributed::DistributedFailureCode::kBackend;
  }
}

template <typename Operation>
void RunAgreedRecoveryPhase(
    sam::distributed::CollectiveTransport &transport,
    const sam::distributed::RecoveryPlacementPlan &target,
    std::uint64_t phase, Operation &&operation, const char *message) {
  auto local = sam::distributed::NoDistributedFailure();
  try {
    operation();
  } catch (...) {
    local = sam::distributed::BuildDistributedFailure(
        FailureCode(), transport.logical_rank(), kCheckpointV2RecoveryEvent,
        phase);
  }
  if (!transport.Agree(RecoveryKey(transport, target, phase), local).ok()) {
    throw std::runtime_error(message);
  }
}

std::uint64_t DigestWord(const std::array<std::uint8_t, 32> &digest,
                         std::size_t word) noexcept {
  std::uint64_t value = 0;
  for (std::size_t byte = 0; byte < 8; ++byte) {
    value |= static_cast<std::uint64_t>(digest[word * 8 + byte])
             << (8U * byte);
  }
  return value;
}

std::vector<sam::Complex> SliceBlock(
    const std::vector<sam::Complex> &block,
    const sam::distributed::LogicalBlockRecord &metadata,
    const sam::distributed::RecoveryShardInput &shard) {
  const auto &shape = metadata.extents;
  if (shard.begin.size() != 3 || shard.extent.size() != 3) {
    throw sam::local::LocalInputError(
        "checkpoint-v2 target shard is not rank three");
  }
  for (std::size_t axis = 0; axis < 3; ++axis) {
    if (shard.extent[axis] == 0 || shard.begin[axis] > shape[axis] ||
        shard.extent[axis] > shape[axis] - shard.begin[axis]) {
      throw sam::local::LocalInputError(
          "checkpoint-v2 target shard is outside its block");
    }
  }
  std::vector<sam::Complex> result;
  result.reserve(shard.extent[0] * shard.extent[1] * shard.extent[2]);
  for (std::size_t left = 0; left < shard.extent[0]; ++left) {
    for (std::size_t physical = 0; physical < shard.extent[1]; ++physical) {
      for (std::size_t right = 0; right < shard.extent[2]; ++right) {
        const auto global_left = shard.begin[0] + left;
        const auto global_physical = shard.begin[1] + physical;
        const auto global_right = shard.begin[2] + right;
        const auto offset =
            (global_left * shape[1] + global_physical) * shape[2] +
            global_right;
        if (offset >= block.size()) {
          throw sam::local::LocalInputError(
              "checkpoint-v2 target shard offset is invalid");
        }
        result.push_back(block[offset]);
      }
    }
  }
  return result;
}

}  // namespace

namespace sam::distributed {

ToleranceWarningAnchor AdvanceToleranceWarningAnchors(
    const ToleranceWarningAnchor &current,
    const TruncationJournalRecord &evidence) {
  if (evidence.evidence_fingerprint == 0) {
    throw sam::local::LocalInputError(
        "checkpoint-v2 warning evidence fingerprint is zero");
  }
  if (!evidence.hit_rank_cap || evidence.tolerance_satisfied) return current;
  if (std::holds_alternative<ToleranceWarningAnchorRecord>(current)) {
    return current;
  }
  if (evidence.layer_ordinal == std::numeric_limits<std::size_t>::max()) {
    throw sam::local::LocalInputError(
        "checkpoint-v2 warning layer overflows");
  }
  return ToleranceWarningAnchorRecord{
      evidence.layer_ordinal, evidence.layer_ordinal + 1,
      evidence.evidence_fingerprint};
}

RecoveredDistributedCheckpointV2 RecoverDistributedCheckpointV2(
    const std::vector<std::uint8_t> &bytes,
    const RecoveryPlacementPlan &target,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  std::unique_ptr<DecodedCanonicalDistributedCheckpointV2> decoded;
  RunAgreedRecoveryPhase(
      transport, target, kV2RecoveryDecodePhase,
      [&] {
        if (!ledger ||
            transport.logical_size() != target.target_world_size() ||
            transport.logical_rank() >= target.target_world_size() ||
            target.target_process_group_id().empty()) {
          throw sam::local::LocalInputError(
              "checkpoint-v2 recovery runtime binding is invalid");
        }
        decoded = std::make_unique<DecodedCanonicalDistributedCheckpointV2>(
            DecodeCanonicalDistributedCheckpointV2(bytes));
        const auto &header = decoded->header;
        if (header.generation != target.expected_state_generation() ||
            header.partition_generation !=
                target.expected_partition_generation() ||
            header.provenance.partition_fingerprint !=
                target.expected_partition_fingerprint() ||
            header.identity.source_circuit_fingerprint !=
                target.expected_source_circuit_fingerprint()) {
          throw sam::local::LocalInputError(
              "checkpoint-v2 recovery identity is incompatible");
        }
      },
      "checkpoint-v2 decode or identity failed");

  FixedMetadataWords identity;
  std::optional<CollectiveOperationKey> identity_exchange_key;
  RunAgreedRecoveryPhase(
      transport, target, kV2RecoveryIdentityPreparationPhase,
      [&] {
        identity = {
            decoded->header.identity.circuit_fingerprint,
            decoded->header.generation,
            decoded->header.provenance.partition_fingerprint,
            decoded->header.partition_generation,
        };
        for (std::size_t word = 0; word < 4; ++word) {
          identity.push_back(
              DigestWord(decoded->header.checksums.header_sha256, word));
        }
        for (std::size_t word = 0; word < 4; ++word) {
          identity.push_back(
              DigestWord(decoded->header.checksums.payload_sha256, word));
        }
        identity_exchange_key = RecoveryKey(
            transport, target, kV2RecoveryIdentityExchangePhase);
      },
      "checkpoint-v2 recovery identity preparation failed");
  FixedMetadataWords gathered;
  RunAgreedRecoveryPhase(
      transport, target, kV2RecoveryIdentityCompletionPhase,
      [&] {
        gathered = transport.ExchangeFixedWords(
            *identity_exchange_key, identity, identity.size());
        if (gathered.size() != identity.size() * transport.logical_size()) {
          throw sam::local::LocalInputError(
              "checkpoint-v2 recovery identity exchange is invalid");
        }
        for (std::size_t rank = 0; rank < transport.logical_size(); ++rank) {
          if (!std::equal(identity.begin(), identity.end(),
                          gathered.begin() + static_cast<std::ptrdiff_t>(
                                                 rank * identity.size()))) {
            throw sam::local::LocalInputError(
                "checkpoint-v2 recovery bytes diverge across ranks");
          }
        }
      },
      "checkpoint-v2 recovery identity exchange failed");

  std::unique_ptr<DistributedBlockMps> state;
  RunAgreedRecoveryPhase(
      transport, target, kV2RecoveryStatePhase,
      [&] {
        std::vector<DistributedPartitionBlockInput> blocks;
        blocks.reserve(decoded->header.logical_blocks.size());
        for (const auto &block : decoded->header.logical_blocks) {
          blocks.push_back({block.block_id, block.physical_site_ids});
        }
        if (blocks.size() != target.expected_ordered_blocks().size()) {
          throw sam::local::LocalInputError(
              "checkpoint-v2 recovery partition block count changed");
        }
        for (std::size_t index = 0; index < blocks.size(); ++index) {
          if (blocks[index].block_id !=
                  target.expected_ordered_blocks()[index].block_id ||
              blocks[index].physical_site_ids !=
                  target.expected_ordered_blocks()[index].physical_site_ids) {
            throw sam::local::LocalInputError(
                "checkpoint-v2 recovery partition blocks changed");
          }
        }

        std::vector<std::vector<sam::Complex>> complete_blocks(
            decoded->header.logical_blocks.size());
        for (std::size_t chunk = 0;
             chunk < decoded->header.logical_chunks.size(); ++chunk) {
          const auto &record = decoded->header.logical_chunks[chunk];
          const auto found = std::find_if(
              decoded->header.logical_blocks.begin(),
              decoded->header.logical_blocks.end(),
              [&](const LogicalBlockRecord &block) {
                return block.block_id == record.block_id;
              });
          if (found == decoded->header.logical_blocks.end()) {
            throw sam::local::LocalInputError(
                "checkpoint-v2 recovery chunk block is unknown");
          }
          const auto ordinal = static_cast<std::size_t>(
              found - decoded->header.logical_blocks.begin());
          auto &destination = complete_blocks[ordinal];
          if (record.logical_begin != destination.size()) {
            throw sam::local::LocalInputError(
                "checkpoint-v2 recovery chunk order changed");
          }
          destination.insert(destination.end(),
                             decoded->logical_chunk_payloads[chunk].begin(),
                             decoded->logical_chunk_payloads[chunk].end());
        }

        std::vector<LogicalTensorShard> manifest;
        std::vector<LocalTensorShardInput> local_payloads;
        manifest.reserve(target.shards().size());
        for (const auto &shard : target.shards()) {
          const auto found = std::find_if(
              decoded->header.logical_blocks.begin(),
              decoded->header.logical_blocks.end(),
              [&](const LogicalBlockRecord &block) {
                return block.block_id == shard.block_id;
              });
          if (found == decoded->header.logical_blocks.end()) {
            throw sam::local::LocalInputError(
                "checkpoint-v2 target names an unknown block");
          }
          const auto ordinal = static_cast<std::size_t>(
              found - decoded->header.logical_blocks.begin());
          const auto shape = BuildTensorShape(
              {found->extents[0], found->extents[1], found->extents[2]},
              DistributedScalarType::kComplex128);
          const auto range = BuildTensorIndexRange(
              shape, shard.begin, shard.extent);
          auto payload = SliceBlock(complete_blocks[ordinal], *found, shard);
          const auto checksum = ComputeComplex128Checksum(payload);
          const auto logical = BuildLogicalTensorShard(
              {shard.runtime_shard_id, shard.block_id,
               decoded->header.generation, shape, range,
               target.target_process_group_id(), shard.owner_rank,
               checksum});
          manifest.push_back(logical);
          if (shard.owner_rank == transport.logical_rank()) {
            local_payloads.push_back(
                {shard.runtime_shard_id, std::move(payload)});
          }
        }

        std::vector<DistributedSchmidtBondInput> bonds;
        bonds.reserve(decoded->header.schmidt_bonds.size());
        for (std::size_t index = 0;
             index < decoded->header.schmidt_bonds.size(); ++index) {
          bonds.push_back({decoded->header.schmidt_bonds[index].left_block_id,
                           decoded->header.schmidt_bonds[index].right_block_id,
                           decoded->schmidt_bond_payloads[index]});
        }
        state = std::make_unique<DistributedBlockMps>(
            DistributedBlockMps::CreateFormal(
                {decoded->header.provenance.partition_fingerprint,
                 decoded->header.partition_generation,
                 decoded->header.identity.source_circuit_fingerprint,
                 std::move(blocks)},
                decoded->header.generation, transport.logical_rank(),
                transport.logical_size(), std::move(manifest),
                std::move(local_payloads), std::move(bonds), ledger));
      },
      "checkpoint-v2 target placement construction failed");

  return {std::move(*state), std::move(decoded->header)};
}

}  // namespace sam::distributed
