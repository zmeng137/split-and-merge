#ifndef SAM_DISTRIBUTED_DISTRIBUTED_CHECKPOINT_V2_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_CHECKPOINT_V2_H_

#include "contracts/sam_types.h"
#include "distributed/canonical_distributed_checkpoint_v2.h"
#include "distributed/collective_transport.h"
#include "distributed/distributed_block_mps.h"
#include "distributed/distributed_checkpoint.h"
#include "local/memory_budget.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <vector>

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

namespace sam::distributed {

#if defined(SAM_CHECKPOINT_V2_TEST_HOOKS)
/// Resets the number of logical chunk records examined while planning writes.
void ResetCheckpointV2ChunkLookupWorkForTesting() noexcept;

/// Returns the logical chunk records examined while planning writes.
std::size_t CheckpointV2ChunkLookupWorkForTesting() noexcept;
#endif

/// Canonical bytes plus the exact semantic header committed by those bytes.
struct EncodedCanonicalDistributedCheckpointV2 final {
  CanonicalDistributedCheckpointV2Header header;
  std::vector<std::uint8_t> bytes;
};

/// Fully verified placement-independent logical checkpoint contents.
struct DecodedCanonicalDistributedCheckpointV2 final {
  CanonicalDistributedCheckpointV2Header header;
  std::vector<std::vector<sam::Complex>> logical_chunk_payloads;
  std::vector<std::vector<double>> schmidt_bond_payloads;
};

/// A verified v2 document materialized in a new target placement.
struct RecoveredDistributedCheckpointV2 final {
  DistributedBlockMps state;
  CanonicalDistributedCheckpointV2Header header;
};

/// Verified prefix/index authority without materializing tensor payloads.
struct InspectedDistributedCheckpointV2 final {
  CanonicalDistributedCheckpointV2Header header;
  std::uint64_t total_bytes;
  std::uint64_t payload_bytes;
};

/// Bounded checkpoint encoder authority. A missing ledger preserves the
/// compatibility one-slot path used by low-level codec tests.
struct DistributedCheckpointV2StreamingAuthority final {
  std::shared_ptr<sam::local::MemoryLedger> ledger;
  std::size_t encode_tile_bytes = 0;
  std::size_t encode_slot_count = 1;
  std::size_t encode_workers = 0;
};

/// Layer metadata supplied by the runner; tensor/bond records are derived
/// exclusively from the bound committed snapshot.
struct DistributedCheckpointV2PublicationInput final {
  CircuitLayerIdentityRecord identity;
  std::vector<TruncationJournalRecord> truncation_journal;
  ExecutionProvenanceRecord provenance;
  NormEvidence norm_evidence;
  NormalizationRecord normalization;
  ToleranceWarningAnchor warning_anchor;
  std::uint64_t native_offset_max;
  std::size_t readback_tile_bytes;
  DistributedCheckpointV2StreamingAuthority streaming;
};

struct VerifiedDistributedCheckpointV2Receipt final {
  bool valid;
  std::uint64_t generation;
  std::uint64_t request_identity;
  std::uint64_t total_bytes;
  CheckpointChecksumRecord checksums;
};

/// Encodes a self-contained SAMDPC2 document. Input offsets/checksums are
/// ignored and recomputed from the supplied canonical payload vectors.
EncodedCanonicalDistributedCheckpointV2
EncodeCanonicalDistributedCheckpointV2(
    CanonicalDistributedCheckpointV2Header header,
    const std::vector<std::vector<sam::Complex>> &logical_chunk_payloads,
    const std::vector<std::vector<double>> &schmidt_bond_payloads);

/// Verifies both SHA-256 domains, semantic identities, and all payload records.
DecodedCanonicalDistributedCheckpointV2
DecodeCanonicalDistributedCheckpointV2(
    const std::vector<std::uint8_t> &bytes);

/// Reconstructs only the shards owned by the target logical rank. Source-rank
/// provenance never participates in ownership decisions.
RecoveredDistributedCheckpointV2 RecoverDistributedCheckpointV2(
    const std::vector<std::uint8_t> &bytes,
    const RecoveryPlacementPlan &target,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger);

/// Atomically publishes one committed snapshot without requiring fresh norm.
VerifiedDistributedCheckpointV2Receipt PublishDistributedCheckpointV2(
    const CommittedGenerationSnapshot &snapshot,
    DistributedCheckpointV2PublicationInput input,
    CollectiveTransport &transport, DistributedCheckpointIo &io,
    sam::benchmark::PerformanceProfileRecorder *performance_profile =
        nullptr);

/// Logical successful payload reads, excluding metadata and MPI traffic.
struct CheckpointRecoveryReadStatistics final {
  std::uint64_t source_payload_bytes = 0;
  std::uint64_t verifier_read_bytes = 0;
  std::uint64_t owned_chunk_read_bytes = 0;
  std::uint64_t owned_payload_bytes = 0;
  std::uint64_t payload_read_calls = 0;
  std::uint64_t payload_io_nanoseconds = 0;
  std::uint64_t checksum_nanoseconds = 0;
  std::uint64_t decode_nanoseconds = 0;
  std::uint64_t collective_nanoseconds = 0;
  std::size_t checksum_threads = 0;
  const char *sha256_backend = "portable";
  const char *integrity_strategy = "legacy-whole-sha-once";
  std::array<std::uint8_t,32> integrity_index_sha256{};
  std::array<std::uint8_t,32> indexed_document_sha256{};
};

/// Streaming product recovery; only target-rank shards are retained in memory.
/// Legacy whole-payload SHA is evaluated once by rank zero. Peer ranks read
/// intersecting chunks concurrently and then match SHA256 digests from that
/// verified stream. In-memory shards remain provisional until full agreement.
/// An optional once-verified integrity index replaces the root full scan with
/// parallel per-record SHA checks against authenticated digest pages. Invalid
/// explicit indexes fail closed. No formal state returns before source/index
/// identity, read success and complete target coverage agree across ranks.
/// An expected bundle file SHA, when supplied, is checked in that same stream
/// (prefix, encoded index, payload, trailer), without a second payload read.
RecoveredDistributedCheckpointV2 RecoverDistributedCheckpointV2(
    DistributedCheckpointIo &io, const RecoveryPlacementPlan &target,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile =
        nullptr, CheckpointRecoveryReadStatistics *statistics = nullptr,
    const std::optional<std::array<std::uint8_t, 32>>& expected_file_sha256 =
        std::nullopt,
    const std::optional<std::filesystem::path>& integrity_index = std::nullopt);

/// Once-only migration of an immutable legacy checkpoint to a paged integrity
/// sidecar. Verifies existing FNV and whole SHA while generating per-record SHA.
/// The original MPS is never changed; the sidecar is published without replace
/// only after source verification and ClosePublishedReadback succeed. Complete
/// records share one coalesced read and bounded checksum workers. Pass a worker
/// count from an admitted runtime allocation; the default is one worker.
void BuildCheckpointChunkIntegrityIndex(
    DistributedCheckpointIo &io, const std::filesystem::path &path,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    std::size_t io_tile_bytes, std::size_t maximum_index_bytes,
    sam::benchmark::PerformanceProfileRecorder *profile = nullptr,
    CheckpointRecoveryReadStatistics *statistics = nullptr,
    std::size_t checksum_workers = 1);

/// Reads and collectively agrees on the published v2 semantic index only.
/// maximum_index_bytes is the encoded-byte ceiling; derive it from an explicit
/// metadata budget using CheckpointV2MaximumIndexBytesForMetadataBudget.
/// The ledger additionally admits encoded+decoded+validation peak workspace.
/// Tensor payload verification remains the responsibility of streaming
/// `RecoverDistributedCheckpointV2` immediately after placement planning.
InspectedDistributedCheckpointV2 InspectPublishedDistributedCheckpointV2(
    DistributedCheckpointIo &io, CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    std::size_t maximum_index_bytes);

/// Single-process planning inspection of a published immutable semantic index.
/// Verifies index digest and structure, not payload bytes. Streaming recovery
/// must still verify payloads before constructing any formal state.
InspectedDistributedCheckpointV2 InspectPublishedDistributedCheckpointV2(
    DistributedCheckpointIo &io, std::size_t maximum_index_bytes);
/// Verifies one already-published checkpoint with bounded payload reads.
///
/// This local verifier checks the semantic index, both SHA-256 domains,
/// every record checksum, and finite payload values without materializing
/// tensor or Schmidt payloads.  It is intended for single-process packaging
/// and other post-MPI consumers of an immutable published file.
InspectedDistributedCheckpointV2 VerifyPublishedDistributedCheckpointV2(
    DistributedCheckpointIo &io, std::size_t io_tile_bytes,
    std::size_t maximum_index_bytes);

/// Preserves the first tolerance-with-cap miss represented by journal evidence.
/// Later misses never move the rollback anchor.
ToleranceWarningAnchor AdvanceToleranceWarningAnchors(
    const ToleranceWarningAnchor &current,
    const TruncationJournalRecord &evidence);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_CHECKPOINT_V2_H_
