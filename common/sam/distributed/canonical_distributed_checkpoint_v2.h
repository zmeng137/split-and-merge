#ifndef SAM_DISTRIBUTED_CANONICAL_DISTRIBUTED_CHECKPOINT_V2_H_
#define SAM_DISTRIBUTED_CANONICAL_DISTRIBUTED_CHECKPOINT_V2_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <variant>
#include <vector>

namespace sam::distributed {

inline constexpr std::array<std::uint8_t, 8>
    kSamDistributedCheckpointV2Magic{'S', 'A', 'M', 'D', 'P', 'C', '2', 0};
inline constexpr std::uint32_t kSamDistributedCheckpointV2Version = 2;
inline constexpr std::uint64_t kSamDistributedCheckpointV2ChunkElements =
    4096;
inline constexpr std::size_t kRegroupTruncationOccurrenceBase =
    std::numeric_limits<std::size_t>::max() / 2;

inline constexpr bool IsRegroupTruncationOccurrence(
    const std::size_t occurrence_ordinal) noexcept {
  return occurrence_ordinal >= kRegroupTruncationOccurrenceBase;
}

inline constexpr std::size_t MakeRegroupTruncationOccurrenceOrdinal(
    const std::size_t regroup_bond_ordinal) noexcept {
  return kRegroupTruncationOccurrenceBase + regroup_bond_ordinal;
}

/// The current generation has no formal norm observation.
struct NotEvaluatedForGeneration final {
  std::uint64_t generation;
};

/// A formal distributed contraction verified this generation.
struct VerifiedNormEvidence final {
  std::uint64_t generation;
  std::uint64_t snapshot_fingerprint;
  std::uint64_t arithmetic_fingerprint;
  double norm2;
  double imaginary_residual;
};

/// The normalized norm is derived from a verified source norm and transaction.
struct DerivedNormalizedEvidence final {
  std::uint64_t source_generation;
  std::uint64_t normalized_generation;
  double measured_pre_normalization_norm2;
  double scale;
  std::size_t anchor_block_id;
  std::uint64_t normalization_fingerprint;
};

using NormEvidence =
    std::variant<NotEvaluatedForGeneration, VerifiedNormEvidence,
                 DerivedNormalizedEvidence>;

/// Stable circuit and completed-layer identity.
struct CircuitLayerIdentityRecord final {
  std::uint64_t circuit_fingerprint;
  std::string source_circuit_fingerprint;
  std::size_t completed_layer_count;
  std::uint64_t final_layer_fingerprint;
  std::uint64_t runner_configuration_fingerprint;
};

/// One canonical block independent of source or target shard ownership.
struct LogicalBlockRecord final {
  std::size_t block_id;
  std::vector<std::size_t> physical_site_ids;
  std::array<std::size_t, 3> extents;
};

/// One placement-independent logical payload interval.
struct LogicalChunkRecord final {
  std::size_t block_id;
  std::uint64_t logical_begin;
  std::uint64_t logical_count;
  std::uint64_t payload_offset;
  std::uint64_t payload_bytes;
  std::uint64_t payload_checksum;
};

/// One canonical Schmidt bond record.
struct SchmidtBondRecord final {
  std::size_t left_block_id;
  std::size_t right_block_id;
  std::size_t bond_dimension;
  std::size_t spectrum_count;
  std::uint64_t payload_offset;
  std::uint64_t spectrum_checksum;
};

/// One scientific truncation decision in canonical occurrence order.
struct TruncationJournalRecord final {
  std::size_t layer_ordinal;
  std::size_t occurrence_ordinal;
  std::size_t full_rank;
  std::size_t retained_rank;
  double relative_discarded_weight;
  bool tolerance_satisfied;
  bool hit_rank_cap;
  std::uint64_t evidence_fingerprint;
};

/// Placement and runtime provenance; it does not change scientific identity.
struct ExecutionProvenanceRecord final {
  std::uint64_t layer_plan_fingerprint;
  std::uint64_t capability_snapshot_fingerprint;
  std::uint64_t partition_fingerprint;
  std::uint64_t runtime_fingerprint;
  std::size_t writer_world_size;
};

/// Explicit proof that this generation has not been normalized.
struct NotNormalizedForGeneration final {
  std::uint64_t generation;
};

/// Explicit normalization transaction record.
struct AppliedNormalizationRecord final {
  std::uint64_t source_generation;
  std::uint64_t normalized_generation;
  double measured_pre_normalization_norm2;
  double scale;
  std::size_t anchor_block_id;
  std::uint64_t normalization_fingerprint;
};

using NormalizationRecord =
    std::variant<NotNormalizedForGeneration, AppliedNormalizationRecord>;

/// No tolerance-with-cap warning has been observed in the durable prefix.
struct NoToleranceWarningAnchor final {};

/// The first cap miss and the only scientifically valid rollback layer.
struct ToleranceWarningAnchorRecord final {
  std::size_t rollback_layer_ordinal;
  std::size_t first_warning_layer_ordinal;
  std::uint64_t first_warning_evidence_fingerprint;
};

using ToleranceWarningAnchor =
    std::variant<NoToleranceWarningAnchor, ToleranceWarningAnchorRecord>;

/// Canonical header and payload digests. Encoding is defined in Task 5.5.
struct CheckpointChecksumRecord final {
  std::array<std::uint8_t, 32> header_sha256;
  std::array<std::uint8_t, 32> payload_sha256;
};

/// Versioned semantic header. This type performs no byte I/O.
struct CanonicalDistributedCheckpointV2Header final {
  std::uint32_t version;
  CircuitLayerIdentityRecord identity;
  std::uint64_t generation;
  std::uint64_t partition_generation;
  std::vector<LogicalBlockRecord> logical_blocks;
  std::vector<LogicalChunkRecord> logical_chunks;
  std::vector<SchmidtBondRecord> schmidt_bonds;
  std::vector<TruncationJournalRecord> truncation_journal;
  ExecutionProvenanceRecord provenance;
  NormEvidence norm_evidence;
  NormalizationRecord normalization;
  ToleranceWarningAnchor warning_anchor;
  CheckpointChecksumRecord checksums;
};

/// Explicit compatibility budget; production callers may use their admitted
/// workspace instead. This is a memory policy, not a format/file-size limit.
inline constexpr std::size_t kCheckpointV2DefaultMetadataBudgetBytes =
    std::size_t{2} * 1024 * 1024 * 1024;
/// Includes encoded bytes, decoded records and semantic-validation workspace.
/// Fixed header overhead is charged separately; arithmetic fails closed.
std::size_t CheckpointV2MetadataWorkspaceBytes(std::size_t index_bytes);
std::size_t CheckpointV2MaximumIndexBytesForMetadataBudget(
    std::size_t metadata_budget_bytes) noexcept;

/// Returns the generation to which the tagged norm evidence belongs.
std::uint64_t NormEvidenceGeneration(const NormEvidence &evidence) noexcept;

/// Validates semantic invariants without encoding or reading bytes.
void ValidateCanonicalDistributedCheckpointV2Header(
    const CanonicalDistributedCheckpointV2Header &header);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_CANONICAL_DISTRIBUTED_CHECKPOINT_V2_H_
