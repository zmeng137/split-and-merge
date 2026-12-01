#ifndef SAM_DISTRIBUTED_REGROUP_FIXED_TRANSCRIPT_VECTOR_TRANSFER_H_
#define SAM_DISTRIBUTED_REGROUP_FIXED_TRANSCRIPT_VECTOR_TRANSFER_H_

#include "distributed/collective_transcript.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sam::distributed {

/// Rank-identical identity plus one rank-local borrowed source binding.
///
/// The source and destination must be distinct members of a group with at
/// least two ranks. Every field except `source_values` is rank-identical.
/// `source_values` is non-null only on the source rank and is borrowed for the
/// synchronous call. The input vector is never modified.
struct RegroupFixedTranscriptVectorTransferRequest final {
  std::uint64_t schedule_fingerprint;
  std::uint64_t event_id;
  std::uint64_t state_generation;
  std::uint64_t base_phase_ordinal;
  std::size_t source_logical_rank;
  std::size_t destination_logical_rank;
  const std::vector<sam::Complex> *source_values;
  std::size_t element_count;
  std::size_t maximum_frame_elements;
};

/// Transactional result for one prepared non-local vector transfer.
///
/// A successful destination rank owns exactly `element_count` values. Every
/// other rank returns an empty vector. Failure releases the tentative
/// destination vector. A valid request reserves `base_phase_ordinal` and
/// `base_phase_ordinal + 1`; `next_phase_ordinal` is the checked next unused
/// phase.
struct RegroupFixedTranscriptVectorTransferResult final {
  std::vector<sam::Complex> destination_values;
  DistributedFailureRecord agreed_status;
  FixedTranscriptBatchStatistics statistics;
  std::uint64_t next_phase_ordinal;
};

/// Moves one contiguous vector through the prepared fixed-transcript protocol.
///
/// All candidate storage, provider state and O(P) workspace are constructed
/// before readiness. The provider is allocation-free and idempotent after
/// readiness. The function never calls legacy `CollectiveTransport::Exchange`
/// and never falls back when the prepared capability is unavailable.
RegroupFixedTranscriptVectorTransferResult
RunRegroupFixedTranscriptVectorTransfer(
    CollectiveTransport &transport,
    const RegroupFixedTranscriptVectorTransferRequest &request);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_REGROUP_FIXED_TRANSCRIPT_VECTOR_TRANSFER_H_
