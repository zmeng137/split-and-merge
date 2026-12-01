#ifndef SAM_DISTRIBUTED_DISTRIBUTED_FINAL_NORMALIZATION_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_FINAL_NORMALIZATION_H_

#include "distributed/canonical_distributed_checkpoint_v2.h"
#include "distributed/distributed_layer_wave_transaction.h"
#include "distributed/distributed_norm.h"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

namespace sam::distributed {

/// Final-only normalization policy. Verification performs a second norm.
struct DistributedFinalNormalizationOptions final {
  DistributedNormOptions norm_options;
  bool verify_after_commit;
};

/// Move-only normalized successor held behind the snapshot's original lease.
class FinalNormalizationCandidate final {
 public:
  FinalNormalizationCandidate(FinalNormalizationCandidate &&) noexcept =
      default;
  FinalNormalizationCandidate &operator=(FinalNormalizationCandidate &&)
      noexcept = default;
  FinalNormalizationCandidate(const FinalNormalizationCandidate &) = delete;
  FinalNormalizationCandidate &operator=(const FinalNormalizationCandidate &) =
      delete;

  std::uint64_t source_generation() const noexcept;
  std::uint64_t normalized_generation() const noexcept;
  double measured_pre_normalization_norm2() const noexcept;
  double scale() const noexcept;
  std::size_t anchor_block_id() const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  static FinalNormalizationCandidate Build(
      CommittedGenerationSnapshot &&snapshot, VerifiedDistributedNorm &&norm,
      CollectiveTransport &transport,
      const std::shared_ptr<sam::local::MemoryLedger> &ledger);
  FinalNormalizationCandidate(
      DistributedLayerWaveTransaction transaction,
      std::uint64_t source_generation, std::uint64_t normalized_generation,
      double measured_pre_normalization_norm2, double scale,
      std::size_t anchor_block_id, std::uint64_t fingerprint) noexcept;
  friend FinalNormalizationCandidate BuildFinalNormalizationCandidate(
      CommittedGenerationSnapshot &&, VerifiedDistributedNorm &&,
      CollectiveTransport &,
      const std::shared_ptr<sam::local::MemoryLedger> &);
  friend AppliedNormalizationRecord CommitFinalNormalization(
      DistributedBlockMps *, FinalNormalizationCandidate &&,
      CollectiveTransport &);

  DistributedLayerWaveTransaction transaction_;
  std::uint64_t source_generation_;
  std::uint64_t normalized_generation_;
  double measured_pre_normalization_norm2_;
  double scale_;
  std::size_t anchor_block_id_;
  std::uint64_t fingerprint_;
};

/// Final normalization result ready for the SAMDPC2 header.
struct DistributedFinalNormalizationResult final {
  AppliedNormalizationRecord normalization;
  NormEvidence norm_evidence;
};

/// Builds a successor while consuming the exact committed-snapshot lease.
FinalNormalizationCandidate BuildFinalNormalizationCandidate(
    CommittedGenerationSnapshot &&snapshot, VerifiedDistributedNorm &&norm,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger);

/// Performs one final agreement and atomically commits the normalized state.
AppliedNormalizationRecord CommitFinalNormalization(
    DistributedBlockMps *state, FinalNormalizationCandidate &&candidate,
    CollectiveTransport &transport);

/// Computes one norm, normalizes one anchor, and optionally verifies by norm.
DistributedFinalNormalizationResult NormalizeFinalDistributedMps(
    DistributedBlockMps *state,
    const DistributedFinalNormalizationOptions &options,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile =
        nullptr);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_FINAL_NORMALIZATION_H_
