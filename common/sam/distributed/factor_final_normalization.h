#ifndef SAM_DISTRIBUTED_FACTOR_FINAL_NORMALIZATION_H_
#define SAM_DISTRIBUTED_FACTOR_FINAL_NORMALIZATION_H_
#include "distributed/factor_norm.h"
namespace sam::distributed {
class AppliedFactorNormalizationReceipt;
class FactorFinalNormalizationCandidate final {
 public:
  FactorFinalNormalizationCandidate(FactorFinalNormalizationCandidate&&) noexcept=default;
  FactorFinalNormalizationCandidate& operator=(FactorFinalNormalizationCandidate&&) noexcept=default;
  FactorFinalNormalizationCandidate(const FactorFinalNormalizationCandidate&)=delete;
  FactorFinalNormalizationCandidate& operator=(const FactorFinalNormalizationCandidate&)=delete;
  bool valid() const noexcept {return candidate_.valid() && norm_.valid();}
  double scale() const noexcept {return scale_;}
  std::size_t anchor_factor_id() const noexcept {return anchor_;}
  std::uint64_t fingerprint() const noexcept {return fingerprint_;}
 private:
  FactorFinalNormalizationCandidate(FactorSuccessorCandidate&&,VerifiedFactorNorm&&,
      double,std::size_t,std::uint64_t,std::uint64_t) noexcept;
  FactorSuccessorCandidate candidate_;
  VerifiedFactorNorm norm_;
  double scale_;
  std::size_t anchor_;
  std::uint64_t source_revision_,fingerprint_;
  friend FactorFinalNormalizationCandidate BuildFactorFinalNormalizationCandidate(
      FactorGenerationSnapshot&&,VerifiedFactorNorm&&,CollectiveTransport&,
      const std::shared_ptr<sam::local::MemoryLedger>&);
  friend AppliedFactorNormalizationReceipt CommitFactorFinalNormalization(
      DistributedFactorBlockMps*,FactorFinalNormalizationCandidate&&,CollectiveTransport&);
};
// Applied normalization authority only: not a completed-circuit or checkpoint
// receipt. It retains the actual private norm proof that authorized the scale.
class AppliedFactorNormalizationReceipt final {
 public:
  AppliedFactorNormalizationReceipt(AppliedFactorNormalizationReceipt&&) noexcept=default;
  AppliedFactorNormalizationReceipt& operator=(AppliedFactorNormalizationReceipt&&) noexcept=default;
  AppliedFactorNormalizationReceipt(const AppliedFactorNormalizationReceipt&)=delete;
  AppliedFactorNormalizationReceipt& operator=(const AppliedFactorNormalizationReceipt&)=delete;
  bool valid() const noexcept {return norm_.valid();}
  const VerifiedFactorNorm& source_norm() const noexcept {return norm_;}
  double scale() const noexcept {return scale_;}
  std::size_t anchor_factor_id() const noexcept {return anchor_;}
  std::uint64_t source_revision() const noexcept {return revision_;}
  std::uint64_t normalized_generation() const noexcept {return commit_.successor_generation;}
  std::uint64_t normalized_fingerprint() const noexcept {return commit_.successor_fingerprint;}
  std::uint64_t fingerprint() const noexcept {return fingerprint_;}
 private:
  AppliedFactorNormalizationReceipt(VerifiedFactorNorm&&,double,std::size_t,
      std::uint64_t,std::uint64_t,FactorCommitReceipt) noexcept;
  VerifiedFactorNorm norm_;
  double scale_;
  std::size_t anchor_;
  std::uint64_t revision_,fingerprint_;
  FactorCommitReceipt commit_;
  friend AppliedFactorNormalizationReceipt CommitFactorFinalNormalization(
      DistributedFactorBlockMps*,FactorFinalNormalizationCandidate&&,CollectiveTransport&);
};
// Every rank supplies the exact frozen source, its genuine norm proof and its
// original ledger. Ordinary preparation failures leave BOTH input rvalues
// untouched. Successful construction transfers their authority to the candidate.
// Only one actual leaf's owned Gamma pieces are copied; all owners/ranges/bit
// maps, Lambda, logical partition, pending gates and scientific progress survive.
FactorFinalNormalizationCandidate BuildFactorFinalNormalizationCandidate(
    FactorGenerationSnapshot&&,VerifiedFactorNorm&&,CollectiveTransport&,
    const std::shared_ptr<sam::local::MemoryLedger>&);
// Final collective acceptance precedes the no-throw commit; failures leave the
// original state and candidate unchanged for a retry. Advances state generation
// and representation revision by one, preserving logical partition generation.
AppliedFactorNormalizationReceipt CommitFactorFinalNormalization(
    DistributedFactorBlockMps*,FactorFinalNormalizationCandidate&&,CollectiveTransport&);
}
#endif
