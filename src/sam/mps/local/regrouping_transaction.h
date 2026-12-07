#ifndef SAM_LOCAL_REGROUPING_TRANSACTION_H_
#define SAM_LOCAL_REGROUPING_TRANSACTION_H_

#include "mps/local/dense_block_state.h"
#include "mps/local/exact_regrouping.h"
#include "mps/local/regrouping_plan.h"
#include "mps/local/truncation_ledger.h"
#include "mps/local/truncation_policy.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace sam::local {

struct RegroupingEventMetadata {
  std::size_t transaction_id;
  std::size_t cycle_index;
  std::size_t layer_index;
  char pattern;
};

/// Structured precision warning for a committed best-effort Dmax result.
struct TruncationWarning {
  std::size_t transaction_id;
  std::size_t event_index;
  std::size_t layer_index;
  std::size_t input_block_id;
  std::vector<std::size_t> cut_sites;
  double relative_discarded_weight;
  std::size_t dmax;
  double trunc_tol;
};

/// Move-only, fully validated state and its one-record-per-SVD diagnostics.
class RegroupingTransactionResult {
 public:
  RegroupingTransactionResult(RegroupingTransactionResult &&) noexcept =
      default;
  RegroupingTransactionResult &operator=(
      RegroupingTransactionResult &&) noexcept = default;
  RegroupingTransactionResult(const RegroupingTransactionResult &) = delete;
  RegroupingTransactionResult &operator=(
      const RegroupingTransactionResult &) = delete;

  DenseBlockMps TakeState();
  const std::vector<SvdErrorRecord> &records() const;
  const std::vector<TruncationWarning> &warnings() const;

 private:
  friend RegroupingTransactionResult RegroupTruncated(
      const DenseBlockMps &, const RegroupingPlan &,
      const ExactPlannerContext &, const TruncationConfig &,
      const RegroupingEventMetadata &, ExactFactorizationBackend &,
      const std::shared_ptr<MemoryLedger> &, TruncationLedger *);

  RegroupingTransactionResult(
      DenseBlockMps state, std::size_t transaction_id,
      std::vector<SvdErrorRecord> records,
      std::vector<TruncationWarning> warnings);

  std::optional<DenseBlockMps> state_;
  std::size_t transaction_id_;
  std::vector<SvdErrorRecord> records_;
  std::vector<TruncationWarning> warnings_;
};

/// Builds and validates a separate truncated target MPS. If supplied,
/// diagnostic_ledger receives aborted/failed attempts only; it is never used
/// for successful scientific records before commit.
RegroupingTransactionResult RegroupTruncated(
    const DenseBlockMps &source, const RegroupingPlan &plan,
    const ExactPlannerContext &planner_context,
    const TruncationConfig &truncation,
    const RegroupingEventMetadata &metadata,
    ExactFactorizationBackend &backend,
    const std::shared_ptr<MemoryLedger> &output_ledger,
    TruncationLedger *diagnostic_ledger = nullptr);

}  // namespace sam::local

#endif  // SAM_LOCAL_REGROUPING_TRANSACTION_H_
