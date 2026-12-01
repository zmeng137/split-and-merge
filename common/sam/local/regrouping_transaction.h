#ifndef SAM_LOCAL_REGROUPING_TRANSACTION_H_
#define SAM_LOCAL_REGROUPING_TRANSACTION_H_

#include "local/dense_block_state.h"
#include "local/exact_regrouping.h"
#include "local/regrouping_plan.h"
#include "local/truncation_ledger.h"
#include "local/truncation_policy.h"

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
  friend void CommitRegroupingTransaction(
      DenseBlockMps *, TruncationLedger *, RegroupingTransactionResult);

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

/// Atomically replaces state and appends all transaction records. Every
/// potentially throwing ledger validation/allocation happens before state is
/// moved; the final state move and ledger swap are noexcept.
void CommitRegroupingTransaction(DenseBlockMps *state,
                                 TruncationLedger *ledger,
                                 RegroupingTransactionResult result);

}  // namespace sam::local

#endif  // SAM_LOCAL_REGROUPING_TRANSACTION_H_
