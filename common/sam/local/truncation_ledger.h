#ifndef SAM_LOCAL_TRUNCATION_LEDGER_H_
#define SAM_LOCAL_TRUNCATION_LEDGER_H_

#include "local/exact_factorization.h"
#include "local/canonical_gauge_certificate.h"
#include "local/truncated_factorization.h"
#include "local/truncation_policy.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sam::local {

class LayerExecutionTransaction;
class TransactionSvdObserver;
class PublicationPreparation;
class CheckpointCodec;
class CheckpointPublishView;
class VerifiedCheckpointPublication;
struct FixedPartitionCheckpointOptions;
VerifiedCheckpointPublication PublishFixedPartitionCheckpoint(
    const CheckpointPublishView &, const FixedPartitionCheckpointOptions &);
void CommitVerifiedPublication(
    LayerExecutionTransaction *, VerifiedCheckpointPublication &&) noexcept;

#if (defined(SAM_FIXED_PARTITION_TRUNCATION_LEDGER_TEST_HOOKS) && (SAM_FIXED_PARTITION_TRUNCATION_LEDGER_TEST_HOOKS == 1))
namespace detail {
class TruncationLedgerTestPeer;
}  // namespace detail
#endif

#if (defined(SAM_FIXED_PARTITION_TRANSACTION_TEST_HOOKS) && (SAM_FIXED_PARTITION_TRANSACTION_TEST_HOOKS == 1))
namespace detail {
class LayerExecutionTransactionTestPeer;
}  // namespace detail
#endif

#if (defined(SAM_FIXED_PARTITION_CHECKPOINT_TEST_HOOKS) && (SAM_FIXED_PARTITION_CHECKPOINT_TEST_HOOKS == 1))
namespace detail {
class FixedPartitionCheckpointTestPeer;
}  // namespace detail
#endif

/// Classifies whether an SVD record belongs to regrouping or a gate attempt.
enum class SvdEventKind { kRegroupSplit, kCrossBlockGate };

/// Tracks an observed attempt before return and after private completion.
enum class SvdAttemptPhase { kBeforeSvd, kSvdReturned, kCompleted };

/// States the scale and certification interpretation of a cross-block update.
enum class CrossBlockEvolutionMode {
  kExactPreserveScale,
  kFormalTruncated,
  kDiagnosticGaugeDependentTruncation,
};

/// Separates publishable exact/certified output from diagnostic-only output.
enum class ScientificPublicationClass {
  kExactPublishable,
  kCertifiedTruncatedPublishable,
  kDiagnosticOnly,
};

/// Outer QR/LQ quality metrics preserved when the backend SVD fails.
struct OuterQrLqMetrics {
  double left_qr_reconstruction_residual;
  double right_lq_reconstruction_residual;
  double left_qr_orthogonality_residual;
  double right_lq_orthogonality_residual;
};

/// Full-rank planned-SVD metrics, materialized only after backend return.
struct PlannedSvdMetrics {
  double reconstruction_residual;
  double left_orthogonality_residual;
  double right_orthogonality_residual;
};

/// Scientific interpretation of one cross-block factorization attempt.
struct CrossBlockSvdSemantics {
  CrossBlockEvolutionMode evolution_mode;
  SingularValueScalePolicy scale_policy;
  ResidualTolerancePolicy residual_policy;
  ScientificPublicationClass publication_class;
  bool canonical_truncation_certified;
  std::optional<double> left_effective_support_floor;
  std::optional<double> right_effective_support_floor;
  std::optional<double> minimum_inverted_positive_schmidt;
  std::optional<double> left_weighted_support_projection_residual;
  std::optional<double> right_weighted_support_projection_residual;
};

/// Stable placement and semantic context for one cross-block SVD attempt.
struct CrossBlockSvdContext {
  std::size_t transaction_id;
  std::size_t event_index;
  std::size_t cycle_index;
  std::size_t layer_index;
  char pattern;
  std::size_t gate_ordinal;
  sam::OrderedEdge ordered_sites;
  std::size_t left_block_id;
  std::size_t right_block_id;
  std::size_t old_bond_dimension;
  CrossBlockSvdSemantics semantics;
};

/// Metadata captured before a real backend SVD call is activated.
struct SvdAttemptMetadata {
  CrossBlockSvdContext context;
  TruncationConfig config;
  double input_norm;
  OuterQrLqMetrics outer_qr_lq_metrics;
};

/// Physical and circuit position of exactly one attempted SVD.
struct SvdEventContext {
  std::size_t transaction_id;
  std::size_t event_index;
  std::size_t cycle_index;
  std::size_t layer_index;
  char pattern;
  std::size_t regroup_operation_index;
  std::vector<std::size_t> input_block_ids;
  std::vector<std::size_t> output_block_ids;
  std::vector<std::size_t> cut_sites;
};

/// Immutable terminal ledger classification for one observed SVD attempt.
enum class SvdRecordStatus {
  kCompleted,
  kAbortedTransaction,
  kSvdFailed,
  kPostSvdProcessingFailed,
};

/// Immutable event-level diagnostics. Metrics exist only for a completed SVD.
class SvdErrorRecord {
 public:
  SvdErrorRecord(const SvdErrorRecord &) = default;
  SvdErrorRecord &operator=(const SvdErrorRecord &) = default;
  SvdErrorRecord(SvdErrorRecord &&) noexcept = default;
  SvdErrorRecord &operator=(SvdErrorRecord &&) noexcept = default;
  const SvdEventContext &context() const;
  ExactFactorizationMethod method() const;
  std::size_t rows() const;
  std::size_t columns() const;
  const TruncationConfig &config() const;
  double input_norm() const;
  bool has_metrics() const;
  const TruncationDecision &decision() const;
  double reconstruction_residual() const;
  double left_orthogonality_residual() const;
  double right_orthogonality_residual() const;
  SvdEventKind event_kind() const;
  const std::optional<std::size_t> &full_rank() const;
  const std::optional<OuterQrLqMetrics> &outer_qr_lq_metrics() const;
  const std::optional<PlannedSvdMetrics> &planned_svd_metrics() const;
  const std::optional<CrossBlockSvdContext> &cross_block_context() const;
  SvdRecordStatus status() const;
  const std::string &failure_message() const;

 private:
  friend class CheckpointCodec;
#if (defined(SAM_FIXED_PARTITION_CHECKPOINT_TEST_HOOKS) && (SAM_FIXED_PARTITION_CHECKPOINT_TEST_HOOKS == 1))
  friend class detail::FixedPartitionCheckpointTestPeer;
#endif
  friend SvdErrorRecord MakeCompletedSvdRecord(
      const SvdEventContext &, ExactFactorizationMethod, std::size_t,
      std::size_t, const TruncationConfig &, double,
      const TruncationDecision &, double, double, double);
  friend SvdErrorRecord MakeFailedSvdRecord(
      const SvdEventContext &, ExactFactorizationMethod, std::size_t,
      std::size_t, const TruncationConfig &, std::string);
  friend class LayerExecutionTransaction;
#if (defined(SAM_FIXED_PARTITION_TRUNCATION_LEDGER_TEST_HOOKS) && (SAM_FIXED_PARTITION_TRUNCATION_LEDGER_TEST_HOOKS == 1))
  friend class detail::TruncationLedgerTestPeer;
#endif
  friend class TruncationLedger;

  static SvdErrorRecord MakeCompletedCrossBlockRecord(
      const SvdAttemptMetadata &, ExactFactorizationMethod, std::size_t,
      std::size_t, std::size_t, const TruncationDecision &,
      const PlannedSvdMetrics &);

  SvdErrorRecord(
      SvdEventContext context, SvdEventKind event_kind,
      ExactFactorizationMethod method, std::size_t rows, std::size_t columns,
      TruncationConfig config, double input_norm,
      std::optional<TruncationDecision> decision,
      std::optional<std::size_t> full_rank,
      std::optional<OuterQrLqMetrics> outer_qr_lq_metrics,
      std::optional<PlannedSvdMetrics> planned_svd_metrics,
      std::optional<CrossBlockSvdContext> cross_block_context,
      double reconstruction_residual, double left_orthogonality_residual,
      double right_orthogonality_residual, SvdRecordStatus status,
      std::string failure_message);

  SvdErrorRecord WithStatus(SvdRecordStatus status) const;

  SvdEventContext context_;
  ExactFactorizationMethod method_;
  std::size_t rows_;
  std::size_t columns_;
  TruncationConfig config_;
  double input_norm_;
  std::optional<TruncationDecision> decision_;
  double reconstruction_residual_;
  double left_orthogonality_residual_;
  double right_orthogonality_residual_;
  SvdEventKind event_kind_;
  std::optional<std::size_t> full_rank_;
  std::optional<OuterQrLqMetrics> outer_qr_lq_metrics_;
  std::optional<PlannedSvdMetrics> planned_svd_metrics_;
  std::optional<CrossBlockSvdContext> cross_block_context_;
  SvdRecordStatus status_;
  std::string failure_message_;
};

SvdErrorRecord MakeCompletedSvdRecord(
    const SvdEventContext &context, ExactFactorizationMethod method,
    std::size_t rows, std::size_t columns, const TruncationConfig &config,
    double input_norm, const TruncationDecision &decision,
    double reconstruction_residual, double left_orthogonality_residual,
    double right_orthogonality_residual);

SvdErrorRecord MakeFailedSvdRecord(
    const SvdEventContext &context, ExactFactorizationMethod method,
    std::size_t rows, std::size_t columns, const TruncationConfig &config,
    std::string failure_message);

/// A derived view over committed event records for one circuit layer.
class LayerTruncationSummary {
 public:
  std::size_t svd_count() const;
  double sum_relative_discarded_weight() const;
  double max_relative_discarded_weight() const;
  double estimated_truncation_fidelity() const;

 private:
  friend class TruncationLedger;
  LayerTruncationSummary(std::size_t svd_count, double sum_error,
                         double max_error, double estimated_fidelity);

  std::size_t svd_count_;
  double sum_error_;
  double max_error_;
  double estimated_fidelity_;
};

class TruncationLedger;
class RetiredCommittedRecords;
class LedgerCommitControl;

/// Fallibly materialized storage for one future observed SVD failure.
struct SvdAttemptRecordShell {
  SvdAttemptRecordShell();
  SvdAttemptRecordShell(SvdAttemptRecordShell &&) noexcept = default;
  SvdAttemptRecordShell &operator=(SvdAttemptRecordShell &&) noexcept = default;
  SvdAttemptRecordShell(const SvdAttemptRecordShell &) = delete;
  SvdAttemptRecordShell &operator=(const SvdAttemptRecordShell &) = delete;

  std::string failure_message;
  SvdEventContext legacy_context;
  std::optional<SvdErrorRecord> observed_failure_record;
};

/// Ledger-owned lifetime anchor for superseded public committed-record views.
class RetiredCommittedRecords {
 private:
  friend class PreparedLedgerCommit;
  friend class TruncationLedger;
  explicit RetiredCommittedRecords(
      std::shared_ptr<std::vector<SvdErrorRecord>> records) noexcept
      : records_(std::move(records)) {}

  std::shared_ptr<std::vector<SvdErrorRecord>> records_;
  std::unique_ptr<RetiredCommittedRecords> next_;
};

/// Private lifetime state shared by a ledger and its prepared commit token.
class LedgerCommitControl {
 private:
  friend class PreparedLedgerCommit;
  friend class TruncationLedger;

  LedgerCommitControl() = default;
  std::shared_ptr<std::vector<SvdErrorRecord>> committed_records_ =
      std::make_shared<std::vector<SvdErrorRecord>>();
  std::unique_ptr<RetiredCommittedRecords> retired_committed_records_;
  bool prepared_commit_outstanding_ = false;
};

/// Fully validated next ledger state. Commit is an allocation-free swap.
class PreparedLedgerCommit {
 public:
  ~PreparedLedgerCommit() noexcept;
  PreparedLedgerCommit(PreparedLedgerCommit &&) noexcept;
  PreparedLedgerCommit &operator=(PreparedLedgerCommit &&) noexcept;
  PreparedLedgerCommit(const PreparedLedgerCommit &) = delete;
  PreparedLedgerCommit &operator=(const PreparedLedgerCommit &) = delete;

  void Commit() && noexcept;

 private:
  friend class TruncationLedger;
  friend class PublicationPreparation;
  friend VerifiedCheckpointPublication PublishFixedPartitionCheckpoint(
      const CheckpointPublishView &, const FixedPartitionCheckpointOptions &);
  PreparedLedgerCommit(
      std::shared_ptr<LedgerCommitControl> control,
      std::shared_ptr<std::vector<SvdErrorRecord>> next_records,
      std::unique_ptr<RetiredCommittedRecords> retired_records) noexcept;
  void ReleaseLease() noexcept;

  std::shared_ptr<LedgerCommitControl> control_;
  std::shared_ptr<std::vector<SvdErrorRecord>> next_records_;
  std::unique_ptr<RetiredCommittedRecords> retired_records_;
  bool holds_lease_ = false;
};

/// Move-only capacity reserved before a layer enters its incomplete state.
class PreparedDiagnosticSlots {
 public:
  PreparedDiagnosticSlots(PreparedDiagnosticSlots &&) noexcept = default;
  PreparedDiagnosticSlots &operator=(PreparedDiagnosticSlots &&) = delete;
  PreparedDiagnosticSlots(const PreparedDiagnosticSlots &) = delete;
  PreparedDiagnosticSlots &operator=(const PreparedDiagnosticSlots &) =
      delete;

 private:
  friend class LayerExecutionTransaction;
  friend class TruncationLedger;
  friend void CommitVerifiedPublication(
      LayerExecutionTransaction *, VerifiedCheckpointPublication &&) noexcept;
#if (defined(SAM_FIXED_PARTITION_TRANSACTION_TEST_HOOKS) && (SAM_FIXED_PARTITION_TRANSACTION_TEST_HOOKS == 1))
  friend class detail::LayerExecutionTransactionTestPeer;
#endif
#if (defined(SAM_FIXED_PARTITION_CHECKPOINT_TEST_HOOKS) && (SAM_FIXED_PARTITION_CHECKPOINT_TEST_HOOKS == 1))
  friend class detail::FixedPartitionCheckpointTestPeer;
#endif

  PreparedDiagnosticSlots(std::size_t transaction_id,
                          std::vector<SvdAttemptRecordShell> slots,
                          std::vector<SvdErrorRecord> pending_records);

  std::size_t transaction_id_;
  std::vector<SvdAttemptRecordShell> slots_;
  std::vector<SvdErrorRecord> pending_records_;
  std::size_t next_slot_;
};

/// Append-only committed scientific records plus isolated attempt diagnostics.
class TruncationLedger {
 public:
  TruncationLedger() = default;
  TruncationLedger(const TruncationLedger &) = delete;
  TruncationLedger &operator=(const TruncationLedger &) = delete;
  TruncationLedger(TruncationLedger &&) = delete;
  TruncationLedger &operator=(TruncationLedger &&) = delete;

  const std::vector<SvdErrorRecord> &committed_records() const;
  const std::vector<SvdErrorRecord> &diagnostic_records() const;
  PreparedLedgerCommit PrepareCommit(
      std::size_t transaction_id,
      const std::vector<SvdErrorRecord> &records);
  void RecordAbortedTransaction(std::size_t transaction_id,
                                const std::vector<SvdErrorRecord> &records);
  void RecordFailedAttempt(const SvdErrorRecord &record);
  LayerTruncationSummary SummarizeLayer(
      std::size_t cycle_index, std::size_t layer_index) const;

 private:
  friend class PreparedLedgerCommit;
  friend class LayerExecutionTransaction;
  friend class TransactionSvdObserver;
#if (defined(SAM_FIXED_PARTITION_TRUNCATION_LEDGER_TEST_HOOKS) && (SAM_FIXED_PARTITION_TRUNCATION_LEDGER_TEST_HOOKS == 1))
  friend class detail::TruncationLedgerTestPeer;
#endif
#if (defined(SAM_FIXED_PARTITION_TRANSACTION_TEST_HOOKS) && (SAM_FIXED_PARTITION_TRANSACTION_TEST_HOOKS == 1))
  friend class detail::LayerExecutionTransactionTestPeer;
#endif

  std::shared_ptr<LedgerCommitControl> commit_control_{
      new LedgerCommitControl};
  std::vector<SvdErrorRecord> diagnostic_records_;
  std::size_t next_transaction_id_ = 0;
  std::size_t outstanding_diagnostic_slots_ = 0;
  bool diagnostic_finalization_fault_ = false;

  std::shared_ptr<const std::vector<SvdErrorRecord>>
  CommittedRecordsForPublication() const noexcept;

#if (defined(SAM_FIXED_PARTITION_TRANSACTION_TEST_HOOKS) && (SAM_FIXED_PARTITION_TRANSACTION_TEST_HOOKS == 1))
  std::size_t prepare_commit_count_ = 0;
#endif

  /** @brief Reserves transaction-owned diagnostic capacity before BeginLayer.
   * @warning Only LayerExecutionTransaction may acquire this capability.
   */
  PreparedDiagnosticSlots PrepareDiagnosticSlots(
      std::size_t max_svd_attempts);
  void RollbackPreparedDiagnosticSlots(
      PreparedDiagnosticSlots &&) noexcept;
  void ReleasePreparedDiagnosticSlots(
      PreparedDiagnosticSlots &&) noexcept;
  /** @brief Moves pending completed records into reserved diagnostics on abort.
   * @return False if internal capacity or event-order invariants are broken.
   */
  bool FinalizeAbortedTransaction(
      PreparedDiagnosticSlots *, const char *, std::size_t) noexcept;
  static void ValidateObservedMetadata(const SvdAttemptMetadata &);
  static bool IsValidPostSvdSemanticsUpdate(
      const CrossBlockSvdSemantics &fixed,
      const CrossBlockSvdSemantics &available) noexcept;
  static void PrepareObservedFailure(
      SvdAttemptRecordShell *, const SvdAttemptMetadata &,
      ExactFactorizationMethod, std::size_t rows, std::size_t columns);
  static void MarkObservedSvdReturned(SvdAttemptRecordShell *,
                                     std::size_t full_rank) noexcept;
  static void UpdateObservedPlannedMetrics(
      SvdAttemptRecordShell *, const PlannedSvdMetrics &) noexcept;
  static void UpdateObservedRetention(SvdAttemptRecordShell *,
                                      const TruncationDecision &);
  static bool UpdateObservedPostSvdSemantics(
      SvdAttemptRecordShell *, const CrossBlockSvdSemantics &) noexcept;
  bool FinalizeObservedFailure(SvdAttemptRecordShell &&,
                               SvdRecordStatus) noexcept;
#if (defined(SAM_FIXED_PARTITION_TRANSACTION_TEST_HOOKS) && (SAM_FIXED_PARTITION_TRANSACTION_TEST_HOOKS == 1))
  static void SetTestAllocationFailureAfterShells(
      std::optional<std::size_t>) noexcept;
  static std::optional<std::size_t> test_allocation_failure_after_shells_;
#endif
};

}  // namespace sam::local

#endif  // SAM_LOCAL_TRUNCATION_LEDGER_H_
