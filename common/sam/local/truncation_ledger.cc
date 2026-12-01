#include "local/truncation_ledger.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace sam::local {
namespace {

constexpr std::size_t kReservedFailureMessageBytes = 512;

void ValidateKnownMethod(const ExactFactorizationMethod method) {
  switch (method) {
    case ExactFactorizationMethod::kDirectSvd:
    case ExactFactorizationMethod::kQrCoreSvd:
    case ExactFactorizationMethod::kLqCoreSvd:
      return;
  }
  throw InternalFault("unknown SVD factorization method");
}

void ValidateKnownEventKind(const SvdEventKind event_kind) {
  switch (event_kind) {
    case SvdEventKind::kRegroupSplit:
    case SvdEventKind::kCrossBlockGate:
      return;
  }
  throw InternalFault("unknown SVD event kind");
}

void ValidateKnownRecordStatus(const SvdRecordStatus status) {
  switch (status) {
    case SvdRecordStatus::kCompleted:
    case SvdRecordStatus::kAbortedTransaction:
    case SvdRecordStatus::kSvdFailed:
    case SvdRecordStatus::kPostSvdProcessingFailed:
      return;
  }
  throw InternalFault("unknown SVD record status");
}

void ValidateKnownCrossBlockEvolutionMode(
    const CrossBlockEvolutionMode evolution_mode) {
  switch (evolution_mode) {
    case CrossBlockEvolutionMode::kExactPreserveScale:
    case CrossBlockEvolutionMode::kFormalTruncated:
    case CrossBlockEvolutionMode::kDiagnosticGaugeDependentTruncation:
      return;
  }
  throw InternalFault("unknown cross-block evolution mode");
}

void ValidateKnownScalePolicy(const SingularValueScalePolicy scale_policy) {
  switch (scale_policy) {
    case SingularValueScalePolicy::kNormalizeRetainedSpectrum:
    case SingularValueScalePolicy::kPreserveBackendScale:
      return;
  }
  throw InternalFault("unknown singular-value scale policy");
}

void ValidateKnownPublicationClass(
    const ScientificPublicationClass publication_class) {
  switch (publication_class) {
    case ScientificPublicationClass::kExactPublishable:
    case ScientificPublicationClass::kCertifiedTruncatedPublishable:
    case ScientificPublicationClass::kDiagnosticOnly:
      return;
  }
  throw InternalFault("unknown scientific publication class");
}

void ValidateContext(const SvdEventContext &context) {
  if (context.pattern < 'A' || context.pattern > 'D') {
    throw LocalInputError("SVD event pattern must be A, B, C, or D");
  }
  if (context.input_block_ids.empty() || context.output_block_ids.empty() ||
      context.cut_sites.empty()) {
    throw LocalInputError("SVD event context is incomplete");
  }
}

void ValidateShapeAndConfig(const ExactFactorizationMethod method,
                            const std::size_t rows,
                            const std::size_t columns,
                            const TruncationConfig &config) {
  ValidateKnownMethod(method);
  if (rows == 0 || columns == 0) {
    throw LocalInputError("SVD event matrix dimensions must be positive");
  }
  if (config.dmax == 0 || !std::isfinite(config.trunc_tol) ||
      config.trunc_tol < 0.0 || config.trunc_tol >= 1.0) {
    throw LocalInputError("SVD event truncation config is invalid");
  }
}

void ValidateFiniteNonnegative(const double value, const char *field) {
  if (!std::isfinite(value) || value < 0.0) {
    throw NumericalFailure(std::string("SVD event has invalid ") + field);
  }
}

void ValidateOuterQrLqMetrics(const OuterQrLqMetrics &metrics) {
  ValidateFiniteNonnegative(metrics.left_qr_reconstruction_residual,
                            "left QR reconstruction residual");
  ValidateFiniteNonnegative(metrics.right_lq_reconstruction_residual,
                            "right LQ reconstruction residual");
  ValidateFiniteNonnegative(metrics.left_qr_orthogonality_residual,
                            "left QR orthogonality residual");
  ValidateFiniteNonnegative(metrics.right_lq_orthogonality_residual,
                            "right LQ orthogonality residual");
}

void ValidatePlannedSvdMetrics(const PlannedSvdMetrics &metrics) {
  ValidateFiniteNonnegative(metrics.reconstruction_residual,
                            "planned reconstruction residual");
  ValidateFiniteNonnegative(metrics.left_orthogonality_residual,
                            "planned left orthogonality residual");
  ValidateFiniteNonnegative(metrics.right_orthogonality_residual,
                            "planned right orthogonality residual");
}

void ValidateOptionalMetric(const std::optional<double> &metric,
                            const char *field) {
  if (metric.has_value()) {
    ValidateFiniteNonnegative(*metric, field);
  }
}

bool IsFiniteNonnegativeOptional(
    const std::optional<double> &value) noexcept {
  return !value.has_value() ||
         (std::isfinite(*value) && *value >= 0.0);
}

bool SameResidualPolicy(const ResidualTolerancePolicy &left,
                        const ResidualTolerancePolicy &right) noexcept {
  return left.reconstruction_tolerance == right.reconstruction_tolerance &&
         left.orthogonality_tolerance == right.orthogonality_tolerance &&
         left.support_projection_tolerance ==
             right.support_projection_tolerance &&
         left.denominator_floor == right.denominator_floor;
}

bool FixedOptionalMatches(const std::optional<double> &fixed,
                          const std::optional<double> &available) noexcept {
  return !fixed.has_value() || fixed == available;
}

void ValidateCrossBlockSemantics(const CrossBlockSvdSemantics &semantics) {
  ValidateKnownCrossBlockEvolutionMode(semantics.evolution_mode);
  ValidateKnownScalePolicy(semantics.scale_policy);
  ValidateKnownPublicationClass(semantics.publication_class);
  ValidateFiniteNonnegative(
      semantics.residual_policy.reconstruction_tolerance,
      "reconstruction tolerance");
  ValidateFiniteNonnegative(semantics.residual_policy.orthogonality_tolerance,
                            "orthogonality tolerance");
  ValidateFiniteNonnegative(
      semantics.residual_policy.support_projection_tolerance,
      "support-projection tolerance");
  if (!std::isfinite(semantics.residual_policy.denominator_floor) ||
      semantics.residual_policy.denominator_floor <= 0.0) {
    throw NumericalFailure("SVD event has invalid residual denominator floor");
  }
  ValidateOptionalMetric(semantics.left_effective_support_floor,
                         "left effective support floor");
  ValidateOptionalMetric(semantics.right_effective_support_floor,
                         "right effective support floor");
  ValidateOptionalMetric(semantics.minimum_inverted_positive_schmidt,
                         "minimum inverted positive Schmidt value");
  ValidateOptionalMetric(semantics.left_weighted_support_projection_residual,
                         "left weighted support-projection residual");
  ValidateOptionalMetric(semantics.right_weighted_support_projection_residual,
                         "right weighted support-projection residual");
}

void ValidateCrossBlockMetadata(const SvdAttemptMetadata &metadata) {
  if (metadata.context.pattern < 'A' || metadata.context.pattern > 'D') {
    throw LocalInputError("cross-block SVD pattern must be A, B, C, or D");
  }
  if (metadata.context.ordered_sites.first == metadata.context.ordered_sites.second ||
      metadata.context.left_block_id == metadata.context.right_block_id ||
      metadata.context.old_bond_dimension == 0) {
    throw LocalInputError("cross-block SVD context is incomplete");
  }
  ValidateCrossBlockSemantics(metadata.context.semantics);
  ValidateShapeAndConfig(ExactFactorizationMethod::kDirectSvd, 1, 1,
                         metadata.config);
  if (!std::isfinite(metadata.input_norm) || metadata.input_norm <= 0.0) {
    throw NumericalFailure(
        "cross-block SVD input norm must be positive and finite");
  }
  ValidateOuterQrLqMetrics(metadata.outer_qr_lq_metrics);
}

void ValidateCompletedBatch(const std::size_t transaction_id,
                            const std::vector<SvdErrorRecord> &records) {
  if (records.empty()) {
    throw InternalFault("SVD transaction cannot commit an empty record batch");
  }
  for (std::size_t index = 0; index < records.size(); ++index) {
    const SvdErrorRecord &record = records[index];
    if (record.context().transaction_id != transaction_id ||
        record.context().event_index != index) {
      throw InternalFault(
          "SVD transaction record indexes are missing or duplicated");
    }
    if (record.status() != SvdRecordStatus::kCompleted ||
        !record.has_metrics()) {
      throw InternalFault(
          "only completed SVD records can enter the committed ledger");
    }
  }
}

bool HasTransaction(const std::vector<SvdErrorRecord> &records,
                    const std::size_t transaction_id) {
  return std::any_of(records.begin(), records.end(),
                     [transaction_id](const SvdErrorRecord &record) {
                       return record.context().transaction_id ==
                              transaction_id;
                     });
}

}  // namespace

void TruncationLedger::ValidateObservedMetadata(
    const SvdAttemptMetadata &metadata) {
  ValidateCrossBlockMetadata(metadata);
}

bool TruncationLedger::IsValidPostSvdSemanticsUpdate(
    const CrossBlockSvdSemantics &fixed,
    const CrossBlockSvdSemantics &available) noexcept {
  if (fixed.evolution_mode != available.evolution_mode ||
      fixed.scale_policy != available.scale_policy ||
      fixed.publication_class != available.publication_class ||
      fixed.canonical_truncation_certified !=
          available.canonical_truncation_certified ||
      !SameResidualPolicy(fixed.residual_policy, available.residual_policy) ||
      !FixedOptionalMatches(fixed.left_effective_support_floor,
                            available.left_effective_support_floor) ||
      !FixedOptionalMatches(fixed.right_effective_support_floor,
                            available.right_effective_support_floor)) {
    return false;
  }
  return IsFiniteNonnegativeOptional(
             available.left_effective_support_floor) &&
         IsFiniteNonnegativeOptional(
             available.right_effective_support_floor) &&
         IsFiniteNonnegativeOptional(
             available.minimum_inverted_positive_schmidt) &&
         IsFiniteNonnegativeOptional(
             available.left_weighted_support_projection_residual) &&
         IsFiniteNonnegativeOptional(
             available.right_weighted_support_projection_residual);
}

void TruncationLedger::PrepareObservedFailure(
    SvdAttemptRecordShell *shell, const SvdAttemptMetadata &metadata,
    const ExactFactorizationMethod method, const std::size_t rows,
    const std::size_t columns) {
  if (shell == nullptr || shell->observed_failure_record.has_value()) {
    throw InternalFault("observed SVD failure shell is unavailable");
  }
  ValidateCrossBlockMetadata(metadata);
  ValidateShapeAndConfig(method, rows, columns, metadata.config);
  if (shell->failure_message.empty() || shell->failure_message.size() > 512 ||
      shell->legacy_context.input_block_ids.capacity() < 1 ||
      shell->legacy_context.output_block_ids.capacity() < 2 ||
      shell->legacy_context.cut_sites.capacity() < 2) {
    throw InternalFault("observed SVD failure shell was not fully prepared");
  }

  SvdEventContext &legacy = shell->legacy_context;
  legacy.transaction_id = metadata.context.transaction_id;
  legacy.event_index = metadata.context.event_index;
  legacy.cycle_index = metadata.context.cycle_index;
  legacy.layer_index = metadata.context.layer_index;
  legacy.pattern = metadata.context.pattern;
  legacy.regroup_operation_index = metadata.context.gate_ordinal;
  legacy.input_block_ids.push_back(metadata.context.left_block_id);
  legacy.output_block_ids.push_back(metadata.context.left_block_id);
  legacy.output_block_ids.push_back(metadata.context.right_block_id);
  legacy.cut_sites.push_back(metadata.context.ordered_sites.first);
  legacy.cut_sites.push_back(metadata.context.ordered_sites.second);

  SvdErrorRecord prepared(
      std::move(legacy), SvdEventKind::kCrossBlockGate, method, rows, columns,
      metadata.config, metadata.input_norm, std::nullopt, std::nullopt,
      metadata.outer_qr_lq_metrics, std::nullopt, metadata.context, 0.0, 0.0,
      0.0, SvdRecordStatus::kSvdFailed,
      std::move(shell->failure_message));
  shell->observed_failure_record.emplace(std::move(prepared));
}

void TruncationLedger::MarkObservedSvdReturned(
    SvdAttemptRecordShell *shell, const std::size_t full_rank) noexcept {
  if (shell == nullptr || !shell->observed_failure_record.has_value()) {
    return;
  }
  shell->observed_failure_record->full_rank_ = full_rank;
}

void TruncationLedger::UpdateObservedPlannedMetrics(
    SvdAttemptRecordShell *shell,
    const PlannedSvdMetrics &metrics) noexcept {
  if (shell == nullptr || !shell->observed_failure_record.has_value()) {
    return;
  }
  SvdErrorRecord &record = *shell->observed_failure_record;
  record.planned_svd_metrics_ = metrics;
  record.reconstruction_residual_ = metrics.reconstruction_residual;
  record.left_orthogonality_residual_ = metrics.left_orthogonality_residual;
  record.right_orthogonality_residual_ = metrics.right_orthogonality_residual;
}

void TruncationLedger::UpdateObservedRetention(
    SvdAttemptRecordShell *shell, const TruncationDecision &decision) {
  if (shell == nullptr || !shell->observed_failure_record.has_value()) {
    throw InternalFault("observed SVD failure record is unavailable");
  }
  shell->observed_failure_record->decision_ = decision;
}

bool TruncationLedger::UpdateObservedPostSvdSemantics(
    SvdAttemptRecordShell *shell,
    const CrossBlockSvdSemantics &available) noexcept {
  if (shell == nullptr || !shell->observed_failure_record.has_value() ||
      !shell->observed_failure_record->cross_block_context_.has_value()) {
    return false;
  }
  CrossBlockSvdSemantics &fixed =
      shell->observed_failure_record->cross_block_context_->semantics;
  if (!IsValidPostSvdSemanticsUpdate(fixed, available)) {
    return false;
  }
  fixed.left_effective_support_floor = available.left_effective_support_floor;
  fixed.right_effective_support_floor =
      available.right_effective_support_floor;
  fixed.minimum_inverted_positive_schmidt =
      available.minimum_inverted_positive_schmidt;
  fixed.left_weighted_support_projection_residual =
      available.left_weighted_support_projection_residual;
  fixed.right_weighted_support_projection_residual =
      available.right_weighted_support_projection_residual;
  return true;
}

bool TruncationLedger::FinalizeObservedFailure(
    SvdAttemptRecordShell &&shell,
    const SvdRecordStatus status) noexcept {
  if (outstanding_diagnostic_slots_ == 0) {
    diagnostic_finalization_fault_ = true;
    return false;
  }
  if (!shell.observed_failure_record.has_value() ||
      (status != SvdRecordStatus::kSvdFailed &&
       status != SvdRecordStatus::kPostSvdProcessingFailed) ||
      diagnostic_records_.size() >= diagnostic_records_.capacity()) {
    diagnostic_finalization_fault_ = true;
    --outstanding_diagnostic_slots_;
    return false;
  }
  shell.observed_failure_record->status_ = status;
  try {
    diagnostic_records_.push_back(
        std::move(*shell.observed_failure_record));
  } catch (...) {
    diagnostic_finalization_fault_ = true;
    --outstanding_diagnostic_slots_;
    return false;
  }
  --outstanding_diagnostic_slots_;
  shell.observed_failure_record.reset();
  return true;
}

#if (defined(SAM_FIXED_PARTITION_TRANSACTION_TEST_HOOKS) && (SAM_FIXED_PARTITION_TRANSACTION_TEST_HOOKS == 1))
std::optional<std::size_t>
    TruncationLedger::test_allocation_failure_after_shells_ = std::nullopt;
#endif

SvdErrorRecord::SvdErrorRecord(
    SvdEventContext context, const SvdEventKind event_kind,
    const ExactFactorizationMethod method, const std::size_t rows,
    const std::size_t columns, const TruncationConfig config,
    const double input_norm, std::optional<TruncationDecision> decision,
    std::optional<std::size_t> full_rank,
    std::optional<OuterQrLqMetrics> outer_qr_lq_metrics,
    std::optional<PlannedSvdMetrics> planned_svd_metrics,
    std::optional<CrossBlockSvdContext> cross_block_context,
    const double reconstruction_residual,
    const double left_orthogonality_residual,
    const double right_orthogonality_residual, const SvdRecordStatus status,
    std::string failure_message)
    : context_(std::move(context)),
      method_(method),
      rows_(rows),
      columns_(columns),
      config_(config),
      input_norm_(input_norm),
      decision_(std::move(decision)),
      reconstruction_residual_(reconstruction_residual),
      left_orthogonality_residual_(left_orthogonality_residual),
      right_orthogonality_residual_(right_orthogonality_residual),
      event_kind_(event_kind),
      full_rank_(full_rank),
      outer_qr_lq_metrics_(std::move(outer_qr_lq_metrics)),
      planned_svd_metrics_(std::move(planned_svd_metrics)),
      cross_block_context_(std::move(cross_block_context)),
      status_(status),
      failure_message_(std::move(failure_message)) {
  ValidateKnownEventKind(event_kind_);
  ValidateKnownRecordStatus(status_);
}

const SvdEventContext &SvdErrorRecord::context() const { return context_; }

ExactFactorizationMethod SvdErrorRecord::method() const { return method_; }

std::size_t SvdErrorRecord::rows() const { return rows_; }

std::size_t SvdErrorRecord::columns() const { return columns_; }

const TruncationConfig &SvdErrorRecord::config() const { return config_; }

double SvdErrorRecord::input_norm() const { return input_norm_; }

bool SvdErrorRecord::has_metrics() const { return decision_.has_value(); }

const TruncationDecision &SvdErrorRecord::decision() const {
  if (!decision_.has_value()) {
    throw InternalFault("failed SVD record has no truncation metrics");
  }
  return *decision_;
}

double SvdErrorRecord::reconstruction_residual() const {
  return reconstruction_residual_;
}

double SvdErrorRecord::left_orthogonality_residual() const {
  return left_orthogonality_residual_;
}

double SvdErrorRecord::right_orthogonality_residual() const {
  return right_orthogonality_residual_;
}

SvdEventKind SvdErrorRecord::event_kind() const { return event_kind_; }

const std::optional<std::size_t> &SvdErrorRecord::full_rank() const {
  return full_rank_;
}

const std::optional<OuterQrLqMetrics> &
SvdErrorRecord::outer_qr_lq_metrics() const {
  return outer_qr_lq_metrics_;
}

const std::optional<PlannedSvdMetrics> &
SvdErrorRecord::planned_svd_metrics() const {
  return planned_svd_metrics_;
}

const std::optional<CrossBlockSvdContext> &
SvdErrorRecord::cross_block_context() const {
  return cross_block_context_;
}

SvdRecordStatus SvdErrorRecord::status() const { return status_; }

const std::string &SvdErrorRecord::failure_message() const {
  return failure_message_;
}

SvdErrorRecord SvdErrorRecord::WithStatus(
    const SvdRecordStatus status) const {
  return SvdErrorRecord(
      context_, event_kind_, method_, rows_, columns_, config_, input_norm_,
      decision_, full_rank_, outer_qr_lq_metrics_, planned_svd_metrics_,
      cross_block_context_, reconstruction_residual_,
      left_orthogonality_residual_, right_orthogonality_residual_, status,
      failure_message_);
}

SvdErrorRecord MakeCompletedSvdRecord(
    const SvdEventContext &context, const ExactFactorizationMethod method,
    const std::size_t rows, const std::size_t columns,
    const TruncationConfig &config, const double input_norm,
    const TruncationDecision &decision,
    const double reconstruction_residual,
    const double left_orthogonality_residual,
    const double right_orthogonality_residual) {
  ValidateContext(context);
  ValidateShapeAndConfig(method, rows, columns, config);
  if (!std::isfinite(input_norm) || input_norm <= 0.0) {
    throw NumericalFailure("SVD event input norm must be positive and finite");
  }
  ValidateFiniteNonnegative(reconstruction_residual,
                            "reconstruction residual");
  ValidateFiniteNonnegative(left_orthogonality_residual,
                            "left orthogonality residual");
  ValidateFiniteNonnegative(right_orthogonality_residual,
                            "right orthogonality residual");
  if (decision.full_rank() != std::min(rows, columns) ||
      decision.retained_rank() > config.dmax) {
    throw InternalFault("SVD event decision does not match matrix or dmax");
  }
  const bool tolerance_satisfied =
      config.fixed_rank || decision.relative_discarded_weight() <= config.trunc_tol;
  if (decision.tolerance_satisfied() != tolerance_satisfied) {
    throw InternalFault("SVD event decision tolerance flag is inconsistent");
  }
  return SvdErrorRecord(
      context, SvdEventKind::kRegroupSplit, method, rows, columns, config,
      input_norm, decision, std::nullopt, std::nullopt, std::nullopt,
      std::nullopt, reconstruction_residual, left_orthogonality_residual,
      right_orthogonality_residual, SvdRecordStatus::kCompleted, "");
}

SvdErrorRecord SvdErrorRecord::MakeCompletedCrossBlockRecord(
    const SvdAttemptMetadata &metadata, const ExactFactorizationMethod method,
    const std::size_t rows, const std::size_t columns,
    const std::size_t full_rank, const TruncationDecision &decision,
    const PlannedSvdMetrics &planned_svd_metrics) {
  ValidateCrossBlockMetadata(metadata);
  ValidateShapeAndConfig(method, rows, columns, metadata.config);
  ValidatePlannedSvdMetrics(planned_svd_metrics);
  if (full_rank == 0 || full_rank != std::min(rows, columns) ||
      decision.full_rank() != full_rank ||
      decision.retained_rank() > metadata.config.dmax) {
    throw InternalFault(
        "cross-block SVD decision does not match matrix rank or dmax");
  }
  const bool tolerance_satisfied =
      metadata.config.fixed_rank || decision.relative_discarded_weight() <= metadata.config.trunc_tol;
  if (decision.tolerance_satisfied() != tolerance_satisfied) {
    throw InternalFault(
        "cross-block SVD decision tolerance flag is inconsistent");
  }
  SvdEventContext legacy_context{
      metadata.context.transaction_id,
      metadata.context.event_index,
      metadata.context.cycle_index,
      metadata.context.layer_index,
      metadata.context.pattern,
      metadata.context.gate_ordinal,
      {metadata.context.left_block_id},
      {metadata.context.left_block_id, metadata.context.right_block_id},
      {metadata.context.ordered_sites.first, metadata.context.ordered_sites.second}};
  return SvdErrorRecord(
      std::move(legacy_context), SvdEventKind::kCrossBlockGate, method, rows,
      columns, metadata.config, metadata.input_norm, decision, full_rank,
      metadata.outer_qr_lq_metrics, planned_svd_metrics, metadata.context,
      planned_svd_metrics.reconstruction_residual,
      planned_svd_metrics.left_orthogonality_residual,
      planned_svd_metrics.right_orthogonality_residual,
      SvdRecordStatus::kCompleted, "");
}

SvdErrorRecord MakeFailedSvdRecord(
    const SvdEventContext &context, const ExactFactorizationMethod method,
    const std::size_t rows, const std::size_t columns,
    const TruncationConfig &config, std::string failure_message) {
  ValidateContext(context);
  ValidateShapeAndConfig(method, rows, columns, config);
  if (failure_message.empty()) {
    throw LocalInputError("failed SVD record requires a diagnostic message");
  }
  return SvdErrorRecord(
      context, SvdEventKind::kRegroupSplit, method, rows, columns, config,
      0.0, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
      std::nullopt, 0.0, 0.0, 0.0, SvdRecordStatus::kSvdFailed,
      std::move(failure_message));
}

LayerTruncationSummary::LayerTruncationSummary(
    const std::size_t svd_count, const double sum_error,
    const double max_error, const double estimated_fidelity)
    : svd_count_(svd_count),
      sum_error_(sum_error),
      max_error_(max_error),
      estimated_fidelity_(estimated_fidelity) {}

std::size_t LayerTruncationSummary::svd_count() const { return svd_count_; }

double LayerTruncationSummary::sum_relative_discarded_weight() const {
  return sum_error_;
}

double LayerTruncationSummary::max_relative_discarded_weight() const {
  return max_error_;
}

double LayerTruncationSummary::estimated_truncation_fidelity() const {
  return estimated_fidelity_;
}

PreparedLedgerCommit::PreparedLedgerCommit(
    std::shared_ptr<LedgerCommitControl> control,
    std::shared_ptr<std::vector<SvdErrorRecord>> next_records,
    std::unique_ptr<RetiredCommittedRecords> retired_records) noexcept
    : control_(std::move(control)),
      next_records_(std::move(next_records)),
      retired_records_(std::move(retired_records)),
      holds_lease_(true) {}

PreparedLedgerCommit::~PreparedLedgerCommit() noexcept { ReleaseLease(); }

PreparedLedgerCommit::PreparedLedgerCommit(
    PreparedLedgerCommit &&other) noexcept
    : control_(std::move(other.control_)),
      next_records_(std::move(other.next_records_)),
      retired_records_(std::move(other.retired_records_)),
      holds_lease_(other.holds_lease_) {
  other.holds_lease_ = false;
}

PreparedLedgerCommit &PreparedLedgerCommit::operator=(
    PreparedLedgerCommit &&other) noexcept {
  if (this == &other) {
    return *this;
  }
  ReleaseLease();
  control_ = std::move(other.control_);
  next_records_ = std::move(other.next_records_);
  retired_records_ = std::move(other.retired_records_);
  holds_lease_ = other.holds_lease_;
  other.holds_lease_ = false;
  return *this;
}

void PreparedLedgerCommit::ReleaseLease() noexcept {
  if (!holds_lease_) {
    return;
  }
  control_->prepared_commit_outstanding_ = false;
  holds_lease_ = false;
}

void PreparedLedgerCommit::Commit() && noexcept {
  if (!holds_lease_) {
    return;
  }
  retired_records_->next_ =
      std::move(control_->retired_committed_records_);
  control_->retired_committed_records_ = std::move(retired_records_);
  control_->committed_records_.swap(next_records_);
  ReleaseLease();
}

SvdAttemptRecordShell::SvdAttemptRecordShell() : legacy_context{} {
  failure_message = "observed SVD attempt failed";
  failure_message.reserve(kReservedFailureMessageBytes);
  legacy_context.input_block_ids.reserve(1);
  legacy_context.output_block_ids.reserve(2);
  legacy_context.cut_sites.reserve(2);
}

PreparedDiagnosticSlots::PreparedDiagnosticSlots(
    const std::size_t transaction_id, std::vector<SvdAttemptRecordShell> slots,
    std::vector<SvdErrorRecord> pending_records)
    : transaction_id_(transaction_id),
      slots_(std::move(slots)),
      pending_records_(std::move(pending_records)),
      next_slot_(0) {}

const std::vector<SvdErrorRecord> &TruncationLedger::committed_records() const {
  return *commit_control_->committed_records_;
}

std::shared_ptr<const std::vector<SvdErrorRecord>>
TruncationLedger::CommittedRecordsForPublication() const noexcept {
  return commit_control_->committed_records_;
}

const std::vector<SvdErrorRecord> &TruncationLedger::diagnostic_records() const {
  return diagnostic_records_;
}

PreparedDiagnosticSlots TruncationLedger::PrepareDiagnosticSlots(
    const std::size_t max_svd_attempts) {
  std::vector<SvdAttemptRecordShell> slots;
  std::vector<SvdErrorRecord> pending_records;
  if (max_svd_attempts > slots.max_size() ||
      max_svd_attempts > pending_records.max_size()) {
    throw ResourceLimit("SVD diagnostic slot capacity is not representable");
  }
  const std::size_t reserved_message_bytes =
      CheckedMultiply({max_svd_attempts, kReservedFailureMessageBytes});
  const std::size_t diagnostic_capacity =
      CheckedAdd({diagnostic_records_.size(), outstanding_diagnostic_slots_,
                  max_svd_attempts});
  if (diagnostic_capacity > diagnostic_records_.max_size()) {
    throw ResourceLimit("SVD diagnostic record capacity is not representable");
  }
  static_cast<void>(reserved_message_bytes);

  if (next_transaction_id_ == std::numeric_limits<std::size_t>::max()) {
    throw ResourceLimit("SVD transaction identifiers are exhausted");
  }

  slots.reserve(max_svd_attempts);
  for (std::size_t slot = 0; slot < max_svd_attempts; ++slot) {
    slots.emplace_back();
#if (defined(SAM_FIXED_PARTITION_TRANSACTION_TEST_HOOKS) && (SAM_FIXED_PARTITION_TRANSACTION_TEST_HOOKS == 1))
    if (test_allocation_failure_after_shells_.has_value() &&
        *test_allocation_failure_after_shells_ == slot + 1) {
      throw std::bad_alloc();
    }
#endif
  }
  pending_records.reserve(max_svd_attempts);
  diagnostic_records_.reserve(diagnostic_capacity);

  const std::size_t transaction_id = next_transaction_id_;
  outstanding_diagnostic_slots_ = CheckedAdd(
      {outstanding_diagnostic_slots_, max_svd_attempts});
  ++next_transaction_id_;
  return PreparedDiagnosticSlots(transaction_id, std::move(slots),
                                 std::move(pending_records));
}

void TruncationLedger::RollbackPreparedDiagnosticSlots(
    PreparedDiagnosticSlots &&slots) noexcept {
  if (slots.transaction_id_ + 1 != next_transaction_id_ ||
      slots.slots_.size() > outstanding_diagnostic_slots_) {
    return;
  }
  outstanding_diagnostic_slots_ -= slots.slots_.size();
  next_transaction_id_ = slots.transaction_id_;
}

void TruncationLedger::ReleasePreparedDiagnosticSlots(
    PreparedDiagnosticSlots &&slots) noexcept {
  if (slots.slots_.size() > outstanding_diagnostic_slots_) {
    return;
  }
  outstanding_diagnostic_slots_ -= slots.slots_.size();
}

bool TruncationLedger::FinalizeAbortedTransaction(
    PreparedDiagnosticSlots *slots, const char *reason,
    const std::size_t reason_size) noexcept {
  if (slots == nullptr) {
    diagnostic_finalization_fault_ = true;
    return false;
  }
  std::vector<SvdErrorRecord> &pending = slots->pending_records_;
  if (pending.empty()) {
    return true;
  }
  if (pending.size() > outstanding_diagnostic_slots_ ||
      pending.size() > diagnostic_records_.capacity() -
                           diagnostic_records_.size()) {
    diagnostic_finalization_fault_ = true;
    return false;
  }

  const std::size_t transaction_id = slots->transaction_id_;
  auto insertion = std::find_if(
      diagnostic_records_.begin(), diagnostic_records_.end(),
      [transaction_id](const SvdErrorRecord &record) {
        return record.context_.transaction_id == transaction_id;
      });
  if (insertion != diagnostic_records_.end() &&
      pending.back().context_.event_index >= insertion->context_.event_index) {
    diagnostic_finalization_fault_ = true;
    return false;
  }
  std::optional<std::size_t> previous_event;
  for (const SvdErrorRecord &record : pending) {
    if (record.context_.transaction_id != transaction_id ||
        record.status_ != SvdRecordStatus::kCompleted ||
        !record.decision_.has_value() ||
        (previous_event.has_value() &&
         record.context_.event_index <= *previous_event)) {
      diagnostic_finalization_fault_ = true;
      return false;
    }
    previous_event = record.context_.event_index;
  }

  try {
    const std::size_t pending_count = pending.size();
    for (SvdErrorRecord &record : pending) {
      const std::size_t message_size =
          std::min(reason_size, record.failure_message_.capacity());
      record.failure_message_.assign(reason, message_size);
      record.status_ = SvdRecordStatus::kAbortedTransaction;
    }
    const std::size_t insertion_index = static_cast<std::size_t>(
        std::distance(diagnostic_records_.begin(), insertion));
    const std::size_t previous_size = diagnostic_records_.size();
    for (SvdErrorRecord &record : pending) {
      diagnostic_records_.push_back(std::move(record));
    }
    std::rotate(diagnostic_records_.begin() + insertion_index,
                diagnostic_records_.begin() + previous_size,
                diagnostic_records_.end());
    pending.clear();
    outstanding_diagnostic_slots_ -= pending_count;
  } catch (...) {
    diagnostic_finalization_fault_ = true;
    return false;
  }
  return true;
}

#if (defined(SAM_FIXED_PARTITION_TRANSACTION_TEST_HOOKS) && (SAM_FIXED_PARTITION_TRANSACTION_TEST_HOOKS == 1))
void TruncationLedger::SetTestAllocationFailureAfterShells(
    const std::optional<std::size_t> value) noexcept {
  test_allocation_failure_after_shells_ = value;
}
#endif

PreparedLedgerCommit TruncationLedger::PrepareCommit(
    const std::size_t transaction_id,
    const std::vector<SvdErrorRecord> &records) {
  if (diagnostic_finalization_fault_) {
    throw InternalFault(
        "diagnostic finalization fault blocks scientific ledger commit");
  }
#if (defined(SAM_FIXED_PARTITION_TRANSACTION_TEST_HOOKS) && (SAM_FIXED_PARTITION_TRANSACTION_TEST_HOOKS == 1))
  ++prepare_commit_count_;
#endif
  ValidateCompletedBatch(transaction_id, records);
  if (HasTransaction(*commit_control_->committed_records_, transaction_id)) {
    throw InternalFault("SVD transaction was already committed");
  }
  auto next = std::make_shared<std::vector<SvdErrorRecord>>(
      *commit_control_->committed_records_);
  next->insert(next->end(), records.begin(), records.end());
  auto retired = std::unique_ptr<RetiredCommittedRecords>(
      new RetiredCommittedRecords(commit_control_->committed_records_));
  if (commit_control_->prepared_commit_outstanding_) {
    throw InternalFault("a scientific ledger commit is already prepared");
  }
  commit_control_->prepared_commit_outstanding_ = true;
  return PreparedLedgerCommit(commit_control_, std::move(next),
                              std::move(retired));
}

void TruncationLedger::RecordAbortedTransaction(
    const std::size_t transaction_id,
    const std::vector<SvdErrorRecord> &records) {
  ValidateCompletedBatch(transaction_id, records);
  const std::size_t required_capacity = CheckedAdd(
      {diagnostic_records_.size(), outstanding_diagnostic_slots_,
       records.size()});
  std::vector<SvdErrorRecord> next = diagnostic_records_;
  next.reserve(std::max(next.capacity(), required_capacity));
  for (const SvdErrorRecord &record : records) {
    next.push_back(record.WithStatus(SvdRecordStatus::kAbortedTransaction));
  }
  diagnostic_records_.swap(next);
}

void TruncationLedger::RecordFailedAttempt(const SvdErrorRecord &record) {
  if (record.status() != SvdRecordStatus::kSvdFailed ||
      record.has_metrics()) {
    throw InternalFault("diagnostic failed-SVD record is inconsistent");
  }
  const std::size_t required_capacity = CheckedAdd(
      {diagnostic_records_.size(), outstanding_diagnostic_slots_, 1});
  std::vector<SvdErrorRecord> next = diagnostic_records_;
  next.reserve(std::max(next.capacity(), required_capacity));
  next.push_back(record);
  diagnostic_records_.swap(next);
}

LayerTruncationSummary TruncationLedger::SummarizeLayer(
    const std::size_t cycle_index, const std::size_t layer_index) const {
  std::size_t count = 0;
  long double sum = 0.0L;
  long double log_fidelity = 0.0L;
  double maximum = 0.0;
  for (const SvdErrorRecord &record : *commit_control_->committed_records_) {
    if (record.context().cycle_index != cycle_index ||
        record.context().layer_index != layer_index) {
      continue;
    }
    const double epsilon = record.decision().relative_discarded_weight();
    ++count;
    sum += static_cast<long double>(epsilon);
    maximum = std::max(maximum, epsilon);
    log_fidelity += std::log1p(-static_cast<long double>(epsilon));
  }
  const long double estimate =
      count == 0 ? 1.0L : std::exp(log_fidelity);
  if (!std::isfinite(sum) || !std::isfinite(estimate)) {
    throw NumericalFailure("derived truncation summary is non-finite");
  }
  return LayerTruncationSummary(count, static_cast<double>(sum), maximum,
                                static_cast<double>(estimate));
}

}  // namespace sam::local
