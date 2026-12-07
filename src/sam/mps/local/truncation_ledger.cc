#include "mps/local/truncation_ledger.h"

#include "core/local_errors.h"
#include "linalg/memory_budget.h"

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

}  // namespace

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
