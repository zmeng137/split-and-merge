#ifndef SAM_LOCAL_TRUNCATED_FACTORIZATION_H_
#define SAM_LOCAL_TRUNCATED_FACTORIZATION_H_

#include "local/exact_factorization.h"
#include "local/factorization_planner.h"
#include "local/memory_budget.h"
#include "local/truncation_policy.h"

#include <cstddef>
#include <memory>

namespace sam::local {

class TransactionSvdObserver;

enum class SingularValueScalePolicy {
  kNormalizeRetainedSpectrum,
  kPreserveBackendScale,
};

class RawSvdExecution;
class PartialRawSvdExecution;
class RetainedSvdExecution;
class PartialSvdProviderAuthorization;

/// Immutable result of one planned SVD followed by one truncation decision.
/// The stored singular-value scale follows the selected retention policy; the
/// raw residual is measured before any retained-spectrum normalization.
class TruncatedSvdResult {
 public:
  TruncatedSvdResult(const TruncatedSvdResult &) = default;
  TruncatedSvdResult &operator=(const TruncatedSvdResult &) = default;
  TruncatedSvdResult(TruncatedSvdResult &&) noexcept = default;
  TruncatedSvdResult &operator=(TruncatedSvdResult &&) noexcept = default;

  const ExactSvdResult &factors() const;
  const TruncationDecision &decision() const;
  ExactFactorizationMethod method() const;
  double raw_reconstruction_residual() const;
  double left_orthogonality_residual() const;
  double right_orthogonality_residual() const;

 private:
  friend TruncatedSvdResult ExecuteTruncatedFactorization(
      const DenseMatrix &, const FactorizationPlan &,
      const TruncationConfig &, ExactFactorizationBackend &);
  friend RetainedSvdExecution RetainRawSvd(
      RawSvdExecution, TruncationDecision &&,
      SingularValueScalePolicy);
  friend RetainedSvdExecution RetainPartialRawSvd(
      PartialRawSvdExecution, TruncationDecision &&,
      SingularValueScalePolicy);

  TruncatedSvdResult(ExactSvdResult factors, TruncationDecision decision,
                     ExactFactorizationMethod method,
                     double raw_reconstruction_residual,
                     double left_orthogonality_residual,
                     double right_orthogonality_residual);

  ExactSvdResult factors_;
  TruncationDecision decision_;
  ExactFactorizationMethod method_;
  double raw_reconstruction_residual_;
  double left_orthogonality_residual_;
  double right_orthogonality_residual_;
};

/// Owns the raw-factor resident reservation for one formal SVD execution.
class RawSvdResourceLease {
 public:
  RawSvdResourceLease(const RawSvdResourceLease &) = delete;
  RawSvdResourceLease &operator=(const RawSvdResourceLease &) = delete;
  RawSvdResourceLease(RawSvdResourceLease &&) noexcept;
  RawSvdResourceLease &operator=(RawSvdResourceLease &&) = delete;

 private:
  friend class RawSvdExecution;
  friend class PartialRawSvdExecution;
  friend RetainedSvdExecution RetainRawSvd(
      RawSvdExecution, TruncationDecision &&,
      SingularValueScalePolicy);
  friend RetainedSvdExecution RetainPartialRawSvd(
      PartialRawSvdExecution, TruncationDecision &&,
      SingularValueScalePolicy);

  RawSvdResourceLease(std::shared_ptr<MemoryLedger> ledger,
                      MemoryReservation raw_resident_reservation) noexcept;

  std::shared_ptr<MemoryLedger> ledger_;
  MemoryReservation raw_resident_reservation_;
};

/// Move-only full-rank SVD factors with their formal resident lease.
class RawSvdExecution {
 public:
  RawSvdExecution(const RawSvdExecution &) = delete;
  RawSvdExecution &operator=(const RawSvdExecution &) = delete;
  RawSvdExecution(RawSvdExecution &&) noexcept;
  RawSvdExecution &operator=(RawSvdExecution &&) = delete;

  const ExactSvdResult &full_rank_factors() const;
  ExactFactorizationMethod method() const;
  double reconstruction_residual() const;
  double left_orthogonality_residual() const;
  double right_orthogonality_residual() const;

 private:
  friend RawSvdExecution ExecutePlannedRawSvd(
      const DenseMatrix &, const SvdFactorizationPlan &,
      ExactFactorizationBackend &, const std::shared_ptr<MemoryLedger> &,
      ActualSvdCallObserver &);
  friend RetainedSvdExecution RetainRawSvd(
      RawSvdExecution, TruncationDecision &&,
      SingularValueScalePolicy);

  RawSvdExecution(ExactSvdResult full_rank_factors,
                  ExactFactorizationMethod method,
                  std::size_t full_svd_rank,
                  std::size_t retained_rank_upper_bound,
                  double reconstruction_residual,
                  double left_orthogonality_residual,
                  double right_orthogonality_residual,
                  std::shared_ptr<MemoryLedger> ledger,
                  MemoryReservation raw_resident_reservation,
                  const ActualSvdCallObserver *observer_identity);

  RawSvdResourceLease resource_lease_;
  ExactSvdResult full_rank_factors_;
  ExactFactorizationMethod method_;
  std::size_t full_svd_rank_;
  std::size_t retained_rank_upper_bound_;
  double reconstruction_residual_;
  double left_orthogonality_residual_;
  double right_orthogonality_residual_;
  const ActualSvdCallObserver *observer_identity_;
};

/// Immutable provider-bound leading-only raw SVD evidence. Unlike
/// RawSvdExecution, this type owns no full provider spectrum or tail factors.
class PartialRawSvdExecution {
 public:
  PartialRawSvdExecution(const PartialRawSvdExecution &) = delete;
  PartialRawSvdExecution &operator=(const PartialRawSvdExecution &) = delete;
  PartialRawSvdExecution(PartialRawSvdExecution &&) noexcept;
  PartialRawSvdExecution &operator=(PartialRawSvdExecution &&) = delete;

  const ExactSvdResult &evaluated_factors() const;
  std::size_t full_rank() const noexcept;
  long double total_weight() const noexcept;
  ExactFactorizationMethod method() const;
  double reconstruction_residual() const;
  double left_orthogonality_residual() const;
  double right_orthogonality_residual() const;

 private:
  friend PartialRawSvdExecution CompletePartialProviderReturn(
      PartialSvdProviderAuthorization, ExactSvdResult, long double, double,
      double, double);
  friend RetainedSvdExecution RetainPartialRawSvd(
      PartialRawSvdExecution, TruncationDecision &&,
      SingularValueScalePolicy);

  PartialRawSvdExecution(ExactSvdResult evaluated_factors,
                         std::size_t full_rank, long double total_weight,
                         ExactFactorizationMethod method,
                         std::size_t retained_rank_upper_bound,
                         double reconstruction_residual,
                         double left_orthogonality_residual,
                         double right_orthogonality_residual,
                         std::shared_ptr<MemoryLedger> ledger,
                         MemoryReservation raw_resident_reservation,
                         const ActualSvdCallObserver *observer_identity) noexcept;

  RawSvdResourceLease resource_lease_;
  ExactSvdResult evaluated_factors_;
  std::size_t full_rank_;
  std::size_t retained_rank_upper_bound_;
  long double total_weight_;
  ExactFactorizationMethod method_;
  double reconstruction_residual_;
  double left_orthogonality_residual_;
  double right_orthogonality_residual_;
  const ActualSvdCallObserver *observer_identity_;
};

/// Move-only authority emitted only by a distinct partial-provider return
/// boundary. It reserves the provider result footprint before payload creation.
class PartialSvdProviderAuthorization {
 public:
  PartialSvdProviderAuthorization(const PartialSvdProviderAuthorization &) =
      delete;
  PartialSvdProviderAuthorization &operator=(
      const PartialSvdProviderAuthorization &) = delete;
  PartialSvdProviderAuthorization(PartialSvdProviderAuthorization &&) noexcept;
  PartialSvdProviderAuthorization &operator=(
      PartialSvdProviderAuthorization &&) = delete;
  ~PartialSvdProviderAuthorization() noexcept;

 private:
  struct OwnerRevocationState;
  struct ObserverRevocationState;
  struct State;
  friend class LayerExecutionTransaction;
  friend class TransactionSvdObserver;
  friend PartialRawSvdExecution CompletePartialProviderReturn(
      PartialSvdProviderAuthorization, ExactSvdResult, long double, double,
      double, double);
  explicit PartialSvdProviderAuthorization(std::unique_ptr<State>) noexcept;

  std::unique_ptr<State> state_;
};

/// Move-only retained factors with their formal resident reservation.
class RetainedSvdExecution {
 public:
  RetainedSvdExecution(const RetainedSvdExecution &) = delete;
  RetainedSvdExecution &operator=(const RetainedSvdExecution &) = delete;
  RetainedSvdExecution(RetainedSvdExecution &&) noexcept;
  RetainedSvdExecution &operator=(RetainedSvdExecution &&) = delete;

  const TruncatedSvdResult &result() const;
  /** @brief Tests provenance without dereferencing the observer identity. */
  bool OriginatedFrom(const ActualSvdCallObserver &) const noexcept;

 private:
  friend RetainedSvdExecution RetainRawSvd(
      RawSvdExecution, TruncationDecision &&,
      SingularValueScalePolicy);
  friend RetainedSvdExecution RetainPartialRawSvd(
      PartialRawSvdExecution, TruncationDecision &&,
      SingularValueScalePolicy);

  RetainedSvdExecution(TruncatedSvdResult result,
                       MemoryReservation resident_reservation,
                       const ActualSvdCallObserver *observer_identity);

  MemoryReservation resident_reservation_;
  TruncatedSvdResult result_;
  const ActualSvdCallObserver *observer_identity_;
};

RawSvdExecution ExecutePlannedRawSvd(
    const DenseMatrix &matrix, const SvdFactorizationPlan &plan,
    ExactFactorizationBackend &backend,
    const std::shared_ptr<MemoryLedger> &ledger,
    ActualSvdCallObserver &observer);

RetainedSvdExecution RetainRawSvd(
    RawSvdExecution raw, TruncationDecision &&decision,
    SingularValueScalePolicy scale_policy);

/// Byte requirement charged before a partial provider may allocate payload.
std::size_t PartialSvdProviderResidentBytes(std::size_t rows,
                                            std::size_t columns,
                                            std::size_t evaluated_rank);

/// Consumes a partial-provider authorization and its already-acquired
/// reservation. This is the only public construction boundary for partial
/// raw evidence.
PartialRawSvdExecution CompletePartialProviderReturn(
    PartialSvdProviderAuthorization authorization, ExactSvdResult factors,
    long double total_weight, double reconstruction_residual,
    double left_orthogonality_residual, double right_orthogonality_residual);

RetainedSvdExecution RetainPartialRawSvd(
    PartialRawSvdExecution raw, TruncationDecision &&decision,
    SingularValueScalePolicy scale_policy);

/// Executes exactly one method selected by plan, truncates its spectrum, and
/// normalizes the retained Schmidt values to unit squared weight.
TruncatedSvdResult ExecuteTruncatedFactorization(
    const DenseMatrix &matrix, const FactorizationPlan &plan,
    const TruncationConfig &config, ExactFactorizationBackend &backend);

}  // namespace sam::local

#endif  // SAM_LOCAL_TRUNCATED_FACTORIZATION_H_
