#ifndef SAM_DISTRIBUTED_COLLECTIVE_SAFE_FACTORIZATION_H_
#define SAM_DISTRIBUTED_COLLECTIVE_SAFE_FACTORIZATION_H_

#include "distributed/distributed_orthogonalization.h"
#include "distributed/distributed_svd_backend.h"

#include <cstddef>
#include <exception>
#include <memory>

namespace sam::distributed {

class DistributedSvdLocalPlanPreparation final {
 public:
  DistributedSvdLocalPlanPreparation(
      DistributedSvdLocalPlanPreparation &&) noexcept = default;
  DistributedSvdLocalPlanPreparation &operator=(
      DistributedSvdLocalPlanPreparation &&) noexcept = default;
  DistributedSvdLocalPlanPreparation(
      const DistributedSvdLocalPlanPreparation &) = delete;
  DistributedSvdLocalPlanPreparation &operator=(
      const DistributedSvdLocalPlanPreparation &) = delete;
  bool ready() const noexcept;
  const std::exception_ptr &local_exception() const noexcept;

 private:
  DistributedSvdLocalPlanPreparation(
      std::shared_ptr<const DistributedSvdExecutionPlan> plan,
      std::exception_ptr local_exception) noexcept;
  friend DistributedSvdLocalPlanPreparation PrepareDistributedSvdPlanLocal(
      const DistributedSvdBackend &, const FactorizationLayout &,
      std::size_t, DistributedSvdInputLifetime, std::size_t);
  friend DistributedSvdExecutionPlan FinalizeDistributedSvdPlanCollective(
      const DistributedSvdBackend &,
      DistributedSvdLocalPlanPreparation);
  std::shared_ptr<const DistributedSvdExecutionPlan> plan_;
  std::exception_ptr local_exception_;
};

class DistributedSvdLocalFactorizationPreparation final {
 public:
  DistributedSvdLocalFactorizationPreparation(
      DistributedSvdLocalFactorizationPreparation &&) noexcept = default;
  DistributedSvdLocalFactorizationPreparation &operator=(
      DistributedSvdLocalFactorizationPreparation &&) noexcept = default;
  DistributedSvdLocalFactorizationPreparation(
      const DistributedSvdLocalFactorizationPreparation &) = delete;
  DistributedSvdLocalFactorizationPreparation &operator=(
      const DistributedSvdLocalFactorizationPreparation &) = delete;
  bool ready() const noexcept;
  const std::exception_ptr &local_exception() const noexcept;

 private:
  DistributedSvdLocalFactorizationPreparation(
      const DistributedMatrixShardView *matrix,
      const DistributedSvdExecutionPlan *plan,
      sam::local::ActualSvdCallObserver *observer,
      std::exception_ptr local_exception) noexcept;
  friend DistributedSvdLocalFactorizationPreparation
  PrepareDistributedSvdFactorizationLocal(
      const DistributedSvdBackend &, const DistributedMatrixShardView &,
      const DistributedSvdExecutionPlan &,
      sam::local::ActualSvdCallObserver &);
  friend DistributedSvdResult ExecuteDistributedSvdFactorizationCollective(
      const DistributedSvdBackend &,
      DistributedSvdLocalFactorizationPreparation);
  const DistributedMatrixShardView *matrix_;
  const DistributedSvdExecutionPlan *plan_;
  sam::local::ActualSvdCallObserver *observer_;
  std::exception_ptr local_exception_;
};

class DistributedOrthogonalizationLocalPlanPreparation final {
 public:
  DistributedOrthogonalizationLocalPlanPreparation(
      DistributedOrthogonalizationLocalPlanPreparation &&) noexcept = default;
  DistributedOrthogonalizationLocalPlanPreparation &operator=(
      DistributedOrthogonalizationLocalPlanPreparation &&) noexcept = default;
  DistributedOrthogonalizationLocalPlanPreparation(
      const DistributedOrthogonalizationLocalPlanPreparation &) = delete;
  DistributedOrthogonalizationLocalPlanPreparation &operator=(
      const DistributedOrthogonalizationLocalPlanPreparation &) = delete;
  bool ready() const noexcept;
  const std::exception_ptr &local_exception() const noexcept;

 private:
  DistributedOrthogonalizationLocalPlanPreparation(
      std::shared_ptr<const OrthogonalizationPlan> plan,
      std::exception_ptr local_exception) noexcept;
  friend DistributedOrthogonalizationLocalPlanPreparation
  PrepareDistributedOrthogonalizationPlanLocal(
      const DistributedOrthogonalizationBackend &,
      const FactorizationLayout &, std::size_t);
  friend OrthogonalizationPlan
  FinalizeDistributedOrthogonalizationPlanCollective(
      const DistributedOrthogonalizationBackend &,
      DistributedOrthogonalizationLocalPlanPreparation);
  std::shared_ptr<const OrthogonalizationPlan> plan_;
  std::exception_ptr local_exception_;
};

class DistributedOrthogonalizationLocalFactorizationPreparation final {
 public:
  DistributedOrthogonalizationLocalFactorizationPreparation(
      DistributedOrthogonalizationLocalFactorizationPreparation &&) noexcept =
      default;
  DistributedOrthogonalizationLocalFactorizationPreparation &operator=(
      DistributedOrthogonalizationLocalFactorizationPreparation &&) noexcept =
      default;
  DistributedOrthogonalizationLocalFactorizationPreparation(
      const DistributedOrthogonalizationLocalFactorizationPreparation &) =
      delete;
  DistributedOrthogonalizationLocalFactorizationPreparation &operator=(
      const DistributedOrthogonalizationLocalFactorizationPreparation &) =
      delete;
  bool ready() const noexcept;
  const std::exception_ptr &local_exception() const noexcept;

 private:
  DistributedOrthogonalizationLocalFactorizationPreparation(
      const DistributedMatrixShardView *matrix,
      const OrthogonalizationPlan *plan,
      std::exception_ptr local_exception) noexcept;
  friend DistributedOrthogonalizationLocalFactorizationPreparation
  PrepareDistributedOrthogonalizationFactorizationLocal(
      const DistributedOrthogonalizationBackend &,
      const DistributedMatrixShardView &, const OrthogonalizationPlan &);
  friend DistributedOrthogonalizationResult
  ExecuteDistributedOrthogonalizationFactorizationCollective(
      const DistributedOrthogonalizationBackend &,
      DistributedOrthogonalizationLocalFactorizationPreparation);
  const DistributedMatrixShardView *matrix_;
  const OrthogonalizationPlan *plan_;
  std::exception_ptr local_exception_;
};

DistributedSvdLocalPlanPreparation PrepareDistributedSvdPlanLocal(
    const DistributedSvdBackend &backend, const FactorizationLayout &layout,
    std::size_t per_rank_budget_bytes,
    DistributedSvdInputLifetime input_lifetime =
        DistributedSvdInputLifetime::kBorrowed,
    std::size_t maximum_vector_rank = 0);
DistributedSvdExecutionPlan FinalizeDistributedSvdPlanCollective(
    const DistributedSvdBackend &backend,
    DistributedSvdLocalPlanPreparation preparation);
DistributedSvdLocalFactorizationPreparation
PrepareDistributedSvdFactorizationLocal(
    const DistributedSvdBackend &backend,
    const DistributedMatrixShardView &matrix,
    const DistributedSvdExecutionPlan &plan,
    sam::local::ActualSvdCallObserver &observer);
DistributedSvdResult ExecuteDistributedSvdFactorizationCollective(
    const DistributedSvdBackend &backend,
    DistributedSvdLocalFactorizationPreparation preparation);

DistributedOrthogonalizationLocalPlanPreparation
PrepareDistributedOrthogonalizationPlanLocal(
    const DistributedOrthogonalizationBackend &backend,
    const FactorizationLayout &layout, std::size_t per_rank_budget_bytes);
OrthogonalizationPlan FinalizeDistributedOrthogonalizationPlanCollective(
    const DistributedOrthogonalizationBackend &backend,
    DistributedOrthogonalizationLocalPlanPreparation preparation);
DistributedOrthogonalizationLocalFactorizationPreparation
PrepareDistributedOrthogonalizationFactorizationLocal(
    const DistributedOrthogonalizationBackend &backend,
    const DistributedMatrixShardView &matrix,
    const OrthogonalizationPlan &plan);
DistributedOrthogonalizationResult
ExecuteDistributedOrthogonalizationFactorizationCollective(
    const DistributedOrthogonalizationBackend &backend,
    DistributedOrthogonalizationLocalFactorizationPreparation preparation);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_COLLECTIVE_SAFE_FACTORIZATION_H_
