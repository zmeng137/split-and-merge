#include "distributed/collective_safe_factorization.h"

#include "local/local_errors.h"

#include <exception>
#include <memory>
#include <utility>

namespace sam::distributed {

DistributedSvdLocalPlanPreparation::DistributedSvdLocalPlanPreparation(
    std::shared_ptr<const DistributedSvdExecutionPlan> plan,
    std::exception_ptr local_exception) noexcept
    : plan_(std::move(plan)), local_exception_(std::move(local_exception)) {}
bool DistributedSvdLocalPlanPreparation::ready() const noexcept {
  return plan_ != nullptr && local_exception_ == nullptr;
}
const std::exception_ptr &
DistributedSvdLocalPlanPreparation::local_exception() const noexcept {
  return local_exception_;
}

DistributedSvdLocalFactorizationPreparation::
    DistributedSvdLocalFactorizationPreparation(
        const DistributedMatrixShardView *matrix,
        const DistributedSvdExecutionPlan *plan,
        sam::local::ActualSvdCallObserver *observer,
        std::exception_ptr local_exception) noexcept
    : matrix_(matrix),
      plan_(plan),
      observer_(observer),
      local_exception_(std::move(local_exception)) {}
bool DistributedSvdLocalFactorizationPreparation::ready() const noexcept {
  return matrix_ != nullptr && plan_ != nullptr && observer_ != nullptr &&
         local_exception_ == nullptr;
}
const std::exception_ptr &
DistributedSvdLocalFactorizationPreparation::local_exception() const noexcept {
  return local_exception_;
}

DistributedOrthogonalizationLocalPlanPreparation::
    DistributedOrthogonalizationLocalPlanPreparation(
        std::shared_ptr<const OrthogonalizationPlan> plan,
        std::exception_ptr local_exception) noexcept
    : plan_(std::move(plan)), local_exception_(std::move(local_exception)) {}
bool DistributedOrthogonalizationLocalPlanPreparation::ready() const noexcept {
  return plan_ != nullptr && local_exception_ == nullptr;
}
const std::exception_ptr &
DistributedOrthogonalizationLocalPlanPreparation::local_exception()
    const noexcept {
  return local_exception_;
}

DistributedOrthogonalizationLocalFactorizationPreparation::
    DistributedOrthogonalizationLocalFactorizationPreparation(
        const DistributedMatrixShardView *matrix,
        const OrthogonalizationPlan *plan,
        std::exception_ptr local_exception) noexcept
    : matrix_(matrix),
      plan_(plan),
      local_exception_(std::move(local_exception)) {}
bool DistributedOrthogonalizationLocalFactorizationPreparation::ready()
    const noexcept {
  return matrix_ != nullptr && plan_ != nullptr && local_exception_ == nullptr;
}
const std::exception_ptr &
DistributedOrthogonalizationLocalFactorizationPreparation::local_exception()
    const noexcept {
  return local_exception_;
}

DistributedSvdLocalPlanPreparation PrepareDistributedSvdPlanLocal(
    const DistributedSvdBackend &backend, const FactorizationLayout &layout,
    std::size_t per_rank_budget_bytes,
    DistributedSvdInputLifetime input_lifetime, std::size_t maximum_vector_rank) {
  try {
    const auto plan = backend.Plan(
        layout, per_rank_budget_bytes,
        LegacySvdRankIndexingGuard::kOpaqueRankToProcessSlot,
        input_lifetime, maximum_vector_rank);
    return DistributedSvdLocalPlanPreparation(
        std::make_shared<const DistributedSvdExecutionPlan>(plan),
        nullptr);
  } catch (...) {
    return DistributedSvdLocalPlanPreparation(nullptr,
                                              std::current_exception());
  }
}

DistributedSvdExecutionPlan FinalizeDistributedSvdPlanCollective(
    const DistributedSvdBackend &,
    DistributedSvdLocalPlanPreparation preparation) {
  if (!preparation.ready()) {
    if (preparation.local_exception() != nullptr) {
      std::rethrow_exception(preparation.local_exception());
    }
    throw sam::local::InternalFault(
        "distributed SVD local plan preparation is invalid");
  }
  return *preparation.plan_;
}

DistributedSvdLocalFactorizationPreparation
PrepareDistributedSvdFactorizationLocal(
    const DistributedSvdBackend &backend,
    const DistributedMatrixShardView &matrix,
    const DistributedSvdExecutionPlan &plan,
    sam::local::ActualSvdCallObserver &observer) {
  try {
    backend.ValidateFactorizationInput(matrix, plan);
    observer.BeforeBackendSvd(sam::local::ExactFactorizationMethod::kDirectSvd,
                              plan.global_shape()[0],
                              plan.global_shape()[1]);
    return DistributedSvdLocalFactorizationPreparation(
        &matrix, &plan, &observer, nullptr);
  } catch (...) {
    return DistributedSvdLocalFactorizationPreparation(
        &matrix, &plan, &observer, std::current_exception());
  }
}

DistributedSvdResult ExecuteDistributedSvdFactorizationCollective(
    const DistributedSvdBackend &backend,
    DistributedSvdLocalFactorizationPreparation preparation) {
  if (!preparation.ready()) {
    if (preparation.local_exception() != nullptr) {
      std::rethrow_exception(preparation.local_exception());
    }
    throw sam::local::InternalFault(
        "distributed SVD factorization preparation is invalid");
  }
  return backend.FactorizePrepared(*preparation.matrix_, *preparation.plan_,
                                   *preparation.observer_);
}

DistributedOrthogonalizationLocalPlanPreparation
PrepareDistributedOrthogonalizationPlanLocal(
    const DistributedOrthogonalizationBackend &backend,
    const FactorizationLayout &layout, std::size_t per_rank_budget_bytes) {
  try {
    const auto plan = backend.Plan(
        layout, TriangularFactorStorage::kBlockCyclic,
        per_rank_budget_bytes);
    return DistributedOrthogonalizationLocalPlanPreparation(
        std::make_shared<const OrthogonalizationPlan>(plan),
        nullptr);
  } catch (...) {
    return DistributedOrthogonalizationLocalPlanPreparation(
        nullptr, std::current_exception());
  }
}

OrthogonalizationPlan FinalizeDistributedOrthogonalizationPlanCollective(
    const DistributedOrthogonalizationBackend &,
    DistributedOrthogonalizationLocalPlanPreparation preparation) {
  if (!preparation.ready()) {
    if (preparation.local_exception() != nullptr) {
      std::rethrow_exception(preparation.local_exception());
    }
    throw sam::local::InternalFault(
        "orthogonalization local plan preparation is invalid");
  }
  return *preparation.plan_;
}

DistributedOrthogonalizationLocalFactorizationPreparation
PrepareDistributedOrthogonalizationFactorizationLocal(
    const DistributedOrthogonalizationBackend &backend,
    const DistributedMatrixShardView &matrix,
    const OrthogonalizationPlan &plan) {
  try {
    backend.ValidateFactorizationInput(matrix, plan);
    return DistributedOrthogonalizationLocalFactorizationPreparation(
        &matrix, &plan, nullptr);
  } catch (...) {
    return DistributedOrthogonalizationLocalFactorizationPreparation(
        &matrix, &plan, std::current_exception());
  }
}

DistributedOrthogonalizationResult
ExecuteDistributedOrthogonalizationFactorizationCollective(
    const DistributedOrthogonalizationBackend &backend,
    DistributedOrthogonalizationLocalFactorizationPreparation preparation) {
  if (!preparation.ready()) {
    if (preparation.local_exception() != nullptr) {
      std::rethrow_exception(preparation.local_exception());
    }
    throw sam::local::InternalFault(
        "orthogonalization factorization preparation is invalid");
  }
  return backend.FactorizePrepared(*preparation.matrix_, *preparation.plan_);
}

}  // namespace sam::distributed
