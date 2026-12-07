#include "planning/thread_mapping.h"

#include "core/local_errors.h"
#include "linalg/memory_budget.h"

#include <algorithm>
#include <utility>

namespace sam::resource {
namespace {

std::vector<FactorizationPhase> ExactPhases(
    sam::local::ExactFactorizationMethod method) {
  using sam::local::ExactFactorizationMethod;
  switch (method) {
    case ExactFactorizationMethod::kDirectSvd:
      return {FactorizationPhase::kDirectSvd};
    case ExactFactorizationMethod::kQrCoreSvd:
      return {FactorizationPhase::kQr, FactorizationPhase::kCoreSvd,
              FactorizationPhase::kBackTransform};
    case ExactFactorizationMethod::kLqCoreSvd:
      return {FactorizationPhase::kLq, FactorizationPhase::kCoreSvd,
              FactorizationPhase::kBackTransform};
  }
  throw sam::local::LocalInputError("unknown exact factorization method");
}

void ValidateKnownPhase(FactorizationPhase phase) {
  switch (phase) {
    case FactorizationPhase::kDirectSvd:
    case FactorizationPhase::kQr:
    case FactorizationPhase::kLq:
    case FactorizationPhase::kCoreSvd:
    case FactorizationPhase::kBackTransform:
      return;
  }
  throw sam::local::LocalInputError("unknown factorization phase");
}

void ValidateStructure(
    sam::local::ExactFactorizationMethod method,
    const std::vector<RawPhaseThreadSpec> &phases) {
  const auto expected = ExactPhases(method);
  if (phases.size() != expected.size()) {
    throw sam::local::LocalInputError(
        "factorization thread plan has the wrong phase count");
  }
  for (std::size_t i = 0; i < phases.size(); ++i) {
    ValidateKnownPhase(phases[i].phase);
    if (phases[i].phase != expected[i]) {
      throw sam::local::LocalInputError(
          "factorization thread plan has a non-exact phase sequence");
    }
    if (phases[i].executor_threads != 1 || phases[i].blas_threads == 0) {
      throw sam::local::LocalInputError(
          "factorization phase thread counts are invalid");
    }
  }
}

}  // namespace

FactorizationThreadPlan::FactorizationThreadPlan(
    sam::local::ExactFactorizationMethod method,
    std::vector<RawPhaseThreadSpec> phases)
    : method_(method), phases_(std::move(phases)) {}

sam::local::ExactFactorizationMethod FactorizationThreadPlan::method()
    const noexcept {
  return method_;
}

const std::vector<RawPhaseThreadSpec> &FactorizationThreadPlan::phases()
    const noexcept {
  return phases_;
}

FactorizationThreadPlan BuildFactorizationThreadPlan(
    sam::local::ExactFactorizationMethod method,
    std::vector<RawPhaseThreadSpec> phases) {
  ValidateStructure(method, phases);
  return FactorizationThreadPlan(method, std::move(phases));
}

void ValidateFactorizationThreadPlanStructure(
    const FactorizationThreadPlan &plan) {
  ValidateStructure(plan.method(), plan.phases());
}

void ValidateThreadPlanFits(const FactorizationThreadPlan &plan,
                            const ResourceEnvelope &resources) {
  ValidateFactorizationThreadPlanStructure(plan);
  for (const auto &phase : plan.phases()) {
    if (phase.executor_threads > resources.compute_thread_cap()) {
      throw sam::local::ResourceLimit(
          "factorization executor threads exceed compute-thread cap");
    }
    if (phase.blas_threads > resources.blas_thread_cap()) {
      throw sam::local::ResourceLimit(
          "factorization BLAS threads exceed BLAS-thread cap");
    }
    const auto busy_threads =
        std::max(phase.executor_threads, phase.blas_threads);
    const auto total_threads = sam::local::CheckedAdd(
        {busy_threads, resources.progress_threads()});
    if (total_threads > resources.exclusive_physical_cores_per_rank()) {
      throw sam::local::ResourceLimit(
          "factorization phase plus progress threads exceed exclusive cores");
    }
  }
}

}  // namespace sam::resource
