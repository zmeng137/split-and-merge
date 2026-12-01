#include "distributed/tolerance_only_reference_run.h"

#include "local/local_errors.h"

#include <cmath>

namespace sam::distributed {

sam::local::TruncationConfig ResolveToleranceOnlyReferenceConfig(
    const ToleranceOnlyReferenceRetention &policy,
    const std::size_t actual_spectrum_rank) {
  if (!std::isfinite(policy.trunc_tol) || policy.trunc_tol <= 0.0 ||
      policy.trunc_tol >= 1.0) {
    throw sam::local::LocalInputError(
        "tolerance-only reference requires trunc_tol in (0,1)");
  }
  if (actual_spectrum_rank == 0) {
    throw sam::local::NumericalFailure(
        "tolerance-only reference received an empty spectrum");
  }
  return {actual_spectrum_rank, policy.trunc_tol};
}

sam::local::TruncationDecision SelectToleranceOnlyReferenceRetention(
    const std::vector<double> &singular_values,
    const ToleranceOnlyReferenceRetention &policy) {
  return sam::local::SelectTruncation(
      singular_values,
      ResolveToleranceOnlyReferenceConfig(policy, singular_values.size()));
}

}  // namespace sam::distributed
