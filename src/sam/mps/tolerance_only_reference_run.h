#ifndef SAM_DISTRIBUTED_TOLERANCE_ONLY_REFERENCE_RUN_H_
#define SAM_DISTRIBUTED_TOLERANCE_ONLY_REFERENCE_RUN_H_

#include "mps/local/truncation_policy.h"

#include <cstddef>
#include <vector>

namespace sam::distributed {

/// User-controlled tolerance for the numerical-reference MPS route.
///
/// This policy deliberately has no bond-dimension field. The concrete dmax is
/// the rank of the actual finite SVD spectrum, so no fixed cap or sentinel can
/// silently change the requested scientific semantics.
struct ToleranceOnlyReferenceRetention final {
  double trunc_tol;
};

/// Builds the only concrete truncation configuration allowed by the
/// tolerance-only reference route.
sam::local::TruncationConfig ResolveToleranceOnlyReferenceConfig(
    const ToleranceOnlyReferenceRetention &policy,
    std::size_t actual_spectrum_rank);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_TOLERANCE_ONLY_REFERENCE_RUN_H_
