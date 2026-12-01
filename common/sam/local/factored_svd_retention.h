#ifndef SAM_LOCAL_FACTORED_SVD_RETENTION_H_
#define SAM_LOCAL_FACTORED_SVD_RETENTION_H_

#include "local/truncation_policy.h"
#include <cstddef>
#include <vector>

namespace sam::local {
// The caller must establish a usable leading SVD prefix. Production may trust
// vendor convergence; development may add independent triplet/Gram validation.
// Reported weight intervals inherit the caller's error model and are not an
// independent accuracy certificate when only arithmetic allowances are supplied.
struct FactoredSpectrumEvidence {
  std::size_t physical_full_rank = 0;
  // Exact geometry bound after isometric spectator compression, not an extra
  // numerical truncation. Must be <= physical_full_rank.
  std::size_t reduced_full_rank = 0;
  bool complete_reduced_spectrum = false;
  long double total_weight = 0;
  long double total_weight_absolute_error = 0;
  // Numerical absolute error allowance for the SUM of squared singular values
  // in any supplied prefix. Includes solver, orthogonality and reduction error.
  // This is an a posteriori numerical allowance, not a rigorous eigenspace proof.
  long double prefix_weight_absolute_error = 0;
};

enum class FactoredRetentionStatus {
  kAccepted, kNeedMoreTriplets, kNeedMoreAccuracy
};

struct FactoredSvdRetention {
  FactoredRetentionStatus status = FactoredRetentionStatus::kNeedMoreTriplets;
  std::size_t physical_full_rank = 0, reduced_full_rank = 0;
  std::size_t evaluated_rank = 0, retained_rank = 0;
  long double total_weight = 0, kept_weight = 0, discarded_weight = 0;
  long double relative_discarded_weight = 0;
  long double relative_tail_lower = 0, relative_tail_upper = 1;
  long double renormalization_factor = 0;
  bool tolerance_satisfied = false, hit_dmax = false;
  bool preserves_scale = false, clamped_roundoff_tail = false;
  TruncationConfig config{};
};

// Retained rank is nonzero only for kAccepted. Incomplete leading evidence may
// not publish a smaller rank merely because its requested q was exhausted.
// A total/prefix uncertainty crossing a scientific tolerance boundary returns
// kNeedMoreAccuracy; it never loosens trunc_tol. Complete reduced spectra use
// the existing stable tail-sum policy, with structural zero directions outside
// reduced_full_rank. Preserve scale iff the ORIGINAL physical economy rank is
// retained; e.g. physical rank 4 / reduced rank 1 still normalizes a rank-1 split.
FactoredSvdRetention SelectFactoredSvdRetention(
    const std::vector<double>& leading_singular_values,
    const FactoredSpectrumEvidence& evidence, const TruncationConfig& config);

// Explicit allowance for each cumulative squared-singular-value prefix.
// Exactly one finite nonnegative entry per supplied singular value is required.
// Every prefix is checked against total-weight consistency with its own entry;
// each rank decision uses that entry. The scalar allowance is superseded here.
// This overload does not skip an uncertain earlier rank or infer zero tails.
FactoredSvdRetention SelectFactoredSvdRetention(
    const std::vector<double>& leading_singular_values,
    const FactoredSpectrumEvidence& evidence, const TruncationConfig& config,
    const std::vector<long double>& prefix_weight_absolute_errors);

}  // namespace sam::local
#endif  // SAM_LOCAL_FACTORED_SVD_RETENTION_H_
