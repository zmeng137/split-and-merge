#pragma once
#include <cmath>
#include <limits>

namespace sam::local {
struct ZnReconstructionCheck {
  double normalized_residual=0;
  double normalized_distance_bound=std::numeric_limits<double>::infinity();
  bool accepted=false;
};
// Let B be the candidate of total rank <= chi and X an optimal rank-chi
// approximation of the SAME block-diagonal input A. If ||A-B||F <= r, then
// ||A-X||F <= r and ||B-X||F <= 2r. Normalization gives distance <=
// 4r/(||A||F-r). This is a local comparison with the exact truncated result,
// not a bound on accumulated trajectory error or on finite-chi physics error.
// The caller must supply a numerical residual upper estimate including its
// floating-point allowance; ordinary floating point is not interval arithmetic.
inline ZnReconstructionCheck CheckZnReconstruction(long double input_weight,
                                                  long double residual_upper) {
  ZnReconstructionCheck out;
  if(!std::isfinite(input_weight)||input_weight<=0||
     !std::isfinite(residual_upper)||residual_upper<0)return out;
  const long double norm=std::sqrt(input_weight);
  out.normalized_residual=static_cast<double>(residual_upper/norm);
  if(residual_upper<norm)
    out.normalized_distance_bound=static_cast<double>(4*residual_upper/(norm-residual_upper));
  out.accepted=std::isfinite(out.normalized_distance_bound)&&out.normalized_distance_bound<=1e-5;
  return out;
}
} // namespace sam::local
