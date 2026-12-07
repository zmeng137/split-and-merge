#include "measurement/mps_overlap_result.h"
#include <cmath>
namespace sam::measurement {
MpsOverlapResult EvaluateMpsOverlap(sam::Complex raw,sam::Complex left,sam::Complex right){
  MpsOverlapResult result;result.raw_overlap=raw;result.norm2_left=left;result.norm2_right=right;
  const auto finite=[](sam::Complex z){return std::isfinite(z.real())&&std::isfinite(z.imag());};
  if(!finite(raw)||!finite(left)||!finite(right)){result.numerical_status="NONFINITE";return result;}
  if(left.real()<=0||right.real()<=0){result.numerical_status="NONPOSITIVE_NORM";return result;}
  if(std::abs(left.imag())>result.norm_imag_relative_tolerance*left.real()||
     std::abs(right.imag())>result.norm_imag_relative_tolerance*right.real()){
    result.numerical_status="NONHERMITIAN_NORM";return result;
  }
  // Separate divisions avoid overflow/underflow of norm2_left*norm2_right.
  const auto normalized=raw/std::sqrt(left.real())/std::sqrt(right.real());
  const double magnitude=std::abs(normalized),error=1-magnitude;
  if(!finite(normalized)||!std::isfinite(magnitude)){result.numerical_status="NONFINITE_NORMALIZED";return result;}
  result.normalized_overlap=normalized;result.normalized_magnitude=magnitude;result.error=error;
  if(magnitude-1>result.overshoot_tolerance){result.numerical_status="INVALID_OVERSHOOT";return result;}
  result.numerical_status=magnitude>1?"ROUND_OFF_OVERSHOOT":"VALID";
  result.pass=error<result.threshold;return result;
}
}
