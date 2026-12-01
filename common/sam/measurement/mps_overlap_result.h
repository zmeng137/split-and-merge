#ifndef SAM_MEASUREMENT_MPS_OVERLAP_RESULT_H_
#define SAM_MEASUREMENT_MPS_OVERLAP_RESULT_H_
#include "contracts/sam_types.h"
#include <optional>
#include <string>
namespace sam::measurement {
struct MpsOverlapResult {
  sam::Complex raw_overlap{},norm2_left{},norm2_right{};
  std::optional<sam::Complex> normalized_overlap;
  std::optional<double> normalized_magnitude,error;
  double threshold=1e-13,overshoot_tolerance=1e-13,norm_imag_relative_tolerance=1e-13;
  bool pass=false;
  std::string numerical_status="INVALID";
};
// Preserve raw error (including small negative roundoff). Overshoot beyond the
// independently stated tolerance is invalid and can never pass the threshold.
MpsOverlapResult EvaluateMpsOverlap(sam::Complex raw,sam::Complex left_norm2,sam::Complex right_norm2);
}
#endif
