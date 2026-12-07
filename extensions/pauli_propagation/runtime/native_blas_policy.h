#ifndef SAM_MPO_MEASUREMENT_NATIVE_BLAS_POLICY_H_
#define SAM_MPO_MEASUREMENT_NATIVE_BLAS_POLICY_H_
#include "platforms/lingsheng/thread_policy.h"

// This is a build/provider choice, not an architecture guess. A missing or
// incompatible linked setter/getter is an error; never silently fall back.
#ifndef SAM_MPO_BLAS_OPENBLAS
#define SAM_MPO_BLAS_OPENBLAS 0
#endif
#if SAM_MPO_BLAS_OPENBLAS != 0 && SAM_MPO_BLAS_OPENBLAS != 1
#error "SAM_MPO_BLAS_OPENBLAS must be 0 (KML) or 1 (OpenBLAS)"
#endif

namespace sam::mpo_measurement::blas_policy {
inline constexpr sam::lingsheng::BlasThreadApi Api() noexcept {
  return SAM_MPO_BLAS_OPENBLAS ? sam::lingsheng::BlasThreadApi::kOpenBlas :
                                sam::lingsheng::BlasThreadApi::kKml;
}
inline constexpr const char* Name() noexcept {return SAM_MPO_BLAS_OPENBLAS ? "openblas" : "kml";}
inline std::unique_ptr<sam::lingsheng::ScopedThreadPolicy> Apply(std::uint64_t threads) {
  return sam::lingsheng::ApplyThreadPolicy(Api(),threads);
}
}  // namespace sam::mpo_measurement::blas_policy
#endif
