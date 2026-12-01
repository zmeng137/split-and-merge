#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace sam::local {
// Positive, scaled accumulation (LASSQ form): never obtain a small residual
// from the difference between two large squared norms.
struct ZnResidualProbeScaledNorm {
  long double scale=0,sum=0;
  void Add(long double value){
    if(!std::isfinite(value))throw std::invalid_argument("nonfinite residual probe entry");
    const auto x=std::abs(value);if(!x)return;
    if(scale<x){const auto ratio=scale/x;sum=1+sum*ratio*ratio;scale=x;}
    else {const auto ratio=x/scale;sum+=ratio*ratio;}
  }
  long double Norm() const {return scale*std::sqrt(sum);}
};
inline long double ZnResidualProbeGamma(long double count,long double unit){
  const auto x=count*unit;
  if(!std::isfinite(x)||x<0||x>=.01L)
    throw std::invalid_argument("residual probe arithmetic envelope invalid");
  return x/(1-x);
}
inline std::array<double,2> ZnResidualProbeGaussian(std::uint64_t first,std::uint64_t second){
  // Proper complex N_C(0,1): each Cartesian variance is 1/2. Midpoints are
  // formed in extended precision, including the extreme 53-bit counters.
  constexpr long double denominator=9007199254740992.L;
  const auto uniform=(static_cast<long double>(first>>11)+.5L)/denominator;
  const auto angle=6.283185307179586476925286766559005768L*
      ((static_cast<long double>(second>>11)+.5L)/denominator);
  const auto radius=std::sqrt(-std::log(uniform));
  return {static_cast<double>(radius*std::cos(angle)),static_cast<double>(radius*std::sin(angle))};
}
// For fixed E and s independent proper-complex Gaussian columns,
// Z=||E Omega||F^2/s satisfies P[Z<t||E||F^2] <=
// exp(s*(log(t)+1-t)), 0<t<1. With normalized squared singular values w_i,
// E exp(-lambda*s*Z/||E||F^2)=prod_i(1+lambda*w_i)^(-s)
// <= (1+lambda)^(-s); optimize lambda=1/t-1. This also applies to a
// direct sum of independently probed sectors; spend delta once per trial.
inline long double ZnResidualProbeLowerFactor(std::size_t samples,long double delta){
  if(!samples||!std::isfinite(delta)||delta<=0||delta>=1)
    throw std::invalid_argument("probe samples must be positive and delta in (0,1)");
  const auto target=-std::log(delta)/samples;
  long double low=0,high=target+1;
  // Solve w+exp(-w)-1=target, t=exp(-w), without cancellation near w=0.
  const auto rate=[](long double w){
    if(w>=.125L)return w+std::expm1(-w);
    long double term=w*w/2,sum=term;
    for(int j=3;j<=24;++j){term*=-w/j;sum+=term;}return sum;
  };
  for(int i=0;i<256;++i){const auto middle=(low+high)/2;
    if(middle==low||middle==high)break;
    if(rate(middle)<target)low=middle;else high=middle;
  }
  const auto factor=std::nextafter(std::exp(-high)*
      (1-64*std::numeric_limits<long double>::epsilon()),0.L);
  if(!(factor>0))throw std::invalid_argument("probe confidence factor underflows");
  return factor;
}
inline long double ZnResidualProbeFrobeniusUpper(long double rms,long double roundoff_rms,
    std::size_t samples,long double delta){
  if(!std::isfinite(rms)||!std::isfinite(roundoff_rms)||rms<0||roundoff_rms<0)
    throw std::invalid_argument("invalid residual probe norm");
  const auto upper=(rms+roundoff_rms)/std::sqrt(ZnResidualProbeLowerFactor(samples,delta));
  if(!std::isfinite(upper))throw std::invalid_argument("nonfinite residual probe upper bound");
  return upper;
}
// If ||A-B||/||A|| <= rho and the reference truncation has residual at most
// eta=max(rho,sqrt(physical_tol)), each normalized ray is within asin of
// its residual radius from A. The maximum distance is their chord. The caller
// must establish that reference-residual premise and isometric environments;
// this function does not identify the selected subspace with an exact SVD.
inline long double ZnResidualProbeStateDistance(long double rho,long double physical_tol){
  if(!std::isfinite(rho)||!std::isfinite(physical_tol)||rho<0||physical_tol<0)
    throw std::invalid_argument("invalid residual probe state-distance input");
  const auto reference=std::max(rho,std::sqrt(physical_tol));
  if(reference>=1)return 2;
  if(!reference)return 0;
  return std::min(2.L,std::nextafter(2*std::sin((std::asin(rho)+std::asin(reference))/2)*
      (1+16*std::numeric_limits<long double>::epsilon()),std::numeric_limits<long double>::infinity()));
}
// Forward-error envelope for Y=fl(A Omega), T=fl(Vh Omega), H=fl(Sigma T),
// R=fl(Y-U H). Norm arguments are upper bounds. sv is ||Sigma Vh||F, so
// weighting the rowwise first-product error avoids a sigma_max*sqrt(k) loss.
// Assumes conventional complex128 BLAS, round-to-nearest, no reduced-
// precision products and normal-range arithmetic; not an interval certificate
// for an opaque vendor BLAS. Full dot-product dimensions are n and kept.
inline long double ZnResidualProbeRoundoff(std::size_t n,std::size_t kept,
    long double a,long double u,long double sv,long double omega){
  for(const auto x:{a,u,sv,omega})if(!std::isfinite(x)||x<0)
    throw std::invalid_argument("invalid residual probe roundoff norm");
  const auto unit=std::numeric_limits<double>::epsilon()/2;
  const auto gn=ZnResidualProbeGamma(8*static_cast<long double>(n)+32,unit);
  const auto input=gn*a*omega;
  if(!kept)return input;
  const auto gk=ZnResidualProbeGamma(8*static_cast<long double>(kept)+32,unit);
  const auto projected=sv*omega;
  const auto scale_error=(gn+unit*(1+gn))*projected;
  const auto h_upper=(1+unit)*(1+gn)*projected;
  const auto y_upper=(1+gn)*a*omega;
  const auto error=input+u*scale_error+gk*(u*h_upper+y_upper);
  if(!std::isfinite(error))throw std::invalid_argument("nonfinite residual probe roundoff");
  return error*(1+64*std::numeric_limits<long double>::epsilon());
}
} // namespace sam::local
