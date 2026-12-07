#pragma once
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sam::mpo_measurement::inverse {
using S = std::size_t;
using C = std::complex<double>;
inline constexpr double kAbsoluteThreshold = 1e-13;

inline C NormalizedPauli(unsigned label,S out,S in) {
  if (label>3 || out>1 || in>1) throw std::invalid_argument("invalid Pauli component");
  const double scale=1./std::sqrt(2.);
  switch(label) {
    case 0: return out==in ? scale : 0.;
    case 1: return out!=in ? scale : 0.;
    case 2: return out==in ? C{} : C(0,out ? scale : -scale);
    default: return out==in ? (out ? -scale : scale) : 0.;
  }
}
inline std::pair<std::vector<C>,std::vector<C>> ConjugationLegs(S arity,const std::vector<C>& forward) {
  if(arity!=1 && arity!=2) throw std::invalid_argument("invalid physical gate arity");
  const S d=S(1)<<arity;
  if(forward.size()!=d*d) throw std::invalid_argument("invalid physical gate matrix");
  std::vector<C> row(d*d),col(d*d);
  for(S j=0;j<d;++j) for(S i=0;i<d;++i) {
    const auto entry=forward[i*d+j];
    if(!std::isfinite(entry.real()) || !std::isfinite(entry.imag()))
      throw std::invalid_argument("nonfinite physical gate");
    row[j*d+i]=std::conj(entry);
    col[j*d+i]=entry;
  }
  return {std::move(row),std::move(col)};
}
struct SpectrumSelection {
  S kept=0;
  double smallest_kept=0.,first_discarded=0.,discarded_l2=0.;
};
inline SpectrumSelection SelectSpectrum(const std::vector<double>& spectrum) {
  SpectrumSelection result;
  double prev=std::numeric_limits<double>::infinity();
  for(double s:spectrum) {
    if(!std::isfinite(s) || s<0 || s>prev) throw std::invalid_argument("invalid singular spectrum");
    if(s>kAbsoluteThreshold) {++result.kept; result.smallest_kept=s;}
    else result.discarded_l2=std::hypot(result.discarded_l2,s);
    prev=s;
  }
  if(!result.kept) throw std::invalid_argument("empty retained singular spectrum");
  if(result.kept<spectrum.size()) result.first_discarded=spectrum[result.kept];
  return result;
}
inline S AddRoutingCuts(S count,S distance) {
  const auto limit=std::numeric_limits<S>::max();
  if(!distance) throw std::invalid_argument("identical pair endpoints");
  if(distance-1>limit-distance || distance+(distance-1)>limit-count)
    throw std::overflow_error("operator cut capacity overflow");
  return count+distance+(distance-1);
}
template<class Receipt>
inline S ReceiptBytes(S count) {
  if(count>std::numeric_limits<S>::max()/sizeof(Receipt))
    throw std::overflow_error("operator cut array byte count overflow");
  return count*sizeof(Receipt);
}
}
