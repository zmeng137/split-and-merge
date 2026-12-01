#pragma once
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace sam::local {
// Distance between two normalized outputs lies in [0,2]. This is a bound on
// one truncated output, not a physical discarded-weight or trajectory budget.
inline bool ValidZnSvdDistanceLimit(double value) {
  return std::isfinite(value)&&value>0&&value<=2;
}
inline double ParseZnSvdDistanceLimit(const char* text,double fallback) {
  if(!ValidZnSvdDistanceLimit(fallback))throw std::invalid_argument("invalid default Zn SVD state-distance limit");
  if(!text)return fallback;
  std::size_t length=0;
  for(const char* p=text;*p;++p){
    if(++length>64||std::isspace(static_cast<unsigned char>(*p)))
      throw std::invalid_argument("invalid SAM_ZN_SVD_STATE_DISTANCE_TOL syntax");
  }
  if(!length)throw std::invalid_argument("empty SAM_ZN_SVD_STATE_DISTANCE_TOL");
  errno=0;char* end=nullptr;const double value=std::strtod(text,&end);
  if(errno==ERANGE||!end||*end||!ValidZnSvdDistanceLimit(value))
    throw std::invalid_argument("SAM_ZN_SVD_STATE_DISTANCE_TOL must be finite in (0,2]");
  return value;
}
} // namespace sam::local
