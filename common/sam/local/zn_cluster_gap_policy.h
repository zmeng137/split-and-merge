#pragma once
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace sam::local {
// This scales the grouping margin only. It never reduces measured residuals
// or the 2*epsilon separation requirement of the uniqueness certificate.
inline bool ValidZnClusterGapMultiplier(double value){
  return std::isfinite(value)&&value>=1&&value<=64;
}
inline double ParseZnClusterGapMultiplier(const char* text,double fallback){
  if(!ValidZnClusterGapMultiplier(fallback))
    throw std::invalid_argument("invalid default Zn cluster gap multiplier");
  if(!text)return fallback;
  std::size_t length=0;
  for(const char* p=text;*p;++p)
    if(++length>64||std::isspace(static_cast<unsigned char>(*p)))
      throw std::invalid_argument("invalid SAM_ZN_SVD_CLUSTER_GAP_MULTIPLIER syntax");
  if(!length)throw std::invalid_argument("empty SAM_ZN_SVD_CLUSTER_GAP_MULTIPLIER");
  errno=0;char* end=nullptr;const double value=std::strtod(text,&end);
  if(errno==ERANGE||!end||*end||!ValidZnClusterGapMultiplier(value))
    throw std::invalid_argument("SAM_ZN_SVD_CLUSTER_GAP_MULTIPLIER must be finite in [1,64]");
  return value;
}
} // namespace sam::local
