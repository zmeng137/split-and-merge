#ifndef SAM_PLATFORM_NATIVE_OWNER_WAVES_H_
#define SAM_PLATFORM_NATIVE_OWNER_WAVES_H_

#include "local/local_errors.h"
#include <algorithm>
#include <cstddef>
#include <vector>

namespace sam::platform {
// Each item may represent a complete ordered block gate chain. Do not split
// independent chains at the original circuit wave boundaries.
// Distinct disjoint communicators may progress together. Identical memberships
// execute in the same local order; partially overlapping memberships require a
// world boundary so no rank can wait in a different group's collective.
inline std::vector<std::vector<std::size_t>> PlanNativeOwnerWaves(
    const std::vector<std::vector<std::size_t>>& owners) {
  std::vector<std::vector<std::size_t>> result;
  for(std::size_t i=0;i<owners.size();++i) {
    const auto& current=owners[i];
    if(current.empty()||!std::is_sorted(current.begin(),current.end())||
       std::adjacent_find(current.begin(),current.end())!=current.end())
      throw local::LocalInputError("native owner membership must be sorted and unique");
    bool conflict=false;
    if(!result.empty())for(auto previous:result.back()) {
      const auto& other=owners[previous];
      if(current==other)continue;
      auto a=current.begin(),b=other.begin();
      while(a!=current.end()&&b!=other.end()) {
        if(*a==*b){conflict=true;break;}
        if(*a<*b)++a;else ++b;
      }
      if(conflict)break;
    }
    if(result.empty()||conflict)result.emplace_back();
    result.back().push_back(i);
  }
  return result;
}
}  // namespace sam::platform
#endif
