#ifndef SAM_PLATFORM_ZN_INPUT_ROUTE_BUDGET_H_
#define SAM_PLATFORM_ZN_INPUT_ROUTE_BUDGET_H_
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace sam::platform::detail {
// A stage-local cap, not an extra allocation or a replacement for the factor
// budget. Live ledger headroom is applied collectively by the route planner.
// Absent preserves the inherited cap; explicit zero selects conservative I/O.
inline std::size_t ZnInputRouteWorkspaceLimit(const char* text,std::size_t inherited){
  if(!text)return inherited;
  if(!*text)throw std::invalid_argument("empty SAM_ZN_INPUT_ROUTE_WORKSPACE_BYTES");
  std::size_t value=0;
  for(const char* p=text;*p;++p){
    if(*p<'0'||*p>'9')throw std::invalid_argument("invalid SAM_ZN_INPUT_ROUTE_WORKSPACE_BYTES");
    const auto digit=static_cast<std::size_t>(*p-'0');
    if(value>(std::numeric_limits<std::size_t>::max()-digit)/10)
      throw std::invalid_argument("overflow in SAM_ZN_INPUT_ROUTE_WORKSPACE_BYTES");
    value=value*10+digit;
  }
  return std::min(value,inherited);
}
}
#endif
