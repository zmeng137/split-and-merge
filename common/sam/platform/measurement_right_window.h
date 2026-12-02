#ifndef SAM_PLATFORM_MEASUREMENT_RIGHT_WINDOW_H_
#define SAM_PLATFORM_MEASUREMENT_RIGHT_WINDOW_H_
#include <algorithm>
#include <climits>
#include <cstddef>
#include <initializer_list>

namespace sam::platform::detail {
struct RightWindowBudget {std::size_t count,library_bytes;};
// Private, allocation-free admission for terminal A*A^H. The caller supplies
// the actual session's padded local storage; grid and tile stay fixed, so cost
// is monotone. No tensor values or source ownership are inspected here.
template<class Storage>
RightWindowBudget PlanRightWindow(std::size_t l,std::size_t d,std::size_t fallback,
    std::size_t block,std::size_t available,std::size_t fixed,Storage storage,
    std::size_t source_copies=1,std::size_t result_copies=1){
  using S=std::size_t;RightWindowBudget result{fallback,0};
  if(!l||l>S(INT_MAX)||!d||(d&(d-1))||!fallback||fallback>=d||
      !block||block>S(INT_MAX)||!source_copies||!result_copies)return result;
  const S limit=std::min(d,S(INT_MAX)/l);
  for(S panel=fallback;panel<=limit/2;){
    panel*=2;S remaining=available/2;
    const auto charge=[&](std::initializer_list<S> factors){
      S bytes=1;for(S factor:factors){if(factor&&bytes>remaining/factor)return false;bytes*=factor;}
      remaining-=bytes;return true;
    };
    // Half of headroom remains available for fan-in/fan-out Route frames and
    // provider variability. Result ownership reconstruction is conservatively
    // counted on every rank even though only the owner holds it.
    if(!charge({fixed})||!charge({storage(l,panel),16,source_copies})||
        !charge({storage(l,l),16,result_copies})||!charge({l,l,16}))break;
    // Conservative PBLAS panel allowance, using PILAENV's algorithmic block,
    // not the matrix descriptor tile. The caller reserves these bytes in the
    // ledger, so routing cannot consume the allowance before GEMM starts.
    const S before=remaining;
    if(!charge({64,block,l})||!charge({64,block,l})||!charge({64,block,panel}))break;
    result={panel,before-remaining};
  }
  return result;
}
}  // namespace sam::platform::detail
#endif
