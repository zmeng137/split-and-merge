#ifndef SAM_PLATFORM_NATIVE_GATE_LAYOUT_POLICY_H_
#define SAM_PLATFORM_NATIVE_GATE_LAYOUT_POLICY_H_
#include "local/local_errors.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <tuple>

namespace sam::platform {
inline constexpr std::size_t kNativeGateLayoutCacheEntries=128;
inline constexpr std::size_t kNativeGateLayoutCacheBytes=std::size_t{4}<<20;
struct NativeGateShape {
  std::uint64_t rows=0,columns=0;
  unsigned bond_mask=0,physical_rows=0;
  std::uint64_t maximum_local_elements=0,panel_count=0;
};
// Shared by runtime and frozen memory admission. First bound worst-rank NUMROC
// storage to within 1/64 of the minimum legal allocation, then minimize panel
// collective work inside that envelope. Admission charges the selected actual
// allocation; this preference never enlarges the caller's memory budget.
inline NativeGateShape PlanNativeBinaryGateShape(std::uint64_t left,
    std::uint64_t right,unsigned bits,unsigned active,std::uint64_t tile,
    std::array<std::uint64_t,2> grid,std::uint64_t column_limit=2147483647,
    bool storage_only_legacy=false) {
  if(!left||!right||!tile||!grid[0]||!grid[1]||bits<active||bits>62||
      (active!=1&&active!=2)||!column_limit||column_limit>2147483647)
    throw local::LocalInputError("invalid native gate shape policy");
  NativeGateShape best;
  std::uint64_t best_local=std::numeric_limits<std::uint64_t>::max();
  const auto maximum_axis=[&](std::uint64_t n,std::uint64_t p){
    const auto base=(n/tile/p)*tile;
    return base+std::min(tile,n-base*p);
  };
  // Two metadata-only passes avoid allocating a candidate list.
  const auto gate=std::uint64_t{1}<<active;
  const auto gcd=[](std::uint64_t a,std::uint64_t b){while(b){const auto r=a%b;a=b;b=r;}return a;};
  if(tile>2147483647)throw local::LocalInputError("native gate tile exceeds LP64");
  const auto panel=tile/gcd(tile,gate)*gate;
  std::uint64_t minimum_local=best_local;
  for(unsigned pass=0;pass<2;++pass)
  for(unsigned mask=0;mask<4;++mask)for(unsigned count=0;count<=bits-active;++count){
    std::uint64_t m=std::uint64_t{1}<<(active+count),n=std::uint64_t{1}<<(bits-active-count);
    bool valid=m<=2147483647&&n<=column_limit;
    for(unsigned bond=0;bond<2&&valid;++bond){
      const auto extent=bond?right:left;
      auto& value=(mask&(1U<<bond))?m:n;
      const auto limit=(mask&(1U<<bond))?std::uint64_t{2147483647}:column_limit;
      if(value>limit/extent)valid=false;else value*=extent;
    }
    if(!valid)continue;
    const auto local=maximum_axis(m,grid[0])*maximum_axis(n,grid[1]);
    if(!pass){minimum_local=std::min(minimum_local,local);continue;}
    if(local>minimum_local+(storage_only_legacy?0:minimum_local/64))continue;
    const auto panels=(m+panel-1)/panel;
    if(!best.rows||std::tie(panels,local,m)<std::tie(best.panel_count,best_local,best.rows)){
      best={m,n,mask,count,local,panels};best_local=local;
    }
  }
  if(!best.rows)throw local::ResourceLimit("native gate tensor has no legal LP64 axis partition");
  return best;
}
} // namespace sam::platform
#endif
