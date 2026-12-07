#ifndef SAM_PLATFORM_BOUNDED_TRANSPOSE_H_
#define SAM_PLATFORM_BOUNDED_TRANSPOSE_H_
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace sam::platform::bounded_transpose {
using Size=std::size_t;
inline void Require(bool value,const char* message) {
  if(!value)throw std::runtime_error(message);
}
inline Size Product(Size a,Size b) {
  Require(!b || a<=std::numeric_limits<Size>::max()/b,"transpose size overflow");
  return a*b;
}
inline Size Round(Size n,Size tile) {
  Require(tile>0,"zero transpose tile");
  const Size q=n/tile+(n%tile!=0);
  return Product(q,tile);
}
struct TransposePlan {Size rows,columns,limit,maximum_bytes;};
inline TransposePlan Plan(Size m,Size n,Size tile,Size workspace) {
  const Size imax=static_cast<Size>(std::numeric_limits<int>::max());
  Require(m && n && m<=imax && n<=imax && tile && tile<=imax,
          "invalid LP64 transpose dimensions");
  Require(workspace && workspace!=std::numeric_limits<Size>::max(),
          "transpose requires finite workspace");
  const Size limit=std::min(workspace,imax);
  const Size cells=limit/32;
  Require(tile<=cells/tile,"transpose tile exceeds safe buffer limit");
  Size mr=Round(m,tile),nr=Round(n,tile);
  if(mr>cells/nr) {
    // Preserve the shorter dimension where possible; split long strips.
    if(mr<=nr) {
      mr=std::min(mr,(cells/tile/tile)*tile);
      nr=(cells/mr/tile)*tile;
    } else {
      nr=std::min(nr,(cells/tile/tile)*tile);
      mr=(cells/nr/tile)*tile;
    }
  }
  const Size bytes=Product(Product(mr,nr),32);
  Require(mr && nr && bytes<=limit,"transpose panel violates buffer limit");
  return {std::min(m,mr),std::min(n,nr),limit,bytes};
}
template<class Call>
Size Dispatch(Size m,Size n,Size tile,Size workspace,Call call) {
  const auto plan=Plan(m,n,tile,workspace);
  Size calls=0;
  for(Size j=0;j<n;) {
    const Size nc=std::min(plan.columns,n-j);
    for(Size i=0;i<m;) {
      const Size mc=std::min(plan.rows,m-i);
      const Size bytes=Product(Product(Round(mc,tile),Round(nc,tile)),32);
      Require(bytes<=plan.limit,"unsafe transpose call");
      // Output B(i,j) receives input A(j,i). All indices are one based.
      call(static_cast<int>(mc),static_cast<int>(nc),static_cast<int>(j+1),
           static_cast<int>(i+1),static_cast<int>(i+1),static_cast<int>(j+1));
      ++calls;i+=mc;
    }
    j+=nc;
  }
  return calls;
}
}
#endif
