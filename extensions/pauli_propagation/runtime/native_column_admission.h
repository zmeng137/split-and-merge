#ifndef SAM_MPO_MEASUREMENT_NATIVE_COLUMN_ADMISSION_H_
#define SAM_MPO_MEASUREMENT_NATIVE_COLUMN_ADMISSION_H_
#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <optional>

namespace sam::mpo_measurement::admission {
using S=std::size_t;
constexpr S saturated=std::numeric_limits<S>::max();
struct RouteRoom {S frame,extra;};
inline RouteRoom RouteBudget(S limit,S room,S safety) {
  const S usable=room>safety?room-safety:0;
  const S frame=std::min(limit,usable);
  return {frame,usable-frame};
}
// Saturation means that an optional phase cannot be certified. Real tensor
// sizes, route offsets and reservations still use their checked arithmetic.
inline S BoundProduct(std::initializer_list<S> terms) {
  S value=1;
  for(S term:terms) {
    if(term&&value>saturated/term)return saturated;
    value*=term;
  }
  return value;
}
inline S BoundSum(std::initializer_list<S> terms) {
  S value=0;
  for(S term:terms) {
    if(term>saturated-value)return saturated;
    value+=term;
  }
  return value;
}
struct Peak {
  S resident=0,workspace=0,total=0;
  Peak WithLive(S r,S w)const {
    return {BoundSum({resident,r}),BoundSum({workspace,w}),BoundSum({total,r,w})};
  }
  void Include(Peak other) {
    resident=std::max(resident,other.resident);
    workspace=std::max(workspace,other.workspace);
    total=std::max(total,other.total);
  }
  bool Fits(S r,S w,std::optional<S> t)const {
    return resident<saturated&&workspace<saturated&&total<saturated&&
           resident<=r&&workspace<=w&&(!t||total<=*t);
  }
};
inline Peak KernelPhase(S resident,S scratch,S grouped,S prepared) {
  // A grouped resident operator trades space from the same scratch limit.
  const S work=BoundSum({scratch,prepared});
  return {BoundSum({resident,grouped}),work,BoundSum({resident,work})};
}
inline Peak NestedPhases(S copies,S partial,S temporary,S published,S replication_meta,
    S publication_meta,S scratch,S grouped,S prepared) {
  Peak peak=Peak{}.WithLive(copies,BoundSum({replication_meta,scratch}));
  peak.Include(KernelPhase(BoundSum({copies,partial,temporary}),scratch,grouped,prepared));
  peak.Include(Peak{}.WithLive(BoundSum({partial,published}),BoundSum({publication_meta,scratch})));
  return peak;
}
} // namespace sam::mpo_measurement::admission
#endif
