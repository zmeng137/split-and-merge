#ifndef SAM_MPO_MEASUREMENT_NATIVE_LOCAL_ROUTE_H_
#define SAM_MPO_MEASUREMENT_NATIVE_LOCAL_ROUTE_H_
#include "mps/native/native_tensor_route_geometry.h"
#include <cmath>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace sam::mpo_measurement::local_route {
using S=std::size_t;
using Value=platform::ScalapackComplex128;
struct Result {bool nonfinite=false;S decodes=0,threads=1;};
inline S Threads(){
#ifdef _OPENMP
  return static_cast<S>(omp_get_max_threads());
#else
  return 1;
#endif
}
inline S WorkspaceBytes(){
  return local::CheckedAdd({4096,local::CheckedMultiply({Threads()+1,
      sizeof(platform::NativeTensorRouteGeometry)+512})});
}
// Private, disjoint, full matrices. The geometry validates a bijection once;
// independent chunks need neither owner messages nor per-element index arrays.
// The caller pays WorkspaceBytes, validates native views and coordinates errors.
inline Result Tensor(const platform::NativeTensorLayout& source,
    const platform::NativeTensorLayout& target,const Value* input,S ild,Value* output,S old){
  const platform::NativeTensorRouteGeometry prototype(source,target);
  S rows=1,columns=1,target_rows=1;
  for(S a:source.row_axes)rows=local::CheckedMultiply({rows,source.extents[a]});
  for(S a:source.column_axes)columns=local::CheckedMultiply({columns,source.extents[a]});
  for(S a:target.row_axes)target_rows=local::CheckedMultiply({target_rows,target.extents[a]});
  if(ild<rows||old<target_rows||!input||!output)throw local::LocalInputError("invalid local route storage");
  const S count=local::CheckedMultiply({rows,columns});
  constexpr S chunk=16384;
  const S blocks=1+(count-1)/chunk;
  int invalid=0;S decodes=0,threads=1;
#pragma omp parallel if(count>=65536) reduction(|:invalid) reduction(+:decodes)
  {
    auto mapper=prototype;
#ifdef _OPENMP
#pragma omp single
    threads=static_cast<S>(omp_get_num_threads());
#endif
#pragma omp for schedule(static)
    for(S block=0;block<blocks;++block){
      const S first=block*chunk,end=first+std::min(chunk,count-first);
      S r=first%rows,c=first/rows;
      for(S index=first;index<end;++index){
        const auto dest=mapper.Map(r,c);const auto z=input[r+c*ild];
        invalid|=!(std::isfinite(z.real)&&std::isfinite(z.imag));
        output[dest[0]+dest[1]*old]=z;
        if(++r==rows){r=0;++c;}
      }
    }
    decodes+=mapper.decodes();
  }
  return {invalid!=0,decodes,threads};
}
}
#endif
