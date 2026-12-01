#ifndef SAM_PLATFORM_NATIVE_CENTER_SCALE_H_
#define SAM_PLATFORM_NATIVE_CENTER_SCALE_H_
#include "local/local_errors.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
namespace sam::platform::detail {
// Private local kernel: the caller owns MPI failure coordination and the
// already-admitted block-cyclic descriptor. No tensor-sized scratch is needed.
inline constexpr std::size_t kNativeCenterScaleChunk=256;
inline std::size_t NativeCenterScaleIndex(std::size_t index,std::size_t tile,
    std::size_t parts,std::size_t coordinate){
  const auto limit=std::numeric_limits<std::size_t>::max();
  const auto block=index/tile,remainder=index%tile;
  if(block>(limit-coordinate)/parts)throw local::LocalInputError("swap center scale index overflow");
  const auto position=block*parts+coordinate;
  if(position>(limit-remainder)/tile)throw local::LocalInputError("swap center scale index overflow");
  return position*tile+remainder;
}
template<class Value>inline void NativeCenterScaleValue(Value& value,double factor){
  value.real*=factor;value.imag*=factor;
  if(!std::isfinite(value.real)||!std::isfinite(value.imag))
    throw local::LocalInputError("swap center scale nonfinite");
}
template<class Value,class Spectrum>void ScaleNativeCenterLocal(Value* data,
    std::size_t storage_elements,std::size_t local_rows,std::size_t local_columns,
    std::size_t leading_dimension,std::size_t tile,std::array<std::size_t,2> grid,
    std::array<std::size_t,2> process,const Spectrum& spectrum,bool rows,long double logarithm){
  if(!local_rows||!local_columns)return;
  if(!data||!tile||!grid[0]||!grid[1]||process[0]>=grid[0]||process[1]>=grid[1]||leading_dimension<local_rows)
    throw local::LocalInputError("swap center scale invalid local descriptor");
  const auto limit=std::numeric_limits<std::size_t>::max();
  if(local_columns-1>(limit-(local_rows-1))/leading_dimension||
      (local_columns-1)*leading_dimension+local_rows-1>=storage_elements)
    throw local::LocalInputError("swap center scale local storage overflow");
  NativeCenterScaleIndex(local_rows-1,tile,grid[0],process[0]);
  NativeCenterScaleIndex(local_columns-1,tile,grid[1],process[1]);
  const auto factor=[&](std::size_t index,std::size_t axis){
    const auto global=NativeCenterScaleIndex(index,tile,grid[axis],process[axis]);
    // Preserve the original log-safe long-double expression and binary64
    // factor rounding; exp(-logarithm)*spectrum can overflow prematurely.
    return static_cast<double>(std::exp(std::log(static_cast<long double>(spectrum.at(global)))-logarithm));
  };
  if(!rows){
    for(std::size_t j=0;j<local_columns;++j){
      const double value=factor(j,1);
      for(std::size_t i=0;i<local_rows;++i)NativeCenterScaleValue(data[j*leading_dimension+i],value);
    }
    return;
  }
  // A fixed 2048-byte stack buffer reuses each row factor over all columns.
  // Each inner run still visits contiguous entries of the column-major data.
  std::array<double,kNativeCenterScaleChunk> factors;
  static_assert(sizeof(factors)==2048);
  for(std::size_t first=0;first<local_rows;){
    const auto count=std::min(kNativeCenterScaleChunk,local_rows-first);
    for(std::size_t i=0;i<count;++i)factors[i]=factor(first+i,0);
    for(std::size_t j=0;j<local_columns;++j)
      for(std::size_t i=0;i<count;++i)NativeCenterScaleValue(data[j*leading_dimension+first+i],factors[i]);
    first+=count;
  }
}
}  // namespace sam::platform::detail
#endif
