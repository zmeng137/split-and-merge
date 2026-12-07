#ifndef SAM_MPO_MEASUREMENT_NATIVE_PARALLEL_WORK_H_
#define SAM_MPO_MEASUREMENT_NATIVE_PARALLEL_WORK_H_
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
namespace sam::mpo_measurement::parallel_work {
using S=std::size_t;
// Bounded work chunks, independent of lattice, process count and Dmax.
constexpr S grain=65536;
inline S Count(S n){return n?1+(n-1)/grain:0;}
inline std::pair<S,S> Span(S n,S i){const S first=i*grain;return {first,first+std::min(grain,n-first)};}
template<class F> void Chunks(S chunks,F work){
  int failed=0;
#pragma omp parallel for schedule(static) if(chunks>1) reduction(|:failed)
  for(S i=0;i<chunks;++i){try{work(i);}catch(...){failed=1;}}
  // Error coordination belongs to the caller, after all workers have joined.
  if(failed)throw std::runtime_error("MPO parallel local work rejected");
}
template<class Value> bool Finite(const Value* data,S ld,S row0,S row1,S col0,S col1){
  if(row1<row0||col1<col0||row1>ld)throw std::invalid_argument("finite scan bounds");
  const S rows=row1-row0,cols=col1-col0;
  if(rows&&cols>std::numeric_limits<S>::max()/rows)throw std::overflow_error("finite scan count");
  const S count=rows*cols,chunks=Count(count);
  int invalid=0;
#pragma omp parallel for schedule(static) if(chunks>1) reduction(|:invalid)
  for(S chunk=0;chunk<chunks;++chunk){
    const auto span=Span(count,chunk);
    for(S at=span.first;at<span.second;){
      const S j=at/rows,i=at%rows,run=std::min(rows-i,span.second-at);
      const auto* begin=data+(col0+j)*ld+row0+i;
      for(S k=0;k<run;++k)invalid|=!(std::isfinite(begin[k].real)&&std::isfinite(begin[k].imag));
      at+=run;
    }
  }
  return !invalid;
}
}
#endif
