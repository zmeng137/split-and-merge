#ifndef SAM_PLATFORM_MEASUREMENT_GROUP_SOURCE_H_
#define SAM_PLATFORM_MEASUREMENT_GROUP_SOURCE_H_
#include "contracts/sam_types.h"
#include "local/memory_budget.h"
#include "local/local_errors.h"
#include "platform/scalapack_native_tensor.h"
#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

namespace sam::platform {
// Borrowed column-sharded tensor of exactly one block, flattened [physical]
// by [left,right] on a 1 x size grid. Its following Schmidt factor is applied
// once. The original formal state retains its world communicator and storage.
struct MeasurementGroupSource {
  using S=std::size_t;
  S block=0,left=0,rank=0,size=0,columns=0;
  const NativeDistributedTensor* tensor=nullptr;
  bool weighted=true;
  // All original data owners belong to this group; use their existing shards
  // instead of allocating and redistributing a complete block cache.
  bool original=false;
  template<class Consume> S Visit(S physical,S right,S start,S count,S flip,
      bool read,Consume consume,S offset=0,S maximum=std::numeric_limits<S>::max())const {
    if(!tensor||!left||!size||!physical||!right||!count)
      throw local::InternalFault("measurement group source is not bound");
    const S physical_begin=(start^flip)&~(count-1);
    const S total=local::CheckedMultiply({count,columns});
    const S skip=std::min(offset,total),take=std::min(maximum,total-skip);
    if(read)for(S at=0;at<take;++at){const S ordinal=skip+at;
      const S column=ordinal/count,p=physical_begin+ordinal%count;
      const S tile=tensor->layout.tile;
      const S global_column=(column/tile*size+rank)*tile+column%tile;
      const S i=global_column/right,j=global_column%right;
      const S index=(i*physical+p)*right+j;
      const auto value=tensor->matrix.data[column*tensor->matrix.leading_dimension+p];
      consume(at,index,sam::Complex(value.real,value.imag));
    }
    return take;
  }
};
} // namespace sam::platform
#endif
