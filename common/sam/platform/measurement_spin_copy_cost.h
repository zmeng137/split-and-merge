#ifndef SAM_PLATFORM_MEASUREMENT_SPIN_COPY_COST_H_
#define SAM_PLATFORM_MEASUREMENT_SPIN_COPY_COST_H_
#include <cstddef>
namespace sam::platform::detail {
inline std::size_t SpinPackedHalves(bool gram,std::size_t cross,std::size_t diagonal){
  const auto count=[](std::size_t mask){std::size_t n=0;for(;mask;mask&=mask-1)++n;return n;};
  return 2*std::size_t(gram)+count(cross|diagonal)+count(cross);
}
}
#endif
