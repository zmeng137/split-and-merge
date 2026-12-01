#ifndef SAM_PLATFORM_SCALAPACK_CORE_ROUTE_WORKSPACE_H_
#define SAM_PLATFORM_SCALAPACK_CORE_ROUTE_WORKSPACE_H_

#include "local/local_errors.h"
#include "local/memory_budget.h"
#include "platform/scalapack_block_cyclic_layout.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace sam::platform {
inline constexpr std::size_t kNativeCoreSvdRouteFrameElements=4096;
inline constexpr std::size_t kNativeCoreSvdRouteEntryBytes=2*sizeof(std::uint64_t)+sizeof(ScalapackComplex128);
struct NativeCoreRouteWorkspace { std::size_t frame_elements=0,operation_bytes=0; };
// Shared by the actual route and optional projected-subgroup admission.
// The operation cap excludes separately live subgroup order/safety leases.
inline NativeCoreRouteWorkspace PlanNativeCoreRouteWorkspace(std::size_t ranks,std::size_t workspace_limit){
  using local::CheckedAdd;using local::CheckedMultiply;
  if(!ranks)throw std::invalid_argument("native core route requires ranks");
  const auto metadata=CheckedMultiply({5,ranks,sizeof(int)});
  const auto per_frame=CheckedMultiply({CheckedAdd({ranks,1}),kNativeCoreSvdRouteEntryBytes});
  if(workspace_limit<CheckedAdd({metadata,per_frame}))
    throw local::LocalInputError("native core route workspace cannot hold one frame");
  const auto frame=std::min(kNativeCoreSvdRouteFrameElements,(workspace_limit-metadata)/per_frame);
  if(CheckedMultiply({frame,ranks,kNativeCoreSvdRouteEntryBytes})>std::size_t(std::numeric_limits<int>::max()))
    throw local::LocalInputError("native core route frame exceeds MPI count");
  return {frame,CheckedAdd({metadata,CheckedMultiply({frame,per_frame})})};
}
}  // namespace sam::platform
#endif
