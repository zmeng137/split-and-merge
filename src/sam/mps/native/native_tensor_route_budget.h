#ifndef SAM_PLATFORM_NATIVE_TENSOR_ROUTE_BUDGET_H_
#define SAM_PLATFORM_NATIVE_TENSOR_ROUTE_BUDGET_H_
#include "linalg/memory_budget.h"
#include "core/local_errors.h"
#include <algorithm>
#include <climits>
namespace sam::platform {
// Explicit authority for standalone tensor routes only. Zero preserves the
// legacy frame; this is never inferred from a profiler's planned peak.
struct NativeTensorRoutePolicy {std::size_t admitted_workspace_bytes=0;};
inline std::size_t NativeTensorRouteWorkspaceBytes(std::size_t frame,std::size_t world){
  if(!frame||!world)throw local::LocalInputError("native route budget has empty frame/world");
  return local::CheckedAdd({local::CheckedMultiply({frame,local::CheckedAdd({56,local::CheckedMultiply({24,world})})}),local::CheckedMultiply({28,world})});
}
struct NativeTensorRoutePlan {
  std::size_t frame=0,receive_capacity=0,workspace_bytes=0;
  bool optimized=false;
};
inline NativeTensorRoutePlan PlanNativeTensorRoute(std::size_t baseline,std::size_t maximum,
    std::size_t sources,std::size_t metadata,std::size_t mapper,std::size_t budget){
  if(!baseline||!sources)throw local::LocalInputError("native route frame/source count is zero");
  NativeTensorRoutePlan out;out.frame=baseline;
  const auto receive_bytes=local::CheckedMultiply({24,sources});
  const auto per=local::CheckedAdd({56,receive_bytes});
  const auto fixed=local::CheckedAdd({metadata,mapper});
  if(!budget||maximum<=baseline||budget<fixed)return out;
  const auto frame=std::min({maximum,(budget-fixed)/per,std::size_t(INT_MAX)/receive_bytes});
  if(frame<=baseline)return out;
  out.frame=frame;out.receive_capacity=local::CheckedMultiply({sources,frame});
  out.workspace_bytes=local::CheckedAdd({fixed,local::CheckedMultiply({frame,per})});
  out.optimized=true;return out;
}
// Out-of-place batch staging and receive window have independent bounds.
// This changes neither the admitted workspace nor the kernel's matrix layout.
inline NativeTensorRoutePlan PlanNativeTensorBatchRoute(std::size_t legacy_frame,
    std::size_t maximum,std::size_t participants,std::size_t fixed,std::size_t budget){
  NativeTensorRoutePlan out;
  if(!legacy_frame||!participants)throw local::LocalInputError("native batch route has empty frame/group");
  if(budget<=fixed||maximum<=legacy_frame)return out;
  const auto available=budget-fixed;
  const auto frame=std::min({maximum,available/2/56,std::size_t(INT_MAX)/24});
  const auto receive=std::min((available-56*frame)/24,std::size_t(INT_MAX)/24);
  if(frame<=legacy_frame||receive<=participants)return out;
  out.frame=frame;out.receive_capacity=receive;
  out.workspace_bytes=local::CheckedAdd({fixed,56*frame,24*receive});
  out.optimized=true;return out;
}
// Common maximum, independent of each participant's private shard size.
inline std::size_t NativeTensorMaximumLocalExtent(std::size_t extent,std::size_t tile,std::size_t processes){
  if(!tile||!processes)throw local::LocalInputError("native route geometry has zero tile/grid");
  const auto blocks=extent/tile;
  return local::CheckedAdd({local::CheckedMultiply({blocks/processes,tile}),
      blocks%processes?tile:extent%tile});
}
}
#endif
