#ifndef SAM_MPO_MEASUREMENT_NATIVE_PANEL_H_
#define SAM_MPO_MEASUREMENT_NATIVE_PANEL_H_
#include "platform/scalapack_native_gemm.h"
#include <array>
namespace sam::mpo_measurement {
// Collective rectangular copy or accumulation. Both views must be full private
// native allocations on this session and non-overlapping. Only local entries in
// the requested source rectangle are enumerated; scratch is bounded by frame.
// Equal-tile rectangles whose owners agree use direct local column segments.
void RoutePanel(const platform::ScalapackNativeGemm&,
    const platform::NativeGemmMatrixView& source,
    const platform::NativeGemmMatrixView& destination,
    std::array<std::size_t,2> source_origin,
    std::array<std::size_t,2> destination_origin,
    std::array<std::size_t,2> shape,
    std::size_t frame,std::size_t workspace_limit_bytes,bool accumulate,
    platform::NativeTensorStatistics* statistics=nullptr);

enum class PanelRouting { kAllowLocal, kForceRoute };
// Explicit policy for comparing against the general owner route. All ranks
// must request the same policy.
void RoutePanel(const platform::ScalapackNativeGemm&,
    const platform::NativeGemmMatrixView& source,
    const platform::NativeGemmMatrixView& destination,
    std::array<std::size_t,2> source_origin,
    std::array<std::size_t,2> destination_origin,
    std::array<std::size_t,2> shape,
    std::size_t frame,std::size_t workspace_limit_bytes,bool accumulate,
    platform::NativeTensorStatistics* statistics,PanelRouting policy);
}
#endif
