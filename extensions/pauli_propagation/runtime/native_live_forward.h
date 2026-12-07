#ifndef SAM_MPO_MEASUREMENT_NATIVE_LIVE_FORWARD_H_
#define SAM_MPO_MEASUREMENT_NATIVE_LIVE_FORWARD_H_
#include "native_live_boundary.h"
#include "native_mps_site_map.h"
#include "symmetry/distributed/scalapack_zn_swap_runtime.h"

namespace sam::mpo_measurement::live {
struct ForwardResult {
  platform::NativeZnSwapState state;
  platform::NativeZnMoments last;
  std::size_t measurements=0;
};
ForwardResult RunForward(const platform::ScalapackNativeGemm&,const distributed::SwapProgram& full,
    const ForwardPlan&,const platform::NativeZnSwapOptions&,const platform::NativeZnSwapObserver&);
MpsSiteMap BindSource(const platform::ScalapackNativeGemm&,const ForwardResult&,
    const distributed::SwapProgram&,const ForwardPlan&,const Sha256Digest& generation,
    const Sha256Digest& instance);
}
#endif
