#ifndef SAM_BENCHMARK_ZN_MATCHED_RESUME_H_
#define SAM_BENCHMARK_ZN_MATCHED_RESUME_H_
#include "symmetry/distributed/scalapack_zn_state_io.h"
#include "symmetry/distributed/scalapack_zn_swap_runtime.h"

namespace sam::benchmark {
struct ZnMatchedResumeRequest {
  std::filesystem::path state_root,program_path;
  std::string manifest_sha256;
  std::size_t metadata_budget_bytes=32U<<20;
  std::size_t io_frame_elements=4096;
};
// Numerical algorithm settings recorded by the benchmark writer. Execution
// geometry, thread counts, route workspace and packing/cache choices can vary.
torus::Json ZnMatchedNumericsPolicy();
// Versioned numerical compatibility across production performance builds.
torus::Json ZnCheckpointNumericsPolicy();
std::size_t ZnResumeMaxFrameElements(std::size_t target_ranks);

// Collective on the target parent session. The target is already authenticated
// by its caller. A same-duration target is allowed for storage controls.
// The returned candidate owns its target allocations, with no normalization,
// Lambda insertion or numerical conversion apart from decoding IEEE binary64.
platform::NativeZnSwapContinuation ReadZnMatchedState(
    const platform::ScalapackNativeGemm&,const distributed::SwapProgram& target,
    const platform::NativeZnStateExportContext& target_context,
    const ZnMatchedResumeRequest&,std::size_t target_tile);
} // namespace sam::benchmark
#endif
