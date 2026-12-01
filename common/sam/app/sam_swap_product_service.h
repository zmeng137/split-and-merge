#ifndef SAM_APP_SAM_SWAP_PRODUCT_SERVICE_H_
#define SAM_APP_SAM_SWAP_PRODUCT_SERVICE_H_
#include "distributed/swap_program.h"
#include "platform/mpi_swap_mps_runtime.h"
#include "platform/mpi_swap_moments.h"
#include <filesystem>
#include <functional>
namespace sam::app {
struct SwapProductOutput {
  std::filesystem::path root;
  std::string input_bytes,plan_bytes,source_commit,executable_sha256,provider_identity;
  platform::SwapMomentOptions moments;
  // Updates a borrowed authenticated placement binding before each operation.
  // It may not change the scientific program or the admitted allocation.
  std::function<void(std::size_t)> before_operation;
  // Verify the published ownership/storage against the frozen resource plan.
  std::function<void()> after_operation;
};
struct SwapProductResult {
  std::size_t completed_steps=0,moment_rows=0;
  double evolution_seconds=0,measurement_seconds=0,record_io_seconds=0;
  double final_export_seconds=0,total_seconds=0;
};
// All ranks call this on the evolution communicator. No state gathering is
// performed: final tensor shards are exported in their existing distribution.
// Fresh output directory only; a failed run retains its partial evidence.
SwapProductResult RunSwapScientificProduct(MPI_Comm,
    const distributed::SwapProgram&,platform::MpiSwapMpsRuntime&,
    const SwapProductOutput&);
// Program has passed the structural launch decoder; shares the numerical body.
SwapProductResult RunDecodedSwapScientificProduct(MPI_Comm,
    const distributed::SwapProgram&,platform::MpiSwapMpsRuntime&,
    const SwapProductOutput&);
}
#endif
