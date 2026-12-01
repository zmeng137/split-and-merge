#ifndef SAM_PLATFORM_MPI_NATIVE_CONTAINED_LAYER_H_
#define SAM_PLATFORM_MPI_NATIVE_CONTAINED_LAYER_H_
#include "distributed/distributed_layer_executor.h"
#include <mpi.h>
#include <array>
#include <vector>
namespace sam::platform {
// A current per-operation authority. Destruction restores the actual thread
// policy before a different (possibly overlapping) owner group executes.
class NativeContainedGroupActivation {
 public:
  virtual ~NativeContainedGroupActivation() = default;
};
class NativeContainedGroupContext {
 public:
  virtual ~NativeContainedGroupContext() = default;
  // Group collective. Agree local preparation failures before other collectives.
  virtual std::unique_ptr<NativeContainedGroupActivation> Activate() = 0;
};
class NativeContainedGroupPolicy {
 public:
  virtual ~NativeContainedGroupPolicy() = default;
  // Metadata only, called inside world-agreed preparation. Include zero-work
  // members of a frozen owner pool without changing formal shard ownership.
  virtual std::vector<std::size_t> SelectOwners(
      const sam::distributed::DistributedBlockMps&, std::size_t,
      const std::vector<std::size_t>& actual_owners) { return actual_owners; }
  // World collective; nonmembers return nullptr. Context owns every backend,
  // placement and transport referred to by its current-runtime binding.
  virtual std::shared_ptr<NativeContainedGroupContext> Prepare(
      MPI_Comm world, const std::vector<std::size_t>& owners,
      std::array<std::size_t,2> grid, std::size_t tile, std::uint64_t scope,
      sam::distributed::CollectiveTransport& world_transport,
      const std::shared_ptr<sam::local::MemoryLedger>& ledger,
      std::size_t requested_threads=0) = 0;
};
// Duplicates communicator collectively. Its logical rank ordering must match
// formal state and transport; the returned executor must die before MPI_Finalize.
std::shared_ptr<sam::distributed::NativeContainedLayerExecutor>
BuildMpiNativeContainedLayerExecutor(MPI_Comm communicator,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger,
    std::size_t frame_elements, std::size_t default_tile,
    std::shared_ptr<NativeContainedGroupPolicy> policy = nullptr);
}
#endif
