#ifndef SAM_PLATFORM_SHARED_FILESYSTEM_QUALIFICATION_H_
#define SAM_PLATFORM_SHARED_FILESYSTEM_QUALIFICATION_H_

#include "distributed/process_group_placement.h"
#include "platform/complete_product_platform_context.h"
#include "platform/mpi_distributed_checkpoint_io.h"

#include <mpi.h>

#include <cstddef>
#include <filesystem>

namespace sam::platform {

/// Qualifies one exact four-rank, two-node shared filesystem checkpoint path.
///
/// Every rank in `world` must call this function collectively. The placement
/// must enumerate exactly those four ranks, with two ranks on each of two
/// nodes. `final_path` must not exist. On success the published 32-byte probe
/// remains at `final_path` as the durable publication/resume witness.
///
/// @throws sam::local::LocalInputError when the communicator or placement is
/// not the exact qualified topology, or when checkpoint I/O is unavailable.
CompleteProductPlatformSharedFilesystemInput QualifySharedFilesystem(
    MPI_Comm world, const sam::distributed::ProcessGroupPlacement &placement,
    const std::filesystem::path &final_path,
    std::size_t maximum_mpi_byte_count);

/// Explicit expected topology. Placement must contain every communicator rank.
/// Physical node identities must come from validated live resource discovery;
/// this I/O helper does not independently discover scheduler allocation facts.
struct SharedFilesystemQualificationTopology final {
  std::size_t node_count;
  std::size_t ranks_per_node;
};

CompleteProductPlatformSharedFilesystemInput QualifySharedFilesystem(
    MPI_Comm world, const sam::distributed::ProcessGroupPlacement &placement,
    const std::filesystem::path &final_path,
    std::size_t maximum_mpi_byte_count,
    SharedFilesystemQualificationTopology topology,
    CheckpointPayloadBackend payload_backend = CheckpointPayloadBackend::kMpiIo);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_SHARED_FILESYSTEM_QUALIFICATION_H_
