#ifndef SAM_PLATFORM_MPI_DISTRIBUTED_CHECKPOINT_IO_H_
#define SAM_PLATFORM_MPI_DISTRIBUTED_CHECKPOINT_IO_H_

#include "distributed/distributed_checkpoint_io.h"
#include "distributed/process_group_placement.h"

#include <mpi.h>

#include <cstddef>
#include <filesystem>
#include <memory>

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

namespace sam::platform {

/// Selects only the payload writer; canonical bytes and publication are shared.
enum class CheckpointPayloadBackend { kMpiIo, kPosix };

/// Planned qualification and authorized complete-context execution must test
/// and use the same payload writer. Legacy callers retain the MPI-I/O default.
inline constexpr CheckpointPayloadBackend kCompleteProductCheckpointPayloadBackend =
    CheckpointPayloadBackend::kPosix;

#if defined(SAM_STAGE3C_MPI_CHECKPOINT_TEST_HOOKS) && \
    SAM_STAGE3C_MPI_CHECKPOINT_TEST_HOOKS == 1
namespace detail {
struct MpiCheckpointByteRange {
  std::uint64_t byte_offset;
  std::size_t byte_count;
};

std::uint64_t MpiCheckpointByteRangeCount(
    std::uint64_t total_bytes, std::size_t maximum_mpi_byte_count);
MpiCheckpointByteRange BuildMpiCheckpointByteRange(
    std::uint64_t total_bytes, std::size_t maximum_mpi_byte_count,
    std::uint64_t ordinal);
}  // namespace detail
#endif

namespace detail {
bool MpiCheckpointParentSupportsFormalDurability(
    const std::filesystem::path &parent) noexcept;
}  // namespace detail

/// Builds a shared-filesystem checkpoint adapter for one MPI process group.
///
/// Every world rank calls the factory in the same order. Members receive an
/// adapter owning one derived communicator; nonmembers receive nullptr. The
/// adapter must be destroyed collectively before `MPI_Finalize`.
/// Payload backend selection must agree on every world rank before file opens.
/// POSIX changes only payload IO; request identity and canonical bytes are stable.
std::unique_ptr<sam::distributed::DistributedCheckpointIo>
BuildMpiDistributedCheckpointIo(
    MPI_Comm world,
    const sam::distributed::ProcessGroupPlacement &placement,
    std::filesystem::path final_path,
    std::size_t maximum_mpi_byte_count,
    sam::benchmark::PerformanceProfileRecorder *performance_profile =
        nullptr,
    CheckpointPayloadBackend payload_backend = CheckpointPayloadBackend::kMpiIo);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_MPI_DISTRIBUTED_CHECKPOINT_IO_H_
