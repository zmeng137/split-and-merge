#ifndef SAM_PLATFORM_MPI_MEASUREMENT_BACKEND_H_
#define SAM_PLATFORM_MPI_MEASUREMENT_BACKEND_H_
#include "measurement/distributed_transfer.h"
#include <mpi.h>
namespace sam::platform {
// All methods and destruction are collective and run on the MPI caller thread.
std::shared_ptr<measurement::TransferBackend> BuildMpiMeasurementBackend(
    MPI_Comm, const distributed::DistributedBlockMps&,
    const std::shared_ptr<local::MemoryLedger>&, std::size_t threads,
    measurement::TransferProgressSink progress = {});
}
#endif
