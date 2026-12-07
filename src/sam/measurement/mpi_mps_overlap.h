#ifndef SAM_PLATFORM_MPI_MPS_OVERLAP_H_
#define SAM_PLATFORM_MPI_MPS_OVERLAP_H_
#include "measurement/mpi_measurement_backend.h"
namespace sam::platform {
// Collective on comm, including destruction; no state mutations. Ordered
// physical blocks must match, while bond dimensions and gauges may differ.
// Both states must own their resident storage through the supplied same ledger.
// The transfer environment remains distributed; only its final scalar is sent.
sam::Complex ContractMpiMpsOverlap(MPI_Comm,
    const distributed::DistributedBlockMps& bra,
    const distributed::DistributedBlockMps& ket,
    const std::shared_ptr<local::MemoryLedger>&, std::size_t threads,
    measurement::TransferProgressSink progress = {});
}
#endif
