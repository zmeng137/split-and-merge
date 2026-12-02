#ifndef SAM_PLATFORM_MPI_DISTRIBUTED_CORE_CONSTRUCTION_PROVIDER_H_
#define SAM_PLATFORM_MPI_DISTRIBUTED_CORE_CONSTRUCTION_PROVIDER_H_

#include "distributed/distributed_core_construction.h"
#include "platform/mpi_collective_transport.h"
#include "platform/mpi_provider_assembly_handle.h"

#include <cstddef>
#include <string>

namespace sam::platform {

/// Immutable qualification evidence and bounded-panel memory policy.
struct MpiCoreConstructionOptions {
  std::string provider_version;
  std::string build_manifest;
  std::string validation_manifest;
  std::size_t max_panel_elements;
  std::size_t safety_reserve_bytes_per_rank;
};

/// Builds the same provider while retaining its shared MPI runtime in a
/// caller-owned assembly handle until a later rank-wide factory agreement.
MpiProviderAssemblyHandle<
    sam::distributed::DistributedCoreConstructionBackend>
BuildMpiDistributedCoreConstructionProviderForAssembly(
    const MpiCollectiveTransport &transport,
    MpiCoreConstructionOptions options);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_MPI_DISTRIBUTED_CORE_CONSTRUCTION_PROVIDER_H_
