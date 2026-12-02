#ifndef SAM_PLATFORM_SCALAPACK_DISTRIBUTED_ORTHOGONALIZATION_PROVIDER_H_
#define SAM_PLATFORM_SCALAPACK_DISTRIBUTED_ORTHOGONALIZATION_PROVIDER_H_

#include "distributed/distributed_orthogonalization.h"
#include "platform/mpi_collective_transport.h"
#include "platform/mpi_provider_assembly_handle.h"

#include <cstddef>
#include <string>

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

namespace sam::platform {

/// Immutable platform evidence and rank-local reserve for QR/LQ and apply.
struct ScalapackOrthogonalizationOptions {
  std::string provider_version;
  std::string build_manifest;
  std::string validation_manifest;
  std::size_t safety_reserve_bytes_per_rank;
  sam::benchmark::PerformanceProfileRecorder *performance_profile = nullptr;
};

/// Builds the same provider while retaining its shared MPI runtime through a
/// later fallible owning-factory assembly and rank-wide status agreement.
MpiProviderAssemblyHandle<
    sam::distributed::DistributedOrthogonalizationBackend>
BuildNetlibScalapackDistributedOrthogonalizationBackendForAssembly(
    const MpiCollectiveTransport &transport,
    ScalapackOrthogonalizationOptions options);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_SCALAPACK_DISTRIBUTED_ORTHOGONALIZATION_PROVIDER_H_
