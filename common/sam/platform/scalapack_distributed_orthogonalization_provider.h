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

#if defined(SAM_STAGE4_SCALAPACK_ORTH_TEST_HOOKS) && \
    SAM_STAGE4_SCALAPACK_ORTH_TEST_HOOKS == 1
namespace detail {
class ScalapackOrthogonalizationTestPeer;
}
#endif

/// Immutable platform evidence and rank-local reserve for QR/LQ and apply.
struct ScalapackOrthogonalizationOptions {
  std::string provider_version;
  std::string build_manifest;
  std::string validation_manifest;
  std::size_t safety_reserve_bytes_per_rank;
  sam::benchmark::PerformanceProfileRecorder *performance_profile = nullptr;
};

/// Builds a verified Netlib-compatible ScaLAPACK QR/LQ backend.
///
/// Every process-group member must call this factory in the same order. The
/// backend duplicates and owns the transport communicator and therefore must
/// be destroyed before MPI_Finalize. Evidence strings are qualification
/// inputs; this function does not infer a platform from host or vendor names.
sam::distributed::DistributedOrthogonalizationBackend
BuildNetlibScalapackDistributedOrthogonalizationBackend(
    const MpiCollectiveTransport &transport,
    ScalapackOrthogonalizationOptions options);

/// Builds the same provider while retaining its shared MPI runtime through a
/// later fallible owning-factory assembly and rank-wide status agreement.
MpiProviderAssemblyHandle<
    sam::distributed::DistributedOrthogonalizationBackend>
BuildNetlibScalapackDistributedOrthogonalizationBackendForAssembly(
    const MpiCollectiveTransport &transport,
    ScalapackOrthogonalizationOptions options);

#if defined(SAM_STAGE4_SCALAPACK_ORTH_TEST_HOOKS) && \
    SAM_STAGE4_SCALAPACK_ORTH_TEST_HOOKS == 1
/// Focused-test-only control for a rank-asymmetric pre-collective failure.
class detail::ScalapackOrthogonalizationTestPeer {
 public:
  static void FailProviderConstructionOnce() noexcept;
  static void FailRankMemoryAssemblyOnce() noexcept;
};
#endif

}  // namespace sam::platform

#endif  // SAM_PLATFORM_SCALAPACK_DISTRIBUTED_ORTHOGONALIZATION_PROVIDER_H_
