#ifndef SAM_PLATFORM_SCALAPACK_DISTRIBUTED_GEMM_PROVIDER_H_
#define SAM_PLATFORM_SCALAPACK_DISTRIBUTED_GEMM_PROVIDER_H_

#include "distributed/distributed_gemm_backend.h"
#include "platform/mpi_collective_transport.h"

#include <cstddef>
#include <string>

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

namespace sam::platform {

#if defined(SAM_SCALAPACK_GEMM_TEST_HOOKS) && \
    SAM_SCALAPACK_GEMM_TEST_HOOKS == 1
namespace detail {
class ScalapackGemmTestPeer;
}
#endif

/// Immutable platform evidence and rank-local safety reserve for PZGEMM.
struct ScalapackDistributedGemmOptions {
  std::string provider_version;
  std::string build_manifest;
  std::string validation_manifest;
  std::size_t safety_reserve_bytes_per_rank;
  sam::benchmark::PerformanceProfileRecorder *performance_profile = nullptr;
};

/// Builds a verified LP64 Netlib-compatible ScaLAPACK PZGEMM backend.
/// Every process-group member must call this factory in the same order. The
/// returned backend owns a duplicated communicator and must die before MPI.
sam::distributed::DistributedGemmBackend
BuildNetlibScalapackDistributedGemmBackend(
    const MpiCollectiveTransport &transport,
    ScalapackDistributedGemmOptions options);

#if defined(SAM_SCALAPACK_GEMM_TEST_HOOKS) && \
    SAM_SCALAPACK_GEMM_TEST_HOOKS == 1
class detail::ScalapackGemmTestPeer {
 public:
  static void FailRankAllocationOnce() noexcept;
  static void CorruptRankOutputOnce() noexcept;
};
#endif

}  // namespace sam::platform

#endif  // SAM_PLATFORM_SCALAPACK_DISTRIBUTED_GEMM_PROVIDER_H_
