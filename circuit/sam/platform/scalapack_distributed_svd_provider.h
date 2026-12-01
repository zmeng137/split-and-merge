#ifndef SAM_PLATFORM_SCALAPACK_DISTRIBUTED_SVD_PROVIDER_H_
#define SAM_PLATFORM_SCALAPACK_DISTRIBUTED_SVD_PROVIDER_H_

#include "distributed/distributed_svd_backend.h"
#include "platform/mpi_collective_transport.h"
#include "platform/mpi_provider_assembly_handle.h"

#include <cstddef>
#include <optional>
#include <string>

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

namespace sam::platform {

/// Optional benchmark-only storage hooks for provider-owned large buffers.
/// A configured family is all-or-nothing; allocation failure is never routed
/// to the provider's ordinary std::vector storage.
struct ScalapackDistributedSvdBufferAllocator final {
  std::string identity;
  void *context = nullptr;
  void *(*allocate)(void *context, const char *role, std::size_t bytes) =
      nullptr;
  void (*release)(void *context, void *pointer) noexcept = nullptr;
  void (*validate_placement)(void *context) = nullptr;
};

/// Immutable platform evidence and memory reserve for one PZGESVD provider.
struct ScalapackDistributedSvdOptions {
  std::string provider_version;
  std::string build_manifest;
  std::string validation_manifest;
  std::size_t safety_reserve_bytes_per_rank;
  sam::benchmark::PerformanceProfileRecorder *performance_profile = nullptr;
  std::optional<ScalapackDistributedSvdBufferAllocator>
      benchmark_buffer_allocator = std::nullopt;
};

/// Builds a verified Netlib-compatible ScaLAPACK Complex128 SVD backend.
///
/// When m/n exceeds the shared kSvdAspectRatio, economy QR reduces SVD to R(n,n), then
/// reconstructs U = Q*U_R. Square and moderately tall inputs use PZGESVD
/// directly. Wide inputs whose n/m exceeds the same ratio use economy LQ and
/// reconstruct V^H = V_L^H*Q. Equality and near-square inputs use direct SVD.
/// These exact dimension-balancing steps do not truncate singular values;
/// the default public U(m,min(m,n)) and V^H(min(m,n),n) layouts are preserved.
/// A leading-vector plan returns U(m,k), V^H(k,n) with the complete spectrum.
/// QR/LQ reconstruct only these vectors; direct SVD retains full internal factors.
/// Cores smaller than the process count use the qualified single-rank path.
///
/// Every process-group member must call this factory in the same order. The
/// returned backend duplicates and owns the transport communicator, so it may
/// outlive `transport`, but all backends must be destroyed before MPI_Finalize.
/// Provider strings are evidence, not capability discovery: callers must only
/// supply manifests produced by a successful platform validation run.
sam::distributed::DistributedSvdBackend
BuildNetlibScalapackDistributedSvdBackend(
    const MpiCollectiveTransport &transport,
    ScalapackDistributedSvdOptions options);

/// Builds the same provider while retaining its shared MPI runtime through a
/// later fallible owning-factory assembly and rank-wide status agreement.
MpiProviderAssemblyHandle<sam::distributed::DistributedSvdBackend>
BuildNetlibScalapackDistributedSvdBackendForAssembly(
    const MpiCollectiveTransport &transport,
    ScalapackDistributedSvdOptions options);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_SCALAPACK_DISTRIBUTED_SVD_PROVIDER_H_
