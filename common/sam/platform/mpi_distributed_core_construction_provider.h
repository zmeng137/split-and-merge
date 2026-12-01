#ifndef SAM_PLATFORM_MPI_DISTRIBUTED_CORE_CONSTRUCTION_PROVIDER_H_
#define SAM_PLATFORM_MPI_DISTRIBUTED_CORE_CONSTRUCTION_PROVIDER_H_

#include "distributed/distributed_core_construction.h"
#include "platform/mpi_collective_transport.h"
#include "platform/mpi_provider_assembly_handle.h"

#include <cstddef>
#include <string>

namespace sam::platform {

#if defined(SAM_STAGE4_MPI_CORE_TEST_HOOKS) && \
    SAM_STAGE4_MPI_CORE_TEST_HOOKS == 1
namespace detail {
class MpiCoreConstructionTestPeer;
}
#endif

/// Immutable qualification evidence and bounded-panel memory policy.
struct MpiCoreConstructionOptions {
  std::string provider_version;
  std::string build_manifest;
  std::string validation_manifest;
  std::size_t max_panel_elements;
  std::size_t safety_reserve_bytes_per_rank;
};

/// Builds the generic MPI provider for a block-cyclic two-site core.
///
/// Every process-group member calls the factory in the same order. The
/// returned backend owns a duplicate of the transport communicator and must
/// be destroyed before MPI_Finalize. It exchanges bounded factor panels and
/// never materializes either complete triangular factor on one rank.
sam::distributed::DistributedCoreConstructionBackend
BuildMpiDistributedCoreConstructionProvider(
    const MpiCollectiveTransport &transport,
    MpiCoreConstructionOptions options);

/// Builds the same provider while retaining its shared MPI runtime in a
/// caller-owned assembly handle until a later rank-wide factory agreement.
MpiProviderAssemblyHandle<
    sam::distributed::DistributedCoreConstructionBackend>
BuildMpiDistributedCoreConstructionProviderForAssembly(
    const MpiCollectiveTransport &transport,
    MpiCoreConstructionOptions options);

#if defined(SAM_STAGE4_MPI_CORE_TEST_HOOKS) && \
    SAM_STAGE4_MPI_CORE_TEST_HOOKS == 1
/// Focused-test-only rank-asymmetric allocation controls.
class detail::MpiCoreConstructionTestPeer {
 public:
  static void FailProviderStateAllocationOnce() noexcept;
  static void FailRankMemoryAssemblyOnce() noexcept;
  static void FailPanelAllocationOnce() noexcept;
  static void CorruptReceivedPanelOnce() noexcept;
  static void FailPanelTransportPreflightOnce() noexcept;
  static std::uint64_t panel_sequence_fingerprint() noexcept;
};
#endif

}  // namespace sam::platform

#endif  // SAM_PLATFORM_MPI_DISTRIBUTED_CORE_CONSTRUCTION_PROVIDER_H_
