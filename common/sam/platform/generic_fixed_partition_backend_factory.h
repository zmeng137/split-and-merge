#ifndef SAM_PLATFORM_GENERIC_FIXED_PARTITION_BACKEND_FACTORY_H_
#define SAM_PLATFORM_GENERIC_FIXED_PARTITION_BACKEND_FACTORY_H_

#include "distributed/fixed_partition_backend_factory.h"
#include "local/local_math_backend.h"
#include "platform/generic_mpi_qualification.h"

#include <cstddef>
#include <string>

namespace sam::platform {

class MpiCollectiveTransport;

#if defined(SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS) && \
    SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS == 1
namespace detail {
class GenericFactoryTestPeer;
}
#endif

/// Qualification evidence after every process-group member loaded and matched
/// the same external manifest.  Only the collective loader can construct it.
class CollectivelyVerifiedGenericMpiQualification {
 public:
  CollectivelyVerifiedGenericMpiQualification(
      const CollectivelyVerifiedGenericMpiQualification &) = default;
  CollectivelyVerifiedGenericMpiQualification &operator=(
      const CollectivelyVerifiedGenericMpiQualification &) = default;
  CollectivelyVerifiedGenericMpiQualification(
      CollectivelyVerifiedGenericMpiQualification &&) noexcept = default;
  CollectivelyVerifiedGenericMpiQualification &operator=(
      CollectivelyVerifiedGenericMpiQualification &&) noexcept = default;

 private:
  explicit CollectivelyVerifiedGenericMpiQualification(
      VerifiedGenericMpiQualification qualification)
      : qualification_(std::move(qualification)) {}

  friend CollectivelyVerifiedGenericMpiQualification
  LoadGenericMpiProductQualification(
      const MpiCollectiveTransport &, const std::string &,
      const GenericMpiQualificationExpectation &);
  friend sam::distributed::FixedPartitionBackendFactory
  BuildGenericFixedPartitionBackendFactory(
      const MpiCollectiveTransport &, struct GenericMpiBackendOptions,
      sam::local::LocalMathBackend);

  VerifiedGenericMpiQualification qualification_;
};

/// Collectively loads and matches one canonical manifest before any product
/// provider is constructed.  Rank-local allocation/parse failures become one
/// process-group-wide typed failure.
CollectivelyVerifiedGenericMpiQualification
LoadGenericMpiProductQualification(
    const MpiCollectiveTransport &transport, const std::string &manifest,
    const GenericMpiQualificationExpectation &expectation);

/// Opaque collective qualification and bounded per-rank reserve.
struct GenericMpiBackendOptions {
  CollectivelyVerifiedGenericMpiQualification qualification;
  std::size_t per_rank_safety_reserve_bytes;
};

/// Builds the qualified generic MPI fixed-partition provider family.
///
/// Every process-group member calls this factory in the same order. The
/// validation manifest must be canonical qualification evidence for the exact
/// rank count. Missing or stale evidence is rejected before planning.
sam::distributed::FixedPartitionBackendFactory
BuildGenericFixedPartitionBackendFactory(
    const MpiCollectiveTransport &transport, GenericMpiBackendOptions options,
    sam::local::LocalMathBackend local_math);

#if defined(SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS) && \
    SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS == 1
class detail::GenericFactoryTestPeer {
 public:
  static void FailQualificationParseOnce() noexcept;
  static void FailFinalAssemblyOnce() noexcept;
};
#endif

}  // namespace sam::platform

#endif  // SAM_PLATFORM_GENERIC_FIXED_PARTITION_BACKEND_FACTORY_H_
