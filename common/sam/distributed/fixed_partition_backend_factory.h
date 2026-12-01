#ifndef SAM_DISTRIBUTED_FIXED_PARTITION_BACKEND_FACTORY_H_
#define SAM_DISTRIBUTED_FIXED_PARTITION_BACKEND_FACTORY_H_

#include "distributed/distributed_core_construction.h"
#include "distributed/distributed_gemm_backend.h"
#include "distributed/distributed_orthogonalization.h"
#include "distributed/distributed_svd_backend.h"
#include "local/local_math_backend.h"

#include <cstddef>
#include <exception>
#include <functional>
#include <string>
#include <string_view>
#include <memory>
#include <optional>
#include <vector>

namespace sam::distributed {

#if defined(SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS) && \
    SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS == 1
namespace detail {
class FixedPartitionBackendFactoryTestPeer;
}
#endif

/// One exact opaque planner ID bound to a validated local math backend.
struct LocalCoreSvdBackendBindingInput {
  std::string backend_id;
  sam::local::LocalMathBackend backend;
};

/// Owns the exact provider objects available to a fixed-partition schedule.
class FixedPartitionBackendFactory {
 public:
  FixedPartitionBackendFactory(FixedPartitionBackendFactory &&) noexcept =
      default;
  FixedPartitionBackendFactory &operator=(
      FixedPartitionBackendFactory &&) noexcept = default;
  FixedPartitionBackendFactory(const FixedPartitionBackendFactory &) = delete;
  FixedPartitionBackendFactory &operator=(
      const FixedPartitionBackendFactory &) = delete;

  const sam::local::LocalMathBackend *FindLocalCoreSvd(
      std::string_view backend_id) const noexcept;
  const DistributedSvdBackend *FindDistributedCoreSvd(
      std::string_view backend_id) const noexcept;
  const DistributedOrthogonalizationBackend &orthogonalization()
      const noexcept;
  const DistributedCoreConstructionBackend &core_construction()
      const noexcept;
  const DistributedGemmBackend *gemm() const noexcept;

  /// Bound world kernels and agree local preparation before provider collectives.
  /// Install under an outer preparation agreement before using any backend.
  void SetPlanningGuard(std::size_t maximum_temporary_bytes,
                        std::function<void(std::exception_ptr)> agreement);
  /// Agree a fallible local-only query before any provider collective.
  void AgreePlanningPreparation(std::exception_ptr failure) const;
  std::optional<std::size_t> maximum_temporary_bytes() const noexcept {
    return maximum_temporary_bytes_;
  }

 private:
  struct LocalBinding {
    std::string backend_id;
    sam::local::LocalMathBackend backend;
  };

  FixedPartitionBackendFactory(
      std::vector<LocalBinding> local_backends,
      DistributedSvdBackendSet distributed_backends,
      DistributedOrthogonalizationBackend orthogonalization,
      DistributedCoreConstructionBackend core_construction,
      std::unique_ptr<DistributedGemmBackend> gemm);
  friend FixedPartitionBackendFactory BuildFixedPartitionBackendFactory(
      std::vector<LocalCoreSvdBackendBindingInput>, DistributedSvdBackendSet,
      DistributedOrthogonalizationBackend,
      DistributedCoreConstructionBackend);
  friend FixedPartitionBackendFactory BuildFixedPartitionBackendFactory(
      std::vector<LocalCoreSvdBackendBindingInput>, DistributedSvdBackendSet,
      DistributedOrthogonalizationBackend,
      DistributedCoreConstructionBackend, DistributedGemmBackend);

  std::vector<LocalBinding> local_backends_;
  DistributedSvdBackendSet distributed_backends_;
  DistributedOrthogonalizationBackend orthogonalization_;
  DistributedCoreConstructionBackend core_construction_;
  std::unique_ptr<DistributedGemmBackend> gemm_;
  std::optional<std::size_t> maximum_temporary_bytes_;
  std::function<void(std::exception_ptr)> planning_agreement_;
};

/// Validates exact cross-family IDs and owns all provider objects.
FixedPartitionBackendFactory BuildFixedPartitionBackendFactory(
    std::vector<LocalCoreSvdBackendBindingInput> local_backends,
    DistributedSvdBackendSet distributed_backends,
    DistributedOrthogonalizationBackend orthogonalization,
    DistributedCoreConstructionBackend core_construction);

/// Additive product constructor that owns the qualified regroup GEMM backend.
FixedPartitionBackendFactory BuildFixedPartitionBackendFactory(
    std::vector<LocalCoreSvdBackendBindingInput> local_backends,
    DistributedSvdBackendSet distributed_backends,
    DistributedOrthogonalizationBackend orthogonalization,
    DistributedCoreConstructionBackend core_construction,
    DistributedGemmBackend gemm);

#if defined(SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS) && \
    SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS == 1
/// Focused-test-only control for the inner owned-storage allocation boundary.
class detail::FixedPartitionBackendFactoryTestPeer {
 public:
  static void FailOwnedStorageOnce() noexcept;
};
#endif

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_FIXED_PARTITION_BACKEND_FACTORY_H_
