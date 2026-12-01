#include "distributed/fixed_partition_backend_factory.h"

#include "local/local_errors.h"

#include <algorithm>
#include <new>
#include <string_view>
#include <utility>

namespace sam::distributed {
namespace {

#if defined(SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS) && \
    SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS == 1
bool g_fail_owned_storage_once = false;
#endif

bool UnsignedLess(const std::string_view left, const std::string_view right) {
  return std::lexicographical_compare(
      left.begin(), left.end(), right.begin(), right.end(),
      [](char a, char b) {
        return static_cast<unsigned char>(a) <
               static_cast<unsigned char>(b);
      });
}

}  // namespace

FixedPartitionBackendFactory::FixedPartitionBackendFactory(
    std::vector<LocalBinding> local_backends,
    DistributedSvdBackendSet distributed_backends,
    DistributedOrthogonalizationBackend orthogonalization,
    DistributedCoreConstructionBackend core_construction,
    std::unique_ptr<DistributedGemmBackend> gemm)
    : local_backends_(std::move(local_backends)),
      distributed_backends_(std::move(distributed_backends)),
      orthogonalization_(std::move(orthogonalization)),
      core_construction_(std::move(core_construction)),
      gemm_(std::move(gemm)) {}

const sam::local::LocalMathBackend *
FixedPartitionBackendFactory::FindLocalCoreSvd(
    const std::string_view backend_id) const noexcept {
  const auto found = std::lower_bound(
      local_backends_.begin(), local_backends_.end(), backend_id,
      [](const LocalBinding &binding, const std::string_view value) {
        return UnsignedLess(binding.backend_id, value);
      });
  return found != local_backends_.end() &&
                 std::string_view(found->backend_id) == backend_id
             ? &found->backend
             : nullptr;
}

const DistributedSvdBackend *
FixedPartitionBackendFactory::FindDistributedCoreSvd(
    const std::string_view backend_id) const noexcept {
  return distributed_backends_.Find(backend_id);
}

const DistributedOrthogonalizationBackend &
FixedPartitionBackendFactory::orthogonalization() const noexcept {
  return orthogonalization_;
}

const DistributedCoreConstructionBackend &
FixedPartitionBackendFactory::core_construction() const noexcept {
  return core_construction_;
}

const DistributedGemmBackend *FixedPartitionBackendFactory::gemm()
    const noexcept {
  return gemm_.get();
}

void FixedPartitionBackendFactory::SetPlanningGuard(
    std::size_t maximum_temporary_bytes,
    std::function<void(std::exception_ptr)> agreement) {
  if (maximum_temporary_bytes == 0 || !agreement) {
    throw sam::local::LocalInputError("invalid world planning guard");
  }
  for (const auto& backend : distributed_backends_.backends()) {
    backend->SetPlanningGuard(maximum_temporary_bytes, agreement);
  }
  if (gemm_) gemm_->SetPlanningGuard(maximum_temporary_bytes, agreement);
  planning_agreement_ = std::move(agreement);
  maximum_temporary_bytes_ = maximum_temporary_bytes;
}

void FixedPartitionBackendFactory::AgreePlanningPreparation(
    std::exception_ptr failure) const {
  if (planning_agreement_) planning_agreement_(failure);
  if (failure) std::rethrow_exception(failure);
}
FixedPartitionBackendFactory BuildFixedPartitionBackendFactory(
    std::vector<LocalCoreSvdBackendBindingInput> local_backends,
    DistributedSvdBackendSet distributed_backends,
    DistributedOrthogonalizationBackend orthogonalization,
    DistributedCoreConstructionBackend core_construction) {
  std::sort(local_backends.begin(), local_backends.end(),
            [](const auto &left, const auto &right) {
              return UnsignedLess(left.backend_id, right.backend_id);
             });
#if defined(SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS) && \
    SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS == 1
  if (g_fail_owned_storage_once) {
    g_fail_owned_storage_once = false;
    throw std::bad_alloc();
  }
#endif
  std::vector<FixedPartitionBackendFactory::LocalBinding> owned;
  owned.reserve(local_backends.size());
  for (auto &input : local_backends) {
    if (input.backend_id.empty() ||
        (!owned.empty() && owned.back().backend_id == input.backend_id) ||
        distributed_backends.Find(input.backend_id) != nullptr) {
      throw sam::local::LocalInputError(
          "fixed-partition backend IDs must be nonempty and unique");
    }
    owned.push_back({std::move(input.backend_id), std::move(input.backend)});
  }
  if (orthogonalization.capabilities().readiness !=
          OrthogonalizationReadiness::kPlatformVerified ||
      core_construction.capabilities().readiness !=
          CoreConstructionReadiness::kPlatformVerified) {
    throw sam::local::LocalInputError(
        "fixed-partition planning providers must be platform verified");
  }
  return FixedPartitionBackendFactory(
      std::move(owned), std::move(distributed_backends),
      std::move(orthogonalization), std::move(core_construction), nullptr);
}

FixedPartitionBackendFactory BuildFixedPartitionBackendFactory(
    std::vector<LocalCoreSvdBackendBindingInput> local_backends,
    DistributedSvdBackendSet distributed_backends,
    DistributedOrthogonalizationBackend orthogonalization,
    DistributedCoreConstructionBackend core_construction,
    DistributedGemmBackend gemm) {
  if (gemm.capabilities().readiness !=
      DistributedGemmReadiness::kPlatformVerified) {
    throw sam::local::LocalInputError(
        "fixed-partition GEMM provider must be platform verified");
  }
  auto result = BuildFixedPartitionBackendFactory(
      std::move(local_backends), std::move(distributed_backends),
      std::move(orthogonalization), std::move(core_construction));
  result.gemm_ =
      std::make_unique<DistributedGemmBackend>(std::move(gemm));
  return result;
}

#if defined(SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS) && \
    SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS == 1
void detail::FixedPartitionBackendFactoryTestPeer::FailOwnedStorageOnce()
    noexcept {
  g_fail_owned_storage_once = true;
}
#endif

}  // namespace sam::distributed
