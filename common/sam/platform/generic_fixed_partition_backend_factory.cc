#include "platform/generic_fixed_partition_backend_factory.h"

#include "benchmark/profiled_external_call.h"
#include "distributed/distributed_svd_backend.h"
#include "local/local_errors.h"
#include "platform/generic_mpi_qualification.h"
#include "platform/generic_mpi_runtime_evidence.h"
#include "platform/mpi_collective_transport.h"
#include "platform/mpi_distributed_core_construction_provider.h"
#include "platform/scalapack_distributed_gemm_provider.h"
#include "platform/scalapack_distributed_orthogonalization_provider.h"
#include "platform/scalapack_distributed_svd_provider.h"

#include <memory>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace sam::platform {

class detail::GenericFactoryProcessGroupAccess {
 public:
  static MPI_Comm Borrow(const MpiCollectiveTransport &transport) noexcept {
    return transport.BorrowGroupCommunicatorForScalapack();
  }
};

namespace {
#if defined(SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS) && \
    SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS == 1
bool g_fail_final_assembly_once = false;
bool g_fail_qualification_parse_once = false;
#endif

int GlobalStatus(MPI_Comm communicator, int local_status, const char *site,
                 sam::benchmark::PerformanceProfileRecorder *recorder) {
  int global_status = 0;
  if (sam::benchmark::InvokeSamMpiCall(
          recorder, sam::benchmark::NativeMpiOperation::kAllreduce,
          sam::benchmark::ProfileSourceSite::kGenericFixedPartitionBackendFactory,
          {sam::benchmark::LogicalPayloadState::kObserved, sizeof(local_status),
           sizeof(global_status), sam::benchmark::UnavailableReason::kNotApplicable},
          [&] { return MPI_Allreduce(&local_status, &global_status, 1, MPI_INT,
                                     MPI_MAX, communicator); }) != MPI_SUCCESS) {
    throw sam::local::InternalFault(std::string(site) + " failed");
  }
  return global_status;
}

void ThrowConstructionStatus(int status, const char *resource_message,
                             const char *fault_message) {
  if (status == 1) throw sam::local::ResourceLimit(resource_message);
  if (status != 0) throw sam::local::InternalFault(fault_message);
}
}  // namespace

sam::distributed::FixedPartitionBackendFactory
BuildGenericFixedPartitionBackendFactory(
    const MpiCollectiveTransport &transport, GenericMpiBackendOptions options,
    sam::local::LocalMathBackend local_math);

CollectivelyVerifiedGenericMpiQualification
LoadGenericMpiProductQualification(
    const MpiCollectiveTransport &transport, const std::string &manifest,
    const GenericMpiQualificationExpectation &expectation) {
  const MPI_Comm communicator =
      detail::GenericFactoryProcessGroupAccess::Borrow(transport);
  auto *recorder = transport.performance_profile_recorder();
  if (communicator == MPI_COMM_NULL) {
    throw sam::distributed::DistributedBackendUnavailable(
        "generic MPI product backend lacks a process-group communicator");
  }
  std::optional<VerifiedGenericMpiQualification> qualification;
  int qualification_status = 0;
  try {
#if defined(SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS) && \
    SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS == 1
    if (g_fail_qualification_parse_once && transport.logical_rank() == 0) {
      g_fail_qualification_parse_once = false;
      throw std::bad_alloc();
    }
#endif
    qualification.emplace(
        VerifyGenericMpiQualificationManifest(manifest, expectation));
  } catch (const std::bad_alloc &) {
    qualification_status = 1;
  } catch (const sam::local::LocalInputError &) {
    qualification_status = 2;
  } catch (...) {
    qualification_status = 3;
  }
  const int global_qualification_status =
      GlobalStatus(communicator, qualification_status,
                   "MPI_Allreduce(generic qualification parse)", recorder);
  if (global_qualification_status == 1) {
    throw sam::local::ResourceLimit(
        "generic MPI qualification parsing allocation failed");
  }
  if (global_qualification_status != 0) {
    throw sam::distributed::DistributedBackendUnavailable(
        "generic MPI product backend qualification is invalid");
  }
  const std::array<std::uint64_t, 2> local_identity{
      DigestGenericQualificationBytes(qualification->manifest()),
      static_cast<std::uint64_t>(transport.logical_size())};
  std::array<std::uint64_t, 2> minimum{};
  std::array<std::uint64_t, 2> maximum{};
  const auto identity_bytes = local_identity.size() * sizeof(std::uint64_t);
  if (sam::benchmark::InvokeSamMpiCall(recorder,
          sam::benchmark::NativeMpiOperation::kAllreduce,
          sam::benchmark::ProfileSourceSite::kGenericFixedPartitionBackendFactory,
          {sam::benchmark::LogicalPayloadState::kObserved, identity_bytes,
           identity_bytes, sam::benchmark::UnavailableReason::kNotApplicable},
          [&] { return MPI_Allreduce(local_identity.data(), minimum.data(),
                    static_cast<int>(local_identity.size()), MPI_UINT64_T,
                    MPI_MIN, communicator); }) != MPI_SUCCESS ||
      sam::benchmark::InvokeSamMpiCall(recorder,
          sam::benchmark::NativeMpiOperation::kAllreduce,
          sam::benchmark::ProfileSourceSite::kGenericFixedPartitionBackendFactory,
          {sam::benchmark::LogicalPayloadState::kObserved, identity_bytes,
           identity_bytes, sam::benchmark::UnavailableReason::kNotApplicable},
          [&] { return MPI_Allreduce(local_identity.data(), maximum.data(),
                    static_cast<int>(local_identity.size()), MPI_UINT64_T,
                    MPI_MAX, communicator); }) != MPI_SUCCESS) {
    throw sam::local::InternalFault(
        "MPI_Allreduce(generic qualification identity) failed");
  }
  if (minimum != maximum ||
      qualification->evidence().rank_count != transport.logical_size()) {
    throw sam::distributed::DistributedBackendUnavailable(
        "generic MPI qualification does not match this process group");
  }
  return CollectivelyVerifiedGenericMpiQualification(
      std::move(*qualification));
}

sam::distributed::FixedPartitionBackendFactory
BuildGenericFixedPartitionBackendFactory(
    const MpiCollectiveTransport &transport, GenericMpiBackendOptions options,
    sam::local::LocalMathBackend local_math) {
  const MPI_Comm communicator =
      detail::GenericFactoryProcessGroupAccess::Borrow(transport);
  auto *performance_profile = transport.performance_profile_recorder();
  if (communicator == MPI_COMM_NULL) {
    throw sam::distributed::DistributedBackendUnavailable(
        "generic MPI product backend lacks a process-group communicator");
  }
  const auto &qualification = options.qualification.qualification_;
  const auto &evidence = qualification.evidence();
  const std::string &manifest = qualification.manifest();
  const std::array<std::uint64_t, 2> local_options{
      DigestGenericQualificationBytes(manifest),
      static_cast<std::uint64_t>(options.per_rank_safety_reserve_bytes)};
  std::array<std::uint64_t, 2> minimum_options{};
  std::array<std::uint64_t, 2> maximum_options{};
  const auto option_bytes = local_options.size() * sizeof(std::uint64_t);
  if (sam::benchmark::InvokeSamMpiCall(performance_profile,
          sam::benchmark::NativeMpiOperation::kAllreduce,
          sam::benchmark::ProfileSourceSite::kGenericFixedPartitionBackendFactory,
          {sam::benchmark::LogicalPayloadState::kObserved, option_bytes,
           option_bytes, sam::benchmark::UnavailableReason::kNotApplicable},
          [&] { return MPI_Allreduce(local_options.data(), minimum_options.data(),
                    static_cast<int>(local_options.size()), MPI_UINT64_T,
                    MPI_MIN, communicator); }) != MPI_SUCCESS ||
      sam::benchmark::InvokeSamMpiCall(performance_profile,
          sam::benchmark::NativeMpiOperation::kAllreduce,
          sam::benchmark::ProfileSourceSite::kGenericFixedPartitionBackendFactory,
          {sam::benchmark::LogicalPayloadState::kObserved, option_bytes,
           option_bytes, sam::benchmark::UnavailableReason::kNotApplicable},
          [&] { return MPI_Allreduce(local_options.data(), maximum_options.data(),
                    static_cast<int>(local_options.size()), MPI_UINT64_T,
                    MPI_MAX, communicator); }) != MPI_SUCCESS ||
      minimum_options != maximum_options) {
    throw sam::distributed::DistributedBackendUnavailable(
        "generic MPI product options diverge across ranks");
  }
  if (minimum_options[1] == 0) {
    throw sam::local::LocalInputError(
        "generic MPI product reserve must be positive");
  }

  const auto reserve = options.per_rank_safety_reserve_bytes;
  auto orthogonalization =
      BuildNetlibScalapackDistributedOrthogonalizationBackendForAssembly(
          transport,
          {evidence.provider_version, evidence.build_manifest, manifest,
           reserve, performance_profile});
  auto core = BuildMpiDistributedCoreConstructionProviderForAssembly(
      transport,
      {evidence.provider_version, evidence.build_manifest, manifest, 256,
       reserve});
  auto distributed_svd =
      BuildNetlibScalapackDistributedSvdBackendForAssembly(
          transport,
          {evidence.provider_version, evidence.build_manifest, manifest,
           reserve, performance_profile});
  auto distributed_gemm = BuildNetlibScalapackDistributedGemmBackend(
      transport,
      {evidence.provider_version, evidence.build_manifest, manifest, reserve,
       performance_profile});
  std::optional<sam::distributed::FixedPartitionBackendFactory> candidate;
  int construction_status = 0;
  try {
#if defined(SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS) && \
    SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS == 1
    if (g_fail_final_assembly_once && transport.logical_rank() == 0) {
      g_fail_final_assembly_once = false;
      throw std::bad_alloc();
    }
#endif
    std::vector<std::unique_ptr<sam::distributed::DistributedSvdBackend>>
        distributed;
    distributed.push_back(
        std::make_unique<sam::distributed::DistributedSvdBackend>(
            distributed_svd.TakeBackend()));
    candidate.emplace(sam::distributed::BuildFixedPartitionBackendFactory(
        {{"local-lapack", std::move(local_math)}},
        sam::distributed::BuildDistributedSvdBackendSet(
            std::move(distributed)),
        orthogonalization.TakeBackend(), core.TakeBackend(),
        std::move(distributed_gemm)));
  } catch (const std::bad_alloc &) {
    construction_status = 1;
  } catch (...) {
    construction_status = 2;
  }
  ThrowConstructionStatus(
      GlobalStatus(communicator, construction_status,
                   "MPI_Allreduce(generic product factory construction)",
                   performance_profile),
      "generic MPI product factory allocation failed",
      "generic MPI product factory construction failed");
  static_assert(std::is_nothrow_move_constructible_v<
                sam::distributed::FixedPartitionBackendFactory>);
  return std::move(*candidate);
}

#if defined(SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS) && \
    SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS == 1
void detail::GenericFactoryTestPeer::FailQualificationParseOnce() noexcept {
  g_fail_qualification_parse_once = true;
}

void detail::GenericFactoryTestPeer::FailFinalAssemblyOnce() noexcept {
  g_fail_final_assembly_once = true;
}
#endif

}  // namespace sam::platform
