#ifndef SAM_PLATFORM_COMPLETE_PRODUCT_PLATFORM_CONTEXT_H_
#define SAM_PLATFORM_COMPLETE_PRODUCT_PLATFORM_CONTEXT_H_

#include "distributed/process_group_placement.h"
#include "platform/generic_mpi_qualification.h"
#include "platform/product_platform_build_identity.h"
#include "resource/resource_inventory.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sam::platform {

struct ProductPlatformMemoryEvidenceInput final {
  std::size_t world_rank;
  std::string source;
  std::size_t budget_bytes;
  std::string normalized_evidence_sha256;
};

struct CompleteProductPlatformResourcesInput final {
  std::string inventory_version;
  std::vector<sam::resource::NodeResourceCapacityInput> nodes;
  std::string allocation_version;
  std::vector<sam::resource::ExclusiveRankAllocationInput> allocations;
  std::vector<ProductPlatformMemoryEvidenceInput> memory_evidence;
  std::uint64_t inventory_fingerprint;
  std::string quota_fingerprint;
};

struct CompleteProductPlatformProcessGroupInput final {
  std::string process_group_id;
  std::vector<std::size_t> world_ranks_by_logical_rank;
  std::array<std::size_t, 2> process_grid;
  std::size_t ranks_per_node;
  std::uint64_t placement_fingerprint;
};

struct CompleteProductPlatformRankThreadInput final {
  std::size_t world_rank;
  std::size_t affinity_cpu_count;
  std::size_t panel_compute_workers;
  std::size_t fully_local_workers;
  bool qualified;
  std::string selection_identity;
  std::uint64_t fingerprint;
};

struct CompleteProductPlatformThreadPolicyInput final {
  std::string mode;
  std::string catalog_fingerprint;
  std::vector<std::string> required_kernel_classes;
  std::size_t blas_threads;
  std::size_t progress_threads;
  std::vector<CompleteProductPlatformRankThreadInput> rank_budgets;
};

struct CompleteProductPlatformSharedFilesystemInput final {
  std::size_t rank_count;
  std::size_t node_count;
  bool mpi_file_sync;
  bool rename_noreplace;
  bool file_fsync;
  bool directory_fsync;
  bool all_rank_readback;
  bool checkpoint_publish_resume;
  std::string evidence_sha256;
  // Omitted fields in legacy documents mean MPI-I/O; never attest to an
  // MPI_File_sync when the actual payload writer used POSIX fsync.
  std::string payload_backend = "mpi-io";
  bool posix_payload_fsync = false;
};

struct CompleteProductPlatformContextInput final {
  ProviderIdentityInput provider;
  ProductPlatformBuildIdentityInput build;
  std::string sam_qualification_manifest;
  CompleteProductPlatformResourcesInput resources;
  CompleteProductPlatformProcessGroupInput process_group;
  CompleteProductPlatformThreadPolicyInput thread_policy;
  CompleteProductPlatformSharedFilesystemInput shared_filesystem;
  std::string context_fingerprint;
};

struct CompleteProductPlatformContextExpectation final {
  std::string provider_fingerprint;
  std::string build_fingerprint;
  std::size_t expected_rank_count;
  const VerifiedGenericMpiQualification* live_qualification = nullptr;
};

/// Complete, verified context. Construction is restricted to the strict
/// verifier so untrusted JSON cannot be passed to later prepared APIs.
class VerifiedCompleteProductPlatformContext final {
 public:
  VerifiedCompleteProductPlatformContext(
      const VerifiedCompleteProductPlatformContext &) = default;
  VerifiedCompleteProductPlatformContext &operator=(
      const VerifiedCompleteProductPlatformContext &) = default;

  const VerifiedProviderIdentity &provider() const noexcept { return provider_; }
  const ProductPlatformBuildIdentity &build() const noexcept { return build_; }
  const VerifiedGenericMpiQualification &qualification() const noexcept {
    return qualification_;
  }
  const sam::resource::ResourceInventory &inventory() const noexcept {
    return inventory_;
  }
  const sam::resource::ExclusiveRankQuota &quota() const noexcept {
    return quota_;
  }
  const sam::distributed::ProcessGroupPlacement &placement() const noexcept {
    return placement_;
  }
  const std::vector<ProductPlatformMemoryEvidenceInput> &memory_evidence()
      const noexcept {
    return memory_evidence_;
  }
  const CompleteProductPlatformThreadPolicyInput &thread_policy()
      const noexcept {
    return thread_policy_;
  }
  const CompleteProductPlatformSharedFilesystemInput &shared_filesystem()
      const noexcept {
    return shared_filesystem_;
  }
  const std::array<std::size_t, 2> &process_grid() const noexcept {
    return process_grid_;
  }
  const std::string &canonical_document() const noexcept {
    return canonical_document_;
  }
  const std::string &fingerprint() const noexcept { return fingerprint_; }

 private:
  VerifiedCompleteProductPlatformContext(
      VerifiedProviderIdentity provider, ProductPlatformBuildIdentity build,
      VerifiedGenericMpiQualification qualification,
      const sam::resource::ResourceInventory &inventory,
      const sam::resource::ExclusiveRankQuota &quota,
      const sam::distributed::ProcessGroupPlacement &placement,
      std::vector<ProductPlatformMemoryEvidenceInput> memory_evidence,
      CompleteProductPlatformThreadPolicyInput thread_policy,
      CompleteProductPlatformSharedFilesystemInput shared_filesystem,
      std::array<std::size_t, 2> process_grid,
      std::string canonical_document, std::string fingerprint)
      : provider_(std::move(provider)),
        build_(std::move(build)),
        qualification_(std::move(qualification)),
        inventory_(inventory),
        quota_(quota),
        placement_(placement),
        memory_evidence_(std::move(memory_evidence)),
        thread_policy_(std::move(thread_policy)),
        shared_filesystem_(std::move(shared_filesystem)),
        process_grid_(process_grid),
        canonical_document_(std::move(canonical_document)),
        fingerprint_(std::move(fingerprint)) {}

  friend VerifiedCompleteProductPlatformContext
  VerifyCompleteProductPlatformContextDocument(
      std::string_view document,
      const CompleteProductPlatformContextExpectation &expectation);

  VerifiedProviderIdentity provider_;
  ProductPlatformBuildIdentity build_;
  VerifiedGenericMpiQualification qualification_;
  sam::resource::ResourceInventory inventory_;
  sam::resource::ExclusiveRankQuota quota_;
  sam::distributed::ProcessGroupPlacement placement_;
  std::vector<ProductPlatformMemoryEvidenceInput> memory_evidence_;
  CompleteProductPlatformThreadPolicyInput thread_policy_;
  CompleteProductPlatformSharedFilesystemInput shared_filesystem_;
  std::array<std::size_t, 2> process_grid_;
  std::string canonical_document_;
  std::string fingerprint_;
};

std::string ComputeCompleteProductPlatformContextFingerprint(
    const CompleteProductPlatformContextInput &input,
    const VerifiedGenericMpiQualification* live_qualification = nullptr);
std::string BuildCompleteProductPlatformContextDocument(
    const CompleteProductPlatformContextInput &input,
    const VerifiedGenericMpiQualification* live_qualification = nullptr);
VerifiedCompleteProductPlatformContext VerifyCompleteProductPlatformContextDocument(
    std::string_view document,
    const CompleteProductPlatformContextExpectation &expectation);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_COMPLETE_PRODUCT_PLATFORM_CONTEXT_H_
