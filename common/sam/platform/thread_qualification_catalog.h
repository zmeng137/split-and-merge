#ifndef SAM_PLATFORM_THREAD_QUALIFICATION_CATALOG_H_
#define SAM_PLATFORM_THREAD_QUALIFICATION_CATALOG_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace sam::platform {

/// Kernel classes whose thread settings require independent qualification.
enum class ThreadKernelClass {
  kPzgesvd,
  kPzgemm,
  kWithinBlockArithmetic,
  kNorm,
};

/// Exact environment key for one offline-qualified thread measurement.
struct ThreadQualificationKey final {
  std::string provider_identity;
  std::string backend_build_identity;
  std::string validation_manifest_identity;
  std::string hardware_identity;
  std::size_t node_count;
  std::size_t world_ranks;
  std::vector<std::size_t> ranks_per_node;
  std::array<std::size_t, 2> process_grid;
  std::size_t affinity_cpu_count;
  std::string affinity_layout_sha256;
  ThreadKernelClass kernel_class;
};

/// Job-wide thread budget qualified for one exact kernel/environment key.
struct QualifiedThreadBudget final {
  std::size_t blas_threads;
  std::size_t panel_compute_workers;
  std::size_t fully_local_workers;
  std::size_t progress_threads;
};

/// One immutable catalog record and its nonzero qualification identity.
struct ThreadQualificationRecord final {
  ThreadQualificationKey key;
  QualifiedThreadBudget budget;
  std::uint64_t qualification_fingerprint;
};

/// Supported immutable catalog byte schemas.
enum class ThreadQualificationCatalogSchema { kV1, kV2 };

/// Exact live-environment key for one job-wide catalog-v2 record.
struct JobWideThreadQualificationKey final {
  std::string provider_identity;
  std::string backend_build_identity;
  std::string validation_manifest_identity;
  std::string hardware_identity;
  std::size_t node_count;
  std::size_t world_ranks;
  std::vector<std::size_t> ranks_per_node;
  std::array<std::size_t, 2> process_grid;
  std::size_t affinity_cpu_count;
  std::string affinity_layout_sha256;
  std::string environment_profile_sha256;
};

/// The single externally qualified job-wide record in one catalog-v2 leaf.
struct JobWideThreadQualificationRecord final {
  JobWideThreadQualificationKey key;
  QualifiedThreadBudget budget;
  std::string selection_basis;
  std::string benchmark_suite;
  std::string pzgesvd_evidence_sha256;
  std::string ten_gate_evidence_sha256;
  std::string qualification_fingerprint;
};

/// Strictly verified canonical thread-qualification catalog.
class VerifiedThreadQualificationCatalog final {
 public:
  ThreadQualificationCatalogSchema schema() const noexcept;
  const std::vector<ThreadQualificationRecord> &records() const noexcept;
  const std::vector<JobWideThreadQualificationRecord> &job_wide_records()
      const noexcept;
  const std::string &payload_fingerprint() const noexcept;
  const std::string &canonical_document() const noexcept;
  const std::string &sha256() const noexcept;

 private:
  VerifiedThreadQualificationCatalog(
      ThreadQualificationCatalogSchema schema,
      std::vector<ThreadQualificationRecord> records,
      std::vector<JobWideThreadQualificationRecord> job_wide_records,
      std::string payload_fingerprint, std::string canonical_document,
      std::string sha256);

  ThreadQualificationCatalogSchema schema_;
  std::vector<ThreadQualificationRecord> records_;
  std::vector<JobWideThreadQualificationRecord> job_wide_records_;
  std::string payload_fingerprint_;
  std::string canonical_document_;
  std::string sha256_;

  friend VerifiedThreadQualificationCatalog BuildThreadQualificationCatalog(
      std::vector<ThreadQualificationRecord> records);
  friend VerifiedThreadQualificationCatalog BuildThreadQualificationCatalogV2(
      JobWideThreadQualificationRecord record);
};

/// Builds canonical bytes after validating and sorting all records.
VerifiedThreadQualificationCatalog BuildThreadQualificationCatalog(
    std::vector<ThreadQualificationRecord> records);

/// Computes the normative record hash without its fingerprint field.
std::string ComputeJobWideThreadQualificationFingerprint(
    const JobWideThreadQualificationRecord &record);

/// Builds one canonical single-record catalog-v2 leaf document.
VerifiedThreadQualificationCatalog BuildThreadQualificationCatalogV2(
    JobWideThreadQualificationRecord record);

/// Parses exact canonical v1 or v2 bytes and verifies every internal digest.
VerifiedThreadQualificationCatalog VerifyThreadQualificationCatalog(
    std::string_view document);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_THREAD_QUALIFICATION_CATALOG_H_
