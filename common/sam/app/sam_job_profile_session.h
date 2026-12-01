#ifndef SAM_APP_SAM_JOB_PROFILE_SESSION_H_
#define SAM_APP_SAM_JOB_PROFILE_SESSION_H_

#include "benchmark/performance_profile_schema.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace sam::app {

using RankProfileArtifactIdentity =
    sam::benchmark::RankProfileArtifactIdentity;

struct RankProfileArtifacts final {
  std::filesystem::path trace_path;
  std::filesystem::path receipt_path;
  std::optional<std::filesystem::path> memory_evidence_path;
  std::string trace_sha256;
  std::string receipt_sha256;
  std::optional<std::string> memory_evidence_sha256;
};

/// Owns the one preallocated recorder spanning a complete MPI rank lifetime.
class SamJobProfileSession final {
 public:
  static SamJobProfileSession CreateDisabled() noexcept;
  /// A nonzero frozen capacity must match optional SAM_PROFILE_INTERVAL_CAPACITY.
  /// Zero preserves the legacy environment/2M default; invalid input fails pre-init.
  static SamJobProfileSession CreateEnabledBeforeMpiInit(
      const std::filesystem::path &profile_root,
      sam::benchmark::ProfileClock clock =
          sam::benchmark::SteadyClockNanoseconds,
      std::uint64_t frozen_interval_capacity = 0);
#if defined(SAM_PERFORMANCE_PROFILE_TEST_HOOKS)
  static SamJobProfileSession CreateForTest(
      const std::filesystem::path &profile_root,
      std::size_t interval_capacity,
      sam::benchmark::ProfileClock clock,
      sam::benchmark::ProfileThreadTokenProvider thread_token);
#endif

  SamJobProfileSession(SamJobProfileSession &&) noexcept;
  SamJobProfileSession &operator=(SamJobProfileSession &&) noexcept;
  SamJobProfileSession(const SamJobProfileSession &) = delete;
  SamJobProfileSession &operator=(const SamJobProfileSession &) = delete;
  ~SamJobProfileSession();

  void RecordMpiInit(std::uint64_t begin_ns, std::uint64_t end_ns,
                     int mpi_status) noexcept;
  void BeginRankProcessAt(std::uint64_t begin_ns,
                          std::size_t logical_rank,
                          std::size_t logical_size) noexcept;
  void BindRuntimeIdentity(std::uint64_t process_group_fingerprint,
                           std::size_t affinity_cpu_count) noexcept;
  void RecordBootstrapMpiControlCall(
      sam::benchmark::NativeMpiOperation operation,
      std::uint64_t begin_ns, std::uint64_t end_ns,
      int mpi_status) noexcept;
  sam::benchmark::PerformanceProfileRecorder *recorder() noexcept;
  void EndRankProcessAt(std::uint64_t end_ns) noexcept;
  void RecordMpiFinalize(std::uint64_t begin_ns,
                         std::uint64_t end_ns,
                         int mpi_status) noexcept;
  RankProfileArtifacts WriteAfterMpiFinalize(
      const RankProfileArtifactIdentity &identity);
  bool enabled() const noexcept;
  std::size_t interval_capacity() const noexcept;

 private:
  class Impl;
  explicit SamJobProfileSession(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sam::app

#endif  // SAM_APP_SAM_JOB_PROFILE_SESSION_H_
