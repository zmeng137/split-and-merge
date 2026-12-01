#ifndef SAM_BENCHMARK_PERFORMANCE_PROFILE_SCHEMA_H_
#define SAM_BENCHMARK_PERFORMANCE_PROFILE_SCHEMA_H_

#include "benchmark/performance_profile.h"

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace sam::benchmark {
/// Stable names shared by live prefix snapshots and final receipts.
const char* ExclusiveActivityCategoryName(ExclusiveActivityCategory category);


struct DurationNs final {
  ProfileObservationState state;
  std::uint64_t value_ns;
  UnavailableReason unavailable_reason;
};

DurationNs ObservedDurationNs(std::uint64_t value_ns) noexcept;
DurationNs UnavailableDurationNs(UnavailableReason reason) noexcept;

struct RankProfileTimings final {
  DurationNs mpi_init_wall_ns;
  DurationNs rank_process_wall_ns;
  DurationNs mpi_finalize_wall_ns;
  DurationNs sam_job_wall_ns;
  DurationNs stage6_wall_ns;
  DurationNs runner_wall_ns;
  DurationNs measurement_product_wall_ns;
  DurationNs final_job_publication_wall_ns;
};

enum class ProfileFailureCode : std::uint8_t {
  kIntervalStructureFailure,
  kTraceCapacityOverflow,
  kClockFailure,
  kArtifactWriteFailure,
};

struct ProfileFailure final {
  ProfileFailureCode code;
  std::string reason;
};

struct ExactMedianNs final {
  std::uint64_t lower_middle_ns;
  std::uint64_t upper_middle_ns;
  std::string canonical_decimal;
};

struct RankProfileArtifactIdentity final {
  std::string experiment_id;
  std::string attempt_id;
  std::string source_commit;
  std::string job_document_sha256;
  std::string executable_sha256;
  std::string profile_root_binding_sha256;
};

ExactMedianNs ExactMedianNanoseconds(std::vector<std::uint64_t> values);

struct ExclusiveTraceReceipt final {
  std::string relative_path;
  std::uint64_t bytes;
  std::uint64_t record_capacity;
  std::uint64_t record_count;
  std::uint64_t timer_resolution_ns;
  bool overflowed;
  std::string sha256;
  std::string format = "sam.exclusive-interval-trace.v1";
};

struct RankMemoryEvidenceArtifactReceipt final {
  std::string relative_path;
  std::uint64_t bytes;
  std::string sha256;
};

struct RankProfileReceiptInput final {
  RankProfileArtifactIdentity identity;
  ExclusiveTraceReceipt trace;
  ExclusiveLedgerAnalysis ledger;
  RankProfileTimings timings;
  std::uint32_t logical_rank;
  std::optional<ProfileFailure> failure = std::nullopt;
  std::optional<RankMemoryEvidenceArtifactReceipt> memory_evidence =
      std::nullopt;
};

struct RunnerPerformanceProfileInput final {
  std::vector<PerformanceProfileSnapshot> rank_snapshots;
  std::uint64_t job_fingerprint;
  std::string circuit_fingerprint;
  std::optional<nlohmann::ordered_json> thread_decision = std::nullopt;
};

ExclusiveTraceReceipt WriteExclusiveIntervalTrace(
    const std::filesystem::path &path,
    const ExclusiveIntervalLedger &ledger,
    std::uint64_t timer_resolution_ns);

nlohmann::ordered_json BuildRankProfileReceiptJson(
    const RankProfileReceiptInput &input);

/// Final rank-local counters; requires no MPI aggregation and keeps overlapped
/// worker arithmetic as nonadditive diagnostics outside the control-thread ledger.
nlohmann::ordered_json BuildRankProfileDiagnosticsJson(
    const PerformanceProfileSnapshot &snapshot);

nlohmann::ordered_json BuildRunnerPerformanceProfileJson(
    const RunnerPerformanceProfileInput &input);

nlohmann::ordered_json BuildObservedMetricJson(
    std::uint64_t calls, std::uint64_t total_ns);
nlohmann::ordered_json BuildUnavailableMetricJson(UnavailableReason reason);
nlohmann::ordered_json BuildUnobservedByDesignMetricJson();

}  // namespace sam::benchmark

#endif  // SAM_BENCHMARK_PERFORMANCE_PROFILE_SCHEMA_H_
