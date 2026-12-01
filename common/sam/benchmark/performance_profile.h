#ifndef SAM_BENCHMARK_PERFORMANCE_PROFILE_H_
#define SAM_BENCHMARK_PERFORMANCE_PROFILE_H_

#include "json.hpp"
#include "benchmark/exclusive_interval_ledger.h"
#include "platform/thread_budget_selector.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace sam::benchmark {

/// Coarse runner and numerical-kernel regions observed by SAM.
enum class PerformanceRegion : std::uint16_t {
  kRunnerPreparation,
  kLayerCompilation,
  kLayerExecution,
  kLayerCheckpoint,
  kFinalNorm,
  kFinalCheckpoint,
  kPzgesvdWorkspaceQuery,
  kPzgesvdFactorization,
  kPzgeqrfWorkspaceQuery,
  kPzgeqrfFactorization,
  kPzgelqfWorkspaceQuery,
  kPzgelqfFactorization,
  kPzgemm,
  kRunnerTimingReduction,
  kProfileAggregation,
  kCheckpointPlanEncode,
  kCheckpointPayloadOpen,
  kCheckpointPayloadWrite,
  kCheckpointPayloadSync,
  kCheckpointChecksumReadback,
  kCheckpointFinalIndexWrite,
  kCheckpointFinalVerification,
  kCheckpointRename,
  kCheckpointDirectorySync,
  kWithinBlockPlan,
  kWithinBlockPack,
  kWithinBlockProtocol,
  kWithinBlockPayload,
  kWithinBlockUnpackValidate,
  kWithinBlockGateArithmetic,
  kWithinBlockLocalTasks,
  kWithinBlockCandidateAllocation,
  kWithinBlockCandidateValidation,
  kWithinBlockMetadata,
  kWithinBlockTransaction,
  kWithinBlockCommit,
  kSvdTensorToMatrix,
  kSvdProviderPrepare,
  kSvdInputConversion,
  kSvdOutputConversion,
  kSvdRetention,
  kSvdLeftInverseRedistribution,
  kSvdRightInverseRedistribution,
  kSvdSliceCommit,
  kNormPlan,
  kNormEnvironmentDistribution,
  kNormTensorPackTransfer,
  kNormLocalContraction,
  kNormPartialReduction,
  kNormFinalVerification,
  kNormSchmidt,
  kNormScaleCandidate,
  kNormCommit,
  kNormPostCommitVerification,
  kRedistributionMetadata,
  kRedistributionPayload,
  kSamJob,
  kStage6,
  kRunner,
  kMeasurementProduct,
  kFinalJobPublication,
  kStage6Publication,
  kWithinBlockWorkerArithmetic,
  kCount,
};

/// Numerical kernels whose exact geometry is useful for performance analysis.
enum class KernelKind : std::uint8_t {
  kPzgesvd,
  kCount,
};

/// One checked kernel call before conversion to the fixed-width snapshot.
struct KernelObservationInput final {
  KernelKind kind;
  std::size_t rows;
  std::size_t columns;
  std::array<std::size_t, 2> process_grid;
  std::array<std::size_t, 2> tile_shape;
  std::uint64_t begin;
  std::uint64_t end;
};

/// Fixed-width form safe for rank aggregation as raw bytes.
struct KernelProfileObservation final {
  std::uint64_t kind;
  std::uint64_t rows;
  std::uint64_t columns;
  std::uint64_t process_rows;
  std::uint64_t process_columns;
  std::uint64_t tile_rows;
  std::uint64_t tile_columns;
  std::uint64_t nanoseconds;
};

/// Operations at the correctness-preserving CollectiveTransport boundary.
enum class SemanticTransportOperation : std::uint8_t {
  kAgree,
  kExchange,
  kExchangeFixedWords,
  kCount,
};

/// MPI primitives directly issued by SAM's MPI transport.
enum class NativeMpiOperation : std::uint16_t {
  kAllreduce,
  kAllgather,
  kAllgatherv,
  kBcast,
  kIsend,
  kIrecv,
  kWaitall,
  kWaitsome,
  kBarrier,
  kCommDup,
  kCommSplit,
  kCommSplitType,
  kCommFree,
  kCommSetErrhandler,
  kFileOpen,
  kFileSetErrhandler,
  kFileWriteAt,
  kFileSync,
  kFileClose,
  kCommRank,
  kCommSize,
  kQueryThread,
  kCommGroup,
  kGroupTranslateRanks,
  kGroupFree,
  kGetProcessorName,
  kGetLibraryVersion,
  kInitialized,
  kFinalized,
  kGetCount,
  kErrorString,
  kAbort,
  kAlltoall,
  kCount,
};

enum class MpiEnvelopeOperation : std::uint8_t {
  kInitThread,
  kFinalize,
  kCount,
};

enum class MpiCallClass : std::uint8_t {
  kBlockingCollective,
  kNonblockingInitiation,
  kExplicitWaitOrBarrier,
  kCommunicatorManagement,
  kFileIo,
  kRuntimeControl,
};

enum class ProfileObservationState : std::uint8_t {
  kObserved,
  kUnavailable,
  kUnobservedByDesign,
};

enum class UnavailableReason : std::uint8_t {
  kNotReportedByRuntime,
  kCounterNotSupported,
  kTraceOverflow,
  kInvalidIntervalStructure,
  kUpstreamStageFailed,
  kNotApplicable,
};

enum class LogicalPayloadState : std::uint8_t {
  kObserved,
  kUnavailable,
};

struct LogicalPayloadBytes final {
  LogicalPayloadState state;
  std::uint64_t outbound_bytes;
  std::uint64_t inbound_bytes;
  UnavailableReason unavailable_reason;
};

MpiCallClass MpiCallClassForOperation(NativeMpiOperation operation) noexcept;
ExclusiveActivityCategory ExclusiveCategoryForMpiCall(
    MpiCallClass call_class) noexcept;

/// Saturating observations for one operation or region.
struct ProfileCounter final {
  std::uint64_t calls;
  std::uint64_t outbound_bytes;
  std::uint64_t inbound_bytes;
  std::uint64_t nanoseconds;
};

inline constexpr std::size_t kOperationKeyBucketCapacity = 16384;
inline constexpr std::size_t kKernelObservationCapacity = 64;

/// Fixed-capacity attribution for one exact event/phase operation key.
struct OperationKeyProfileBucket final {
  std::uint64_t occupied;
  std::uint64_t event_id;
  std::uint64_t phase_ordinal;
  std::array<ProfileCounter,
             static_cast<std::size_t>(SemanticTransportOperation::kCount)>
      operations;
};

/// Rank-local recorder state; legacy exporters retain the complete key table.
struct PerformanceProfileSnapshot final {
  std::uint64_t logical_rank;
  std::uint64_t logical_size;
  std::uint64_t process_group_fingerprint;
  std::uint64_t affinity_cpu_count;
  std::uint64_t overflowed;
  /// Sticky once operation-key capacity is exhausted. Aggregate counters keep
  /// recording, while all event-key detail freezes at one coherent boundary.
  std::uint64_t operation_key_detail_frozen;
  /// Sticky for every failure except bounded operation-key detail exhaustion.
  std::uint64_t non_detail_overflowed;
  std::array<ProfileCounter,
             static_cast<std::size_t>(PerformanceRegion::kCount)>
      regions;
  std::array<ProfileCounter,
             static_cast<std::size_t>(SemanticTransportOperation::kCount)>
      semantic_transport;
  std::array<ProfileCounter,
             static_cast<std::size_t>(NativeMpiOperation::kCount)>
      native_mpi;
  std::array<LogicalPayloadState,
             static_cast<std::size_t>(NativeMpiOperation::kCount)>
      native_mpi_logical_payload_state;
  std::array<UnavailableReason,
             static_cast<std::size_t>(NativeMpiOperation::kCount)>
      native_mpi_logical_payload_unavailable_reason;
  std::array<OperationKeyProfileBucket, kOperationKeyBucketCapacity>
      operation_keys;
  std::uint64_t kernel_observation_count;
  std::array<KernelProfileObservation, kKernelObservationCapacity>
      kernel_observations;
};

#define SAM_COMPACT_PERFORMANCE_PROFILE 1
/// Bounded exchange payload: event-key detail never enters an all-rank buffer.
struct PerformanceProfileSummary final {
  std::uint64_t logical_rank;
  std::uint64_t logical_size;
  std::uint64_t process_group_fingerprint;
  std::uint64_t affinity_cpu_count;
  std::uint64_t overflowed;
  std::array<ProfileCounter,
             static_cast<std::size_t>(PerformanceRegion::kCount)>
      regions;
  std::array<ProfileCounter,
             static_cast<std::size_t>(SemanticTransportOperation::kCount)>
      semantic_transport;
  std::array<ProfileCounter,
             static_cast<std::size_t>(NativeMpiOperation::kCount)>
      native_mpi;
  std::array<LogicalPayloadState,
             static_cast<std::size_t>(NativeMpiOperation::kCount)>
      native_mpi_logical_payload_state;
  std::array<UnavailableReason,
             static_cast<std::size_t>(NativeMpiOperation::kCount)>
      native_mpi_logical_payload_unavailable_reason;
  std::uint64_t kernel_observation_count;
  std::array<KernelProfileObservation, kKernelObservationCapacity>
      kernel_observations;
  std::uint64_t state_generation;
  std::uint64_t operation_key_count;
  std::uint64_t detail_bytes;
  std::array<std::uint8_t, 32> detail_sha256;
};

PerformanceProfileSummary SummarizePerformanceProfile(
    const PerformanceProfileSnapshot &snapshot, std::uint64_t detail_bytes,
    const std::string &detail_sha256, std::uint64_t state_generation = 0);
std::string PerformanceProfileDetailFilename(std::uint64_t logical_rank);
nlohmann::ordered_json BuildRankPerformanceDetailJson(
    const PerformanceProfileSnapshot &snapshot, std::uint64_t job_fingerprint,
    const std::string &circuit_fingerprint, std::uint64_t state_generation = 0);
void ValidateRankPerformanceDetailJson(
    const nlohmann::ordered_json &detail, const PerformanceProfileSummary &summary,
    std::uint64_t job_fingerprint, const std::string &circuit_fingerprint);
/// Rebuild and validate every global aggregate/schema field once per document.
void ValidateCompactPerformanceProfileJson(const nlohmann::ordered_json &profile);
/// Validate one detached rank document against the compact global receipt.
/// The caller separately authenticates file bytes against the recorded digest.
void ValidatePerformanceProfileDetailJson(
    const nlohmann::ordered_json &profile, const nlohmann::ordered_json &detail,
    std::size_t logical_rank);
nlohmann::ordered_json BuildCompactPerformanceProfileJson(
    const std::vector<PerformanceProfileSummary> &summaries,
    std::uint64_t job_fingerprint, const std::string &circuit_fingerprint,
    std::optional<nlohmann::ordered_json> thread_decision = std::nullopt);


using ProfileClock = std::uint64_t (*)() noexcept;

/// Non-owning observer invoked only on the recorder's owning thread.
class LiveProfileSink {
 public:
  virtual ~LiveProfileSink() = default;
  virtual void Completed(const PerformanceProfileSnapshot &snapshot) noexcept = 0;
  virtual void Milestone(const PerformanceProfileSnapshot &snapshot,
                         const char *event, std::size_t layer) noexcept = 0;
};
const char *PerformanceRegionName(PerformanceRegion region) noexcept;
const char *NativeMpiOperationName(NativeMpiOperation operation) noexcept;

struct PerformanceProfileStorage final {
  std::unique_ptr<ProfileIntervalRecord[]> interval_records;
  std::size_t interval_capacity = 0;
  ExclusiveCapturePolicy capture_policy = ExclusiveCapturePolicy::kFullIntervals;
  ProfileThreadTokenProvider thread_token_provider =
      CurrentProfileThreadToken;
  PerformanceProfileStorage() = default;
  PerformanceProfileStorage(PerformanceProfileStorage &&) noexcept = default;
  PerformanceProfileStorage &operator=(PerformanceProfileStorage &&) noexcept =
      default;
  PerformanceProfileStorage(const PerformanceProfileStorage &) = delete;
  PerformanceProfileStorage &operator=(const PerformanceProfileStorage &) =
      delete;
};

PerformanceProfileStorage AllocatePerformanceProfileStorage(
    std::size_t interval_capacity,
    ProfileThreadTokenProvider thread_token = CurrentProfileThreadToken);

/// Already-verified job-wide decision facts recorded by profiler and Stage 6.
/// This structure describes effective state and has no configuration effects.
struct ThreadDecisionAuthorityInput final {
  sam::platform::ThreadBudgetSelection selection;
  std::size_t affinity_cpu_count;
  bool local_affinity_disjoint;
  std::array<std::size_t, 2> process_grid;
  std::optional<std::string> affinity_layout_sha256;
  std::optional<std::string> catalog_schema;
  std::optional<std::string> catalog_qualification_identity;
  std::optional<std::string> environment_profile_sha256;
  std::map<std::string, std::string> environment;
};

/// Builds the single canonical decision event reused by every output sink.
nlohmann::ordered_json BuildThreadDecisionAuthorityJson(
    const ThreadDecisionAuthorityInput &input);

/// Returns a monotonic nanosecond timestamp for production profiling.
std::uint64_t SteadyClockNanoseconds() noexcept;

/// Nonallocating rank-local recorder used only when profiling is enabled.
class PerformanceProfileRecorder final {
 public:
  PerformanceProfileRecorder(std::size_t logical_rank,
                             std::size_t logical_size,
                             std::uint64_t process_group_fingerprint,
                             std::size_t affinity_cpu_count,
                             ProfileClock clock = SteadyClockNanoseconds)
      noexcept;
  PerformanceProfileRecorder(std::size_t logical_rank,
                             std::size_t logical_size,
                             std::uint64_t process_group_fingerprint,
                             std::size_t affinity_cpu_count,
                             PerformanceProfileStorage *storage,
                             ProfileClock clock = SteadyClockNanoseconds)
      noexcept;

  PerformanceProfileRecorder(const PerformanceProfileRecorder &) = delete;
  PerformanceProfileRecorder &operator=(const PerformanceProfileRecorder &) =
      delete;
  PerformanceProfileRecorder(PerformanceProfileRecorder &&) noexcept =
      default;
  PerformanceProfileRecorder &operator=(PerformanceProfileRecorder &&) noexcept =
      default;

  std::uint64_t Now() const noexcept;
  void BeginRankProcessWindowAt(std::uint64_t begin_ns,
                                std::uint32_t logical_rank) noexcept;
  ProfileScopeId BeginExclusiveAt(ExclusiveActivityCategory category,
                                  ProfileSourceSite source_site,
                                  std::uint64_t begin_ns) noexcept;
  void EndExclusiveAt(ProfileScopeId scope_id,
                      std::uint64_t end_ns) noexcept;
  void EndRankProcessWindowAt(std::uint64_t end_ns) noexcept;
  const ExclusiveIntervalLedger *exclusive_ledger() const noexcept;
  /// Replaces setup-time process-group metadata after runtime discovery.
  void SetProcessGroupFingerprint(
      std::uint64_t process_group_fingerprint) noexcept;
  /// Replaces setup-time affinity metadata after runtime discovery.
  void SetAffinityCpuCount(std::size_t affinity_cpu_count) noexcept;
  void RecordRegion(PerformanceRegion region, std::uint64_t begin,
                    std::uint64_t end) noexcept;
  /// Records a named local region together with exact byte traffic.
  void RecordRegionBytes(PerformanceRegion region, std::uint64_t begin,
                         std::uint64_t end, std::size_t outbound_bytes,
                         std::size_t inbound_bytes) noexcept;
  /// Appends one validated fixed-capacity numerical-kernel observation.
  void RecordKernel(const KernelObservationInput &observation) noexcept;
  void RecordSemantic(SemanticTransportOperation operation,
                      std::uint64_t begin, std::uint64_t end,
                      std::size_t outbound_bytes,
                      std::size_t inbound_bytes, std::uint64_t event_id,
                      std::uint64_t phase_ordinal) noexcept;
  /// Adds exact semantic frame and byte totals while charging one elapsed span.
  void RecordSemanticBatch(SemanticTransportOperation operation,
                           std::size_t semantic_frame_count,
                           std::uint64_t begin, std::uint64_t end,
                           std::size_t outbound_bytes,
                           std::size_t inbound_bytes,
                           std::uint64_t event_id,
                           std::uint64_t phase_ordinal) noexcept;
  void RecordNative(NativeMpiOperation operation, std::uint64_t begin,
                    std::uint64_t end, std::size_t outbound_bytes,
                    std::size_t inbound_bytes) noexcept;
  void RecordNative(NativeMpiOperation operation,
                    ProfileSourceSite source_site,
                    std::uint64_t begin_ns,
                    std::uint64_t end_ns,
                    LogicalPayloadBytes logical_bytes,
                    int mpi_status) noexcept;
  PerformanceProfileSnapshot snapshot() const noexcept;
  void SetLiveSink(LiveProfileSink *sink) noexcept { live_sink_ = sink; }
  void LiveMilestone(const char *event, std::size_t layer) noexcept {
    if (live_sink_ != nullptr) live_sink_->Milestone(snapshot_, event, layer);
  }

 private:
  PerformanceProfileSnapshot snapshot_{};
  LiveProfileSink *live_sink_ = nullptr;
  ProfileClock clock_;
  std::optional<ExclusiveIntervalLedger> exclusive_ledger_;
};

class ScopedExclusiveActivity final {
 public:
  ScopedExclusiveActivity(PerformanceProfileRecorder *recorder,
                          ExclusiveActivityCategory category,
                          ProfileSourceSite source_site) noexcept;
  ~ScopedExclusiveActivity() noexcept;

  ScopedExclusiveActivity(const ScopedExclusiveActivity &) = delete;
  ScopedExclusiveActivity &operator=(const ScopedExclusiveActivity &) = delete;

  void EndAt(std::uint64_t end_ns) noexcept;

 private:
  PerformanceProfileRecorder *recorder_;
  ProfileScopeId scope_id_;
};

/// Binds the one recorder to the MPI-funneled calling thread. Worker threads
/// see no recorder; the explicit recorder's ledger still checks its owner.
PerformanceProfileRecorder *ActivePerformanceProfileRecorder() noexcept;
class ScopedActivePerformanceProfile final {
 public:
  explicit ScopedActivePerformanceProfile(PerformanceProfileRecorder *recorder);
  ~ScopedActivePerformanceProfile() noexcept;
  ScopedActivePerformanceProfile(const ScopedActivePerformanceProfile &) = delete;
  ScopedActivePerformanceProfile &operator=(const ScopedActivePerformanceProfile &) = delete;
 private:
  PerformanceProfileRecorder *previous_;
};

/// RAII scope that is a no-op for a null recorder.
class ScopedPerformanceRegion final {
 public:
  ScopedPerformanceRegion(PerformanceProfileRecorder *recorder,
                          PerformanceRegion region) noexcept;
  ~ScopedPerformanceRegion() noexcept;
  void End() noexcept;

  ScopedPerformanceRegion(const ScopedPerformanceRegion &) = delete;
  ScopedPerformanceRegion &operator=(const ScopedPerformanceRegion &) = delete;

 private:
  PerformanceProfileRecorder *recorder_;
  PerformanceRegion region_;
  std::uint64_t begin_;
  ProfileScopeId scope_id_;
};

/// Complete cumulative counters; event-key detail remains in the final receipt.
/// Includes every native MPI operation, zero counters and recorded kernel shapes.
nlohmann::ordered_json BuildRankPerformanceCountersJson(
    const PerformanceProfileSnapshot &snapshot);

/// Validates rank identity and builds a deterministic post-run receipt.
nlohmann::ordered_json BuildPerformanceProfileJson(
    const std::vector<PerformanceProfileSnapshot> &snapshots,
    std::uint64_t job_fingerprint,
    const std::string &circuit_fingerprint,
    std::optional<nlohmann::ordered_json> thread_decision = std::nullopt);

}  // namespace sam::benchmark

#endif  // SAM_BENCHMARK_PERFORMANCE_PROFILE_H_
