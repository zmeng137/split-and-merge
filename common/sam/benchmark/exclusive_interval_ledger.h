#ifndef SAM_BENCHMARK_EXCLUSIVE_INTERVAL_LEDGER_H_
#define SAM_BENCHMARK_EXCLUSIVE_INTERVAL_LEDGER_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace sam::benchmark {

using ProfileTimestampNs = std::uint64_t;
// Runtime tokens must not cap long-running online capture at 2^32 calls.
// Full interval v1 wire IDs remain uint32: its capacity is at most 8M.
using ProfileScopeId = std::uint64_t;
using ProfileThreadToken = std::uint64_t;
using ProfileThreadTokenProvider = ProfileThreadToken (*)() noexcept;

enum class ExclusiveCapturePolicy { kFullIntervals, kOnlineExclusiveSums };

/** Returns a stable-in-process token for the calling thread. */
ProfileThreadToken CurrentProfileThreadToken() noexcept;

inline constexpr std::size_t kExclusiveIntervalCapacity = 2'000'000;
// A diagnostic may reserve more records without changing the default cost.
// Recording stays allocation-free; analysis also enforces this memory bound.
inline constexpr std::size_t kMaxExclusiveIntervalCapacity = 8'000'000;
inline constexpr ProfileScopeId kNoProfileScope = 0;

enum class ExclusiveActivityCategory : std::uint16_t {
  kCoreNumerical,
  kSamMpiBlockingCollectiveCall,
  kSamMpiNonblockingInitiationCall,
  kSamMpiExplicitWaitOrBarrierCall,
  kSamMpiCommunicatorManagementCall,
  kSamMpiFileIoCall,
  kMemoryAndDataMovement,
  kCheckpointIo,
  kResultPublicationIo,
  kOrchestration,
  kUnattributed,
  kCount,
};

enum class ProfileSourceSite : std::uint16_t {
  kRankProcessRoot,
  kSamJobMain,
  kSamJobProductService,
  kStage6ProductService,
  kDistributedProductRuntime,
  kMeasureProductService,
  kStage6ResultBundle,
  kMpiCollectiveTransport,
  kMpiDistributedCheckpointIo,
  kCollectiveFileIo,
  kGenericFixedPartitionBackendFactory,
  kDonauResourceFacts,
  kGenericMpiRuntimeEvidence,
  kGenericMpiRuntimeProfile,
  kLingshengPlatformContextLoader,
  kMpiDistributedCoreConstructionProvider,
  kRuntimeMemoryBudget,
  kSharedFilesystemQualification,
  kThreadRuntimePreflight,
  kScalapackSvdProvider,
  kScalapackOrthogonalizationProvider,
  kScalapackGemmProvider,
  kBatchedMatrix4Kernel,
  kComplexGemmBackend,
  kLapackFactorizationBackend,
  kDistributedCircuitRunner,
  kPersistentFactorizationSlice,
  kDistributedWithinBlockGate,
  kDistributedNorm,
  kDistributedCheckpoint,
  kMeasurementArithmetic,
  kFinalNormalization,
  kPerformanceMemoryEvidence,
  kDistributedProductStateBootstrap,
  kCompleteProductPlatformContext,
  kCount,
};

/** Typed structural failures for recording and analysis. */
enum class ExclusiveLedgerError : std::uint16_t {
  kNone,
  kMissingRoot,
  kInvalidRankWindow,
  kNegativeDuration,
  kOutOfWindow,
  kWrongRank,
  kWrongThread,
  kUnknownCategory,
  kUnknownSourceSite,
  kMissingParent,
  kCrossingIntervals,
  kOpenScope,
  kCapacityOverflow,
  kIntegerOverflow,
};

/**
 * Rank-wide capture metadata and its sole allowed control thread.
 *
 * `end_ns == 0` means recording remains open. A frozen valid half-open window
 * always has `end_ns > begin_ns >= 0`, so zero is not a closed end timestamp.
 */
struct RankProcessWindow final {
  ProfileTimestampNs begin_ns;
  ProfileTimestampNs end_ns;
  std::uint32_t logical_rank;
  std::uint64_t control_thread_token;
};

/** One runtime half-open scope. The v1 wire format is encoded separately. */
struct ProfileIntervalRecord final {
  ProfileScopeId scope_id;
  ProfileScopeId parent_scope_id;
  ProfileTimestampNs begin_ns;
  ProfileTimestampNs end_ns;
  std::uint32_t logical_rank;
  std::uint64_t control_thread_token;
  ExclusiveActivityCategory category;
  ProfileSourceSite source_site;
};

static_assert(sizeof(ProfileIntervalRecord) <= 64);

/** Typed analyzer outcome for structural validation and interval accounting. */
struct ExclusiveLedgerAnalysis final {
  bool valid = false;
  ExclusiveLedgerError error = ExclusiveLedgerError::kNone;
  std::uint64_t covered_union_ns = 0;
  std::uint64_t raw_nested_overlap_ns = 0;
  std::uint64_t exclusive_overlap_ns = 0;
  std::uint64_t gap_ns = 0;
  std::uint64_t out_of_window_ns = 0;
  std::uint64_t maximum_nesting_depth = 0;
  std::array<std::uint64_t, static_cast<std::size_t>(
      ExclusiveActivityCategory::kCount)> category_ns{};
};

/**
 * Validates and charges half-open intervals to their deepest active scope.
 *
 * Structural failures are returned as ExclusiveLedgerError; this analysis may
 * allocate temporary sweep storage.
 */
ExclusiveLedgerAnalysis AnalyzeExclusiveIntervals(
    const RankProcessWindow &window,
    const ProfileIntervalRecord *records,
    std::size_t record_count);

/**
 * Fixed-storage, move-only recorder for the control thread's nested scopes.
 * Full mode retains each interval; online mode reuses closed stack slots and
 * charges each monotonic segment to the deepest scope, including parent gaps.
 * Online capacity bounds open nesting depth, not total scope count. Its records
 * are stack scratch, not a timeline; use Analyze() for exact category totals.
 *
 * Begin and end operations are noexcept and allocation-free. A structural
 * recording failure is retained in recording_error() rather than thrown.
 */
class ExclusiveIntervalLedger final {
 public:
  /** Binds caller-owned fixed storage and an optional thread-token provider. */
  ExclusiveIntervalLedger(ProfileIntervalRecord *storage,
                          std::size_t capacity,
                          ProfileThreadTokenProvider thread_token =
                              CurrentProfileThreadToken,
                          ExclusiveCapturePolicy policy =
                              ExclusiveCapturePolicy::kFullIntervals) noexcept;
  /** Transfers the fixed-storage recording state and disables the source. */
  ExclusiveIntervalLedger(ExclusiveIntervalLedger &&) noexcept;
  /** Replaces this state with another ledger's state and disables the source. */
  ExclusiveIntervalLedger &operator=(ExclusiveIntervalLedger &&) noexcept;
  ExclusiveIntervalLedger(const ExclusiveIntervalLedger &) = delete;
  ExclusiveIntervalLedger &operator=(const ExclusiveIntervalLedger &) = delete;
  /** Opens and records the required unattributed rank-process root scope. */
  void BeginRankProcessWindowAt(ProfileTimestampNs begin_ns,
                                std::uint32_t logical_rank) noexcept;
  /** Opens a child scope below the current active scope, or records an error. */
  ProfileScopeId BeginAt(ExclusiveActivityCategory category,
                         ProfileSourceSite source_site,
                         ProfileTimestampNs begin_ns) noexcept;
  /** Closes only the current active child scope. */
  void EndAt(ProfileScopeId scope_id, ProfileTimestampNs end_ns) noexcept;
  /** Closes the root after all children have closed and freezes the ledger. */
  void EndRankProcessWindowAt(ProfileTimestampNs end_ns) noexcept;
  /** Returns the recorded rank-process window. */
  const RankProcessWindow &window() const noexcept;
  /** Returns caller-owned interval storage. */
  const ProfileIntervalRecord *records() const noexcept;
  /** Returns the fixed storage capacity. */
  std::size_t capacity() const noexcept;
  /** Returns the number of reserved interval records. */
  std::size_t record_count() const noexcept;
  /** Reports whether a recording operation exhausted fixed storage. */
  bool overflowed() const noexcept;
  /** Returns the first typed recorder structural error. */
  ExclusiveLedgerError recording_error() const noexcept;
  ExclusiveCapturePolicy capture_policy() const noexcept { return policy_; }
  /// Exact accounting; online mode retains totals, not an event timeline.
  ExclusiveLedgerAnalysis Analyze() const;
  /// Read-only exact prefix with open scopes, available only for online capture.
  /// Does not close scopes or change later accounting. Call on the owner thread.
  std::optional<ExclusiveLedgerAnalysis> OnlinePrefixAt(
      ProfileTimestampNs timestamp) const noexcept;
  std::uint64_t observed_scope_count() const noexcept { return scope_count_; }

 private:
  friend struct ExclusiveIntervalLedgerTestAccess;
  bool ChargeOnline(ProfileTimestampNs timestamp) noexcept;
  ExclusiveCapturePolicy policy_ = ExclusiveCapturePolicy::kFullIntervals;
  ExclusiveLedgerAnalysis online_{};
  std::size_t depth_ = 0;
  std::uint64_t scope_count_ = 0;
  ProfileTimestampNs last_timestamp_ = 0;
  ProfileIntervalRecord *storage_;
  std::size_t capacity_;
  std::size_t record_count_ = 0;
  ProfileScopeId active_scope_id_ = kNoProfileScope;
  RankProcessWindow window_{};
  bool window_open_ = false;
  bool overflowed_ = false;
  ExclusiveLedgerError recording_error_ = ExclusiveLedgerError::kNone;
  ProfileThreadTokenProvider thread_token_ = CurrentProfileThreadToken;
};

}  // namespace sam::benchmark

#endif  // SAM_BENCHMARK_EXCLUSIVE_INTERVAL_LEDGER_H_
