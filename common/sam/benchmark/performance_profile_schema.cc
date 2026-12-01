#include "benchmark/performance_profile_schema.h"

#include "contracts/sha256.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE (1U << 0U)
#endif

namespace sam::benchmark {
namespace {

using nlohmann::ordered_json;

constexpr std::size_t kTraceHeaderSize = 64;
constexpr std::size_t kTraceRecordSize = 40;

constexpr std::array<const char *, static_cast<std::size_t>(
                                       ExclusiveActivityCategory::kCount)>
    kExclusiveCategoryNames{{"core_numerical",
                             "sam_mpi_blocking_collective_call",
                             "sam_mpi_nonblocking_initiation_call",
                             "sam_mpi_explicit_wait_or_barrier_call",
                             "sam_mpi_communicator_management_call",
                             "sam_mpi_file_io_call",
                             "memory_and_data_movement",
                             "checkpoint_io",
                             "result_publication_io",
                             "orchestration",
                             "unattributed"}};



constexpr std::array<const char *, static_cast<std::size_t>(
                                       SemanticTransportOperation::kCount)>
    kSemanticNames{{"agree", "exchange", "exchange_fixed_words"}};

struct RegionMetricSpec final {
  const char *name;
  PerformanceRegion region;
};

constexpr std::array<RegionMetricSpec, 5> kRunnerMetrics{{
    {"runner_preparation", PerformanceRegion::kRunnerPreparation},
    {"final_norm", PerformanceRegion::kFinalNorm},
    {"final_checkpoint", PerformanceRegion::kFinalCheckpoint},
    {"runner_timing_reduction", PerformanceRegion::kRunnerTimingReduction},
    {"profile_aggregation", PerformanceRegion::kProfileAggregation},
}};

constexpr std::array<RegionMetricSpec, 3> kLayerMetrics{{
    {"layer_compilation", PerformanceRegion::kLayerCompilation},
    {"layer_execution", PerformanceRegion::kLayerExecution},
    {"layer_checkpoint", PerformanceRegion::kLayerCheckpoint},
}};

constexpr std::array<RegionMetricSpec, 12> kGateMetrics{{
    {"within_block_plan", PerformanceRegion::kWithinBlockPlan},
    {"within_block_pack", PerformanceRegion::kWithinBlockPack},
    {"within_block_protocol", PerformanceRegion::kWithinBlockProtocol},
    {"within_block_payload", PerformanceRegion::kWithinBlockPayload},
    {"within_block_unpack_validate",
     PerformanceRegion::kWithinBlockUnpackValidate},
    {"within_block_gate_arithmetic",
     PerformanceRegion::kWithinBlockGateArithmetic},
    {"within_block_local_tasks", PerformanceRegion::kWithinBlockLocalTasks},
    {"within_block_candidate_allocation",
     PerformanceRegion::kWithinBlockCandidateAllocation},
    {"within_block_candidate_validation",
     PerformanceRegion::kWithinBlockCandidateValidation},
    {"within_block_metadata", PerformanceRegion::kWithinBlockMetadata},
    {"within_block_transaction", PerformanceRegion::kWithinBlockTransaction},
    {"within_block_commit", PerformanceRegion::kWithinBlockCommit},
}};

constexpr std::array<RegionMetricSpec, 36> kProviderMetrics{{
    {"pzgesvd_workspace_query", PerformanceRegion::kPzgesvdWorkspaceQuery},
    {"pzgesvd_factorization", PerformanceRegion::kPzgesvdFactorization},
    {"pzgeqrf_workspace_query", PerformanceRegion::kPzgeqrfWorkspaceQuery},
    {"pzgeqrf_factorization", PerformanceRegion::kPzgeqrfFactorization},
    {"pzgelqf_workspace_query", PerformanceRegion::kPzgelqfWorkspaceQuery},
    {"pzgelqf_factorization", PerformanceRegion::kPzgelqfFactorization},
    {"pzgemm", PerformanceRegion::kPzgemm},
    {"checkpoint_plan_encode", PerformanceRegion::kCheckpointPlanEncode},
    {"checkpoint_payload_open", PerformanceRegion::kCheckpointPayloadOpen},
    {"checkpoint_payload_write", PerformanceRegion::kCheckpointPayloadWrite},
    {"checkpoint_payload_sync", PerformanceRegion::kCheckpointPayloadSync},
    {"checkpoint_checksum_readback",
     PerformanceRegion::kCheckpointChecksumReadback},
    {"checkpoint_final_index_write",
     PerformanceRegion::kCheckpointFinalIndexWrite},
    {"checkpoint_final_verification",
     PerformanceRegion::kCheckpointFinalVerification},
    {"checkpoint_rename", PerformanceRegion::kCheckpointRename},
    {"checkpoint_directory_sync",
     PerformanceRegion::kCheckpointDirectorySync},
    {"svd_tensor_to_matrix", PerformanceRegion::kSvdTensorToMatrix},
    {"svd_provider_prepare", PerformanceRegion::kSvdProviderPrepare},
    {"svd_input_conversion", PerformanceRegion::kSvdInputConversion},
    {"svd_output_conversion", PerformanceRegion::kSvdOutputConversion},
    {"svd_retention", PerformanceRegion::kSvdRetention},
    {"svd_left_inverse_redistribution",
     PerformanceRegion::kSvdLeftInverseRedistribution},
    {"svd_right_inverse_redistribution",
     PerformanceRegion::kSvdRightInverseRedistribution},
    {"svd_slice_commit", PerformanceRegion::kSvdSliceCommit},
    {"norm_plan", PerformanceRegion::kNormPlan},
    {"norm_environment_distribution",
     PerformanceRegion::kNormEnvironmentDistribution},
    {"norm_tensor_pack_transfer",
     PerformanceRegion::kNormTensorPackTransfer},
    {"norm_local_contraction", PerformanceRegion::kNormLocalContraction},
    {"norm_partial_reduction", PerformanceRegion::kNormPartialReduction},
    {"norm_final_verification", PerformanceRegion::kNormFinalVerification},
    {"norm_schmidt", PerformanceRegion::kNormSchmidt},
    {"norm_scale_candidate", PerformanceRegion::kNormScaleCandidate},
    {"norm_commit", PerformanceRegion::kNormCommit},
    {"norm_post_commit_verification",
     PerformanceRegion::kNormPostCommitVerification},
    {"redistribution_metadata", PerformanceRegion::kRedistributionMetadata},
    {"redistribution_payload", PerformanceRegion::kRedistributionPayload},
}};

std::string ErrnoMessage(const char *const operation) {
  return std::string(operation) + ": " + std::strerror(errno);
}

void PutU16(std::uint8_t *const target, const std::uint16_t value) noexcept {
  target[0] = static_cast<std::uint8_t>(value);
  target[1] = static_cast<std::uint8_t>(value >> 8U);
}

void PutU32(std::uint8_t *const target, const std::uint32_t value) noexcept {
  for (std::size_t byte = 0; byte < 4; ++byte) {
    target[byte] = static_cast<std::uint8_t>(value >> (8U * byte));
  }
}

void PutU64(std::uint8_t *const target, const std::uint64_t value) noexcept {
  for (std::size_t byte = 0; byte < 8; ++byte) {
    target[byte] = static_cast<std::uint8_t>(value >> (8U * byte));
  }
}

void WriteAll(const int descriptor, const std::uint8_t *bytes,
              const std::size_t size) {
  std::size_t offset = 0;
  while (offset != size) {
    const ssize_t written =
        ::write(descriptor, bytes + offset, size - offset);
    if (written < 0 && errno == EINTR) continue;
    if (written <= 0) throw std::runtime_error(ErrnoMessage("write"));
    offset += static_cast<std::size_t>(written);
  }
}

bool IsRenameNoReplaceUnsupported(const int error) noexcept {
  return error == ENOSYS || error == EINVAL || error == EOPNOTSUPP ||
         error == ENOTSUP;
}

void PublishNoReplace(const std::filesystem::path &temporary,
                      const std::filesystem::path &final_path) {
#if defined(SYS_renameat2)
  if (::syscall(SYS_renameat2, AT_FDCWD, temporary.c_str(), AT_FDCWD,
                final_path.c_str(), RENAME_NOREPLACE) == 0) {
    return;
  }
  const int rename_error = errno;
  if (!IsRenameNoReplaceUnsupported(rename_error)) {
    errno = rename_error;
    throw std::runtime_error(ErrnoMessage("renameat2(trace no-replace)"));
  }
#endif
  if (::link(temporary.c_str(), final_path.c_str()) != 0) {
    throw std::runtime_error(ErrnoMessage("link(trace no-replace)"));
  }
  if (::unlink(temporary.c_str()) != 0) {
    throw std::runtime_error(ErrnoMessage("unlink(trace temporary)"));
  }
}

void FlushParentDirectory(const std::filesystem::path &parent) {
  const int descriptor =
      ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (descriptor < 0) {
    throw std::runtime_error(ErrnoMessage("open(trace parent)"));
  }
  const int sync_result = ::fsync(descriptor);
  const int sync_error = errno;
  const int close_result = ::close(descriptor);
  if (sync_result != 0) {
    errno = sync_error;
    throw std::runtime_error(ErrnoMessage("fsync(trace parent)"));
  }
  if (close_result != 0) {
    throw std::runtime_error(ErrnoMessage("close(trace parent)"));
  }
}

std::filesystem::path CreateTemporaryPath(
    const std::filesystem::path &parent,
    const std::filesystem::path &filename, int *const descriptor) {
  static std::atomic<std::uint64_t> sequence{0};
  for (std::size_t attempt = 0; attempt < 128; ++attempt) {
    const auto nonce = sequence.fetch_add(1, std::memory_order_relaxed);
    const auto candidate =
        parent / (filename.string() + ".tmp." +
                  std::to_string(static_cast<unsigned long long>(::getpid())) +
                  "." + std::to_string(nonce));
    *descriptor = ::open(candidate.c_str(),
                         O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (*descriptor >= 0) return candidate;
    if (errno != EEXIST) {
      throw std::runtime_error(ErrnoMessage("open(trace temporary)"));
    }
  }
  throw std::runtime_error("unable to reserve trace temporary file");
}

bool IsHex(const std::string &value, const std::size_t size) noexcept {
  if (value.size() != size) return false;
  return std::all_of(value.begin(), value.end(), [](const unsigned char byte) {
    return (byte >= '0' && byte <= '9') || (byte >= 'a' && byte <= 'f');
  });
}

void ValidateIdentity(const RankProfileArtifactIdentity &identity) {
  if (identity.experiment_id.empty() || identity.attempt_id.empty() ||
      !IsHex(identity.source_commit, 40) ||
      !IsHex(identity.job_document_sha256, 64) ||
      !IsHex(identity.executable_sha256, 64) ||
      !IsHex(identity.profile_root_binding_sha256, 64)) {
    throw std::invalid_argument("rank profile identity is malformed");
  }
}

bool HasParentTraversal(const std::filesystem::path &path) noexcept {
  for (const auto &component : path) {
    if (component == "..") return true;
  }
  return false;
}

void ValidateTraceReceipt(const ExclusiveTraceReceipt &trace) {
  const bool online = trace.format == "sam.exclusive-sums.v1";
  const std::filesystem::path relative(trace.relative_path);
  const bool count_overflows_bytes =
      trace.record_count >
      (std::numeric_limits<std::uint64_t>::max() - kTraceHeaderSize) /
          kTraceRecordSize;
  const std::uint64_t expected_bytes =
      count_overflows_bytes
          ? 0
          : kTraceHeaderSize + trace.record_count * kTraceRecordSize;
  if (trace.relative_path.empty() || relative.is_absolute() ||
      HasParentTraversal(relative) || trace.record_count > trace.record_capacity ||
      trace.timer_resolution_ns == 0 || count_overflows_bytes ||
      (!online && trace.bytes != expected_bytes) || trace.bytes == 0 ||
      (!online && trace.format != "sam.exclusive-interval-trace.v1") ||
      !IsHex(trace.sha256, 64)) {
    throw std::invalid_argument("exclusive trace receipt is unauthenticated");
  }
}

const char *UnavailableReasonName(const UnavailableReason reason) noexcept {
  switch (reason) {
    case UnavailableReason::kNotReportedByRuntime:
      return "NOT_REPORTED_BY_RUNTIME";
    case UnavailableReason::kCounterNotSupported:
      return "COUNTER_NOT_SUPPORTED";
    case UnavailableReason::kTraceOverflow:
      return "TRACE_OVERFLOW";
    case UnavailableReason::kInvalidIntervalStructure:
      return "INVALID_INTERVAL_STRUCTURE";
    case UnavailableReason::kUpstreamStageFailed:
      return "UPSTREAM_STAGE_FAILED";
    case UnavailableReason::kNotApplicable:
      return "NOT_APPLICABLE";
  }
  return "UNKNOWN_UNAVAILABLE_REASON";
}

const char *LedgerErrorName(const ExclusiveLedgerError error) noexcept {
  switch (error) {
    case ExclusiveLedgerError::kNone:
      return "NONE";
    case ExclusiveLedgerError::kMissingRoot:
      return "MISSING_ROOT";
    case ExclusiveLedgerError::kInvalidRankWindow:
      return "INVALID_RANK_WINDOW";
    case ExclusiveLedgerError::kNegativeDuration:
      return "NEGATIVE_DURATION";
    case ExclusiveLedgerError::kOutOfWindow:
      return "OUT_OF_WINDOW";
    case ExclusiveLedgerError::kWrongRank:
      return "WRONG_RANK";
    case ExclusiveLedgerError::kWrongThread:
      return "WRONG_THREAD";
    case ExclusiveLedgerError::kUnknownCategory:
      return "UNKNOWN_CATEGORY";
    case ExclusiveLedgerError::kUnknownSourceSite:
      return "UNKNOWN_SOURCE_SITE";
    case ExclusiveLedgerError::kMissingParent:
      return "MISSING_PARENT";
    case ExclusiveLedgerError::kCrossingIntervals:
      return "CROSSING_INTERVALS";
    case ExclusiveLedgerError::kOpenScope:
      return "OPEN_SCOPE";
    case ExclusiveLedgerError::kCapacityOverflow:
      return "CAPACITY_OVERFLOW";
    case ExclusiveLedgerError::kIntegerOverflow:
      return "INTEGER_OVERFLOW";
  }
  return "UNKNOWN_LEDGER_ERROR";
}

const char *FailureCodeName(const ProfileFailureCode code) noexcept {
  switch (code) {
    case ProfileFailureCode::kIntervalStructureFailure:
      return "INTERVAL_STRUCTURE_FAILURE";
    case ProfileFailureCode::kTraceCapacityOverflow:
      return "TRACE_CAPACITY_OVERFLOW";
    case ProfileFailureCode::kClockFailure:
      return "CLOCK_FAILURE";
    case ProfileFailureCode::kArtifactWriteFailure:
      return "ARTIFACT_WRITE_FAILURE";
  }
  return "UNKNOWN_PROFILE_FAILURE";
}

ordered_json DurationJson(const DurationNs duration) {
  if (duration.state == ProfileObservationState::kObserved) {
    return {{"status", "OBSERVED"}, {"total_ns", duration.value_ns}};
  }
  if (duration.state == ProfileObservationState::kUnobservedByDesign) {
    return BuildUnobservedByDesignMetricJson();
  }
  return BuildUnavailableMetricJson(duration.unavailable_reason);
}

ordered_json FailureJson(const ProfileFailure &failure) {
  return {{"code", FailureCodeName(failure.code)},
          {"reason", failure.reason}};
}

void AddSaturating(const std::uint64_t value,
                   std::uint64_t *const target) noexcept {
  if (value > std::numeric_limits<std::uint64_t>::max() - *target) {
    *target = std::numeric_limits<std::uint64_t>::max();
    return;
  }
  *target += value;
}

template <class CounterSelector>
ProfileCounter AggregateCounter(
    const std::vector<PerformanceProfileSnapshot> &snapshots,
    CounterSelector select) noexcept {
  ProfileCounter result{};
  for (const auto &snapshot : snapshots) {
    const ProfileCounter &counter = select(snapshot);
    AddSaturating(counter.calls, &result.calls);
    AddSaturating(counter.outbound_bytes, &result.outbound_bytes);
    AddSaturating(counter.inbound_bytes, &result.inbound_bytes);
    AddSaturating(counter.nanoseconds, &result.nanoseconds);
  }
  return result;
}

template <std::size_t Size>
ordered_json TypedRegionMetrics(
    const std::vector<PerformanceProfileSnapshot> &snapshots,
    const std::array<RegionMetricSpec, Size> &specifications) {
  ordered_json result = ordered_json::object();
  for (const auto &specification : specifications) {
    const std::size_t index =
        static_cast<std::size_t>(specification.region);
    const ProfileCounter counter = AggregateCounter(
        snapshots, [index](const PerformanceProfileSnapshot &snapshot)
                       -> const ProfileCounter & {
          return snapshot.regions.at(index);
        });
    result[specification.name] =
        BuildObservedMetricJson(counter.calls, counter.nanoseconds);
  }
  return result;
}

ordered_json LogicalPayloadJson(
    const std::vector<PerformanceProfileSnapshot> &snapshots,
    const std::size_t operation_index,
    const ProfileCounter &counter) {
  for (const auto &snapshot : snapshots) {
    if (snapshot.native_mpi_logical_payload_state.at(operation_index) ==
        LogicalPayloadState::kUnavailable) {
      ordered_json unavailable = BuildUnavailableMetricJson(
          snapshot.native_mpi_logical_payload_unavailable_reason.at(
              operation_index));
      unavailable["reason_logical_rank"] = snapshot.logical_rank;
      return unavailable;
    }
  }
  return {{"status", "OBSERVED"},
          {"outbound_bytes", counter.outbound_bytes},
          {"inbound_bytes", counter.inbound_bytes}};
}

ordered_json TypedNativeMpiMetrics(
    const std::vector<PerformanceProfileSnapshot> &snapshots) {
  ordered_json result = ordered_json::object();
  for (std::size_t index = 0; index < static_cast<std::size_t>(NativeMpiOperation::kCount); ++index) {
    const ProfileCounter counter = AggregateCounter(
        snapshots, [index](const PerformanceProfileSnapshot &snapshot)
                       -> const ProfileCounter & {
          return snapshot.native_mpi.at(index);
        });
    ordered_json metric =
        BuildObservedMetricJson(counter.calls, counter.nanoseconds);
    metric["logical_payload_bytes"] =
        LogicalPayloadJson(snapshots, index, counter);
    result[NativeMpiOperationName(static_cast<NativeMpiOperation>(index))] = std::move(metric);
  }
  return result;
}

ordered_json TypedSemanticMetrics(
    const std::vector<PerformanceProfileSnapshot> &snapshots) {
  ordered_json result = ordered_json::object();
  for (std::size_t index = 0; index < kSemanticNames.size(); ++index) {
    const ProfileCounter counter = AggregateCounter(
        snapshots, [index](const PerformanceProfileSnapshot &snapshot)
                       -> const ProfileCounter & {
          return snapshot.semantic_transport.at(index);
        });
    result[kSemanticNames[index]] =
        BuildObservedMetricJson(counter.calls, counter.nanoseconds);
  }
  return result;
}

}  // namespace

const char* ExclusiveActivityCategoryName(ExclusiveActivityCategory category) {
  return kExclusiveCategoryNames.at(static_cast<std::size_t>(category));
}


DurationNs ObservedDurationNs(const std::uint64_t value_ns) noexcept {
  return {ProfileObservationState::kObserved, value_ns,
          UnavailableReason::kNotApplicable};
}

DurationNs UnavailableDurationNs(const UnavailableReason reason) noexcept {
  return {ProfileObservationState::kUnavailable, 0, reason};
}

ExactMedianNs ExactMedianNanoseconds(std::vector<std::uint64_t> values) {
  if (values.empty()) {
    throw std::invalid_argument("median requires at least one observation");
  }
  std::sort(values.begin(), values.end());
  const std::size_t upper_index = values.size() / 2;
  const std::size_t lower_index = (values.size() - 1) / 2;
  const std::uint64_t lower = values[lower_index];
  const std::uint64_t upper = values[upper_index];
  std::string decimal;
  if (values.size() % 2 != 0) {
    decimal = std::to_string(upper);
  } else {
    const std::uint64_t floor_average =
        lower / 2 + upper / 2 + (lower % 2 + upper % 2) / 2;
    decimal = std::to_string(floor_average);
    if ((lower % 2 + upper % 2) % 2 != 0) decimal += ".5";
  }
  return {lower, upper, std::move(decimal)};
}

ExclusiveTraceReceipt WriteExclusiveIntervalTrace(
    const std::filesystem::path &path,
    const ExclusiveIntervalLedger &ledger,
    const std::uint64_t timer_resolution_ns) {
  if (path.empty() || path.filename().empty() || timer_resolution_ns == 0) {
    throw std::invalid_argument("exclusive trace path or timer is invalid");
  }
  if (std::filesystem::exists(path)) {
    throw std::invalid_argument("exclusive trace output already exists");
  }
  if (ledger.record_count() > ledger.capacity() ||
      (ledger.record_count() != 0 && ledger.records() == nullptr)) {
    throw std::invalid_argument("exclusive trace ledger storage is invalid");
  }
  if (ledger.record_count() >
      (std::numeric_limits<std::uint64_t>::max() - kTraceHeaderSize) /
          kTraceRecordSize) {
    throw std::overflow_error("exclusive trace byte size overflow");
  }

  const std::filesystem::path parent =
      path.parent_path().empty() ? std::filesystem::path(".")
                                 : path.parent_path();
  int descriptor = -1;
  const std::filesystem::path temporary =
      CreateTemporaryPath(parent, path.filename(), &descriptor);
  bool temporary_exists = true;
  const bool online = ledger.capture_policy() ==
      ExclusiveCapturePolicy::kOnlineExclusiveSums;
  try {
    if (online) {
      const auto analysis = ledger.Analyze();
      ordered_json categories = ordered_json::object();
      for (std::size_t i = 0; i < analysis.category_ns.size(); ++i)
        categories[kExclusiveCategoryNames[i]] = analysis.category_ns[i];
      const ordered_json summary{
          {"schema", "sam.exclusive-sums.v1"},
          {"logical_rank", ledger.window().logical_rank},
          {"control_thread_token", ledger.window().control_thread_token},
          {"begin_ns", ledger.window().begin_ns},
          {"end_ns", ledger.window().end_ns},
          {"observed_scope_count", ledger.observed_scope_count()},
          {"stack_capacity", ledger.capacity()},
          {"peak_stack_depth", ledger.record_count()},
          {"valid", analysis.valid}, {"error", LedgerErrorName(analysis.error)},
          {"overflowed", ledger.overflowed()},
          {"covered_union_ns", analysis.covered_union_ns},
          {"raw_nested_overlap_ns", analysis.raw_nested_overlap_ns},
          {"exclusive_category_ns", std::move(categories)},
          {"semantics", "exact online deepest-scope wall sums; gaps charged to active parent; individual timestamps and call ordering not retained"}};
      const std::string bytes = summary.dump() + "\n";
      WriteAll(descriptor, reinterpret_cast<const std::uint8_t *>(bytes.data()), bytes.size());
    } else {
      std::array<std::uint8_t, kTraceHeaderSize> header{};
      constexpr std::array<std::uint8_t, 8> magic{
          {'S', 'A', 'M', 'P', 'R', 'F', 'T', 'R'}};
      std::copy(magic.begin(), magic.end(), header.begin());
      PutU32(header.data() + 8, 1);
      PutU32(header.data() + 12, kTraceHeaderSize);
      PutU32(header.data() + 16, kTraceRecordSize);
      PutU32(header.data() + 20, 0);
      PutU64(header.data() + 24, ledger.window().logical_rank);
      PutU64(header.data() + 32, ledger.capacity());
      PutU64(header.data() + 40, ledger.record_count());
      PutU64(header.data() + 48, timer_resolution_ns);
      PutU64(header.data() + 56, ledger.overflowed() ? 1 : 0);
      WriteAll(descriptor, header.data(), header.size());

      // Preserve the v1 wire layout while avoiding one syscall per 40-byte scope.
      // Fixed scratch storage bounds memory independently of the trace capacity.
      std::array<std::uint8_t, (64 * 1024 / kTraceRecordSize) * kTraceRecordSize> batch{};
      std::size_t used = 0;
      for (std::size_t index = 0; index < ledger.record_count(); ++index) {
        const ProfileIntervalRecord &source = ledger.records()[index];
        auto *record = batch.data() + used;
        PutU32(record, source.logical_rank);
        PutU64(record + 4, source.control_thread_token);
        PutU16(record + 12,
               static_cast<std::uint16_t>(source.category));
        PutU16(record + 14,
               static_cast<std::uint16_t>(source.source_site));
        if (source.parent_scope_id > UINT32_MAX || source.scope_id > UINT32_MAX)
          throw std::invalid_argument("v1 interval scope ID exceeds uint32 wire range");
        PutU32(record + 16, static_cast<std::uint32_t>(source.parent_scope_id));
        PutU32(record + 20, static_cast<std::uint32_t>(source.scope_id));
        PutU64(record + 24, source.begin_ns);
        PutU64(record + 32, source.end_ns);
        used += kTraceRecordSize;
        if (used == batch.size()) {
          WriteAll(descriptor, batch.data(), used);
          used = 0;
        }
      }
      if (used != 0) WriteAll(descriptor, batch.data(), used);
    }
    if (::fsync(descriptor) != 0) {
      throw std::runtime_error(ErrnoMessage("fsync(trace)"));
    }
    if (::close(descriptor) != 0) {
      descriptor = -1;
      throw std::runtime_error(ErrnoMessage("close(trace)"));
    }
    descriptor = -1;
    PublishNoReplace(temporary, path);
    temporary_exists = false;
    FlushParentDirectory(parent);
  } catch (...) {
    if (descriptor >= 0) ::close(descriptor);
    if (temporary_exists) ::unlink(temporary.c_str());
    throw;
  }

  const std::uint64_t bytes =
      online ? std::filesystem::file_size(path) :
      kTraceHeaderSize + ledger.record_count() * kTraceRecordSize;
  if (std::filesystem::file_size(path) != bytes) {
    throw std::runtime_error("exclusive trace size verification failed");
  }
  return {path.filename().generic_string(),
          bytes,
          static_cast<std::uint64_t>(ledger.capacity()),
          static_cast<std::uint64_t>(ledger.record_count()),
          timer_resolution_ns,
          ledger.overflowed(),
          sam::Sha256Hex(sam::ComputeFileSha256(path)),
          online ? "sam.exclusive-sums.v1" : "sam.exclusive-interval-trace.v1"};
}

ordered_json BuildObservedMetricJson(const std::uint64_t calls,
                                     const std::uint64_t total_ns) {
  return {{"status", "OBSERVED"}, {"calls", calls}, {"total_ns", total_ns}};
}

ordered_json BuildUnavailableMetricJson(const UnavailableReason reason) {
  return {{"status", "UNAVAILABLE"},
          {"reason", UnavailableReasonName(reason)}};
}

ordered_json BuildUnobservedByDesignMetricJson() {
  return {{"status", "UNOBSERVED_BY_DESIGN"}};
}

ordered_json BuildRankProfileReceiptJson(
    const RankProfileReceiptInput &input) {
  ValidateIdentity(input.identity);
  ValidateTraceReceipt(input.trace);

  ordered_json timings{
      {"mpi_init_wall_ns", DurationJson(input.timings.mpi_init_wall_ns)},
      {"rank_process_wall_ns",
       DurationJson(input.timings.rank_process_wall_ns)},
      {"mpi_finalize_wall_ns",
       DurationJson(input.timings.mpi_finalize_wall_ns)},
      {"sam_job_wall_ns", DurationJson(input.timings.sam_job_wall_ns)},
      {"stage6_wall_ns", DurationJson(input.timings.stage6_wall_ns)},
      {"runner_wall_ns", DurationJson(input.timings.runner_wall_ns)},
      {"measurement_product_wall_ns",
       DurationJson(input.timings.measurement_product_wall_ns)},
      {"final_job_publication_wall_ns",
       DurationJson(input.timings.final_job_publication_wall_ns)}};

  ordered_json categories = ordered_json::object();
  for (std::size_t index = 0; index < input.ledger.category_ns.size();
       ++index) {
    categories[kExclusiveCategoryNames[index]] = input.ledger.category_ns[index];
  }

  ordered_json invalid_reason = nullptr;
  if (input.failure.has_value()) {
    invalid_reason = FailureJson(*input.failure);
  } else if (input.trace.overflowed) {
    invalid_reason = FailureJson(
        {ProfileFailureCode::kTraceCapacityOverflow,
         "exclusive interval trace capacity was exhausted"});
  } else if (!input.ledger.valid) {
    invalid_reason = FailureJson(
        {ProfileFailureCode::kIntervalStructureFailure,
         LedgerErrorName(input.ledger.error)});
  }
  const bool profile_valid = input.ledger.valid && !input.trace.overflowed &&
                             !input.failure.has_value();

  ordered_json result{
      {"schema", "sam.performance_rank_receipt.v1"},
      {"logical_rank", input.logical_rank},
      {"identity",
       {{"experiment_id", input.identity.experiment_id},
        {"attempt_id", input.identity.attempt_id},
        {"source_commit", input.identity.source_commit},
        {"job_document_sha256", input.identity.job_document_sha256},
        {"executable_sha256", input.identity.executable_sha256},
        {"profile_root_binding_sha256",
         input.identity.profile_root_binding_sha256}}},
      {"timings", std::move(timings)},
      {"exclusive_interval_trace_receipt",
       {{"relative_path", input.trace.relative_path},
        {"format", input.trace.format},
        {"bytes", input.trace.bytes},
        {"record_capacity", input.trace.record_capacity},
        {"record_count", input.trace.record_count},
        {"timer_resolution_ns", input.trace.timer_resolution_ns},
        {"overflowed", input.trace.overflowed},
        {"sha256", input.trace.sha256}}},
      {"exclusive_interval_structure",
       {{"covered_union_ns", input.ledger.covered_union_ns},
        {"raw_nested_overlap_ns", input.ledger.raw_nested_overlap_ns},
        {"exclusive_overlap_ns", input.ledger.exclusive_overlap_ns},
        {"gap_ns", input.ledger.gap_ns},
        {"out_of_window_ns", input.ledger.out_of_window_ns},
        {"maximum_nesting_depth", input.ledger.maximum_nesting_depth},
        {"error", LedgerErrorName(input.ledger.error)}}},
      {"exclusive_category_ns", std::move(categories)},
      {"profile_valid", profile_valid},
      {"invalid_reason", std::move(invalid_reason)}};
  result["memory_evidence_artifact_receipt"] = nullptr;
  if (input.memory_evidence.has_value()) {
    result["memory_evidence_artifact_receipt"] =
        {{"relative_path", input.memory_evidence->relative_path},
         {"bytes", input.memory_evidence->bytes},
         {"sha256", input.memory_evidence->sha256}};
  }
  return result;
}


ordered_json BuildRankProfileDiagnosticsJson(
    const PerformanceProfileSnapshot &snapshot) {
  const std::vector<PerformanceProfileSnapshot> ranks{snapshot};
  auto provider = TypedRegionMetrics(ranks, kProviderMetrics);
  provider["internal_communication"] = BuildUnobservedByDesignMetricJson();
  return {{"gate", TypedRegionMetrics(ranks, kGateMetrics)},
          {"provider", std::move(provider)},
          {"native_mpi", TypedNativeMpiMetrics(ranks)},
          {"semantic_transport", TypedSemanticMetrics(ranks)},
          {"worker_arithmetic_semantics",
           "within_block_gate_arithmetic includes joined async worker walls; "
           "these can overlap MPI and are not additive to exclusive categories"}};
}

ordered_json BuildRunnerPerformanceProfileJson(
    const RunnerPerformanceProfileInput &input) {
  std::vector<PerformanceProfileSnapshot> ordered_snapshots =
      input.rank_snapshots;
  std::sort(ordered_snapshots.begin(), ordered_snapshots.end(),
            [](const PerformanceProfileSnapshot &left,
               const PerformanceProfileSnapshot &right) {
              return left.logical_rank < right.logical_rank;
            });
  const ordered_json validated_v1 = BuildPerformanceProfileJson(
      ordered_snapshots, input.job_fingerprint, input.circuit_fingerprint,
      input.thread_decision);
  ordered_json provider =
      TypedRegionMetrics(ordered_snapshots, kProviderMetrics);
  provider["internal_communication"] =
      BuildUnobservedByDesignMetricJson();
  ordered_json result{{"schema", "sam.performance_profile.v2"},
                      {"job_fingerprint", input.job_fingerprint},
                      {"circuit_fingerprint", input.circuit_fingerprint},
                      {"rank_count", validated_v1.at("rank_count")},
                      {"overflowed", validated_v1.at("overflowed")},
                      {"nested_diagnostics",
                       {{"runner",
                         TypedRegionMetrics(ordered_snapshots,
                                            kRunnerMetrics)},
                        {"layer",
                         TypedRegionMetrics(ordered_snapshots,
                                            kLayerMetrics)},
                        {"gate",
                         TypedRegionMetrics(ordered_snapshots,
                                            kGateMetrics)},
                        {"provider", std::move(provider)},
                        {"mpi",
                         {{"semantic_transport",
                           TypedSemanticMetrics(ordered_snapshots)},
                          {"native_operations",
                           TypedNativeMpiMetrics(ordered_snapshots)}}}}}};
  if (input.thread_decision.has_value()) {
    result["thread_decision"] = *input.thread_decision;
  }
  return result;
}

}  // namespace sam::benchmark
