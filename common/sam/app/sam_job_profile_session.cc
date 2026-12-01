#include "app/sam_job_profile_session.h"
#include "app/sam_profile_capacity.h"

#include "contracts/sha256.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include <fcntl.h>
#include <time.h>
#include <unistd.h>

namespace sam::app {
namespace {

namespace fs = std::filesystem;

std::uint64_t Duration(const std::uint64_t begin,
                       const std::uint64_t end) noexcept {
  return end >= begin ? end - begin : 0;
}

std::uint64_t MonotonicResolutionNanoseconds() noexcept {
  timespec resolution{};
  if (::clock_getres(CLOCK_MONOTONIC, &resolution) != 0 ||
      resolution.tv_sec < 0 || resolution.tv_nsec < 0) {
    return 1;
  }
  const auto seconds = static_cast<std::uint64_t>(resolution.tv_sec);
  const auto nanoseconds = static_cast<std::uint64_t>(resolution.tv_nsec);
  if (seconds >
      (std::numeric_limits<std::uint64_t>::max() - nanoseconds) /
          UINT64_C(1000000000)) {
    return 1;
  }
  return std::max<std::uint64_t>(
      1, seconds * UINT64_C(1000000000) + nanoseconds);
}

std::string ErrnoMessage(const char *operation) {
  return std::string(operation) + ": " + std::strerror(errno);
}

void WriteAll(const int descriptor, const std::string &bytes) {
  std::size_t offset = 0;
  while (offset < bytes.size()) {
    const auto written =
        ::write(descriptor, bytes.data() + offset, bytes.size() - offset);
    if (written < 0 && errno == EINTR) continue;
    if (written <= 0) throw std::runtime_error(ErrnoMessage("write receipt"));
    offset += static_cast<std::size_t>(written);
  }
}

void WriteNewFile(const fs::path &path, const std::string &bytes) {
  const int descriptor = ::open(path.c_str(),
                                O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC,
                                0600);
  if (descriptor < 0) {
    if (errno == EEXIST) {
      throw std::invalid_argument("rank profile output already exists");
    }
    throw std::runtime_error(ErrnoMessage("open receipt"));
  }
  try {
    WriteAll(descriptor, bytes);
    if (::fsync(descriptor) != 0) {
      throw std::runtime_error(ErrnoMessage("fsync receipt"));
    }
    if (::close(descriptor) != 0) {
      throw std::runtime_error(ErrnoMessage("close receipt"));
    }
  } catch (...) {
    ::close(descriptor);
    ::unlink(path.c_str());
    throw;
  }
}

std::string RankStem(const std::size_t logical_rank) {
  if (logical_rank > 99999) {
    throw std::invalid_argument("profile rank exceeds five-digit naming");
  }
  std::string digits = std::to_string(logical_rank);
  return "rank-" + std::string(5 - digits.size(), '0') + digits;
}

sam::benchmark::ExclusiveCapturePolicy ConfiguredCapturePolicy() {
  const char *value = std::getenv("SAM_PROFILE_CAPTURE_POLICY");
  using P = sam::benchmark::ExclusiveCapturePolicy;
  if (value == nullptr || std::strcmp(value, "full-intervals-v1") == 0)
    return P::kFullIntervals;
  if (std::strcmp(value, "online-exclusive-sums-v1") == 0)
    return P::kOnlineExclusiveSums;
  throw std::invalid_argument("SAM_PROFILE_CAPTURE_POLICY must be full-intervals-v1 or online-exclusive-sums-v1");
}

void PublicationEvent(std::size_t rank, const char *event,
                      std::uint64_t elapsed_ns) noexcept {
  std::fprintf(stderr, "SAM_PROFILE_PUBLICATION rank=%zu event=%s elapsed_ns=%llu\n",
               rank, event, static_cast<unsigned long long>(elapsed_ns));
}

}  // namespace

class SamJobProfileSession::Impl final {
 public:
  struct BootstrapCall final {
    sam::benchmark::NativeMpiOperation operation;
    std::uint64_t begin_ns;
    std::uint64_t end_ns;
    int mpi_status;
  };

  Impl(fs::path root, const std::size_t capacity,
       sam::benchmark::ProfileClock clock,
       sam::benchmark::ProfileThreadTokenProvider thread_token)
      : profile_root(std::move(root)),
        storage(sam::benchmark::AllocatePerformanceProfileStorage(
            capacity, thread_token)),
        clock(clock) {}

  void StartRecorder(const std::uint64_t fingerprint,
                     const std::size_t affinity_cpu_count) noexcept {
    if (recorder.has_value() || !rank_started) return;
    recorder.emplace(logical_rank, logical_size, fingerprint,
                     affinity_cpu_count, &storage, clock);
    recorder->BeginRankProcessWindowAt(
        rank_begin, static_cast<std::uint32_t>(logical_rank));
    for (std::size_t index = 0; index < bootstrap_count; ++index) {
      const auto &call = bootstrap_calls[index];
      recorder->RecordNative(
          call.operation, sam::benchmark::ProfileSourceSite::kSamJobMain,
          call.begin_ns, call.end_ns,
          {sam::benchmark::LogicalPayloadState::kUnavailable, 0, 0,
           sam::benchmark::UnavailableReason::kNotApplicable},
          call.mpi_status);
    }
  }

  fs::path profile_root;
  sam::benchmark::PerformanceProfileStorage storage;
  sam::benchmark::ProfileClock clock;
  std::optional<sam::benchmark::PerformanceProfileRecorder> recorder;
  std::size_t logical_rank = 0;
  std::size_t logical_size = 0;
  std::uint64_t process_group_fingerprint = 0;
  std::uint64_t mpi_init_begin = 0;
  std::uint64_t mpi_init_end = 0;
  std::uint64_t rank_begin = 0;
  std::uint64_t rank_end = 0;
  std::uint64_t mpi_finalize_begin = 0;
  std::uint64_t mpi_finalize_end = 0;
  bool mpi_init_complete = false;
  bool rank_started = false;
  bool rank_complete = false;
  bool mpi_finalize_complete = false;
  std::array<BootstrapCall, 2> bootstrap_calls{};
  std::size_t bootstrap_count = 0;
};

SamJobProfileSession::SamJobProfileSession(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

SamJobProfileSession SamJobProfileSession::CreateDisabled() noexcept {
  return SamJobProfileSession(nullptr);
}

SamJobProfileSession SamJobProfileSession::CreateEnabledBeforeMpiInit(
    const fs::path &profile_root,
    const sam::benchmark::ProfileClock clock,
    const std::uint64_t frozen_interval_capacity) {
  if (!profile_root.is_absolute()) {
    throw std::invalid_argument("performance profile root must be absolute");
  }
  if (!fs::is_directory(profile_root)) {
    throw std::invalid_argument(
        "performance profile root must be an existing directory");
  }
  if (clock == nullptr) {
    throw std::invalid_argument("performance profile clock is missing");
  }
  const auto capacity = ResolveSamProfileIntervalCapacity(
      frozen_interval_capacity, std::getenv("SAM_PROFILE_INTERVAL_CAPACITY"));
  auto impl = std::make_unique<Impl>(
      profile_root, static_cast<std::size_t>(capacity), clock,
      sam::benchmark::CurrentProfileThreadToken);
  impl->storage.capture_policy = ConfiguredCapturePolicy();
  return SamJobProfileSession(std::move(impl));
}

#if defined(SAM_PERFORMANCE_PROFILE_TEST_HOOKS)
SamJobProfileSession SamJobProfileSession::CreateForTest(
    const fs::path &profile_root, const std::size_t interval_capacity,
    const sam::benchmark::ProfileClock clock,
    const sam::benchmark::ProfileThreadTokenProvider thread_token) {
  if (!profile_root.is_absolute() || !fs::is_directory(profile_root) ||
      interval_capacity == 0 || clock == nullptr || thread_token == nullptr) {
    throw std::invalid_argument("test performance profile setup is invalid");
  }
  return SamJobProfileSession(std::make_unique<Impl>(
      profile_root, interval_capacity, clock, thread_token));
}
#endif

SamJobProfileSession::SamJobProfileSession(SamJobProfileSession &&) noexcept =
    default;
SamJobProfileSession &SamJobProfileSession::operator=(
    SamJobProfileSession &&) noexcept = default;
SamJobProfileSession::~SamJobProfileSession() = default;

void SamJobProfileSession::RecordMpiInit(
    const std::uint64_t begin_ns, const std::uint64_t end_ns,
    const int mpi_status) noexcept {
  if (impl_ == nullptr || mpi_status != MPI_SUCCESS || end_ns < begin_ns) {
    return;
  }
  impl_->mpi_init_begin = begin_ns;
  impl_->mpi_init_end = end_ns;
  impl_->mpi_init_complete = true;
}

void SamJobProfileSession::BeginRankProcessAt(
    const std::uint64_t begin_ns, const std::size_t logical_rank,
    const std::size_t logical_size) noexcept {
  if (impl_ == nullptr || impl_->rank_started || logical_size == 0 ||
      logical_rank >= logical_size ||
      logical_rank > std::numeric_limits<std::uint32_t>::max()) {
    return;
  }
  impl_->logical_rank = logical_rank;
  impl_->logical_size = logical_size;
  impl_->rank_begin = begin_ns;
  impl_->rank_started = true;
}

void SamJobProfileSession::BindRuntimeIdentity(
    const std::uint64_t process_group_fingerprint,
    const std::size_t affinity_cpu_count) noexcept {
  if (impl_ == nullptr || !impl_->rank_started ||
      impl_->process_group_fingerprint != 0 ||
      process_group_fingerprint == 0 || affinity_cpu_count == 0) {
    return;
  }
  impl_->process_group_fingerprint = process_group_fingerprint;
  if (!impl_->recorder.has_value()) {
    impl_->StartRecorder(process_group_fingerprint, affinity_cpu_count);
  } else {
    impl_->recorder->SetProcessGroupFingerprint(process_group_fingerprint);
    impl_->recorder->SetAffinityCpuCount(affinity_cpu_count);
  }
}

void SamJobProfileSession::RecordBootstrapMpiControlCall(
    const sam::benchmark::NativeMpiOperation operation,
    const std::uint64_t begin_ns, const std::uint64_t end_ns,
    const int mpi_status) noexcept {
  if (impl_ == nullptr || !impl_->rank_started ||
      impl_->bootstrap_count == impl_->bootstrap_calls.size()) {
    return;
  }
  if (impl_->recorder.has_value()) {
    impl_->recorder->RecordNative(
        operation, sam::benchmark::ProfileSourceSite::kSamJobMain,
        begin_ns, end_ns,
        {sam::benchmark::LogicalPayloadState::kUnavailable, 0, 0,
         sam::benchmark::UnavailableReason::kNotApplicable},
        mpi_status);
    return;
  }
  impl_->bootstrap_calls[impl_->bootstrap_count++] =
      {operation, begin_ns, end_ns, mpi_status};
}

sam::benchmark::PerformanceProfileRecorder *
SamJobProfileSession::recorder() noexcept {
  if (impl_ == nullptr) return nullptr;
  impl_->StartRecorder(UINT64_C(1), 1);
  return impl_->recorder.has_value() ? &*impl_->recorder : nullptr;
}

void SamJobProfileSession::EndRankProcessAt(
    const std::uint64_t end_ns) noexcept {
  if (impl_ == nullptr || !impl_->rank_started || impl_->rank_complete) return;
  impl_->StartRecorder(UINT64_C(1), 1);
  impl_->rank_end = end_ns;
  impl_->recorder->EndRankProcessWindowAt(end_ns);
  impl_->rank_complete = true;
}

void SamJobProfileSession::RecordMpiFinalize(
    const std::uint64_t begin_ns, const std::uint64_t end_ns,
    const int mpi_status) noexcept {
  if (impl_ == nullptr || mpi_status != MPI_SUCCESS || end_ns < begin_ns) {
    return;
  }
  impl_->mpi_finalize_begin = begin_ns;
  impl_->mpi_finalize_end = end_ns;
  impl_->mpi_finalize_complete = true;
}

RankProfileArtifacts SamJobProfileSession::WriteAfterMpiFinalize(
    const RankProfileArtifactIdentity &identity) {
  if (impl_ == nullptr) {
    throw std::logic_error("performance profile session is disabled");
  }
  if (!impl_->mpi_finalize_complete) {
    throw std::logic_error("MPI_Finalize timing is incomplete");
  }
  if (!impl_->mpi_init_complete) {
    throw std::logic_error("MPI_Init timing is incomplete");
  }
  if (!impl_->rank_complete || impl_->recorder == std::nullopt) {
    throw std::logic_error("rank process timing is incomplete");
  }
  if (impl_->process_group_fingerprint == 0) {
    throw std::logic_error("runtime profile identity is incomplete");
  }
  const auto *ledger = impl_->recorder->exclusive_ledger();
  if (ledger == nullptr) {
    throw std::logic_error("rank interval ledger is missing");
  }
  const std::string stem = RankStem(impl_->logical_rank);
  const fs::path trace_path =
      impl_->profile_root / (stem + (ledger->capture_policy() ==
          sam::benchmark::ExclusiveCapturePolicy::kOnlineExclusiveSums
              ? ".exclusive-sums.json" : ".intervals.bin"));
  const fs::path receipt_path =
      impl_->profile_root / (stem + ".profile.json");
  if (fs::exists(trace_path) || fs::exists(receipt_path)) {
    throw std::invalid_argument("rank profile output already exists");
  }
  const auto publication_begin = sam::benchmark::SteadyClockNanoseconds();
  PublicationEvent(impl_->logical_rank, "trace_start", 0);
  const auto trace = sam::benchmark::WriteExclusiveIntervalTrace(
      trace_path, *ledger, MonotonicResolutionNanoseconds());
  const auto trace_end = sam::benchmark::SteadyClockNanoseconds();
  PublicationEvent(impl_->logical_rank, "trace_complete",
                   Duration(publication_begin, trace_end));
  const auto analysis = ledger->Analyze();
  const auto analysis_end = sam::benchmark::SteadyClockNanoseconds();
  PublicationEvent(impl_->logical_rank, "analysis_complete",
                   Duration(trace_end, analysis_end));
  const auto unavailable = sam::benchmark::UnavailableDurationNs(
      sam::benchmark::UnavailableReason::kNotReportedByRuntime);
  const auto snapshot = impl_->recorder->snapshot();
  const auto phase = [&](sam::benchmark::PerformanceRegion region) {
    const auto &counter = snapshot.regions[static_cast<std::size_t>(region)];
    return counter.calls == 0 ? unavailable :
        sam::benchmark::ObservedDurationNs(counter.nanoseconds);
  };
  const sam::benchmark::RankProfileTimings timings{
      sam::benchmark::ObservedDurationNs(
          Duration(impl_->mpi_init_begin, impl_->mpi_init_end)),
      sam::benchmark::ObservedDurationNs(
          Duration(impl_->rank_begin, impl_->rank_end)),
      sam::benchmark::ObservedDurationNs(
          Duration(impl_->mpi_finalize_begin, impl_->mpi_finalize_end)),
      phase(sam::benchmark::PerformanceRegion::kSamJob),
      phase(sam::benchmark::PerformanceRegion::kStage6),
      phase(sam::benchmark::PerformanceRegion::kRunner),
      phase(sam::benchmark::PerformanceRegion::kMeasurementProduct),
      phase(sam::benchmark::PerformanceRegion::kFinalJobPublication)};
  sam::benchmark::RankProfileReceiptInput receipt_input{
      identity, trace, analysis, timings,
      static_cast<std::uint32_t>(impl_->logical_rank)};
  if (snapshot.overflowed != 0) {
    receipt_input.failure = sam::benchmark::ProfileFailure{
        sam::benchmark::ProfileFailureCode::kIntervalStructureFailure,
        "native/region/semantic counter overflow or invalid observation"};
  }
  auto receipt = sam::benchmark::BuildRankProfileReceiptJson(receipt_input);
  const auto publication = phase(
      sam::benchmark::PerformanceRegion::kStage6Publication);
  receipt["timings"]["stage6_publication_wall_ns"] =
      publication.state == sam::benchmark::ProfileObservationState::kObserved
          ? nlohmann::ordered_json{{"status", "OBSERVED"},
                                    {"total_ns", publication.value_ns}}
          : nlohmann::ordered_json{{"status", "UNAVAILABLE"},
                                    {"reason", "NOT_REPORTED_BY_RUNTIME"}};
  receipt["phase_timing_semantics"] =
      "wall time of entered scopes, including failed attempts; overlapping "
      "phase walls are not additive; exclusive categories provide closure";
  const auto worker = phase(
      sam::benchmark::PerformanceRegion::kWithinBlockWorkerArithmetic);
  receipt["timings"]["within_block_worker_arithmetic_inclusive_ns"] =
      worker.state == sam::benchmark::ProfileObservationState::kObserved
          ? nlohmann::ordered_json{{"status", "OBSERVED"},
                                    {"total_ns", worker.value_ns}}
          : nlohmann::ordered_json{{"status", "UNAVAILABLE"},
                                    {"reason", "NOT_APPLICABLE"}};
  receipt["rank_local_diagnostics"] =
      sam::benchmark::BuildRankProfileDiagnosticsJson(snapshot);
  receipt["capture_policy"] = ledger->capture_policy() ==
      sam::benchmark::ExclusiveCapturePolicy::kOnlineExclusiveSums
          ? "online-exclusive-sums-v1" : "full-intervals-v1";
  receipt["observed_scope_count"] = ledger->observed_scope_count();
  receipt["capture_storage_semantics"] = ledger->capture_policy() ==
      sam::benchmark::ExclusiveCapturePolicy::kOnlineExclusiveSums
          ? "record_capacity bounds open scope depth; record_count is peak stack slots; no event timeline retained"
          : "record_capacity bounds interval count; record_count is stored intervals";
  receipt["profile_publication"] = {
      {"outside_rank_process_timing", true},
      {"trace_write_and_hash_ns", Duration(publication_begin, trace_end)},
      {"interval_analysis_ns", Duration(trace_end, analysis_end)},
      {"reserved_interval_storage_bytes",
       ledger->capacity() * sizeof(sam::benchmark::ProfileIntervalRecord)},
      {"storage_scope", "interval_records_only_excludes_analysis_scratch"}};
  if (analysis.valid) {
    using C = sam::benchmark::ExclusiveActivityCategory;
    const auto core = analysis.category_ns[static_cast<std::size_t>(C::kCoreNumerical)];
    std::uint64_t mpi = 0;
    for (std::size_t category = static_cast<std::size_t>(C::kSamMpiBlockingCollectiveCall);
         category <= static_cast<std::size_t>(C::kSamMpiFileIoCall); ++category) {
      mpi += analysis.category_ns[category];
    }
    const auto wall = Duration(impl_->rank_begin, impl_->rank_end);
    receipt["exclusive_totals_ns"] = {
        {"core_numerical", core}, {"sam_explicit_mpi", mpi},
        {"other", wall - core - mpi}, {"rank_process", wall}};
    receipt["exclusive_accounting_semantics"] =
        "MPI-funneled control-thread wall; core + SAM explicit MPI + other = "
        "rank process; provider-internal communication is included in provider "
        "wall and unobserved by design; init/finalize are separate";
  }
  receipt["rank_timed_lifetime_ns"] =
      Duration(impl_->mpi_init_begin, impl_->mpi_init_end) +
      Duration(impl_->rank_begin, impl_->rank_end) +
      Duration(impl_->mpi_finalize_begin, impl_->mpi_finalize_end);
  WriteNewFile(receipt_path, receipt.dump() + "\n");
  PublicationEvent(impl_->logical_rank, "receipt_complete",
                   Duration(publication_begin, sam::benchmark::SteadyClockNanoseconds()));
  return {trace_path,
          receipt_path,
          std::nullopt,
          trace.sha256,
          sam::Sha256Hex(sam::ComputeFileSha256(receipt_path)),
          std::nullopt};
}

bool SamJobProfileSession::enabled() const noexcept {
  return impl_ != nullptr;
}

std::size_t SamJobProfileSession::interval_capacity() const noexcept {
  return impl_ == nullptr ? 0 : impl_->storage.interval_capacity;
}

}  // namespace sam::app
