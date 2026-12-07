#include "app/sam_product_mpi_main.h"
#include "app/sam_job_cli.h"
#include "profiling/sam_profile_capacity.h"
#include "profiling/live_probe.h"
#include "profiling/native_startup_trace.h"
#include "profiling/profiled_external_call.h"
#include "core/sha256.h"
#include "runtime/rank_cpu_reservation.h"
#include "json.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <sys/stat.h>

namespace {
using nlohmann::ordered_json;
void RequireMpi(const int status, const char *message) {
  if (status != MPI_SUCCESS) throw std::runtime_error(message);
}

bool AgreeLocalSuccess(const bool local_success, const char *message) {
  const int local = local_success ? 1 : 0;
  int global = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kSamJobMain,
        [&]() noexcept { return MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN,
                           MPI_COMM_WORLD); }),
             message);
  return global == 1;
}

std::size_t CurrentAffinityCpuCount() noexcept {
  try {
    const auto reservation = sam::platform::DiscoverRankCpuReservation();
    return reservation.has_value() ? reservation->size() : 1;
  } catch (...) {
    return 1;
  }
}

std::string CompiledSourceCommit() {
#if !defined(SAM_SOURCE_COMMIT)
#error "sam-job requires SAM_SOURCE_COMMIT from the build"
#endif
  const std::string commit = SAM_SOURCE_COMMIT;
  const bool valid = commit.size() == 40 &&
                     std::all_of(commit.begin(), commit.end(), [](char byte) {
                       return (byte >= '0' && byte <= '9') ||
                              (byte >= 'a' && byte <= 'f');
                     });
  if (!valid ||
      std::all_of(commit.begin(), commit.end(),
                  [](const char byte) { return byte == '0'; })) {
    throw std::runtime_error(
        "sam-job build source commit must be a nonzero 40-digit lowercase "
        "hexadecimal value");
  }
  return commit;
}

}  // namespace

std::string sam::app::SamProductCompiledSourceCommit() { return CompiledSourceCommit(); }

sam::app::RankProfileArtifactIdentity sam::app::BuildSamProductProfileIdentity(
    const std::string &job_id, const std::string &job_bytes,
    const std::filesystem::path &profile_root) {
  const auto canonical_root = std::filesystem::canonical(profile_root);
  struct stat root_status {};
  if (::stat(canonical_root.c_str(), &root_status) != 0) {
    throw std::runtime_error("cannot stat performance profile root");
  }
  const std::string attempt_id = canonical_root.filename().string();
  if (attempt_id.empty()) {
    throw std::invalid_argument("performance profile attempt id is empty");
  }
  const std::string binding =
      canonical_root.generic_string() + '\0' +
      std::to_string(static_cast<std::uint64_t>(root_status.st_dev)) + '\0' +
      std::to_string(static_cast<std::uint64_t>(root_status.st_ino)) + '\0' +
      job_id + '\0' + attempt_id + '\n';
  return {
      job_id,
      attempt_id,
      CompiledSourceCommit(),
      sam::Sha256Hex(sam::ComputeSha256(
          reinterpret_cast<const std::uint8_t *>(job_bytes.data()),
          job_bytes.size())),
      sam::Sha256Hex(sam::ComputeFileSha256(
          std::filesystem::canonical("/proc/self/exe"))),
      sam::Sha256Hex(sam::ComputeSha256(
          reinterpret_cast<const std::uint8_t *>(binding.data()),
          binding.size()))};
}

int sam::app::RunSamProductMpiMain(
    int argc, char **argv, const SamProductMpiBody &body) {
  using sam::benchmark::RecordNativeStartup;
  using Stage=sam::benchmark::NativeStartupStage;
  RecordNativeStartup(Stage::kProfileSetupBegin);
  std::optional<std::filesystem::path> profile_root;
  sam::app::SamJobProfileSession profile =
      sam::app::SamJobProfileSession::CreateDisabled();
  try {
    profile_root =
        sam::app::FindSamJobProfileRootBeforeMpiInit(argc, argv);
    if (profile_root.has_value()) {
      profile = sam::app::SamJobProfileSession::
          CreateEnabledBeforeMpiInit(*profile_root,
              sam::benchmark::SteadyClockNanoseconds,
              sam::app::FindSamProfileIntervalCapacityBeforeMpiInit(argc, argv));
    }
  } catch (const std::exception &error) {
    std::cerr << "sam-job pre-init failure: " << error.what() << '\n';
    return 91;
  }
  RecordNativeStartup(Stage::kProfileSetupEnd);
  int provided = MPI_THREAD_SINGLE;
  RecordNativeStartup(Stage::kMpiCallBegin);
  const std::uint64_t mpi_init_begin =
      sam::benchmark::SteadyClockNanoseconds();
  const int init_status =
      MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  const std::uint64_t mpi_init_end =
      sam::benchmark::SteadyClockNanoseconds();
  RecordNativeStartup(Stage::kMpiCallEnd);
  if (init_status != MPI_SUCCESS) {
    return 90;
  }
  profile.RecordMpiInit(mpi_init_begin, mpi_init_end, init_status);
  int rank = 0;
  int size = 0;
  const std::uint64_t rank_begin =
      sam::benchmark::SteadyClockNanoseconds();
  const int rank_status = MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const std::uint64_t rank_end =
      sam::benchmark::SteadyClockNanoseconds();
  const std::uint64_t size_begin =
      sam::benchmark::SteadyClockNanoseconds();
  const int size_status = MPI_Comm_size(MPI_COMM_WORLD, &size);
  const std::uint64_t size_end =
      sam::benchmark::SteadyClockNanoseconds();
  if (rank_status != MPI_SUCCESS || size_status != MPI_SUCCESS || rank < 0 ||
      size <= 0) {
    MPI_Finalize();
    return 91;
  }
  profile.BeginRankProcessAt(mpi_init_end, static_cast<std::size_t>(rank),
                             static_cast<std::size_t>(size));
  profile.RecordBootstrapMpiControlCall(
      sam::benchmark::NativeMpiOperation::kCommRank, rank_begin, rank_end,
      rank_status);
  profile.RecordBootstrapMpiControlCall(
      sam::benchmark::NativeMpiOperation::kCommSize, size_begin, size_end,
      size_status);
  int exit_code = 1;
  std::optional<sam::app::RankProfileArtifactIdentity> profile_identity;
  {
    auto *const performance_profile = profile.recorder();
    sam::benchmark::ScopedActivePerformanceProfile active(performance_profile);
    RecordNativeStartup(Stage::kLiveProbeBegin);
    auto live_probe = sam::benchmark::LiveProbe::FromEnvironment(
        performance_profile, rank);
    RecordNativeStartup(Stage::kLiveProbeEnd);
    try {
      if (!AgreeLocalSuccess(provided >= MPI_THREAD_FUNNELED,
                             "SAM job thread support agreement failed")) {
        throw std::runtime_error("sam-job requires MPI_THREAD_FUNNELED");
      }
      exit_code = body.Run({argc, argv, MPI_COMM_WORLD, rank, size, performance_profile,
                            profile_root, profile_identity,
                            profile.interval_capacity()});
    } catch (const std::exception &error) {
      std::cerr << "rank " << rank << ": "
                << ordered_json({{"status", "error"},
                                 {"error_code", "sam_job_failed"},
                                 {"message", error.what()}})
                       .dump()
                << '\n';
    }
    // Preserve the trace after stage failures as well as successful returns.
    if (performance_profile != nullptr)
      performance_profile->LiveMilestone("run_end", 0);
    if (performance_profile != nullptr) {
      const auto snapshot = performance_profile->snapshot();
      profile.BindRuntimeIdentity(snapshot.process_group_fingerprint,
                                  CurrentAffinityCpuCount());
    }
  }
  const std::uint64_t rank_process_end =
      sam::benchmark::SteadyClockNanoseconds();
  profile.EndRankProcessAt(rank_process_end);
  const std::uint64_t mpi_finalize_begin =
      sam::benchmark::SteadyClockNanoseconds();
  const int finalize_status = MPI_Finalize();
  const std::uint64_t mpi_finalize_end =
      sam::benchmark::SteadyClockNanoseconds();
  profile.RecordMpiFinalize(mpi_finalize_begin, mpi_finalize_end,
                            finalize_status);
  if (finalize_status != MPI_SUCCESS) return 93;
  if (profile.enabled()) {
    if (!profile_identity.has_value()) return 92;
    try {
      static_cast<void>(
          profile.WriteAfterMpiFinalize(*profile_identity));
    } catch (const std::exception &error) {
      std::cerr << "rank " << rank
                << ": performance profile publication failed: "
                << error.what() << '\n';
      return 92;
    }
  }
  return exit_code;
}
