#include "app/sam_distributed_product_runtime.h"
#include "app/sam_job_cli.h"
#include "app/sam_job_entry.h"
#include "app/sam_job_contract.h"
#include "app/sam_job_product_service.h"
#include "app/sam_job_result.h"
#include "app/sam_product_mpi_main.h"
#include "app/sam_profile_capacity.h"
#include "benchmark/profiled_external_call.h"
#include "contracts/strict_json.h"
#include "json.hpp"
#include <iostream>
#include <optional>
#include <stdexcept>
#include <utility>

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

int Run(const int argc, char **argv, const int rank,
        sam::benchmark::PerformanceProfileRecorder *performance_profile,
        const std::optional<std::filesystem::path> &profile_root,
        std::optional<sam::app::RankProfileArtifactIdentity>
            *profile_identity,
        const sam::app::SamJobExecutionAdapter *adapter,
        const sam::app::SamJobInputGuard *input_guard,
        const std::uint64_t profile_interval_capacity) {
  std::optional<sam::app::SamJobCli> cli;
  bool cli_preparation_succeeded = true;
  try {
    cli.emplace(sam::app::ParseSamJobCli(argc, argv));
  } catch (...) {
    cli_preparation_succeeded = false;
  }
  if (!AgreeLocalSuccess(cli_preparation_succeeded,
                         "SAM job CLI preparation agreement failed")) {
    throw std::invalid_argument(
        "SAM job CLI preparation failed on one or more ranks");
  }
  const std::string job_path_text = cli->job_path.string();
  const std::string bytes =
      sam::app::ReadAgreedProductTextFile(MPI_COMM_WORLD, job_path_text,
          performance_profile, adapter ? adapter->MaximumInputBytes() :
              std::numeric_limits<std::size_t>::max());
  std::optional<sam::app::SamJobRequest> job;
  bool parse_succeeded = true;
  try {
    job.emplace(sam::app::ParseSamJobRequest(sam::ParseStrictJson(bytes),
                                              cli->job_path));
    if (cli->performance_profile_root != profile_root ||
        job->stage6.performance_profile_enabled != profile_root.has_value() ||
        job->stage6.performance_profile_enabled !=
            (performance_profile != nullptr)) {
      throw std::invalid_argument(
          "SAM job performance profile document, CLI root, and recorder must agree");
    }
    sam::app::RequireSamProfileIntervalCapacity(profile_interval_capacity,
        job->stage6.performance_profile_interval_capacity.value_or(0));
  } catch (const std::exception& error) {
    parse_succeeded = false;
    std::cerr << "rank " << rank << ": job input: " << error.what() << '\n';
  } catch (...) {
    parse_succeeded = false;
  }
  if (!AgreeLocalSuccess(parse_succeeded,
                         "SAM job parse agreement failed")) {
    throw std::invalid_argument(
        "SAM job parsing failed on one or more ranks");
  }
  if (input_guard != nullptr) {
    bool accepted = true;
    try { input_guard->Validate(*job, MPI_COMM_WORLD, bytes); }
    catch (const std::exception& error) {
      accepted = false;
      std::cerr << "rank " << rank << ": input guard: " << error.what() << '\n';
    }
    if (!AgreeLocalSuccess(accepted, "SAM input guard agreement failed"))
      throw std::invalid_argument("SAM input guard rejected the run");
  }
  if (profile_root.has_value()) {
    profile_identity->emplace(
        sam::app::BuildSamProductProfileIdentity(job->job_id, bytes, *profile_root));
  }
  const std::uint64_t main_fingerprint = job->fingerprint ^
      (adapter == nullptr ? 0 : UINT64_C(0x53414d4445504c31));
  std::uint64_t minimum = 0;
  std::uint64_t maximum = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kSamJobMain,
        [&]() noexcept { return MPI_Allreduce(&main_fingerprint, &minimum, 1, MPI_UINT64_T,
                           MPI_MIN, MPI_COMM_WORLD); }),
             "SAM job main fingerprint minimum failed");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kSamJobMain,
        [&]() noexcept { return MPI_Allreduce(&main_fingerprint, &maximum, 1, MPI_UINT64_T,
                           MPI_MAX, MPI_COMM_WORLD); }),
             "SAM job main fingerprint maximum failed");
  if (minimum != maximum) {
    throw std::invalid_argument("SAM job main parsed different inputs by rank");
  }
  std::unique_ptr<sam::app::SamDistributedExecutionExtension> execution_extension;
  if (adapter != nullptr) {
    bool prepared = false;
    try {
      execution_extension = adapter->BuildExtension(*job, MPI_COMM_WORLD, performance_profile);
      prepared = execution_extension != nullptr;
    } catch (const std::exception &error) {
      std::cerr << "rank " << rank << ": deployment preparation: " << error.what() << '\n';
    }
    if (!AgreeLocalSuccess(prepared, "deployment preparation agreement failed")) {
      throw std::invalid_argument("deployment preparation failed on one or more ranks");
    }
  }
  bool capacity_matches = true;
  try {
    // Guards/adapters have now authenticated the plan-bound job. A changed
    // companion between the pre-init read and collective read cannot resize it.
    sam::app::RequireSamProfileIntervalCapacity(profile_interval_capacity,
        job->stage6.performance_profile_interval_capacity.value_or(0));
  } catch (const std::exception& error) {
    capacity_matches = false;
    std::cerr << "rank " << rank << ": profile capacity: " << error.what() << '\n';
  }
  if (!AgreeLocalSuccess(capacity_matches, "profile capacity agreement failed"))
    throw std::invalid_argument("authenticated profile capacity differs from recorder");
  const auto result = sam::app::RunSamJobProduct(
      *job, MPI_COMM_WORLD, std::move(cli->layer_gate_root),
      std::move(cli->thread_runtime_preflight), performance_profile,
      execution_extension.get());
  if (rank == 0) {
    std::cout << ordered_json(
                     {{"status", sam::app::SamJobCompletionStatusName(
                                     result.status)},
                      {"result_root", result.result_root.generic_string()}})
                     .dump()
              << '\n';
  }
  return result.status == sam::app::SamJobCompletionStatus::kComplete ||
                 result.status ==
                     sam::app::SamJobCompletionStatus::kCompletedWithWarnings
             ? 0
             : 1;
}

class JobBody final : public sam::app::SamProductMpiBody {
 public:
  explicit JobBody(const sam::app::SamJobExecutionAdapter* adapter,
                   const sam::app::SamJobInputGuard* input_guard)
      : adapter_(adapter), input_guard_(input_guard) {}
  int Run(const sam::app::SamProductMpiContext& context) const override {
    return ::Run(context.argc, context.argv, context.rank, context.performance_profile,
                 context.profile_root, &context.profile_identity, adapter_, input_guard_,
                 context.profile_interval_capacity);
  }
 private:
  const sam::app::SamJobExecutionAdapter* adapter_;
  const sam::app::SamJobInputGuard* input_guard_;
};
}  // namespace

int sam::app::RunSamJobMain(
    int argc, char** argv, const SamJobExecutionAdapter* adapter,
    const SamJobInputGuard* input_guard) {
  const JobBody body(adapter, input_guard);
  return RunSamProductMpiMain(argc, argv, body);
}

int sam::app::RunSamJobInContext(const SamProductMpiContext& context,
    const SamJobExecutionAdapter* adapter,const SamJobInputGuard* input_guard) {
  return JobBody(adapter,input_guard).Run(context);
}
