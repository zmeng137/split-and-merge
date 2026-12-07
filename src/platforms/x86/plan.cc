#include "platforms/x86/plan.h"
#include "app/sam_job_contract.h"
#include "app/sam_plan_cli.h"
#include "core/sha256.h"
#include "core/strict_json.h"
#include "planning/scientific_plan.h"
#include "runtime/runtime_memory_budget.h"
#include "platforms/lingsheng/resource_plan_json.h"
#include "platforms/lingsheng/job_plan_json.h"
#include "platforms/x86/circuit_adapter.h"
#include "platforms/x86/parallel_memory.h"

#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace sam::x86 {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;
constexpr std::size_t kMaximumJsonBytes = 16U << 20;
void Require(bool valid, const char* message) {
  if (!valid) throw std::invalid_argument(message);
}
Json ReadJson(const fs::path& path) {
  Require(fs::file_size(path) <= kMaximumJsonBytes, "JSON input exceeds 16 MiB");
  std::ifstream input(path, std::ios::binary);
  Require(bool(input), "cannot open JSON input");
  std::string bytes;
  char chunk[4096];
  while (input) {
    input.read(chunk, sizeof(chunk));
    const auto count = static_cast<std::size_t>(input.gcount());
    Require(count <= kMaximumJsonBytes - bytes.size(), "JSON input exceeds 16 MiB");
    bytes.append(chunk, count);
  }
  Require(input.eof(), "cannot read JSON input");
  ParseStrictJson(bytes);
  return Json::parse(bytes);
}
void WriteExclusive(const fs::path& path, const std::string& bytes) {
  const int fd = ::open(path.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0600);
  Require(fd >= 0, "output already exists or cannot be created");
  try {
    std::size_t offset = 0;
    while (offset < bytes.size()) {
      const auto count = ::write(fd, bytes.data() + offset, bytes.size() - offset);
      if (count < 0 && errno == EINTR) continue;
      Require(count > 0, "cannot write plan output");
      offset += static_cast<std::size_t>(count);
    }
    Require(::fsync(fd) == 0, "cannot sync plan output");
  } catch (...) { ::close(fd); throw; }
  Require(::close(fd) == 0, "cannot close plan output");
}
}  // namespace

int Plan(const app::SamRunArguments& args) {
  Require(!args.values.count("--resume"), "x86 plan does not support checkpoint resume");
  Require(!args.values.count("--result-root"), "circuit output is configured in the job execution document");
  const auto path = [&](const char* key) {
    return fs::absolute(args.values.at(key)).lexically_normal();
  };
  const auto job_path = path("--job"), output = path("--output");
  const fs::path companion = output.string() + ".job.json";
  Require(!fs::exists(output) && !fs::exists(companion), "choose fresh plan and companion output names");
  auto input = ReadJson(job_path);
  Require(input.at("schema") == "sam.job.v2", "circuit profile requires sam.job.v2");
  if (args.values.count("--scientific-plan"))
    planning::ValidateScientificPlan(ReadJson(path("--scientific-plan")), input, job_path);
  const auto science = planning::BuildScientificPlan(input, job_path);
  Require(science.at("num_sites").get<std::size_t>() <= 27, "x86 test profile supports at most 27 sites");
  auto request = lingsheng::ResourcePlanRequestFromJson(ReadJson(path("--deployment")));
  app::FreezeSamPlanPerformanceProfile(args, &input,
      request.budget.performance_profile_enabled,
      request.budget.performance_profile_interval_capacity);
  auto& execution = input.at("execution");
  Require(!execution.contains("expected_mpi_ranks"), "plan derives ranks; remove execution.expected_mpi_ranks");
  execution["expected_mpi_ranks"] = 8;
  const auto original = app::ParseSamJobRequest(input, job_path);
  const bool serial = original.stage6.regroup_mode == "serial_incremental_qr";
  Require(!serial || (!args.diagnostic && original.stage6.retention.kind == "bond-dimension"),
          "x86 serial requires fixed bond-dimension retention");
  Require(serial || args.diagnostic || original.stage6.retention.kind == "tolerance-with-cap",
          "production deployment requires truncation_tolerance and maximum_bond_dimension");
  Require(!request.requires_site_configuration, "deployment requires verified site configuration");
  Require(request.stages.empty() && request.old_blocks.empty() && request.candidate_blocks.empty() &&
              request.resident.owner_ids.empty() && request.resident.task_bindings.empty() &&
              request.resident.storage_bindings.empty() && request.resident.stage_retentions.empty() &&
              request.resident.storage_conflicts.empty(),
          "job deployment must contain profile tables, not preassigned tasks");
  Require(request.budget.node_cpus >= 8, "x86 R8T1 requires at least eight allowed CPUs");
  auto node_memory = request.budget.node_memory_bytes;
  auto rank_memory = request.budget.rank_memory_bytes;
  if (original.stage6.scheduler_allocation_limit_bytes)
    node_memory = std::min(node_memory, static_cast<std::uint64_t>(*original.stage6.scheduler_allocation_limit_bytes));
  if (original.stage6.memory_bytes_per_rank)
    rank_memory = std::min(rank_memory, static_cast<std::uint64_t>(*original.stage6.memory_bytes_per_rank));
  // Resolve against the declared allocation, not the planning host. Match
  // the persistent parallel runtime and the native serial extension exactly.
  // Deployment headroom is a separate ceiling, not a second safety reserve.
  const auto runtime_memory = platform::ResolveRuntimeMemoryBudget(
      {node_memory, std::nullopt, std::nullopt}, 8, std::nullopt,
      serial ? platform::RuntimeMemoryReservePolicy::kFivePercent
             : platform::RuntimeMemoryReservePolicy::kTenPercent);
  node_memory = lingsheng::DeploymentMemoryCeiling(node_memory, request.budget.headroom_fraction);
  rank_memory = lingsheng::DeploymentMemoryCeiling(rank_memory, request.budget.headroom_fraction);
  rank_memory = std::min({rank_memory, node_memory / 8,
      static_cast<std::uint64_t>(runtime_memory.automatic_bytes_per_rank)});
  Require(rank_memory > 0, "x86 deployment cannot provide memory for eight ranks");
  std::optional<lingsheng::PlannedSamJob> native;
  if (serial) {
    ConfigureSerialCircuitDeployment(request);
    // The native plan and its replay must consume the already-admitted cap;
    // do not apply deployment headroom again or leave the old raw quota frozen.
    request.budget.node_memory_bytes = rank_memory * 8;
    request.budget.rank_memory_bytes = rank_memory;
    request.budget.headroom_fraction = 0;
    execution.erase("expected_mpi_ranks");
    // Additional packed-gate grids are not covered by the installed 2x4 proof.
    native.emplace(lingsheng::BuildJobResourcePlan(input,job_path,request,false,{},true,true,2,0));
    input=native->job.canonical_document;
    rank_memory=native->resources.rank_memory_ceiling;
  }
  Json parallel_memory;
  if (!serial) {
    parallel_memory=BuildParallelCircuitMemory(original);
    RequireParallelCircuitMemory(parallel_memory,rank_memory,rank_memory*8);
  }
  input["execution"]["memory_bytes_per_rank"] = rank_memory;
  const auto job = app::ParseSamJobRequest(input, job_path).canonical_document.dump(2) + "\n";
  Json resources = {{"required_nodes", 1}, {"world_ranks", 8}, {"ranks_per_node", 8},
      {"threads_per_rank", 1}, {"rank_memory_ceiling", rank_memory},
      {"node_memory_ceiling", rank_memory * 8}};
  // Requirements describe task lifetimes. Deployment ceilings only admit or
  // reject them; increasing a ceiling must not inflate the reported peak.
  resources["rank_peak_bytes"]=serial?native->resources.rank_peak_bytes:
      parallel_memory.at("rank_peak_bytes").get<std::vector<std::uint64_t>>();
  resources["node_peak_bytes"]=serial?native->resources.node_peak_bytes:
      parallel_memory.at("node_peak_bytes").get<std::vector<std::uint64_t>>();
  resources["memory_estimate_kind"]="native-lifetime-plan";
  resources["memory_status"]="NOT_VERIFIED";
  Json plan = {{"schema", "sam.x86.launch.v2"}, {"kind", "circuit"}, {"resources", resources},
      {"job_sha256", Sha256Hex(ComputeSha256(reinterpret_cast<const std::uint8_t*>(job.data()), job.size()))}};
  if (serial) {
    plan["native_circuit_plan"]=lingsheng::JobPlanToJson(*native);
    (void)ReadSerialCircuitPlan(plan.dump(),output,app::ParseSamJobRequest(input,job_path));
  } else {
    plan["parallel_memory_plan"]=std::move(parallel_memory);
  }
  const auto artifact = plan.dump(2) + "\n";
  Require(job.size() <= kMaximumJsonBytes && artifact.size() <= kMaximumJsonBytes,
          "generated plan or companion exceeds JSON size limit");
  // Match LingSheng publication: a plan is visible only after its companion.
  WriteExclusive(companion, job);
  WriteExclusive(output, artifact);
  std::cout << output.string() << '\n';
  return 0;
}
}  // namespace sam::x86
