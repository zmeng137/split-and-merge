#include "sam_x86/run_cli.h"
#include "app/sam_run_cli.h"
#include "contracts/sha256.h"
#include "contracts/strict_json.h"
#include "sam_x86/parallel_memory.h"

#include <stdexcept>
#include <limits>

namespace sam::x86 {
RunCli ParseRunCli(int argc, char** argv) {
  const auto args = app::ParseSamRunArguments(argc, argv, 2, false, true);
  const bool has_plan = args.values.count("--plan") != 0;
  const bool has_job = args.values.count("--job") != 0;
  if (has_plan == has_job)
    throw std::invalid_argument("x86 run requires exactly one of --plan or --job");
  RunCli result;
  std::filesystem::path job;
  if (has_plan) {
    result.plan_path = std::filesystem::absolute(args.values.at("--plan")).lexically_normal();
    job = result.plan_path->string() + ".job.json";
  } else {
    job = args.values.at("--job");
  }
  result.job_arguments = app::BuildSamJobRunArguments(args, job, false);
  return result;
}

void ValidateLaunchPlan(const std::string& plan_bytes, const std::string& job_bytes,
                        const app::SamJobRequest& resolved_job) {
  const auto plan = ParseStrictJson(plan_bytes);
  if (!plan.is_object() || plan.value("schema", "") != "sam.x86.launch.v2" ||
      plan.value("kind", "") != "circuit")
    throw std::invalid_argument("x86 --plan requires a local sam.x86.launch.v2 circuit plan; regenerate legacy plans or use --job");
  if (!plan.contains("job_sha256") ||
      plan.at("job_sha256") != Sha256Hex(ComputeSha256(
          reinterpret_cast<const std::uint8_t*>(job_bytes.data()), job_bytes.size())))
    throw std::invalid_argument("x86 plan job digest differs from the loaded job");
  const auto& resources = plan.at("resources");
  const auto exact = [&](const char* key, std::uint64_t expected) {
    const auto& value = resources.at(key);
    return value.is_number_integer() && value == expected;
  };
  if (!exact("required_nodes", 1) || !exact("world_ranks", 8) ||
      !exact("ranks_per_node", 8) || !exact("threads_per_rank", 1))
    throw std::invalid_argument("x86 plan requires fixed 1N/8R/1T");
  const auto job = ParseStrictJson(job_bytes);
  const bool serial=job.at("execution").value("regroup_mode","parallel")=="serial_incremental_qr";
  if (serial != plan.contains("native_circuit_plan"))
    throw std::invalid_argument("x86 serial mode requires a frozen native circuit plan");
  const auto& memory = job.at("execution").at("memory_bytes_per_rank");
  if (!memory.is_number_unsigned() || memory.get<std::uint64_t>() == 0 ||
      memory.get<std::uint64_t>() > std::numeric_limits<std::uint64_t>::max() / 8 ||
      !exact("rank_memory_ceiling", memory.get<std::uint64_t>()) ||
      !exact("node_memory_ceiling", memory.get<std::uint64_t>() * 8))
    throw std::invalid_argument("x86 plan memory differs from the loaded job");
  nlohmann::json parallel_memory;
  if (!serial) {
    parallel_memory=BuildParallelCircuitMemory(resolved_job);
    RequireParallelCircuitMemory(parallel_memory,memory.get<std::uint64_t>(),
                                 memory.get<std::uint64_t>()*8);
    if (plan.contains("parallel_memory_plan") &&
        plan.at("parallel_memory_plan")!=parallel_memory)
      throw std::invalid_argument("x86 parallel memory plan differs from the task lifetime model");
  } else if (plan.contains("parallel_memory_plan")) {
    throw std::invalid_argument("x86 serial plan contains a parallel memory plan");
  }
  // Old launch.v2 files did not publish these advisory vectors. Accept those
  // unchanged; once any new field is present, require the complete contract.
  if (resources.contains("rank_peak_bytes") || resources.contains("node_peak_bytes") ||
      resources.contains("memory_estimate_kind") || resources.contains("memory_status")) {
    const auto bounded = [&](const char* key, std::size_t count, std::uint64_t ceiling) {
      const auto& values=resources.at(key);
      if (!values.is_array() || values.size()!=count) return false;
      for (const auto& value:values)
        if (!value.is_number_unsigned() || value.get<std::uint64_t>()>ceiling) return false;
      return true;
    };
    if (!bounded("rank_peak_bytes",8,memory.get<std::uint64_t>()) ||
        !bounded("node_peak_bytes",1,memory.get<std::uint64_t>()*8) ||
        resources.at("memory_status")!="NOT_VERIFIED" ||
        resources.at("memory_estimate_kind")!=
            ((serial||plan.contains("parallel_memory_plan"))?"native-lifetime-plan":"budget-upper-bound"))
      throw std::invalid_argument("x86 plan memory peak metadata is inconsistent");
    if (serial) {
      const auto& native=plan.at("native_circuit_plan").at("resources");
      if (resources.at("rank_peak_bytes")!=native.at("rank_peak_bytes") ||
          resources.at("node_peak_bytes")!=native.at("node_peak_bytes"))
        throw std::invalid_argument("x86 serial memory peaks differ from the native plan");
    } else if (plan.contains("parallel_memory_plan")) {
      if (resources.at("rank_peak_bytes")!=parallel_memory.at("rank_peak_bytes") ||
          resources.at("node_peak_bytes")!=parallel_memory.at("node_peak_bytes"))
        throw std::invalid_argument("x86 parallel memory peaks differ from the task lifetime model");
    } else {
      for (const auto& value:resources.at("rank_peak_bytes"))
        if (value!=memory) throw std::invalid_argument("x86 parallel peak envelope differs from budget");
      if (resources.at("node_peak_bytes").at(0)!=memory.get<std::uint64_t>()*8)
        throw std::invalid_argument("x86 parallel node envelope differs from budget");
    }
  } else if (plan.contains("parallel_memory_plan")) {
    throw std::invalid_argument("x86 parallel memory plan is missing peak metadata");
  }
}
}  // namespace sam::x86
