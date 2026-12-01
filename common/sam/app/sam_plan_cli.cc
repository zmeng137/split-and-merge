#include "app/sam_plan_cli.h"
#include "benchmark/profile_capacity.h"

#include <cstdlib>
#include <set>
#include <stdexcept>

namespace sam::app {
SamRunArguments ParseSamPlanArguments(int argc, char** argv) {
  SamRunArguments result;
  const std::set<std::string> keys = {
      "--job", "--deployment", "--output", "--scientific-plan", "--resume", "--result-root",
      "--performance-profile-capacity"};
  for (int i = 2; i < argc; ++i) {
    const std::string key = argv[i];
    if (key == "--performance-profile") {
      if (!result.values.emplace(key,"true").second)
        throw std::invalid_argument("duplicate performance profile flag");
      continue;
    }
    if (key == "--diagnostic-retention") {
      if (result.diagnostic) throw std::invalid_argument("duplicate diagnostic flag");
      result.diagnostic = true;
      continue;
    }
    if (!keys.count(key)) throw std::invalid_argument("unknown plan option: " + key);
    if (i + 1 >= argc) throw std::invalid_argument("option requires a value: " + key);
    const std::string value = argv[++i];
    if (value.empty() || value.rfind("--", 0) == 0)
      throw std::invalid_argument("option requires a nonempty value: " + key);
    if (key == "--performance-profile-capacity")
      (void)benchmark::ParseProfileIntervalCapacity(value);
    if (!result.values.emplace(key, value).second)
      throw std::invalid_argument("duplicate plan option: " + key);
  }
  for (const auto* key : {"--job", "--deployment", "--output"})
    if (!result.values.count(key)) throw std::invalid_argument(std::string("missing required option: ") + key);
  return result;
}

void FreezeSamPlanPerformanceProfile(const SamRunArguments& args,
    nlohmann::ordered_json* circuit_job, bool& deployment_enabled,
    std::uint64_t& deployment_capacity) {
  bool job_enabled = false;
  std::uint64_t job_capacity = 0;
  if (circuit_job && circuit_job->at("execution").contains("performance_profile")) {
    const auto& profile = circuit_job->at("execution").at("performance_profile");
    if (!profile.is_object() || !profile.contains("enabled") ||
        !profile.at("enabled").is_boolean())
      throw std::invalid_argument("job performance_profile enabled must be boolean");
    for (const auto& item : profile.items())
      if (item.key() != "enabled" && item.key() != "interval_capacity")
        throw std::invalid_argument("unknown job performance_profile field");
    job_enabled = profile.at("enabled").get<bool>();
    if (profile.contains("interval_capacity")) {
      const auto& value = profile.at("interval_capacity");
      if (!value.is_number_integer() ||
          (!value.is_number_unsigned() && value.get<std::int64_t>() <= 0))
        throw std::invalid_argument("job profile interval_capacity must be an exact positive integer");
      job_capacity = benchmark::ValidateProfileIntervalCapacity(value.get<std::uint64_t>());
    }
  }
  if (deployment_capacity)
    (void)benchmark::ValidateProfileIntervalCapacity(deployment_capacity);
  const bool enabled = args.values.count("--performance-profile") ||
      job_enabled || deployment_enabled;
  const auto override = args.values.find("--performance-profile-capacity");
  if (!enabled) {
    if (override != args.values.end() || job_capacity || deployment_capacity)
      throw std::invalid_argument("profile interval capacity requires enabled profiling");
    return;
  }
  std::uint64_t capacity = 0;
  if (override != args.values.end()) {
    capacity = benchmark::ParseProfileIntervalCapacity(override->second);
  } else {
    if (job_capacity && deployment_capacity && job_capacity != deployment_capacity)
      throw std::invalid_argument("job and deployment profile interval capacities conflict");
    capacity = job_capacity ? job_capacity : deployment_capacity;
    if (!capacity) {
      const char* environment = std::getenv("SAM_PROFILE_INTERVAL_CAPACITY");
      capacity = environment ? benchmark::ParseProfileIntervalCapacity(environment)
                             : benchmark::kExclusiveIntervalCapacity;
    }
  }
  if (circuit_job)
    (*circuit_job)["execution"]["performance_profile"] =
        {{"enabled", true}, {"interval_capacity", capacity}};
  deployment_enabled = true;
  deployment_capacity = capacity;
}
}  // namespace sam::app
