#include "app/sam_run_cli.h"

#include <set>
#include <stdexcept>

namespace sam::app {
namespace {
const std::set<std::string> kPreflightOptions = {
    "--platform-context", "--environment-profile", "--thread-context",
    "--thread-catalog", "--thread-launch-plan"};
}

SamRunArguments ParseSamRunArguments(int argc, char** argv, int first,
                                    bool torus, bool allow_job) {
  SamRunArguments result;
  const std::set<std::string> keys = {
      "--plan", "--thread-api", "--performance-profile-root",
      "--live-qualification", "--qualification-tool",
      "--plan-receipt", "--plan-receipt-sha256"};
  if (first < 0 || first > argc || argv == nullptr)
    throw std::invalid_argument("invalid run argument range");
  for (int i = first; i < argc; i += 2) {
    if (i + 1 >= argc) throw std::invalid_argument("option requires a value");
    if (argv[i] == nullptr || argv[i + 1] == nullptr ||
        argv[i][0] == '\0' || argv[i + 1][0] == '\0')
      throw std::invalid_argument("option or value is empty");
    const std::string key = argv[i], value = argv[i + 1];
    if (value.rfind("--", 0) == 0)
      throw std::invalid_argument("option requires a value: " + key);
    if (key == "--group-qualification") {
      result.qualifications.push_back(value);
      continue;
    }
    const bool circuit_option = !torus &&
        (key == "--layer-gate-root" || key == "--representation" ||
         key == "--factor-diagnostics");
    if (!keys.count(key) && !kPreflightOptions.count(key) && !circuit_option &&
        !(allow_job && !torus && key == "--job"))
      throw std::invalid_argument("unknown run option: " + key);
    if (!result.values.emplace(key, value).second)
      throw std::invalid_argument("duplicate run option: " + key);
  }
  return result;
}

std::vector<std::string> BuildSamJobRunArguments(
    const SamRunArguments& args, const std::filesystem::path& job,
    bool platform_preflight) {
  std::vector<std::string> words = {
      "run", "--job", std::filesystem::absolute(job).lexically_normal().string()};
  for (const auto& item : args.values) {
    if (item.first == "--layer-gate-root" ||
        item.first == "--performance-profile-root" ||
        (platform_preflight && kPreflightOptions.count(item.first))) {
      words.push_back(item.first);
      words.push_back(std::filesystem::absolute(item.second).lexically_normal().string());
    }
  }
  return words;
}
}  // namespace sam::app
