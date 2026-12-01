#ifndef SAM_APP_SAM_PROFILE_CAPACITY_H_
#define SAM_APP_SAM_PROFILE_CAPACITY_H_

#include "benchmark/profile_capacity.h"
#include "contracts/strict_json.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace sam::app {

// Zero means an older input that did not freeze recorder capacity. Resolve the
// environment before allocating storage, without changing process environment.
inline std::uint64_t ResolveSamProfileIntervalCapacity(
    const std::uint64_t frozen_capacity, const char* environment_value) {
  if (frozen_capacity != 0)
    benchmark::ValidateProfileIntervalCapacity(frozen_capacity);
  if (environment_value != nullptr) {
    const auto configured =
        benchmark::ParseProfileIntervalCapacity(environment_value);
    if (frozen_capacity != 0 && configured != frozen_capacity)
      throw std::invalid_argument(
          "SAM_PROFILE_INTERVAL_CAPACITY conflicts with frozen profile capacity");
    return configured;
  }
  return frozen_capacity == 0 ? benchmark::kExclusiveIntervalCapacity
                              : frozen_capacity;
}

// Call under the caller's existing rank agreement after authenticating input.
inline void RequireSamProfileIntervalCapacity(
    const std::uint64_t actual_capacity, const std::uint64_t frozen_capacity) {
  if (frozen_capacity == 0) return;
  benchmark::ValidateProfileIntervalCapacity(frozen_capacity);
  if (actual_capacity != frozen_capacity)
    throw std::invalid_argument(
        "recorder capacity differs from authenticated profile capacity");
}

namespace profile_capacity_detail {
inline nlohmann::json ReadBoundedJson(const std::filesystem::path& path,
    const std::size_t maximum_bytes = 16U << 20U) {
  if (std::filesystem::file_size(path) > maximum_bytes)
    throw std::invalid_argument("profile capacity JSON input exceeds read limit");
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::invalid_argument("cannot open profile capacity JSON input");
  std::string bytes;
  char chunk[4096];
  while (input) {
    input.read(chunk, sizeof(chunk));
    const auto count = static_cast<std::size_t>(input.gcount());
    if (count > maximum_bytes - bytes.size())
      throw std::invalid_argument("profile capacity JSON input exceeds read limit");
    bytes.append(chunk, count);
  }
  if (!input.eof())
    throw std::invalid_argument("cannot read profile capacity JSON input");
  return ParseStrictJson(bytes);
}

inline std::uint64_t ReadCapacity(
    const nlohmann::json& document,
    const std::initializer_list<const char*> keys) {
  const auto* value = &document;
  for (const auto* key : keys) {
    if (!value->is_object())
      throw std::invalid_argument("profile capacity JSON path is not an object");
    const auto found = value->find(key);
    if (found == value->end()) return 0;
    value = &*found;
  }
  if (!value->is_number_integer() ||
      (!value->is_number_unsigned() && value->get<std::int64_t>() <= 0))
    throw std::invalid_argument("profile interval capacity must be a positive integer");
  const auto capacity = value->get<std::uint64_t>();
  benchmark::ValidateProfileIntervalCapacity(capacity);
  return capacity;
}
}  // namespace profile_capacity_detail

// Only discovers the allocation bound. Normal post-MPI input loading still
// authenticates the complete plan and rechecks the recorder's actual capacity.
inline std::uint64_t FindSamProfileIntervalCapacityBeforeMpiInit(
    const int argc, char** argv) {
  std::optional<std::filesystem::path> input_path;
  bool is_plan = false;
  for (int index = 1; index < argc; index += 2) {
    if (argv == nullptr || argv[index] == nullptr) continue;
    const std::string key = argv[index];
    if (key != "--plan" && key != "--job") continue;
    if (input_path)
      throw std::invalid_argument("profile capacity requires one plan or job input");
    if (index + 1 >= argc || argv[index + 1] == nullptr ||
        argv[index + 1][0] == '\0')
      throw std::invalid_argument("profile capacity input path is missing");
    input_path.emplace(argv[index + 1]);
    is_plan = key == "--plan";
  }
  if (!input_path) return 0;
  // Legacy --job has no shared input-size cap. Its normal reader/adapter keeps
  // enforcing the original contract after MPI initialization.
  auto document = profile_capacity_detail::ReadBoundedJson(*input_path,
      is_plan ? (16U << 20U) : std::numeric_limits<std::size_t>::max());
  if (is_plan) {
    const auto schema = document.value("schema", std::string{});
    if (schema == "sam.lingsheng.swap_job_plan.v1" ||
        schema == "sam.lingsheng.swap_job_plan.v2")
      return profile_capacity_detail::ReadCapacity(document,
          {"deployment", "budget", "performance_profile_interval_capacity"});
    if (schema != "sam.lingsheng.job_plan.v1" && schema != "sam.x86.launch.v2")
      throw std::invalid_argument("unsupported profile capacity plan schema");
    document = profile_capacity_detail::ReadBoundedJson(
        std::filesystem::path(input_path->string() + ".job.json"));
  }
  return profile_capacity_detail::ReadCapacity(document,
      {"execution", "performance_profile", "interval_capacity"});
}

}  // namespace sam::app
#endif  // SAM_APP_SAM_PROFILE_CAPACITY_H_
