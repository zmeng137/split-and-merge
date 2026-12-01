#include "app/sam_measure_options.h"

#include "local/local_errors.h"

#include <charconv>
#include <cstddef>
#include <map>
#include <string>
#include <system_error>

namespace sam::app {
namespace {

std::size_t ParsePositive(const std::string &text, const char *name) {
  std::size_t value = 0;
  const auto parsed =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (text.empty() || parsed.ec != std::errc{} ||
      parsed.ptr != text.data() + text.size() || value == 0) {
    throw local::LocalInputError(std::string(name) +
                                 " must be a positive integer");
  }
  return value;
}

measurement::SamplingParallelValue ParseParallelValue(
    const std::string &text, const char *name) {
  if (text == "auto") {
    return {measurement::SamplingParallelValueKind::kAuto, 0};
  }
  return {measurement::SamplingParallelValueKind::kExplicit,
          ParsePositive(text, name)};
}

const std::string &Require(const std::map<std::string, std::string> &options,
                           const std::string &name) {
  const auto found = options.find(name);
  if (found == options.end() || found->second.empty()) {
    throw local::LocalInputError("missing required option " + name);
  }
  return found->second;
}

}  // namespace

SamMeasureOptions ParseSamMeasureOptions(
    const std::vector<std::string> &arguments) {
  if (arguments.empty() || (arguments.size() - 1) % 2 != 0) {
    throw local::LocalInputError(
        "every Stage 7 option requires exactly one value");
  }
  std::map<std::string, std::string> options;
  for (std::size_t index = 1; index < arguments.size(); index += 2) {
    const auto &name = arguments[index];
    if (name.size() < 3 || name[0] != '-' || name[1] != '-' ||
        !options.emplace(name, arguments[index + 1]).second) {
      throw local::LocalInputError("invalid or duplicated Stage 7 option");
    }
  }

  for (const auto &[name, value] : options) {
    static_cast<void>(value);
    if (name != "--stage6-result" && name != "--request" &&
        name != "--memory-bytes-per-rank" && name != "--result" &&
        name != "--sampling-batch-size" &&
        name != "--sampling-threads-per-rank") {
      throw local::LocalInputError("unknown Stage 7 option " + name);
    }
  }

  const bool has_batch = options.count("--sampling-batch-size") != 0;
  const bool has_threads =
      options.count("--sampling-threads-per-rank") != 0;
  if (has_batch != has_threads) {
    throw local::LocalInputError(
        "sampling batch size and threads per rank must be provided together");
  }

  const auto memory = ParsePositive(
      Require(options, "--memory-bytes-per-rank"),
      "--memory-bytes-per-rank");
  if (memory < 32) {
    throw local::LocalInputError(
        "--memory-bytes-per-rank must be an integer of at least 32");
  }

  measurement::SamplingParallelismRequest parallelism =
      measurement::LegacySerialSamplingParallelism();
  if (has_batch) {
    parallelism = {
        measurement::SamplingParallelismOrigin::kConfigured,
        ParseParallelValue(options.at("--sampling-batch-size"),
                           "--sampling-batch-size"),
        ParseParallelValue(options.at("--sampling-threads-per-rank"),
                           "--sampling-threads-per-rank")};
    static_cast<void>(
        measurement::SamplingParallelismFingerprint(parallelism));
  }

  return {Require(options, "--stage6-result"),
          Require(options, "--request"), memory,
          Require(options, "--result"), parallelism};
}

}  // namespace sam::app
