#include "app/sam_distributed_cli.h"

#include "distributed/distributed_runner_contracts.h"

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>

namespace sam::app {
namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(1469598103934665603);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void HashByte(std::uint64_t *hash, std::uint8_t value) noexcept {
  *hash ^= value;
  *hash *= kFnvPrime;
}

void HashWord(std::uint64_t *hash, std::uint64_t value) noexcept {
  for (unsigned shift = 0; shift != 64; shift += 8) {
    HashByte(hash, static_cast<std::uint8_t>(value >> shift));
  }
}

void HashString(std::uint64_t *hash, const std::string &value) noexcept {
  HashWord(hash, value.size());
  for (const unsigned char byte : value) HashByte(hash, byte);
}

std::size_t ParsePositiveSize(const std::string &text,
                              const char *name) {
  std::size_t value = 0;
  const auto parsed =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
      value == 0) {
    throw std::invalid_argument(std::string(name) + " must be positive");
  }
  return value;
}

double ParsePositiveFinite(const std::string &text, const char *name) {
  char *end = nullptr;
  errno = 0;
  const double value = std::strtod(text.c_str(), &end);
  if (errno != 0 || end != text.c_str() + text.size() ||
      !std::isfinite(value) || value <= 0.0) {
    throw std::invalid_argument(std::string(name) +
                                " must be positive and finite");
  }
  return value;
}

const std::string &RequireOption(
    const std::unordered_map<std::string, std::string> &options,
    const char *name) {
  const auto found = options.find(name);
  if (found == options.end() || found->second.empty()) {
    throw std::invalid_argument(std::string("missing required option ") + name);
  }
  return found->second;
}

void RejectUnknown(
    const std::unordered_map<std::string, std::string> &options,
    const std::unordered_set<std::string> &allowed) {
  for (const auto &entry : options) {
    if (allowed.count(entry.first) == 0) {
      throw std::invalid_argument("unknown option " + entry.first);
    }
  }
}

std::unordered_map<std::string, std::string> ParseOptions(int argc,
                                                          char **argv) {
  std::unordered_map<std::string, std::string> options;
  for (int index = 2; index < argc; index += 2) {
    if (index + 1 >= argc || argv[index] == nullptr ||
        argv[index + 1] == nullptr) {
      throw std::invalid_argument("every option requires one value");
    }
    const std::string name(argv[index]);
    if (name.size() < 3 || name[0] != '-' || name[1] != '-') {
      throw std::invalid_argument("expected a named --option");
    }
    if (!options.emplace(name, argv[index + 1]).second) {
      throw std::invalid_argument("duplicate option " + name);
    }
  }
  return options;
}

void ParseCommonRuntimeOptions(
    const std::unordered_map<std::string, std::string> &options,
  SamDistributedCliCommand *command) {
  command->circuit_path = RequireOption(options, "--circuit");
  const auto memory = options.find("--memory-bytes-per-rank");
  if (memory != options.end()) {
    command->memory_bytes_per_rank =
        ParsePositiveSize(memory->second, "--memory-bytes-per-rank");
  }
  const auto scheduler =
      options.find("--scheduler-allocation-limit-bytes");
  if (scheduler != options.end()) {
    command->scheduler_allocation_limit_bytes = ParsePositiveSize(
        scheduler->second, "--scheduler-allocation-limit-bytes");
  }
  const auto validation = options.find("--platform-validation");
  if (validation != options.end()) {
    command->platform_validation_path = validation->second;
  }
  const auto norm = options.find("--norm-every");
  if (norm != options.end()) {
    command->norm_every_layers =
        ParsePositiveSize(norm->second, "--norm-every");
  }
  const auto policy = options.find("--mps-output");
  const auto every = options.find("--mps-every-layers");
  const std::string value =
      policy == options.end() ? "full" : policy->second;
  if (value == "full") {
    command->mps_output = distributed::MpsOutputPolicy::kFull;
  } else if (value == "latest") {
    command->mps_output = distributed::MpsOutputPolicy::kLatest;
  } else if (value == "final") {
    command->mps_output = distributed::MpsOutputPolicy::kFinal;
  } else if (value == "interval") {
    command->mps_output = distributed::MpsOutputPolicy::kInterval;
  } else {
    throw std::invalid_argument("unsupported --mps-output policy");
  }
  if (command->mps_output == distributed::MpsOutputPolicy::kInterval) {
    if (every == options.end()) {
      throw std::invalid_argument(
          "interval --mps-output requires --mps-every-layers");
    }
    command->mps_every_layers =
        ParsePositiveSize(every->second, "--mps-every-layers");
  } else if (every != options.end()) {
    throw std::invalid_argument(
        "--mps-every-layers requires interval --mps-output");
  }
}

void ParseRetentionOptions(
    const std::unordered_map<std::string, std::string> &options,
    SamDistributedCliCommand *command) {
  command->retention_kind = RequireOption(options, "--retention");
  if (command->retention_kind == "full-rank") {
    if (options.count("--trunc-tol") != 0 ||
        options.count("--chi-max") != 0) {
      throw std::invalid_argument(
          "full-rank retention does not accept truncation controls");
    }
  } else if (command->retention_kind == "bond-dimension") {
    if (options.count("--trunc-tol")) throw std::invalid_argument("bond-dimension rejects tolerance");
    command->maximum_bond_dimension = ParsePositiveSize(RequireOption(options,"--chi-max"),"--chi-max");
  } else if (command->retention_kind == "tolerance-only") {
    command->truncation_tolerance = ParsePositiveFinite(
        RequireOption(options, "--trunc-tol"), "--trunc-tol");
    if (options.count("--chi-max") != 0) {
      throw std::invalid_argument(
          "tolerance-only retention does not accept --chi-max");
    }
  } else if (command->retention_kind == "tolerance-with-cap") {
    command->truncation_tolerance = ParsePositiveFinite(
        RequireOption(options, "--trunc-tol"), "--trunc-tol");
    command->maximum_bond_dimension = ParsePositiveSize(
        RequireOption(options, "--chi-max"), "--chi-max");
  } else {
    throw std::invalid_argument("unsupported retention policy");
  }

}

SamDistributedCliCommand ParseCommand(int argc, char **argv) {
  if (argc < 2 || argv == nullptr || argv[1] == nullptr) {
    throw std::invalid_argument(
        "usage: run|resume|inspect|validate-overlap [options]");
  }
  const std::string command_name(argv[1]);
  const auto options = ParseOptions(argc, argv);
  SamDistributedCliCommand command;
  if (command_name == "run") {
    command.kind = SamDistributedCliCommandKind::kRun;
    RejectUnknown(options,
                  {"--circuit", "--partition", "--retention",
                   "--trunc-tol", "--chi-max", "--memory-bytes-per-rank",
                   "--scheduler-allocation-limit-bytes",
                   "--checkpoint-root", "--platform-validation",
                   "--norm-every", "--mps-output",
                   "--mps-every-layers"});
    ParseCommonRuntimeOptions(options, &command);
    command.partition_path = RequireOption(options, "--partition");
    command.checkpoint_root = RequireOption(options, "--checkpoint-root");
    ParseRetentionOptions(options, &command);
  } else if (command_name == "resume") {
    command.kind = SamDistributedCliCommandKind::kResume;
    RejectUnknown(options,
                  {"--circuit", "--checkpoint", "--retention",
                   "--trunc-tol", "--chi-max",
                   "--memory-bytes-per-rank", "--platform-validation",
                   "--scheduler-allocation-limit-bytes",
                   "--norm-every", "--dynamic-partition-schedule",
                   "--mps-output", "--mps-every-layers"});
    ParseCommonRuntimeOptions(options, &command);
    command.checkpoint_path = RequireOption(options, "--checkpoint");
    const auto schedule = options.find("--dynamic-partition-schedule");
    if (schedule != options.end()) {
      if (schedule->second.empty()) {
        throw std::invalid_argument(
            "--dynamic-partition-schedule must be nonempty");
      }
      command.dynamic_partition_schedule_path = schedule->second;
    }
    ParseRetentionOptions(options, &command);
  } else if (command_name == "inspect") {
    command.kind = SamDistributedCliCommandKind::kInspect;
    RejectUnknown(options, {"--checkpoint"});
    command.checkpoint_path = RequireOption(options, "--checkpoint");
  } else if (command_name == "validate-overlap") {
    command.kind = SamDistributedCliCommandKind::kValidateOverlap;
    RejectUnknown(options,
                  {"--circuit", "--checkpoint", "--max-sites",
                   "--max-fidelity-error"});
    command.circuit_path = RequireOption(options, "--circuit");
    command.checkpoint_path = RequireOption(options, "--checkpoint");
    command.max_sites = ParsePositiveSize(
        RequireOption(options, "--max-sites"), "--max-sites");
    command.max_fidelity_error = ParsePositiveFinite(
        RequireOption(options, "--max-fidelity-error"),
        "--max-fidelity-error");
  } else {
    throw std::invalid_argument("unknown command " + command_name);
  }
  return command;
}

}  // namespace

std::uint64_t SamDistributedCliCommandFingerprint(
    const SamDistributedCliCommand &command) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.distributed-cli.command.v1");
  HashWord(&hash, static_cast<std::uint8_t>(command.kind));
  HashString(&hash, command.circuit_path);
  HashString(&hash, command.partition_path);
  HashString(&hash, command.checkpoint_path);
  HashString(&hash, command.checkpoint_root);
  HashString(&hash, command.platform_validation_path);
  HashString(&hash, command.dynamic_partition_schedule_path);
  HashString(&hash, command.retention_kind);
  const auto hash_double = [&](const std::optional<double> &value) {
    HashWord(&hash, value.has_value() ? 1 : 0);
    if (value.has_value()) {
      std::uint64_t bits = 0;
      static_assert(sizeof(bits) == sizeof(*value),
                    "double command controls require binary64");
      std::memcpy(&bits, &*value, sizeof(bits));
      HashWord(&hash, bits);
    }
  };
  hash_double(command.truncation_tolerance);
  HashWord(&hash, command.maximum_bond_dimension.has_value() ? 1 : 0);
  HashWord(&hash, command.maximum_bond_dimension.value_or(0));
  HashWord(&hash, command.memory_bytes_per_rank.has_value() ? 1 : 0);
  HashWord(&hash, command.memory_bytes_per_rank.value_or(0));
  HashWord(&hash,
           command.scheduler_allocation_limit_bytes.has_value() ? 1 : 0);
  HashWord(&hash, command.scheduler_allocation_limit_bytes.value_or(0));
  HashWord(&hash, command.norm_every_layers);
  HashWord(&hash, command.max_sites);
  hash_double(command.max_fidelity_error);
  HashWord(&hash, command.performance_profile_enabled ? 1 : 0);
  if (command.mps_output != distributed::MpsOutputPolicy::kFull) {
    HashString(&hash, "sam.distributed-cli.mps-output.v1");
    HashWord(&hash, static_cast<std::uint8_t>(command.mps_output));
    HashWord(&hash, command.mps_every_layers);
  }
  return hash == 0 ? UINT64_C(1) : hash;
}

int RunSamDistributedCli(int argc, char **argv,
                         SamDistributedCliRuntime *runtime) noexcept {
  if (runtime == nullptr) return 2;
  try {
    std::optional<SamDistributedCliCommand> command;
    std::exception_ptr preparation_failure;
    try {
      command.emplace(ParseCommand(argc, argv));
    } catch (...) {
      preparation_failure = std::current_exception();
    }
    runtime->AgreeCommand(command.has_value()
                              ? SamDistributedCliCommandFingerprint(*command)
                              : UINT64_C(0));
    if (preparation_failure) std::rethrow_exception(preparation_failure);
    const auto outcome = runtime->Execute(*command);
    if (runtime->logical_rank() == 0 && !outcome.rank_zero_summary.empty()) {
      std::cout << outcome.rank_zero_summary << '\n';
    }
    return outcome.exit_code;
  } catch (const std::invalid_argument &error) {
    if (runtime->logical_rank() == 0) {
      std::cerr << "SAM_ERROR code=CliUsageError message=" << error.what()
                << '\n';
    }
    return 2;
  } catch (const sam::distributed::runner::ReplanRequired &error) {
    if (runtime->logical_rank() == 0) {
      std::cerr << "SAM_ERROR code=ReplanRequired layer="
                << error.layer_ordinal() << " wave=" << error.wave_ordinal()
                << " failure_phase=" << error.failure_phase()
                << " plan_fingerprint=" << error.plan_fingerprint()
                << " feedback_fingerprint=" << error.feedback_fingerprint()
                << " message=" << error.what() << '\n';
    }
    return 1;
  } catch (const std::exception &error) {
    if (runtime->logical_rank() == 0) {
      std::cerr << "SAM_ERROR code=ExecutionFailure message=" << error.what()
                << '\n';
    }
    return 1;
  }
}

}  // namespace sam::app
