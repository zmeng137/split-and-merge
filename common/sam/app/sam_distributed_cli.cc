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

}  // namespace sam::app
