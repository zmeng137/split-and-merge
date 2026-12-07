#ifndef SAM_CONTRACTS_DETERMINISTIC_RNG_H_
#define SAM_CONTRACTS_DETERMINISTIC_RNG_H_

#include <cstddef>
#include <cstdint>
#include <string>

namespace sam {

inline constexpr char kCounterRngGeneratorVersion[] =
    "splitmix64-counter-v1";

/// Complete traversal-independent key for one deterministic random draw.
struct CounterRngKey {
  std::uint64_t master_seed;
  std::string preset_version;
  std::uint64_t circuit_instance;
  std::size_t pattern_sequence_length;
  std::uint64_t global_layer;
  std::uint64_t physical_site;
  std::uint64_t stream;
  std::string generator_version;
};

/// Encodes the key with FNV-1a and applies the SplitMix64 finalizer.
std::uint64_t DeterministicDraw(const CounterRngKey &key);

}  // namespace sam

#endif  // SAM_CONTRACTS_DETERMINISTIC_RNG_H_
