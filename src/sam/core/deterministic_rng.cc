#include "deterministic_rng.h"

#include <stdexcept>

namespace sam {
namespace {

constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

std::uint64_t FoldByte(std::uint64_t hash, std::uint8_t byte) {
  return (hash ^ byte) * kFnvPrime;
}

std::uint64_t FoldInteger(std::uint64_t hash, std::uint64_t value) {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    hash = FoldByte(hash, static_cast<std::uint8_t>(value >> shift));
  }
  return hash;
}

std::uint64_t SplitMix64Finalize(std::uint64_t value) {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31U);
}

}  // namespace

std::uint64_t DeterministicDraw(const CounterRngKey &key) {
  if (key.generator_version != kCounterRngGeneratorVersion) {
    throw std::invalid_argument("unsupported deterministic RNG version");
  }
  if (key.pattern_sequence_length == 0) {
    throw std::invalid_argument("pattern sequence length must be positive");
  }

  std::uint64_t hash = FoldInteger(kFnvOffset, key.master_seed);
  for (const unsigned char byte : key.preset_version) {
    hash = FoldByte(hash, byte);
  }
  hash = FoldInteger(hash, key.circuit_instance);
  hash = FoldInteger(hash,
                     key.global_layer / key.pattern_sequence_length);
  hash = FoldInteger(hash, key.global_layer);
  hash = FoldInteger(hash, key.physical_site);
  hash = FoldInteger(hash, key.stream);
  return SplitMix64Finalize(hash);
}

}  // namespace sam
