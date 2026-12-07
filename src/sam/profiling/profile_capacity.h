#ifndef SAM_BENCHMARK_PROFILE_CAPACITY_H_
#define SAM_BENCHMARK_PROFILE_CAPACITY_H_

#include "profiling/exclusive_interval_ledger.h"

#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace sam::benchmark {

inline std::uint64_t ValidateProfileIntervalCapacity(std::uint64_t capacity) {
  if (!capacity || capacity > kMaxExclusiveIntervalCapacity)
    throw std::invalid_argument("profile interval capacity must be in 1..8000000");
  return capacity;
}

inline std::uint64_t ParseProfileIntervalCapacity(std::string_view text) {
  if (text.empty())
    throw std::invalid_argument("profile interval capacity requires a positive integer");
  std::uint64_t value = 0;
  for (const char digit : text) {
    if (digit < '0' || digit > '9' || value > kMaxExclusiveIntervalCapacity / 10)
      throw std::invalid_argument("profile interval capacity must be an exact integer in 1..8000000");
    value = value * 10 + static_cast<unsigned>(digit - '0');
  }
  return ValidateProfileIntervalCapacity(value);
}

}  // namespace sam::benchmark
#endif
