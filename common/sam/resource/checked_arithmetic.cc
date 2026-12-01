#include "resource/checked_arithmetic.h"

#include "local/local_errors.h"

#include <limits>

namespace sam::resource {

std::uint64_t CheckedMultiplyU64(
    std::initializer_list<std::uint64_t> factors) {
  std::uint64_t product = 1;
  for (const auto factor : factors) {
    if (factor && product > std::numeric_limits<std::uint64_t>::max() / factor)
      throw sam::local::ResourceLimit("uint64 resource byte multiplication overflow");
    product *= factor;
  }
  return product;
}

std::uint64_t CheckedAddU64(
    std::initializer_list<std::uint64_t> terms) {
  std::uint64_t sum = 0;
  for (const std::uint64_t term : terms) {
    if (term > std::numeric_limits<std::uint64_t>::max() - sum) {
      throw sam::local::ResourceLimit(
          "uint64 resource score addition overflow");
    }
    sum += term;
  }
  return sum;
}

}  // namespace sam::resource
