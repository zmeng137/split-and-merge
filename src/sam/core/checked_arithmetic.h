#ifndef SAM_RESOURCE_CHECKED_ARITHMETIC_H_
#define SAM_RESOURCE_CHECKED_ARITHMETIC_H_

#include <cstdint>
#include <initializer_list>

namespace sam::resource {

/// Adds unsigned 64-bit resource-score terms without wraparound.
///
/// @throws sam::local::ResourceLimit if the mathematical sum is not
/// representable by std::uint64_t.
std::uint64_t CheckedAddU64(
    std::initializer_list<std::uint64_t> terms);

/// Multiply byte/shape bounds without narrowing them to the host size_t.
std::uint64_t CheckedMultiplyU64(
    std::initializer_list<std::uint64_t> factors);

}  // namespace sam::resource

#endif  // SAM_RESOURCE_CHECKED_ARITHMETIC_H_
