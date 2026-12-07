#ifndef SAM_PLATFORM_GENERIC_MPI_IDENTITY_HASH_H_
#define SAM_PLATFORM_GENERIC_MPI_IDENTITY_HASH_H_

#include <cstdint>
#include <string_view>

namespace sam::platform::internal {

inline constexpr std::uint64_t kFnvOffset =
    UINT64_C(1469598103934665603);
inline constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

inline void HashWord(const std::uint64_t value,
                     std::uint64_t *const hash) noexcept {
  for (unsigned int shift = 0; shift != 64; shift += 8) {
    *hash ^= static_cast<std::uint8_t>(value >> shift);
    *hash *= kFnvPrime;
  }
}

inline void HashString(const std::string_view value,
                       std::uint64_t *const hash) noexcept {
  HashWord(value.size(), hash);
  for (const unsigned char byte : value) {
    *hash ^= byte;
    *hash *= kFnvPrime;
  }
}

}  // namespace sam::platform::internal

#endif  // SAM_PLATFORM_GENERIC_MPI_IDENTITY_HASH_H_
