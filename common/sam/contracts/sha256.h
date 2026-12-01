#ifndef SAM_CONTRACTS_SHA256_H_
#define SAM_CONTRACTS_SHA256_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace sam {

using Sha256Digest = std::array<std::uint8_t, 32>;

/// Computes the standard SHA-256 digest of one contiguous byte sequence.
Sha256Digest ComputeSha256(const std::uint8_t *data,
                           std::size_t size) noexcept;

/// Streams and hashes one regular file without staging the whole file.
Sha256Digest ComputeFileSha256(const std::filesystem::path &path);

#if defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
/// Observes actual file hash read work on this thread; absent in production.
using FileSha256ReadObserverForTest =
    void (*)(const std::filesystem::path &, std::size_t);
void SetFileSha256ReadObserverForTest(FileSha256ReadObserverForTest observer)
    noexcept;
#endif


/// Encodes a digest as 64 canonical lowercase hexadecimal characters.
std::string Sha256Hex(const Sha256Digest &digest);

/// Parses exactly 64 case-insensitive hexadecimal characters.
Sha256Digest ParseSha256Hex(std::string_view hex);

}  // namespace sam

#endif  // SAM_CONTRACTS_SHA256_H_
