#include "contracts/sha256.h"
#include "contracts/sha256_stream.h"
#include "contracts/sha256_fd.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <system_error>
#include <cerrno>
#include <limits>
#include <unistd.h>

namespace sam {
using ::sam::detail::Sha256State;
namespace {
int HexValue(char value) noexcept {
  if (value >= '0' && value <= '9') return value - '0';
  if (value >= 'a' && value <= 'f') return value - 'a' + 10;
  if (value >= 'A' && value <= 'F') return value - 'A' + 10;
  return -1;
}

}  // namespace

Sha256Digest ComputeSha256(const std::uint8_t *data,
                           std::size_t size) noexcept {
  Sha256State state;
  state.Update(data, size);
  return state.Final();
}

Sha256Digest ComputeFileSha256(const std::filesystem::path &path) {
  std::error_code status_error;
  const std::filesystem::file_status status =
      std::filesystem::symlink_status(path, status_error);
  if (status_error) {
    throw std::runtime_error("cannot inspect SHA-256 input file: " +
                             status_error.message());
  }
  if (!std::filesystem::is_regular_file(status)) {
    throw std::invalid_argument("SHA-256 input must be a regular file");
  }

  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("cannot open SHA-256 input file");
  }

  // Hash the logical file extent. Some shared-filesystem clients can return
  // block-aligned padding when a large read straddles EOF; that padding is not
  // part of the file. Bounded reads also detect truncation during hashing.
  const auto expected_size = std::filesystem::file_size(path);
  auto remaining = expected_size;
  Sha256State state;
  std::array<char, 64U * 1024U> buffer{};
  while (remaining != 0) {
    const auto requested = static_cast<std::size_t>(
        std::min<std::uintmax_t>(remaining, buffer.size()));
    input.read(buffer.data(), static_cast<std::streamsize>(requested));
    const std::streamsize read = input.gcount();
    if (!input || read != static_cast<std::streamsize>(requested)) {
      throw std::runtime_error("SHA-256 file changed or could not be read completely");
    }
    state.Update(reinterpret_cast<const std::uint8_t *>(buffer.data()), requested);
    remaining -= requested;
  }
  if (std::filesystem::file_size(path) != expected_size) {
    throw std::runtime_error("SHA-256 input size changed while reading");
  }
  return state.Final();
}

std::string Sha256Hex(const Sha256Digest &digest) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string result;
  result.resize(digest.size() * 2U);
  for (std::size_t index = 0; index < digest.size(); ++index) {
    result[2 * index] = kHex[digest[index] >> 4U];
    result[2 * index + 1] = kHex[digest[index] & 0x0fU];
  }
  return result;
}

Sha256Digest ParseSha256Hex(std::string_view hex) {
  if (hex.size() != 64U) {
    throw std::invalid_argument("SHA-256 hexadecimal text must have length 64");
  }
  Sha256Digest digest{};
  for (std::size_t index = 0; index < digest.size(); ++index) {
    const int high = HexValue(hex[2 * index]);
    const int low = HexValue(hex[2 * index + 1]);
    if (high < 0 || low < 0) {
      throw std::invalid_argument(
          "SHA-256 hexadecimal text contains a non-hex character");
    }
    digest[index] = static_cast<std::uint8_t>((high << 4U) | low);
  }
  return digest;
}

}  // namespace sam
