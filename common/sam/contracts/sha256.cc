#include "contracts/sha256.h"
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
namespace {

std::uint32_t RotateRight(std::uint32_t value, unsigned amount) noexcept {
  return (value >> amount) | (value << (32U - amount));
}

class Sha256State final {
 public:
  void Update(const std::uint8_t *data, std::size_t size) noexcept {
    total_bytes_ += size;
    while (size != 0) {
      const std::size_t copied =
          std::min(size, block_.size() - block_size_);
      std::memcpy(block_.data() + block_size_, data, copied);
      block_size_ += copied;
      data += copied;
      size -= copied;
      if (block_size_ == block_.size()) {
        Transform(block_.data());
        block_size_ = 0;
      }
    }
  }

  Sha256Digest Final() noexcept {
    const std::uint64_t bit_count = total_bytes_ * 8U;
    block_[block_size_++] = 0x80U;
    if (block_size_ > 56U) {
      std::fill(block_.begin() + static_cast<std::ptrdiff_t>(block_size_),
                block_.end(), 0U);
      Transform(block_.data());
      block_size_ = 0;
    }
    std::fill(block_.begin() + static_cast<std::ptrdiff_t>(block_size_),
              block_.begin() + 56, 0U);
    for (unsigned byte = 0; byte < 8; ++byte) {
      block_[63 - byte] =
          static_cast<std::uint8_t>(bit_count >> (8U * byte));
    }
    Transform(block_.data());

    Sha256Digest digest{};
    for (std::size_t index = 0; index < state_.size(); ++index) {
      digest[4 * index] =
          static_cast<std::uint8_t>(state_[index] >> 24U);
      digest[4 * index + 1] =
          static_cast<std::uint8_t>(state_[index] >> 16U);
      digest[4 * index + 2] =
          static_cast<std::uint8_t>(state_[index] >> 8U);
      digest[4 * index + 3] = static_cast<std::uint8_t>(state_[index]);
    }
    return digest;
  }

 private:
  void Transform(const std::uint8_t *block) noexcept {
    static constexpr std::array<std::uint32_t, 64> kConstants{
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
        0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
        0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
        0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
        0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
        0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
        0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
        0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
        0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
        0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
        0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
        0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
        0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
        0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
        0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
        0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};
    std::array<std::uint32_t, 64> words{};
    for (std::size_t index = 0; index < 16; ++index) {
      words[index] =
          (static_cast<std::uint32_t>(block[4 * index]) << 24U) |
          (static_cast<std::uint32_t>(block[4 * index + 1]) << 16U) |
          (static_cast<std::uint32_t>(block[4 * index + 2]) << 8U) |
          static_cast<std::uint32_t>(block[4 * index + 3]);
    }
    for (std::size_t index = 16; index < words.size(); ++index) {
      const std::uint32_t x = words[index - 15];
      const std::uint32_t y = words[index - 2];
      const std::uint32_t sigma0 =
          RotateRight(x, 7) ^ RotateRight(x, 18) ^ (x >> 3U);
      const std::uint32_t sigma1 =
          RotateRight(y, 17) ^ RotateRight(y, 19) ^ (y >> 10U);
      words[index] = words[index - 16] + sigma0 + words[index - 7] + sigma1;
    }

    std::uint32_t a = state_[0];
    std::uint32_t b = state_[1];
    std::uint32_t c = state_[2];
    std::uint32_t d = state_[3];
    std::uint32_t e = state_[4];
    std::uint32_t f = state_[5];
    std::uint32_t g = state_[6];
    std::uint32_t h = state_[7];
    for (std::size_t index = 0; index < words.size(); ++index) {
      const std::uint32_t sum1 =
          RotateRight(e, 6) ^ RotateRight(e, 11) ^ RotateRight(e, 25);
      const std::uint32_t choose = (e & f) ^ ((~e) & g);
      const std::uint32_t temporary1 =
          h + sum1 + choose + kConstants[index] + words[index];
      const std::uint32_t sum0 =
          RotateRight(a, 2) ^ RotateRight(a, 13) ^ RotateRight(a, 22);
      const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t temporary2 = sum0 + majority;
      h = g;
      g = f;
      f = e;
      e = d + temporary1;
      d = c;
      c = b;
      b = a;
      a = temporary1 + temporary2;
    }
    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
  }

  std::array<std::uint32_t, 8> state_{
      0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
      0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
  std::array<std::uint8_t, 64> block_{};
  std::size_t block_size_ = 0;
  std::uint64_t total_bytes_ = 0;
};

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

#if defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
namespace {
thread_local FileSha256ReadObserverForTest g_file_read_observer = nullptr;
}
void SetFileSha256ReadObserverForTest(FileSha256ReadObserverForTest observer)
    noexcept {
  g_file_read_observer = observer;
}
#endif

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
#if defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
    if (g_file_read_observer != nullptr) {
      g_file_read_observer(path, requested);
    }
#endif
    state.Update(reinterpret_cast<const std::uint8_t *>(buffer.data()), requested);
    remaining -= requested;
  }
  if (std::filesystem::file_size(path) != expected_size) {
    throw std::runtime_error("SHA-256 input size changed while reading");
  }
  return state.Final();
}

Sha256Digest ComputeFileDescriptorSha256(int fd, std::uint64_t expected_size) {
  if (fd < 0 || expected_size > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()) ||
      expected_size > std::numeric_limits<std::uint64_t>::max()/8U)
    throw std::invalid_argument("invalid SHA-256 descriptor or byte count");
  Sha256State state;
  std::array<std::uint8_t, 64U * 1024U> buffer{};
  std::uint64_t offset=0;
  while (offset<expected_size) {
    const auto count=static_cast<std::size_t>(std::min<std::uint64_t>(buffer.size(),expected_size-offset));
    const auto got=::pread(fd,buffer.data(),count,static_cast<off_t>(offset));
    if (got<0 && errno==EINTR) continue;
    if (got<=0 || static_cast<std::size_t>(got)!=count)
      throw std::runtime_error("SHA-256 descriptor read failed or short read");
    state.Update(buffer.data(),static_cast<std::size_t>(got));
    offset+=static_cast<std::uint64_t>(got);
  }
  ssize_t extra=0;
  do { extra=::pread(fd,buffer.data(),1,static_cast<off_t>(offset)); } while(extra<0 && errno==EINTR);
  if (extra!=0) throw std::runtime_error("SHA-256 descriptor size changed or final read failed");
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
