#include "experiment/stage6_result_bundle.h"
#include "benchmark/performance_profile.h"
#include "contracts/strict_json.h"
#include "platform/result_directory_publication.h"

#include "contracts/circuit_ir.h"
#include "contracts/sha256.h"
#include "distributed/distributed_checkpoint_io.h"
#include "distributed/distributed_checkpoint_v2.h"
#include "distributed/factor_completed_run_checkpoint.h"
#include "distributed/factor_completed_journal_verification.h"
#include "distributed/leased_buffer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <process.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#endif
#endif

namespace sam {
namespace {

namespace fs = std::filesystem;
using nlohmann::ordered_json;

inline constexpr char kBundleManifestSchema[] =
    "sam.stage6.bundle_manifest.v1";
inline constexpr char kBundleStatusSchema[] = "sam.stage6.status.v1";
inline constexpr char kCompiledExecutionSchema[] =
    "sam.compiled_execution.v1";
inline constexpr std::size_t kCheckpointIoTileBytes = 1024U * 1024U;
inline constexpr std::size_t kFactorMaximumIndexBytes = 64U * 1024U * 1024U;

std::uint32_t ShaRotateRight(std::uint32_t value, unsigned amount) noexcept {
  return (value >> amount) | (value << (32U - amount));
}

class Sha256 final {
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
      digest[4 * index] = static_cast<std::uint8_t>(state_[index] >> 24U);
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
          ShaRotateRight(x, 7) ^ ShaRotateRight(x, 18) ^ (x >> 3U);
      const std::uint32_t sigma1 =
          ShaRotateRight(y, 17) ^ ShaRotateRight(y, 19) ^ (y >> 10U);
      words[index] = words[index - 16] + sigma0 + words[index - 7] + sigma1;
    }
    std::uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    std::uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (std::size_t index = 0; index < words.size(); ++index) {
      const std::uint32_t sum1 =
          ShaRotateRight(e, 6) ^ ShaRotateRight(e, 11) ^ ShaRotateRight(e, 25);
      const std::uint32_t choose = (e & f) ^ ((~e) & g);
      const std::uint32_t temporary1 =
          h + sum1 + choose + kConstants[index] + words[index];
      const std::uint32_t sum0 =
          ShaRotateRight(a, 2) ^ ShaRotateRight(a, 13) ^ ShaRotateRight(a, 22);
      const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t temporary2 = sum0 + majority;
      h = g; g = f; f = e; e = d + temporary1;
      d = c; c = b; b = a; a = temporary1 + temporary2;
    }
    state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
    state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
  }

  std::array<std::uint32_t, 8> state_{
      0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
      0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
  std::array<std::uint8_t, 64> block_{};
  std::size_t block_size_ = 0;
  std::uint64_t total_bytes_ = 0;
};

std::atomic<std::uint64_t> g_stage_counter{0};

#if defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
thread_local Stage6BundleTestFault g_test_fault =
    Stage6BundleTestFault::kNone;
std::atomic<std::size_t> g_maximum_checkpoint_io_buffer_bytes{0};
std::atomic<std::uintmax_t> g_checkpoint_copy_source_bytes{0};
std::atomic<std::uintmax_t> g_checkpoint_source_rescan_bytes{0};
std::atomic<std::uintmax_t> g_checkpoint_semantic_read_bytes{0};

// Model a same-size/mtime mutation, optionally replacing the file identity.
void MutateCheckpointForTest(const fs::path &path, bool substitute) {
  const auto modified = fs::last_write_time(path);
  if (substitute) {
    const fs::path displaced = path.string() + ".displaced";
    fs::rename(path, displaced);
    fs::copy_file(displaced, path);
    fs::remove(displaced);
  }
  std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
  char byte = 0;
  file.read(&byte, 1);
  byte ^= 1;
  file.seekp(0);
  file.write(&byte, 1);
  file.close();
  fs::last_write_time(path, modified);
}

#endif

[[noreturn]] void Fail(Stage6BundleErrorCode code,
                       const std::string &message) {
  throw Stage6BundleError(code, message);
}

std::uint64_t ProcessId() noexcept {
#if defined(_WIN32)
  return static_cast<std::uint64_t>(::_getpid());
#else
  return static_cast<std::uint64_t>(::getpid());
#endif
}

void ValidateJsonValue(const ordered_json &value) {
  if (value.is_number_float() &&
      !std::isfinite(value.get<double>())) {
    Fail(Stage6BundleErrorCode::kInvalidInput,
         "Stage 6 bundle JSON contains NaN or Inf");
  }
  if (value.is_array()) {
    for (const auto &element : value) ValidateJsonValue(element);
  } else if (value.is_object()) {
    for (auto iterator = value.begin(); iterator != value.end(); ++iterator) {
      ValidateJsonValue(iterator.value());
    }
  }
}

ordered_json CanonicalizeJson(const ordered_json &value) {
  ValidateJsonValue(value);
  if (value.is_array()) {
    ordered_json result = ordered_json::array();
    for (const auto &element : value) {
      result.push_back(CanonicalizeJson(element));
    }
    return result;
  }
  if (value.is_object()) {
    std::vector<std::string> keys;
    keys.reserve(value.size());
    for (auto iterator = value.begin(); iterator != value.end(); ++iterator) {
      keys.push_back(iterator.key());
    }
    std::sort(keys.begin(), keys.end());
    ordered_json result = ordered_json::object();
    for (const auto &key : keys) result[key] = CanonicalizeJson(value.at(key));
    return result;
  }
  return value;
}

std::string CanonicalJsonBytes(const ordered_json &value) {
  return CanonicalizeJson(value).dump() + "\n";
}

void FlushFile(const fs::path &path) {
#if defined(_WIN32)
  const HANDLE handle = CreateFileW(
      path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr,
      OPEN_EXISTING,
      FILE_ATTRIBUTE_NORMAL, nullptr);
  if (handle == INVALID_HANDLE_VALUE || !FlushFileBuffers(handle)) {
    if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
    Fail(Stage6BundleErrorCode::kIoFailure,
         "cannot flush Stage 6 bundle file");
  }
  CloseHandle(handle);
#else
  const int descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (descriptor < 0 || ::fsync(descriptor) != 0) {
    if (descriptor >= 0) ::close(descriptor);
    Fail(Stage6BundleErrorCode::kIoFailure,
         "cannot flush Stage 6 bundle file");
  }
  ::close(descriptor);
#endif
}

void FlushDirectoryWhereSupported(const fs::path &path) {
#if !defined(_WIN32)
  const int descriptor = ::open(path.c_str(), O_RDONLY | O_DIRECTORY |
                                                   O_CLOEXEC);
  if (descriptor < 0 || ::fsync(descriptor) != 0) {
    if (descriptor >= 0) ::close(descriptor);
    Fail(Stage6BundleErrorCode::kIoFailure,
         "cannot flush Stage 6 bundle directory");
  }
  ::close(descriptor);
#else
  static_cast<void>(path);
#endif
}

std::string ReadBytes(const fs::path &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    Fail(Stage6BundleErrorCode::kIoFailure,
         "cannot open Stage 6 bundle file: " + path.string());
  }
  std::ostringstream stream;
  stream << input.rdbuf();
  if (input.bad()) {
    Fail(Stage6BundleErrorCode::kIoFailure,
         "cannot read Stage 6 bundle file: " + path.string());
  }
  return stream.str();
}

void WriteBytes(const fs::path &path, const std::string &bytes) {
  std::ofstream output(path, std::ios::binary | std::ios::out);
  if (!output) {
    Fail(Stage6BundleErrorCode::kIoFailure,
         "cannot create Stage 6 bundle file: " + path.string());
  }
  output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  output.flush();
  if (!output) {
    Fail(Stage6BundleErrorCode::kIoFailure,
         "cannot write Stage 6 bundle file: " + path.string());
  }
  output.close();
  if (!output) {
    Fail(Stage6BundleErrorCode::kIoFailure,
         "cannot close Stage 6 bundle file: " + path.string());
  }
  FlushFile(path);
}


#if defined(__linux__)
bool SameStableSource(const struct stat &left,
                      const struct stat &right) noexcept {
  return left.st_dev == right.st_dev && left.st_ino == right.st_ino &&
         left.st_mode == right.st_mode && left.st_size == right.st_size &&
         left.st_mtim.tv_sec == right.st_mtim.tv_sec &&
         left.st_mtim.tv_nsec == right.st_mtim.tv_nsec &&
         left.st_ctim.tv_sec == right.st_ctim.tv_sec &&
         left.st_ctim.tv_nsec == right.st_ctim.tv_nsec;
}
struct BundleFileIdentity final {
  int descriptor = -1;
  struct stat initial {};
  ~BundleFileIdentity() { if (descriptor >= 0) ::close(descriptor); }
};
std::shared_ptr<const BundleFileIdentity> CaptureBundleFileIdentity(
    const fs::path& path, const bool directory = false) {
  auto result = std::make_shared<BundleFileIdentity>();
  result->descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW |
      (directory ? O_DIRECTORY : 0));
  struct stat named {};
  if (result->descriptor < 0 || ::fstat(result->descriptor, &result->initial) != 0 ||
      ::lstat(path.c_str(), &named) != 0 || !SameStableSource(result->initial, named) ||
      (directory ? !S_ISDIR(named.st_mode) : !S_ISREG(named.st_mode)))
    Fail(Stage6BundleErrorCode::kIoFailure, "cannot capture bundle identity: " + path.string());
  return result;
}
void CheckBundleFileIdentity(const fs::path& path,
    const std::shared_ptr<const BundleFileIdentity>& identity,
    const bool directory = false) {
  struct stat opened {}, named {};
  if (!identity || ::fstat(identity->descriptor, &opened) != 0 ||
      ::lstat(path.c_str(), &named) != 0)
    Fail(Stage6BundleErrorCode::kHashMismatch, "bundle identity unavailable: " + path.string());
  // Renaming a directory changes its timestamps; exact membership and each
  // child's complete identity are checked separately.
  const bool unchanged = directory
      ? S_ISDIR(named.st_mode) && opened.st_dev == identity->initial.st_dev &&
        opened.st_ino == identity->initial.st_ino && named.st_dev == opened.st_dev &&
        named.st_ino == opened.st_ino && named.st_mode == identity->initial.st_mode
      : SameStableSource(identity->initial, opened) && SameStableSource(identity->initial, named);
  if (!unchanged)
    Fail(Stage6BundleErrorCode::kHashMismatch, "verified bundle file changed: " + path.string());
}
#else
struct BundleFileIdentity final {};
std::shared_ptr<const BundleFileIdentity> CaptureBundleFileIdentity(const fs::path&, bool = false) { return {}; }
void CheckBundleFileIdentity(const fs::path&, const std::shared_ptr<const BundleFileIdentity>&, bool = false) {}
#endif

struct FileReceipt final {
  std::string path;
  std::uintmax_t size;
  std::string sha256;
  std::shared_ptr<const BundleFileIdentity> identity{};
};

std::string VerifiedBundlePayloadDigest(const fs::path& path,
    const std::string& name, const std::uintmax_t bytes,
    const std::vector<FileReceipt>* verified_files) {
  if (verified_files) {
    const auto found = std::find_if(verified_files->begin(), verified_files->end(),
        [&](const FileReceipt& value) { return value.path == name; });
    if (found == verified_files->end() || found->size != bytes)
      Fail(Stage6BundleErrorCode::kInvalidBundle, "manifest differs from verified receipt: " + name);
    CheckBundleFileIdentity(path, found->identity);
#if defined(__linux__)
    return found->sha256;
#endif
  }
  return Sha256Hex(ComputeFileSha256(path));
}

FileReceipt VerifyWrittenBytes(const fs::path &root, const std::string &name,
                               const std::string &expected_bytes) {
  const fs::path path = root / name;
  const auto identity = CaptureBundleFileIdentity(path);
  const std::string actual = ReadBytes(path);
  CheckBundleFileIdentity(path, identity);
  const std::string expected_sha = Sha256Hex(ComputeSha256(
      reinterpret_cast<const std::uint8_t *>(expected_bytes.data()),
      expected_bytes.size()));
  const std::string actual_sha = Sha256Hex(ComputeSha256(
      reinterpret_cast<const std::uint8_t*>(actual.data()), actual.size()));
  if (actual != expected_bytes || actual_sha != expected_sha) {
    Fail(Stage6BundleErrorCode::kHashMismatch,
         "Stage 6 bundle write verification failed: " + name);
  }
  return {name, actual.size(), actual_sha, identity};
}

FileReceipt WriteVerified(const fs::path &root, const std::string &name,
                          const std::string &bytes, bool first_payload) {
  WriteBytes(root / name, bytes);
#if defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
  if (first_payload &&
      g_test_fault == Stage6BundleTestFault::kFailAfterFirstPayloadWrite) {
    Fail(Stage6BundleErrorCode::kIoFailure,
         "injected Stage 6 staging write failure");
  }
  if (first_payload && g_test_fault ==
                           Stage6BundleTestFault::kCorruptBeforeHashVerification) {
    std::ofstream corrupt(root / name, std::ios::binary | std::ios::app);
    corrupt << "corrupt";
    corrupt.close();
  }
#else
  static_cast<void>(first_payload);
#endif
  return VerifyWrittenBytes(root, name, bytes);
}

FileReceipt WriteJsonVerified(const fs::path &root, const std::string &name,
                              const ordered_json &value,
                              bool first_payload = false) {
  return WriteVerified(root, name, CanonicalJsonBytes(value), first_payload);
}

ordered_json ReadCanonicalJson(const fs::path &path) {
  try {
    return CanonicalizeJson(ordered_json::parse(ReadBytes(path)));
  } catch (const Stage6BundleError &) {
    throw;
  } catch (const nlohmann::json::exception &) {
    Fail(Stage6BundleErrorCode::kInvalidInput,
         "runner receipt is not valid JSON: " + path.string());
  }
}

void RequireRegularFile(const fs::path &path, const char *label) {
  std::error_code error;
  const fs::file_status status = fs::symlink_status(path, error);
  if (error || !fs::is_regular_file(status) || fs::is_symlink(status)) {
    Fail(Stage6BundleErrorCode::kInvalidInput,
         std::string(label) + " must be a regular file");
  }
}

void ObserveCheckpointIoBuffer(const std::size_t bytes) noexcept {
#if defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
  auto observed = g_maximum_checkpoint_io_buffer_bytes.load(
      std::memory_order_relaxed);
  while (observed < bytes &&
         !g_maximum_checkpoint_io_buffer_bytes.compare_exchange_weak(
             observed, bytes, std::memory_order_relaxed)) {
  }
#else
  static_cast<void>(bytes);
#endif
}

class Stage6PublishedCheckpointIo final
    : public distributed::DistributedCheckpointIo {
 public:
  explicit Stage6PublishedCheckpointIo(fs::path path, bool whole_file_digest = true)
      : path_(std::move(path)), whole_file_digest_(whole_file_digest) {}

  ~Stage6PublishedCheckpointIo() override {
    if (input_.is_open()) input_.close();
  }

  std::uint64_t request_identity() const noexcept override { return 0; }
  bool SupportsExclusiveTempNoReplaceAndDirectorySync()
      const noexcept override {
    return false;
  }
  void CreateExclusiveTemporary(std::uint64_t, std::uint64_t) override {
    Unsupported();
  }
  void OpenTemporaryForPayloadWrites() override { Unsupported(); }
  void WriteExactAt(std::uint64_t, const std::byte *, std::size_t) override {
    Unsupported();
  }
  void SyncAndClosePayloadWrites() override { Unsupported(); }
  void OpenTemporaryForReadback() override { Unsupported(); }
  void ReadExactAt(std::uint64_t, std::byte *, std::size_t) override {
    Unsupported();
  }
  std::uint64_t TemporaryLength() override {
    Unsupported();
  }
  void CloseReadback() override { Unsupported(); }
  void OpenTemporaryForTrailerWrite() override { Unsupported(); }
  void SyncAndCloseTrailerWrite() override { Unsupported(); }
  void PublishNoReplace() override { Unsupported(); }
  void SyncParentDirectory() override { Unsupported(); }
  void CleanupTemporaryNoThrow() noexcept override {}

  void OpenPublishedForReadback() override {
    if (input_.is_open() || opened_once_) Unsupported();
    opened_once_ = true;
    RequireRegularFile(path_, "staged final checkpoint");
    std::error_code error;
    const auto bytes = fs::file_size(path_, error);
    if (error || bytes > std::numeric_limits<std::uint64_t>::max()) {
      Fail(Stage6BundleErrorCode::kIoFailure,
           "cannot size staged final checkpoint");
    }
    length_ = static_cast<std::uint64_t>(bytes);
    input_.open(path_, std::ios::binary);
    if (!input_) {
      Fail(Stage6BundleErrorCode::kIoFailure,
           "cannot open staged final checkpoint");
    }
  }

  void ReadPublishedExactAt(const std::uint64_t offset, std::byte *data,
                            const std::size_t bytes) override {
    if (!input_.is_open() || offset > length_ || bytes > length_ - offset) {
      Fail(Stage6BundleErrorCode::kIoFailure,
           "staged final checkpoint read is out of range");
    }
    input_.clear();
    input_.seekg(static_cast<std::streamoff>(offset));
    if (!input_) {
      Fail(Stage6BundleErrorCode::kIoFailure,
           "cannot seek staged final checkpoint");
    }
    std::size_t consumed = 0;
    while (consumed < bytes) {
      const std::size_t count =
          std::min(kCheckpointIoTileBytes, bytes - consumed);
      ObserveCheckpointIoBuffer(count);
      input_.read(reinterpret_cast<char *>(data + consumed),
                  static_cast<std::streamsize>(count));
      if (input_.gcount() != static_cast<std::streamsize>(count)) {
        Fail(Stage6BundleErrorCode::kIoFailure,
             "cannot read staged final checkpoint");
      }
      consumed += count;
    }
#if defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
    g_checkpoint_semantic_read_bytes.fetch_add(bytes, std::memory_order_relaxed);
#endif
    if (whole_file_digest_) HashVerifiedRead(offset, data, bytes);
  }

  std::uint64_t PublishedLength() override {
    if (!input_.is_open()) Unsupported();
    return length_;
  }

  void ClosePublishedReadback() override {
    if (!input_.is_open()) Unsupported();
    if (whole_file_digest_) {
    if (!trailer_seen_ || hashed_bytes_ != length_ - trailer_.size()) {
      Fail(Stage6BundleErrorCode::kHashMismatch,
           "checkpoint digest read coverage is incomplete");
    }
    whole_file_sha_.Update(trailer_.data(), trailer_.size());
    digest_ = whole_file_sha_.Final();
    }
    input_.close();
    if (input_.fail()) {
      Fail(Stage6BundleErrorCode::kIoFailure,
           "cannot close staged final checkpoint");
    }
  }

  /// Returns evidence only after successful independent readback and close.
  Sha256Digest CompletedDigest() const {
    if (!whole_file_digest_ || !opened_once_ || input_.is_open() || input_.fail() ||
        !trailer_seen_ || hashed_bytes_ != length_ - trailer_.size()) {
      Unsupported();
    }
    return digest_;
  }

 private:
  /** Hash the exact semantic-read buffers; never re-open a mutable file.
   * The SAMDPC2 verifier reads prefix/index, then the 64-byte trailer, then
   * contiguous payload. Defer only that trailer to preserve file byte order.
   * Unexpected ordering or repeated reads fail closed rather than reusing
   * partial evidence. This adapter is private and single-use.
   */
  void HashVerifiedRead(std::uint64_t offset, const std::byte *data,
                        std::size_t bytes) {
    if (length_ >= trailer_.size() &&
        offset == length_ - trailer_.size() && bytes == trailer_.size()) {
      if (trailer_seen_) Unsupported();
      std::memcpy(trailer_.data(), data, bytes);
      trailer_seen_ = true;
      return;
    }
    if (length_ < trailer_.size() || offset != hashed_bytes_ ||
        offset > length_ - trailer_.size() ||
        bytes > length_ - trailer_.size() - offset) {
      Fail(Stage6BundleErrorCode::kHashMismatch,
           "checkpoint digest read order is invalid");
    }
    whole_file_sha_.Update(reinterpret_cast<const std::uint8_t *>(data), bytes);
    hashed_bytes_ += bytes;
  }

  [[noreturn]] static void Unsupported() {
    throw std::logic_error("unsupported Stage 6 checkpoint I/O phase");
  }

  fs::path path_;
  bool whole_file_digest_;
  std::ifstream input_;
  std::uint64_t length_ = 0;
  std::uint64_t hashed_bytes_ = 0;
  Sha256 whole_file_sha_;
  std::array<std::uint8_t, 64> trailer_{};
  Sha256Digest digest_{};
  bool trailer_seen_ = false;
  bool opened_once_ = false;
};

fs::path CreateStagingDirectory(const fs::path &parent,
                                const fs::path &final_directory) {
  for (std::size_t attempt = 0; attempt < 64; ++attempt) {
    const auto ordinal = g_stage_counter.fetch_add(1);
    const fs::path candidate =
        parent / (".sam-stage6-stage-" +
                  final_directory.filename().string() + "-" +
                  std::to_string(ProcessId()) + "-" +
                  std::to_string(ordinal));
    std::error_code error;
    if (fs::create_directory(candidate, error)) return candidate;
    if (error && error != std::errc::file_exists) {
      Fail(Stage6BundleErrorCode::kIoFailure,
           "cannot create Stage 6 staging directory");
    }
  }
  Fail(Stage6BundleErrorCode::kIoFailure,
       "cannot reserve a unique Stage 6 staging directory");
}

void CleanupOwnedStaging(const fs::path &stage,
                         const fs::path &parent) noexcept {
  try {
    std::error_code error;
    const fs::path stage_absolute =
        fs::absolute(stage, error).lexically_normal();
    if (error) return;
    const fs::path parent_absolute =
        fs::absolute(parent, error).lexically_normal();
    if (error || stage_absolute.parent_path() != parent_absolute ||
        stage_absolute.filename().string().find(".sam-stage6-stage-") != 0) {
      return;
    }
    fs::remove_all(stage_absolute, error);
  } catch (...) {
    // Cleanup must not replace the publication error being propagated.
  }
}

bool MoveCommitObserved(const fs::path &source,
                        const fs::path &destination) noexcept {
  try {
    std::error_code source_error;
    const auto source_status = fs::symlink_status(source, source_error);
    const bool source_missing =
        source_error == std::errc::no_such_file_or_directory ||
        (!source_error && !fs::exists(source_status));
    if (!source_missing) return false;

    std::error_code destination_error;
    const auto destination_status =
        fs::symlink_status(destination, destination_error);
    return !destination_error && fs::is_directory(destination_status) &&
           !fs::is_symlink(destination_status);
  } catch (...) {
    return false;
  }
}

enum class QuarantineResult {
  kDurable,
  kNotQuarantined,
  kIndeterminate,
};

bool RevokePublishedEligibility(const fs::path &published) noexcept;

QuarantineResult QuarantinePublishedDirectory(
    const fs::path &published, const fs::path &parent) noexcept {
#if !defined(_WIN32)
  bool moved = false;
  fs::path moved_quarantine;
  try {
    for (std::size_t attempt = 0; attempt < 64; ++attempt) {
      const auto id = g_stage_counter.fetch_add(1, std::memory_order_relaxed);
      const fs::path quarantine =
          parent / (".sam-stage6-quarantine-" + std::to_string(ProcessId()) +
                    "-" + std::to_string(id));
      std::error_code reserve_error;
      if (!fs::create_directory(quarantine, reserve_error)) {
        if (!reserve_error) continue;
        return QuarantineResult::kNotQuarantined;
      }
      moved_quarantine = quarantine;

      int rename_result = 0;
#if defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
      if (g_test_fault ==
          Stage6BundleTestFault::kFailAfterPublishAndQuarantine) {
        errno = EIO;
        rename_result = -1;
      } else {
        rename_result = ::rename(published.c_str(), quarantine.c_str());
      }
#else
      rename_result = ::rename(published.c_str(), quarantine.c_str());
#endif
      const int rename_error = errno;
      if (rename_result == 0 ||
          (rename_error == EIO &&
           MoveCommitObserved(published, quarantine))) {
        moved = true;
        try {
#if defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
          if (g_test_fault == Stage6BundleTestFault::
                                  kFailQuarantineParentFlushAfterRename) {
            Fail(Stage6BundleErrorCode::kIoFailure,
                 "injected Stage 6 quarantine parent flush failure");
          }
#endif
          FlushDirectoryWhereSupported(parent);
        } catch (...) {
          static_cast<void>(RevokePublishedEligibility(quarantine));
          return QuarantineResult::kIndeterminate;
        }
        std::error_code cleanup_error;
        fs::remove_all(quarantine, cleanup_error);
        return QuarantineResult::kDurable;
      }
      static_cast<void>(::rmdir(quarantine.c_str()));
      return QuarantineResult::kNotQuarantined;
    }
  } catch (...) {
    if (moved) {
      static_cast<void>(RevokePublishedEligibility(moved_quarantine));
      return QuarantineResult::kIndeterminate;
    }
  }
#else
  static_cast<void>(published);
  static_cast<void>(parent);
#endif
  return QuarantineResult::kNotQuarantined;
}

bool RevokePublishedEligibility(const fs::path &published) noexcept {
  try {
    std::error_code status_error;
    const auto status = fs::symlink_status(published, status_error);
    if (status_error == std::errc::no_such_file_or_directory ||
        (!status_error && !fs::exists(status))) {
      return true;
    }
    if (status_error || !fs::is_directory(status) || fs::is_symlink(status)) {
      return false;
    }

    std::error_code remove_error;
    fs::remove(published / "SUCCESS", remove_error);
    if (remove_error &&
        remove_error != std::errc::no_such_file_or_directory) {
      return false;
    }
    FlushDirectoryWhereSupported(published);
    return true;
  } catch (...) {
    return false;
  }
}

bool CleanupOwnedPublished(const fs::path &published,
                           const fs::path &parent,
                           const std::shared_ptr<const BundleFileIdentity>& identity) noexcept {
  try { CheckBundleFileIdentity(published, identity, true); }
  catch (...) { return false; }
  const QuarantineResult quarantine =
      QuarantinePublishedDirectory(published, parent);
  if (quarantine == QuarantineResult::kDurable) return true;
  if (quarantine == QuarantineResult::kIndeterminate) return false;
  if (!RevokePublishedEligibility(published)) return false;
  try {
    std::error_code error;
    fs::remove_all(published, error);
    if (!error) {
      try {
        FlushDirectoryWhereSupported(parent);
      } catch (...) {
      }
    }
  } catch (...) {
  }
  return true;
}

#if !defined(_WIN32)
std::string ErrnoDescription(const char *operation,
                             const int error_number) {
  return std::string(operation) + " errno=" +
         std::to_string(error_number) + " (" +
         std::error_code(error_number, std::generic_category()).message() +
         ")";
}

bool RenameNoReplaceFallbackEligible(const int error_number) noexcept {
  return error_number == EINVAL || error_number == ENOSYS ||
         error_number == EOPNOTSUPP;
}

#if !defined(__linux__) || defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
void CreateFallbackPlaceholder(const fs::path &destination,
                               const int renameat2_error) {
  if (::mkdir(destination.c_str(), S_IRWXU) == 0) return;
  const int mkdir_error = errno;
  const std::string detail =
      ErrnoDescription("renameat2", renameat2_error) + "; " +
      ErrnoDescription("fallback mkdir", mkdir_error);
  if (mkdir_error == EEXIST) {
    Fail(Stage6BundleErrorCode::kDestinationExists,
         "Stage 6 result destination already exists: " + detail);
  }
  Fail(Stage6BundleErrorCode::kIoFailure,
       "cannot reserve Stage 6 result destination: " + detail);
}
#endif

#if !defined(__linux__)
void RemoveEmptyFallbackPlaceholder(const fs::path &destination,
                                    std::string *cleanup_detail) noexcept {
  if (::rmdir(destination.c_str()) == 0) return;
  if (cleanup_detail != nullptr) {
    const int cleanup_error = errno;
    *cleanup_detail =
        "; " + ErrnoDescription("fallback rmdir", cleanup_error);
  }
}
#endif

#if defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
void WriteForeignFallbackMarker(const fs::path &destination) {
  std::ofstream marker(destination / "foreign-marker",
                       std::ios::binary | std::ios::out);
  marker << "foreign\n";
  marker.close();
  if (!marker) {
    Fail(Stage6BundleErrorCode::kIoFailure,
         "cannot inject foreign fallback marker");
  }
}
#endif

bool RenameDirectoryFallback(const fs::path &source,
                                    const fs::path &destination,
                                    const int renameat2_error,
                                    std::shared_ptr<const BundleFileIdentity>* linked_identity,
                                    const std::function<void()>& release_source_handles) {
#if defined(__linux__)
#if defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
  if (g_test_fault == Stage6BundleTestFault::kFailFallbackRenameWithForeignMarker) {
    CreateFallbackPlaceholder(destination, renameat2_error);
    WriteForeignFallbackMarker(destination);
    Fail(Stage6BundleErrorCode::kIoFailure, "injected foreign fallback destination");
  }
  if (g_test_fault == Stage6BundleTestFault::kFailFallbackRename)
    Fail(Stage6BundleErrorCode::kIoFailure, "injected fallback publication failure");
#endif
  try {
    // Allocate before publication so ownership transfer cannot fail afterwards.
    auto identity = std::make_shared<BundleFileIdentity>();
    auto directory = platform::result_publication::PublishByLinks(source, destination,
        fs::exists(source / "SUCCESS") ? "SUCCESS" : "status.json", release_source_handles);
    identity->initial = directory->identity;
    std::swap(identity->descriptor, directory->value);
    if (linked_identity) *linked_identity = std::move(identity);
    return true;
  } catch (const std::system_error& error) {
    Fail(error.code() == std::errc::file_exists
             ? Stage6BundleErrorCode::kDestinationExists : Stage6BundleErrorCode::kIoFailure,
         "cannot publish Stage 6 result directory: " +
         ErrnoDescription("renameat2", renameat2_error) + "; " + error.what());
  }
#else
  static_cast<void>(linked_identity);
  static_cast<void>(release_source_handles);
  CreateFallbackPlaceholder(destination, renameat2_error);

#if defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
  if (g_test_fault ==
      Stage6BundleTestFault::kFailFallbackRenameWithForeignMarker) {
    WriteForeignFallbackMarker(destination);
  }
  int rename_result = 0;
  if (g_test_fault == Stage6BundleTestFault::kFailFallbackRename) {
    errno = EIO;
    rename_result = -1;
  } else if (g_test_fault ==
             Stage6BundleTestFault::kFallbackRenameCommittedThenEio) {
    rename_result = ::rename(source.c_str(), destination.c_str());
    if (rename_result == 0) {
      errno = EIO;
      rename_result = -1;
    }
  } else {
    rename_result = ::rename(source.c_str(), destination.c_str());
  }
#else
  const int rename_result =
      ::rename(source.c_str(), destination.c_str());
#endif
  if (rename_result == 0) return false;

  const int fallback_error = errno;
  if (fallback_error == EIO &&
      MoveCommitObserved(source, destination)) {
    return false;
  }
  std::string cleanup_detail;
  RemoveEmptyFallbackPlaceholder(destination, &cleanup_detail);
  Fail(Stage6BundleErrorCode::kIoFailure,
       "cannot atomically publish Stage 6 result directory: " +
           ErrnoDescription("renameat2", renameat2_error) + "; " +
           ErrnoDescription("fallback rename", fallback_error) +
           cleanup_detail);
#endif
}
#endif

bool RenameDirectoryNoReplace(const fs::path &source,
                              const fs::path &destination,
                              std::shared_ptr<const BundleFileIdentity>* linked_identity = nullptr,
                              const std::function<void()>& release_source_handles = {}) {
#if defined(_WIN32)
  static_cast<void>(linked_identity);
  static_cast<void>(release_source_handles);
  if (!MoveFileW(source.c_str(), destination.c_str())) {
    const DWORD error = GetLastError();
    if (error == ERROR_ALREADY_EXISTS || error == ERROR_FILE_EXISTS) {
      Fail(Stage6BundleErrorCode::kDestinationExists,
           "Stage 6 result destination already exists");
    }
    Fail(Stage6BundleErrorCode::kIoFailure,
         "cannot atomically publish Stage 6 result directory");
  }
#elif defined(__linux__) && defined(SYS_renameat2)
  constexpr unsigned int kRenameNoReplace = 1U;
  int rename_result = 0;
#if defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
  if (g_test_fault ==
      Stage6BundleTestFault::kForceRenameNoReplaceIneligible) {
    errno = EIO;
    rename_result = -1;
  } else if (g_test_fault ==
                 Stage6BundleTestFault::kForceRenameNoReplaceUnsupported ||
             g_test_fault == Stage6BundleTestFault::kFailFallbackRename ||
             g_test_fault == Stage6BundleTestFault::
                                 kFailFallbackRenameWithForeignMarker ||
             g_test_fault ==
                 Stage6BundleTestFault::kFallbackRenameCommittedThenEio) {
    errno = EINVAL;
    rename_result = -1;
  } else {
    rename_result = static_cast<int>(::syscall(
        SYS_renameat2, AT_FDCWD, source.c_str(), AT_FDCWD,
        destination.c_str(), kRenameNoReplace));
  }
#else
  rename_result = static_cast<int>(::syscall(
      SYS_renameat2, AT_FDCWD, source.c_str(), AT_FDCWD,
      destination.c_str(), kRenameNoReplace));
#endif
  if (rename_result != 0) {
    const int rename_error = errno;
    if (rename_error == EEXIST) {
      Fail(Stage6BundleErrorCode::kDestinationExists,
           "Stage 6 result destination already exists: " +
               ErrnoDescription("renameat2", rename_error));
    }
    if (RenameNoReplaceFallbackEligible(rename_error)) {
      return RenameDirectoryFallback(source, destination, rename_error, linked_identity, release_source_handles);
    }
    Fail(Stage6BundleErrorCode::kIoFailure,
         "cannot atomically publish Stage 6 result directory: " +
             ErrnoDescription("renameat2", rename_error));
  }
#else
  return RenameDirectoryFallback(source, destination, ENOSYS, linked_identity, release_source_handles);
#endif
  return false;
}

ordered_json FileReceiptsJson(const std::vector<FileReceipt> &receipts) {
  ordered_json files = ordered_json::array();
  for (const auto &receipt : receipts) {
    files.push_back({{"path", receipt.path},
                     {"sha256", receipt.sha256},
                     {"size", receipt.size}});
  }
  return files;
}

std::set<std::string> RequiredRunnerReceipts(
    const bool performance_profile_enabled, const bool factor = false) {
  std::set<std::string> names{
      "checkpoint_receipts.json", "diagnostics.json",
      "final_normalization.json", "norm_evidence.json", "timings.json",
      "truncation_journal.json"};
  if (factor) {
    for (const auto* name : {"checkpoint_receipts.json", "final_normalization.json",
                             "norm_evidence.json", "truncation_journal.json"}) names.erase(name);
  }
  if (performance_profile_enabled) {
    names.insert("performance_profile.json");
  }
  return names;
}

std::set<std::string> RequiredPayloadFiles(
    const bool performance_profile_enabled, const bool factor = false,
    const bool native = false) {
  std::set<std::string> names{
      "FINAL.samdpc2",
      "circuit_ir_v2.json",
      "compiled_execution.json",
      "diagnostics.json",
      "final_normalization.json",
      "lowering_receipt.json",
      "norm_evidence.json",
      "checkpoint_receipts.json",
      "resolved_circuit.json",
      "run_manifest.json",
      "source_manifest.json",
      "timings.json",
      "truncation_journal.json"};
  if (factor) { names.erase("FINAL.samdpc2"); names.insert("FINAL.samfpc1"); names.insert("FINAL.samfcj1"); }
  if (native) { names.erase("FINAL.samdpc2"); names.insert("FINAL.native.json"); }
  if (performance_profile_enabled) {
    names.insert("performance_profile.json");
  }
  return names;
}

bool PerformanceProfileEnabled(const ordered_json &run_manifest,
                               const Stage6BundleErrorCode error_code) {
  if (!run_manifest.contains("performance_profile")) return false;
  const auto &request = run_manifest.at("performance_profile");
  if (!request.is_object() || request.size() != 2 ||
      !request.contains("schema") || !request.at("schema").is_string() ||
      request.at("schema").get<std::string>() !=
          "sam.performance_profile.request.v1" ||
      !request.contains("enabled") ||
      !request.at("enabled").is_boolean()) {
    Fail(error_code, "Stage 6 performance profile request is invalid");
  }
  return request.at("enabled").get<bool>();
}

void RequireDocumentSchema(const ordered_json &document,
                           const char *expected,
                           const char *label) {
  if (!document.is_object() ||
      document.value("schema", std::string{}) != expected) {
    Fail(Stage6BundleErrorCode::kInvalidInput,
         std::string(label) + " schema is invalid");
  }
}

void RejectNullReceiptFields(const ordered_json &value) {
  if (value.is_null()) {
    Fail(Stage6BundleErrorCode::kInvalidInput,
         "runner receipt contains an untyped null state");
  }
  if (value.is_array()) {
    for (const auto &element : value) RejectNullReceiptFields(element);
  } else if (value.is_object()) {
    for (auto iterator = value.begin(); iterator != value.end(); ++iterator) {
      RejectNullReceiptFields(iterator.value());
    }
  }
}


constexpr std::uintmax_t kMaximumProfileDetailBytes = 64ULL * 1024 * 1024;
bool IsCompactDiagnosticProfile(const ordered_json& profile) {
  return profile.is_object() && profile.value("schema", std::string{}) == "sam.performance_profile.v3";
}
void ValidateCompactDiagnosticEnvelope(const ordered_json& profile) {
  try { benchmark::ValidateCompactPerformanceProfileJson(profile); }
  catch (const std::exception& error) {
    Fail(Stage6BundleErrorCode::kInvalidBundle, std::string("compact profile is invalid: ") + error.what());
  }

  if (!IsCompactDiagnosticProfile(profile) || !profile.contains("rank_count") ||
      !profile.at("rank_count").is_number_unsigned() || !profile.contains("ranks") ||
      !profile.at("ranks").is_array() || !profile.contains("details") ||
      !profile.at("details").is_array() || !profile.contains("summary") ||
      !profile.at("summary").is_object())
    Fail(Stage6BundleErrorCode::kInvalidBundle, "compact performance profile envelope is invalid");
  const auto ranks = profile.at("rank_count").get<std::uint64_t>();
  if (ranks == 0 || ranks != profile.at("ranks").size() || ranks != profile.at("details").size())
    Fail(Stage6BundleErrorCode::kInvalidBundle, "compact performance profile rank evidence is incomplete");
  const std::set<std::string> expected{"logical_rank", "relative_path", "bytes", "sha256", "operation_key_count", "complete"};
  for (std::size_t rank = 0; rank < profile.at("details").size(); ++rank) {
    const auto& receipt = profile.at("details").at(rank);
    if (!receipt.is_object()) Fail(Stage6BundleErrorCode::kInvalidBundle, "performance detail receipt is not an object");
    std::set<std::string> fields;
    for (auto it=receipt.begin();it!=receipt.end();++it) fields.insert(it.key());
    if (fields != expected || !receipt.at("logical_rank").is_number_unsigned() ||
        receipt.at("logical_rank").get<std::uint64_t>() != rank || !receipt.at("relative_path").is_string() ||
        !receipt.at("bytes").is_number_unsigned() || receipt.at("bytes").get<std::uintmax_t>() > kMaximumProfileDetailBytes ||
        !receipt.at("sha256").is_string() || !receipt.at("operation_key_count").is_number_unsigned() ||
        !receipt.at("complete").is_boolean())
      Fail(Stage6BundleErrorCode::kInvalidBundle, "performance detail receipt fields are invalid");
    const auto digest=receipt.at("sha256").get<std::string>();
    if (receipt.at("relative_path") != benchmark::PerformanceProfileDetailFilename(rank) || digest.size()!=64 ||
        !std::all_of(digest.begin(),digest.end(),[](char c){return (c>='0'&&c<='9')||(c>='a'&&c<='f');}))
      Fail(Stage6BundleErrorCode::kInvalidBundle, "performance detail path or digest is invalid");
  }
}

void ValidateRunnerReceiptDocument(const std::string &name,
                                   const ordered_json &document) {
  if (name == "performance_profile.json" && IsCompactDiagnosticProfile(document)) {
    ValidateCompactDiagnosticEnvelope(document);
    return;
  }

  static const std::map<std::string, std::string> schemas{
      {"checkpoint_receipts.json", "sam.stage6.checkpoint_receipts.v1"},
      {"diagnostics.json", "sam.stage6.diagnostics.v1"},
      {"final_normalization.json", "sam.stage6.final_normalization.v1"},
      {"norm_evidence.json", "sam.stage6.norm_evidence.v1"},
      {"performance_profile.json", "sam.performance_profile.v1"},
      {"timings.json", "sam.stage6.timings.v1"},
      {"truncation_journal.json", "sam.stage6.truncation_journal.v1"}};
  const auto expected = schemas.find(name);
  if (expected == schemas.end() || !document.is_object() ||
      !document.contains("schema") || !document.at("schema").is_string() ||
      document.at("schema").get<std::string>() != expected->second) {
    Fail(Stage6BundleErrorCode::kInvalidInput,
         "runner receipt schema does not match its file name");
  }
  RejectNullReceiptFields(document);
}


std::string ReadBoundedDiagnosticBytes(const fs::path& path, std::uintmax_t expected_size) {
  if (expected_size > kMaximumProfileDetailBytes)
    Fail(Stage6BundleErrorCode::kInvalidBundle, "performance rank detail exceeds its bounded document limit");
  RequireRegularFile(path, "performance rank detail");
  const auto identity=CaptureBundleFileIdentity(path);
  if (fs::file_size(path)!=expected_size)
    Fail(Stage6BundleErrorCode::kHashMismatch, "performance rank detail size differs from its receipt");
  std::ifstream input(path,std::ios::binary);
  if (!input) Fail(Stage6BundleErrorCode::kIoFailure, "cannot open performance rank detail");
  std::string bytes(static_cast<std::size_t>(expected_size),'\0');
  input.read(bytes.data(),static_cast<std::streamsize>(bytes.size()));
  if (input.gcount()!=static_cast<std::streamsize>(bytes.size()) || input.peek()!=std::char_traits<char>::eof())
    Fail(Stage6BundleErrorCode::kHashMismatch, "performance rank detail changed size during read");
  CheckBundleFileIdentity(path,identity);
  return bytes;
}
std::string ValidateDiagnosticBytes(const ordered_json& profile,std::size_t rank,const std::string& bytes) {
  const auto& receipt=profile.at("details").at(rank);
  const auto digest=Sha256Hex(ComputeSha256(reinterpret_cast<const std::uint8_t*>(bytes.data()),bytes.size()));
  if (bytes.size()!=receipt.at("bytes").get<std::uintmax_t>() || digest!=receipt.at("sha256").get<std::string>())
    Fail(Stage6BundleErrorCode::kHashMismatch, "performance rank detail does not match its compact receipt");
  try {
    const ordered_json detail=ParseStrictJson(bytes);
    benchmark::ValidatePerformanceProfileDetailJson(profile,detail,rank);
  } catch (const Stage6BundleError&) {throw;}
  catch (const std::exception& error) {
    Fail(Stage6BundleErrorCode::kInvalidBundle,std::string("performance rank detail is invalid: ")+error.what());
  }
  return digest;
}
void CopyDiagnosticFiles(const Stage6BundleInput& input,const fs::path& stage,
    const std::vector<std::pair<std::string,ordered_json>>& runner_receipts,
    std::vector<FileReceipt>* payload_receipts) {
  const auto found=std::find_if(runner_receipts.begin(),runner_receipts.end(),[](const auto& v){return v.first=="performance_profile.json";});
  if (found==runner_receipts.end() || !IsCompactDiagnosticProfile(found->second)) {
    if (!input.diagnostic_files.empty()) Fail(Stage6BundleErrorCode::kInvalidInput,"diagnostic files require a compact performance profile");
    return;
  }
  const auto& profile=found->second;
  ValidateCompactDiagnosticEnvelope(profile);
  if (profile.at("circuit_fingerprint") != input.v2.circuit_ir.fingerprint)
    Fail(Stage6BundleErrorCode::kInvalidInput,"performance profile circuit identity differs");
  std::map<std::string,fs::path> sources;
  for (const auto& source:input.diagnostic_files)
    if (!sources.emplace(source.filename().string(),source).second)
      Fail(Stage6BundleErrorCode::kInvalidInput,"duplicate performance detail source");
  if (sources.size()!=profile.at("details").size())
    Fail(Stage6BundleErrorCode::kInvalidInput,"performance detail source set is incomplete or has extra files");
  for (std::size_t rank=0;rank<profile.at("details").size();++rank) {
    const auto& receipt=profile.at("details").at(rank);
    const auto name=receipt.at("relative_path").get<std::string>();
    const auto source=sources.find(name);
    if (source==sources.end()) Fail(Stage6BundleErrorCode::kInvalidInput,"performance detail source is missing: "+name);
    const auto identity=CaptureBundleFileIdentity(source->second);
    const auto bytes=ReadBoundedDiagnosticBytes(source->second,receipt.at("bytes").get<std::uintmax_t>());
    ValidateDiagnosticBytes(profile,rank,bytes);
    payload_receipts->push_back(WriteVerified(stage,name,bytes,false));
    CheckBundleFileIdentity(source->second,identity);
  }
}
std::set<std::string> ExpectedBundlePayloadFiles(
    bool profile_enabled, const ordered_json& profile, bool factor = false,
    bool native = false) {
  auto expected = RequiredPayloadFiles(profile_enabled, factor, native);
  if (!profile_enabled || !IsCompactDiagnosticProfile(profile)) return expected;
  for (const auto& receipt : profile.at("details")) {
    if (!expected.insert(receipt.at("relative_path").get<std::string>()).second)
      Fail(Stage6BundleErrorCode::kInvalidBundle, "duplicate performance detail destination");
  }
  return expected;
}

std::vector<std::pair<std::string, ordered_json>> LoadRunnerReceipts(
    const std::vector<fs::path> &paths,
    const bool performance_profile_enabled, const bool factor = false) {
  const auto required =
      RequiredRunnerReceipts(performance_profile_enabled, factor);
  std::map<std::string, ordered_json> documents;
  for (const auto &path : paths) {
    RequireRegularFile(path, "runner receipt");
    const std::string name = path.filename().string();
    const ordered_json document = ReadCanonicalJson(path);
    ValidateRunnerReceiptDocument(name, document);
    if (required.count(name) == 0 ||
        !documents.emplace(name, document).second) {
      Fail(Stage6BundleErrorCode::kInvalidInput,
           "runner receipt names are missing, duplicated, or unsupported");
    }
  }
  if (documents.size() != required.size()) {
    Fail(Stage6BundleErrorCode::kInvalidInput,
         "the complete runner receipt set is required");
  }
  return {documents.begin(), documents.end()};
}

void ValidateCompiledExecution(
    const std::vector<distributed::CompiledLayerReceipt> &receipts,
    const CircuitIR &circuit) {
  if (receipts.size() != circuit.layers.size()) {
    Fail(Stage6BundleErrorCode::kInvalidInput,
         "compiled execution does not cover every transport layer");
  }
  for (std::size_t index = 0; index < receipts.size(); ++index) {
    if (receipts[index].layer_ordinal != index ||
        receipts[index].circuit_fingerprint != circuit.fingerprint) {
      Fail(Stage6BundleErrorCode::kInvalidInput,
           "compiled execution is detached from the transport circuit");
    }
    ValidateJsonValue(
        distributed::CompiledLayerReceiptToJson(receipts[index]));
  }
}

void ValidateCheckpointEvidence(
    const distributed::CanonicalDistributedCheckpointV2Header &header,
    const CircuitIR &circuit,
    const std::vector<distributed::CompiledLayerReceipt> &compiled,
    Stage6RunStatus status) {
  const auto &identity = header.identity;
  if (identity.source_circuit_fingerprint != circuit.fingerprint ||
      identity.completed_layer_count != circuit.layers.size() ||
      compiled.empty() ||
      identity.final_layer_fingerprint != compiled.back().plan_fingerprint ||
      header.provenance.layer_plan_fingerprint !=
          compiled.back().plan_fingerprint) {
    Fail(Stage6BundleErrorCode::kInvalidInput,
         "final checkpoint is detached from compiled execution");
  }
  std::set<std::size_t> sites;
  for (const auto &block : header.logical_blocks) {
    sites.insert(block.physical_site_ids.begin(),
                 block.physical_site_ids.end());
  }
  if (sites.size() != circuit.num_sites) {
    Fail(Stage6BundleErrorCode::kInvalidInput,
         "final checkpoint physical-site cover is incomplete");
  }
  for (std::size_t site = 0; site < circuit.num_sites; ++site) {
    if (sites.count(site) == 0) {
      Fail(Stage6BundleErrorCode::kInvalidInput,
           "final checkpoint physical-site cover is inconsistent");
    }
  }
  if (Stage6RunStatusIsStage7Eligible(status) &&
      (!std::holds_alternative<distributed::DerivedNormalizedEvidence>(
           header.norm_evidence) ||
       !std::holds_alternative<distributed::AppliedNormalizationRecord>(
           header.normalization))) {
    Fail(Stage6BundleErrorCode::kInvalidInput,
         "Stage 7 eligible checkpoint lacks final normalization evidence");
  }
}

#if defined(__linux__)


class ScopedSourceFd final {
 public:
  explicit ScopedSourceFd(int fd) noexcept : fd_(fd) {}
  ~ScopedSourceFd() {
    if (fd_ >= 0) ::close(fd_);
  }
  int get() const noexcept { return fd_; }
  int Close() noexcept {
    const int fd = fd_;
    fd_ = -1;
    return ::close(fd);
  }

 private:
  int fd_;
};
#endif

void ValidateProfileCheckpointBinding(const ordered_json& profile,
    const distributed::CanonicalDistributedCheckpointV2Header& header) {
  if (IsCompactDiagnosticProfile(profile) &&
      (profile.at("state_generation") != header.generation ||
       profile.at("circuit_fingerprint") != header.identity.source_circuit_fingerprint))
    Fail(Stage6BundleErrorCode::kInvalidBundle, "performance profile is detached from final checkpoint identity");
}

struct CopiedBundlePayload final { std::uintmax_t bytes; std::string sha256; };
CopiedBundlePayload CopyStableBundlePayload(const fs::path& source,
    const fs::path& destination, std::uint8_t* buffer, std::size_t buffer_bytes,
    std::optional<std::uintmax_t> expected_bytes = std::nullopt) {
  RequireRegularFile(source, "final checkpoint");
  std::ofstream output(destination, std::ios::binary | std::ios::out);
  if (!output) {
    Fail(Stage6BundleErrorCode::kIoFailure,
         "cannot open final checkpoint copy streams");
  }
  std::uintmax_t copied = 0;
#if defined(__linux__)
  int open_flags = O_RDONLY;
#if defined(O_CLOEXEC)
  open_flags |= O_CLOEXEC;
#endif
#if defined(O_NOFOLLOW)
  open_flags |= O_NOFOLLOW;
#endif
  const int source_fd = ::open(source.c_str(), open_flags);
  ScopedSourceFd source_handle(source_fd);
  struct stat source_before {};
  if (source_fd < 0 || ::fstat(source_fd, &source_before) != 0 ||
      !S_ISREG(source_before.st_mode)) {
    Fail(Stage6BundleErrorCode::kIoFailure,
         "cannot open stable final checkpoint source");
  }
  Sha256 copied_source_sha;
  for (;;) {
    const ssize_t count = ::read(source_fd, buffer, buffer_bytes);
    if (count < 0 && errno == EINTR) continue;
    if (count < 0) {
      Fail(Stage6BundleErrorCode::kIoFailure,
           "cannot read source final checkpoint");
    }
    if (count == 0) break;
    const auto bytes = static_cast<std::size_t>(count);
    if (expected_bytes && (copied > *expected_bytes || bytes > *expected_bytes-copied))
      Fail(Stage6BundleErrorCode::kHashMismatch,"factor source exceeded its bound publication extent");
    ObserveCheckpointIoBuffer(bytes);
    copied_source_sha.Update(buffer, bytes);
#if defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
    g_checkpoint_copy_source_bytes.fetch_add(bytes,
                                             std::memory_order_relaxed);
#endif
    output.write(reinterpret_cast<const char *>(buffer), count);
    if (!output) {
      Fail(Stage6BundleErrorCode::kIoFailure,
           "cannot write staged final checkpoint");
    }
    copied += bytes;
  }
  struct stat source_after {};
  const int stat_result = ::fstat(source_fd, &source_after);
  const int close_result = source_handle.Close();
  if (stat_result != 0 || close_result != 0) {
    Fail(Stage6BundleErrorCode::kIoFailure,
         "cannot close stable final checkpoint source");
  }
#else
  std::ifstream input(source, std::ios::binary);
  if (!input) {
    Fail(Stage6BundleErrorCode::kIoFailure,
         "cannot open final checkpoint copy streams");
  }
  while (input) {
    input.read(reinterpret_cast<char *>(buffer),
               static_cast<std::streamsize>(buffer_bytes));
    const auto count = input.gcount();
    if (count <= 0) break;
    const auto bytes = static_cast<std::size_t>(count);
    if (expected_bytes && (copied > *expected_bytes || bytes > *expected_bytes-copied))
      Fail(Stage6BundleErrorCode::kHashMismatch,"factor source exceeded its bound publication extent");
    ObserveCheckpointIoBuffer(bytes);
#if defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
    g_checkpoint_copy_source_bytes.fetch_add(bytes,
                                             std::memory_order_relaxed);
#endif
    output.write(reinterpret_cast<const char *>(buffer), count);
    if (!output) {
      Fail(Stage6BundleErrorCode::kIoFailure,
           "cannot write staged final checkpoint");
    }
    copied += bytes;
  }
  if (input.bad()) {
    Fail(Stage6BundleErrorCode::kIoFailure,
         "cannot read source final checkpoint");
  }
#endif
  if (expected_bytes && copied != *expected_bytes)
    Fail(Stage6BundleErrorCode::kHashMismatch,"factor source extent differs from publication");
  output.flush();
  output.close();
  if (!output) {
    Fail(Stage6BundleErrorCode::kIoFailure,
         "cannot close staged final checkpoint");
  }
  FlushFile(destination);

#if defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
  if (g_test_fault ==
      Stage6BundleTestFault::kReplaceCheckpointSourceAfterCopy) {
    const fs::path displaced = source.string() + ".displaced";
    std::error_code replace_error;
    fs::rename(source, displaced, replace_error);
    if (replace_error) {
      Fail(Stage6BundleErrorCode::kIoFailure,
           "cannot displace checkpoint source for replacement test");
    }
    fs::copy_file(displaced, source, fs::copy_options::none, replace_error);
    if (replace_error) {
      Fail(Stage6BundleErrorCode::kIoFailure,
           "cannot replace checkpoint source for replacement test");
    }
  }
#endif
#if defined(__linux__)
  struct stat current_source {};
  if (::stat(source.c_str(), &current_source) != 0 ||
      !SameStableSource(source_before, source_after) ||
      !SameStableSource(source_after, current_source) ||
      copied != static_cast<std::uintmax_t>(source_after.st_size)) {
    Fail(Stage6BundleErrorCode::kHashMismatch,
         "final checkpoint source changed while being copied");
  }
#endif

#if !defined(__linux__) && defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
  g_checkpoint_source_rescan_bytes.fetch_add(
      fs::file_size(source), std::memory_order_relaxed);
#endif
#if !defined(__linux__)
  const std::string source_digest = Sha256Hex(ComputeFileSha256(source));
#else
  const std::string source_digest = Sha256Hex(copied_source_sha.Final());
#endif
  return {copied, source_digest};
}

FileReceipt CopyCheckpointVerified(
    const fs::path &source, const fs::path &stage, const CircuitIR &circuit,
    const std::vector<distributed::CompiledLayerReceipt> &compiled,
    const Stage6RunStatus status, const ordered_json* profile,
    const std::size_t metadata_budget_bytes) {
  std::shared_ptr<const BundleFileIdentity> verified_identity;

  const auto maximum_index_bytes =
      distributed::CheckpointV2MaximumIndexBytesForMetadataBudget(metadata_budget_bytes);
  if (maximum_index_bytes == 0)
    throw local::ResourceLimit("Stage 6 checkpoint metadata budget cannot hold the header");
  // Fail on invalid/inadmissible metadata before copying a potentially huge payload.
  {
    Stage6PublishedCheckpointIo source_index(source, false);
    try {
      const auto inspected = distributed::InspectPublishedDistributedCheckpointV2(
          source_index, maximum_index_bytes);
      ValidateCheckpointEvidence(inspected.header, circuit, compiled, status);
      if (profile) ValidateProfileCheckpointBinding(*profile, inspected.header);
    } catch (const local::ResourceLimit&) { throw; }
    catch (const Stage6BundleError&) { throw; }
    catch (const std::exception& error) {
      Fail(Stage6BundleErrorCode::kInvalidInput,
           std::string("final checkpoint metadata is invalid: ") + error.what());
    }
  }
  const fs::path destination = stage / "FINAL.samdpc2";
  std::vector<std::uint8_t> buffer(kCheckpointIoTileBytes);
  const auto copied = CopyStableBundlePayload(source, destination, buffer.data(), buffer.size());
  distributed::InspectedDistributedCheckpointV2 inspected;
  std::string destination_digest;
  try {
    verified_identity = CaptureBundleFileIdentity(destination);
    Stage6PublishedCheckpointIo checkpoint_io(destination);
    inspected = distributed::VerifyPublishedDistributedCheckpointV2(
        checkpoint_io, kCheckpointIoTileBytes,
        maximum_index_bytes);
    destination_digest = Sha256Hex(checkpoint_io.CompletedDigest());
  } catch (const Stage6BundleError &) {
    throw;
  } catch (const local::ResourceLimit &) {
    throw;
  } catch (const std::exception &) {
    Fail(Stage6BundleErrorCode::kInvalidInput,
         "final checkpoint is not a valid SAMDPC2 document");
  }
  ValidateCheckpointEvidence(inspected.header, circuit, compiled, status);
  if (profile) ValidateProfileCheckpointBinding(*profile, inspected.header);
  std::error_code error;
  const auto destination_size = fs::file_size(destination, error);
  if (error || destination_size != copied.bytes ||
      inspected.total_bytes != copied.bytes ||
      destination_digest != copied.sha256) {
    Fail(Stage6BundleErrorCode::kHashMismatch,
         "Stage 6 final checkpoint copy verification failed");
  }
  CheckBundleFileIdentity(destination, verified_identity);
  return {"FINAL.samdpc2", destination_size, destination_digest, verified_identity};
}


constexpr const char* kFactorRepresentation = "factor-mps-v1";
void FactorRequire(bool condition, const char* message) {
  if (!condition) Fail(Stage6BundleErrorCode::kInvalidBundle, message);
}
std::uint64_t FactorWord(const ordered_json& j, const char* key) {
  FactorRequire(j.contains(key) && j.at(key).is_number_unsigned(), "factor binding requires an unsigned field");
  return j.at(key).get<std::uint64_t>();
}
bool FactorBool(const ordered_json& j, const char* key) {
  FactorRequire(j.contains(key) && j.at(key).is_boolean(), "factor binding requires a boolean field");
  return j.at(key).get<bool>();
}
bool JsonSame(const ordered_json& a, const ordered_json& b) {
  return CanonicalJsonBytes(a) == CanonicalJsonBytes(b);
}
ordered_json FactorRetentionJson(const distributed::runner::RetentionPolicy& policy) {
  ordered_json result{{"kind", policy.index()}};
  std::visit([&](const auto& p) {using P=std::decay_t<decltype(p)>;
    if constexpr (!std::is_same_v<P,distributed::runner::FullRankRetention>) result["trunc_tol"]=p.trunc_tol;
    if constexpr (std::is_same_v<P,distributed::runner::ToleranceWithCapRetention>) {result["chi_max"]=p.chi_max;if(p.fixed_rank)result["fixed_rank"]=true;}
  },policy);return result;
}
ordered_json FactorNormScheduleJson(const distributed::runner::NormSchedule& schedule) {
  ordered_json result{{"kind",schedule.index()}};
  std::visit([&](const auto& p) {using P=std::decay_t<decltype(p)>;
    if constexpr (std::is_same_v<P,distributed::runner::EveryKLayers>) result["k"]=p.k;
    if constexpr (std::is_same_v<P,distributed::runner::SelectedLayers>) result["layer_ordinals"]=p.layer_ordinals;
  },schedule);return result;
}
void ValidateFactorLimits(std::size_t index, std::size_t journal, std::size_t tile) {
  FactorRequire(index && index<=kFactorMaximumIndexBytes && journal>=208 && journal<=64U*1024U*1024U &&
      tile>=64 && tile<=kCheckpointIoTileBytes && tile%16==0, "factor bundle byte limits are invalid");
}
ordered_json FactorBindingJson(const Stage6FactorArtifactInput& input) {
  FactorRequire(input.verification_ledger!=nullptr, "factor bundle requires a verification ledger");
  ValidateFactorLimits(input.maximum_index_bytes,input.maximum_journal_bytes,input.io_tile_bytes);
  const auto& p=input.publication.get();const auto& c=p.checkpoint();
  FactorRequire(input.local_gate_flush==p.local_gate_flush_enabled(),"factor flush setting differs from private completed publication");
  FactorRequire(p.journal_bytes()<=input.maximum_journal_bytes, "factor journal exceeds configured byte limit");
  return {{"schema","sam.stage6.factor_artifact.v1"},{"representation",kFactorRepresentation},{"resume_supported",false},
    {"source_fingerprint",c.source_fingerprint()},{"generation",c.generation()},
    {"scientific_configuration_fingerprint",c.scientific_configuration_fingerprint()},
    {"run_configuration_fingerprint",p.run_configuration_fingerprint()},
    {"checkpoint_request_identity",c.request_identity()},{"journal_request_identity",p.journal_request_identity()},
    {"checkpoint_bytes",c.total_bytes()},{"checkpoint_index_sha256",Sha256Hex(c.index_digest())},
    {"checkpoint_payload_sha256",Sha256Hex(c.payload_digest())},{"journal_bytes",p.journal_bytes()},
    {"journal_sha256",Sha256Hex(p.journal_digest())},{"retention",FactorRetentionJson(input.retention)},
    {"norm_schedule",FactorNormScheduleJson(input.norm_schedule)},
    {"verify_after_normalization",input.verify_after_normalization},{"local_gate_flush",input.local_gate_flush},
    {"dynamic_schedule",input.dynamic_schedule?distributed::ToCanonicalJson(*input.dynamic_schedule,true):ordered_json{{"kind","fixed_partition"}}},
    {"limits",{{"maximum_index_bytes",input.maximum_index_bytes},{"maximum_journal_bytes",input.maximum_journal_bytes},{"io_tile_bytes",input.io_tile_bytes}}}};
}
struct ParsedFactorBinding final {
  distributed::runner::RetentionPolicy retention;
  distributed::runner::NormSchedule norm;
  std::optional<distributed::DynamicPartitionSchedule> schedule;
  std::size_t index_bytes,journal_bytes,tile_bytes;
};
ParsedFactorBinding ParseFactorBinding(const ordered_json& b,const CircuitIR& circuit) {
  FactorRequire(b.is_object() && b.size()==20 && b.at("schema")=="sam.stage6.factor_artifact.v1" &&
      b.at("representation")==kFactorRepresentation && !FactorBool(b,"resume_supported"), "factor artifact schema or representation differs");
  for (const auto* name : {"source_fingerprint","scientific_configuration_fingerprint","run_configuration_fingerprint",
      "checkpoint_request_identity","journal_request_identity","checkpoint_bytes","journal_bytes"}) FactorRequire(FactorWord(b,name)>0,"factor publication binding is zero");
  (void)FactorWord(b,"generation");(void)FactorBool(b,"verify_after_normalization");(void)FactorBool(b,"local_gate_flush");
  for (const auto* name : {"checkpoint_index_sha256","checkpoint_payload_sha256","journal_sha256"}) (void)ParseSha256Hex(b.at(name).get<std::string>());
  const auto& limits=b.at("limits");FactorRequire(limits.size()==3,"factor limit fields differ");
  const auto index=FactorWord(limits,"maximum_index_bytes"),journal=FactorWord(limits,"maximum_journal_bytes"),tile=FactorWord(limits,"io_tile_bytes");
  FactorRequire(index<=std::numeric_limits<std::size_t>::max() && journal<=std::numeric_limits<std::size_t>::max() && tile<=std::numeric_limits<std::size_t>::max(),"factor limits exceed address range");
  ValidateFactorLimits(index,journal,tile);FactorRequire(FactorWord(b,"journal_bytes")<=journal,"factor bound journal exceeds admission");
  distributed::runner::RetentionPolicy retention;const auto& r=b.at("retention");
  switch(FactorWord(r,"kind")) {
    case 0:retention=distributed::runner::FullRankRetention{};break;
    case 1:retention=distributed::runner::ToleranceOnlyRetention{r.at("trunc_tol").get<double>()};break;
    case 2:retention=distributed::runner::ToleranceWithCapRetention{r.at("trunc_tol").get<double>(),static_cast<std::size_t>(FactorWord(r,"chi_max")),r.value("fixed_rank",false)};break;
    default:Fail(Stage6BundleErrorCode::kInvalidBundle,"factor retention kind is unknown");
  }
  retention=distributed::runner::ValidateRetentionPolicy(retention);FactorRequire(JsonSame(r,FactorRetentionJson(retention)),"factor retention fields differ");
  distributed::runner::NormSchedule norm;const auto& n=b.at("norm_schedule");
  switch(FactorWord(n,"kind")) {
    case 0:norm=distributed::runner::FinalOnly{};break;
    case 1:norm=distributed::runner::SelectedLayers{n.at("layer_ordinals").get<std::vector<std::size_t>>()};break;
    case 2:norm=distributed::runner::EveryKLayers{static_cast<std::size_t>(FactorWord(n,"k"))};break;
    case 3:norm=distributed::runner::EveryLayer{};break;
    default:Fail(Stage6BundleErrorCode::kInvalidBundle,"factor norm schedule kind is unknown");
  }
  (void)distributed::runner::CanonicalizeNormSchedule(norm,circuit.layers.size());
  FactorRequire(JsonSame(n,FactorNormScheduleJson(norm)),"factor norm schedule fields differ");
  std::optional<distributed::DynamicPartitionSchedule> schedule;
  const auto& schedule_json=b.at("dynamic_schedule");
  if(schedule_json!=ordered_json{{"kind","fixed_partition"}})schedule=distributed::ParseDynamicPartitionSchedule(schedule_json,circuit);
  return {std::move(retention),std::move(norm),std::move(schedule),static_cast<std::size_t>(index),static_cast<std::size_t>(journal),static_cast<std::size_t>(tile)};
}
// These are only decoded diagnostic records. No compiler, execution, run or
// normalized-state authority can be produced by this parser.
std::vector<distributed::CompiledLayerReceipt> ParseFactorCompiled(const ordered_json& document,const CircuitIR& circuit) {
  FactorRequire(document.is_object() && document.size()==2 && document.at("schema")==kCompiledExecutionSchema &&
      document.at("layers").is_array() && document.at("layers").size()==circuit.layers.size(),"factor compiled diagnostic envelope differs");
  std::vector<distributed::CompiledLayerReceipt> result;result.reserve(circuit.layers.size());
  for(const auto& layer:document.at("layers")) {
    distributed::CompiledLayerReceipt r{static_cast<std::size_t>(FactorWord(layer,"layer_ordinal")),layer.at("circuit_fingerprint").get<std::string>(),FactorWord(layer,"plan_fingerprint"),{}};
    FactorRequire(layer.at("operations").is_array(),"factor compiled operations are not an array");r.operations.reserve(layer.at("operations").size());
    for(const auto& op:layer.at("operations")) {
      distributed::CompiledOperationReceipt v;v.operation_id=op.at("operation_id").get<std::string>();
      const auto kind=op.at("kind").get<std::string>();
      if(kind=="one_site")v.kind=distributed::CompiledOperationKind::kOneSite;
      else if(kind=="within_block_two_site")v.kind=distributed::CompiledOperationKind::kWithinBlockTwoSite;
      else if(kind=="cross_block_two_site")v.kind=distributed::CompiledOperationKind::kCrossBlockTwoSite;
      else if(kind=="skipped_identity")v.kind=distributed::CompiledOperationKind::kSkippedIdentity;
      else Fail(Stage6BundleErrorCode::kInvalidBundle,"factor compiled diagnostic kind differs");
      v.source_gate_ids=op.at("source_gate_ids").get<std::vector<std::string>>();v.ordered_sites=op.at("ordered_sites").get<std::vector<std::size_t>>();
      v.matrix_sha256=op.at("matrix_sha256").get<std::string>();v.fusion_order=op.at("fusion_order").get<std::string>();
      if(!op.at("wave_ordinal").is_null())v.wave_ordinal=FactorWord(op,"wave_ordinal");
      if(!op.at("task_ordinal").is_null())v.task_ordinal=FactorWord(op,"task_ordinal");
      if(!op.at("skip_reason").is_null())v.skip_reason=op.at("skip_reason").get<std::string>();
      v.matrix=op.at("matrix");r.operations.push_back(std::move(v));
    }
    FactorRequire(JsonSame(layer,distributed::CompiledLayerReceiptToJson(r)),"factor compiled diagnostic has unexpected fields");result.push_back(std::move(r));
  }
  ValidateCompiledExecution(result,circuit);return result;
}
struct FactorBundleCheck final {
  FileReceipt checkpoint,journal;
  distributed::FactorCompletedJournalDiagnostic diagnostic;
};
#if !defined(SAM_PRODUCT_DISABLE_FACTOR_ARTIFACTS) || SAM_PRODUCT_DISABLE_FACTOR_ARTIFACTS != 1
distributed::LeasedBuffer<std::uint8_t> ReadFactorJournal(const fs::path& path,
    const std::shared_ptr<const BundleFileIdentity>& identity,std::size_t bytes,std::size_t tile,
    const std::shared_ptr<local::MemoryLedger>& ledger) {
  distributed::LeasedBuffer<std::uint8_t> result(ledger,bytes,local::MemoryKind::kWorkspace);
  if(result.values().capacity()>result.reserved_bytes())throw local::ResourceLimit("factor journal buffer capacity exceeds admission");
#if defined(__linux__)
  for(std::size_t at=0;at<bytes;) {
    const auto count=std::min(tile,bytes-at);const auto read=::pread(identity->descriptor,result.data()+at,count,static_cast<off_t>(at));
    if(read<0 && errno==EINTR)continue;
    FactorRequire(read>0 && static_cast<std::size_t>(read)<=count,"factor journal read is truncated");ObserveCheckpointIoBuffer(read);at+=read;
  }
#else
  std::ifstream input(path,std::ios::binary);
  for(std::size_t at=0;at<bytes;) {const auto count=std::min(tile,bytes-at);input.read(reinterpret_cast<char*>(result.data()+at),count);FactorRequire(input.gcount()==static_cast<std::streamsize>(count),"factor journal read is truncated");ObserveCheckpointIoBuffer(count);at+=count;}
#endif
  CheckBundleFileIdentity(path,identity);return result;
}
#endif
FactorBundleCheck CheckFactorFiles(const fs::path& directory,const ordered_json& binding,
    const CircuitIR& circuit,const std::vector<distributed::CompiledLayerReceipt>& compiled,
    const std::shared_ptr<local::MemoryLedger>& ledger,const ordered_json* profile) {
#if defined(SAM_PRODUCT_DISABLE_FACTOR_ARTIFACTS) && SAM_PRODUCT_DISABLE_FACTOR_ARTIFACTS == 1
  (void)directory;(void)binding;(void)circuit;(void)compiled;(void)ledger;(void)profile;
  Fail(Stage6BundleErrorCode::kInvalidBundle,
       "factor checkpoint artifacts are unsupported by the ScaLAPACK-only product");
#else
  auto e=ParseFactorBinding(binding,circuit);FactorRequire(ledger!=nullptr,"factor verification ledger is missing");
  const auto checkpoint_path=directory/"FINAL.samfpc1",journal_path=directory/"FINAL.samfcj1";
  RequireRegularFile(checkpoint_path,"factor checkpoint");RequireRegularFile(journal_path,"factor completion journal");
  const auto checkpoint_identity=CaptureBundleFileIdentity(checkpoint_path);
  // Both codecs read contiguous prefix/index, one 64-byte trailer, then the
  // complete contiguous payload. A >=64 byte tile preserves that strict order.
  Stage6PublishedCheckpointIo checkpoint_io(checkpoint_path);
  auto inspected=distributed::InspectPublishedFactorCheckpointV1(checkpoint_io,{e.index_bytes,e.tile_bytes},ledger);
  const auto checkpoint_sha=Sha256Hex(checkpoint_io.CompletedDigest());CheckBundleFileIdentity(checkpoint_path,checkpoint_identity);
  FactorRequire(inspected.source_fingerprint()==FactorWord(binding,"source_fingerprint") && inspected.generation()==FactorWord(binding,"generation") &&
    inspected.scientific_configuration_fingerprint()==FactorWord(binding,"scientific_configuration_fingerprint") && inspected.total_bytes()==FactorWord(binding,"checkpoint_bytes") &&
    Sha256Hex(inspected.index_digest())==binding.at("checkpoint_index_sha256") && Sha256Hex(inspected.payload_digest())==binding.at("checkpoint_payload_sha256"),"factor checkpoint differs from original private publication");
  const auto journal_identity=CaptureBundleFileIdentity(journal_path);const auto bytes=FactorWord(binding,"journal_bytes");
  FactorRequire(bytes<=e.journal_bytes && fs::file_size(journal_path)==bytes,"factor journal extent differs from publication");
  auto journal=ReadFactorJournal(journal_path,journal_identity,bytes,e.tile_bytes,ledger);
  const auto journal_digest=ComputeSha256(journal.data(),journal.size());FactorRequire(Sha256Hex(journal_digest)==binding.at("journal_sha256"),"factor journal differs from original private publication digest");
  const distributed::FactorCompletedJournalExpectation expected{circuit,compiled,e.retention,e.norm,
    FactorWord(binding,"scientific_configuration_fingerprint"),FactorWord(binding,"run_configuration_fingerprint"),
    FactorWord(binding,"checkpoint_request_identity"),FactorWord(binding,"journal_request_identity"),
    FactorBool(binding,"verify_after_normalization"),FactorBool(binding,"local_gate_flush"),e.schedule?&*e.schedule:nullptr};
  auto diagnostic=distributed::VerifyFactorCompletedJournalV1(journal.data(),journal.size(),e.journal_bytes,expected,inspected);
  if(profile && IsCompactDiagnosticProfile(*profile)) FactorRequire(profile->at("state_generation")==inspected.generation() && profile->at("circuit_fingerprint")==circuit.fingerprint,"factor performance profile differs from actual final source");
  CheckBundleFileIdentity(checkpoint_path,checkpoint_identity);CheckBundleFileIdentity(journal_path,journal_identity);
  return {{"FINAL.samfpc1",inspected.total_bytes(),checkpoint_sha,checkpoint_identity},
    {"FINAL.samfcj1",journal.size(),Sha256Hex(journal_digest),journal_identity},std::move(diagnostic)};
#endif
}
ordered_json FactorNormDiagnosticJson(const distributed::FactorJournalNormDiagnostic& n) {
  return {{"kind","verified_factor_norm_diagnostic"},{"squared_norm",n.squared_norm},{"imaginary_residual",n.imaginary_residual},
    {"source_fingerprint",n.source_fingerprint},{"plan_fingerprint",n.plan_fingerprint},{"generation",n.generation}};
}
std::vector<std::pair<std::string,ordered_json>> FactorSummaryDocuments(const ordered_json& binding,
    const distributed::FactorCompletedJournalDiagnostic& d) {
  const auto norm=FactorNormDiagnosticJson(d.source_norm);
  const ordered_json final_norm=d.verified_final_norm?FactorNormDiagnosticJson(*d.verified_final_norm):ordered_json{{"kind","not_requested"}};
  const ordered_json base{{"representation",kFactorRepresentation},{"detail_source","FINAL.samfcj1"}};
  auto checkpoint=base;checkpoint["schema"]="sam.stage6.checkpoint_receipts.v1";checkpoint["factor_publication"]=binding;
  auto norms=base;norms["schema"]="sam.stage6.norm_evidence.v1";norms["source_norm"]=norm;norms["verified_final_norm"]=final_norm;
  auto normalized=base;normalized["schema"]="sam.stage6.final_normalization.v1";normalized["kind"]="applied_factor_normalization_diagnostic";normalized["scale"]=d.normalization_scale;normalized["source_norm"]=norm;normalized["successor_fingerprint"]=binding.at("source_fingerprint");normalized["successor_generation"]=binding.at("generation");
  auto retention=base;retention["schema"]="sam.stage6.truncation_journal.v1";retention["kind"]="factor_journal_summary";
  retention["split_count"]=d.split_count;retention["tolerance_miss_count"]=d.tolerance_miss_count;retention["rank_cap_hit_count"]=d.rank_cap_hit_count;
  retention["completed_layers"]=d.completed_layers;retention["regroup_count"]=d.regroup_count;retention["flush_count"]=d.flush_count;
  return {{"checkpoint_receipts.json",std::move(checkpoint)},{"norm_evidence.json",std::move(norms)},
    {"final_normalization.json",std::move(normalized)},{"truncation_journal.json",std::move(retention)}};
}
FactorBundleCheck CopyFactorFiles(const Stage6BundleInput& input,const fs::path& stage,const ordered_json& binding,const ordered_json* profile) {
  const auto& factor=*input.factor_artifact;
  distributed::LeasedBuffer<std::uint8_t> tile(factor.verification_ledger,factor.io_tile_bytes,local::MemoryKind::kWorkspace);
  if(tile.values().capacity()>tile.reserved_bytes())throw local::ResourceLimit("factor copy tile exceeds admission");
  const auto checkpoint=CopyStableBundlePayload(input.final_checkpoint,stage/"FINAL.samfpc1",tile.data(),tile.size(),FactorWord(binding,"checkpoint_bytes"));
  const auto journal=CopyStableBundlePayload(factor.completion_journal,stage/"FINAL.samfcj1",tile.data(),tile.size(),FactorWord(binding,"journal_bytes"));
  auto checked=CheckFactorFiles(stage,binding,input.v2.circuit_ir,input.compiled_execution,factor.verification_ledger,profile);
  FactorRequire(checkpoint.bytes==checked.checkpoint.size && checkpoint.sha256==checked.checkpoint.sha256 &&
      journal.bytes==checked.journal.size && journal.sha256==checked.journal.sha256,"factor copy differs from actual source descriptor bytes");
  return checked;
}

void ValidateBundleDirectoryShape(const fs::path &final_directory) {
  std::error_code error;
  const auto status = fs::symlink_status(final_directory, error);
  if (error || !fs::is_directory(status) || fs::is_symlink(status)) {
    Fail(Stage6BundleErrorCode::kInvalidBundle,
         "Stage 6 result is not a regular directory");
  }
}

}  // namespace

const char *Stage6RunStatusName(Stage6RunStatus status) noexcept {
  switch (status) {
    case Stage6RunStatus::kComplete:
      return "Complete";
    case Stage6RunStatus::kCompletedWithWarnings:
      return "CompletedWithWarnings";
    case Stage6RunStatus::kFailed:
      return "Failed";
    case Stage6RunStatus::kIncompleteDiagnostic:
      return "IncompleteDiagnostic";
  }
  return "Failed";
}

const char *Stage6RunStatusDisplayName(Stage6RunStatus status) noexcept {
  return status == Stage6RunStatus::kIncompleteDiagnostic
             ? "INCOMPLETE - DIAGNOSTIC ONLY"
             : Stage6RunStatusName(status);
}

bool Stage6RunStatusIsStage7Eligible(Stage6RunStatus status) noexcept {
  return status == Stage6RunStatus::kComplete ||
         status == Stage6RunStatus::kCompletedWithWarnings;
}

const char *Stage6BundleErrorCodeName(Stage6BundleErrorCode code) noexcept {
  switch (code) {
    case Stage6BundleErrorCode::kInvalidInput:
      return "invalid_input";
    case Stage6BundleErrorCode::kDestinationExists:
      return "destination_exists";
    case Stage6BundleErrorCode::kIoFailure:
      return "io_failure";
    case Stage6BundleErrorCode::kHashMismatch:
      return "hash_mismatch";
    case Stage6BundleErrorCode::kInvalidBundle:
      return "invalid_bundle";
  }
  return "unknown";
}

Stage6BundleError::Stage6BundleError(Stage6BundleErrorCode code,
                                     const std::string &message)
    : std::runtime_error(message), code_(code) {}

Stage6BundleErrorCode Stage6BundleError::code() const noexcept {
  return code_;
}

struct VerifiedStage6BundleReceipt::Impl final {
  fs::path directory;
  std::shared_ptr<const BundleFileIdentity> directory_identity;
  std::vector<FileReceipt> files;
  std::string manifest_digest;
  std::size_t checkpoint_metadata_budget_bytes = 0;
};
static void VerifyStage6ResultBundleImpl(const fs::path&, const std::vector<FileReceipt>*,
    std::size_t metadata_budget_bytes = distributed::kCheckpointV2DefaultMetadataBudgetBytes,
    std::optional<Sha256Digest>* deferred_checkpoint = nullptr);
VerifiedStage6BundleReceipt::VerifiedStage6BundleReceipt(std::shared_ptr<const Impl> impl)
    : impl_(std::move(impl)) {}
const std::string& VerifiedStage6BundleReceipt::manifest_sha256() const noexcept {
  static const std::string empty;
  return impl_ ? impl_->manifest_digest : empty;
}
void VerifyStage6ResultBundleUnchanged(const VerifiedStage6BundleReceipt& receipt,
    const fs::path& final_directory) {
  if (!receipt.impl_ || fs::absolute(final_directory).lexically_normal() != receipt.impl_->directory)
    Fail(Stage6BundleErrorCode::kInvalidBundle, "verification receipt belongs to another publication");
  CheckBundleFileIdentity(final_directory, receipt.impl_->directory_identity, true);
#if !defined(__linux__)
  if (Sha256Hex(ComputeFileSha256(final_directory / "bundle_manifest.json")) != receipt.impl_->manifest_digest)
    Fail(Stage6BundleErrorCode::kHashMismatch, "publication manifest differs from verification receipt");
#endif
  VerifyStage6ResultBundleImpl(final_directory, &receipt.impl_->files,
      receipt.impl_->checkpoint_metadata_budget_bytes);
#if !defined(__linux__)
  if (Sha256Hex(ComputeFileSha256(final_directory / "bundle_manifest.json")) != receipt.impl_->manifest_digest)
    Fail(Stage6BundleErrorCode::kHashMismatch, "publication manifest changed during verification");
#endif

  CheckBundleFileIdentity(final_directory, receipt.impl_->directory_identity, true);
}
void PublishStage6ResultBundle(const Stage6BundleInput& input, const fs::path& final_directory) {
  static_cast<void>(PublishStage6ResultBundleVerified(input, final_directory));
}
void VerifyStage6ResultBundle(const fs::path& final_directory, const std::size_t metadata_budget_bytes) {
  VerifyStage6ResultBundleImpl(final_directory, nullptr, metadata_budget_bytes);
}

struct Stage6RecoveryInspection::Impl final {
  fs::path directory;
  std::shared_ptr<const BundleFileIdentity> directory_identity;
  struct File final {
    std::string name;
#if defined(__linux__)
    struct stat identity {};
#else
    Sha256Digest digest {};
#endif
  };
  std::vector<File> files;
  std::optional<Sha256Digest> checkpoint_digest;
};
Stage6RecoveryInspection::Stage6RecoveryInspection(std::shared_ptr<const Impl> impl)
    : impl_(std::move(impl)) {}
const std::optional<Sha256Digest>&
Stage6RecoveryInspection::checkpoint_sha256() const noexcept {
  return impl_->checkpoint_digest;
}
void VerifyStage6RecoverySourceUnchanged(
    const Stage6RecoveryInspection& inspection, const fs::path& directory) {
  const auto& state = inspection.impl_;
  if (!state || fs::absolute(directory).lexically_normal() != state->directory)
    Fail(Stage6BundleErrorCode::kInvalidBundle, "recovery inspection belongs to another source");
  CheckBundleFileIdentity(directory, state->directory_identity, true);
  std::set<std::string> expected, actual;
  for (const auto& file : state->files) {
    const auto path = directory / file.name;
    RequireRegularFile(path, "recovery source");
#if defined(__linux__)
    struct stat current {};
    if (::lstat(path.c_str(), &current) != 0 ||
        !SameStableSource(file.identity, current))
#else
    if (ComputeFileSha256(path) != file.digest)
#endif
      Fail(Stage6BundleErrorCode::kHashMismatch, "recovery source changed: " + file.name);
    expected.insert(file.name);
  }
  for (const auto& entry : fs::directory_iterator(directory))
    actual.insert(entry.path().filename().string());
  if (actual != expected)
    Fail(Stage6BundleErrorCode::kHashMismatch, "recovery source membership changed");
}
Stage6RecoveryInspection InspectStage6ResultBundleForRecovery(
    const fs::path& directory, const std::size_t metadata_budget_bytes) {
  ValidateBundleDirectoryShape(directory);
  auto state = std::make_shared<Stage6RecoveryInspection::Impl>();
  state->directory = fs::absolute(directory).lexically_normal();
  state->directory_identity = CaptureBundleFileIdentity(directory, true);
  for (const auto& entry : fs::directory_iterator(directory)) {
    RequireRegularFile(entry.path(), "recovery source");
    Stage6RecoveryInspection::Impl::File file;
    file.name = entry.path().filename().string();
#if defined(__linux__)
    if (::lstat(entry.path().c_str(), &file.identity) != 0)
      Fail(Stage6BundleErrorCode::kIoFailure, "cannot inspect recovery source identity");
#else
    file.digest = ComputeFileSha256(entry.path());
#endif
    state->files.push_back(std::move(file));
  }
  VerifyStage6ResultBundleImpl(directory, nullptr, metadata_budget_bytes,
                              &state->checkpoint_digest);
  Stage6RecoveryInspection result(std::move(state));
  VerifyStage6RecoverySourceUnchanged(result, directory);
  return result;
}

fs::path ResolveStage6NativeCheckpoint(const fs::path& stage6,
    const std::size_t maximum_metadata_bytes) {
  const auto reference=ReadCanonicalJson(stage6/"FINAL.native.json");
  RequireDocumentSchema(reference,"sam.stage6.native_reference.v1","native checkpoint reference");
  fs::path path=reference.at("directory").get<std::string>();
  if(path.is_relative())path=stage6.parent_path()/path;
  const auto m=distributed::InspectNativeCheckpointV1(path,maximum_metadata_bytes);
  const auto sha=Sha256Hex(ComputeFileSha256(path/"manifest.json"));
  if(sha!=reference.at("manifest_sha256") || m.header.generation!=reference.at("generation"))
    Fail(Stage6BundleErrorCode::kHashMismatch,"native checkpoint reference changed");
  return path;
}

VerifiedStage6BundleReceipt PublishStage6ResultBundleVerified(const Stage6BundleInput &input,
                               const fs::path &final_directory) {
  if (final_directory.empty() || final_directory.filename().empty()) {
    Fail(Stage6BundleErrorCode::kInvalidInput,
         "Stage 6 result directory is invalid");
  }
  ValidateResolvedCircuitObject(input.resolved_circuit);
  try {
    ValidateCircuitIrV2Adaptation(input.resolved_circuit, input.v2);
  } catch (const std::invalid_argument &error_value) {
    Fail(Stage6BundleErrorCode::kInvalidInput, error_value.what());
  }
  RequireDocumentSchema(input.source_manifest,
                        "sam.stage6.source_manifest.v1",
                        "source manifest");
  RequireDocumentSchema(input.run_manifest, "sam.stage6.run_manifest.v1",
                        "run manifest");
  ValidateJsonValue(input.source_manifest);
  ValidateJsonValue(input.run_manifest);
  const bool performance_profile_enabled = PerformanceProfileEnabled(
      input.run_manifest, Stage6BundleErrorCode::kInvalidInput);
  ValidateCompiledExecution(input.compiled_execution, input.v2.circuit_ir);
  RequireRegularFile(input.final_checkpoint, "final checkpoint");
  const bool factor = input.factor_artifact.has_value();
  const bool native = bool(input.native_checkpoint);
  if (factor && native)
    Fail(Stage6BundleErrorCode::kInvalidInput,"final artifact formats are mutually exclusive");
  if (!native && input.run_manifest.contains("native_artifact"))
    Fail(Stage6BundleErrorCode::kInvalidInput,"native publication requires its private receipt");
  ordered_json native_binding;
  if (native) {
    const auto& receipt=*input.native_checkpoint;
    const auto checkpoint=distributed::InspectNativeCheckpointV1(
        receipt.directory(), input.checkpoint_metadata_budget_bytes);
    if(fs::absolute(input.final_checkpoint).lexically_normal()!=
        (receipt.directory()/"manifest.json").lexically_normal() ||
        Sha256Hex(ComputeFileSha256(input.final_checkpoint))!=Sha256Hex(receipt.manifest_sha256()) ||
        checkpoint.header.generation!=receipt.generation())
      Fail(Stage6BundleErrorCode::kInvalidInput,"native artifact differs from runner receipt");
    ValidateCheckpointEvidence(checkpoint.header,input.v2.circuit_ir,
        input.compiled_execution,input.status);
    auto relative=receipt.directory().lexically_relative(fs::absolute(final_directory.parent_path()));
    native_binding={{"schema","sam.stage6.native_reference.v1"},
        {"directory",relative.empty()?receipt.directory().generic_string():relative.generic_string()},
        {"manifest_sha256",Sha256Hex(receipt.manifest_sha256())},
        {"generation",receipt.generation()},{"payload_bytes",receipt.payload_bytes()},
        {"integrity","sha256-per-chunk"},{"payload_copied",false}};
  }
  if (!factor && input.run_manifest.contains("factor_artifact"))
    Fail(Stage6BundleErrorCode::kInvalidInput,"factor publication requires its private input binding");
  ordered_json factor_binding;
  if (factor) {
    FactorRequire(Stage6RunStatusIsStage7Eligible(input.status),"a completed factor artifact requires a completed run status");
    RequireRegularFile(input.factor_artifact->completion_journal,"factor completion journal");
    factor_binding=FactorBindingJson(*input.factor_artifact);
    (void)ParseFactorBinding(factor_binding,input.v2.circuit_ir);
  }
  const auto runner_receipts = LoadRunnerReceipts(
      input.runner_receipts, performance_profile_enabled, factor);

  const fs::path parent = final_directory.parent_path().empty()
                              ? fs::path(".")
                              : final_directory.parent_path();
  std::error_code error;
  const auto parent_status = fs::symlink_status(parent, error);
  if (error) {
    Fail(Stage6BundleErrorCode::kIoFailure,
         "cannot inspect Stage 6 result parent: error=" +
             std::to_string(error.value()) + " (" + error.message() + ")");
  }
  if (!fs::is_directory(parent_status) || fs::is_symlink(parent_status)) {
    Fail(Stage6BundleErrorCode::kInvalidInput,
         "Stage 6 result parent must be an existing regular directory");
  }
  auto final_status = fs::symlink_status(final_directory, error);
  if (error == std::errc::no_such_file_or_directory) {
    error.clear();
    final_status = fs::file_status(fs::file_type::not_found);
  } else if (error) {
    Fail(Stage6BundleErrorCode::kIoFailure,
         "cannot inspect Stage 6 result destination: error=" +
             std::to_string(error.value()) + " (" + error.message() + ")");
  }
  if (final_status.type() != fs::file_type::not_found) {
    Fail(Stage6BundleErrorCode::kDestinationExists,
         "Stage 6 result destination already exists");
  }

  const fs::path stage = CreateStagingDirectory(parent, final_directory);
  bool published = false;
  std::shared_ptr<const BundleFileIdentity> directory_identity;
  try {
    std::vector<FileReceipt> payload_receipts;
    const ordered_json resolved_json = ToCanonicalJson(input.resolved_circuit,
                                                       true);
    payload_receipts.push_back(WriteJsonVerified(
        stage, "resolved_circuit.json", resolved_json, true));
    payload_receipts.push_back(WriteJsonVerified(
        stage, "circuit_ir_v2.json", ToCanonicalJson(input.v2.circuit_ir,
                                                       true)));
    payload_receipts.push_back(WriteJsonVerified(
        stage, "lowering_receipt.json", input.v2.lowering_receipt));

    ordered_json compiled = {{"schema", kCompiledExecutionSchema},
                             {"layers", ordered_json::array()}};
    for (const auto &layer : input.compiled_execution) {
      compiled["layers"].push_back(
          distributed::CompiledLayerReceiptToJson(layer));
    }
    payload_receipts.push_back(WriteJsonVerified(
        stage, "compiled_execution.json", compiled));

    ordered_json source_manifest = input.source_manifest;
    const std::string resolved_bytes = CanonicalJsonBytes(resolved_json);
    source_manifest["resolved_circuit_sha256"] = Sha256Hex(ComputeSha256(
        reinterpret_cast<const std::uint8_t *>(resolved_bytes.data()),
        resolved_bytes.size()));
    source_manifest["resolved_circuit_fingerprint"] =
        input.resolved_circuit.fingerprint;
    source_manifest["circuit_ir_v2_fingerprint"] = input.v2.circuit_ir.fingerprint;
    payload_receipts.push_back(WriteJsonVerified(
        stage, "source_manifest.json", source_manifest));

    for (const auto &[name, document] : runner_receipts) {
      payload_receipts.push_back(WriteJsonVerified(stage, name, document));
    }
    CopyDiagnosticFiles(input, stage, runner_receipts, &payload_receipts);
    const ordered_json* compact_profile = nullptr;
    for (const auto& entry : runner_receipts)
      if (entry.first == "performance_profile.json" && IsCompactDiagnosticProfile(entry.second))
        compact_profile = &entry.second;

    if (factor) {
      auto checked=CopyFactorFiles(input,stage,factor_binding,compact_profile);
      if (checked.diagnostic.tolerance_miss_count)
        FactorRequire(input.status==Stage6RunStatus::kCompletedWithWarnings,"factor tolerance misses require warning status");
      payload_receipts.push_back(std::move(checked.checkpoint));
      payload_receipts.push_back(std::move(checked.journal));
      for (const auto& entry:FactorSummaryDocuments(factor_binding,checked.diagnostic))
        payload_receipts.push_back(WriteJsonVerified(stage,entry.first,entry.second));
    } else if (native) {
      payload_receipts.push_back(WriteJsonVerified(stage,"FINAL.native.json",native_binding));
    } else {
      payload_receipts.push_back(CopyCheckpointVerified(
          input.final_checkpoint, stage, input.v2.circuit_ir,
          input.compiled_execution, input.status, compact_profile,
          input.checkpoint_metadata_budget_bytes));
    }

    ordered_json run_manifest = input.run_manifest;
    run_manifest["status"] = Stage6RunStatusName(input.status);
    if (factor) { run_manifest["representation"]=kFactorRepresentation;
      run_manifest["resume_supported"]=false;run_manifest["factor_artifact"]=factor_binding; }
    if (native) {
      run_manifest["representation"]="native-blocks-v1";
      run_manifest["native_artifact"]=native_binding;
      run_manifest["measurement_recovery_supported"]=true;
      run_manifest["resume_supported"]=false;
    }
    run_manifest["compiled_layer_receipt_count"] =
        input.compiled_execution.size();
    run_manifest["result_payload_files"] = FileReceiptsJson(payload_receipts);
    payload_receipts.push_back(
        WriteJsonVerified(stage, "run_manifest.json", run_manifest));

    ordered_json bundle_manifest{
        {"schema", kBundleManifestSchema},
        {"status", Stage6RunStatusName(input.status)},
        {"files", FileReceiptsJson(payload_receipts)}};
    if (factor) bundle_manifest["representation"]=kFactorRepresentation;
    if (native) bundle_manifest["representation"]="native-blocks-v1";
    FileReceipt manifest_receipt = WriteJsonVerified(
        stage, "bundle_manifest.json", bundle_manifest);

    ordered_json status{{"schema", kBundleStatusSchema},
                        {"status", Stage6RunStatusName(input.status)},
                        {"display_status",
                         Stage6RunStatusDisplayName(input.status)},
                        {"stage7_eligible",
                         Stage6RunStatusIsStage7Eligible(input.status) && !factor},
                        {"bundle_manifest_sha256",
                         manifest_receipt.sha256}};
    if (factor) {status["representation"]=kFactorRepresentation;status["resume_supported"]=false;}
    FileReceipt status_receipt =
        WriteJsonVerified(stage, "status.json", status);
    if (Stage6RunStatusIsStage7Eligible(input.status) && !factor) {
      payload_receipts.push_back(WriteJsonVerified(stage, "SUCCESS",
                        {{"schema", "sam.stage6.success.v1"},
                         {"status", Stage6RunStatusName(input.status)},
                         {"status_sha256", status_receipt.sha256}}));
    }
    payload_receipts.push_back(manifest_receipt);
    payload_receipts.push_back(status_receipt);
    directory_identity = CaptureBundleFileIdentity(stage, true);

#if defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
    if (g_test_fault ==
        Stage6BundleTestFault::kSubstituteCheckpointBeforeStageVerification) {
      MutateCheckpointForTest(stage / (factor?"FINAL.samfpc1":"FINAL.samdpc2"), true);
    }
#endif
    VerifyStage6ResultBundleImpl(stage, &payload_receipts,
        input.checkpoint_metadata_budget_bytes);
    FlushDirectoryWhereSupported(stage);
    const bool linked_publication = RenameDirectoryNoReplace(stage, final_directory, &directory_identity, [&] {
      for (auto& file : payload_receipts) file.identity.reset();
      manifest_receipt.identity.reset();
      status_receipt.identity.reset();
    });
    published = true;
    if (linked_publication) {
      // Hard links and removal of staging names change ctime and the directory
      // inode. Rebind only after rechecking the expected bytes; never bless a
      // changed payload merely by capturing its new metadata.
      CheckBundleFileIdentity(final_directory, directory_identity, true);
      for (auto& file : payload_receipts) {
        const auto path = final_directory / file.path;
        auto identity = CaptureBundleFileIdentity(path);
        if (fs::file_size(path) != file.size || Sha256Hex(ComputeFileSha256(path)) != file.sha256)
          Fail(Stage6BundleErrorCode::kHashMismatch, "linked Stage 6 payload changed: " + file.path);
        CheckBundleFileIdentity(path, identity);
        file.identity = std::move(identity);
      }
    }
#if defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
    if (g_test_fault ==
            Stage6BundleTestFault::kFailAfterPublishAndQuarantine ||
        g_test_fault == Stage6BundleTestFault::
                            kFailQuarantineParentFlushAfterRename) {
      Fail(Stage6BundleErrorCode::kIoFailure,
           "injected Stage 6 post-publication failure");
    }
#endif
    FlushDirectoryWhereSupported(parent);
#if defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
    if (g_test_fault ==
        Stage6BundleTestFault::kMutateCheckpointBeforeFinalVerification) {
      MutateCheckpointForTest(final_directory / (factor?"FINAL.samfpc1":"FINAL.samdpc2"), false);
    }
#endif
    CheckBundleFileIdentity(final_directory, directory_identity, true);
    VerifyStage6ResultBundleImpl(final_directory, &payload_receipts,
        input.checkpoint_metadata_budget_bytes);
    auto receipt = std::make_shared<VerifiedStage6BundleReceipt::Impl>();
    receipt->directory = fs::absolute(final_directory).lexically_normal();
    receipt->directory_identity = directory_identity;
    receipt->files = std::move(payload_receipts);
    receipt->manifest_digest = manifest_receipt.sha256;
    receipt->checkpoint_metadata_budget_bytes = input.checkpoint_metadata_budget_bytes;
    return VerifiedStage6BundleReceipt(std::move(receipt));
  } catch (const Stage6BundleError &error_value) {
    if (!published) {
      CleanupOwnedStaging(stage, parent);
    } else if (!CleanupOwnedPublished(final_directory, parent, directory_identity)) {
      throw Stage6BundleError(
          error_value.code(),
          std::string(error_value.what()) +
              "; publication_state=indeterminate");
    }
    throw;
  } catch (const local::ResourceLimit &) {
    if (!published) {
      CleanupOwnedStaging(stage, parent);
    } else if (!CleanupOwnedPublished(final_directory, parent, directory_identity)) {
      throw Stage6BundleError(Stage6BundleErrorCode::kIoFailure,
          "metadata resource refusal; publication_state=indeterminate");
    }
    throw;
  } catch (const std::exception &error_value) {
    if (!published) {
      CleanupOwnedStaging(stage, parent);
    } else if (!CleanupOwnedPublished(final_directory, parent, directory_identity)) {
      throw Stage6BundleError(
          Stage6BundleErrorCode::kIoFailure,
          std::string(error_value.what()) +
              "; publication_state=indeterminate");
    }
    throw Stage6BundleError(Stage6BundleErrorCode::kIoFailure,
                            error_value.what());
  }
}

static void VerifyStage6ResultBundleImpl(
    const fs::path &final_directory, const std::vector<FileReceipt>* verified_files,
    const std::size_t metadata_budget_bytes,
    std::optional<Sha256Digest>* deferred_checkpoint) {
  if (verified_files) {
    for (const auto& receipt : *verified_files)
      CheckBundleFileIdentity(final_directory / receipt.path, receipt.identity);
  }
  ValidateBundleDirectoryShape(final_directory);
  RequireRegularFile(final_directory / "bundle_manifest.json",
                     "bundle manifest");
  ordered_json manifest;
  try {
    manifest = CanonicalizeJson(ordered_json::parse(
        ReadBytes(final_directory / "bundle_manifest.json")));
  } catch (const Stage6BundleError &) {
    throw;
  } catch (const nlohmann::json::exception &) {
    Fail(Stage6BundleErrorCode::kInvalidBundle,
         "Stage 6 bundle manifest is invalid JSON");
  }
  if (!manifest.is_object() ||
      manifest.value("schema", std::string{}) != kBundleManifestSchema ||
      !manifest.contains("files") || !manifest.at("files").is_array()) {
    Fail(Stage6BundleErrorCode::kInvalidBundle,
         "Stage 6 bundle manifest shape is invalid");
  }
  ordered_json run_manifest;
  try {
    run_manifest = CanonicalizeJson(ordered_json::parse(
        ReadBytes(final_directory / "run_manifest.json")));
  } catch (const Stage6BundleError &) {
    throw;
  } catch (const nlohmann::json::exception &) {
    Fail(Stage6BundleErrorCode::kInvalidBundle,
         "Stage 6 run manifest is invalid JSON");
  }
  if (!run_manifest.is_object() ||
      run_manifest.value("schema", std::string{}) !=
          "sam.stage6.run_manifest.v1") {
    Fail(Stage6BundleErrorCode::kInvalidBundle,
         "Stage 6 run manifest schema is invalid");
  }
  const bool performance_profile_enabled = PerformanceProfileEnabled(
      run_manifest, Stage6BundleErrorCode::kInvalidBundle);
  ordered_json profile;
  std::map<std::string, std::size_t> diagnostic_ranks;
  if (performance_profile_enabled) {
    profile = ReadCanonicalJson(final_directory / "performance_profile.json");
    ValidateRunnerReceiptDocument("performance_profile.json", profile);
    if (IsCompactDiagnosticProfile(profile)) {
      for (std::size_t rank = 0; rank < profile.at("details").size(); ++rank)
        diagnostic_ranks.emplace(profile.at("details").at(rank).at("relative_path").get<std::string>(), rank);
    }
  }
  const bool factor=run_manifest.contains("factor_artifact");
  const bool native=run_manifest.contains("native_artifact");
  if (native) {
    FactorRequire(!factor && run_manifest.at("representation")=="native-blocks-v1" &&
        manifest.at("representation")=="native-blocks-v1","native representation mismatch");
    const auto reference=ReadCanonicalJson(final_directory/"FINAL.native.json");
    FactorRequire(JsonSame(reference,run_manifest.at("native_artifact")),
        "native reference differs from run manifest");
    const auto checkpoint=ResolveStage6NativeCheckpoint(final_directory,metadata_budget_bytes);
    const auto inspected=distributed::InspectNativeCheckpointV1(checkpoint,metadata_budget_bytes);
    const auto circuit=ParseAndValidateCircuitIR(ReadCanonicalJson(final_directory/"circuit_ir_v2.json"));
    const auto compiled=ParseFactorCompiled(ReadCanonicalJson(final_directory/"compiled_execution.json"),circuit);
    ValidateCheckpointEvidence(inspected.header,circuit,compiled,Stage6RunStatus::kComplete);
    if(performance_profile_enabled)ValidateProfileCheckpointBinding(profile,inspected.header);
  }
  if (factor) {
    FactorRequire(run_manifest.at("representation")==kFactorRepresentation &&
        manifest.at("representation")==kFactorRepresentation && !FactorBool(run_manifest,"resume_supported"),
        "factor bundle representation metadata differs");
  } else {
    FactorRequire(!run_manifest.contains("representation") || run_manifest.at("representation")!=kFactorRepresentation,
        "factor representation lacks its original binding");
  }
  if (!factor && !native && !verified_files) {
    const auto checkpoint = final_directory / "FINAL.samdpc2";
    const auto identity = CaptureBundleFileIdentity(checkpoint);
    Stage6PublishedCheckpointIo index_io(checkpoint, false);
    const auto maximum_index_bytes = distributed::CheckpointV2MaximumIndexBytesForMetadataBudget(metadata_budget_bytes);
    if (!maximum_index_bytes) throw local::ResourceLimit("Stage 6 checkpoint metadata budget cannot hold the header");
    try {
      const auto inspected = distributed::InspectPublishedDistributedCheckpointV2(index_io, maximum_index_bytes);
      if (IsCompactDiagnosticProfile(profile)) ValidateProfileCheckpointBinding(profile, inspected.header);
    } catch (const local::ResourceLimit&) { throw; }
    catch (const Stage6BundleError&) { throw; }
    catch (const std::exception& error) {
      Fail(Stage6BundleErrorCode::kInvalidBundle,
           std::string("Stage 6 checkpoint metadata is invalid: ") + error.what());
    }
    CheckBundleFileIdentity(checkpoint, identity);
  }
  std::optional<FactorBundleCheck> factor_check;
  if (factor && !verified_files) {
    const auto circuit=ParseAndValidateCircuitIR(ReadCanonicalJson(final_directory/"circuit_ir_v2.json"));
    const auto compiled=ParseFactorCompiled(ReadCanonicalJson(final_directory/"compiled_execution.json"),circuit);
    const auto& binding=run_manifest.at("factor_artifact");const auto parsed=ParseFactorBinding(binding,circuit);
    const auto resident=local::CheckedAdd({local::CheckedMultiply({parsed.index_bytes,std::size_t{16}}),std::size_t{16384}});
    const auto workspace=local::CheckedAdd({parsed.journal_bytes,parsed.tile_bytes});
    auto ledger=local::MemoryLedger::Create({resident,workspace,local::CheckedAdd({resident,workspace})});
    factor_check.emplace(CheckFactorFiles(final_directory,binding,circuit,compiled,ledger,performance_profile_enabled?&profile:nullptr));
    for (const auto& entry:FactorSummaryDocuments(binding,factor_check->diagnostic))
      FactorRequire(JsonSame(ReadCanonicalJson(final_directory/entry.first),entry.second),"factor diagnostic summary differs from its verified journal");
    if(factor_check->diagnostic.tolerance_miss_count)
      FactorRequire(run_manifest.at("status")=="CompletedWithWarnings","factor tolerance misses require warning status");
  }
  std::set<std::string> paths;
  for (const auto &file : manifest.at("files")) {
    if (!file.is_object() || !file.contains("path") ||
        !file.at("path").is_string() || !file.contains("sha256") ||
        !file.at("sha256").is_string() || !file.contains("size") ||
        !file.at("size").is_number_unsigned()) {
      Fail(Stage6BundleErrorCode::kInvalidBundle,
           "Stage 6 bundle file receipt is invalid");
    }
    const std::string name = file.at("path").get<std::string>();
    if (name.empty() || fs::path(name).filename() != fs::path(name) ||
        !paths.insert(name).second) {
      Fail(Stage6BundleErrorCode::kInvalidBundle,
           "Stage 6 bundle file path is unsafe or duplicated");
    }
    const fs::path path = final_directory / name;
    RequireRegularFile(path, "manifest payload");
    const auto size = file.at("size").get<std::uintmax_t>();
    if (fs::file_size(path) != size)
      Fail(Stage6BundleErrorCode::kHashMismatch, "Stage 6 bundle payload size mismatched: " + name);
    if (deferred_checkpoint && !factor && !native && name == "FINAL.samdpc2") {
      *deferred_checkpoint = ParseSha256Hex(file.at("sha256").get<std::string>());
      continue;  // Verified against the actual bytes by streaming recovery.
    }
    const auto diagnostic = diagnostic_ranks.find(name);
    // A detached consumer authenticates and interprets the same bounded bytes.
    // The transaction path uses its private immutable-file receipt instead.
    std::string digest;
    if (factor_check && (name=="FINAL.samfpc1" || name=="FINAL.samfcj1")) {
      const auto& actual=name=="FINAL.samfpc1"?factor_check->checkpoint:factor_check->journal;
      FactorRequire(size==actual.size,"factor manifest extent differs from verified bytes");
      CheckBundleFileIdentity(path,actual.identity);digest=actual.sha256;
    } else {
      digest = !verified_files && diagnostic != diagnostic_ranks.end()
          ? ValidateDiagnosticBytes(profile, diagnostic->second,
              ReadBoundedDiagnosticBytes(path, size))
          : VerifiedBundlePayloadDigest(path, name, size, verified_files);
    }
    if (digest != file.at("sha256").get<std::string>()) {
      Fail(Stage6BundleErrorCode::kHashMismatch,
           "Stage 6 bundle payload hash mismatched: " + name);
    }
  }
  if (paths != ExpectedBundlePayloadFiles(performance_profile_enabled, profile, factor, native)) {
    Fail(Stage6BundleErrorCode::kInvalidBundle,
         "Stage 6 bundle payload set is incomplete or unsupported");
  }

  RequireRegularFile(final_directory / "status.json", "status marker");
  ordered_json status;
  try {
    status = CanonicalizeJson(ordered_json::parse(
        ReadBytes(final_directory / "status.json")));
  } catch (const Stage6BundleError &) {
    throw;
  } catch (const nlohmann::json::exception &) {
    Fail(Stage6BundleErrorCode::kInvalidBundle,
         "Stage 6 status marker is invalid JSON");
  }
  if (!status.is_object() ||
      status.value("schema", std::string{}) != kBundleStatusSchema) {
    Fail(Stage6BundleErrorCode::kInvalidBundle,
         "Stage 6 status marker schema is invalid");
  }
  const std::string status_name = status.value("status", std::string{});
  const std::set<std::string> allowed{"Complete", "CompletedWithWarnings",
                                      "Failed", "IncompleteDiagnostic"};
  if (allowed.count(status_name) == 0 ||
      status_name != manifest.value("status", std::string{}) ||
      status.value("bundle_manifest_sha256", std::string{}) !=
          Sha256Hex(ComputeFileSha256(final_directory /
                                      "bundle_manifest.json"))) {
    Fail(Stage6BundleErrorCode::kInvalidBundle,
         "Stage 6 status marker is inconsistent");
  }
  if (factor) FactorRequire(status.at("representation")==kFactorRepresentation &&
      !FactorBool(status,"resume_supported") && (status_name=="Complete" || status_name=="CompletedWithWarnings"),
      "factor completion status or capability differs");
  const bool eligible = !factor && (status_name == "Complete" ||
                        status_name == "CompletedWithWarnings");
  const std::string expected_display =
      status_name == "IncompleteDiagnostic"
          ? "INCOMPLETE - DIAGNOSTIC ONLY"
          : status_name;
  if (!status.contains("stage7_eligible") ||
      !status.at("stage7_eligible").is_boolean() ||
      status.at("stage7_eligible").get<bool>() != eligible ||
      status.value("display_status", std::string{}) != expected_display) {
    Fail(Stage6BundleErrorCode::kInvalidBundle,
         "Stage 6 eligibility marker is inconsistent");
  }
  std::set<std::string> expected_entries = paths;
  expected_entries.insert("bundle_manifest.json");
  expected_entries.insert("status.json");
  if (eligible) expected_entries.insert("SUCCESS");
  std::set<std::string> actual_entries;
  std::error_code directory_error;
  fs::directory_iterator iterator(final_directory, directory_error);
  const fs::directory_iterator end;
  if (directory_error) {
    Fail(Stage6BundleErrorCode::kInvalidBundle,
         "Stage 6 bundle directory cannot be inspected");
  }
  while (iterator != end) {
    const fs::path entry_path = iterator->path();
    RequireRegularFile(entry_path, "bundle entry");
    actual_entries.insert(entry_path.filename().string());
    iterator.increment(directory_error);
    if (directory_error) {
      Fail(Stage6BundleErrorCode::kInvalidBundle,
           "Stage 6 bundle directory traversal failed");
    }
  }
  if (actual_entries != expected_entries) {
    Fail(Stage6BundleErrorCode::kInvalidBundle,
         "Stage 6 bundle directory contains missing or extra entries");
  }
  const bool success_exists = actual_entries.count("SUCCESS") != 0;
  if (success_exists != eligible) {
    Fail(Stage6BundleErrorCode::kInvalidBundle,
         "Stage 6 success marker does not match status");
  }
  if (success_exists) {
    RequireRegularFile(final_directory / "SUCCESS", "success marker");
    ordered_json success;
    try {
      success = ordered_json::parse(ReadBytes(final_directory / "SUCCESS"));
    } catch (const nlohmann::json::exception &) {
      Fail(Stage6BundleErrorCode::kInvalidBundle,
           "Stage 6 success marker is invalid JSON");
    }
    if (!success.is_object() ||
        success.value("schema", std::string{}) !=
            "sam.stage6.success.v1" ||
        success.value("status", std::string{}) != status_name ||
        success.value("status_sha256", std::string{}) !=
            Sha256Hex(ComputeFileSha256(final_directory / "status.json"))) {
      Fail(Stage6BundleErrorCode::kInvalidBundle,
           "Stage 6 success marker is inconsistent");
    }
  }
  if (verified_files) {
    for (const auto& receipt : *verified_files)
      CheckBundleFileIdentity(final_directory / receipt.path, receipt.identity);
  }
}

#if defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
void SetStage6BundleTestFault(Stage6BundleTestFault fault) noexcept {
  g_test_fault = fault;
}

void ResetStage6BundleCheckpointIoStatistics() noexcept {
  g_maximum_checkpoint_io_buffer_bytes.store(0, std::memory_order_relaxed);
  g_checkpoint_copy_source_bytes.store(0, std::memory_order_relaxed);
  g_checkpoint_source_rescan_bytes.store(0, std::memory_order_relaxed);
  g_checkpoint_semantic_read_bytes.store(0, std::memory_order_relaxed);
}

std::size_t Stage6BundleMaximumCheckpointIoBufferBytes() noexcept {
  return g_maximum_checkpoint_io_buffer_bytes.load(
      std::memory_order_relaxed);
}

std::uintmax_t Stage6BundleCheckpointCopySourceBytes() noexcept {
  return g_checkpoint_copy_source_bytes.load(std::memory_order_relaxed);
}

std::uintmax_t Stage6BundleCheckpointSourceRescanBytes() noexcept {
  return g_checkpoint_source_rescan_bytes.load(std::memory_order_relaxed);
}
std::uintmax_t Stage6BundleCheckpointSemanticReadBytes() noexcept {
  return g_checkpoint_semantic_read_bytes.load(std::memory_order_relaxed);
}
#endif

}  // namespace sam
