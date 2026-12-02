#include "benchmark/lingsheng_benchmark_inputs.h"

#include "contracts/sha256.h"
#include "contracts/strict_json.h"
#include "local/local_errors.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace sam::benchmark {
namespace {

namespace fs = std::filesystem;
using nlohmann::json;

constexpr char kInputSchema[] =
    "sam.lingsheng-benchmark-input-manifest.v1";
constexpr char kGateSchema[] = "sam.lingsheng-ten-gate-manifest.v1";
constexpr char kSelectionSchema[] =
    "sam.lingsheng-ten-gate-selection.v1";
constexpr char kNormSchema[] = "sam.independent-norm-reference.v1";
constexpr char kCheckpointName[] = "layer-00000012.samdpc2";
constexpr std::size_t kMaximumSmallInputBytes = 16U << 20;

[[noreturn]] void Invalid(const std::string &message) {
  throw sam::local::LocalInputError("LingSheng benchmark inputs: " + message);
}

fs::path RequireRegular(const fs::path &path, const char *label) {
  std::error_code error;
  const auto link_status = fs::symlink_status(path, error);
  if (error || fs::is_symlink(link_status) || !fs::is_regular_file(path)) {
    Invalid(std::string(label) + " is not a regular non-symlink file");
  }
  const auto resolved = fs::canonical(path, error);
  if (error) Invalid(std::string("cannot resolve ") + label);
  return resolved;
}

struct Artifact final {
  std::string sha256;
  std::uintmax_t size;
};

std::uint64_t PathIdentity(const fs::path &path) noexcept {
  constexpr std::uint64_t kOffset = UINT64_C(1469598103934665603);
  constexpr std::uint64_t kPrime = UINT64_C(1099511628211);
  std::uint64_t result = kOffset;
  for (const unsigned char byte : path.generic_string()) {
    result ^= byte;
    result *= kPrime;
  }
  return result == 0 ? 1 : result;
}

}  // namespace

LingshengReadOnlyCheckpointIo::LingshengReadOnlyCheckpointIo(
    fs::path checkpoint)
    : checkpoint_(RequireRegular(checkpoint, "checkpoint")),
      request_identity_(PathIdentity(checkpoint_)) {}

LingshengReadOnlyCheckpointIo::~LingshengReadOnlyCheckpointIo() {
  if (input_.is_open()) input_.close();
}

std::uint64_t LingshengReadOnlyCheckpointIo::request_identity()
    const noexcept {
  return request_identity_;
}

bool LingshengReadOnlyCheckpointIo::
    SupportsExclusiveTempNoReplaceAndDirectorySync() const noexcept {
  return false;
}

[[noreturn]] void LingshengReadOnlyCheckpointIo::Unsupported() {
  throw sam::local::LocalInputError(
      "read-only benchmark checkpoint I/O does not support publication");
}

void LingshengReadOnlyCheckpointIo::CreateExclusiveTemporary(std::uint64_t,
                                                              std::uint64_t) {
  Unsupported();
}
void LingshengReadOnlyCheckpointIo::OpenTemporaryForPayloadWrites() {
  Unsupported();
}
void LingshengReadOnlyCheckpointIo::WriteExactAt(std::uint64_t,
                                                  const std::byte *,
                                                  std::size_t) {
  Unsupported();
}
void LingshengReadOnlyCheckpointIo::SyncAndClosePayloadWrites() {
  Unsupported();
}
void LingshengReadOnlyCheckpointIo::OpenTemporaryForReadback() {
  Unsupported();
}
void LingshengReadOnlyCheckpointIo::ReadExactAt(std::uint64_t, std::byte *,
                                                 std::size_t) {
  Unsupported();
}
std::uint64_t LingshengReadOnlyCheckpointIo::TemporaryLength() {
  Unsupported();
}
void LingshengReadOnlyCheckpointIo::CloseReadback() { Unsupported(); }
void LingshengReadOnlyCheckpointIo::OpenTemporaryForTrailerWrite() {
  Unsupported();
}
void LingshengReadOnlyCheckpointIo::SyncAndCloseTrailerWrite() {
  Unsupported();
}
void LingshengReadOnlyCheckpointIo::PublishNoReplace() { Unsupported(); }
void LingshengReadOnlyCheckpointIo::SyncParentDirectory() { Unsupported(); }
void LingshengReadOnlyCheckpointIo::CleanupTemporaryNoThrow() noexcept {}

void LingshengReadOnlyCheckpointIo::OpenPublishedForReadback() {
  if (open_) Invalid("checkpoint readback was opened twice");
  input_.open(checkpoint_, std::ios::binary);
  if (!input_) Invalid("cannot open checkpoint readback");
  open_ = true;
}

void LingshengReadOnlyCheckpointIo::ReadPublishedExactAt(
    const std::uint64_t offset, std::byte *data, const std::size_t bytes) {
  if (!open_ || (bytes != 0 && data == nullptr) ||
      offset > static_cast<std::uint64_t>(
                   std::numeric_limits<std::streamoff>::max()) ||
      bytes > static_cast<std::size_t>(
                  std::numeric_limits<std::streamsize>::max())) {
    Invalid("checkpoint positional read arguments are invalid");
  }
  input_.clear();
  input_.seekg(static_cast<std::streamoff>(offset));
  input_.read(reinterpret_cast<char *>(data),
              static_cast<std::streamsize>(bytes));
  if (input_.gcount() != static_cast<std::streamsize>(bytes)) {
    Invalid("checkpoint positional read was short");
  }
}

std::uint64_t LingshengReadOnlyCheckpointIo::PublishedLength() {
  if (!open_) Invalid("checkpoint length requested before open");
  std::error_code error;
  const auto size = fs::file_size(checkpoint_, error);
  if (error || size > std::numeric_limits<std::uint64_t>::max()) {
    Invalid("checkpoint length is unavailable");
  }
  return static_cast<std::uint64_t>(size);
}

void LingshengReadOnlyCheckpointIo::ClosePublishedReadback() {
  if (!open_) Invalid("checkpoint readback close phase is invalid");
  input_.close();
  if (input_.fail()) Invalid("checkpoint readback close failed");
  open_ = false;
}

}  // namespace sam::benchmark
