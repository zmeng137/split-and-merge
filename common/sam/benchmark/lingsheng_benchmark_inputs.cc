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

bool LowerHexSha256(const std::string &value) {
  return value.size() == 64 &&
         std::all_of(value.begin(), value.end(), [](const char byte) {
           return (byte >= '0' && byte <= '9') ||
                  (byte >= 'a' && byte <= 'f');
         });
}

std::set<std::string> Keys(const json &value) {
  std::set<std::string> result;
  if (!value.is_object()) return result;
  for (auto iterator = value.begin(); iterator != value.end(); ++iterator) {
    result.insert(iterator.key());
  }
  return result;
}

void RequireKeys(const json &value, std::set<std::string> expected,
                 const char *label) {
  if (!value.is_object() || Keys(value) != expected) {
    Invalid(std::string(label) + " field set changed");
  }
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

std::string ReadSmall(const fs::path &path, const char *label) {
  const auto resolved = RequireRegular(path, label);
  std::error_code error;
  const auto size = fs::file_size(resolved, error);
  if (error || size == 0 || size > kMaximumSmallInputBytes) {
    Invalid(std::string(label) + " size is invalid");
  }
  std::ifstream input(resolved, std::ios::binary);
  std::string bytes(static_cast<std::size_t>(size), '\0');
  input.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (!input || input.peek() != std::ifstream::traits_type::eof()) {
    Invalid(std::string("cannot read ") + label);
  }
  return bytes;
}

json ParseCanonical(const std::string &bytes, const char *label) {
  json document;
  try {
    document = sam::ParseStrictJson(bytes);
  } catch (const std::exception &error) {
    Invalid(std::string(label) + " is invalid: " + error.what());
  }
  if (document.dump() != bytes) {
    Invalid(std::string(label) + " is not canonical JSON");
  }
  return document;
}

std::string RequireSha(const json &value, const char *label) {
  if (!value.is_string() || !LowerHexSha256(value.get<std::string>())) {
    Invalid(std::string(label) + " is not canonical SHA-256");
  }
  return value.get<std::string>();
}

bool IsCanonicalDecimal(const std::string_view value) {
  if (value == "0") return true;
  if (value.empty() || value.front() < '1' || value.front() > '9') {
    return false;
  }
  std::size_t index = 1;
  while (index < value.size() && value[index] >= '0' && value[index] <= '9') {
    ++index;
  }
  if (index < value.size() && value[index] == '.') {
    const std::size_t begin = ++index;
    while (index < value.size() && value[index] >= '0' &&
           value[index] <= '9') {
      ++index;
    }
    if (begin == index || value[index - 1] == '0') return false;
  }
  if (index < value.size() && value[index] == 'e') {
    ++index;
    if (index < value.size() && value[index] == '-') ++index;
    if (index == value.size() || value[index] == '0') return false;
    while (index < value.size() && value[index] >= '0' &&
           value[index] <= '9') {
      ++index;
    }
  }
  return index == value.size();
}

std::pair<double, std::string> RequireDecimal(const json &value,
                                               const char *label,
                                               const bool positive) {
  if (!value.is_string()) Invalid(std::string(label) + " is not a string");
  const std::string text = value.get<std::string>();
  if (!IsCanonicalDecimal(text)) {
    Invalid(std::string(label) + " is not a canonical decimal");
  }
  std::size_t consumed = 0;
  double parsed = 0.0;
  try {
    parsed = std::stod(text, &consumed);
  } catch (const std::exception &) {
    Invalid(std::string(label) + " cannot be represented");
  }
  if (consumed != text.size() || !std::isfinite(parsed) || parsed < 0.0 ||
      (positive && parsed == 0.0)) {
    Invalid(std::string(label) + " value is invalid");
  }
  return {parsed, text};
}

struct Artifact final {
  std::string sha256;
  std::uintmax_t size;
};

Artifact VerifyArtifact(const fs::path &root, const std::string &name,
                        const json &record, const bool verify_bytes) {
  RequireKeys(record,
              {"destination", "destination_sha256", "size", "source",
               "source_sha256"},
              "artifact record");
  if (!record["destination"].is_string() ||
      record["destination"].get<std::string>() != name ||
      !record["source"].is_string() ||
      record["source"].get<std::string>().empty() ||
      !record["size"].is_number_unsigned()) {
    Invalid("artifact identity is malformed: " + name);
  }
  const auto source_sha = RequireSha(record["source_sha256"], "source hash");
  const auto destination_sha =
      RequireSha(record["destination_sha256"], "destination hash");
  if (source_sha != destination_sha) {
    Invalid("artifact source/destination hash differs: " + name);
  }
  const auto path = RequireRegular(root / name, name.c_str());
  std::error_code error;
  const auto size = fs::file_size(path, error);
  const auto expected_size = record["size"].get<std::uintmax_t>();
  if (error || size != expected_size) {
    Invalid("artifact size differs: " + name);
  }
  if (verify_bytes) {
    const auto actual = sam::Sha256Hex(sam::ComputeFileSha256(path));
    if (actual != destination_sha) {
      Invalid("artifact hash differs: " + name);
    }
  }
  return {destination_sha, expected_size};
}

void VerifySelection(const json &selection) {
  RequireKeys(selection, {"groups", "schema"}, "selection");
  if (selection["schema"] != kSelectionSchema ||
      !selection["groups"].is_array() ||
      selection["groups"].size() != 3) {
    Invalid("ten-gate selection identity changed");
  }
  const std::vector<json> expected{
      {{"block", 2}, {"count", 4}, {"layer", 12}, {"pattern", "C"}},
      {{"block", 2}, {"count", 4}, {"layer", 13}, {"pattern", "D"}},
      {{"block", 2}, {"count", 2}, {"layer", 18}, {"pattern", "C"}}};
  for (std::size_t index = 0; index < expected.size(); ++index) {
    if (selection["groups"][index] != expected[index]) {
      Invalid("ten-gate selection group changed");
    }
  }
}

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

LingshengBenchmarkInputs VerifyLingshengBenchmarkInputs(
    const fs::path &input_manifest, const fs::path &checkpoint,
    const bool verify_checkpoint_bytes) {
  const auto manifest_path = RequireRegular(input_manifest, "input manifest");
  const auto root = manifest_path.parent_path();
  const auto checkpoint_path = RequireRegular(checkpoint, "checkpoint");
  std::error_code equivalent_error;
  if (checkpoint_path.filename() != kCheckpointName ||
      !fs::equivalent(checkpoint_path, root / kCheckpointName,
                      equivalent_error) ||
      equivalent_error) {
    Invalid("checkpoint is detached from the input-manifest root");
  }

  const auto manifest_bytes = ReadSmall(manifest_path, "input manifest");
  const auto manifest = ParseCanonical(manifest_bytes, "input manifest");
  RequireKeys(manifest,
              {"artifacts", "checkpoint_sha256", "independent_norm",
               "schema", "ten_gate_manifest_sha256"},
              "input manifest");
  if (manifest["schema"] != kInputSchema ||
      !manifest["artifacts"].is_object()) {
    Invalid("input manifest schema changed");
  }
  const auto &artifacts = manifest["artifacts"];
  RequireKeys(artifacts,
              {"circuit_ir_v2.json", "independent-norm-reference.json",
               kCheckpointName, "ten-gate-manifest.json"},
              "input artifacts");
  const auto circuit = VerifyArtifact(root, "circuit_ir_v2.json",
                                      artifacts["circuit_ir_v2.json"], true);
  const auto norm = VerifyArtifact(
      root, "independent-norm-reference.json",
      artifacts["independent-norm-reference.json"], true);
  const auto checkpoint_record = VerifyArtifact(
      root, kCheckpointName, artifacts[kCheckpointName],
      verify_checkpoint_bytes);
  const auto gates = VerifyArtifact(root, "ten-gate-manifest.json",
                                    artifacts["ten-gate-manifest.json"], true);
  const auto checkpoint_sha =
      RequireSha(manifest["checkpoint_sha256"], "checkpoint hash");
  const auto gate_sha = RequireSha(manifest["ten_gate_manifest_sha256"],
                                   "ten-gate manifest hash");
  if (checkpoint_sha != checkpoint_record.sha256 || gate_sha != gates.sha256) {
    Invalid("input manifest cross-hash changed");
  }

  const auto norm_bytes =
      ReadSmall(root / "independent-norm-reference.json", "norm reference");
  const auto norm_document = ParseCanonical(norm_bytes, "norm reference");
  RequireKeys(norm_document,
              {"checkpoint_sha256", "method", "norm2", "schema",
               "tolerance"},
              "norm reference");
  if (norm_document != manifest["independent_norm"] ||
      norm_document["schema"] != kNormSchema ||
      norm_document["method"] != "local-artensor-independent" ||
      RequireSha(norm_document["checkpoint_sha256"],
                 "norm checkpoint hash") != checkpoint_sha) {
    Invalid("independent norm authority changed");
  }
  const auto reference_norm =
      RequireDecimal(norm_document["norm2"], "reference norm", false);
  const auto tolerance =
      RequireDecimal(norm_document["tolerance"], "norm tolerance", true);

  const auto gate_bytes =
      ReadSmall(root / "ten-gate-manifest.json", "ten-gate manifest");
  const auto gate_document =
      ParseCanonical(gate_bytes, "ten-gate manifest");
  RequireKeys(gate_document,
              {"checkpoint_sha256", "circuit_sha256", "schema",
               "selection"},
              "ten-gate manifest");
  if (gate_document["schema"] != kGateSchema ||
      RequireSha(gate_document["checkpoint_sha256"],
                 "ten-gate checkpoint hash") != checkpoint_sha ||
      RequireSha(gate_document["circuit_sha256"],
                 "ten-gate circuit hash") != circuit.sha256) {
    Invalid("ten-gate manifest binding changed");
  }
  VerifySelection(gate_document["selection"]);

  return {root,
          checkpoint_path,
          root / "circuit_ir_v2.json",
          root / "ten-gate-manifest.json",
          root / "independent-norm-reference.json",
          checkpoint_sha,
          circuit.sha256,
          gate_sha,
          reference_norm.first,
          tolerance.first,
          reference_norm.second,
          tolerance.second};
}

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
