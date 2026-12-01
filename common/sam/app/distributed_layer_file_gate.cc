#include "app/distributed_layer_file_gate.h"

#include "contracts/strict_json.h"
#include "local/local_errors.h"

#include "json.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <thread>
#include <utility>

namespace sam::app {
namespace {

namespace fs = std::filesystem;
using nlohmann::ordered_json;

constexpr std::uint64_t kFnvOffset = UINT64_C(1469598103934665603);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void HashByte(std::uint64_t *hash, const std::uint8_t value) noexcept {
  *hash ^= value;
  *hash *= kFnvPrime;
}

void HashWord(std::uint64_t *hash, const std::uint64_t value) noexcept {
  for (unsigned shift = 0; shift != 64; shift += 8) {
    HashByte(hash, static_cast<std::uint8_t>((value >> shift) & 0xffU));
  }
}

void HashString(std::uint64_t *hash, const std::string &value) noexcept {
  HashWord(hash, value.size());
  for (const unsigned char byte : value) HashByte(hash, byte);
}

std::string Padded(const std::size_t value) {
  std::ostringstream output;
  output << std::setw(8) << std::setfill('0') << value;
  return output.str();
}

fs::path ReadyDirectory(const fs::path &root, const std::size_t layer) {
  return root / "ready" / ("layer-" + Padded(layer));
}

fs::path ContinuePath(const fs::path &root, const std::size_t layer) {
  return root / "control" /
         ("layer-" + Padded(layer) + ".continue.json");
}

std::string ReadText(const fs::path &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input.good()) {
    throw sam::local::LocalInputError("layer gate token cannot be opened");
  }
  std::string bytes{std::istreambuf_iterator<char>(input),
                    std::istreambuf_iterator<char>()};
  if (input.bad() || bytes.empty()) {
    throw sam::local::LocalInputError("layer gate token cannot be read");
  }
  return bytes;
}

void WriteAtomic(const fs::path &target, const std::string &bytes,
                 const std::size_t rank) {
  const fs::path temporary =
      target.string() + ".rank-" + Padded(rank) + ".tmp";
  if (fs::exists(target) || fs::exists(temporary)) {
    throw sam::local::LocalInputError("layer gate ready record exists");
  }
  {
    std::ofstream output(temporary,
                         std::ios::binary | std::ios::out | std::ios::trunc);
    if (!output.good()) {
      throw sam::local::LocalInputError(
          "layer gate ready temporary cannot be opened");
    }
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    output.flush();
    if (!output.good()) {
      throw sam::local::LocalInputError(
          "layer gate ready temporary cannot be written");
    }
  }
  try {
    fs::rename(temporary, target);
  } catch (...) {
    std::error_code ignored;
    fs::remove(temporary, ignored);
    throw;
  }
}

bool IsLayerObservation(
    const sam::distributed::DistributedRunObservation &observation) noexcept {
  return observation.phase ==
             sam::distributed::DistributedRunObservationPhase::
                 kLayerPublished &&
         observation.completed_layer_count != 0 &&
         observation.state_generation != 0 &&
         observation.layer_plan_fingerprint != 0 &&
         observation.runtime_fingerprint != 0 &&
         observation.local_total_before_gate_nanoseconds >=
             observation.layer_compute_nanoseconds &&
         observation.local_total_before_gate_nanoseconds >=
             observation.checkpoint_publish_nanoseconds;
}

}  // namespace

DistributedLayerFileGate::DistributedLayerFileGate(
    DistributedLayerFileGateOptions options)
    : options_(std::move(options)), configuration_fingerprint_(kFnvOffset) {
  if (options_.root.empty() || !options_.root.is_absolute() ||
      !fs::is_directory(options_.root) ||
      !fs::is_directory(options_.root / "ready") ||
      !fs::is_directory(options_.root / "control") ||
      options_.logical_size == 0 ||
      options_.logical_rank >= options_.logical_size ||
      options_.run_identity == 0) {
    throw sam::local::LocalInputError("layer file gate options are invalid");
  }
  options_.root = fs::weakly_canonical(options_.root);
  HashString(&configuration_fingerprint_,
             "sam.stage6.layer-file-gate.configuration.v1");
  HashString(&configuration_fingerprint_, options_.root.generic_string());
  HashWord(&configuration_fingerprint_, options_.logical_size);
  HashWord(&configuration_fingerprint_, options_.run_identity);
}

std::uint64_t DistributedLayerFileGate::configuration_fingerprint()
    const noexcept {
  return configuration_fingerprint_;
}

bool DistributedLayerFileGate::PublishReady(
    const sam::distributed::DistributedRunObservation &observation) noexcept {
  try {
    if (!IsLayerObservation(observation)) return false;
    const auto directory =
        ReadyDirectory(options_.root, observation.completed_layer_count);
    fs::create_directories(directory);
    const auto target =
        directory / ("rank-" + Padded(options_.logical_rank) + ".json");
    const ordered_json document{
        {"schema", "sam.stage6.layer_gate.ready.v1"},
        {"run_identity", options_.run_identity},
        {"logical_rank", options_.logical_rank},
        {"logical_size", options_.logical_size},
        {"completed_layer_count", observation.completed_layer_count},
        {"state_generation", observation.state_generation},
        {"layer_plan_fingerprint", observation.layer_plan_fingerprint},
        {"runtime_fingerprint", observation.runtime_fingerprint},
        {"layer_compute_nanoseconds",
         observation.layer_compute_nanoseconds},
        {"checkpoint_publish_nanoseconds",
         observation.checkpoint_publish_nanoseconds},
        {"local_total_before_gate_nanoseconds",
         observation.local_total_before_gate_nanoseconds},
        {"ledger_resident_bytes", observation.ledger_resident_bytes},
        {"ledger_workspace_bytes", observation.ledger_workspace_bytes}};
    WriteAtomic(target, document.dump(), options_.logical_rank);
    return true;
  } catch (...) {
    return false;
  }
}

bool DistributedLayerFileGate::WaitForRelease(
    const sam::distributed::DistributedRunObservation &observation) noexcept {
  try {
    if (!IsLayerObservation(observation)) return false;
    const auto abort = options_.root / "control" / "abort.json";
    const auto release =
        ContinuePath(options_.root, observation.completed_layer_count);
    for (;;) {
      if (fs::exists(abort)) return false;
      if (fs::exists(release)) {
        const auto token = sam::ParseStrictJson(ReadText(release));
        if (!token.is_object() || token.size() != 3 ||
            token.at("schema") != "sam.stage6.layer_gate.continue.v1" ||
            token.at("run_identity") != options_.run_identity ||
            token.at("completed_layer_count") !=
                observation.completed_layer_count) {
          return false;
        }
        return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  } catch (...) {
    return false;
  }
}

}  // namespace sam::app
