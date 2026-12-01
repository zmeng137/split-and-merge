#include <cstdio>
#include "benchmark/profiled_external_call.h"
#include "app/sam_stage6_product_service.h"
#include "app/sam_distributed_execution_extension.h"

#include "contracts/strict_json.h"
#include "contracts/sha256.h"
#include "distributed/distributed_circuit_runner.h"
#include "distributed/factor_completed_run_checkpoint.h"
#include "experiment/circuit_ir_v2_adapter.h"
#include "experiment/circuit_materializer.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace sam::app {
namespace {

namespace fs = std::filesystem;
using nlohmann::ordered_json;

constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void RequireMpi(const int status, const char *message) {
  if (status != MPI_SUCCESS) throw std::runtime_error(message);
}

std::uint64_t ProcessId() noexcept {
#if defined(_WIN32)
  return static_cast<std::uint64_t>(::_getpid());
#else
  return static_cast<std::uint64_t>(::getpid());
#endif
}

void HashByte(std::uint64_t *hash, const unsigned char byte) noexcept {
  *hash = (*hash ^ byte) * kFnvPrime;
}

void HashString(std::uint64_t *hash, const std::string &value) noexcept {
  for (const unsigned char byte : value) HashByte(hash, byte);
  HashByte(hash, 0xffU);
}

void HashWord(std::uint64_t *hash, const std::uint64_t value) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    HashByte(hash,
             static_cast<unsigned char>((value >> shift) & UINT64_C(0xff)));
  }
}

bool ManifestPerformanceProfileEnabled(const ordered_json &manifest) {
  if (!manifest.contains("performance_profile")) return false;
  const auto &request = manifest.at("performance_profile");
  if (!request.is_object() || request.size() != 2 ||
      !request.contains("schema") || !request.at("schema").is_string() ||
      request.at("schema").get<std::string>() !=
          "sam.performance_profile.request.v1" ||
      !request.contains("enabled") ||
      !request.at("enabled").is_boolean()) {
    throw std::invalid_argument(
        "Stage 6 performance profile request is invalid");
  }
  return request.at("enabled").get<bool>();
}

std::uint64_t RequestFingerprint(const SamStage6ProductRequest &request,
                                 const SamDistributedProductMode mode) {
  const bool interval =
      request.mps_output == distributed::MpsOutputPolicy::kInterval;
  if ((request.mps_output != distributed::MpsOutputPolicy::kFull &&
       request.mps_output != distributed::MpsOutputPolicy::kLatest &&
       request.mps_output != distributed::MpsOutputPolicy::kFinal && !interval) ||
      (interval != (request.mps_every_layers > 0)) ||
      (request.gate != nullptr &&
       request.mps_output != distributed::MpsOutputPolicy::kFull)) {
    throw std::invalid_argument("invalid Stage 6 intermediate MPS output policy");
  }
  if (ManifestPerformanceProfileEnabled(request.run_manifest) !=
      request.performance_profile_enabled) {
    throw std::invalid_argument(
        "Stage 6 performance profile request disagrees with run manifest");
  }
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, ToCanonicalJson(request.circuit, true).dump());
  HashString(&hash, request.partition_document.dump());
  HashWord(&hash, request.dynamic_partition_schedule.has_value());
  if (request.dynamic_partition_schedule.has_value()) {
    HashString(&hash, distributed::ToCanonicalJson(
                          *request.dynamic_partition_schedule, true)
                          .dump());
  }
  HashString(&hash, request.checkpoint_root.lexically_normal().generic_string());
  HashWord(&hash, request.memory_bytes_per_rank.has_value());
  HashWord(&hash, request.memory_bytes_per_rank.value_or(0));
  HashWord(&hash, request.scheduler_allocation_limit_bytes.has_value());
  HashWord(&hash, request.scheduler_allocation_limit_bytes.value_or(0));
  HashString(&hash, request.retention.kind);
  HashWord(&hash, request.retention.truncation_tolerance.has_value());
  if (request.retention.truncation_tolerance.has_value()) {
    static_assert(sizeof(double) == sizeof(std::uint64_t));
    std::uint64_t tolerance_bits = 0;
    std::memcpy(&tolerance_bits,
                &*request.retention.truncation_tolerance,
                sizeof(tolerance_bits));
    HashWord(&hash, tolerance_bits);
  }
  HashWord(&hash, request.retention.maximum_bond_dimension.has_value());
  if (request.retention.maximum_bond_dimension.has_value()) {
    HashWord(&hash, *request.retention.maximum_bond_dimension);
  }
  HashWord(&hash, request.norm_every_layers.has_value());
  if (request.norm_every_layers.has_value()) {
    HashWord(&hash, *request.norm_every_layers);
  }
  HashWord(&hash, request.platform_validation.has_value());
  if (request.platform_validation.has_value()) {
    HashString(&hash,
               request.platform_validation->lexically_normal().generic_string());
  }
  HashString(&hash, request.source_manifest.dump());
  HashString(&hash, request.run_manifest.dump());
  HashString(&hash, request.result_directory.lexically_normal().generic_string());
  HashString(&hash,
             request.shared_work_parent.lexically_normal().generic_string());
  HashWord(&hash, request.performance_profile_enabled ? 1 : 0);
  HashWord(&hash, request.gate != nullptr ? 1 : 0);
  if (request.gate != nullptr) {
    HashWord(&hash, request.gate->configuration_fingerprint());
  }
  HashWord(&hash, request.thread_runtime_preflight.has_value() ? 1 : 0);
  if (request.thread_runtime_preflight.has_value()) {
    const auto &paths = *request.thread_runtime_preflight;
    const auto hash_optional_path = [&](const auto &path) {
      HashWord(&hash, path.has_value() ? 1 : 0);
      if (path.has_value()) {
        HashString(&hash, path->lexically_normal().generic_string());
      }
    };
    HashString(&hash, paths.platform_context_path.lexically_normal()
                          .generic_string());
    HashString(&hash,
               paths.launch_plan_path.lexically_normal().generic_string());
    hash_optional_path(paths.environment_profile_path);
    hash_optional_path(paths.thread_context_path);
    hash_optional_path(paths.catalog_path);
  }
  HashWord(&hash, mode == SamDistributedProductMode::kGenericMpi ? 1 : 0);
  // Preserve every legacy full-mode fingerprint byte.
  if (request.mps_output != distributed::MpsOutputPolicy::kFull) {
    HashString(&hash, request.mps_output == distributed::MpsOutputPolicy::kLatest
        ? "mps_output:latest" : interval ? "mps_output:interval" : "mps_output:final");
    HashWord(&hash, request.mps_every_layers);
  }
  return hash;
}

void AgreeWord(const std::uint64_t local, MPI_Comm world,
               const char *message) {
  std::uint64_t minimum = 0;
  std::uint64_t maximum = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kStage6ProductService,
        [&]() noexcept { return MPI_Allreduce(&local, &minimum, 1, MPI_UINT64_T, MPI_MIN, world); }),
             "Stage 6 product minimum agreement failed");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kStage6ProductService,
        [&]() noexcept { return MPI_Allreduce(&local, &maximum, 1, MPI_UINT64_T, MPI_MAX, world); }),
             "Stage 6 product maximum agreement failed");
  if (minimum != maximum) throw std::invalid_argument(message);
}

bool AgreeLocalSuccess(const bool local_success, MPI_Comm world,
                       const char *context) {
  const int local = local_success ? 1 : 0;
  int global = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kStage6ProductService,
        [&]() noexcept { return MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, world); }),
             context);
  return global == 1;
}

void RemoveOwnedPublishedBundle(const fs::path &path, const int rank,
                                MPI_Comm world) {
  int removed = 1;
  if (rank == 0) {
    std::error_code error;
    fs::remove_all(path, error);
    const bool still_exists = fs::exists(path, error);
    if (error || still_exists) removed = 0;
  }
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBcast,
        sam::benchmark::ProfileSourceSite::kStage6ProductService,
        [&]() noexcept { return MPI_Bcast(&removed, 1, MPI_INT, 0, world); }),
             "Stage 6 failed-bundle cleanup broadcast failed");
  if (removed != 1) {
    throw std::runtime_error("Stage 6 failed bundle could not be removed");
  }
}

void BroadcastString(std::string *value, const int root, MPI_Comm world) {
  int rank = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommRank,
        sam::benchmark::ProfileSourceSite::kStage6ProductService,
        [&]() noexcept { return MPI_Comm_rank(world, &rank); }),
             "Stage 6 work path rank query failed");
  std::uint64_t size = rank == root ? value->size() : 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBcast,
        sam::benchmark::ProfileSourceSite::kStage6ProductService,
        [&]() noexcept { return MPI_Bcast(&size, 1, MPI_UINT64_T, root, world); }),
             "Stage 6 work path size broadcast failed");
  if (size > std::numeric_limits<std::size_t>::max()) {
    throw std::runtime_error("Stage 6 work path size is not representable");
  }
  bool allocation_succeeded = true;
  if (rank != root) {
    try {
      value->resize(static_cast<std::size_t>(size));
    } catch (...) {
      allocation_succeeded = false;
    }
  }
  if (!AgreeLocalSuccess(allocation_succeeded, world,
                         "Stage 6 work path allocation agreement failed")) {
    throw std::runtime_error("Stage 6 work path allocation failed");
  }
  std::size_t offset = 0;
  while (offset < value->size()) {
    const int count = static_cast<int>(std::min<std::size_t>(
        value->size() - offset,
        static_cast<std::size_t>(std::numeric_limits<int>::max())));
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBcast,
        sam::benchmark::ProfileSourceSite::kStage6ProductService,
        [&]() noexcept { return MPI_Bcast(value->data() + offset, count, MPI_CHAR, root, world); }),
               "Stage 6 work path broadcast failed");
    offset += static_cast<std::size_t>(count);
  }
}

class SharedWorkDirectory final {
 public:
  SharedWorkDirectory(const fs::path &parent, const int rank, MPI_Comm world)
      : rank_(rank) {
    bool parent_succeeded = true;
    try {
      parent_ = parent;
    } catch (...) {
      parent_succeeded = false;
    }
    if (!AgreeLocalSuccess(parent_succeeded, world,
                           "Stage 6 work parent agreement failed")) {
      throw std::runtime_error("Stage 6 work parent construction failed");
    }
    try {
      int created = 1;
      std::string path_text;
      if (rank_ == 0) {
        try {
          if (!fs::is_directory(parent_)) {
            throw std::invalid_argument(
                "Stage 6 shared work parent must exist");
          }
          path_ = parent_ /
                  (".sam-stage6-product-" + std::to_string(ProcessId()));
#if defined(SAM_STAGE6_PRODUCT_TEST_HOOKS) && \
    SAM_STAGE6_PRODUCT_TEST_HOOKS == 1
          const char *precreate_collision =
              std::getenv("SAM_STAGE6_TEST_PRECREATE_WORK_COLLISION");
          if (precreate_collision != nullptr &&
              std::string(precreate_collision) == "1") {
            if (!fs::create_directory(path_)) {
              throw std::runtime_error(
                  "cannot precreate Stage 6 work collision fixture");
            }
            std::ofstream marker(path_ / "PREEXISTING_MARKER",
                                 std::ios::binary | std::ios::trunc);
            marker << "must-survive\n";
            if (!marker) {
              throw std::runtime_error(
                  "cannot write Stage 6 work collision marker");
            }
          }
#endif
          if (!fs::create_directory(path_)) {
            throw std::runtime_error(
                "cannot create unique Stage 6 shared work directory");
          }
          owns_path_ = true;
          path_text = path_.lexically_normal().generic_string();
        } catch (const std::exception &) {
          created = 0;
        }
      }
      RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBcast,
        sam::benchmark::ProfileSourceSite::kStage6ProductService,
        [&]() noexcept { return MPI_Bcast(&created, 1, MPI_INT, 0, world); }),
                 "Stage 6 work creation broadcast failed");
      if (created != 1) {
        throw std::runtime_error("Stage 6 shared work creation failed");
      }
      BroadcastString(&path_text, 0, world);
      bool path_succeeded = true;
      try {
#if defined(SAM_STAGE6_PRODUCT_TEST_HOOKS) && \
    SAM_STAGE6_PRODUCT_TEST_HOOKS == 1
        const char *fail_work =
            std::getenv("SAM_STAGE6_TEST_FAIL_RANK1_WORK_CONSTRUCTION");
        if (rank_ == 1 && fail_work != nullptr &&
            std::string(fail_work) == "1") {
          throw std::runtime_error(
              "injected rank-1 Stage 6 work construction failure");
        }
#endif
        if (rank_ != 0) path_ = fs::path(path_text);
      } catch (...) {
        path_succeeded = false;
      }
      if (!AgreeLocalSuccess(path_succeeded, world,
                             "Stage 6 work path agreement failed")) {
        throw std::runtime_error("Stage 6 work path construction failed");
      }
    } catch (...) {
      RemoveOwnedPathNoThrow();
      throw;
    }
  }

  ~SharedWorkDirectory() { RemoveOwnedPathNoThrow(); }

  const fs::path &path() const noexcept { return path_; }

 private:
  void RemoveOwnedPathNoThrow() noexcept {
    if (rank_ != 0 || !owns_path_) return;
    try {
      if (path_.parent_path().lexically_normal() !=
              parent_.lexically_normal() ||
          path_.filename().string().find(".sam-stage6-product-") != 0) {
        return;
      }
      std::error_code error;
      fs::remove_all(path_, error);
      owns_path_ = false;
    } catch (...) {
      // Destructors must not terminate a rank during collective unwinding.
    }
  }
  fs::path parent_;
  fs::path path_;
  int rank_;
  bool owns_path_ = false;
};

void WriteJson(const fs::path &path, const ordered_json &document) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output) throw std::runtime_error("cannot create Stage 6 work file");
  output << document.dump() << '\n';
  if (!output) throw std::runtime_error("cannot write Stage 6 work file");
}

void WriteFailureDiagnosticsNoThrow(
    const SamStage6ProductRunArtifacts &artifacts,
    const fs::path &result_directory, const Stage6BundleErrorCode error_code,
    const std::string &message) noexcept {
  fs::path diagnostics_directory;
  bool owns_directory = false;
  try {
    diagnostics_directory = result_directory;
    diagnostics_directory += ".failure-diagnostics";
    if (!fs::create_directory(diagnostics_directory)) return;
    owns_directory = true;
#if defined(SAM_STAGE6_PRODUCT_TEST_HOOKS) && \
    SAM_STAGE6_PRODUCT_TEST_HOOKS == 1
    const char *fail_diagnostics =
        std::getenv("SAM_STAGE6_TEST_FAIL_FAILURE_DIAGNOSTICS_WRITE");
    if (fail_diagnostics != nullptr &&
        std::string(fail_diagnostics) == "1") {
      throw std::runtime_error(
          "injected Stage 6 failure diagnostics write failure");
    }
#endif
    WriteJson(diagnostics_directory / "timings.json", artifacts.timings);
    WriteJson(diagnostics_directory / "diagnostics.json",
              artifacts.diagnostics);
    if (artifacts.performance_profile.has_value()) {
      WriteJson(diagnostics_directory / "performance_profile.json",
                *artifacts.performance_profile);
      const auto &receipts = artifacts.performance_profile->at("details");
      if (receipts.size() != artifacts.performance_profile_details.size()) {
        throw std::runtime_error("failure profile detail set is incomplete");
      }
      for (std::size_t rank = 0; rank < receipts.size(); ++rank) {
        const auto &receipt = receipts.at(rank);
        const auto name = receipt.at("relative_path").get<std::string>();
        if (name != benchmark::PerformanceProfileDetailFilename(rank)) {
          throw std::runtime_error("failure profile detail path is invalid");
        }
        const auto destination = diagnostics_directory / name;
        fs::copy_file(artifacts.performance_profile_details.at(rank), destination);
        if (fs::file_size(destination) != receipt.at("bytes").get<std::uint64_t>() ||
            Sha256Hex(ComputeFileSha256(destination)) != receipt.at("sha256")) {
          throw std::runtime_error("failure profile detail copy changed");
        }
      }
    }
    WriteJson(diagnostics_directory / "failure.json",
              {{"schema", "sam.stage6.failure_diagnostics.v1"},
               {"formal_result_published", false},
               {"stage7_eligible", false},
               {"error_code", Stage6BundleErrorCodeName(error_code)},
               {"message", message}});
    owns_directory = false;
  } catch (...) {
    if (owns_directory) {
      std::error_code ignored;
      fs::remove_all(diagnostics_directory, ignored);
    }
    // Diagnostic preservation is best effort and must not mask publication.
  }
}

Stage6BundleErrorCode Stage6BundleErrorCodeFromWire(const int value) noexcept {
  switch (static_cast<Stage6BundleErrorCode>(value)) {
    case Stage6BundleErrorCode::kInvalidInput:
      return Stage6BundleErrorCode::kInvalidInput;
    case Stage6BundleErrorCode::kDestinationExists:
      return Stage6BundleErrorCode::kDestinationExists;
    case Stage6BundleErrorCode::kIoFailure:
      return Stage6BundleErrorCode::kIoFailure;
    case Stage6BundleErrorCode::kHashMismatch:
      return Stage6BundleErrorCode::kHashMismatch;
    case Stage6BundleErrorCode::kInvalidBundle:
      return Stage6BundleErrorCode::kInvalidBundle;
  }
  return Stage6BundleErrorCode::kIoFailure;
}

std::vector<fs::path> WriteRunnerReceipts(
    const SamStage6ProductRunArtifacts &artifacts, const fs::path &root) {
  std::vector<std::pair<std::string, const ordered_json *>> documents{
      {"checkpoint_receipts.json", &artifacts.checkpoint_receipts},
      {"truncation_journal.json", &artifacts.truncation_journal},
      {"norm_evidence.json", &artifacts.norm_evidence},
      {"final_normalization.json", &artifacts.final_normalization},
      {"timings.json", &artifacts.timings},
      {"diagnostics.json", &artifacts.diagnostics}};
  // Factor diagnostics are generated by Stage6 from the actual publication and
  // verified completion journal. Do not write placeholder dense evidence files.
  if (artifacts.factor_artifact) documents.erase(documents.begin(), documents.begin()+4);
  if (artifacts.performance_profile.has_value()) {
    const auto bytes = artifacts.performance_profile->dump();
    if (!artifacts.performance_profile_sha256.has_value() ||
        Sha256Hex(ComputeSha256(reinterpret_cast<const std::uint8_t *>(
            bytes.data()), bytes.size())) != *artifacts.performance_profile_sha256) {
      throw std::invalid_argument("Stage 6 profile document digest changed");
    }
    documents.emplace_back("performance_profile.json",
                           &*artifacts.performance_profile);
  }
  std::vector<fs::path> paths;
  paths.reserve(documents.size());
  for (const auto &[name, document] : documents) {
#if defined(SAM_STAGE6_PRODUCT_TEST_HOOKS) && \
    SAM_STAGE6_PRODUCT_TEST_HOOKS == 1
    const char *fail_profile =
        std::getenv("SAM_STAGE6_TEST_FAIL_PROFILE_WRITE");
    if (name == "performance_profile.json" && fail_profile != nullptr &&
        std::string(fail_profile) == "1") {
      throw std::runtime_error(
          "injected Stage 6 performance profile write failure");
    }
#endif
    const fs::path path = root / name;
    WriteJson(path, *document);
    paths.push_back(path);
  }
  return paths;
}

SamDistributedCliCommand BuildCommand(
    const SamStage6ProductRequest &request, const fs::path &circuit_path,
    const fs::path &partition_path) {
  SamDistributedCliCommand command;
  command.kind = SamDistributedCliCommandKind::kRun;
  command.mps_output = request.mps_output;
  command.mps_every_layers = request.mps_every_layers;
  command.circuit_path = circuit_path.string();
  command.partition_path = partition_path.string();
  command.checkpoint_root = request.checkpoint_root.string();
  command.memory_bytes_per_rank = request.memory_bytes_per_rank;
  command.scheduler_allocation_limit_bytes =
      request.scheduler_allocation_limit_bytes;
  command.retention_kind = request.retention.kind;
  command.truncation_tolerance = request.retention.truncation_tolerance;
  command.maximum_bond_dimension =
      request.retention.maximum_bond_dimension;
  if (request.norm_every_layers.has_value()) {
    command.norm_every_layers = *request.norm_every_layers;
  }
  if (request.platform_validation.has_value()) {
    command.platform_validation_path =
        request.platform_validation->string();
  }
  command.performance_profile_enabled =
      request.performance_profile_enabled;
  return command;
}

ordered_json CompiledJson(
    const std::vector<distributed::CompiledLayerReceipt> &receipts) {
  ordered_json layers = ordered_json::array();
  for (const auto &receipt : receipts) {
    layers.push_back(distributed::CompiledLayerReceiptToJson(receipt));
  }
  return {{"schema", "sam.stage6.task10.compiled.v1"},
          {"layers", std::move(layers)}};
}

std::uint64_t ArtifactFingerprint(const SamStage6ProductRunOutcome &run) {
  if (run.artifacts.performance_profile.has_value() !=
          run.artifacts.performance_profile_sha256.has_value() ||
      (!run.artifacts.performance_profile.has_value() &&
       !run.artifacts.performance_profile_details.empty())) {
    throw std::invalid_argument("Stage 6 profile digest contract is incomplete");
  }
  if (run.artifacts.performance_profile_sha256.has_value()) {
    static_cast<void>(ParseSha256Hex(*run.artifacts.performance_profile_sha256));
  }
  ordered_json document{
      {"exit_code", run.command_outcome.exit_code},
      {"compiled", CompiledJson(run.artifacts.compiled_execution)},
      {"checkpoint_receipts", run.artifacts.checkpoint_receipts},
      {"truncation_journal", run.artifacts.truncation_journal},
      {"norm_evidence", run.artifacts.norm_evidence},
      {"final_normalization", run.artifacts.final_normalization},
      {"timings", run.artifacts.timings},
      {"diagnostics", run.artifacts.diagnostics},
      {"run_manifest", run.artifacts.run_manifest_fragment},
      {"performance_profile",
       run.artifacts.performance_profile_sha256.has_value()
           ? ordered_json(*run.artifacts.performance_profile_sha256)
           : ordered_json(nullptr)},
      {"completed_with_warnings", run.artifacts.completed_with_warnings}};
  if (run.artifacts.factor_artifact) {
    const auto& owned = *run.artifacts.factor_artifact;
    const auto& input = owned.input;
    if (!owned.publication || &input.publication.get() != owned.publication.get())
      throw std::invalid_argument("factor artifact lost its private publication owner");
    const auto& receipt = *owned.publication;
    const auto& checkpoint = receipt.checkpoint();
    ordered_json retention = { {"kind", input.retention.index()} };
    std::visit([&](const auto& policy) {
      using T = std::decay_t<decltype(policy)>;
      if constexpr (!std::is_same_v<T, distributed::runner::FullRankRetention>)
        retention["trunc_tol"] = policy.trunc_tol;
      if constexpr (std::is_same_v<T, distributed::runner::ToleranceWithCapRetention>)
        { retention["chi_max"] = policy.chi_max; if(policy.fixed_rank)retention["fixed_rank"]=true; }
    }, input.retention);
    const auto norm = distributed::runner::CanonicalizeNormSchedule(
        input.norm_schedule, run.artifacts.compiled_execution.size());
    ordered_json norm_policy = { {"kind", norm.index()} };
    std::visit([&](const auto& policy) {
      using T = std::decay_t<decltype(policy)>;
      if constexpr (std::is_same_v<T, distributed::runner::SelectedLayers>)
        norm_policy["layers"] = policy.layer_ordinals;
      if constexpr (std::is_same_v<T, distributed::runner::EveryKLayers>)
        norm_policy["k"] = policy.k;
    }, norm);
    document["factor_artifact"] = {
        {"representation", "factor-mps-v1"},
        {"checkpoint_path", run.artifacts.final_checkpoint.string()},
        {"journal_path", input.completion_journal.string()},
        {"state_fingerprint", checkpoint.source_fingerprint()},
        {"generation", checkpoint.generation()},
        {"scientific_configuration", checkpoint.scientific_configuration_fingerprint()},
        {"run_configuration", receipt.run_configuration_fingerprint()},
        {"checkpoint_request", checkpoint.request_identity()},
        {"journal_request", receipt.journal_request_identity()},
        {"checkpoint_bytes", checkpoint.total_bytes()},
        {"journal_bytes", receipt.journal_bytes()},
        {"index_sha256", Sha256Hex(checkpoint.index_digest())},
        {"payload_sha256", Sha256Hex(checkpoint.payload_digest())},
        {"journal_sha256", Sha256Hex(receipt.journal_digest())},
        {"retention", std::move(retention)}, {"norm_schedule", std::move(norm_policy)},
        {"verify_after_normalization", input.verify_after_normalization},
        {"local_gate_flush", input.local_gate_flush},
        {"maximum_index_bytes", input.maximum_index_bytes},
        {"maximum_journal_bytes", input.maximum_journal_bytes},
        {"io_tile_bytes", input.io_tile_bytes},
        {"dynamic_schedule", input.dynamic_schedule
            ? distributed::ToCanonicalJson(*input.dynamic_schedule, true)
            : ordered_json(nullptr)}};
  }
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, document.dump());
  return hash;
}

}  // namespace

SamStage6ProductResult RunAndPublishStage6Product(
    const SamStage6ProductRequest &request, MPI_Comm world,
    const SamDistributedProductMode mode,
    SamDistributedProductBackendBuilder &backend_builder) {
  sam::benchmark::ScopedPerformanceRegion stage6_profile(
      request.performance_profile, sam::benchmark::PerformanceRegion::kStage6);
  if (request.performance_profile_enabled !=
      (request.performance_profile != nullptr)) {
    throw std::invalid_argument(
        "Stage 6 performance profile request and recorder disagree");
  }
  int rank = 0;
  int size = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommRank,
        sam::benchmark::ProfileSourceSite::kStage6ProductService,
        [&]() noexcept { return MPI_Comm_rank(world, &rank); }), "Stage 6 product rank query failed");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSize,
        sam::benchmark::ProfileSourceSite::kStage6ProductService,
        [&]() noexcept { return MPI_Comm_size(world, &size); }), "Stage 6 product size query failed");
  if (size <= 0) throw std::runtime_error("Stage 6 product MPI world is empty");
  std::optional<std::uint64_t> request_fingerprint;
  try {
    request_fingerprint = RequestFingerprint(request, mode);
  } catch (const std::exception &) {
  }
  if (!AgreeLocalSuccess(request_fingerprint.has_value(), world,
                         "Stage 6 request fingerprint preflight failed")) {
    throw std::invalid_argument(
        "Stage 6 request fingerprint preflight failed on one or more ranks");
  }
  AgreeWord(*request_fingerprint, world,
            "Stage 6 product request differs across ranks");

  std::optional<CircuitIR> direct;
  std::optional<ResolvedCircuit> resolved;
  std::optional<CircuitIrV2Adaptation> adapted;
  bool local_preflight = true;
  try {
    if ((request.memory_bytes_per_rank.has_value() &&
         *request.memory_bytes_per_rank == 0) ||
        (request.scheduler_allocation_limit_bytes.has_value() &&
         *request.scheduler_allocation_limit_bytes == 0) ||
        !fs::is_directory(request.checkpoint_root) ||
        !fs::is_directory(request.shared_work_parent) ||
        fs::exists(request.result_directory)) {
      throw std::invalid_argument("Stage 6 product paths or budget are invalid");
    }
    const bool dynamic_retention_supported =
        request.retention.kind == "tolerance-only" ||
        request.retention.kind == "tolerance-with-cap" || request.retention.kind == "bond-dimension";
    if (request.dynamic_partition_schedule.has_value() &&
        !dynamic_retention_supported) {
      throw std::invalid_argument(
          "dynamic Stage 6 requires tolerance retention");
    }
    if (mode == SamDistributedProductMode::kLocalOneRank && size != 1) {
      throw std::invalid_argument("local Stage 6 product requires N=1");
    }
    if (mode == SamDistributedProductMode::kGenericMpi &&
        !request.platform_validation.has_value()) {
      throw std::invalid_argument(
          "generic Stage 6 product requires platform validation");
    }
    if (request.thread_runtime_preflight.has_value() &&
        mode != SamDistributedProductMode::kGenericMpi) {
      throw std::invalid_argument(
          "thread runtime preflight requires generic MPI mode");
    }
#if defined(SAM_STAGE6_PRODUCT_TEST_HOOKS) && \
    SAM_STAGE6_PRODUCT_TEST_HOOKS == 1
    const char *fail_preflight =
        std::getenv("SAM_STAGE6_TEST_FAIL_RANK1_PREFLIGHT");
    if (rank == 1 && fail_preflight != nullptr &&
        std::string(fail_preflight) == "1") {
      throw std::runtime_error("injected rank-1 Stage 6 preflight failure");
    }
#endif
    direct.emplace(ValidateCircuitIRObject(request.circuit));
    resolved.emplace(MaterializeDirectCircuitIrV2(*direct));
    adapted.emplace(AdaptResolvedCircuitToV2(*resolved));
  } catch (const std::exception &error) {
    std::fprintf(stderr, "Stage 6 local preflight rank=%d: %s\n", rank, error.what());
    local_preflight = false;
  }
  if (!AgreeLocalSuccess(local_preflight, world,
                         "Stage 6 local preflight agreement failed")) {
    throw std::invalid_argument(
        "Stage 6 local preflight failed on one or more ranks");
  }
  SharedWorkDirectory work(request.shared_work_parent, rank, world);
  std::optional<fs::path> circuit_path;
  std::optional<fs::path> partition_path;
  bool work_paths_succeeded = true;
  try {
    circuit_path.emplace(work.path() / "circuit-ir-v2.json");
    partition_path.emplace(work.path() / "partition.json");
#if defined(SAM_STAGE6_PRODUCT_TEST_HOOKS) && \
    SAM_STAGE6_PRODUCT_TEST_HOOKS == 1
    const char *fail_paths =
        std::getenv("SAM_STAGE6_TEST_FAIL_RANK1_PATH_SETUP");
    if (rank == 1 && fail_paths != nullptr &&
        std::string(fail_paths) == "1") {
      throw std::runtime_error("injected rank-1 Stage 6 path setup failure");
    }
#endif
  } catch (...) {
    work_paths_succeeded = false;
  }
  if (!AgreeLocalSuccess(work_paths_succeeded, world,
                         "Stage 6 work path setup agreement failed")) {
    throw std::runtime_error("Stage 6 work path setup failed");
  }
  int inputs_written = 1;
  if (rank == 0) {
    try {
      WriteJson(*circuit_path, ToCanonicalJson(adapted->circuit_ir, true));
      WriteJson(*partition_path, request.partition_document);
    } catch (const std::exception &) {
      inputs_written = 0;
    }
  }
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBcast,
        sam::benchmark::ProfileSourceSite::kStage6ProductService,
        [&]() noexcept { return MPI_Bcast(&inputs_written, 1, MPI_INT, 0, world); }),
             "Stage 6 input publication broadcast failed");
  if (inputs_written != 1) {
    throw std::runtime_error("Stage 6 shared inputs could not be written");
  }
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBarrier,
        sam::benchmark::ProfileSourceSite::kStage6ProductService,
        [&]() noexcept { return MPI_Barrier(world); }), "Stage 6 shared input barrier failed");

  std::optional<SamDistributedCliCommand> command;
  std::optional<SamDistributedProductRuntime> runtime;
  std::uint64_t command_fingerprint = 0;
  bool command_setup_succeeded = true;
  try {
    command.emplace(BuildCommand(request, *circuit_path, *partition_path));
    if (request.execution_extension != nullptr) {
      request.execution_extension->ConfigureCommand(&*command);
    }
    SamDistributedProductRuntimeOptions runtime_options;
    runtime_options.world = world;
    runtime_options.mode = mode;
    runtime_options.backend_builder = &backend_builder;
    runtime_options.gate = request.gate;
    runtime_options.thread_runtime_preflight =
        request.thread_runtime_preflight;
    runtime_options.performance_profile = request.performance_profile;
    runtime_options.execution_extension = request.execution_extension;
    runtime_options.final_state_consumer = request.final_state_consumer;
    runtime_options.checkpoint_strict_readback = request.checkpoint_strict_readback;
#if defined(SAM_LAYER12_LOCAL_EXECUTOR_DIAGNOSTICS) && \
    SAM_LAYER12_LOCAL_EXECUTOR_DIAGNOSTICS == 1
    runtime_options.observer = request.observer;
    runtime_options.within_block_hooks = request.within_block_hooks;
#endif
    runtime.emplace(std::move(runtime_options));
    command_fingerprint = SamDistributedCliCommandFingerprint(*command);
#if defined(SAM_STAGE6_PRODUCT_TEST_HOOKS) && \
    SAM_STAGE6_PRODUCT_TEST_HOOKS == 1
    const char *fail_command =
        std::getenv("SAM_STAGE6_TEST_FAIL_RANK1_COMMAND_SETUP");
    if (rank == 1 && fail_command != nullptr &&
        std::string(fail_command) == "1") {
      throw std::runtime_error(
          "injected rank-1 Stage 6 command setup failure");
    }
#endif
  } catch (...) {
    command_setup_succeeded = false;
  }
  if (!AgreeLocalSuccess(command_setup_succeeded, world,
                         "Stage 6 command setup agreement failed")) {
    throw std::runtime_error("Stage 6 command setup failed");
  }
  runtime->AgreeCommand(command_fingerprint);
  const SamStage6ProductRunOutcome run =
      runtime->ExecuteStage6Run(
          *command, *resolved, *adapted,
          request.dynamic_partition_schedule.has_value()
              ? &*request.dynamic_partition_schedule
              : nullptr);
  std::optional<std::uint64_t> artifact_fingerprint;
  bool artifact_setup_succeeded = true;
  try {
    artifact_fingerprint = ArtifactFingerprint(run);
#if defined(SAM_STAGE6_PRODUCT_TEST_HOOKS) && \
    SAM_STAGE6_PRODUCT_TEST_HOOKS == 1
    const char *fail_artifact =
        std::getenv("SAM_STAGE6_TEST_FAIL_RANK1_ARTIFACT_SETUP");
    if (rank == 1 && fail_artifact != nullptr &&
        std::string(fail_artifact) == "1") {
      throw std::runtime_error(
          "injected rank-1 Stage 6 artifact setup failure");
    }
#endif
  } catch (...) {
    artifact_setup_succeeded = false;
  }
  if (!AgreeLocalSuccess(artifact_setup_succeeded, world,
                         "Stage 6 artifact setup agreement failed")) {
    throw std::runtime_error("Stage 6 artifact setup failed");
  }
  AgreeWord(*artifact_fingerprint, world,
            "Stage 6 product artifacts differ across ranks");
  if (run.command_outcome.exit_code != 0) {
    throw std::runtime_error("Stage 6 product runner did not complete");
  }

  const Stage6RunStatus status =
      run.artifacts.completed_with_warnings
          ? Stage6RunStatus::kCompletedWithWarnings
          : Stage6RunStatus::kComplete;
  sam::benchmark::ScopedPerformanceRegion publication_profile(
      request.performance_profile,
      sam::benchmark::PerformanceRegion::kStage6Publication);
  std::optional<VerifiedStage6BundleReceipt> verified_bundle;
  Sha256Digest bundle_manifest_sha256{};
  int published = 1;
  Stage6BundleErrorCode publication_error_code =
      Stage6BundleErrorCode::kIoFailure;
  std::string publication_error_message;
  if (rank == 0) {
    bool receipts_completed = false;
    try {
      const auto receipt_paths =
          WriteRunnerReceipts(run.artifacts, work.path());
      receipts_completed = true;
#if defined(SAM_STAGE6_PRODUCT_TEST_HOOKS) && \
    SAM_STAGE6_PRODUCT_TEST_HOOKS == 1
      const char *fail_publication =
          std::getenv("SAM_STAGE6_TEST_FAIL_PUBLICATION_AFTER_RECEIPTS");
      if (fail_publication != nullptr &&
          std::string(fail_publication) == "1") {
        throw Stage6BundleError(
            Stage6BundleErrorCode::kIoFailure,
            "injected Stage 6 publication failure after runner receipts");
      }
#endif
      ordered_json source_manifest = request.source_manifest;
      ordered_json run_manifest = request.run_manifest;
      run_manifest["product_runtime"] =
          run.artifacts.run_manifest_fragment;
      verified_bundle.emplace(PublishStage6ResultBundleVerified(
          {*resolved,
           *adapted,
           run.artifacts.compiled_execution,
           std::move(source_manifest),
           std::move(run_manifest),
           run.artifacts.final_checkpoint,
           receipt_paths,
           status,
           run.artifacts.performance_profile_details,
           run.artifacts.factor_artifact
               ? std::optional<Stage6FactorArtifactInput>(run.artifacts.factor_artifact->input)
               : std::nullopt,
           run.artifacts.resolved_memory_bytes_per_rank,
           run.artifacts.native_checkpoint},
          request.result_directory));
    } catch (const Stage6BundleError &error) {
      published = 0;
      publication_error_code = error.code();
      publication_error_message = error.what();
    } catch (const std::exception &error) {
      published = 0;
      publication_error_code = Stage6BundleErrorCode::kIoFailure;
      publication_error_message = error.what();
    } catch (...) {
      published = 0;
      publication_error_code = Stage6BundleErrorCode::kIoFailure;
      publication_error_message = "unknown Stage 6 publication failure";
    }
    if (published != 1 && receipts_completed) {
      WriteFailureDiagnosticsNoThrow(
          run.artifacts, request.result_directory, publication_error_code,
          publication_error_message);
    }
  }
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBcast,
        sam::benchmark::ProfileSourceSite::kStage6ProductService,
        [&]() noexcept { return MPI_Bcast(&published, 1, MPI_INT, 0, world); }),
             "Stage 6 publication outcome broadcast failed");
  if (published != 1) {
    int error_code = static_cast<int>(publication_error_code);
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBcast,
        sam::benchmark::ProfileSourceSite::kStage6ProductService,
        [&]() noexcept { return MPI_Bcast(&error_code, 1, MPI_INT, 0, world); }),
               "Stage 6 publication error code broadcast failed");
    BroadcastString(&publication_error_message, 0, world);
    throw Stage6BundleError(Stage6BundleErrorCodeFromWire(error_code),
                            publication_error_message);
  }

  int verified = 1;
  try {
#if defined(SAM_STAGE6_PRODUCT_TEST_HOOKS) && \
    SAM_STAGE6_PRODUCT_TEST_HOOKS == 1
    const char *fail_verification =
        std::getenv("SAM_STAGE6_TEST_FAIL_RANK1_VERIFICATION");
    if (rank == 1 && fail_verification != nullptr &&
        std::string(fail_verification) == "1") {
      throw std::runtime_error("injected rank-1 Stage 6 verification failure");
    }
#endif
    if (rank == 0) {
      if (!verified_bundle.has_value()) {
        throw std::runtime_error("Stage 6 publisher verification receipt absent");
      }
      VerifyStage6ResultBundleUnchanged(*verified_bundle, request.result_directory);
      bundle_manifest_sha256 = ParseSha256Hex(verified_bundle->manifest_sha256());
    }
  } catch (const std::exception &) {
    verified = 0;
  }
  int all_verified = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kStage6ProductService,
        [&]() noexcept { return MPI_Allreduce(&verified, &all_verified, 1, MPI_INT, MPI_MIN,
                           world); }),
             "Stage 6 authoritative verification agreement failed");
  if (all_verified != 1) {
    RemoveOwnedPublishedBundle(request.result_directory, rank, world);
    throw std::runtime_error("Stage 6 authoritative bundle verification failed");
  }
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBcast,
        sam::benchmark::ProfileSourceSite::kStage6ProductService,
        [&]() noexcept {
          return MPI_Bcast(bundle_manifest_sha256.data(),
              static_cast<int>(bundle_manifest_sha256.size()), MPI_BYTE, 0, world);
        }), "Stage 6 verified bundle identity broadcast failed");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBarrier,
        sam::benchmark::ProfileSourceSite::kStage6ProductService,
        [&]() noexcept { return MPI_Barrier(world); }), "Stage 6 product completion barrier failed");
  return {status, run.artifacts.compiled_execution.size(),
          request.result_directory,
          run.artifacts.resolved_memory_bytes_per_rank,
          std::move(verified_bundle), bundle_manifest_sha256};
}

}  // namespace sam::app
