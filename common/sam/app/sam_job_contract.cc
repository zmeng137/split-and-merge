#include "app/sam_job_contract.h"
#include "benchmark/profile_capacity.h"

#include "contracts/circuit_compiler.h"
#include "contracts/experiment_spec.h"
#include "experiment/qsim_source.h"
#include "experiment/qsim_package_source.h"
#include "experiment/qasm_source.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sam::app {
namespace {

namespace fs = std::filesystem;
using nlohmann::ordered_json;

constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

[[noreturn]] void Invalid(const std::string &message) {
  throw std::invalid_argument(message);
}

void RequireAllowedKeys(const ordered_json &object,
                        const std::set<std::string> &allowed,
                        const std::string &context) {
  if (!object.is_object()) Invalid(context + " must be an object");
  for (auto iterator = object.begin(); iterator != object.end(); ++iterator) {
    if (allowed.count(iterator.key()) == 0) {
      Invalid(context + " contains unknown field " + iterator.key());
    }
  }
}

const ordered_json &RequireField(const ordered_json &object,
                                 const char *name,
                                 const char *context) {
  if (!object.contains(name)) {
    Invalid(std::string(context) + " is missing " + name);
  }
  return object.at(name);
}

std::string ParseNonemptyString(const ordered_json &value,
                                const std::string &context) {
  if (!value.is_string()) Invalid(context + " must be a string");
  const std::string result = value.get<std::string>();
  if (result.empty()) Invalid(context + " must not be empty");
  return result;
}

std::uint64_t ParseUnsigned(const ordered_json &value,
                            const std::string &context) {
  if (value.is_number_unsigned()) return value.get<std::uint64_t>();
  if (value.is_number_integer()) {
    const std::int64_t parsed = value.get<std::int64_t>();
    if (parsed >= 0) return static_cast<std::uint64_t>(parsed);
  }
  Invalid(context + " must be an unsigned integer");
}

std::size_t ParsePositiveSize(const ordered_json &value,
                              const std::string &context) {
  const std::uint64_t parsed = ParseUnsigned(value, context);
  if (parsed == 0 || parsed > std::numeric_limits<std::size_t>::max()) {
    Invalid(context + " must be positive and representable");
  }
  return static_cast<std::size_t>(parsed);
}

std::size_t ParseSize(const ordered_json &value, const std::string &context) {
  const std::uint64_t parsed = ParseUnsigned(value, context);
  if (parsed > std::numeric_limits<std::size_t>::max()) {
    Invalid(context + " is not representable");
  }
  return static_cast<std::size_t>(parsed);
}

double ParsePositiveFinite(const ordered_json &value,
                           const std::string &context) {
  if (!value.is_number()) Invalid(context + " must be a number");
  const double parsed = value.get<double>();
  if (!std::isfinite(parsed) || parsed <= 0.0) {
    Invalid(context + " must be positive and finite");
  }
  return parsed;
}

fs::path ResolvePath(const std::string &text, const fs::path &base) {
  const fs::path value(text);
  return (value.is_absolute() ? value : base / value).lexically_normal();
}

ordered_json Canonicalize(const ordered_json &value) {
  if (value.is_object()) {
    std::vector<std::string> keys;
    keys.reserve(value.size());
    for (auto iterator = value.begin(); iterator != value.end(); ++iterator) {
      keys.push_back(iterator.key());
    }
    std::sort(keys.begin(), keys.end());
    ordered_json result = ordered_json::object();
    for (const auto &key : keys) result[key] = Canonicalize(value.at(key));
    return result;
  }
  if (value.is_array()) {
    ordered_json result = ordered_json::array();
    for (const auto &item : value) result.push_back(Canonicalize(item));
    return result;
  }
  return value;
}

std::uint64_t Fingerprint(const ordered_json &canonical) noexcept {
  std::uint64_t hash = kFnvOffset;
  const std::string bytes = canonical.dump();
  for (const unsigned char byte : bytes) hash = (hash ^ byte) * kFnvPrime;
  return hash;
}

ordered_json ValidatePartition(const ordered_json &document,
                               const std::size_t num_sites) {
  RequireAllowedKeys(document, {"schema", "blocks"}, "job partition");
  if (ParseNonemptyString(RequireField(document, "schema", "job partition"),
                          "job partition schema") != "sam.partition.v1") {
    Invalid("job partition schema is invalid");
  }
  const auto &rows = RequireField(document, "blocks", "job partition");
  if (!rows.is_array() || rows.empty()) {
    Invalid("job partition blocks must be a nonempty array");
  }
  std::set<std::size_t> block_ids;
  std::set<std::size_t> sites;
  for (const auto &row : rows) {
    RequireAllowedKeys(row, {"block_id", "physical_site_ids"},
                       "job partition block");
    const std::size_t block_id = ParseSize(
        RequireField(row, "block_id", "job partition block"),
        "job partition block_id");
    if (!block_ids.insert(block_id).second) {
      Invalid("job partition block_id is duplicated");
    }
    const auto &physical =
        RequireField(row, "physical_site_ids", "job partition block");
    if (!physical.is_array() || physical.empty()) {
      Invalid("job partition physical_site_ids must be a nonempty array");
    }
    for (const auto &value : physical) {
      const std::size_t site =
          ParseSize(value, "job partition physical site");
      if (site >= num_sites || !sites.insert(site).second) {
        Invalid("job partition physical sites are not a unique valid cover");
      }
    }
  }
  if (sites.size() != num_sites) {
    Invalid("job partition does not cover every circuit site");
  }
  return Canonicalize(document);
}

ordered_json InitialPartitionDocument(
    const distributed::DynamicPartitionSchedule &schedule) {
  if (schedule.layers.empty() || schedule.candidates.empty()) {
    Invalid("dynamic partition schedule has no initial layout");
  }
  const std::size_t selected = schedule.layers.front().candidate_index;
  if (selected >= schedule.candidates.size()) {
    Invalid("dynamic partition schedule initial layout is out of range");
  }
  ordered_json blocks = ordered_json::array();
  const auto &candidate = schedule.candidates.at(selected);
  for (std::size_t block = 0; block < candidate.ordered_blocks.size(); ++block) {
    blocks.push_back({{"block_id", block},
                      {"physical_site_ids",
                       candidate.ordered_blocks.at(block)}});
  }
  return {{"schema", "sam.partition.v1"}, {"blocks", std::move(blocks)}};
}

struct ParsedPartitionProgram final {
  ordered_json canonical_document;
  distributed::DynamicPartitionSchedule schedule;
  ordered_json initial_partition;
};

ParsedPartitionProgram ParsePartitionProgram(const ordered_json &document,
                                             const CircuitIR &circuit) {
  RequireAllowedKeys(document,
                     {"schema", "unit", "candidate_layouts", "selection"},
                     "job partition_program");
  if (ParseNonemptyString(
          RequireField(document, "schema", "job partition_program"),
          "job partition_program schema") != "sam.partition_program.v1") {
    Invalid("job partition_program schema is invalid");
  }
  const auto unit = ParseNonemptyString(
          RequireField(document, "unit", "job partition_program"),
          "job partition_program unit");
  if (unit != "columns" && unit != "rows") {
    Invalid("job partition_program unit must be columns or rows");
  }
  if (ParseNonemptyString(
          RequireField(document, "selection", "job partition_program"),
          "job partition_program selection") != "min-regroup-count") {
    Invalid("job partition_program selection is unsupported");
  }
  const auto &layouts = RequireField(document, "candidate_layouts",
                                     "job partition_program");
  if (!layouts.is_array() || layouts.empty()) {
    Invalid("job partition_program candidate_layouts must be nonempty");
  }

  distributed::ColumnPartitionProgramInput input;
  input.unit = unit == "rows" ? distributed::PartitionUnit::kRows
                              : distributed::PartitionUnit::kColumns;
  input.candidates.reserve(layouts.size());
  for (const auto &layout : layouts) {
    RequireAllowedKeys(layout, {"layout_id", "group_sizes"},
                       "job partition candidate");
    distributed::ColumnPartitionCandidateInput candidate;
    candidate.name = ParseNonemptyString(
        RequireField(layout, "layout_id", "job partition candidate"),
        "job partition layout_id");
    const auto &groups =
        RequireField(layout, "group_sizes", "job partition candidate");
    if (!groups.is_array() || groups.empty()) {
      Invalid("job partition group_sizes must be nonempty");
    }
    candidate.column_spans.reserve(groups.size());
    for (const auto &group : groups) {
      candidate.column_spans.push_back(
          ParsePositiveSize(group, "job partition group size"));
    }
    input.candidates.push_back(std::move(candidate));
  }
  auto schedule =
      distributed::BuildDynamicPartitionSchedule(circuit, input);
  auto initial_partition = InitialPartitionDocument(schedule);
  return {Canonicalize(document), std::move(schedule),
          std::move(initial_partition)};
}

SamStage6RetentionOptions ParseRetention(const ordered_json &document) {
  RequireAllowedKeys(document,
                     {"kind", "truncation_tolerance",
                      "maximum_bond_dimension"},
                     "job retention");
  SamStage6RetentionOptions result;
  result.kind = ParseNonemptyString(
      RequireField(document, "kind", "job retention"),
      "job retention kind");
  if (document.contains("truncation_tolerance")) {
    result.truncation_tolerance = ParsePositiveFinite(
        document.at("truncation_tolerance"),
        "job truncation_tolerance");
  }
  if (document.contains("maximum_bond_dimension")) {
    result.maximum_bond_dimension = ParsePositiveSize(
        document.at("maximum_bond_dimension"),
        "job maximum_bond_dimension");
  }
  if (result.kind == "full-rank") {
    if (result.truncation_tolerance.has_value() ||
        result.maximum_bond_dimension.has_value()) {
      Invalid("full-rank job retention rejects truncation controls");
    }
  } else if (result.kind == "bond-dimension") {
    if (!result.maximum_bond_dimension || result.truncation_tolerance)
      Invalid("bond-dimension retention requires only maximum_bond_dimension");
  } else if (result.kind == "tolerance-only") {
    if (!result.truncation_tolerance.has_value() ||
        result.maximum_bond_dimension.has_value()) {
      Invalid("tolerance-only job retention has invalid controls");
    }
  } else if (result.kind == "tolerance-with-cap") {
    if (!result.truncation_tolerance.has_value() ||
        !result.maximum_bond_dimension.has_value()) {
      Invalid("tolerance-with-cap job retention requires both controls");
    }
  } else {
    Invalid("job retention kind is unsupported");
  }
  return result;
}

bool ParsePerformanceProfile(const ordered_json &execution,
    std::optional<std::uint64_t>& capacity) {
  if (!execution.contains("performance_profile")) return false;
  const auto &request = execution.at("performance_profile");
  RequireAllowedKeys(request, {"enabled", "interval_capacity"}, "job performance_profile");
  const auto &enabled =
      RequireField(request, "enabled", "job performance_profile");
  if (!enabled.is_boolean()) {
    Invalid("job performance_profile enabled must be boolean");
  }
  if (request.contains("interval_capacity")) {
    if (!enabled.get<bool>()) Invalid("disabled job profiling rejects interval_capacity");
    capacity = benchmark::ValidateProfileIntervalCapacity(
        ParseUnsigned(request.at("interval_capacity"), "job profile interval_capacity"));
  }
  return enabled.get<bool>();
}

struct ParsedMpsOutput final {
  distributed::MpsOutputPolicy policy;
  std::size_t every_layers;
};

ParsedMpsOutput ParseMpsOutput(const ordered_json &execution) {
  const bool has_every = execution.contains("mps_every_layers");
  const std::string policy = execution.contains("mps_output")
                                 ? ParseNonemptyString(
                                       execution.at("mps_output"),
                                       "SAM job mps_output")
                                 : "full";
  if (policy == "full") {
    if (has_every) Invalid("full MPS output rejects mps_every_layers");
    return {distributed::MpsOutputPolicy::kFull, 0};
  }
  if (policy == "latest") {
    if (has_every) Invalid("latest MPS output rejects mps_every_layers");
    return {distributed::MpsOutputPolicy::kLatest, 0};
  }
  if (policy == "final") {
    if (has_every) Invalid("final MPS output rejects mps_every_layers");
    return {distributed::MpsOutputPolicy::kFinal, 0};
  }
  if (policy == "interval") {
    if (!has_every) Invalid("interval MPS output requires mps_every_layers");
    return {distributed::MpsOutputPolicy::kInterval,
            ParsePositiveSize(execution.at("mps_every_layers"),
                              "SAM job mps_every_layers")};
  }
  Invalid("SAM job mps_output is unsupported");
}

measurement::SamplingParallelValue ParseParallelValue(
    const ordered_json &value, const std::string &context) {
  if (value.is_string() && value.get<std::string>() == "auto") {
    return {measurement::SamplingParallelValueKind::kAuto, 0};
  }
  return {measurement::SamplingParallelValueKind::kExplicit,
          ParsePositiveSize(value, context)};
}

measurement::SamplingParallelismRequest AutoParallelism() {
  return {measurement::SamplingParallelismOrigin::kConfigured,
          {measurement::SamplingParallelValueKind::kAuto, 0},
          {measurement::SamplingParallelValueKind::kAuto, 0}};
}

}  // namespace

SamJobRequest ParseSamJobRequest(const ordered_json &document,
                                 const fs::path &job_file) {
  if (!document.is_object()) Invalid("SAM job must be an object");
  const std::string schema_text = ParseNonemptyString(
      RequireField(document, "schema", "SAM job"), "SAM job schema");
  SamJobSchema schema;
  if (schema_text == kSamJobSchema) {
    schema = SamJobSchema::kV1;
    RequireAllowedKeys(document,
                       {"schema", "job_id", "circuit_ir_v2", "partition",
                        "execution", "measurement", "output"},
                       "SAM job");
  } else if (schema_text == kSamJobSchemaV2) {
    schema = SamJobSchema::kV2;
    RequireAllowedKeys(document,
                       {"schema", "job_id", "circuit_ir_v2", "experiment", "qsim", "qsim_package", "qasm",
                        "partition_program", "execution", "measurement",
                        "output"},
                       "SAM job");
  } else {
    Invalid("SAM job schema is invalid");
  }
  const std::string job_id = ParseNonemptyString(
      RequireField(document, "job_id", "SAM job"), "SAM job_id");

  CircuitIR circuit;
  SamJobCircuitSource circuit_source = SamJobCircuitSource::kCircuitIrV2;
  std::optional<ordered_json> experiment_document;
  std::optional<ordered_json> qsim_import_receipt;
  std::optional<ordered_json> qasm_import_receipt;
  if (schema == SamJobSchema::kV1) {
    circuit = ParseAndValidateCircuitIR(
        RequireField(document, "circuit_ir_v2", "SAM job"));
  } else {
    const bool has_ir = document.contains("circuit_ir_v2");
    const bool has_experiment = document.contains("experiment");
    const bool has_qsim = document.contains("qsim");
    const bool has_package = document.contains("qsim_package");
    const bool has_qasm = document.contains("qasm");
    if (static_cast<int>(has_ir) + static_cast<int>(has_experiment) +
        static_cast<int>(has_qsim) + static_cast<int>(has_package) + static_cast<int>(has_qasm) != 1) {
      Invalid("sam.job.v2 requires exactly one circuit source");
    }
    if (has_ir) {
      circuit = ParseAndValidateCircuitIR(document.at("circuit_ir_v2"));
    } else if (has_qsim) {
      circuit_source = SamJobCircuitSource::kQsim;
      auto compiled = CompileQsimSource(document.at("qsim"));
      circuit = std::move(compiled.circuit_ir);
      qsim_import_receipt = std::move(compiled.import_receipt);
    } else if (has_package) {
      circuit_source = SamJobCircuitSource::kQsimPackage;
      auto compiled = CompileQsimPackage(document.at("qsim_package"));
      circuit = std::move(compiled.circuit_ir);
      qsim_import_receipt = std::move(compiled.import_receipt);
    } else if (has_qasm) {
      circuit_source = SamJobCircuitSource::kQasm;
      auto compiled = CompileQasmSource(document.at("qasm"));
      circuit = std::move(compiled.circuit_ir);
      qasm_import_receipt = std::move(compiled.import_receipt);
    } else {
      circuit_source = SamJobCircuitSource::kExperiment;
      experiment_document = Canonicalize(document.at("experiment"));
      circuit = CompileCircuit(ParseExperimentSpec(*experiment_document));
    }
  }
  const ordered_json circuit_document = ToCanonicalJson(circuit, true);
  SamJobPartitionKind partition_kind = SamJobPartitionKind::kFixed;
  ordered_json partition_document;
  std::optional<ordered_json> partition_program_document;
  std::optional<distributed::DynamicPartitionSchedule> dynamic_schedule;
  if (schema == SamJobSchema::kV1) {
    partition_document = ValidatePartition(
        RequireField(document, "partition", "SAM job"), circuit.num_sites);
  } else {
    partition_kind = SamJobPartitionKind::kDynamicColumnProgram;
    auto parsed = ParsePartitionProgram(
        RequireField(document, "partition_program", "SAM job"), circuit);
    partition_program_document = std::move(parsed.canonical_document);
    dynamic_schedule = std::move(parsed.schedule);
    partition_document = std::move(parsed.initial_partition);
  }

  fs::path normalized_job = job_file;
  if (!normalized_job.is_absolute()) normalized_job = fs::absolute(job_file);
  const fs::path base = normalized_job.lexically_normal().parent_path();

  const auto &execution = RequireField(document, "execution", "SAM job");
  RequireAllowedKeys(execution,
                     {"expected_mpi_ranks", "memory_bytes_per_rank",
                      "scheduler_allocation_limit_bytes", "checkpoint_root",
                      "platform_validation", "retention", "norm_every_layers",
                      "performance_profile", "mps_output",
                      "mps_every_layers", "checkpoint_strict_readback", "regroup_mode"},
                     "SAM job execution");
  const auto regroup_mode = execution.value("regroup_mode", std::string("parallel"));
  if(regroup_mode!="parallel" && regroup_mode!="serial_incremental_qr") Invalid("unsupported regroup_mode");
  const std::size_t expected_mpi_ranks = ParsePositiveSize(
      RequireField(execution, "expected_mpi_ranks", "SAM job execution"),
      "SAM job expected_mpi_ranks");
  if (execution.contains("checkpoint_strict_readback") &&
      !execution.at("checkpoint_strict_readback").is_boolean())
    Invalid("SAM job checkpoint_strict_readback must be boolean");
  const bool checkpoint_strict_readback =
      execution.value("checkpoint_strict_readback", false);
  std::optional<std::size_t> memory_bytes_per_rank;
  if (execution.contains("memory_bytes_per_rank")) {
    memory_bytes_per_rank = ParsePositiveSize(
        execution.at("memory_bytes_per_rank"),
        "SAM job memory_bytes_per_rank");
  }
  std::optional<std::size_t> scheduler_allocation_limit_bytes;
  if (execution.contains("scheduler_allocation_limit_bytes")) {
    scheduler_allocation_limit_bytes = ParsePositiveSize(
        execution.at("scheduler_allocation_limit_bytes"),
        "SAM job scheduler_allocation_limit_bytes");
  }
  const fs::path checkpoint_root = ResolvePath(
      ParseNonemptyString(
          RequireField(execution, "checkpoint_root", "SAM job execution"),
          "SAM job checkpoint_root"),
      base);
  std::optional<fs::path> platform_validation;
  if (execution.contains("platform_validation")) {
    platform_validation = ResolvePath(
        ParseNonemptyString(execution.at("platform_validation"),
                            "SAM job platform_validation"),
        base);
  }
  if (expected_mpi_ranks == 1 && platform_validation.has_value()) {
    Invalid("N=1 SAM job rejects unused platform_validation");
  }
  if (expected_mpi_ranks >= 2 && !platform_validation.has_value()) {
    Invalid("N>=2 SAM job requires platform_validation");
  }
  const SamStage6RetentionOptions retention = ParseRetention(
      RequireField(execution, "retention", "SAM job execution"));
  std::optional<std::size_t> norm_every_layers;
  if (execution.contains("norm_every_layers")) {
    norm_every_layers = ParsePositiveSize(execution.at("norm_every_layers"),
                                          "SAM job norm_every_layers");
  }
  std::optional<std::uint64_t> performance_profile_interval_capacity;
  const bool performance_profile_enabled =
      ParsePerformanceProfile(execution, performance_profile_interval_capacity);
  const ParsedMpsOutput mps_output = ParseMpsOutput(execution);

  const auto &measurement_document =
      RequireField(document, "measurement", "SAM job");
  RequireAllowedKeys(measurement_document,
                     {"request", "sampling_parallelism", "enabled"},
                     "SAM job measurement");
  bool measurement_enabled = true;
  if (measurement_document.contains("enabled")) {
    if (!measurement_document.at("enabled").is_boolean()) {
      Invalid("SAM job measurement enabled must be boolean");
    }
    measurement_enabled = measurement_document.at("enabled").get<bool>();
  }
  ordered_json request_document;
  measurement::MeasurementRequest measurement_request{};
  if (measurement_enabled) {
    request_document = Canonicalize(
        RequireField(measurement_document, "request", "SAM job measurement"));
    measurement_request = measurement::ParseMeasurementRequest(request_document);
  } else if (measurement_document.size() != 1) {
    Invalid("disabled measurement rejects request and sampling_parallelism");
  }
  measurement::SamplingParallelismRequest sampling_parallelism =
      AutoParallelism();
  if (measurement_document.contains("sampling_parallelism")) {
    if (!measurement_request.sampling.has_value()) {
      Invalid("sampling_parallelism requires a sampling request");
    }
    const auto &parallel = measurement_document.at("sampling_parallelism");
    RequireAllowedKeys(parallel, {"batch_size", "threads_per_rank"},
                       "SAM job sampling_parallelism");
    sampling_parallelism = {
        measurement::SamplingParallelismOrigin::kConfigured,
        ParseParallelValue(
            RequireField(parallel, "batch_size",
                         "SAM job sampling_parallelism"),
            "SAM job sampling batch_size"),
        ParseParallelValue(
            RequireField(parallel, "threads_per_rank",
                         "SAM job sampling_parallelism"),
            "SAM job sampling threads_per_rank")};
  }

  const auto &output = RequireField(document, "output", "SAM job");
  RequireAllowedKeys(output, {"root"}, "SAM job output");
  const fs::path output_root = ResolvePath(
      ParseNonemptyString(RequireField(output, "root", "SAM job output"),
                          "SAM job output root"),
      base);

  ordered_json canonical = document;
  if (schema == SamJobSchema::kV1 ||
      circuit_source == SamJobCircuitSource::kCircuitIrV2) {
    canonical["circuit_ir_v2"] = circuit_document;
  } else if (circuit_source == SamJobCircuitSource::kExperiment) {
    canonical["experiment"] = *experiment_document;
  }
  if (schema == SamJobSchema::kV1) {
    canonical["partition"] = partition_document;
  } else {
    canonical["partition_program"] = *partition_program_document;
  }
  canonical["execution"]["checkpoint_root"] =
      checkpoint_root.generic_string();
  if (platform_validation.has_value()) {
    canonical["execution"]["platform_validation"] =
        platform_validation->generic_string();
  }
  canonical["execution"]["performance_profile"] =
      {{"enabled", performance_profile_enabled}};
  if (performance_profile_interval_capacity)
    canonical["execution"]["performance_profile"]["interval_capacity"] =
        *performance_profile_interval_capacity;
  if (mps_output.policy == distributed::MpsOutputPolicy::kFull) {
    canonical["execution"].erase("mps_output");
  } else if (mps_output.policy == distributed::MpsOutputPolicy::kLatest) {
    canonical["execution"]["mps_output"] = "latest";
  } else if (mps_output.policy == distributed::MpsOutputPolicy::kFinal) {
    canonical["execution"]["mps_output"] = "final";
  } else {
    canonical["execution"]["mps_output"] = "interval";
    canonical["execution"]["mps_every_layers"] = mps_output.every_layers;
  }
  if (measurement_enabled) {
    canonical["measurement"].erase("enabled");
    canonical["measurement"]["request"] = request_document;
  } else {
    canonical["measurement"] = {{"enabled", false}};
  }
  canonical["output"]["root"] = output_root.generic_string();
  canonical = Canonicalize(canonical);

  ordered_json fingerprint_document = canonical;
  if (schema == SamJobSchema::kV2) {
    fingerprint_document["resolved_circuit_ir_v2"] = circuit_document;
    fingerprint_document["resolved_partition_schedule"] =
        distributed::ToCanonicalJson(*dynamic_schedule, true);
    if (qsim_import_receipt) fingerprint_document["qsim_import"] = *qsim_import_receipt;
    if (qasm_import_receipt) fingerprint_document["qasm_import"] = *qasm_import_receipt;
  }
  const std::uint64_t fingerprint = Fingerprint(fingerprint_document);
  return {schema,
          partition_kind,
          circuit_source,
          job_id,
          circuit,
          circuit_document,
          partition_document,
          experiment_document,
          partition_program_document,
          dynamic_schedule,
          {expected_mpi_ranks,
           memory_bytes_per_rank,
           scheduler_allocation_limit_bytes,
           checkpoint_root,
           platform_validation,
           retention,
           norm_every_layers,
           performance_profile_enabled,
           mps_output.policy,
           mps_output.every_layers,
           checkpoint_strict_readback, regroup_mode,
           performance_profile_interval_capacity},
          {measurement_request, request_document, sampling_parallelism,
           measurement_enabled},
          output_root,
          canonical,
          fingerprint,
          qsim_import_receipt,
          qasm_import_receipt};
}

}  // namespace sam::app
