#ifndef SAM_APP_SAM_JOB_CONTRACT_H_
#define SAM_APP_SAM_JOB_CONTRACT_H_

#include "app/sam_stage6_product_options.h"
#include "contracts/circuit_ir.h"
#include "distributed/dynamic_partition_program.h"
#include "distributed/mps_output_policy.h"
#include "measurement/measurement_contracts.h"
#include "measurement/sampling_execution_plan.h"

#include "json.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace sam::app {

inline constexpr char kSamJobSchema[] = "sam.job.v1";
inline constexpr char kSamJobSchemaV2[] = "sam.job.v2";

enum class SamJobSchema { kV1, kV2 };
enum class SamJobPartitionKind { kFixed, kDynamicColumnProgram };
enum class SamJobCircuitSource { kCircuitIrV2, kExperiment, kQsim, kQsimPackage, kQasm };

/// Stage 6 execution fields normalized from one total job document.
struct SamJobStage6Options final {
  std::size_t expected_mpi_ranks;
  std::optional<std::size_t> memory_bytes_per_rank;
  std::optional<std::size_t> scheduler_allocation_limit_bytes;
  std::filesystem::path checkpoint_root;
  std::optional<std::filesystem::path> platform_validation;
  SamStage6RetentionOptions retention;
  std::optional<std::size_t> norm_every_layers;
  bool performance_profile_enabled = false;
  distributed::MpsOutputPolicy mps_output =
      distributed::MpsOutputPolicy::kFull;
  std::size_t mps_every_layers = 0;
  bool checkpoint_strict_readback = false;
  std::string regroup_mode = "parallel";
  // Absent in legacy jobs, whose admission uses the supported maximum.
  std::optional<std::uint64_t> performance_profile_interval_capacity = std::nullopt;
};

/// Existing Stage 7 contract plus job-specific sampling execution controls.
struct SamJobMeasurementOptions final {
  measurement::MeasurementRequest request;
  nlohmann::ordered_json request_document;
  measurement::SamplingParallelismRequest sampling_parallelism;
  /// False publishes the verified Stage 6 bundle without entering Stage 7.
  bool enabled = true;
};

/// Immutable, path-normalized product request for one Stage 6/7 job.
struct SamJobRequest final {
  SamJobSchema schema;
  SamJobPartitionKind partition_kind;
  SamJobCircuitSource circuit_source;
  std::string job_id;
  CircuitIR circuit;
  nlohmann::ordered_json circuit_document;
  nlohmann::ordered_json partition_document;
  std::optional<nlohmann::ordered_json> experiment_document;
  std::optional<nlohmann::ordered_json> partition_program_document;
  std::optional<distributed::DynamicPartitionSchedule>
      dynamic_partition_schedule;
  SamJobStage6Options stage6;
  SamJobMeasurementOptions measurement;
  std::filesystem::path output_root;
  nlohmann::ordered_json canonical_document;
  std::uint64_t fingerprint;
  std::optional<nlohmann::ordered_json> qsim_import_receipt;
  std::optional<nlohmann::ordered_json> qasm_import_receipt;
};

/// Composes existing circuit and measurement contracts without filesystem I/O.
SamJobRequest ParseSamJobRequest(
    const nlohmann::ordered_json &document,
    const std::filesystem::path &job_file);

}  // namespace sam::app

#endif  // SAM_APP_SAM_JOB_CONTRACT_H_
