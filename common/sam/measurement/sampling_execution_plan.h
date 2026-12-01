#ifndef SAM_MEASUREMENT_SAMPLING_EXECUTION_PLAN_H_
#define SAM_MEASUREMENT_SAMPLING_EXECUTION_PLAN_H_

#include "contracts/sam_types.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sam::measurement {

/// Selects whether one sampling parallelism value is automatic or explicit.
enum class SamplingParallelValueKind { kAuto, kExplicit };

/// One normalized sampling parallelism value.
struct SamplingParallelValue final {
  SamplingParallelValueKind kind;
  std::size_t explicit_value;
};

/// Distinguishes the compatible legacy CLI from configured parallel sampling.
enum class SamplingParallelismOrigin { kLegacySerial, kConfigured };

/// Rank-independent normalized user request for sampling parallelism.
struct SamplingParallelismRequest final {
  SamplingParallelismOrigin origin;
  SamplingParallelValue batch_size;
  SamplingParallelValue threads_per_rank;
};

/// Conservative tensor geometry required by the sampling workspace planner.
struct SamplingWorkspaceProfile final {
  std::size_t maximum_boundary_elements;
  std::size_t maximum_physical_dimension;
  std::size_t maximum_tensor_slice_elements;
  std::size_t logical_size;
  // Backend owns panel/kernel scratch; caller retains boundary reservations.
  bool distributed_numerical_backend = false;
  // Minimum simultaneous backend workspace, used only for admission. The
  // backend reserves it separately while the caller's boundaries are alive.
  std::size_t backend_fixed_bytes = 0;
  std::size_t backend_bytes_per_shot = 0;
  bool streaming_weights = false;
  std::size_t output_bits_per_shot = 0;
};

/// One rank's available CPU and workspace capacity.
struct SamplingRankCapacity final {
  std::size_t worker_capacity;
  std::size_t available_workspace_bytes;
  bool affinity_available;
};

/// Canonical rank-ordered execution plan resolved before sampling starts.
struct SamplingExecutionPlan final {
  SamplingParallelismRequest request;
  SamplingParallelValue requested_batch_size;
  SamplingParallelValue requested_threads_per_rank;
  std::size_t shots;
  std::size_t planned_batch_size;
  std::vector<std::size_t> planned_threads_per_rank;
  std::vector<std::size_t> workspace_bytes_per_rank;
  std::size_t batch_count;
  std::size_t final_batch_size;
  std::uint64_t request_fingerprint;
  std::uint64_t plan_fingerprint;
  bool distributed_numerical_backend = false;
};

/// Returns the exact legacy serial request used when new CLI flags are absent.
SamplingParallelismRequest LegacySerialSamplingParallelism();

/// Returns a canonical rank-independent identity string for one request.
std::string CanonicalSamplingParallelism(
    const SamplingParallelismRequest &request);

/// Returns the stable fingerprint of the canonical request identity.
std::uint64_t SamplingParallelismFingerprint(
    const SamplingParallelismRequest &request);

/// Computes the conservative workspace reservation for one rank.
std::size_t SamplingWorkspaceBytes(const SamplingWorkspaceProfile &profile,
                                   std::size_t batch_size,
                                   std::size_t threads_per_rank);

/// Resolves one rank-ordered plan without consulting MPI or mutable state.
SamplingExecutionPlan PlanSamplingExecution(
    const SamplingParallelismRequest &request, std::size_t shots,
    const SamplingWorkspaceProfile &profile,
    const std::vector<SamplingRankCapacity> &rank_capacities);

}  // namespace sam::measurement

#endif  // SAM_MEASUREMENT_SAMPLING_EXECUTION_PLAN_H_
