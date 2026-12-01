#ifndef SAM_MEASUREMENT_BORN_SAMPLING_H_
#define SAM_MEASUREMENT_BORN_SAMPLING_H_

#include "local/local_errors.h"
#include "measurement/distributed_transfer.h"
#include "measurement/measurement_contracts.h"

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace sam::measurement {

inline constexpr std::string_view kSamplingRngVersion =
    "splitmix64-sampling-counter-v1";

struct SamplingResult final {
  std::uint64_t effective_seed;
  std::string rng_version;
  std::vector<std::string> bitstrings;
  struct ExecutionEvidence final {
    SamplingExecutionPlan plan;
    // Backend plans report maximum observed packing workers, not BLAS teams.
    // Scalar plans retain the strict observed slot-worker team contract.
    std::vector<std::size_t> observed_threads_per_rank;
    std::uint64_t execution_fingerprint;
  } execution;
  std::size_t sample_count=0;
  std::uint64_t sample_fingerprint=0;
};

/// Rank-ordered runtime capacities paired with one normalized user request.
struct SamplingRuntimeRequest final {
  SamplingParallelismRequest parallelism;
  std::vector<SamplingRankCapacity> rank_capacities;
  // Called on rank zero only; failures are propagated before another batch.
  std::function<void(std::size_t,const std::vector<std::string>&)> completed_batch={};
  bool retain_bitstrings=true;
};

SamplingResult SampleBorn(const SamplingRequest &request,
                          DistributedTransfer &transfer,
                          distributed::CollectiveTransport &transport);

SamplingResult SampleBorn(const SamplingRequest &request,
                          const SamplingRuntimeRequest &runtime,
                          DistributedTransfer &transfer,
                          distributed::CollectiveTransport &transport);

inline SamplingResult SampleBorn(
    const SamplingRequest &request, const MeasurementSnapshot &snapshot,
    DistributedTransfer &transfer,
    distributed::CollectiveTransport &transport) {
  if (snapshot.bit_order_site_ids() != transfer.bit_order_site_ids()) {
    throw local::LocalInputError(
        "sampler snapshot and transfer do not match");
  }
  return SampleBorn(request, transfer, transport);
}

inline SamplingResult SampleBorn(
    const SamplingRequest &request, const SamplingRuntimeRequest &runtime,
    const MeasurementSnapshot &snapshot, DistributedTransfer &transfer,
    distributed::CollectiveTransport &transport) {
  if (snapshot.bit_order_site_ids() != transfer.bit_order_site_ids()) {
    throw local::LocalInputError(
        "sampler snapshot and transfer do not match");
  }
  return SampleBorn(request, runtime, transfer, transport);
}

}  // namespace sam::measurement

#endif  // SAM_MEASUREMENT_BORN_SAMPLING_H_
