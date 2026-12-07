#include "measurement/sampling_execution_plan.h"

#include "core/local_errors.h"
#include "linalg/memory_budget.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <exception>
#include <limits>
#include <sstream>
#include <string>

namespace sam::measurement {
namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void HashByte(std::uint64_t *hash, const unsigned char byte) noexcept {
  *hash = (*hash ^ byte) * kFnvPrime;
}

void HashWord(std::uint64_t *hash, const std::uint64_t value) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    HashByte(hash,
             static_cast<unsigned char>((value >> shift) & UINT64_C(0xff)));
  }
}

void HashString(std::uint64_t *hash, const std::string &value) noexcept {
  HashWord(hash, value.size());
  for (const unsigned char byte : value) HashByte(hash, byte);
}

std::uint64_t HashCanonical(const std::string &value) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, value);
  return hash;
}

void ValidateValue(const SamplingParallelValue &value,
                   const char *field_name) {
  if (value.kind == SamplingParallelValueKind::kAuto) {
    if (value.explicit_value != 0) {
      throw local::LocalInputError(std::string(field_name) +
                                   " auto value must be zero");
    }
    return;
  }
  if (value.explicit_value == 0) {
    throw local::LocalInputError(std::string(field_name) +
                                 " must be a positive integer");
  }
  if (value.explicit_value > static_cast<std::size_t>(INT_MAX)) {
    throw local::LocalInputError(std::string(field_name) +
                                 " exceeds the supported MPI/OpenMP count");
  }
}

void ValidateRequest(const SamplingParallelismRequest &request) {
  ValidateValue(request.batch_size, "sampling batch size");
  ValidateValue(request.threads_per_rank, "sampling threads per rank");
  if (request.origin == SamplingParallelismOrigin::kLegacySerial &&
      (request.batch_size.kind != SamplingParallelValueKind::kExplicit ||
       request.batch_size.explicit_value != 1 ||
       request.threads_per_rank.kind != SamplingParallelValueKind::kExplicit ||
       request.threads_per_rank.explicit_value != 1)) {
    throw local::LocalInputError(
        "legacy sampling parallelism must be exactly batch 1 and thread 1");
  }
}

std::string CanonicalValue(const SamplingParallelValue &value) {
  if (value.kind == SamplingParallelValueKind::kAuto) return "auto";
  return std::to_string(value.explicit_value);
}

std::size_t PerShotBytes(const SamplingWorkspaceProfile &profile) {
  const auto prefixes = local::CheckedMultiply(
      {profile.streaming_weights?std::size_t{4}:std::size_t{2},
       profile.maximum_boundary_elements, sizeof(sam::Complex)});
  const auto weights = local::CheckedMultiply(
      {profile.streaming_weights?std::size_t{32}:profile.maximum_physical_dimension, sizeof(sam::Complex)});
  const auto gathered_choices = local::CheckedMultiply(
      {profile.logical_size,profile.streaming_weights?std::size_t{2}:std::size_t{1}, sizeof(std::uint64_t)});
  const auto index_transcript = local::CheckedMultiply(
      {local::CheckedAdd({profile.logical_size, std::size_t{2}}),
       sizeof(std::uint64_t)});
  const auto local_controls = local::CheckedAdd(
      {sizeof(std::uint64_t), sizeof(std::size_t),
       sizeof(std::exception_ptr)});
  return local::CheckedAdd(
      {prefixes, weights, gathered_choices, index_transcript,
       local_controls,local::CheckedMultiply({std::size_t{2},local::CheckedAdd({profile.output_bits_per_shot,sizeof(std::string)})})});
}

std::size_t PerThreadBytes(const SamplingWorkspaceProfile &profile) {
  if (profile.distributed_numerical_backend) return 0;
  return local::CheckedMultiply(
      {profile.maximum_boundary_elements, sizeof(sam::Complex)});
}

std::size_t FixedBlockBytes(const SamplingWorkspaceProfile &profile) {
  return local::CheckedAdd(
      {local::CheckedMultiply(
           {profile.streaming_weights?std::size_t{0}:profile.maximum_physical_dimension, sizeof(double)}),
       local::CheckedMultiply(
           {profile.maximum_tensor_slice_elements, sizeof(sam::Complex)})});
}

std::size_t MaximumBatchForRank(const SamplingWorkspaceProfile &profile,
                                const SamplingRankCapacity &capacity,
                                const std::size_t threads) {
  const auto fixed = local::CheckedAdd(
      {local::CheckedMultiply({threads, PerThreadBytes(profile)}),
       FixedBlockBytes(profile),
       profile.distributed_numerical_backend ? profile.backend_fixed_bytes : 0});
  if (capacity.available_workspace_bytes < fixed) return 0;
  const auto per_shot = local::CheckedAdd({PerShotBytes(profile),
      profile.distributed_numerical_backend ? profile.backend_bytes_per_shot : 0});
  return (capacity.available_workspace_bytes - fixed) / per_shot;
}

std::size_t MaximumAutomaticBatchForRank(
    const SamplingWorkspaceProfile &profile,
    const SamplingRankCapacity &capacity) {
  const auto thread_ceiling =
      std::min(capacity.worker_capacity, static_cast<std::size_t>(INT_MAX));
  if (profile.distributed_numerical_backend)
    return MaximumBatchForRank(profile, capacity, thread_ceiling);
  const auto fixed = FixedBlockBytes(profile);
  if (capacity.available_workspace_bytes < fixed) return 0;

  const auto bytes_per_slot =
      local::CheckedAdd({PerShotBytes(profile), PerThreadBytes(profile)});
  const auto slots_with_one_thread_each =
      (capacity.available_workspace_bytes - fixed) / bytes_per_slot;
  if (slots_with_one_thread_each < thread_ceiling) {
    return slots_with_one_thread_each;
  }
  return MaximumBatchForRank(profile, capacity, thread_ceiling);
}

}  // namespace

SamplingParallelismRequest LegacySerialSamplingParallelism() {
  return {SamplingParallelismOrigin::kLegacySerial,
          {SamplingParallelValueKind::kExplicit, 1},
          {SamplingParallelValueKind::kExplicit, 1}};
}

std::string CanonicalSamplingParallelism(
    const SamplingParallelismRequest &request) {
  ValidateRequest(request);
  std::ostringstream output;
  output.exceptions(std::ios::badbit | std::ios::failbit);
  output << "sam.sampling_parallelism.v1|origin="
         << (request.origin == SamplingParallelismOrigin::kLegacySerial
                 ? "legacy_serial"
                 : "configured")
         << "|batch=" << CanonicalValue(request.batch_size)
         << "|threads=" << CanonicalValue(request.threads_per_rank);
  return output.str();
}

std::uint64_t SamplingParallelismFingerprint(
    const SamplingParallelismRequest &request) {
  return HashCanonical(CanonicalSamplingParallelism(request));
}

std::size_t SamplingWorkspaceBytes(const SamplingWorkspaceProfile &profile,
                                   const std::size_t batch_size,
                                   const std::size_t threads_per_rank) {
  if (profile.maximum_boundary_elements == 0 ||
      profile.maximum_physical_dimension == 0 ||
      profile.maximum_tensor_slice_elements == 0 ||
      profile.logical_size == 0) {
    throw local::LocalInputError(
        "sampling workspace profile dimensions must be positive");
  }
  if (batch_size == 0) return 0;
  if (threads_per_rank == 0) {
    throw local::LocalInputError("sampling threads per rank must be positive");
  }
  return local::CheckedAdd(
      {local::CheckedMultiply({batch_size, PerShotBytes(profile)}),
       local::CheckedMultiply(
           {threads_per_rank, PerThreadBytes(profile)}),
       FixedBlockBytes(profile)});
}

SamplingExecutionPlan PlanSamplingExecution(
    const SamplingParallelismRequest &request, const std::size_t shots,
    const SamplingWorkspaceProfile &profile,
    const std::vector<SamplingRankCapacity> &rank_capacities) {
  ValidateRequest(request);
  if (profile.maximum_boundary_elements == 0 ||
      profile.maximum_physical_dimension == 0 ||
      profile.maximum_tensor_slice_elements == 0 ||
      profile.logical_size == 0) {
    throw local::LocalInputError(
        "sampling workspace profile dimensions must be positive");
  }
  if (rank_capacities.size() != profile.logical_size ||
      rank_capacities.empty()) {
    throw local::LocalInputError(
        "sampling rank capacities do not match logical size");
  }

  SamplingExecutionPlan plan{request,
                             request.batch_size,
                             request.threads_per_rank,
                             shots,
                             0,
                             {},
                             {},
                             0,
                             0,
                             SamplingParallelismFingerprint(request),
                             0};
  plan.distributed_numerical_backend = profile.distributed_numerical_backend;
  plan.planned_threads_per_rank.reserve(rank_capacities.size());
  for (const auto &capacity : rank_capacities) {
    if (capacity.worker_capacity == 0) {
      throw local::ResourceLimit("sampling rank has no worker capacity");
    }
    std::size_t threads = std::min(
        capacity.worker_capacity, static_cast<std::size_t>(INT_MAX));
    if (request.threads_per_rank.kind ==
        SamplingParallelValueKind::kExplicit) {
      threads = request.threads_per_rank.explicit_value;
      if (capacity.affinity_available && threads > capacity.worker_capacity) {
        throw local::ResourceLimit(
            "explicit sampling threads exceed rank CPU affinity");
      }
    }
    plan.planned_threads_per_rank.push_back(threads);
  }

  if (shots == 0) {
    plan.workspace_bytes_per_rank.assign(rank_capacities.size(), 0);
  } else {
    std::size_t batch_limit =
        std::min(shots, static_cast<std::size_t>(INT_MAX)/(profile.streaming_weights?2:1));
    for (std::size_t rank = 0; rank < rank_capacities.size(); ++rank) {
      const auto rank_batch_limit =
          request.threads_per_rank.kind == SamplingParallelValueKind::kAuto
              ? MaximumAutomaticBatchForRank(profile, rank_capacities[rank])
              : MaximumBatchForRank(profile, rank_capacities[rank],
                                    plan.planned_threads_per_rank[rank]);
      batch_limit = std::min(batch_limit, rank_batch_limit);
    }
    if (request.batch_size.kind == SamplingParallelValueKind::kExplicit) {
      plan.planned_batch_size =
          std::min(shots, request.batch_size.explicit_value);
      if (plan.planned_batch_size > batch_limit) {
        throw local::ResourceLimit(
            "explicit sampling batch exceeds rank workspace capacity");
      }
    } else {
      plan.planned_batch_size = batch_limit;
      if (plan.planned_batch_size == 0) {
        throw local::ResourceLimit(
            "automatic sampling batch has no feasible workspace");
      }
    }

    plan.batch_count =
        1 + (shots - 1) / plan.planned_batch_size;
    plan.final_batch_size =
        shots - (plan.batch_count - 1) * plan.planned_batch_size;
    if (request.threads_per_rank.kind == SamplingParallelValueKind::kAuto &&
        !profile.distributed_numerical_backend) {
      for (auto &threads : plan.planned_threads_per_rank) {
        threads = std::min(threads, plan.planned_batch_size);
      }
    }
    plan.workspace_bytes_per_rank.reserve(rank_capacities.size());
    for (std::size_t rank = 0; rank < rank_capacities.size(); ++rank) {
      plan.workspace_bytes_per_rank.push_back(SamplingWorkspaceBytes(
          profile, plan.planned_batch_size,
          plan.planned_threads_per_rank[rank]));
    }
  }

  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.sampling_execution_plan.v1");
  HashWord(&hash, plan.request_fingerprint);
  HashWord(&hash, plan.shots);
  HashWord(&hash, profile.maximum_boundary_elements);
  HashWord(&hash, profile.maximum_physical_dimension);
  HashWord(&hash, profile.maximum_tensor_slice_elements);
  HashWord(&hash, profile.logical_size);
  HashWord(&hash, plan.planned_batch_size);
  HashWord(&hash, plan.batch_count);
  HashWord(&hash, plan.final_batch_size);
  for (std::size_t rank = 0; rank < rank_capacities.size(); ++rank) {
    HashWord(&hash, rank);
    HashWord(&hash, rank_capacities[rank].worker_capacity);
    HashWord(&hash, rank_capacities[rank].available_workspace_bytes);
    HashWord(&hash, rank_capacities[rank].affinity_available ? 1 : 0);
    HashWord(&hash, plan.planned_threads_per_rank[rank]);
    HashWord(&hash, plan.workspace_bytes_per_rank[rank]);
  }
  // Preserve existing scalar plan identities while distinguishing backend
  // packing observations from scalar slot-worker observations.
  if (profile.distributed_numerical_backend) {
    HashString(&hash, "distributed_numerical_backend.packing_workers.v1");
    HashWord(&hash, profile.backend_fixed_bytes);
    HashWord(&hash, profile.backend_bytes_per_shot);
  }
  if(profile.streaming_weights){HashString(&hash,"streaming-known-mass-cdf.v1");HashWord(&hash,profile.output_bits_per_shot);}
  plan.plan_fingerprint = hash;
  return plan;
}

}  // namespace sam::measurement
