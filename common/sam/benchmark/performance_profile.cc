#include "benchmark/performance_profile.h"

#include "contracts/sha256.h"
#include "platform/thread_launch_plan.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include <time.h>

namespace sam::benchmark {
namespace {

using nlohmann::ordered_json;

constexpr std::array<const char *,
                     static_cast<std::size_t>(NativeMpiOperation::kCount)>
    kNativeV2Names{{"allreduce",
                    "allgather",
                    "allgatherv",
                    "bcast",
                    "isend",
                    "irecv",
                    "waitall",
                    "waitsome",
                    "barrier",
                    "comm_dup",
                    "comm_split",
                    "comm_split_type",
                    "comm_free",
                    "comm_set_errhandler",
                    "file_open",
                    "file_set_errhandler",
                    "file_write_at",
                    "file_sync",
                    "file_close",
                    "comm_rank",
                    "comm_size",
                    "query_thread",
                    "comm_group",
                    "group_translate_ranks",
                    "group_free",
                    "get_processor_name",
                    "get_library_version",
                    "initialized",
                    "finalized",
                    "get_count",
                    "error_string",
                    "abort",
                    "alltoall"}};

constexpr std::array<const char *,
                     static_cast<std::size_t>(PerformanceRegion::kCount)>
    kRegionNames{{"runner_preparation",
                  "layer_compilation",
                  "layer_execution",
                  "layer_checkpoint",
                  "final_norm",
                  "final_checkpoint",
                  "pzgesvd_workspace_query",
                  "pzgesvd_factorization",
                  "pzgeqrf_workspace_query",
                  "pzgeqrf_factorization",
                  "pzgelqf_workspace_query",
                  "pzgelqf_factorization",
                  "pzgemm",
                  "runner_timing_reduction",
                  "profile_aggregation",
                  "checkpoint_plan_encode",
                  "checkpoint_payload_open",
                  "checkpoint_payload_write",
                  "checkpoint_payload_sync",
                  "checkpoint_checksum_readback",
                  "checkpoint_final_index_write",
                  "checkpoint_final_verification",
                  "checkpoint_rename",
                  "checkpoint_directory_sync",
                  "within_block_plan",
                  "within_block_pack",
                  "within_block_protocol",
                  "within_block_payload",
                  "within_block_unpack_validate",
                  "within_block_gate_arithmetic",
                  "within_block_local_tasks",
                  "within_block_candidate_allocation",
                  "within_block_candidate_validation",
                  "within_block_metadata",
                  "within_block_transaction",
                  "within_block_commit",
                  "svd_tensor_to_matrix",
                  "svd_provider_prepare",
                  "svd_input_conversion",
                  "svd_output_conversion",
                  "svd_retention",
                  "svd_left_inverse_redistribution",
                  "svd_right_inverse_redistribution",
                  "svd_slice_commit",
                  "norm_plan",
                  "norm_environment_distribution",
                  "norm_tensor_pack_transfer",
                  "norm_local_contraction",
                  "norm_partial_reduction",
                  "norm_final_verification",
                  "norm_schmidt",
                  "norm_scale_candidate",
                  "norm_commit",
                  "norm_post_commit_verification",
                  "redistribution_metadata",
                  "redistribution_payload",
                  "sam_job", "stage6", "runner", "measurement_product",
                  "final_job_publication", "stage6_publication",
                  "within_block_worker_arithmetic"}};

constexpr std::array<
    const char *,
    static_cast<std::size_t>(SemanticTransportOperation::kCount)>
    kSemanticNames{{"agree", "exchange", "exchange_fixed_words"}};

constexpr std::array<const char *, 7> kNativeV1Names{{
    "allreduce", "allgather", "bcast", "isend", "irecv", "waitall",
    "waitsome"}};

constexpr std::array<NativeMpiOperation, 7> kNativeV1Operations{{
    NativeMpiOperation::kAllreduce,
    NativeMpiOperation::kAllgather,
    NativeMpiOperation::kBcast,
    NativeMpiOperation::kIsend,
    NativeMpiOperation::kIrecv,
    NativeMpiOperation::kWaitall,
    NativeMpiOperation::kWaitsome,
}};

static_assert((kOperationKeyBucketCapacity &
               (kOperationKeyBucketCapacity - 1)) == 0,
              "operation-key capacity must be a power of two");
static_assert(sizeof(std::size_t) <= sizeof(std::uint64_t),
              "profile byte counters require size_t no wider than uint64_t");
static_assert(std::is_standard_layout_v<PerformanceProfileSnapshot>);
static_assert(std::is_trivially_copyable_v<PerformanceProfileSnapshot>);

[[noreturn]] void InvalidDecision(const std::string &message) {
  throw std::invalid_argument("thread decision authority: " + message);
}

void RequireOptionalSha256(const std::optional<std::string> &value,
                           const char *label) {
  if (!value.has_value()) return;
  try {
    if (sam::Sha256Hex(sam::ParseSha256Hex(*value)) != *value) {
      InvalidDecision(std::string(label) + " is not canonical SHA-256");
    }
  } catch (const std::invalid_argument &) {
    InvalidDecision(std::string(label) + " is not canonical SHA-256");
  }
}

const char *ModeName(const sam::platform::ThreadSelectionMode mode) {
  switch (mode) {
    case sam::platform::ThreadSelectionMode::kAuto:
      return "auto";
    case sam::platform::ThreadSelectionMode::kManual:
      return "manual";
  }
  InvalidDecision("selection mode is unsupported");
}

const char *StatusName(const sam::platform::ThreadSelectionStatus status) {
  switch (status) {
    case sam::platform::ThreadSelectionStatus::kQualified:
      return "qualified";
    case sam::platform::ThreadSelectionStatus::kManual:
      return "manual";
    case sam::platform::ThreadSelectionStatus::kSafeAffinityFallback:
      return "safe-affinity-fallback";
  }
  InvalidDecision("selection status is unsupported");
}

std::map<std::string, std::string> ExpectedThreadEnvironment(
    const std::size_t threads) {
  const std::string count = std::to_string(threads);
  return {{"OMP_NUM_THREADS", count},
          {"OMP_DYNAMIC", "FALSE"},
          {"OMP_PROC_BIND", "close"},
          {"OMP_PLACES", "cores"},
          {"OMP_MAX_ACTIVE_LEVELS", "1"},
          {"KML_BLAS_THREAD_TYPE", "OMP"},
          {"OPENBLAS_NUM_THREADS", count},
          {"MKL_NUM_THREADS", count}};
}

void ValidateDecision(const ThreadDecisionAuthorityInput &input) {
  const auto &selection = input.selection;
  if (input.affinity_cpu_count == 0 ||
      selection.budget.blas_threads == 0 ||
      selection.budget.blas_threads >= input.affinity_cpu_count ||
      input.process_grid[0] == 0 || input.process_grid[1] == 0 ||
      !input.local_affinity_disjoint || selection.selection_identity.empty() ||
      selection.reason.empty() ||
      input.environment !=
          ExpectedThreadEnvironment(selection.budget.blas_threads)) {
    InvalidDecision("verified decision facts are incomplete or inconsistent");
  }
  RequireOptionalSha256(input.affinity_layout_sha256,
                        "affinity_layout_sha256");
  RequireOptionalSha256(input.environment_profile_sha256,
                        "environment_profile_sha256");
  switch (selection.status) {
    case sam::platform::ThreadSelectionStatus::kQualified:
      if (selection.requested_mode !=
              sam::platform::ThreadSelectionMode::kAuto ||
          !selection.catalog_sha256.has_value() ||
          selection.manual_threads.has_value() ||
          selection.fallback_threads.has_value() ||
          !input.catalog_schema.has_value() ||
          !input.catalog_qualification_identity.has_value() ||
          (*input.catalog_schema !=
               "sam.thread-qualification-catalog.v1" &&
           *input.catalog_schema !=
               "sam.thread-qualification-catalog.v2")) {
        InvalidDecision("qualified provenance is inconsistent");
      }
      RequireOptionalSha256(selection.catalog_sha256, "catalog_sha256");
      RequireOptionalSha256(input.catalog_qualification_identity,
                            "catalog_qualification_identity");
      return;
    case sam::platform::ThreadSelectionStatus::kManual:
      if (selection.requested_mode !=
              sam::platform::ThreadSelectionMode::kManual ||
          selection.catalog_sha256.has_value() ||
          selection.manual_threads != selection.budget.blas_threads ||
          selection.fallback_threads.has_value() ||
          input.catalog_schema.has_value() ||
          input.catalog_qualification_identity.has_value()) {
        InvalidDecision("manual provenance is inconsistent");
      }
      return;
    case sam::platform::ThreadSelectionStatus::kSafeAffinityFallback:
      if (selection.requested_mode !=
              sam::platform::ThreadSelectionMode::kAuto ||
          selection.catalog_sha256.has_value() ||
          selection.manual_threads.has_value() ||
          selection.fallback_threads != 1 ||
          selection.budget.blas_threads != 1 ||
          input.catalog_schema.has_value() ||
          input.catalog_qualification_identity.has_value()) {
        InvalidDecision("fallback provenance is inconsistent");
      }
      return;
  }
  InvalidDecision("selection status is unsupported");
}

void SaturatingAdd(const std::uint64_t value, std::uint64_t *target,
                   std::uint64_t *overflowed) noexcept {
  if (value > std::numeric_limits<std::uint64_t>::max() - *target) {
    *target = std::numeric_limits<std::uint64_t>::max();
    *overflowed = 1;
    return;
  }
  *target += value;
}

void RecordCounter(ProfileCounter *counter, const std::uint64_t begin,
                   const std::uint64_t end,
                   const std::size_t outbound_bytes,
                   const std::size_t inbound_bytes,
                   std::uint64_t *overflowed) noexcept {
  if (begin == 0 || end == 0 || end <= begin) {
    *overflowed = 1;
    return;
  }
  SaturatingAdd(1, &counter->calls, overflowed);
  SaturatingAdd(static_cast<std::uint64_t>(outbound_bytes),
                &counter->outbound_bytes, overflowed);
  SaturatingAdd(static_cast<std::uint64_t>(inbound_bytes),
                &counter->inbound_bytes, overflowed);
  SaturatingAdd(end - begin, &counter->nanoseconds, overflowed);
}

void RecordCounterBatch(ProfileCounter *counter,
                        const std::size_t semantic_frame_count,
                        const std::uint64_t begin, const std::uint64_t end,
                        const std::size_t outbound_bytes,
                        const std::size_t inbound_bytes,
                        std::uint64_t *overflowed) noexcept {
  if (begin == 0 || end == 0 || end <= begin) {
    *overflowed = 1;
    return;
  }
  SaturatingAdd(static_cast<std::uint64_t>(semantic_frame_count),
                &counter->calls, overflowed);
  SaturatingAdd(static_cast<std::uint64_t>(outbound_bytes),
                &counter->outbound_bytes, overflowed);
  SaturatingAdd(static_cast<std::uint64_t>(inbound_bytes),
                &counter->inbound_bytes, overflowed);
  SaturatingAdd(end - begin, &counter->nanoseconds, overflowed);
}

std::size_t OperationKeyStart(const std::uint64_t event_id,
                              const std::uint64_t phase_ordinal) noexcept {
  std::uint64_t hash = event_id * UINT64_C(11400714819323198485);
  hash ^= phase_ordinal + UINT64_C(0x9e3779b97f4a7c15) + (hash << 6U) +
          (hash >> 2U);
  return static_cast<std::size_t>(
      hash & static_cast<std::uint64_t>(kOperationKeyBucketCapacity - 1));
}

OperationKeyProfileBucket *FindOrInsertOperationKey(
    PerformanceProfileSnapshot *snapshot, const std::uint64_t event_id,
    const std::uint64_t phase_ordinal) noexcept {
  if (snapshot->operation_key_detail_frozen == 1) return nullptr;
  const std::size_t start = OperationKeyStart(event_id, phase_ordinal);
  for (std::size_t offset = 0; offset < kOperationKeyBucketCapacity;
       ++offset) {
    auto &bucket = snapshot->operation_keys[
        (start + offset) & (kOperationKeyBucketCapacity - 1)];
    if (bucket.occupied == 0) {
      bucket.occupied = 1;
      bucket.event_id = event_id;
      bucket.phase_ordinal = phase_ordinal;
      return &bucket;
    }
    if (bucket.event_id == event_id &&
        bucket.phase_ordinal == phase_ordinal) {
      return &bucket;
    }
  }
  snapshot->overflowed = 1;
  snapshot->operation_key_detail_frozen = 1;
  return nullptr;
}

ordered_json CounterJson(const ProfileCounter &counter) {
  return {{"calls", counter.calls},
          {"outbound_bytes", counter.outbound_bytes},
          {"inbound_bytes", counter.inbound_bytes},
          {"nanoseconds", counter.nanoseconds}};
}

const char *KernelName(const std::uint64_t kind) {
  if (kind == static_cast<std::uint64_t>(KernelKind::kPzgesvd)) {
    return "pzgesvd";
  }
  throw std::invalid_argument("performance profile kernel kind is invalid");
}

ordered_json KernelObservationJson(
    const KernelProfileObservation &observation) {
  return {{"kind", KernelName(observation.kind)},
          {"rows", observation.rows},
          {"columns", observation.columns},
          {"process_grid",
           ordered_json::array(
               {observation.process_rows, observation.process_columns})},
          {"tile_shape",
           ordered_json::array(
               {observation.tile_rows, observation.tile_columns})},
          {"nanoseconds", observation.nanoseconds}};
}

template <std::size_t Size>
ordered_json NamedCountersJson(
    const std::array<ProfileCounter, Size> &counters,
    const std::array<const char *, Size> &names) {
  ordered_json result = ordered_json::object();
  for (std::size_t index = 0; index < Size; ++index) {
    result[names[index]] = CounterJson(counters[index]);
  }
  return result;
}

template <class Snapshot>
std::array<ProfileCounter, kNativeV1Operations.size()> NativeV1Counters(
    const Snapshot &snapshot) noexcept {
  std::array<ProfileCounter, kNativeV1Operations.size()> counters{};
  for (std::size_t index = 0; index < counters.size(); ++index) {
    counters[index] = snapshot.native_mpi.at(
        static_cast<std::size_t>(kNativeV1Operations[index]));
  }
  return counters;
}

template <class Snapshot>
ordered_json NativeV1CountersJson(
    const Snapshot &snapshot) {
  return NamedCountersJson(NativeV1Counters(snapshot), kNativeV1Names);
}

void AddSummaryValue(const std::uint64_t value, std::uint64_t *sum,
                     bool *overflowed) noexcept {
  if (value > std::numeric_limits<std::uint64_t>::max() - *sum) {
    *sum = std::numeric_limits<std::uint64_t>::max();
    *overflowed = true;
    return;
  }
  *sum += value;
}

template <std::size_t Size, class Snapshot, class SelectCounters>
ordered_json SummaryJson(
    const std::vector<Snapshot> &snapshots,
    const std::array<const char *, Size> &names, SelectCounters select) {
  ordered_json result = ordered_json::object();
  for (std::size_t index = 0; index < Size; ++index) {
    std::uint64_t calls = 0;
    std::uint64_t outbound = 0;
    std::uint64_t inbound = 0;
    std::uint64_t nanoseconds = 0;
    std::uint64_t minimum = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t maximum = 0;
    std::uint64_t rank_with_maximum = 0;
    long double exact_nanoseconds = 0.0L;
    bool overflowed = false;
    for (const auto &snapshot : snapshots) {
      const auto &counters = select(snapshot);
      const auto &counter = counters.at(index);
      AddSummaryValue(counter.calls, &calls, &overflowed);
      AddSummaryValue(counter.outbound_bytes, &outbound, &overflowed);
      AddSummaryValue(counter.inbound_bytes, &inbound, &overflowed);
      AddSummaryValue(counter.nanoseconds, &nanoseconds, &overflowed);
      exact_nanoseconds += static_cast<long double>(counter.nanoseconds);
      minimum = std::min(minimum, counter.nanoseconds);
      if (counter.nanoseconds > maximum) {
        maximum = counter.nanoseconds;
        rank_with_maximum = snapshot.logical_rank;
      }
    }
    const long double exact_mean =
        exact_nanoseconds / static_cast<long double>(snapshots.size());
    const double mean = static_cast<double>(exact_mean);
    const double imbalance =
        exact_mean == 0.0L
            ? 0.0
            : static_cast<double>(static_cast<long double>(maximum) /
                                  exact_mean);
    if (!std::isfinite(mean) || !std::isfinite(imbalance)) {
      throw std::invalid_argument("performance profile summary is nonfinite");
    }
    result[names[index]] = {
        {"calls_total", calls},
        {"outbound_bytes_total", outbound},
        {"inbound_bytes_total", inbound},
        {"rank_sum_nanoseconds", nanoseconds},
        {"rank_min_nanoseconds", minimum},
        {"rank_max_nanoseconds", maximum},
        {"rank_mean_nanoseconds", mean},
        {"rank_max_over_mean", imbalance},
        {"rank_with_max_nanoseconds", rank_with_maximum},
        {"summary_overflowed", overflowed}};
  }
  return result;
}

template <class Snapshot>
ordered_json KernelSummaryJson(
    const std::vector<Snapshot> &snapshots) {
  using Geometry =
      std::tuple<std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                 std::uint64_t, std::uint64_t, std::uint64_t>;
  struct Aggregate final {
    std::vector<std::uint64_t> calls;
    std::vector<std::uint64_t> nanoseconds;
    bool overflowed = false;
  };
  std::map<Geometry, Aggregate> groups;
  for (const auto &snapshot : snapshots) {
    for (std::size_t index = 0;
         index < static_cast<std::size_t>(snapshot.kernel_observation_count);
         ++index) {
      const auto &observation = snapshot.kernel_observations.at(index);
      const Geometry geometry{
          observation.kind,          observation.rows,
          observation.columns,       observation.process_rows,
          observation.process_columns, observation.tile_rows,
          observation.tile_columns};
      auto [entry, inserted] = groups.try_emplace(geometry);
      if (inserted) {
        entry->second.calls.assign(snapshots.size(), 0);
        entry->second.nanoseconds.assign(snapshots.size(), 0);
      }
      const auto rank = static_cast<std::size_t>(snapshot.logical_rank);
      std::uint64_t local_overflow = 0;
      SaturatingAdd(1, &entry->second.calls.at(rank), &local_overflow);
      SaturatingAdd(observation.nanoseconds,
                    &entry->second.nanoseconds.at(rank), &local_overflow);
      entry->second.overflowed =
          entry->second.overflowed || local_overflow == 1;
    }
  }

  ordered_json result = ordered_json::array();
  for (const auto &[geometry, aggregate] : groups) {
    const auto &[kind, rows, columns, process_rows, process_columns,
                 tile_rows, tile_columns] = geometry;
    std::uint64_t calls = 0;
    std::uint64_t nanoseconds = 0;
    std::uint64_t minimum = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t maximum = 0;
    std::uint64_t rank_with_maximum = 0;
    long double exact_nanoseconds = 0.0L;
    bool overflowed = aggregate.overflowed;
    for (std::size_t rank = 0; rank < snapshots.size(); ++rank) {
      AddSummaryValue(aggregate.calls.at(rank), &calls, &overflowed);
      AddSummaryValue(aggregate.nanoseconds.at(rank), &nanoseconds,
                      &overflowed);
      exact_nanoseconds +=
          static_cast<long double>(aggregate.nanoseconds.at(rank));
      minimum = std::min(minimum, aggregate.nanoseconds.at(rank));
      if (aggregate.nanoseconds.at(rank) > maximum) {
        maximum = aggregate.nanoseconds.at(rank);
        rank_with_maximum = rank;
      }
    }
    const auto exact_mean =
        exact_nanoseconds / static_cast<long double>(snapshots.size());
    const double mean = static_cast<double>(exact_mean);
    const double imbalance =
        exact_mean == 0.0L
            ? 0.0
            : static_cast<double>(static_cast<long double>(maximum) /
                                  exact_mean);
    if (!std::isfinite(mean) || !std::isfinite(imbalance)) {
      throw std::invalid_argument(
          "performance profile kernel summary is nonfinite");
    }
    result.push_back(
        {{"kind", KernelName(kind)},
         {"rows", rows},
         {"columns", columns},
         {"process_grid", ordered_json::array({process_rows, process_columns})},
         {"tile_shape", ordered_json::array({tile_rows, tile_columns})},
         {"calls_total", calls},
         {"rank_sum_nanoseconds", nanoseconds},
         {"rank_min_nanoseconds", minimum},
         {"rank_max_nanoseconds", maximum},
         {"rank_mean_nanoseconds", mean},
         {"rank_max_over_mean", imbalance},
         {"rank_with_max_nanoseconds", rank_with_maximum},
         {"summary_overflowed", overflowed}});
  }
  return result;
}

void ValidateSnapshot(const PerformanceProfileSnapshot &snapshot,
                      const std::size_t expected_size,
                      const std::uint64_t expected_group_fingerprint) {
  if (snapshot.logical_size != expected_size ||
      snapshot.logical_rank >= expected_size || snapshot.overflowed > 1 ||
      snapshot.operation_key_detail_frozen > 1 ||
      snapshot.non_detail_overflowed > 1 ||
      (snapshot.non_detail_overflowed == 1 && snapshot.overflowed != 1) ||
      (snapshot.operation_key_detail_frozen == 1 &&
       snapshot.overflowed != 1) ||
      snapshot.process_group_fingerprint == 0 ||
      snapshot.process_group_fingerprint != expected_group_fingerprint) {
    throw std::invalid_argument(
        "performance profile rank identity is inconsistent");
  }
  std::set<std::pair<std::uint64_t, std::uint64_t>> keys;
  for (const auto &bucket : snapshot.operation_keys) {
    if (bucket.occupied > 1) {
      throw std::invalid_argument(
          "performance profile operation-key occupancy is invalid");
    }
    if (bucket.occupied == 0) continue;
    if (!keys.emplace(bucket.event_id, bucket.phase_ordinal).second) {
      throw std::invalid_argument(
          "performance profile operation key is duplicated");
    }
  }
  if (snapshot.operation_key_detail_frozen == 1 &&
      keys.size() != kOperationKeyBucketCapacity) {
    throw std::invalid_argument(
        "frozen performance profile operation-key detail is incomplete");
  }
  if (snapshot.kernel_observation_count > kKernelObservationCapacity) {
    throw std::invalid_argument(
        "performance profile kernel observation count is invalid");
  }
  for (std::size_t index = 0;
       index < static_cast<std::size_t>(snapshot.kernel_observation_count);
       ++index) {
    const auto &observation = snapshot.kernel_observations.at(index);
    if (observation.kind >= static_cast<std::uint64_t>(KernelKind::kCount) ||
        observation.rows == 0 || observation.columns == 0 ||
        observation.process_rows == 0 || observation.process_columns == 0 ||
        observation.tile_rows == 0 || observation.tile_columns == 0) {
      throw std::invalid_argument(
          "performance profile kernel observation is invalid");
    }
  }
}

ordered_json RankJson(const PerformanceProfileSnapshot &snapshot) {
  std::vector<const OperationKeyProfileBucket *> keys;
  keys.reserve(kOperationKeyBucketCapacity);
  for (const auto &bucket : snapshot.operation_keys) {
    if (bucket.occupied == 1) keys.push_back(&bucket);
  }
  std::sort(keys.begin(), keys.end(), [](const auto *left, const auto *right) {
    return std::pair(left->event_id, left->phase_ordinal) <
           std::pair(right->event_id, right->phase_ordinal);
  });
  ordered_json operation_keys = ordered_json::array();
  for (const auto *bucket : keys) {
    operation_keys.push_back(
        {{"event_id", bucket->event_id},
         {"phase_ordinal", bucket->phase_ordinal},
         {"operations",
          NamedCountersJson(bucket->operations, kSemanticNames)}});
  }
  ordered_json kernel_observations = ordered_json::array();
  for (std::size_t index = 0;
       index < static_cast<std::size_t>(snapshot.kernel_observation_count);
       ++index) {
    kernel_observations.push_back(
        KernelObservationJson(snapshot.kernel_observations.at(index)));
  }
  return {
      {"logical_rank", snapshot.logical_rank},
      {"logical_size", snapshot.logical_size},
      {"process_group_fingerprint", snapshot.process_group_fingerprint},
      {"affinity_cpu_count", snapshot.affinity_cpu_count},
      {"overflowed", snapshot.overflowed == 1},
      {"regions", NamedCountersJson(snapshot.regions, kRegionNames)},
      {"semantic_transport",
       NamedCountersJson(snapshot.semantic_transport, kSemanticNames)},
      {"native_mpi", NativeV1CountersJson(snapshot)},
      {"operation_keys", std::move(operation_keys)},
      {"kernel_observations", std::move(kernel_observations)}};
}

}  // namespace

const char *NativeMpiOperationName(NativeMpiOperation operation) noexcept {
  const auto index = static_cast<std::size_t>(operation);
  return index < kNativeV2Names.size() ? kNativeV2Names[index] : "unknown";
}

template <class Snapshot>
ordered_json RankPerformanceCountersJson(
    const Snapshot &snapshot) {
  if (snapshot.kernel_observation_count > kKernelObservationCapacity)
    throw std::invalid_argument("invalid kernel observation count");
  auto kernels = ordered_json::array();
  for (std::size_t i = 0; i < snapshot.kernel_observation_count; ++i)
    kernels.push_back(KernelObservationJson(snapshot.kernel_observations[i]));
  auto native = ordered_json::object();
  for (std::size_t i = 0; i < snapshot.native_mpi.size(); ++i) {
    auto counter = CounterJson(snapshot.native_mpi[i]);
    const bool unavailable = snapshot.native_mpi_logical_payload_state[i] ==
                             LogicalPayloadState::kUnavailable;
    if (unavailable) {
      counter["outbound_bytes"] = nullptr;
      counter["inbound_bytes"] = nullptr;
    }
    counter["payload_state"] =
        static_cast<unsigned>(snapshot.native_mpi_logical_payload_state[i]);
    counter["payload_unavailable_reason"] =
        static_cast<unsigned>(snapshot.native_mpi_logical_payload_unavailable_reason[i]);
    native[NativeMpiOperationName(static_cast<NativeMpiOperation>(i))] =
        std::move(counter);
  }
  return {{"logical_rank", snapshot.logical_rank},
          {"logical_size", snapshot.logical_size},
          {"process_group_fingerprint", snapshot.process_group_fingerprint},
          {"affinity_cpu_count", snapshot.affinity_cpu_count},
          {"overflowed", snapshot.overflowed != 0},
          {"regions", NamedCountersJson(snapshot.regions, kRegionNames)},
          {"semantic_transport", NamedCountersJson(snapshot.semantic_transport, kSemanticNames)},
          {"native_mpi_all", std::move(native)},
          {"kernel_observations", std::move(kernels)},
          {"event_key_details", "retained_in_final_profile_receipt"}};
}

ordered_json BuildRankPerformanceCountersJson(const PerformanceProfileSnapshot &snapshot) {
  auto result = RankPerformanceCountersJson(snapshot);
  result["non_detail_overflowed"] = snapshot.non_detail_overflowed != 0;
  return result;
}

PerformanceProfileSummary SummarizePerformanceProfile(
    const PerformanceProfileSnapshot &snapshot, std::uint64_t detail_bytes,
    const std::string &digest, std::uint64_t generation) {
  ValidateSnapshot(snapshot, snapshot.logical_size, snapshot.process_group_fingerprint);
  if (snapshot.logical_size == 0 || detail_bytes == 0)
    throw std::invalid_argument("compact profile detail is absent");
  PerformanceProfileSummary result{};
  result.logical_rank = snapshot.logical_rank;
  result.logical_size = snapshot.logical_size;
  result.process_group_fingerprint = snapshot.process_group_fingerprint;
  result.affinity_cpu_count = snapshot.affinity_cpu_count;
  result.overflowed = snapshot.overflowed;
  result.regions = snapshot.regions;
  result.semantic_transport = snapshot.semantic_transport;
  result.native_mpi = snapshot.native_mpi;
  result.native_mpi_logical_payload_state = snapshot.native_mpi_logical_payload_state;
  result.native_mpi_logical_payload_unavailable_reason = snapshot.native_mpi_logical_payload_unavailable_reason;
  result.kernel_observation_count = snapshot.kernel_observation_count;
  result.kernel_observations = snapshot.kernel_observations;

  result.state_generation = generation;
  result.detail_bytes = detail_bytes;
  result.detail_sha256 = sam::ParseSha256Hex(digest);
  for (const auto &bucket : snapshot.operation_keys) result.operation_key_count += bucket.occupied;
  return result;
}

std::string PerformanceProfileDetailFilename(std::uint64_t rank) {
  auto number = std::to_string(rank);
  return "profile-rank-" + std::string(number.size() < 6 ? 6 - number.size() : 0, '0') + number + ".json";
}

ordered_json BuildRankPerformanceDetailJson(const PerformanceProfileSnapshot &snapshot,
    std::uint64_t job, const std::string &circuit, std::uint64_t generation) {
  ValidateSnapshot(snapshot, snapshot.logical_size, snapshot.process_group_fingerprint);
  if (job == 0 || circuit.empty()) throw std::invalid_argument("invalid rank detail identity");
  auto rank = RankPerformanceCountersJson(snapshot);
  rank["event_key_details"] = "rank_local_sparse_nonzero_operations";
  auto keys = ordered_json::array();
  std::vector<const OperationKeyProfileBucket *> ordered;
  for (const auto &bucket : snapshot.operation_keys) if (bucket.occupied) ordered.push_back(&bucket);
  std::sort(ordered.begin(), ordered.end(), [](const auto *a, const auto *b) {
    return std::tie(a->event_id, a->phase_ordinal) < std::tie(b->event_id, b->phase_ordinal);
  });
  for (const auto *bucket : ordered) {
    auto operations = ordered_json::object();
    for (std::size_t i = 0; i < bucket->operations.size(); ++i) {
      const auto &c = bucket->operations[i];
      if (c.calls || c.outbound_bytes || c.inbound_bytes || c.nanoseconds)
        operations[kSemanticNames[i]] = CounterJson(c);
    }
    keys.push_back({{"event_id", bucket->event_id}, {"phase_ordinal", bucket->phase_ordinal},
                    {"operations", std::move(operations)}});
  }
  rank["operation_keys"] = std::move(keys);
  return {{"schema", "sam.performance_rank_detail.v1"}, {"job_fingerprint", job},
          {"circuit_fingerprint", circuit}, {"state_generation", generation},
          {"omitted_operation_counters_are_zero", true}, {"rank", std::move(rank)}};
}

void ValidateRankPerformanceDetailJson(const ordered_json &detail,
    const PerformanceProfileSummary &summary, std::uint64_t job, const std::string &circuit) {
  try {
    if (detail.at("schema") != "sam.performance_rank_detail.v1" ||
        detail.at("job_fingerprint") != job || detail.at("circuit_fingerprint") != circuit ||
        detail.at("state_generation") != summary.state_generation ||
        detail.at("omitted_operation_counters_are_zero") != true)
      throw std::invalid_argument("rank detail identity differs");
    auto rank = detail.at("rank");
    const auto keys = rank.at("operation_keys");
    rank.erase("operation_keys");
    auto expected = RankPerformanceCountersJson(summary);
    expected["event_key_details"] = "rank_local_sparse_nonzero_operations";
    if (nlohmann::json(rank) != nlohmann::json(expected) || !keys.is_array() || keys.size() != summary.operation_key_count)
      throw std::invalid_argument("rank detail totals or completeness differ");
    std::optional<std::pair<std::uint64_t,std::uint64_t>> previous;
    std::array<ProfileCounter, static_cast<std::size_t>(SemanticTransportOperation::kCount)> totals{};
    std::uint64_t saturated = 0;
    for (const auto &key : keys) {
      if (!key.at("event_id").is_number_unsigned() || !key.at("phase_ordinal").is_number_unsigned())
        throw std::invalid_argument("rank detail key is invalid");
      const auto identity = std::make_pair(key.at("event_id").get<std::uint64_t>(), key.at("phase_ordinal").get<std::uint64_t>());
      if (previous && *previous >= identity) throw std::invalid_argument("rank detail keys are duplicated or unordered");
      previous = identity;
      const auto &ops = key.at("operations");
      if (!ops.is_object()) throw std::invalid_argument("rank detail operation counters invalid");
      for (auto it=ops.begin(); it!=ops.end(); ++it) {
        const auto found = std::find(kSemanticNames.begin(), kSemanticNames.end(), it.key());
        if (found == kSemanticNames.end()) throw std::invalid_argument("unknown rank detail operation");
        auto &counter = totals[static_cast<std::size_t>(found-kSemanticNames.begin())];
        auto field = [&](const char *name) {
          const auto &value = it.value().at(name);
          if (!value.is_number_unsigned()) throw std::invalid_argument("invalid rank detail counter");
          return value.get<std::uint64_t>();
        };
        SaturatingAdd(field("calls"), &counter.calls, &saturated);
        SaturatingAdd(field("outbound_bytes"), &counter.outbound_bytes, &saturated);
        SaturatingAdd(field("inbound_bytes"), &counter.inbound_bytes, &saturated);
        SaturatingAdd(field("nanoseconds"), &counter.nanoseconds, &saturated);
      }
    }
    if (summary.overflowed == 0 && (saturated || NamedCountersJson(totals, kSemanticNames) != expected.at("semantic_transport")))
      throw std::invalid_argument("rank detail sparse counters do not reconcile with totals");
  } catch (const ordered_json::exception &e) {
    throw std::invalid_argument(std::string("invalid rank detail: ")+e.what());
  }
}

namespace {
PerformanceProfileSummary ParseCompactProfileSummary(const ordered_json &profile,
    std::size_t logical_rank) {
  try {
    if (profile.at("schema") != "sam.performance_profile.v3" ||
        profile.at("rank_count") != profile.at("ranks").size() ||
        profile.at("rank_count") != profile.at("details").size())
      throw std::invalid_argument("compact profile rank set is incomplete");
    const auto &rank = profile.at("ranks").at(logical_rank);
    const auto &receipt = profile.at("details").at(logical_rank);
    PerformanceProfileSummary summary{};
    auto uint = [](const ordered_json &v) {
      if (!v.is_number_unsigned()) throw std::invalid_argument("compact profile integer invalid");
      return v.get<std::uint64_t>();
    };
    summary.logical_rank = uint(rank.at("logical_rank"));
    summary.logical_size = uint(rank.at("logical_size"));
    summary.process_group_fingerprint = uint(rank.at("process_group_fingerprint"));
    summary.affinity_cpu_count = uint(rank.at("affinity_cpu_count"));
    summary.overflowed = rank.at("overflowed").get<bool>() ? 1 : 0;
    summary.state_generation = uint(profile.at("state_generation"));
    summary.operation_key_count = uint(receipt.at("operation_key_count"));
    summary.detail_bytes = uint(receipt.at("bytes"));
    summary.detail_sha256 = sam::ParseSha256Hex(receipt.at("sha256").get<std::string>());
    if (summary.logical_rank != logical_rank || receipt.at("logical_rank") != logical_rank ||
        summary.logical_size != profile.at("rank_count") || summary.detail_bytes == 0 ||
        receipt.at("relative_path") != PerformanceProfileDetailFilename(logical_rank) ||
        receipt.at("complete") != (summary.overflowed == 0))
      throw std::invalid_argument("compact profile detail receipt invalid");
    auto counter = [&](const ordered_json &c) {
      return ProfileCounter{uint(c.at("calls")), c.at("outbound_bytes").is_null()?0:uint(c.at("outbound_bytes")),
          c.at("inbound_bytes").is_null()?0:uint(c.at("inbound_bytes")), uint(c.at("nanoseconds"))};
    };
    for (std::size_t i=0;i<summary.regions.size();++i) summary.regions[i]=counter(rank.at("regions").at(kRegionNames[i]));
    for (std::size_t i=0;i<summary.semantic_transport.size();++i) summary.semantic_transport[i]=counter(rank.at("semantic_transport").at(kSemanticNames[i]));
    for (std::size_t i=0;i<summary.native_mpi.size();++i) {
      const auto &c=rank.at("native_mpi_all").at(kNativeV2Names[i]);
      summary.native_mpi[i]=counter(c);
      auto state=uint(c.at("payload_state")), reason=uint(c.at("payload_unavailable_reason"));
      if (state>static_cast<unsigned>(LogicalPayloadState::kUnavailable) || reason>static_cast<unsigned>(UnavailableReason::kNotApplicable))
        throw std::invalid_argument("compact profile payload observation state invalid");
      summary.native_mpi_logical_payload_state[i]=static_cast<LogicalPayloadState>(state);
      summary.native_mpi_logical_payload_unavailable_reason[i]=static_cast<UnavailableReason>(reason);
    }
    // v1 columns retain observed partial byte counts even when the v2 total
    // is unavailable. Preserve those values when rebuilding the global row.
    for (std::size_t i = 0; i < kNativeV1Operations.size(); ++i) {
      const auto index = static_cast<std::size_t>(kNativeV1Operations[i]);
      const auto legacy = counter(rank.at("native_mpi").at(kNativeV1Names[i]));
      if (legacy.calls != summary.native_mpi[index].calls ||
          legacy.nanoseconds != summary.native_mpi[index].nanoseconds) {
        throw std::invalid_argument("compact legacy/native counter disagreement");
      }
      if (summary.native_mpi_logical_payload_state[index] == LogicalPayloadState::kUnavailable) {
        summary.native_mpi[index].outbound_bytes = legacy.outbound_bytes;
        summary.native_mpi[index].inbound_bytes = legacy.inbound_bytes;
      }
    }
    const auto &kernels=rank.at("kernel_observations");
    if (!kernels.is_array() || kernels.size()>kKernelObservationCapacity) throw std::invalid_argument("compact kernel count invalid");
    summary.kernel_observation_count=kernels.size();
    for (std::size_t i=0;i<kernels.size();++i) {
      const auto &k=kernels.at(i);
      if (k.at("kind") != KernelName(0)) throw std::invalid_argument("compact kernel kind invalid");
      summary.kernel_observations[i]={0,uint(k.at("rows")),uint(k.at("columns")),
          uint(k.at("process_grid").at(0)),uint(k.at("process_grid").at(1)),
          uint(k.at("tile_shape").at(0)),uint(k.at("tile_shape").at(1)),uint(k.at("nanoseconds"))};
    }
    return summary;
  } catch (const ordered_json::exception &e) {
    throw std::invalid_argument(std::string("invalid compact profile detail receipt: ")+e.what());
  }
}

}  // namespace

void ValidatePerformanceProfileDetailJson(const ordered_json &profile,
    const ordered_json &detail, std::size_t logical_rank) {
  const auto summary = ParseCompactProfileSummary(profile, logical_rank);
  ValidateRankPerformanceDetailJson(detail, summary,
      profile.at("job_fingerprint").get<std::uint64_t>(),
      profile.at("circuit_fingerprint").get<std::string>());
}

ordered_json BuildCompactPerformanceProfileJson(const std::vector<PerformanceProfileSummary> &summaries,
    std::uint64_t job, const std::string &circuit, std::optional<ordered_json> decision) {
  if (summaries.empty() || job == 0 || circuit.empty()) throw std::invalid_argument("compact profile identity invalid");
  auto ordered = summaries;
  std::sort(ordered.begin(), ordered.end(), [](const auto &a, const auto &b) { return a.logical_rank < b.logical_rank; });
  auto ranks = ordered_json::array(), details = ordered_json::array();
  bool overflowed = false;
  for (std::size_t i=0; i<ordered.size(); ++i) {
    const auto &rank = ordered[i];
    if (rank.logical_rank != i || rank.logical_size != ordered.size() || rank.overflowed > 1 ||
        rank.process_group_fingerprint == 0 || rank.process_group_fingerprint != ordered.front().process_group_fingerprint ||
        rank.state_generation != ordered.front().state_generation || rank.detail_bytes == 0 ||
        rank.operation_key_count > kOperationKeyBucketCapacity || rank.kernel_observation_count > kKernelObservationCapacity)
      throw std::invalid_argument("compact profile ranks are incomplete or inconsistent");
    overflowed = overflowed || rank.overflowed != 0;
    auto counters = RankPerformanceCountersJson(rank);
    counters["native_mpi"] = NativeV1CountersJson(rank);
    counters["event_key_details"] = PerformanceProfileDetailFilename(rank.logical_rank);
    ranks.push_back(std::move(counters));
    details.push_back({{"logical_rank", rank.logical_rank}, {"relative_path", PerformanceProfileDetailFilename(rank.logical_rank)},
        {"bytes", rank.detail_bytes}, {"sha256", sam::Sha256Hex(rank.detail_sha256)},
        {"operation_key_count", rank.operation_key_count}, {"complete", rank.overflowed == 0}});
  }
  auto summary = ordered_json{
      {"regions", SummaryJson(ordered, kRegionNames, [](const auto &s)->const auto& { return s.regions; })},
      {"semantic_transport", SummaryJson(ordered, kSemanticNames, [](const auto &s)->const auto& { return s.semantic_transport; })},
      {"native_mpi", SummaryJson(ordered, kNativeV1Names, [](const auto &s) { return NativeV1Counters(s); })},
      {"native_mpi_all", SummaryJson(ordered, kNativeV2Names, [](const auto &s) {
        auto counters = s.native_mpi;
        for (std::size_t i = 0; i < counters.size(); ++i) {
          if (s.native_mpi_logical_payload_state[i] == LogicalPayloadState::kUnavailable) {
            counters[i].outbound_bytes = counters[i].inbound_bytes = 0;
          }
        }
        return counters;
      })},
      {"kernel_observations", KernelSummaryJson(ordered)}};
  for (std::size_t op=0; op<kNativeV2Names.size(); ++op) {
    const bool unavailable = std::any_of(ordered.begin(), ordered.end(), [op](const auto &r) {
      return r.native_mpi_logical_payload_state[op] == LogicalPayloadState::kUnavailable;
    });
    if (unavailable) {
      summary["native_mpi_all"][kNativeV2Names[op]]["outbound_bytes_total"] = nullptr;
      summary["native_mpi_all"][kNativeV2Names[op]]["inbound_bytes_total"] = nullptr;
    }
  }
  ordered_json result{{"schema", "sam.performance_profile.v3"}, {"job_fingerprint", job},
      {"circuit_fingerprint", circuit}, {"state_generation", ordered.front().state_generation},
      {"rank_count", ordered.size()}, {"overflowed", overflowed}, {"ranks", std::move(ranks)},
      {"summary", std::move(summary)}, {"details", std::move(details)}};
  if (decision) result["thread_decision"] = std::move(*decision);
  return result;
}

void ValidateCompactPerformanceProfileJson(const ordered_json &profile) {
  try {
    if (!profile.at("ranks").is_array() || profile.at("ranks").empty()) {
      throw std::invalid_argument("compact profile ranks are absent");
    }
    std::vector<PerformanceProfileSummary> summaries;
    summaries.reserve(profile.at("ranks").size());
    for (std::size_t rank = 0; rank < profile.at("ranks").size(); ++rank)
      summaries.push_back(ParseCompactProfileSummary(profile, rank));
    std::optional<ordered_json> decision;
    if (profile.contains("thread_decision")) decision = profile.at("thread_decision");
    auto expected = BuildCompactPerformanceProfileJson(summaries,
        profile.at("job_fingerprint").get<std::uint64_t>(),
        profile.at("circuit_fingerprint").get<std::string>(), std::move(decision));
    if (profile.contains("snapshot_boundary")) {
      expected["snapshot_boundary"] = "after runner and timing reduction; before rank-detail writing, profile aggregation, Stage6 publication, measurement and final job publication; post-finalize rank receipts contain complete lifetime timings";
    }
    if (profile.contains("aggregation")) {
      expected["aggregation"] = {{"collective", "MPI_Allgather"}, {"collective_calls", 1},
          {"publication_success_agreement_calls", 2},
          {"snapshot_bytes_per_rank", sizeof(PerformanceProfileSummary)},
          {"received_bytes_per_rank", summaries.size() * sizeof(PerformanceProfileSummary)},
          {"timing_observed", false},
          {"timing_omission_reason", "one collective cannot publish its post-call per-rank durations"}};
    }
    // Object order is not semantic; arrays (rank order and event order) are.
    if (nlohmann::json(profile) != nlohmann::json(expected))
      throw std::invalid_argument("compact global aggregates or schema differ from rank receipts");
  } catch (const ordered_json::exception &e) {
    throw std::invalid_argument(std::string("invalid compact global profile: ") + e.what());
  }
}

ordered_json BuildThreadDecisionAuthorityJson(
    const ThreadDecisionAuthorityInput &input) {
  ValidateDecision(input);
  const auto &selection = input.selection;
  ordered_json value = ordered_json::object();
  value["schema"] = "sam.thread-decision-authority.v1";
  value["requested_mode"] = ModeName(selection.requested_mode);
  value["status"] = StatusName(selection.status);
  value["label"] = sam::platform::HumanThreadSelectionLabel(selection);
  value["selection_identity"] = selection.selection_identity;
  value["reason"] = selection.reason;
  value["blas_threads"] = selection.budget.blas_threads;
  value["panel_compute_workers"] =
      selection.budget.panel_compute_workers;
  value["fully_local_workers"] = selection.budget.fully_local_workers;
  value["progress_threads"] = selection.budget.progress_threads;
  value["manual_threads"] = nullptr;
  if (selection.manual_threads.has_value()) {
    value["manual_threads"] = *selection.manual_threads;
  }
  value["fallback_threads"] = nullptr;
  if (selection.fallback_threads.has_value()) {
    value["fallback_threads"] = *selection.fallback_threads;
  }
  value["catalog_schema"] = nullptr;
  if (input.catalog_schema.has_value()) {
    value["catalog_schema"] = *input.catalog_schema;
  }
  value["catalog_sha256"] = nullptr;
  if (selection.catalog_sha256.has_value()) {
    value["catalog_sha256"] = *selection.catalog_sha256;
  }
  value["catalog_qualification_identity"] = nullptr;
  if (input.catalog_qualification_identity.has_value()) {
    value["catalog_qualification_identity"] =
        *input.catalog_qualification_identity;
  }
  value["environment_profile_sha256"] = nullptr;
  if (input.environment_profile_sha256.has_value()) {
    value["environment_profile_sha256"] =
        *input.environment_profile_sha256;
  }
  value["affinity_cpu_count"] = input.affinity_cpu_count;
  value["local_affinity_disjoint"] = input.local_affinity_disjoint;
  value["affinity_layout_sha256"] = nullptr;
  if (input.affinity_layout_sha256.has_value()) {
    value["affinity_layout_sha256"] = *input.affinity_layout_sha256;
  }
  value["process_grid"] = ordered_json::array(
      {input.process_grid[0], input.process_grid[1]});
  value["environment"] = ordered_json::object();
  for (const auto &[name, environment_value] : input.environment) {
    value["environment"][name] = environment_value;
  }
  return value;
}

MpiCallClass MpiCallClassForOperation(
    const NativeMpiOperation operation) noexcept {
  switch (operation) {
    case NativeMpiOperation::kAllreduce:
    case NativeMpiOperation::kAlltoall:
    case NativeMpiOperation::kAllgather:
    case NativeMpiOperation::kAllgatherv:
    case NativeMpiOperation::kBcast:
      return MpiCallClass::kBlockingCollective;
    case NativeMpiOperation::kIsend:
    case NativeMpiOperation::kIrecv:
      return MpiCallClass::kNonblockingInitiation;
    case NativeMpiOperation::kWaitall:
    case NativeMpiOperation::kWaitsome:
    case NativeMpiOperation::kBarrier:
      return MpiCallClass::kExplicitWaitOrBarrier;
    case NativeMpiOperation::kCommDup:
    case NativeMpiOperation::kCommSplit:
    case NativeMpiOperation::kCommSplitType:
    case NativeMpiOperation::kCommFree:
    case NativeMpiOperation::kCommRank:
    case NativeMpiOperation::kCommSize:
    case NativeMpiOperation::kCommGroup:
    case NativeMpiOperation::kGroupTranslateRanks:
    case NativeMpiOperation::kGroupFree:
      return MpiCallClass::kCommunicatorManagement;
    case NativeMpiOperation::kFileOpen:
    case NativeMpiOperation::kFileWriteAt:
    case NativeMpiOperation::kFileSync:
    case NativeMpiOperation::kFileClose:
      return MpiCallClass::kFileIo;
    case NativeMpiOperation::kQueryThread:
    case NativeMpiOperation::kCommSetErrhandler:
    case NativeMpiOperation::kFileSetErrhandler:
    case NativeMpiOperation::kGetProcessorName:
    case NativeMpiOperation::kGetLibraryVersion:
    case NativeMpiOperation::kInitialized:
    case NativeMpiOperation::kFinalized:
    case NativeMpiOperation::kGetCount:
    case NativeMpiOperation::kErrorString:
    case NativeMpiOperation::kAbort:
    case NativeMpiOperation::kCount:
      return MpiCallClass::kRuntimeControl;
  }
  return MpiCallClass::kRuntimeControl;
}

ExclusiveActivityCategory ExclusiveCategoryForMpiCall(
    const MpiCallClass call_class) noexcept {
  switch (call_class) {
    case MpiCallClass::kBlockingCollective:
      return ExclusiveActivityCategory::kSamMpiBlockingCollectiveCall;
    case MpiCallClass::kNonblockingInitiation:
      return ExclusiveActivityCategory::kSamMpiNonblockingInitiationCall;
    case MpiCallClass::kExplicitWaitOrBarrier:
      return ExclusiveActivityCategory::kSamMpiExplicitWaitOrBarrierCall;
    case MpiCallClass::kCommunicatorManagement:
      return ExclusiveActivityCategory::kSamMpiCommunicatorManagementCall;
    case MpiCallClass::kFileIo:
      return ExclusiveActivityCategory::kSamMpiFileIoCall;
    case MpiCallClass::kRuntimeControl:
      return ExclusiveActivityCategory::kOrchestration;
  }
  return ExclusiveActivityCategory::kOrchestration;
}

PerformanceProfileStorage AllocatePerformanceProfileStorage(
    const std::size_t interval_capacity,
    const ProfileThreadTokenProvider thread_token) {
  if (interval_capacity == 0 || interval_capacity > kMaxExclusiveIntervalCapacity ||
      thread_token == nullptr) {
    throw std::invalid_argument(
        "performance profile storage requires capacity and token provider");
  }
  PerformanceProfileStorage storage;
  storage.interval_records =
      std::make_unique<ProfileIntervalRecord[]>(interval_capacity);
  storage.interval_capacity = interval_capacity;
  storage.thread_token_provider = thread_token;
  return storage;
}

std::uint64_t SteadyClockNanoseconds() noexcept {
  timespec value{};
  if (::clock_gettime(CLOCK_MONOTONIC, &value) != 0 || value.tv_sec < 0 ||
      value.tv_nsec < 0 || value.tv_nsec >= 1'000'000'000L) {
    return 0;
  }
  const auto seconds = static_cast<std::uint64_t>(value.tv_sec);
  if (seconds > std::numeric_limits<std::uint64_t>::max() /
                    1'000'000'000ULL) {
    return 0;
  }
  return seconds * 1'000'000'000ULL +
         static_cast<std::uint64_t>(value.tv_nsec);
}

PerformanceProfileRecorder::PerformanceProfileRecorder(
    const std::size_t logical_rank, const std::size_t logical_size,
    const std::uint64_t process_group_fingerprint,
    const std::size_t affinity_cpu_count, const ProfileClock clock) noexcept
    : clock_(clock == nullptr ? SteadyClockNanoseconds : clock) {
  snapshot_.logical_rank = static_cast<std::uint64_t>(logical_rank);
  snapshot_.logical_size = static_cast<std::uint64_t>(logical_size);
  snapshot_.process_group_fingerprint = process_group_fingerprint;
  snapshot_.affinity_cpu_count =
      static_cast<std::uint64_t>(affinity_cpu_count);
}

PerformanceProfileRecorder::PerformanceProfileRecorder(
    const std::size_t logical_rank, const std::size_t logical_size,
    const std::uint64_t process_group_fingerprint,
    const std::size_t affinity_cpu_count,
    PerformanceProfileStorage *const storage, const ProfileClock clock) noexcept
    : PerformanceProfileRecorder(logical_rank, logical_size,
                                 process_group_fingerprint,
                                 affinity_cpu_count, clock) {
  if (storage != nullptr && storage->interval_records != nullptr &&
      storage->interval_capacity != 0 &&
      storage->thread_token_provider != nullptr) {
    exclusive_ledger_.emplace(storage->interval_records.get(),
                              storage->interval_capacity,
                              storage->thread_token_provider,
                              storage->capture_policy);
  }
}

std::uint64_t PerformanceProfileRecorder::Now() const noexcept {
  return clock_();
}

void PerformanceProfileRecorder::BeginRankProcessWindowAt(
    const std::uint64_t begin_ns, const std::uint32_t logical_rank) noexcept {
  if (exclusive_ledger_.has_value()) {
    exclusive_ledger_->BeginRankProcessWindowAt(begin_ns, logical_rank);
  }
}

ProfileScopeId PerformanceProfileRecorder::BeginExclusiveAt(
    const ExclusiveActivityCategory category,
    const ProfileSourceSite source_site, const std::uint64_t begin_ns) noexcept {
  if (!exclusive_ledger_.has_value()) return kNoProfileScope;
  return exclusive_ledger_->BeginAt(category, source_site, begin_ns);
}

void PerformanceProfileRecorder::EndExclusiveAt(
    const ProfileScopeId scope_id, const std::uint64_t end_ns) noexcept {
  if (exclusive_ledger_.has_value() && scope_id != kNoProfileScope) {
    exclusive_ledger_->EndAt(scope_id, end_ns);
  }
}

void PerformanceProfileRecorder::EndRankProcessWindowAt(
    const std::uint64_t end_ns) noexcept {
  if (exclusive_ledger_.has_value()) {
    exclusive_ledger_->EndRankProcessWindowAt(end_ns);
  }
}

const ExclusiveIntervalLedger *PerformanceProfileRecorder::exclusive_ledger()
    const noexcept {
  return exclusive_ledger_.has_value() ? &*exclusive_ledger_ : nullptr;
}

void PerformanceProfileRecorder::SetProcessGroupFingerprint(
    const std::uint64_t process_group_fingerprint) noexcept {
  if (process_group_fingerprint != 0) {
    snapshot_.process_group_fingerprint = process_group_fingerprint;
  }
}

void PerformanceProfileRecorder::SetAffinityCpuCount(
    const std::size_t affinity_cpu_count) noexcept {
  snapshot_.affinity_cpu_count =
      static_cast<std::uint64_t>(affinity_cpu_count);
}

void PerformanceProfileRecorder::RecordRegion(
    const PerformanceRegion region, const std::uint64_t begin,
    const std::uint64_t end) noexcept {
  const auto index = static_cast<std::size_t>(region);
  if (index >= snapshot_.regions.size()) {
    snapshot_.overflowed = snapshot_.non_detail_overflowed = 1;
    return;
  }
  RecordCounter(&snapshot_.regions[index], begin, end, 0, 0,
                &snapshot_.non_detail_overflowed);
  snapshot_.overflowed |= snapshot_.non_detail_overflowed;
  if (live_sink_ != nullptr) live_sink_->Completed(snapshot_);
}

void PerformanceProfileRecorder::RecordRegionBytes(
    const PerformanceRegion region, const std::uint64_t begin,
    const std::uint64_t end, const std::size_t outbound_bytes,
    const std::size_t inbound_bytes) noexcept {
  const auto index = static_cast<std::size_t>(region);
  if (index >= snapshot_.regions.size()) {
    snapshot_.overflowed = snapshot_.non_detail_overflowed = 1;
    return;
  }
  RecordCounter(&snapshot_.regions[index], begin, end, outbound_bytes,
                inbound_bytes, &snapshot_.non_detail_overflowed);
  snapshot_.overflowed |= snapshot_.non_detail_overflowed;
  if (live_sink_ != nullptr) live_sink_->Completed(snapshot_);
}

void PerformanceProfileRecorder::RecordKernel(
    const KernelObservationInput &observation) noexcept {
  if (static_cast<std::size_t>(observation.kind) >=
          static_cast<std::size_t>(KernelKind::kCount) ||
      observation.rows == 0 || observation.columns == 0 ||
      observation.process_grid[0] == 0 || observation.process_grid[1] == 0 ||
      observation.tile_shape[0] == 0 || observation.tile_shape[1] == 0 ||
      observation.begin == 0 || observation.end == 0 ||
      observation.end <= observation.begin ||
      snapshot_.kernel_observation_count >= kKernelObservationCapacity) {
    snapshot_.overflowed = snapshot_.non_detail_overflowed = 1;
    return;
  }
  auto &target = snapshot_.kernel_observations.at(
      static_cast<std::size_t>(snapshot_.kernel_observation_count));
  target.kind = static_cast<std::uint64_t>(observation.kind);
  target.rows = static_cast<std::uint64_t>(observation.rows);
  target.columns = static_cast<std::uint64_t>(observation.columns);
  target.process_rows =
      static_cast<std::uint64_t>(observation.process_grid[0]);
  target.process_columns =
      static_cast<std::uint64_t>(observation.process_grid[1]);
  target.tile_rows = static_cast<std::uint64_t>(observation.tile_shape[0]);
  target.tile_columns =
      static_cast<std::uint64_t>(observation.tile_shape[1]);
  target.nanoseconds = observation.end - observation.begin;
  ++snapshot_.kernel_observation_count;
}

void PerformanceProfileRecorder::RecordSemantic(
    const SemanticTransportOperation operation, const std::uint64_t begin,
    const std::uint64_t end, const std::size_t outbound_bytes,
    const std::size_t inbound_bytes, const std::uint64_t event_id,
    const std::uint64_t phase_ordinal) noexcept {
  const auto index = static_cast<std::size_t>(operation);
  if (index >= snapshot_.semantic_transport.size()) {
    snapshot_.overflowed = snapshot_.non_detail_overflowed = 1;
    return;
  }
  RecordCounter(&snapshot_.semantic_transport[index], begin, end,
                outbound_bytes, inbound_bytes, &snapshot_.non_detail_overflowed);
  snapshot_.overflowed |= snapshot_.non_detail_overflowed;
  auto *bucket =
      FindOrInsertOperationKey(&snapshot_, event_id, phase_ordinal);
  if (bucket != nullptr) {
    RecordCounter(&bucket->operations[index], begin, end, outbound_bytes,
                  inbound_bytes, &snapshot_.non_detail_overflowed);
    snapshot_.overflowed |= snapshot_.non_detail_overflowed;
  }
}

void PerformanceProfileRecorder::RecordSemanticBatch(
    const SemanticTransportOperation operation,
    const std::size_t semantic_frame_count, const std::uint64_t begin,
    const std::uint64_t end, const std::size_t outbound_bytes,
    const std::size_t inbound_bytes, const std::uint64_t event_id,
    const std::uint64_t phase_ordinal) noexcept {
  const auto index = static_cast<std::size_t>(operation);
  if (index >= snapshot_.semantic_transport.size()) {
    snapshot_.overflowed = snapshot_.non_detail_overflowed = 1;
    return;
  }
  RecordCounterBatch(&snapshot_.semantic_transport[index],
                     semantic_frame_count, begin, end, outbound_bytes,
                     inbound_bytes, &snapshot_.non_detail_overflowed);
  snapshot_.overflowed |= snapshot_.non_detail_overflowed;
  auto *bucket =
      FindOrInsertOperationKey(&snapshot_, event_id, phase_ordinal);
  if (bucket != nullptr) {
    RecordCounterBatch(&bucket->operations[index], semantic_frame_count, begin,
                       end, outbound_bytes, inbound_bytes,
                       &snapshot_.non_detail_overflowed);
    snapshot_.overflowed |= snapshot_.non_detail_overflowed;
  }
}

void PerformanceProfileRecorder::RecordNative(
    const NativeMpiOperation operation, const std::uint64_t begin,
    const std::uint64_t end, const std::size_t outbound_bytes,
    const std::size_t inbound_bytes) noexcept {
  const auto index = static_cast<std::size_t>(operation);
  if (index >= snapshot_.native_mpi.size()) {
    snapshot_.overflowed = snapshot_.non_detail_overflowed = 1;
    return;
  }
  RecordCounter(&snapshot_.native_mpi[index], begin, end, outbound_bytes,
                inbound_bytes, &snapshot_.non_detail_overflowed);
  snapshot_.overflowed |= snapshot_.non_detail_overflowed;
  if (live_sink_ != nullptr) live_sink_->Completed(snapshot_);
}

void PerformanceProfileRecorder::RecordNative(
    const NativeMpiOperation operation, const ProfileSourceSite source_site,
    const std::uint64_t begin_ns, const std::uint64_t end_ns,
    const LogicalPayloadBytes logical_bytes, const int mpi_status) noexcept {
  static_cast<void>(source_site);
  static_cast<void>(mpi_status);
  const auto index = static_cast<std::size_t>(operation);
  if (index >= snapshot_.native_mpi.size() || begin_ns == 0 || end_ns == 0 ||
      end_ns <= begin_ns) {
    snapshot_.overflowed = snapshot_.non_detail_overflowed = 1;
    return;
  }
  if (logical_bytes.state != LogicalPayloadState::kObserved &&
      logical_bytes.state != LogicalPayloadState::kUnavailable) {
    snapshot_.overflowed = snapshot_.non_detail_overflowed = 1;
    return;
  }
  const bool bytes_observed =
      logical_bytes.state == LogicalPayloadState::kObserved;
  if (!bytes_observed &&
      snapshot_.native_mpi_logical_payload_state[index] ==
          LogicalPayloadState::kObserved) {
    snapshot_.native_mpi_logical_payload_state[index] =
        LogicalPayloadState::kUnavailable;
    snapshot_.native_mpi_logical_payload_unavailable_reason[index] =
        logical_bytes.unavailable_reason;
  }
  RecordCounter(&snapshot_.native_mpi[index], begin_ns, end_ns,
                bytes_observed
                    ? static_cast<std::size_t>(logical_bytes.outbound_bytes)
                    : 0,
                bytes_observed
                    ? static_cast<std::size_t>(logical_bytes.inbound_bytes)
                    : 0,
                &snapshot_.non_detail_overflowed);
  snapshot_.overflowed |= snapshot_.non_detail_overflowed;
  if (live_sink_ != nullptr) live_sink_->Completed(snapshot_);
}

PerformanceProfileSnapshot PerformanceProfileRecorder::snapshot() const
    noexcept {
  return snapshot_;
}

const char *PerformanceRegionName(PerformanceRegion region) noexcept {
  const auto index = static_cast<std::size_t>(region);
  return index < kRegionNames.size() ? kRegionNames[index] : "unknown";
}

namespace {
thread_local PerformanceProfileRecorder *active_profile = nullptr;

ExclusiveActivityCategory RegionCategory(PerformanceRegion region) noexcept {
  using R = PerformanceRegion;
  using C = ExclusiveActivityCategory;
  switch (region) {
    case R::kPzgesvdFactorization:
    case R::kPzgeqrfFactorization:
    case R::kPzgelqfFactorization:
    case R::kPzgemm:
    case R::kWithinBlockGateArithmetic:
    case R::kNormLocalContraction:
    case R::kNormSchmidt:
    case R::kNormScaleCandidate: return C::kCoreNumerical;
    case R::kWithinBlockPack:
    case R::kWithinBlockUnpackValidate:
    case R::kWithinBlockCandidateAllocation:
    case R::kSvdTensorToMatrix:
    case R::kSvdInputConversion:
    case R::kSvdOutputConversion:
    case R::kSvdLeftInverseRedistribution:
    case R::kSvdRightInverseRedistribution:
    case R::kNormTensorPackTransfer:
    case R::kRedistributionPayload: return C::kMemoryAndDataMovement;
    case R::kFinalJobPublication:
    case R::kStage6Publication: return C::kResultPublicationIo;
    default: break;
  }
  if (region >= R::kCheckpointPlanEncode &&
      region <= R::kCheckpointDirectorySync) return C::kCheckpointIo;
  return C::kOrchestration;
}

ProfileSourceSite RegionSite(PerformanceRegion region) noexcept {
  using R = PerformanceRegion;
  using S = ProfileSourceSite;
  if (region >= R::kPzgesvdWorkspaceQuery && region <= R::kPzgesvdFactorization)
    return S::kScalapackSvdProvider;
  if (region >= R::kPzgeqrfWorkspaceQuery && region <= R::kPzgelqfFactorization)
    return S::kScalapackOrthogonalizationProvider;
  if (region == R::kPzgemm) return S::kScalapackGemmProvider;
  if (region >= R::kCheckpointPlanEncode && region <= R::kCheckpointDirectorySync)
    return S::kDistributedCheckpoint;
  if (region >= R::kWithinBlockPlan && region <= R::kWithinBlockCommit)
    return S::kDistributedWithinBlockGate;
  if (region >= R::kSvdTensorToMatrix && region <= R::kSvdSliceCommit)
    return S::kPersistentFactorizationSlice;
  if (region >= R::kNormPlan && region <= R::kNormPostCommitVerification)
    return S::kDistributedNorm;
  switch (region) {
    case R::kSamJob: return S::kSamJobProductService;
    case R::kStage6: return S::kStage6ProductService;
    case R::kMeasurementProduct: return S::kMeasureProductService;
    case R::kFinalJobPublication: return S::kSamJobProductService;
    case R::kStage6Publication: return S::kStage6ResultBundle;
    default: return S::kDistributedCircuitRunner;
  }
}
}  // namespace

PerformanceProfileRecorder *ActivePerformanceProfileRecorder() noexcept {
  return active_profile;
}
ScopedActivePerformanceProfile::ScopedActivePerformanceProfile(
    PerformanceProfileRecorder *recorder) : previous_(active_profile) {
  if (previous_ != nullptr && previous_ != recorder) {
    throw std::logic_error("a different performance profile is already active");
  }
  active_profile = recorder;
}
ScopedActivePerformanceProfile::~ScopedActivePerformanceProfile() noexcept {
  active_profile = previous_;
}

ScopedPerformanceRegion::ScopedPerformanceRegion(
    PerformanceProfileRecorder *recorder,
    const PerformanceRegion region) noexcept
    : recorder_(recorder), region_(region),
      begin_(recorder == nullptr ? 0 : recorder->Now()),
      scope_id_(recorder == nullptr ? kNoProfileScope :
          recorder->BeginExclusiveAt(RegionCategory(region), RegionSite(region),
                                    begin_)) {}

ScopedPerformanceRegion::~ScopedPerformanceRegion() noexcept {
  End();
}

void ScopedPerformanceRegion::End() noexcept {
  if (recorder_ != nullptr) {
    const auto end = recorder_->Now();
    recorder_->EndExclusiveAt(scope_id_, end);
    recorder_->RecordRegion(region_, begin_, end);
    recorder_ = nullptr;
  }
}

ScopedExclusiveActivity::ScopedExclusiveActivity(
    PerformanceProfileRecorder *const recorder,
    const ExclusiveActivityCategory category,
    const ProfileSourceSite source_site) noexcept
    : recorder_(recorder), scope_id_(kNoProfileScope) {
  if (recorder_ == nullptr) return;
  const std::uint64_t begin_ns = recorder_->Now();
  scope_id_ = recorder_->BeginExclusiveAt(category, source_site, begin_ns);
  if (begin_ns == 0 && scope_id_ != kNoProfileScope) {
    recorder_->EndExclusiveAt(scope_id_, 0);
    scope_id_ = kNoProfileScope;
  }
}

ScopedExclusiveActivity::~ScopedExclusiveActivity() noexcept {
  if (recorder_ != nullptr && scope_id_ != kNoProfileScope) {
    EndAt(recorder_->Now());
  }
}

void ScopedExclusiveActivity::EndAt(const std::uint64_t end_ns) noexcept {
  if (recorder_ == nullptr || scope_id_ == kNoProfileScope) return;
  recorder_->EndExclusiveAt(scope_id_, end_ns);
  scope_id_ = kNoProfileScope;
}

ordered_json BuildPerformanceProfileJson(
    const std::vector<PerformanceProfileSnapshot> &snapshots,
    const std::uint64_t job_fingerprint,
    const std::string &circuit_fingerprint,
    std::optional<ordered_json> thread_decision) {
  if (snapshots.empty() || job_fingerprint == 0 ||
      circuit_fingerprint.empty()) {
    throw std::invalid_argument("performance profile identity is invalid");
  }
  std::vector<PerformanceProfileSnapshot> ordered = snapshots;
  std::sort(ordered.begin(), ordered.end(), [](const auto &left,
                                                const auto &right) {
    return left.logical_rank < right.logical_rank;
  });
  const std::uint64_t group_fingerprint =
      ordered.front().process_group_fingerprint;
  for (std::size_t index = 0; index < ordered.size(); ++index) {
    ValidateSnapshot(ordered[index], ordered.size(), group_fingerprint);
    if (ordered[index].logical_rank != index) {
      throw std::invalid_argument(
          "performance profile rank set is incomplete or duplicated");
    }
  }

  ordered_json ranks = ordered_json::array();
  bool overflowed = false;
  for (const auto &snapshot : ordered) {
    overflowed = overflowed || snapshot.overflowed == 1;
    ranks.push_back(RankJson(snapshot));
  }
  ordered_json summary{
      {"regions",
       SummaryJson(ordered, kRegionNames,
                   [](const auto &snapshot) -> const auto & {
                     return snapshot.regions;
                   })},
      {"semantic_transport",
       SummaryJson(ordered, kSemanticNames,
                   [](const auto &snapshot) -> const auto & {
                     return snapshot.semantic_transport;
                   })},
      {"native_mpi",
       SummaryJson(ordered, kNativeV1Names,
                   [](const auto &snapshot) {
                     return NativeV1Counters(snapshot);
                   })},
      {"kernel_observations", KernelSummaryJson(ordered)}};
  ordered_json result{{"schema", "sam.performance_profile.v1"},
                      {"job_fingerprint", job_fingerprint},
                      {"circuit_fingerprint", circuit_fingerprint},
                      {"rank_count", ordered.size()},
                      {"overflowed", overflowed},
                      {"ranks", std::move(ranks)},
                      {"summary", std::move(summary)}};
  if (thread_decision.has_value()) {
    result["thread_decision"] = std::move(*thread_decision);
  }
  return result;
}

}  // namespace sam::benchmark
