#ifndef SAM_BENCHMARK_PROFILE_MEMORY_H_
#define SAM_BENCHMARK_PROFILE_MEMORY_H_

#include "benchmark/performance_profile.h"
#include "benchmark/profile_capacity.h"
#include "resource/checked_arithmetic.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>

namespace sam::benchmark {

struct ProfileMemoryBound final {
  std::uint64_t interval_capacity = 0;
  std::uint64_t interval_storage_bytes = 0;
  std::uint64_t analysis_workspace_bytes = 0;
  std::uint64_t counter_snapshot_bytes = 0;
  std::uint64_t publication_workspace_bytes = 0;

  std::uint64_t UpperBoundBytes() const {
    return resource::CheckedAddU64({interval_storage_bytes, counter_snapshot_bytes,
        std::max(analysis_workspace_bytes, publication_workspace_bytes)});
  }
};

// Allocation envelope for the product's compact profile exporter. New plans
// freeze an explicit capacity; legacy callers keep the supported maximum.
// Independent of budgets and the runtime environment. Trace records stream.
// This is explicit live storage, not allocator retention or measured RSS.
inline ProfileMemoryBound ProfileMemoryEnvelope(std::uint64_t ranks,
    std::uint64_t capacity = kMaxExclusiveIntervalCapacity) {
  using U = std::uint64_t;
  using resource::CheckedAddU64;
  using resource::CheckedMultiplyU64;
  using Json = nlohmann::ordered_json;
  ProfileMemoryBound result;
  result.interval_capacity = ValidateProfileIntervalCapacity(capacity);
  result.interval_storage_bytes = CheckedMultiplyU64(
      {result.interval_capacity, sizeof(ProfileIntervalRecord)});

  // Mirror AnalyzeExclusiveIntervals' private ScopeIndex and Boundary layouts.
  // Its six reserved vectors coexist: scope indices, parents, depths, states,
  // twice as many boundaries, and active indices. No recursive event copies.
  struct ScopeIndex { ProfileScopeId scope_id; std::size_t record_index; };
  struct Boundary { ProfileTimestampNs time; std::size_t index; bool end; };
  const U analysis_per_record = sizeof(ScopeIndex) + 2 * sizeof(std::size_t) +
      sizeof(std::uint64_t) + sizeof(unsigned char) + 2 * sizeof(Boundary);
  result.analysis_workspace_bytes = CheckedMultiplyU64(
      {result.interval_capacity, analysis_per_record});

  // Recorder, returned snapshot, diagnostic vector copy and a temporary copy.
  // Compact aggregation exchanges summaries, never eight full key tables.
  result.counter_snapshot_bytes = CheckedAddU64({sizeof(PerformanceProfileRecorder),
      CheckedMultiplyU64({3, sizeof(PerformanceProfileSnapshot)}),
      CheckedMultiplyU64({CheckedAddU64({CheckedMultiplyU64({2, ranks}), 1}),
                          sizeof(PerformanceProfileSummary)}),
      CheckedMultiplyU64({2, kOperationKeyBucketCapacity, sizeof(void*)})});

  // Rank details have <=K keys, each with event/phase/operations plus three
  // semantic operations containing four uint64 counters. Bound every JSON
  // member by a doubled ordered-map pair capacity, an object control, a key
  // string (<=64 bytes including terminator), and two temporary JSON values.
  // Three trees cover construction/validation copies. Text allows 128 bytes
  // per key header and 256 per named four-counter object (20-digit values),
  // and three buffers cover dump growth and the final newline copy.
  constexpr U ops = static_cast<U>(SemanticTransportOperation::kCount);
  const U fields_per_key = 3 + ops * 5;
  const U field_bytes = 2 * sizeof(std::pair<std::string, Json>) +
      sizeof(Json::object_t) + sizeof(std::string) + 64 + 2 * sizeof(Json);
  const U counter_fields = 4 * (static_cast<U>(PerformanceRegion::kCount) +
      static_cast<U>(NativeMpiOperation::kCount) + ops) +
      8 * kKernelObservationCapacity + 128;
  // Both per-rank and aggregate summary fields, with construction copies.
  const U fixed_fields = CheckedMultiplyU64({2, CheckedAddU64({ranks, 1}), counter_fields});
  const U tree_fields = CheckedAddU64({
      CheckedMultiplyU64({kOperationKeyBucketCapacity, fields_per_key}), fixed_fields});
  const U text_bytes = CheckedAddU64({
      CheckedMultiplyU64({kOperationKeyBucketCapacity, 128 + ops * 256}),
      CheckedMultiplyU64({fixed_fields, 128})});
  result.publication_workspace_bytes = CheckedAddU64({
      CheckedMultiplyU64({3, tree_fields, field_bytes}),
      CheckedMultiplyU64({3, text_bytes})});
  return result;
}

}  // namespace sam::benchmark
#endif
