#ifndef SAM_MEASUREMENT_TRUNCATION_DIAGNOSTICS_H_
#define SAM_MEASUREMENT_TRUNCATION_DIAGNOSTICS_H_

#include "distributed/canonical_distributed_checkpoint_v2.h"
#include "distributed/distributed_layer_plan.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace sam::measurement {

enum class TruncationEventKind { kCrossBlockGate, kPartitionRegroup };

const char *TruncationEventKindName(TruncationEventKind kind) noexcept;

struct TruncationEventDiagnostic final {
  TruncationEventKind kind;
  std::size_t layer_ordinal;
  std::size_t occurrence_ordinal;
  std::optional<std::array<std::size_t, 2>> physical_gate_sites;
  std::optional<std::size_t> left_block_id;
  std::optional<std::size_t> right_block_id;
  std::optional<std::size_t> regroup_bond_ordinal;
  std::size_t full_rank;
  std::size_t chi;
  double relative_discarded_weight;
  double retained_weight;
  bool tolerance_satisfied;
  bool hit_rank_cap;
  std::uint64_t evidence_fingerprint;
};

struct LayerTruncationDiagnostic final {
  std::size_t layer_ordinal;
  std::size_t svd_count;
  std::size_t truncated_bond_count;
  double retained_weight;
  double cumulative_retained_weight;
  std::vector<TruncationEventDiagnostic> events;
};

struct TruncationDiagnostics final {
  std::string semantic_label;
  std::vector<LayerTruncationDiagnostic> layers;
  double final_retained_weight;
  double final_estimated_error;
};

/// Attributes checkpoint SVD evidence to compiled physical gates and bonds.
TruncationDiagnostics BuildTruncationDiagnostics(
    const distributed::CanonicalDistributedCheckpointV2Header &header,
    const std::vector<distributed::CompiledLayerReceipt> &compiled);

}  // namespace sam::measurement

#endif  // SAM_MEASUREMENT_TRUNCATION_DIAGNOSTICS_H_
