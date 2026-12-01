#ifndef SAM_DISTRIBUTED_DYNAMIC_PARTITION_PROGRAM_H_
#define SAM_DISTRIBUTED_DYNAMIC_PARTITION_PROGRAM_H_

#include "contracts/circuit_ir.h"

#include "json.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace sam::distributed {

#if defined(SAM_DYNAMIC_PARTITION_JSON_TEST_HOOKS)
// Observes completed owning-JSON teardown; cannot issue schedule authority.
void SetDynamicPartitionJsonTeardownObserverForTest(void (*)(bool) noexcept) noexcept;
#endif

enum class PartitionUnit { kColumns, kRows };

/// One user-named partition candidate expressed as contiguous unit spans.
/// Historical C++ names are retained for downstream source compatibility;
/// column_spans counts rows when the program unit is kRows.
struct ColumnPartitionCandidateInput {
  std::string name;
  std::vector<std::size_t> column_spans;
};

/// Candidate materialized in the program's common physical-site order.
struct MaterializedColumnPartition {
  std::string name;
  std::vector<std::size_t> column_spans;
  std::vector<std::size_t> site_order;
  std::vector<std::vector<std::size_t>> ordered_blocks;
  std::string fingerprint;
  PartitionUnit unit = PartitionUnit::kColumns;
};

/// Candidate selected for one circuit layer.
struct DynamicPartitionLayerChoice {
  std::size_t layer_ordinal = 0;
  std::size_t candidate_index = 0;
  bool transition_before_layer = false;
};

/// Whole-circuit deterministic partition program.
struct DynamicPartitionSchedule {
  std::vector<MaterializedColumnPartition> candidates;
  std::vector<DynamicPartitionLayerChoice> layers;
  std::size_t transition_count = 0;
  std::string fingerprint;
  PartitionUnit unit = PartitionUnit::kColumns;
};

struct ColumnPartitionProgramInput {
  std::vector<ColumnPartitionCandidateInput> candidates;
  PartitionUnit unit = PartitionUnit::kColumns;
};

/// Materializes candidates and minimizes whole-circuit regroup transitions.
///
/// Candidate input order is the deterministic tie-breaker. A non-initial
/// one-site-only layer inherits its predecessor layout and cannot hide a
/// regroup transition.
DynamicPartitionSchedule BuildDynamicPartitionSchedule(
    const CircuitIR &circuit, const ColumnPartitionProgramInput &input);

/// Parses a canonical schedule and rebuilds it against the supplied circuit.
///
/// The serialized materialized blocks, choices, transition flags, and all
/// fingerprints must exactly match a fresh deterministic build.  This keeps a
/// resume caller from injecting a schedule that the original job could not
/// have selected.
DynamicPartitionSchedule ParseDynamicPartitionSchedule(
    const nlohmann::ordered_json &document, const CircuitIR &circuit);

/// Stable diagnostic and manifest representation of a selected schedule.
nlohmann::ordered_json ToCanonicalJson(
    const DynamicPartitionSchedule &schedule, bool include_fingerprint);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DYNAMIC_PARTITION_PROGRAM_H_
