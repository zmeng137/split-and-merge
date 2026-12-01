#ifndef SAM_CONTRACTS_CIRCUIT_COMPILER_H_
#define SAM_CONTRACTS_CIRCUIT_COMPILER_H_

#include "circuit_ir.h"
#include "experiment_spec.h"

#include <cstddef>
#include <cstdint>

namespace sam {

inline constexpr std::size_t kMaxMaterializedGateRecords = 1000000;
inline constexpr std::uint64_t kMaxEstimatedCanonicalIrBytes = 1ULL << 30;

/// Allocation-independent upper bound for one materialized CircuitIR.
struct CircuitVolumeEstimate {
  std::size_t selected_one_site_gates = 0;
  std::size_t fused_two_site_gates = 0;
  std::size_t unfused_one_site_gates = 0;
  std::uint64_t estimated_canonical_bytes = 0;
};

/// Estimates circuit size with checked arithmetic in O(pattern length).
CircuitVolumeEstimate EstimateCircuitVolume(const ExperimentSpec &spec);

/// Validates every semantic precondition shared by validate and materialize.
void ValidateMaterializableExperiment(const ExperimentSpec &spec);

/// Materializes a validated resource-independent circuit.
CircuitIR CompileCircuit(const ExperimentSpec &spec);

}  // namespace sam

#endif  // SAM_CONTRACTS_CIRCUIT_COMPILER_H_
