#ifndef SAM_EXPERIMENT_CIRCUIT_IR_V2_ADAPTER_H_
#define SAM_EXPERIMENT_CIRCUIT_IR_V2_ADAPTER_H_

#include "contracts/circuit_lowering_lineage.h"
#include "contracts/circuit_ir.h"
#include "contracts/resolved_circuit.h"

#include "json.hpp"

namespace sam {

struct CircuitIrV2Adaptation {
  CircuitIR circuit_ir;
  CircuitLoweringLineage lowering_lineage;
  nlohmann::ordered_json lowering_receipt;
};

/// Accumulates chronological singles and emits an authenticated v2 transport.
CircuitIrV2Adaptation AdaptResolvedCircuitToV2(
    const ResolvedCircuit &authenticated_circuit);

/// Revalidates the complete logical-to-transport binding, including the
/// typed lineage and its canonical public JSON receipt.
void ValidateCircuitIrV2Adaptation(
    const ResolvedCircuit &authenticated_circuit,
    const CircuitIrV2Adaptation &adaptation);

}  // namespace sam

#endif  // SAM_EXPERIMENT_CIRCUIT_IR_V2_ADAPTER_H_
