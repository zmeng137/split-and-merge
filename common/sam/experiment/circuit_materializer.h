#ifndef SAM_EXPERIMENT_CIRCUIT_MATERIALIZER_H_
#define SAM_EXPERIMENT_CIRCUIT_MATERIALIZER_H_

#include "contracts/resolved_circuit.h"
#include "contracts/stage6_experiment.h"

namespace sam {

/// Builds, trims, and renumbers an alternating grid in physical row-major order.
Topology BuildTrimmedAlternatingGridTopology(
    const CustomTopologySpec &spec);

/// Expands every omitted custom site/edge into explicit I2/I4 logical records.
ResolvedCircuit MaterializeCustomCircuit(
    const CustomCircuitSource &source);

/// Normalizes an authenticated current CircuitIR v2 into chronological gates.
ResolvedCircuit MaterializeDirectCircuitIrV2(
    const CircuitIR &authenticated_ir);

}  // namespace sam

#endif  // SAM_EXPERIMENT_CIRCUIT_MATERIALIZER_H_
