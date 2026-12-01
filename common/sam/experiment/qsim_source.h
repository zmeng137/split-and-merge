#ifndef SAM_EXPERIMENT_QSIM_SOURCE_H_
#define SAM_EXPERIMENT_QSIM_SOURCE_H_
#include "contracts/circuit_ir.h"
#include "contracts/resolved_circuit.h"
namespace sam {
inline constexpr char kQsimSourceSchema[] = "sam.qsim.v1";
/// Validates JSON shape, topology and every gate; fills omitted I2/I4 records.
/// Empty mapping preserves source IDs; a nonempty mapping must be a bijection.
ResolvedCircuit MaterializeQsimSource(const nlohmann::ordered_json& document,
    const std::vector<std::size_t>& source_to_sam = {});
struct CompiledQsimSource {
  CircuitIR circuit_ir;
  nlohmann::ordered_json import_receipt;
};
/// Uses existing chronological fusion; keeps import metadata outside strict IR.
CompiledQsimSource CompileQsimSource(const nlohmann::ordered_json& document,
    const std::vector<std::size_t>& source_to_sam = {});
}  // namespace sam
#endif
