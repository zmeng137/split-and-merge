#ifndef SAM_EXPERIMENT_QASM_SOURCE_H_
#define SAM_EXPERIMENT_QASM_SOURCE_H_
#include "contracts/circuit_ir.h"
#include "json.hpp"
namespace sam {
struct CompiledQasmSource {
  CircuitIR circuit_ir;
  nlohmann::ordered_json import_receipt;
};
CompiledQasmSource CompileQasmSource(const nlohmann::ordered_json& source);
}  // namespace sam
#endif
