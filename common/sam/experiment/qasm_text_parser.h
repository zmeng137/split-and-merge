#ifndef SAM_EXPERIMENT_QASM_TEXT_PARSER_H_
#define SAM_EXPERIMENT_QASM_TEXT_PARSER_H_

#include "sam/contracts/stage6_experiment.h"

#include <cstddef>
#include <string>
#include <vector>

namespace sam {

struct QasmOperation {
  std::size_t source_line = 0;
  std::string token;
  std::vector<std::size_t> sites;
  GateDefinition gate;
  bool barrier = false;
};

struct QasmMeasurement {
  std::size_t source_line = 0;
  std::size_t site = 0;
  std::string classical_register;
  std::size_t classical_index = 0;
};

struct ParsedQasm {
  std::size_t num_sites = 0;
  std::vector<QasmOperation> operations;
  std::vector<QasmMeasurement> measurements;
};

// Pure text parser. Measurements are metadata only when explicitly deferred;
// the default rejects them. paper_u_convention selects Rz(phi)Ry(theta)Rz(lambda)
// instead of the Qiskit U3 phase convention. No include reads touch the filesystem.
ParsedQasm ParseQasmText(const std::string &text,
                        bool defer_terminal_measurements = false,
                        bool paper_u_convention = false);

}  // namespace sam

#endif  // SAM_EXPERIMENT_QASM_TEXT_PARSER_H_
