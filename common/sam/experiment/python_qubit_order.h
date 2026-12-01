#ifndef SAM_EXPERIMENT_PYTHON_QUBIT_ORDER_H_
#define SAM_EXPERIMENT_PYTHON_QUBIT_ORDER_H_
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
namespace sam {
struct PythonQubitCoordinate {
  std::int64_t row;
  std::int64_t column;
  std::size_t source_line;
};
/// Reads one literal QUBIT_ORDER assignment. Never evaluates Python code.
std::vector<PythonQubitCoordinate> ParsePythonQubitOrder(
    const std::string& text, std::size_t expected_sites);
}  // namespace sam
#endif
