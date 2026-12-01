#ifndef SAM_EXPERIMENT_QSIM_TEXT_PARSER_H_
#define SAM_EXPERIMENT_QSIM_TEXT_PARSER_H_

#include "contracts/stage6_experiment.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sam {
inline constexpr std::size_t kMaxQsimTextBytes = 16 * 1024 * 1024;
inline constexpr std::size_t kMaxQsimGateRecords = 1000000;
inline constexpr std::uint64_t kMaxQsimInteger = UINT64_C(9007199254740991);

struct QsimOperation {
  std::uint64_t time = 0;
  std::size_t source_line = 0;
  std::string token;
  std::vector<std::size_t> sites;
  GateDefinition gate;
  /// Present only when a package maps source qubit indices to SAM indices.
  std::vector<std::size_t> original_sites;
};

/// Parses only the documented sam.qsim.v1 gate subset. No filesystem access.
/// Preserves ordered endpoints and validates strict per-site temporal ordering.
std::vector<QsimOperation> ParseQsimText(const std::string& text,
    std::size_t expected_sites, const std::vector<std::size_t>& source_to_sam = {});
[[noreturn]] void RejectQsim(const std::string& code, std::size_t line,
                             const std::string& detail,
                             const QsimOperation* operation = nullptr);
}  // namespace sam
#endif
