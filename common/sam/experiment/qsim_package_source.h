#ifndef SAM_EXPERIMENT_QSIM_PACKAGE_SOURCE_H_
#define SAM_EXPERIMENT_QSIM_PACKAGE_SOURCE_H_
#include "experiment/qsim_source.h"
namespace sam {
inline constexpr char kQsimPackageSchema[] = "sam.qsim_package.v1";
/// Reads inline file contents only; Python and QASM are never executed.
CompiledQsimSource CompileQsimPackage(const nlohmann::ordered_json& document);
}  // namespace sam
#endif
