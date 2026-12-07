#ifndef SAM_APP_SAM_RUN_CLI_H_
#define SAM_APP_SAM_RUN_CLI_H_

#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace sam::app {

/// Shared public run syntax. Platform adapters own plan and resource semantics.
struct SamRunArguments {
  std::map<std::string, std::string> values;
  std::vector<std::string> qualifications;
  bool diagnostic = false;
};

/// Syntax only: no file reads or MPI. Qualification manifests are repeatable;
/// all other options are unique. The job alias is only for legacy x86 callers.
SamRunArguments ParseSamRunArguments(int argc, char** argv, int first,
                                    bool torus, bool allow_job = false);

/// Select only shared job options; adapter-only flags never reach the job CLI.
/// x86 disables platform preflight forwarding and uses its local qualification.
std::vector<std::string> BuildSamJobRunArguments(
    const SamRunArguments& args, const std::filesystem::path& job,
    bool platform_preflight);

}  // namespace sam::app
#endif  // SAM_APP_SAM_RUN_CLI_H_
