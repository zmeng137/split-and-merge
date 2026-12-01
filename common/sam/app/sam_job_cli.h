#ifndef SAM_APP_SAM_JOB_CLI_H_
#define SAM_APP_SAM_JOB_CLI_H_

#include <filesystem>
#include <optional>

#include "platform/thread_runtime_preflight.h"

namespace sam::app {

/// Path-only SAM job command line. Parsing never opens the job or preflight
/// documents, so every rank can agree on syntax before consuming input bytes.
struct SamJobCli final {
  std::filesystem::path job_path;
  std::optional<std::filesystem::path> layer_gate_root;
  std::optional<sam::platform::ThreadRuntimePreflightPaths>
      thread_runtime_preflight;
  std::optional<std::filesystem::path> performance_profile_root;
};

/// Selects only the optional profile root before MPI initialization. Other
/// option/value pairs remain the responsibility of ParseSamJobCli.
std::optional<std::filesystem::path> FindSamJobProfileRootBeforeMpiInit(
    int argc, char **argv);

/// Parses duplicate-free option/value pairs and accepts only the documented
/// no-preflight, current-v3, or legacy-v1 evidence path shapes.
SamJobCli ParseSamJobCli(int argc, char **argv);

}  // namespace sam::app

#endif  // SAM_APP_SAM_JOB_CLI_H_
