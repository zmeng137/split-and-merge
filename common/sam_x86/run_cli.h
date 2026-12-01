#ifndef SAM_X86_RUN_CLI_H_
#define SAM_X86_RUN_CLI_H_

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace sam::app { struct SamJobRequest; }
namespace sam::x86 {
struct RunCli {
  std::optional<std::filesystem::path> plan_path;
  std::vector<std::string> job_arguments;
};
RunCli ParseRunCli(int argc, char** argv);
/// Bind the local launch record to the exact job bytes already read by MPI.
void ValidateLaunchPlan(const std::string& plan_bytes, const std::string& job_bytes,
                        const app::SamJobRequest& resolved_job);
}  // namespace sam::x86
#endif  // SAM_X86_RUN_CLI_H_
