#ifndef SAM_APP_SAM_JOB_ENTRY_H_
#define SAM_APP_SAM_JOB_ENTRY_H_

#include "app/sam_distributed_execution_extension.h"
#include "app/sam_job_contract.h"
#include <limits>

namespace sam::app {
struct SamProductMpiContext;
/// Optional deployment input guard, run within the shared MPI lifecycle.
/// Implementations must coordinate local failures before their own collectives.
class SamJobInputGuard {
 public:
  virtual ~SamJobInputGuard() = default;
  /// input_bytes are the exact collectively read job document, avoiding a second
  /// file read when a platform plan binds the job's content digest.
  virtual void Validate(const SamJobRequest& job, MPI_Comm world,
                        const std::string& input_bytes) const = 0;
};
/** Optional collective deployment preparation after normal job parsing.
 * BuildExtension must coordinate rank-local errors before any MPI collective.
 */
class SamJobExecutionAdapter {
 public:
  virtual ~SamJobExecutionAdapter() = default;
  /// Optional small-input bound checked before the shared job read allocates.
  virtual std::size_t MaximumInputBytes() const noexcept {
    return std::numeric_limits<std::size_t>::max();
  }
  virtual std::unique_ptr<SamDistributedExecutionExtension> BuildExtension(
      const SamJobRequest& job, MPI_Comm world,
      sam::benchmark::PerformanceProfileRecorder* recorder) const = 0;
};

/// Shared MPI/profile lifecycle. The adapter is borrowed through return.
int RunSamJobMain(int argc, char** argv,
                  const SamJobExecutionAdapter* adapter = nullptr,
                  const SamJobInputGuard* input_guard = nullptr);
/// Execute under an already established shared MPI/profile lifecycle.
int RunSamJobInContext(const SamProductMpiContext&,
                      const SamJobExecutionAdapter* = nullptr,
                      const SamJobInputGuard* = nullptr);
}  // namespace sam::app
#endif  // SAM_APP_SAM_JOB_ENTRY_H_
