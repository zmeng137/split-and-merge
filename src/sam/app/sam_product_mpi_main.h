#ifndef SAM_APP_SAM_PRODUCT_MPI_MAIN_H_
#define SAM_APP_SAM_PRODUCT_MPI_MAIN_H_

#include "profiling/sam_job_profile_session.h"
#include <mpi.h>

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

namespace sam::app {

/// Borrowed for Run only. All MPI-owned objects must be released before return
/// (or exception). Rank-local fallible preparation must be agreed by the body
/// before subsequent collectives, just as for the existing SAM job adapter.
struct SamProductMpiContext {
  // MPI may adjust these; bodies must parse this post-init argument view.
  int argc;
  char** argv;
  MPI_Comm world;
  int rank;
  int size;
  benchmark::PerformanceProfileRecorder* performance_profile;
  const std::optional<std::filesystem::path>& profile_root;
  std::optional<RankProfileArtifactIdentity>& profile_identity;
  // Actual preallocated capacity; zero when profiling is disabled.
  std::uint64_t profile_interval_capacity = 0;
};

/// Borrowed callback; constructing the dispatch adds no allocation before MPI.
/// This lifecycle supplies no scientific parsing or platform authorization.
class SamProductMpiBody {
 public:
  virtual ~SamProductMpiBody() = default;
  virtual int Run(const SamProductMpiContext&) const = 0;
};

/// argv is the program name followed by option/value pairs (no subcommand).
/// Shares MPI_THREAD_FUNNELED, live probes, error reporting, finalization and
/// durable post-finalize profiling. A profiling body must set profile_identity
/// from its authenticated input and bind the recorder's actual process group.
int RunSamProductMpiMain(int argc, char** argv, const SamProductMpiBody& body);

/// Validated compiled source identity, including when profiling is disabled.
std::string SamProductCompiledSourceCommit();

/// Same identity convention used by SAM jobs: exact input bytes, running
/// executable, compiled source commit, and the existing profile directory.
/// This local operation does not perform MPI or grant runtime qualification.
RankProfileArtifactIdentity BuildSamProductProfileIdentity(
    const std::string& job_id, const std::string& input_bytes,
    const std::filesystem::path& profile_root);

}  // namespace sam::app
#endif  // SAM_APP_SAM_PRODUCT_MPI_MAIN_H_
