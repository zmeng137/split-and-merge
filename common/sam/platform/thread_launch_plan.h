#ifndef SAM_PLATFORM_THREAD_LAUNCH_PLAN_H_
#define SAM_PLATFORM_THREAD_LAUNCH_PLAN_H_

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "platform/thread_budget_selector.h"

namespace sam::platform {

/// Supported immutable launch-plan byte schemas.
enum class ThreadLaunchPlanSchema { kV1, kV2, kV3 };

/// Canonical rank placement fact used by selection and runtime preflight.
struct RankAffinityAssignment final {
  std::size_t scheduler_node_index;
  std::string node_topology_identity;
  std::size_t local_rank;
  std::size_t numa_id;
  std::vector<std::size_t> cpu_ids;
  std::string role;
};

/// Exact environment derived from one selected job-wide BLAS budget.
struct ThreadEnvironment final {
  std::size_t omp_num_threads;
  bool omp_dynamic;
  std::string omp_proc_bind;
  std::string omp_places;
  std::size_t omp_max_active_levels;
  std::string kml_blas_thread_type;
  std::size_t openblas_num_threads;
  std::size_t mkl_num_threads;
};

struct ThreadLaunchPlanInput final {
  std::vector<RankAffinityAssignment> assignments;
  std::string affinity_policy_sha256;
  ThreadBudgetSelection selection;
};

/// Strictly verified canonical pre-launch authority.
class VerifiedThreadLaunchPlan final {
 public:
  ThreadLaunchPlanSchema schema() const noexcept;
  const std::vector<RankAffinityAssignment> &assignments() const noexcept;
  const std::string &affinity_policy_sha256() const noexcept;
  const std::string &affinity_layout_sha256() const noexcept;
  const std::optional<std::string> &environment_profile_sha256()
      const noexcept;
  const ThreadBudgetSelection &selection() const noexcept;
  const ThreadEnvironment &environment() const noexcept;
  const std::string &canonical_document() const noexcept;
  const std::string &sha256() const noexcept;

 private:
  VerifiedThreadLaunchPlan(ThreadLaunchPlanSchema schema,
                           std::vector<RankAffinityAssignment> assignments,
                           std::string affinity_policy_sha256,
                           std::string affinity_layout_sha256,
                           std::optional<std::string>
                               environment_profile_sha256,
                           ThreadBudgetSelection selection,
                           ThreadEnvironment environment,
                           std::string canonical_document,
                           std::string sha256);

  ThreadLaunchPlanSchema schema_;
  std::vector<RankAffinityAssignment> assignments_;
  std::string affinity_policy_sha256_;
  std::string affinity_layout_sha256_;
  std::optional<std::string> environment_profile_sha256_;
  ThreadBudgetSelection selection_;
  ThreadEnvironment environment_;
  std::string canonical_document_;
  std::string sha256_;

  friend VerifiedThreadLaunchPlan VerifyThreadLaunchPlanDocument(
      std::string_view document);
};

/// Hashes only canonical placement/policy facts, not hostnames or timestamps.
std::string ComputeAffinityLayoutSha256(
    const std::vector<RankAffinityAssignment> &assignments,
    std::string_view affinity_policy_sha256);

/// Builds the exact canonical `sam.thread-launch-plan.v2` document.
std::string BuildThreadLaunchPlanDocument(const ThreadLaunchPlanInput &input);

/// Builds a canonical v3 plan bound to one verified environment profile.
std::string BuildThreadLaunchPlanV3Document(
    const ThreadLaunchPlanInput &input,
    std::string_view environment_profile_sha256);

/// Returns the stable user-visible label derived from verified selection data.
std::string HumanThreadSelectionLabel(
    const ThreadBudgetSelection &selection);

/// Strictly parses and recomputes layout, environment, and canonical bytes.
VerifiedThreadLaunchPlan VerifyThreadLaunchPlanDocument(
    std::string_view document);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_THREAD_LAUNCH_PLAN_H_
