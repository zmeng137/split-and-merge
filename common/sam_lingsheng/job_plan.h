#ifndef SAM_LINGSHENG_JOB_PLAN_H_
#define SAM_LINGSHENG_JOB_PLAN_H_

#include "app/sam_job_contract.h"
#include "distributed/canonical_distributed_checkpoint_v2.h"
#include "sam_lingsheng/parallel_regroup.h"

namespace sam::lingsheng {

/** Stable storage identity for an ordered interval of physical sites. */
struct BlockStorageBinding {
  std::vector<std::size_t> physical_site_ids;
  std::uint64_t storage_id = 0;
  // Empty for legacy interval-only plans; otherwise disambiguates frozen owners.
  std::vector<std::size_t> partition_widths = {};
};

struct PlannedSamJob {
  sam::app::SamJobRequest job;
  ResourcePlan resources;
  std::vector<RegroupTransitionAssignment> transitions;
  bool diagnostic_retention = false;
  std::vector<distributed::LogicalBlockRecord> resume_blocks;
  nlohmann::ordered_json input_document;
  std::vector<BlockStorageBinding> storage_bindings;
  ResourcePlanRequest deployment_request;
  std::optional<std::filesystem::path> resume_checkpoint = std::nullopt;
};

/** Derive conservative geometry from SAM's parsed topology and retention.
 * A resume caller supplies the checkpoint's authenticated logical block index;
 * dimensions larger than chi_max are retained in the old-state bound.
 * Queue capacity and idle-node counts never enter this function.
 * align_resident_output=false is used only to verify immutable legacy plans.
 */
PlannedSamJob BuildJobResourcePlan(
    const nlohmann::ordered_json& job_document,
    const std::filesystem::path& job_file,
    ResourcePlanRequest deployment, bool diagnostic_retention = false,
    const std::vector<distributed::LogicalBlockRecord>& resume_blocks = {},
    bool align_resident_output = true, bool balanced_resident_output = true,
    std::uint64_t native_memory_version = 2,
    std::uint64_t packed_frame_elements = std::uint64_t{1} << 22);

}  // namespace sam::lingsheng
#endif  // SAM_LINGSHENG_JOB_PLAN_H_
