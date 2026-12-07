#ifndef SAM_LINGSHENG_JOB_PLAN_JSON_H_
#define SAM_LINGSHENG_JOB_PLAN_JSON_H_
#include "platforms/lingsheng/job_plan.h"
namespace sam::lingsheng {
/** Serialize a complete launch plan. Resume artifacts identify their source. */
nlohmann::ordered_json JobPlanToJson(const PlannedSamJob&);
/** Rebuild every derived assignment from the original problem and deployment.
 * A plan is rejected when any field differs, including identities and owners.
 */
PlannedSamJob JobPlanFromJson(
    const nlohmann::ordered_json&, const std::filesystem::path& artifact_path);
}
#endif