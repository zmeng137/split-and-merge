#ifndef SAM_LINGSHENG_RESOURCE_PLAN_JSON_H_
#define SAM_LINGSHENG_RESOURCE_PLAN_JSON_H_
#include "sam_lingsheng/resource_plan.h"
#include "json.hpp"
namespace sam::lingsheng {
/** Serialize request/deployment input; this is not an executable plan. */
nlohmann::ordered_json ResourcePlanRequestToJson(const ResourcePlanRequest& request);
/** Strictly parse and check deployment input; an empty stage list is allowed.
 * BuildResourcePlan must validate the populated job before runtime use.
 */
ResourcePlanRequest ResourcePlanRequestFromJson(const nlohmann::ordered_json& document);
/** Canonical ordered serialization of the complete request and plan. */
nlohmann::ordered_json ResourcePlanToJson(const ResourcePlan& plan);
// Direct swap v2 omits diagnostic slices before JSON allocation; all other fields identical.
nlohmann::ordered_json ResourcePlanWithoutSliceDiagnosticsToJson(const ResourcePlan& plan);
/** Reject malformed fields and recompute all derived fields before accepting. */
ResourcePlan ResourcePlanFromJson(const nlohmann::ordered_json& document);
}  // namespace sam::lingsheng
#endif  // SAM_LINGSHENG_RESOURCE_PLAN_JSON_H_
