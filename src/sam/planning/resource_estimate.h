#ifndef SAM_PLANNING_RESOURCE_ESTIMATE_H_
#define SAM_PLANNING_RESOURCE_ESTIMATE_H_
#include "json.hpp"
namespace sam::planning {
// Advisory totals only. Never use these in place of platform memory admission
// or a selected deployment's CPU allocation.
nlohmann::ordered_json BuildResourceEstimate(const nlohmann::ordered_json& scientific);
}
#endif
