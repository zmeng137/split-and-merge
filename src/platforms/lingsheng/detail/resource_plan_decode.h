#ifndef SAM_LINGSHENG_DETAIL_RESOURCE_PLAN_DECODE_H_
#define SAM_LINGSHENG_DETAIL_RESOURCE_PLAN_DECODE_H_
#include "platforms/lingsheng/resource_plan_json.h"
namespace sam::lingsheng::detail {
// Structural decoding only: exact field names and integer types, no planning.
// This grants NO execution authority. Callers must either compare a complete
// deterministic rebuild or hold exact collective attestation of these bytes.
ResourcePlan DecodeResourcePlanStructure(const nlohmann::ordered_json&);
}
#endif
