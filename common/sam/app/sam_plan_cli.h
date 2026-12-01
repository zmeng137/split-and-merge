#ifndef SAM_APP_SAM_PLAN_CLI_H_
#define SAM_APP_SAM_PLAN_CLI_H_

#include "app/sam_run_cli.h"
#include "json.hpp"

#include <cstdint>

namespace sam::app {
/// Shared circuit planning syntax. Platforms own deployment and resume support.
SamRunArguments ParseSamPlanArguments(int argc, char** argv);
/// Freeze new CLI plans after validating the supplied scientific report. A null
/// job denotes Torus, whose profiling policy lives only in the deployment.
/// Legacy plan readers must not call this environment-dependent helper.
void FreezeSamPlanPerformanceProfile(const SamRunArguments& args,
    nlohmann::ordered_json* circuit_job, bool& deployment_enabled,
    std::uint64_t& deployment_capacity);
}  // namespace sam::app
#endif
