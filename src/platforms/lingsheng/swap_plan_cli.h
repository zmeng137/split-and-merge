#ifndef SAM_LINGSHENG_SWAP_PLAN_CLI_H_
#define SAM_LINGSHENG_SWAP_PLAN_CLI_H_
#include "app/sam_run_cli.h"
#include "platforms/lingsheng/resource_plan.h"
namespace sam::lingsheng {
bool IsSwapInput(const std::filesystem::path&);
using SwapDeploymentAdapter = void (*)(ResourcePlanRequest&);
int PlanSwap(const app::SamRunArguments&,SwapDeploymentAdapter = nullptr);
}
#endif
