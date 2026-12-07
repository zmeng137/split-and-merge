#ifndef SAM_X86_SWAP_ADAPTER_H_
#define SAM_X86_SWAP_ADAPTER_H_
#include "platforms/lingsheng/resource_plan.h"
#include "platforms/lingsheng/swap_run.h"
namespace sam::x86 {
void ConfigureSwapDeployment(lingsheng::ResourcePlanRequest&);
class SwapGuard final:public lingsheng::SwapRunGuard {
 public:
  void Configure(lingsheng::DirectSwapLaunchArguments&)const override;
  void Validate(MPI_Comm,const lingsheng::PreparedDirectSwapLaunch&)const override;
};
}
#endif
