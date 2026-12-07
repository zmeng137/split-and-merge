#ifndef SAM_LINGSHENG_SWAP_RUN_H_
#define SAM_LINGSHENG_SWAP_RUN_H_
#include <mpi.h>
namespace sam::app {struct SamProductMpiContext;}
namespace sam::lingsheng {
struct DirectSwapLaunchArguments;
struct PreparedDirectSwapLaunch;
class SwapRunGuard {
 public:
  virtual ~SwapRunGuard()=default;
  virtual void Configure(DirectSwapLaunchArguments&)const=0;
  virtual void Validate(MPI_Comm,const PreparedDirectSwapLaunch&)const=0;
};
int RunSwapMain(int argc,char** argv,const SwapRunGuard* = nullptr);
int RunSwapInContext(const app::SamProductMpiContext&,const SwapRunGuard* = nullptr);
}
#endif
