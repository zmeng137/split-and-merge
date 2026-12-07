#include "platforms/x86/swap_adapter.h"
#include "platforms/lingsheng/direct_swap_runtime.h"
#include "platforms/lingsheng/swap_group_policy.h"
#include <omp.h>
#include <stdexcept>
extern "C" void openblas_set_num_threads(int);
extern "C" int openblas_get_num_threads();
namespace sam::x86 {
namespace {void Require(bool ok,const char* message){if(!ok)throw std::invalid_argument(message);}}
void ConfigureSwapDeployment(lingsheng::ResourcePlanRequest& request) {
  Require(!request.requires_site_configuration,"deployment requires verified site configuration");
  Require(request.budget.node_cpus>=8,"x86 R8T1 requires at least eight allowed CPUs");
  // Validate, rather than erase, all derived assignments at the shared planner boundary.
  auto& r=request.resident;
  r.version=1;r.maximum_nodes=1;r.ranks_per_node=8;r.threads_per_rank=1;
  r.operation_reuse=true;r.shared_world=true;r.independent_residency=false;r.operation_pool=false;
  request.svd_profiles={{2147483647,1,8,1,2,4}};
  request.gemm_profiles=request.svd_profiles;request.svd_core_profiles.clear();
  request.platform_id="x86-openmpi-openblas-lp64";request.profile_id="fixed-1N-8R-1T";
}
void SwapGuard::Configure(lingsheng::DirectSwapLaunchArguments& args)const {
  args.thread_api=lingsheng::BlasThreadApi::kOpenBlas;
}
void SwapGuard::Validate(MPI_Comm world,const lingsheng::PreparedDirectSwapLaunch& launch)const {
  MPI_Comm shared=MPI_COMM_NULL;int size=0,local=0;
  Require(MPI_Comm_size(world,&size)==MPI_SUCCESS,"cannot read MPI world size");
  Require(MPI_Comm_split_type(world,MPI_COMM_TYPE_SHARED,0,MPI_INFO_NULL,&shared)==MPI_SUCCESS,"cannot determine shared-memory host");
  const auto status=MPI_Comm_size(shared,&local),freed=MPI_Comm_free(&shared);
  Require(status==MPI_SUCCESS&&freed==MPI_SUCCESS&&size==8&&local==8,"x86 requires eight MPI ranks on one shared-memory host");
  const auto& r=launch.plan.resources;
  Require(r.required_nodes==1&&r.world_ranks==8&&r.ranks_per_node==8&&r.threads_per_rank==1&&r.request.resident.shared_world,
          "x86 Torus requires a fixed 1N/8R/1T shared-world plan");
  for(const auto& group:lingsheng::FrozenSwapGroupRequests(launch.plan))
    Require(std::get<0>(group).size()==8&&std::get<3>(group)==1,"x86 Torus groups require R8/T1");
  omp_set_dynamic(0);omp_set_num_threads(1);openblas_set_num_threads(1);
  Require(omp_get_max_threads()==1&&openblas_get_num_threads()==1,"cannot enforce numerical threads T=1");
}
}
