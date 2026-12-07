#include "platforms/lingsheng/direct_swap_runtime.h"
#include "platforms/lingsheng/launch_plan_view.h"
#include "platforms/lingsheng/swap_group_policy.h"
#include "platforms/lingsheng/validation/collective_prepare.h"
#include "platforms/lingsheng/validation/string_agreement.h"
#include "io/sam_collective_file_io.h"
#include "core/strict_json.h"
#include <limits>
#include <numeric>
#include <set>
namespace sam::lingsheng {
namespace {
void Require(bool ok,const char* message){if(!ok)throw std::invalid_argument(message);}
class Activation final:public platform::NativeContainedGroupActivation {
 public: explicit Activation(std::unique_ptr<ScopedThreadPolicy> scope):scope_(std::move(scope)){}
 private:std::unique_ptr<ScopedThreadPolicy> scope_;
};
class Context final:public platform::NativeContainedGroupContext {
 public:
  Context(std::unique_ptr<platform::MpiCollectiveTransport> transport,BlasThreadApi api,std::size_t threads):transport_(std::move(transport)),api_(api),threads_(threads){}
  std::unique_ptr<platform::NativeContainedGroupActivation> Activate() override {
    std::unique_ptr<platform::NativeContainedGroupActivation> result;std::exception_ptr failure;
    try{auto scope=ApplyThreadPolicy(api_,threads_);Require(scope->applied_threads()==threads_,"native thread policy differs");result=std::make_unique<Activation>(std::move(scope));}catch(...){failure=std::current_exception();}
    AgreeGroupPreparation(*transport_,UINT64_C(0x5357415054485244),0,failure);
    return result;
  }
 private:std::unique_ptr<platform::MpiCollectiveTransport> transport_;BlasThreadApi api_;std::size_t threads_;
};
class Policy final:public platform::NativeContainedGroupPolicy {
 public:Policy(const SwapJobPlan& plan,BlasThreadApi api,platform::MpiCollectiveTransport& transport):allowed_(FrozenSwapGroupRequests(plan)),api_(api),transport_(transport){}
  std::shared_ptr<platform::NativeContainedGroupContext> Prepare(MPI_Comm world,const std::vector<std::size_t>& owners,std::array<std::size_t,2> grid,std::size_t tile,std::uint64_t scope,distributed::CollectiveTransport& world_transport,const std::shared_ptr<local::MemoryLedger>&,std::size_t threads)override {
    std::string id;
    validation::CollectivePrepare(world,"direct swap group metadata",[&]{Require(&world_transport==&transport_,"native group parent differs");RequireFrozenNativeGroupRequest(allowed_,owners,grid,tile,threads);id="swap-native-"+std::to_string(scope);});
    auto group=platform::BuildMpiOwnerSubgroupTransport(transport_,id,owners,1U<<20);
    std::shared_ptr<platform::NativeContainedGroupContext> result;
    validation::CollectivePrepare(world,"direct swap group context",[&]{if(group)result=std::make_shared<Context>(std::move(group),api_,threads);});
    return result;
  }
 private:NativeGroupRequests allowed_;BlasThreadApi api_;platform::MpiCollectiveTransport& transport_;
};
}
DirectSwapLaunchArguments ParseDirectSwapRunArguments(int argc,char** argv,int first,bool require_thread_api) {
  DirectSwapLaunchArguments result;std::set<std::string> seen;
  for(int i=first;i<argc;++i){const std::string key=argv[i];Require(i+1<argc&&seen.insert(key).second,"missing/duplicate swap option");const std::string value=argv[++i];Require(!value.empty(),"empty swap option");
    if(key=="--plan")result.plan_path=std::filesystem::absolute(value).lexically_normal();
    else if(key=="--thread-api"){Require(value=="kml"||value=="openblas","thread-api must be kml or openblas");result.thread_api=value=="kml"?BlasThreadApi::kKml:BlasThreadApi::kOpenBlas;}
    else if(key=="--performance-profile-root")result.performance_profile_root=std::filesystem::absolute(value).lexically_normal();
    else throw std::invalid_argument("unknown direct swap option");
  }
  Require(seen.count("--plan")&&(!require_thread_api||seen.count("--thread-api")),"swap run requires --plan and a backend thread API");return result;
}
PreparedDirectSwapLaunch ReadDirectSwapLaunch(MPI_Comm world,const DirectSwapLaunchArguments& args,benchmark::PerformanceProfileRecorder* recorder) {
  PreparedDirectSwapLaunch result;std::string options,plan_path,companion_path;
  validation::CollectivePrepare(world,"direct swap options",[&]{Require(args.plan_path.is_absolute()&&args.plan_path==args.plan_path.lexically_normal(),"swap plan path must be absolute normalized");Require(args.thread_api==BlasThreadApi::kKml||args.thread_api==BlasThreadApi::kOpenBlas,"invalid swap thread API");result.plan_path=args.plan_path;result.companion_path=args.plan_path.string()+".job.json";result.thread_api=args.thread_api;plan_path=result.plan_path.string();companion_path=result.companion_path.string();options=nlohmann::ordered_json::array({result.plan_path.generic_string(),static_cast<int>(args.thread_api),args.performance_profile_root?args.performance_profile_root->generic_string():""}).dump();});
  Require(validation::AllRanksEqualStrings(world,options),"direct swap options differ across ranks");
  result.plan_bytes=app::ReadAgreedProductTextFile(world,plan_path,recorder,16U<<20);
  result.companion_bytes=app::ReadAgreedProductTextFile(world,companion_path,recorder,16U<<20);
  validation::CollectivePrepare(world,"direct swap decode",[&]{ParseStrictJson(result.plan_bytes);ParseStrictJson(result.companion_bytes);result.plan=DecodeSwapLaunchPlanStructure(nlohmann::ordered_json::parse(result.plan_bytes),result.plan_path,nlohmann::ordered_json::parse(result.companion_bytes));int size=0;Require(MPI_Comm_size(world,&size)==MPI_SUCCESS&&size>0&&static_cast<std::size_t>(size)==result.plan.resources.world_ranks,"runtime MPI pool differs from saved plan");});
  return result;
}
std::unique_ptr<PreparedDirectSwapRuntime> PrepareDirectSwapRuntime(MPI_Comm world,const PreparedDirectSwapLaunch& launch,benchmark::PerformanceProfileRecorder* recorder) {
  std::unique_ptr<PreparedDirectSwapRuntime> result;std::vector<std::size_t> order;std::string group_id;
  validation::CollectivePrepare(world,"direct swap accounting",[&]{int size=0;Require(MPI_Comm_size(world,&size)==MPI_SUCCESS&&size>0&&static_cast<std::size_t>(size)==launch.plan.resources.world_ranks,"runtime MPI pool differs from saved plan");result=std::make_unique<PreparedDirectSwapRuntime>();constexpr auto unlimited=std::numeric_limits<std::size_t>::max();result->ledger=local::MemoryLedger::Create({unlimited,unlimited,std::nullopt});order.resize(launch.plan.resources.world_ranks);std::iota(order.begin(),order.end(),0);group_id="swap-direct-world-v1";});
  auto transport=platform::BuildMpiRankOrderTransport(world,group_id,order,1U<<20,recorder);
  // A failed shared control-block allocation leaves the unique owner intact.
  // Both owners outlive failure agreement, including communicator destruction.
  validation::CollectivePrepare(world,"direct swap transport ownership",[&]{result->transport=std::move(transport);});
  validation::CollectivePrepare(world,"direct swap native policy",[&]{result->native_policy=std::make_shared<Policy>(launch.plan,launch.thread_api,*result->transport);});
  return result;
}
}
