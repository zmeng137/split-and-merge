#include "sam_lingsheng/launch_runtime.h"
#include "sam_lingsheng/job_plan_json.h"
#include "sam_lingsheng/swap_job_plan.h"
#include "sam_lingsheng/resource_plan_json.h"
#include "sam_lingsheng/allocation.h"
#include "app/sam_collective_file_io.h"
#include "contracts/strict_json.h"
#include "contracts/sha256.h"
#include "benchmark/performance_profile.h"
#include "benchmark/compute_probe.h"
#include "benchmark/post_startup_trace.h"
#include "local/memory_budget.h"
#include "local/local_errors.h"
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <set>
namespace sam::lingsheng {
namespace {
namespace fs=std::filesystem;
using Json=nlohmann::ordered_json;
constexpr auto kMaximumJsonBytes=kMaximumLaunchJsonBytes;
void Require(bool valid,const char* message) { if(!valid) throw std::invalid_argument(message); }
fs::path Absolute(const std::string& text) {
  Require(!text.empty(),"empty path"); return fs::absolute(text).lexically_normal();
}
Json StrictOrdered(const std::string& bytes) { sam::ParseStrictJson(bytes);return Json::parse(bytes); }
const std::string& Required(const LingShengLaunchArguments& args,const char* key) {
  const auto found=args.values.find(key);
  Require(found!=args.values.end(),"missing required option");return found->second;
}
template<class Body> void Agreed(MPI_Comm world,Body&& body) {
  std::exception_ptr failure;
  try { body(); } catch(...) { failure=std::current_exception(); }
  int local=failure ? 1 : 0,any=0;
  Require(MPI_Allreduce(&local,&any,1,MPI_INT,MPI_MAX,world)==MPI_SUCCESS,"MPI agreement failed");
  if(!any) return;
  if(failure) std::rethrow_exception(failure);
  throw std::runtime_error("another rank rejected LingSheng launch input");
}
std::string ReadAgreed(MPI_Comm world,const fs::path& path,
                      sam::benchmark::PerformanceProfileRecorder* recorder) {
  std::string filename;
  Agreed(world,[&] { filename=path.string(); });
  return sam::app::ReadAgreedProductTextFile(world,filename,recorder,kMaximumJsonBytes);
}

}
// The constructor is confined to this translation unit. Only Read seals a plan
// produced by the complete deterministic authentication above.
class AuthenticatedSwapLaunch final {
 private:
  friend class AuthenticatedCircuitLaunch;
  friend PreparedLingShengLaunch ReadLingShengLaunch(MPI_Comm,const LingShengLaunchArguments&,bool,benchmark::PerformanceProfileRecorder*);
  AuthenticatedSwapLaunch(std::shared_ptr<const SwapJobPlan> plan,
      const PreparedLingShengLaunch& launch):plan_(std::move(plan)),
      plan_bytes_(launch.plan_bytes),companion_bytes_(launch.companion_bytes),
      plan_path_(launch.plan_path),companion_path_(launch.companion_path),
      context_path_(launch.context_path),view_(View(launch.view)),configuration_(Configuration(launch)),
      resources_(launch.view.swap_resources) {}
 public:
  const SwapJobPlan& Consume(const PreparedLingShengLaunch& launch,std::optional<std::size_t> tile)const {
    Require(launch.plan_bytes==plan_bytes_&&launch.companion_bytes==companion_bytes_&&
        launch.plan_path==plan_path_&&launch.companion_path==companion_path_&&
        launch.context_path==context_path_&&View(launch.view)==view_&&
        Configuration(launch)==configuration_&&launch.view.swap_resources==resources_,"prepared swap launch identity changed after authentication");
    Require(!tile||*tile==plan_->moment_tile,"swap moment tile differs from authenticated plan");
    return *plan_;
  }
 private:
  static std::string View(const AuthenticatedLaunchPlanView& v){
    Json value={{"resources",ResourcePlanToJson(v.resources)},
      {"context",v.expected_context_path.generic_string()},{"scientific",v.scientific_fingerprint}};
    if(v.scheduler_allocation_limit_bytes)value["allocation"]=*v.scheduler_allocation_limit_bytes;
    return value.dump();
  }
  static std::string Configuration(const PreparedLingShengLaunch& launch){
    const auto& c=launch.configuration;const auto& b=c.live_binding;
    Json j={{"api",static_cast<int>(c.thread_api)},{"manifests",c.group_qualification_manifests},
      {"binding",{b.plan_sha256,b.job_sha256,b.sam_binary_sha256,b.qualifier_binary_sha256,b.ccs_job_id}}};
    if(c.resume_checkpoint_path)j["resume"]=*c.resume_checkpoint_path;
    if(c.live_qualification_receipt)j["receipt"]=*c.live_qualification_receipt;
    if(launch.preflight){const auto& p=*launch.preflight;
      j["preflight"]={p.platform_context_path.generic_string(),p.launch_plan_path.generic_string()};
      for(const auto* path:{&p.environment_profile_path,&p.thread_context_path,&p.catalog_path})
        j["preflight"].push_back(*path?Json((*path)->generic_string()):Json(nullptr));
    }
    return j.dump();
  }
  const std::shared_ptr<const SwapJobPlan> plan_;
  const std::string plan_bytes_,companion_bytes_;
  const fs::path plan_path_,companion_path_,context_path_;
  const std::string view_,configuration_;
  const std::shared_ptr<const AuthenticatedSwapResources> resources_;
};
// Private immutable ownership; callers cannot mint or transplant a plan seal.
class AuthenticatedCircuitLaunch final {
 private:
  friend PreparedLingShengLaunch ReadLingShengLaunch(MPI_Comm,const LingShengLaunchArguments&,bool,benchmark::PerformanceProfileRecorder*);
  AuthenticatedCircuitLaunch(std::shared_ptr<const PlannedSamJob> plan,
      const PreparedLingShengLaunch& launch):plan_(std::move(plan)),
      plan_bytes_(launch.plan_bytes),companion_bytes_(launch.companion_bytes),
      plan_path_(launch.plan_path),companion_path_(launch.companion_path),
      context_path_(launch.context_path),view_(AuthenticatedSwapLaunch::View(launch.view)),
      configuration_(AuthenticatedSwapLaunch::Configuration(launch)),
      swap_resources_(launch.view.swap_resources) {}
 public:
  const PlannedSamJob& Consume(const PreparedLingShengLaunch& launch)const {
    Require(launch.plan_bytes==plan_bytes_&&launch.companion_bytes==companion_bytes_&&
        launch.plan_path==plan_path_&&launch.companion_path==companion_path_&&
        launch.context_path==context_path_&&AuthenticatedSwapLaunch::View(launch.view)==view_&&
        AuthenticatedSwapLaunch::Configuration(launch)==configuration_&&
        launch.view.swap_resources==swap_resources_,
        "prepared circuit launch identity changed after authentication");
    return *plan_;
  }
 private:
  const std::shared_ptr<const PlannedSamJob> plan_;
  const std::string plan_bytes_,companion_bytes_;
  const fs::path plan_path_,companion_path_,context_path_;
  const std::string view_,configuration_;
  const std::shared_ptr<const AuthenticatedSwapResources> swap_resources_;
};
const PlannedSamJob& ConsumeAuthenticatedCircuitPlan(const PreparedLingShengLaunch& launch){
  Require(static_cast<bool>(launch.authenticated_circuit_),"missing authenticated circuit launch");
  return launch.authenticated_circuit_->Consume(launch);
}
const SwapJobPlan& ConsumeAuthenticatedSwapPlan(const PreparedLingShengLaunch& launch,
    std::optional<std::size_t> tile){
  benchmark::RecordPostStartup(benchmark::PostStartupStage::kPlanConsumptionBegin,benchmark::PostStartupIdentity(launch.plan_bytes));
  Require(static_cast<bool>(launch.authenticated_swap_),"missing authenticated swap launch");
  const auto& plan=launch.authenticated_swap_->Consume(launch,tile);
  benchmark::RecordPostStartup(benchmark::PostStartupStage::kPlanConsumptionEnd,benchmark::PostStartupIdentity(launch.plan_bytes));
  return plan;
}
const AuthenticatedSwapResources& ConsumeAuthenticatedSwapResources(const PreparedLingShengLaunch& launch){
  const auto& plan=ConsumeAuthenticatedSwapPlan(launch);
  Require(launch.view.swap_resources && &launch.view.swap_resources->swap_plan()==&plan,
      "authenticated resource capability does not own the launch plan");
  return *launch.view.swap_resources;
}
LingShengLaunchArguments ParseLingShengRunArguments(int argc,char** argv,int first,bool torus) {
  return app::ParseSamRunArguments(argc,argv,first,torus);
}
PreparedLingShengLaunch ReadLingShengLaunch(MPI_Comm world,
    const LingShengLaunchArguments& args,bool torus,
    benchmark::PerformanceProfileRecorder* recorder) {
    std::optional<fs::path> path;
    std::uint64_t fingerprint=14695981039346656037ULL ^ static_cast<std::uint64_t>(torus);
    Agreed(world,[&] {
      path.emplace(Absolute(Required(args,"--plan")));
      if(torus) Require(!args.diagnostic && !args.values.count("--representation") &&
          !args.values.count("--factor-diagnostics") && !args.values.count("--layer-gate-root") &&
          !args.values.count("--resume"),"unsupported torus launch option");
      // Agree all adapter options before any variable-length collective loop.
      for(const auto& item:args.values)
        for(const auto& text:{item.first,item.second}) {
          for(unsigned char byte:text) fingerprint=(fingerprint^byte)*1099511628211ULL;
          fingerprint=(fingerprint^0xff)*1099511628211ULL;
        }
      for(const auto& text:args.qualifications) {
        for(unsigned char byte:text) fingerprint=(fingerprint^byte)*1099511628211ULL;
        fingerprint=(fingerprint^0xff)*1099511628211ULL;
      }
    });
    std::uint64_t minimum=0,maximum=0;
    Require(MPI_Allreduce(&fingerprint,&minimum,1,MPI_UINT64_T,MPI_MIN,world)==MPI_SUCCESS,
            "MPI launch-option minimum agreement failed");
    Require(MPI_Allreduce(&fingerprint,&maximum,1,MPI_UINT64_T,MPI_MAX,world)==MPI_SUCCESS,
            "MPI launch-option maximum agreement failed");
    Require(minimum==maximum,"LingSheng launch options differ across ranks");
    const auto text=ReadAgreed(world,*path,recorder);
    const auto companion=ReadAgreed(world,fs::path(path->string()+".job.json"),recorder);
    PreparedLingShengLaunch result;
    std::shared_ptr<const SwapJobPlan> authenticated_swap;
    std::shared_ptr<const PlannedSamJob> authenticated_circuit;
    auto& config=result.configuration;
    Agreed(world,[&] {
      result.plan_path=*path; result.companion_path=path->string()+".job.json";
      result.plan_bytes=text; result.companion_bytes=companion;
      const auto document=StrictOrdered(text);
      Require(torus ? IsSwapJobPlanSchema(document.at("schema").get<std::string>()) : document.at("schema")=="sam.lingsheng.job_plan.v1",
          "launch command and plan schema differ");
    });
    benchmark::RecordPostStartup(benchmark::PostStartupStage::kPlanAuthenticationBegin,benchmark::PostStartupIdentity(text));
    std::optional<SwapPlanReceiptInput> plan_receipt;
    std::optional<fs::path> authentication_path;
    Agreed(world,[&] {
      const bool supplied=args.values.count("--plan-receipt")!=0;
      Require(supplied==(args.values.count("--plan-receipt-sha256")!=0),"plan receipt requires paired digest");
      if(supplied) {
        authentication_path=Absolute(args.values.at("--plan-receipt"));
        plan_receipt.emplace(SwapPlanReceiptInput{"",args.values.at("--plan-receipt-sha256"),
          fs::canonical("/proc/self/exe"),Absolute(Required(args,"--qualification-tool"))});
      }
    });
    if(authentication_path)plan_receipt->bytes=ReadAgreed(world,*authentication_path,recorder);
    result.view=AuthenticateLaunchPlanCollectively(world,text,*path,companion,&authenticated_swap,
      plan_receipt?&*plan_receipt:nullptr,torus?nullptr:&authenticated_circuit);
    benchmark::RecordPostStartup(benchmark::PostStartupStage::kPlanAuthenticationEnd,benchmark::PostStartupIdentity(text));
    Agreed(world,[&] {
      result.context_path=result.view.expected_context_path;
      if(args.values.count("--platform-context")) {
        result.context_path=Absolute(args.values.at("--platform-context"));
        // OBC may separately bind a legacy thread-preflight base context. Its
        // scientific COMPLETE path still comes from the authenticated job.
        if(torus) Require(result.context_path==result.view.expected_context_path,"launch context path differs from frozen plan");
      }
      if(torus) {
        Require(args.values.count("--platform-context")!=0,"torus launch requires --platform-context");
        int size=0;
        Require(MPI_Comm_size(world,&size)==MPI_SUCCESS,"MPI launch world size failed");
        Require(size>0 && static_cast<std::size_t>(size)==result.view.resources.world_ranks,
            "runtime MPI pool differs from planned world");
      }
      const auto& api=Required(args,"--thread-api");
      Require(api=="kml" || api=="openblas","thread-api must be kml or openblas");
      config.thread_api=api=="kml" ? BlasThreadApi::kKml : BlasThreadApi::kOpenBlas;
      if(args.values.count("--representation")) {
        const auto& representation=args.values.at("--representation");
        Require(representation=="dense","this production binary requires dense ScaLAPACK execution; factor/PRIMME is removed");
      }
      if(args.values.count("--factor-diagnostics")) {
        Require(false,"factor-diagnostics is unavailable in ScaLAPACK production execution");
      }
      if(!torus) {
        Require(static_cast<bool>(authenticated_circuit),"missing authenticated circuit plan");
        if(authenticated_circuit->resume_checkpoint)
          config.resume_checkpoint_path=authenticated_circuit->resume_checkpoint->string();
      }
      // An explicit torus context is required independently of thread preflight.
      // Any supplied thread evidence retains the old exact paired-path rules.
      if(torus) {
        auto optional_path=[&](const char* key)->std::optional<fs::path> {
          if(!args.values.count(key)) return std::nullopt;
          return Absolute(args.values.at(key));
        };
        auto environment=optional_path("--environment-profile");
        auto thread=optional_path("--thread-context");
        auto catalog=optional_path("--thread-catalog");
        auto launch=optional_path("--thread-launch-plan");
        if(environment || thread || catalog || launch) {
          Require(launch.has_value(),"platform context and launch plan are required together");
          if(environment) Require(!thread,"current profile-bound preflight rejects thread context");
          else Require(thread && catalog,"legacy preflight requires thread context and catalog");
          result.preflight.emplace(platform::ThreadRuntimePreflightPaths{
              result.context_path,*launch,environment,thread,catalog});
        }
      }
      Require(!args.qualifications.empty(),"qualified subgroup manifests are required");
      config.group_qualification_manifests.reserve(args.qualifications.size());
    });
    for(const auto& file:args.qualifications) {
      std::optional<fs::path> manifest;
      Agreed(world,[&] { manifest.emplace(Absolute(file)); });
      const auto bytes=ReadAgreed(world,*manifest,recorder);
      Agreed(world,[&] {
        // Qualification signatures include canonical field order; retain exact bytes.
        (void)sam::platform::ParseGenericMpiQualificationManifest(bytes);
        config.group_qualification_manifests.push_back(bytes);
      });
    }
    std::optional<fs::path> receipt_path,tool_path;
    Agreed(world,[&] {
      const bool live=args.values.count("--live-qualification")!=0;
      Require(live==(args.values.count("--qualification-tool")!=0),
              "live-qualification and qualification-tool must be supplied together");
      if(live) {
        receipt_path=Absolute(args.values.at("--live-qualification"));
        tool_path=Absolute(args.values.at("--qualification-tool"));
      }
    });
    if(receipt_path) {
      const auto receipt=ReadAgreed(world,*receipt_path,recorder);
      Agreed(world,[&] {
        auto hash=[](const std::string& bytes) {
          return sam::Sha256Hex(sam::ComputeSha256(
              reinterpret_cast<const std::uint8_t*>(bytes.data()),bytes.size()));
        };
        const char* job_id=std::getenv("CCS_JOB_ID");
        Require(job_id && *job_id,"live qualification requires CCS_JOB_ID");
        Require(receipt.size()<=1U<<20,"live qualification exceeds receipt size bound");
        config.live_qualification_receipt=receipt;
        config.live_binding={hash(text),hash(companion),
          sam::Sha256Hex(sam::ComputeFileSha256(fs::canonical("/proc/self/exe"))),
          sam::Sha256Hex(sam::ComputeFileSha256(*tool_path)),job_id};
      });
    }
    Agreed(world,[&]{
      if(authenticated_swap)result.authenticated_swap_=std::shared_ptr<const AuthenticatedSwapLaunch>(new AuthenticatedSwapLaunch(std::move(authenticated_swap),result));
      if(authenticated_circuit)result.authenticated_circuit_=std::shared_ptr<const AuthenticatedCircuitLaunch>(new AuthenticatedCircuitLaunch(std::move(authenticated_circuit),result));
    });
    return result;
}
}
