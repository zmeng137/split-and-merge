#include "platforms/lingsheng/swap_run.h"
#include "platforms/lingsheng/zn_swap_run.h"
#include "platforms/lingsheng/swap_plan_cli.h"
#include "platforms/lingsheng/run_dispatch.h"
#include "app/sam_job_entry.h"
#include "app/sam_plan_cli.h"
#include "io/sam_collective_file_io.h"
#include "profiling/lingsheng_benchmark_inputs.h"
#include "profiling/native_startup_trace.h"
#include "core/strict_json.h"
#include "core/sha256.h"
#include "runtime/generic_mpi_qualification.h"
#include "io/distributed_checkpoint_v2.h"
#include "io/circuit_ir_v2_adapter.h"
#include "io/stage6_result_bundle.h"
#include "models/circuit_materializer.h"
#include "platforms/lingsheng/job_plan_json.h"
#include "platforms/lingsheng/swap_job_plan.h"
#include "platforms/lingsheng/launch_plan_view.h"
#include "platforms/lingsheng/resource_plan_json.h"
#include "platforms/lingsheng/runtime.h"
#include "platforms/lingsheng/launch_runtime.h"
#include "planning/scientific_plan.h"

#include <mpi.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>

namespace {
namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;
using namespace sam::lingsheng;
constexpr std::size_t kMaximumJsonBytes = 16U << 20;
void Require(bool valid,const char* message) {
  if(!valid) throw std::invalid_argument(message);
}
fs::path Absolute(const std::string& text) {
  Require(!text.empty(),"empty path");
  return fs::absolute(text).lexically_normal();
}
std::string ReadText(const fs::path& path) {
  Require(fs::file_size(path)<=kMaximumJsonBytes,"JSON input exceeds size limit");
  std::ifstream input(path,std::ios::binary);
  Require(static_cast<bool>(input),"cannot open JSON input");
  std::string bytes;
  char chunk[4096];
  while(input) {
    input.read(chunk,sizeof(chunk));
    const auto count=static_cast<std::size_t>(input.gcount());
    Require(count<=kMaximumJsonBytes-bytes.size(),"JSON input exceeds size limit");
    bytes.append(chunk,count);
  }
  Require(input.eof(),"cannot read JSON input");
  return bytes;
}
Json StrictOrdered(const std::string& bytes) {
  sam::ParseStrictJson(bytes);  // Reject duplicate keys before preserving canonical order.
  return Json::parse(bytes);
}
Json ReadJson(const fs::path& path) { return StrictOrdered(ReadText(path)); }
/** Publish only into a fresh name; failure never truncates an existing file. */
void WriteExclusive(const fs::path& path,const std::string& bytes) {
  const int fd=::open(path.c_str(),O_CREAT|O_EXCL|O_WRONLY,0600);
  Require(fd>=0,"output already exists or cannot be created");
  try {
    std::size_t offset=0;
    while(offset<bytes.size()) {
      const auto written=::write(fd,bytes.data()+offset,bytes.size()-offset);
      if(written<0 && errno==EINTR) continue;
      Require(written>0,"cannot write output");
      offset+=static_cast<std::size_t>(written);
    }
    Require(::fsync(fd)==0,"cannot sync output");
  } catch(...) { ::close(fd); throw; }
  Require(::close(fd)==0,"cannot close output");
}
// Publish the complete read-only receipt atomically; link never replaces a name.
void PublishPlanReceipt(const fs::path& path,const std::string& bytes) {
  std::string temporary=path.string()+".pending-XXXXXX";
  const int fd=::mkstemp(temporary.data());
  Require(fd>=0,"cannot create receipt temporary");
  bool closed=false;
  try {
    std::size_t offset=0;
    while(offset<bytes.size()) {
      const auto count=::write(fd,bytes.data()+offset,bytes.size()-offset);
      if(count<0&&errno==EINTR)continue;
      Require(count>0,"cannot write receipt");offset+=static_cast<std::size_t>(count);
    }
    Require(::fchmod(fd,0400)==0&&::fsync(fd)==0,"cannot freeze receipt");
    const auto close_status=::close(fd);closed=true;
    Require(close_status==0,"cannot close receipt");
    Require(::link(temporary.c_str(),path.c_str())==0,"receipt already exists or cannot be published");
    Require(::unlink(temporary.c_str())==0,"cannot remove receipt temporary");
  } catch(...) {if(!closed)::close(fd);::unlink(temporary.c_str());throw;}
}
using Arguments = LingShengLaunchArguments;
Arguments Parse(int argc,char** argv,bool run,bool torus=false) {
  if(run) return ParseLingShengRunArguments(argc,argv,2,false);
  Arguments result;
  const std::set<std::string> keys=torus ? std::set<std::string>{"--job","--deployment","--output","--result-root","--scientific-plan"} : std::set<std::string>{
    "--job","--deployment","--output","--resume","--plan","--scientific-plan",
    "--qualification-tool","--plan-receipt","--plan-receipt-sha256"};
  for(int i=2;i<argc;++i) {
    const std::string key=argv[i];
    if(!torus && key=="--diagnostic-retention") {
      Require(!result.diagnostic,"duplicate diagnostic flag"); result.diagnostic=true; continue;
    }
    Require(i+1<argc,"option requires a value");
    const std::string value=argv[++i];
    Require(keys.count(key)!=0,"unknown option");
    Require(result.values.emplace(key,value).second,"duplicate option");
  }
  return result;
}
const std::string& Required(const Arguments& args,const char* key) {
  const auto found=args.values.find(key);
  Require(found!=args.values.end(),"missing required option"); return found->second;
}
int PlanAuthenticationCommand(const Arguments& args,bool create) {
  const auto path=Absolute(Required(args,"--plan"));
  const auto bytes=ReadText(path),companion=ReadText(path.string()+".job.json");
  if(create) {
    Require(args.values.size()==3&&!args.diagnostic,"attest-plan requires plan, qualification-tool and output");
    const auto receipt=CreateSwapPlanReceipt(bytes,path,companion,fs::canonical("/proc/self/exe"),
        Absolute(Required(args,"--qualification-tool")));
    PublishPlanReceipt(Absolute(Required(args,"--output")),receipt);
    std::cout<<StrictOrdered(bytes).at("resources").dump()<<'\n';
  } else {
    Require(args.values.size()==4&&!args.diagnostic,"receipt verification requires plan, receipt, digest and qualification-tool");
    const auto receipt_path=Absolute(Required(args,"--plan-receipt"));
    Require(fs::file_size(receipt_path)<=(16U<<10),"plan receipt exceeds bound");
    const SwapPlanReceiptInput receipt{ReadText(receipt_path),Required(args,"--plan-receipt-sha256"),
      fs::canonical("/proc/self/exe"),Absolute(Required(args,"--qualification-tool"))};
    const auto plan=AuthenticateLaunchPlanWithReceipt(bytes,path,companion,receipt);
    std::cout<<ResourcePlanToJson(plan.resources).dump()<<'\n';
  }
  return 0;
}
void ValidateScience(const Arguments& args,const Json& input,const fs::path& job_file) {
  if(args.values.count("--scientific-plan"))
    sam::planning::ValidateScientificPlan(ReadJson(Absolute(args.values.at("--scientific-plan"))),input,job_file);
  else (void)sam::planning::BuildScientificPlan(input,job_file);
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
class Adapter final : public sam::app::SamJobExecutionAdapter {
 public:
  explicit Adapter(Arguments args): args_(std::move(args)) {}
  std::size_t MaximumInputBytes() const noexcept override { return kMaximumJsonBytes; }
  std::unique_ptr<sam::app::SamDistributedExecutionExtension> BuildExtension(
      const sam::app::SamJobRequest& job,MPI_Comm world,
      sam::benchmark::PerformanceProfileRecorder* recorder) const override {
    auto launch=ReadLingShengLaunch(world,args_,false,recorder);
    const PlannedSamJob* plan=nullptr;
    Agreed(world,[&] {
      plan=&ConsumeAuthenticatedCircuitPlan(launch);
      Require(plan->job.fingerprint==job.fingerprint,"companion job differs from frozen plan");
    });
    auto& config=launch.configuration;
    std::unique_ptr<sam::app::SamDistributedExecutionExtension> extension;
    Agreed(world,[&] { extension=std::make_unique<LingShengExecutionExtension>(*plan,std::move(config)); });
    return extension;
  }
 private:
  const Arguments args_;
};
int Plan(const Arguments& args) {
  Require(!args.values.count("--plan"),"plan does not accept --plan");
  Require(!args.values.count("--result-root"),"circuit output is configured in the job execution document");
  const auto job_file=Absolute(Required(args,"--job"));
  const auto output=Absolute(Required(args,"--output"));
  const fs::path companion=output.string()+".job.json";
  Require(!fs::exists(output) && !fs::exists(companion),"choose fresh plan and companion output names");
  auto input=ReadJson(job_file);
  ValidateScience(args,input,job_file);
  auto deployment=ResourcePlanRequestFromJson(ReadJson(Absolute(Required(args,"--deployment"))));
  sam::app::FreezeSamPlanPerformanceProfile(args,&input,
      deployment.budget.performance_profile_enabled,
      deployment.budget.performance_profile_interval_capacity);
  std::vector<sam::distributed::LogicalBlockRecord> blocks;
  std::optional<fs::path> checkpoint;
  if(args.values.count("--resume")) {
    checkpoint.emplace(Absolute(args.values.at("--resume")));
    sam::benchmark::LingshengReadOnlyCheckpointIo io(*checkpoint);
    const auto inspected=sam::distributed::InspectPublishedDistributedCheckpointV2(io,kMaximumJsonBytes);
    Require(!std::holds_alternative<sam::distributed::AppliedNormalizationRecord>(
                inspected.header.normalization),
            "resume requires an intermediate checkpoint before final normalization");
    const auto initial=BuildJobResourcePlan(input,job_file,deployment,args.diagnostic);
    const auto resolved=sam::MaterializeDirectCircuitIrV2(initial.job.circuit);
    const auto adapted=sam::AdaptResolvedCircuitToV2(resolved);
    Require(inspected.header.identity.source_circuit_fingerprint==adapted.circuit_ir.fingerprint &&
            inspected.header.identity.completed_layer_count<=adapted.circuit_ir.layers.size(),
            "checkpoint must match the Stage6 adapted circuit; native direct checkpoints require their original entry");
    blocks=inspected.header.logical_blocks;
  }
  auto plan=BuildJobResourcePlan(input,job_file,deployment,args.diagnostic,blocks);
  plan.resume_checkpoint=checkpoint;
  const auto artifact=JobPlanToJson(plan).dump(2)+"\n";
  const auto job=plan.job.canonical_document.dump(2)+"\n";
  Require(artifact.size()<=kMaximumJsonBytes && job.size()<=kMaximumJsonBytes,
          "generated plan or companion exceeds JSON size limit");
  // The plan is published last: its presence means the companion was completed.
  WriteExclusive(companion,job);
  WriteExclusive(output,artifact);
  std::cout<<output.string()<<'\n'; return 0;
}
int RunCircuit(const sam::app::SamProductMpiContext& context,const Arguments& args) {
  std::vector<std::string> words;std::vector<char*> argv;
  std::unique_ptr<Adapter> adapter;
  Agreed(context.world,[&]{
    const auto plan=Absolute(Required(args,"--plan"));
    Required(args,"--thread-api");
    words=sam::app::BuildSamJobRunArguments(args,plan.string()+".job.json",true);
    argv.reserve(words.size()+1);
    for(auto& word:words)argv.push_back(word.data());
    argv.push_back(nullptr);adapter=std::make_unique<Adapter>(args);
  });
  auto child=context;child.argc=static_cast<int>(words.size());child.argv=argv.data();
  return sam::app::RunSamJobInContext(child,adapter.get());
}
}
int main(int argc,char** argv) {
  sam::benchmark::RecordNativeStartup(sam::benchmark::NativeStartupStage::kMainEntry);
  try {
    if(argc>=2 && std::string(argv[1])=="science-plan")
      return sam::planning::RunScientificPlanCli(argc,argv,true);
    if(argc==2 && std::string(argv[1])=="build-identity") {
      const auto compiled=sam::platform::ReadCompiledProductPlatformDescriptor();
      std::cout<<Json{{"schema","sam.lingsheng-build-identity.v1"},
        {"kind",compiled.identity.kind==sam::platform::CompiledProductPlatformKind::kLingShengProviderBuild?"lingsheng":"generic"},
        {"provider_fingerprint",compiled.identity.provider_fingerprint},
        {"build_fingerprint",compiled.identity.build_fingerprint},
        {"source_commit",SAM_SOURCE_COMMIT}}.dump()<<'\n';
      return 0;
    }
    if(argc==2 && std::string(argv[1])=="--help") {
      std::cout<<"sam.out build-identity\n"
                 "sam.out science-plan --job FILE --output FILE\n"
                 "Sycamore and Torus share plan / run; swap-plan and swap-run are legacy aliases\n"
                 "Torus plan: optional --result-root DIRECTORY (default: PLAN sibling result/)\n"
                 "sam.out plan --job FILE --deployment FILE --output PLAN [--scientific-plan FILE] [--resume CHECKPOINT] [--diagnostic-retention] [--performance-profile] [--performance-profile-capacity N]\n"
                 "sam.out swap-plan --job FILE --deployment FILE --output PLAN --result-root DIRECTORY [--scientific-plan FILE]\n"
                 "sam.out swap-run --plan PLAN --thread-api kml --performance-profile-root DIRECTORY\n"
                 "sam.out zn-swap-run --config FILE (experimental native single-column Zn backend)\n"
                 "sam.out verify-plan --plan PLAN\n"
                 "sam.out attest-plan --plan PLAN --qualification-tool BINARY --output RECEIPT\n"
                 "sam.out verify-plan --plan PLAN --plan-receipt RECEIPT --plan-receipt-sha256 SHA256 --qualification-tool BINARY\n"
                 "sam.out verify-result --bundle DIRECTORY\n"
                 "sam.out run --plan PLAN --thread-api kml|openblas --group-qualification FILE [repeated] [--live-qualification FILE --qualification-tool FILE] [--representation dense] [SAM profile options]\n";
      return 0;
    }
    Require(argc>=2,"expected plan, verify-plan, verify-result, or run");
    const std::string command=argv[1];
    if(command=="swap-run") return RunSwapMain(argc-1,argv+1);
    if(command=="zn-swap-run") return RunZnSwapMain(argc-1,argv+1);
    if(command=="run") return RunUnifiedMain(argc-1,argv+1,RunCircuit);
    if(command=="verify-result") {
      Require(argc==4 && std::string(argv[2])=="--bundle",
              "verify-result accepts exactly --bundle DIRECTORY");
      const auto path=Absolute(argv[3]);
      sam::VerifyStage6ResultBundle(path);
      std::cout<<Json{{"schema","sam.stage6-result-verification.v1"},
        {"status","verified"},{"bundle",path.string()}}.dump()<<'\n';
      return 0;
    }
    Require(command=="plan" || command=="swap-plan" || command=="verify-plan" || command=="attest-plan" || command=="run","unknown command");
    const auto args=(command=="plan"||command=="swap-plan") ? sam::app::ParseSamPlanArguments(argc,argv)
                                   : Parse(argc,argv,command=="run",command=="swap-plan");
    if(command=="swap-plan"||(command=="plan"&&IsSwapInput(args.values.at("--job")))) return PlanSwap(args);
    if(command=="plan") return Plan(args);
    if(command=="attest-plan" || args.values.count("--plan-receipt"))
      return PlanAuthenticationCommand(args,command=="attest-plan");
    Require(args.values.size()==1 && !args.diagnostic,"verify-plan accepts only --plan");
    const auto path=Absolute(Required(args,"--plan"));
    const auto plan=AuthenticateLaunchPlan(ReadJson(path),path,ReadJson(path.string()+".job.json"));
    std::cout<<ResourcePlanToJson(plan.resources).dump()<<'\n'; return 0;
  } catch(const std::exception& error) {
    std::cerr<<"sam-lingsheng: "<<error.what()<<'\n'; return 1;
  }
}
