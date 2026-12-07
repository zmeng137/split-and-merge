#include "platforms/lingsheng/run_dispatch.h"
#include "platforms/lingsheng/validation/string_agreement.h"
#include "io/sam_collective_file_io.h"
#include "app/sam_product_stage.h"
#include "core/strict_json.h"
#include <stdexcept>
namespace sam::lingsheng {
namespace {
class Dispatch final:public app::SamProductMpiBody {
  CircuitRunBody circuit_;const SwapRunGuard* swap_;bool allow_job_;
 public:
  Dispatch(CircuitRunBody circuit,const SwapRunGuard* swap,bool allow_job):circuit_(circuit),swap_(swap),allow_job_(allow_job){}
  int Run(const app::SamProductMpiContext& context)const override {
    app::SamRunArguments args;std::string identity,plan_path;
    app::AgreeProductStage(context.world,[&]{
      args=app::ParseSamRunArguments(context.argc,context.argv,1,false,allow_job_);
      if(args.values.count("--plan")+args.values.count("--job")!=1)
        throw std::invalid_argument("run requires exactly one of --plan or legacy --job");
      identity=nlohmann::ordered_json::array({args.values,args.qualifications}).dump();
      if(args.values.count("--plan"))plan_path=std::filesystem::absolute(args.values.at("--plan")).lexically_normal().string();
    });
    if(!validation::AllRanksEqualStrings(context.world,identity))
      throw std::invalid_argument("run arguments differ across ranks");
    bool swap=false;
    if(!plan_path.empty()) {
      const auto bytes=app::ReadAgreedProductTextFile(context.world,plan_path,context.performance_profile,16U<<20);
      app::AgreeProductStage(context.world,[&]{const auto schema=ParseStrictJson(bytes).value("schema",std::string{});
        swap=schema=="sam.lingsheng.swap_job_plan.v1"||schema=="sam.lingsheng.swap_job_plan.v2";});
    }
    return swap?RunSwapInContext(context,swap_):circuit_(context,args);
  }
};
}
int RunUnifiedMain(int argc,char** argv,CircuitRunBody circuit,const SwapRunGuard* swap,bool allow_job) {
  // Keep the profiler's pre-init path identical to the normalized child CLI.
  std::vector<std::string> words;std::vector<char*> pointers;
  for(int i=0;i<argc;++i)words.emplace_back(argv[i]);
  for(int i=1;i+1<argc;i+=2)if(words[i]=="--performance-profile-root"&&!words[i+1].empty())
    words[i+1]=std::filesystem::absolute(words[i+1]).lexically_normal().string();
  for(auto& word:words)pointers.push_back(word.data());
  pointers.push_back(nullptr);
  const Dispatch body(circuit,swap,allow_job);return app::RunSamProductMpiMain(argc,pointers.data(),body);
}
}
