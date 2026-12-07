#include "platforms/lingsheng/swap_plan_cli.h"
#include "app/sam_plan_cli.h"
#include "platforms/lingsheng/swap_job_plan.h"
#include "platforms/lingsheng/resource_plan_json.h"
#include "core/strict_json.h"
#include "planning/scientific_plan.h"
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
namespace sam::lingsheng {
namespace {
namespace fs=std::filesystem;
using Json=nlohmann::ordered_json;
constexpr std::size_t kLimit=16U<<20;
void Require(bool ok,const char* message){if(!ok)throw std::invalid_argument(message);}
Json Read(const fs::path& path) {
  Require(fs::file_size(path)<=kLimit,"JSON input exceeds 16 MiB");
  std::ifstream input(path,std::ios::binary);Require(bool(input),"cannot open JSON input");
  std::string bytes;char chunk[4096];
  while(input){input.read(chunk,sizeof(chunk));const auto n=static_cast<std::size_t>(input.gcount());
    Require(n<=kLimit-bytes.size(),"JSON input exceeds 16 MiB");bytes.append(chunk,n);}
  Require(input.eof(),"cannot read JSON input");ParseStrictJson(bytes);return Json::parse(bytes);
}
void WriteExclusive(const fs::path& path,const std::string& bytes) {
  const int fd=::open(path.c_str(),O_CREAT|O_EXCL|O_WRONLY,0600);
  Require(fd>=0,"output already exists or cannot be created");
  try {std::size_t offset=0;while(offset<bytes.size()) {
    const auto n=::write(fd,bytes.data()+offset,bytes.size()-offset);
    if(n<0&&errno==EINTR)continue;
    Require(n>0,"cannot write output");offset+=static_cast<std::size_t>(n);
  }Require(::fsync(fd)==0,"cannot sync output");}
  catch(...){::close(fd);throw;}
  Require(::close(fd)==0,"cannot close output");
}
}
bool IsSwapInput(const fs::path& path){return Read(path).value("schema",std::string{})=="sam.swap_ising.v1";}
int PlanSwap(const app::SamRunArguments& args,SwapDeploymentAdapter adapt) {
  Require(!args.values.count("--resume")&&!args.diagnostic,"Torus does not support checkpoint resume or diagnostic retention");
  const auto path=[&](const char* key){return fs::absolute(args.values.at(key)).lexically_normal();};
  const auto output=path("--output");const fs::path companion=output.string()+".job.json";
  Require(!fs::exists(output)&&!fs::exists(companion),"choose fresh plan and companion output names");
  const auto input=Read(path("--job"));std::optional<Json> science;
  if(args.values.count("--scientific-plan"))science=Read(path("--scientific-plan"));
  const auto program=planning::PrepareSwapProgramForPlanning(input,science?&*science:nullptr);
  auto deployment=ResourcePlanRequestFromJson(Read(path("--deployment")));
  if(adapt)adapt(deployment);
  app::FreezeSamPlanPerformanceProfile(args,nullptr,
      deployment.budget.performance_profile_enabled,
      deployment.budget.performance_profile_interval_capacity);
  const auto root=args.values.count("--result-root")?path("--result-root"):output.parent_path()/"result";
  const auto plan=BuildPreparedSwapJobResourcePlan(program,deployment,output,root);
  const auto artifact=SwapLaunchPlanToJson(plan).dump()+"\n";
  const auto job=distributed::SwapSpecToJson(plan.program.spec).dump(2)+"\n";
  Require(artifact.size()<=kLimit&&job.size()<=kLimit,"generated swap plan exceeds JSON size limit");
  WriteExclusive(companion,job);WriteExclusive(output,artifact);
  std::cout<<output.string()<<'\n';return 0;
}
}
