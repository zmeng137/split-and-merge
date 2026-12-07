#include "platforms/lingsheng/launch_plan_view.h"
#include "platforms/lingsheng/live_qualification.h"
#include "platforms/lingsheng/validation/collective_prepare.h"
#include "platforms/lingsheng/validation/planned_filesystem.h"
#include "platforms/lingsheng/validation/runtime_context_helpers.h"
#include "platforms/lingsheng/validation/string_agreement.h"
#include "platforms/lingsheng/thread_policy.h"
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <exception>
#include <fcntl.h>
#include <unistd.h>
#include <dlfcn.h>

namespace {
// Diagnostics never introduce MPI calls or change collective ordering.
int progress_rank = -1;
int progress_fd = -1;
int progress_group_first = -1;
std::size_t progress_group_size = 0;
const auto progress_start = std::chrono::steady_clock::now();

void Progress(const char* state, const char* phase) noexcept {
  const double elapsed = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - progress_start).count();
  char line[1024];
  const int length = std::snprintf(line, sizeof(line),
      "SAM_QUALIFY_PROGRESS rank=%d state=%s phase=%s elapsed=%.3f group_first=%d group_size=%zu\n",
      progress_rank, state, phase, elapsed, progress_group_first, progress_group_size);
  if (length <= 0 || static_cast<std::size_t>(length) >= sizeof(line)) return;
  std::fwrite(line, 1, length, stderr);
  std::fflush(stderr);
  if (progress_fd >= 0) {
    // Each rank owns one file. A failed diagnostic write never grants acceptance.
    const auto written = ::write(progress_fd, line, length);
    if (written != length) {
      std::fprintf(stderr, "qualification progress file write failed rank=%d\n", progress_rank);
      ::close(progress_fd);
      progress_fd = -1;
    }
  }
}

void OpenProgress(int argc, char** argv) noexcept {
  if (progress_fd >= 0 || progress_rank < 0 || (argc != 7 && argc != 11)) return;
  try {
    const auto path = std::filesystem::path(argv[6]).parent_path() /
        "qualify-progress" / ("rank-" + std::to_string(progress_rank) + ".log");
    progress_fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (progress_fd < 0)
      std::fprintf(stderr, "qualification progress file unavailable rank=%d; using stderr\n", progress_rank);
  } catch (...) {
    std::fprintf(stderr, "qualification progress path unavailable; using stderr\n");
  }
}

class ProgressPhase {
 public:
  explicit ProgressPhase(const char* phase) noexcept
      : phase_(phase), exceptions_(std::uncaught_exceptions()) { Progress("begin", phase_); }
  ~ProgressPhase() noexcept {
    Progress(std::uncaught_exceptions() > exceptions_ ? "failed" : "end", phase_);
  }
 private:
  const char* phase_;
  int exceptions_;
};

template<class F> decltype(auto) Traced(const char* phase, F fn) {
  ProgressPhase progress(phase);
  return fn();
}

template<class F> void PlannedPhase(MPI_Comm world,F fn,const char* message) {
  Traced(message, [&] {
    sam::lingsheng::validation::CollectivePrepare(world,message,std::move(fn));
  });
}
int PlannedRun(MPI_Comm world,int rank,int argc,char** argv) {
  if((argc!=7&&argc!=11) || std::string(argv[1])!="--planned-resource-plan" ||
      std::string(argv[3])!="--planned-sam-binary" || std::string(argv[5])!="--planned-output-dir")
    throw std::invalid_argument("expected --planned-resource-plan PLAN --planned-sam-binary BINARY --planned-output-dir DIR");
  std::filesystem::path plan_path,binary,directory,job_path;
  std::optional<sam::lingsheng::AuthenticatedLaunchPlanView> plan;
  std::optional<sam::platform::CompiledProductPlatformDescriptor> compiled;
  std::string plan_bytes,job_bytes,binary_hash,qualifier_hash,job_id;
  std::optional<sam::lingsheng::SwapPlanReceiptInput> authentication;
  PlannedPhase(world,[&]{
    plan_path=std::filesystem::absolute(argv[2]).lexically_normal();
    binary=std::filesystem::absolute(argv[4]).lexically_normal();
    directory=std::filesystem::absolute(argv[6]).lexically_normal();
    job_path=plan_path.string()+".job.json";
    plan_bytes=ReadBoundedJob(plan_path);job_bytes=ReadBoundedJob(job_path);
    if(argc==11) {
      if(std::string(argv[7])!="--plan-receipt"||std::string(argv[9])!="--plan-receipt-sha256")
        throw std::invalid_argument("expected paired plan receipt and digest");
      authentication.emplace(sam::lingsheng::SwapPlanReceiptInput{ReadBoundedJob(argv[8]),argv[10],
        binary,std::filesystem::canonical("/proc/self/exe")});
    }
  },"planned input reading failed");
  Traced("planned plan authentication",[&]{
    plan.emplace(sam::lingsheng::AuthenticateLaunchPlanCollectively(world,plan_bytes,plan_path,job_bytes,
      nullptr,authentication?&*authentication:nullptr));
  });
  PlannedPhase(world,[&]{
    const auto& r=plan->resources;
    int launched_ranks=0;RequireMpi(MPI_Comm_size(world,&launched_ranks),"world size unavailable");
    if(r.world_ranks!=static_cast<std::uint64_t>(launched_ranks)||
       r.request.budget.auxiliary_threads<1)throw std::invalid_argument("planned validation requires exact world size plus auxiliary CPU");
    if(plan->expected_context_path!=directory/"context.json")
      throw std::invalid_argument("companion platform_validation must name output context.json");
    binary_hash=sam::Sha256Hex(sam::ComputeFileSha256(binary));
    ProbeExecutable(binary,std::filesystem::file_size(binary),binary_hash,"sam_binary");
    const auto qualifier=std::filesystem::canonical("/proc/self/exe");
    qualifier_hash=sam::Sha256Hex(sam::ComputeFileSha256(qualifier));
    ProbeExecutable(qualifier,std::filesystem::file_size(qualifier),qualifier_hash,"qualifier");
    compiled.emplace(sam::platform::ReadCompiledProductPlatformDescriptor());
    if(!compiled->provider||!compiled->build||compiled->identity.kind!=sam::platform::CompiledProductPlatformKind::kLingShengProviderBuild)
      throw std::invalid_argument("requires compiled LingSheng descriptor");
    for(const auto& library:compiled->provider->libraries){
      if(sam::Sha256Hex(sam::ComputeFileSha256(library.canonical_path))!=library.sha256)
        throw std::invalid_argument("installed provider library differs from compiled identity");
    }
    const std::array<const char*,4> symbols{"pzgesvd_","pzgemm_","BlasSetNumThreads","BlasGetNumThreads"};
    for(const auto symbol:symbols){
      Dl_info info{};void* address=dlsym(RTLD_DEFAULT,symbol);
      if(!address||dladdr(address,&info)==0||!info.dli_fname)
        throw std::invalid_argument("linked numerical/thread symbol identity unavailable");
      const auto actual=std::filesystem::canonical(info.dli_fname);
      const auto library=std::find_if(compiled->provider->libraries.begin(),compiled->provider->libraries.end(),
          [&](const auto& x){return std::filesystem::canonical(x.canonical_path)==actual;});
      if(library==compiled->provider->libraries.end())
        throw std::invalid_argument("numerical/thread symbol resolved outside pinned provider libraries");
    }
    const char* value=std::getenv("CCS_JOB_ID");
    if(!value||!*value)throw std::invalid_argument("CCS_JOB_ID absent");
    job_id=value;
  },"planned input validation failed");
  std::string launch_identity;
  PlannedPhase(world,[&]{launch_identity=Sha256(plan_bytes)+Sha256(job_bytes)+binary_hash+qualifier_hash+job_id;},"launch identity");
  const bool identities_equal=Traced("launch identity exact broadcast agreement", [&]{
    return sam::lingsheng::validation::AllRanksEqualStrings(world,launch_identity);});
  CollectiveRequire(world,identities_equal,"planned identities differ");
  std::optional<sam::platform::DonauRankResourceFacts> local;
  Traced("Donau live discovery",[&]{local.emplace(sam::platform::DiscoverDonauRankResourceFacts(world,
      plan->scheduler_allocation_limit_bytes,plan->resources.rank_memory_ceiling,Progress));});
  const auto facts=Traced("rank facts gather", [&]{return GatherRankFacts(world,*local);});
  std::optional<ContextResources> resources;
  PlannedPhase(world,[&]{
    resources.emplace(BuildContextResources(facts,plan->resources.rank_memory_ceiling,
        plan->resources.world_ranks,plan->resources.required_nodes));
  },"planned live allocation mismatch");
  sam::lingsheng::LiveQualificationGroupSet groups;
  PlannedPhase(world,[&]{groups=plan->swap_resources?
      sam::lingsheng::LiveQualificationGroups(*plan->swap_resources,facts):
      sam::lingsheng::LiveQualificationGroups(plan->resources,facts);
  },"task geometry mismatch");
  const auto threads=plan->resources.threads_per_rank;
  const auto world_grid=sam::platform::DefaultGenericMpiQualificationGrid(plan->resources.world_ranks);
  ordered_json measured;
  PlannedPhase(world,[&]{measured=ordered_json::array();},"metrics array");
  for(const auto& entry:groups){
    std::set<std::array<std::uint64_t,2>> core_policies;
    PlannedPhase(world,[&]{core_policies=sam::lingsheng::LiveCoreQualificationPolicies(plan->resources,entry.first,entry.second);},"core execution policies");
    progress_group_first=static_cast<int>(entry.first.front());
    progress_group_size=entry.first.size();
    const auto found=std::find(entry.first.begin(),entry.first.end(),static_cast<std::uint64_t>(rank));
    const bool member=found!=entry.first.end();
    MPI_Comm group=MPI_COMM_NULL;
    Traced("group split", [&]{RequireMpi(MPI_Comm_split(world,member?0:MPI_UNDEFINED,member?static_cast<int>(found-entry.first.begin()):rank,&group),"qualification split failed");});
    std::string metrics;bool ok=true;
    if(member)try {
      std::unique_ptr<sam::lingsheng::ScopedThreadPolicy> policy;
      PlannedPhase(group,[&]{policy=sam::lingsheng::ApplyThreadPolicy(sam::lingsheng::BlasThreadApi::kKml,threads);},"outer-thread-policy");
      for(const auto& core_policy:core_policies)PlannedPhase(group,[&]{
        const auto active=sam::lingsheng::ApplyThreadPolicy(sam::lingsheng::BlasThreadApi::kKml,core_policy[0]);
        if(active->applied_threads()!=core_policy[0]||core_policy[1]==0||core_policy[1]>2147483647)
          throw std::runtime_error("core thread/tile policy differs from plan");
      },"core-thread-policy");
      PlannedPhase(group,[&]{
        if(policy->applied_threads()!=threads)throw std::runtime_error("thread count differs from plan");
        int actual_size=0,actual_rank=-1;
        RequireMpi(MPI_Comm_size(group,&actual_size),"group size unavailable");
        RequireMpi(MPI_Comm_rank(group,&actual_rank),"group rank unavailable");
        if(actual_size!=static_cast<int>(entry.first.size()) ||
           actual_rank!=static_cast<int>(found-entry.first.begin()))
          throw std::runtime_error("group communicator differs from plan");
        ordered_json document{{"world_ranks",entry.first},{"process_grid",entry.second},{"threads",threads}};
        if(!core_policies.empty()){document["core_policies"]=ordered_json::array();for(const auto& core_policy:core_policies)document["core_policies"].push_back({{"threads",core_policy[0]},{"tile",core_policy[1]}});}
        metrics=document.dump();
      },"group runtime binding");
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';ok=false;}
    if(group!=MPI_COMM_NULL)Traced("group free", [&]{MPI_Comm_free(&group);});
    Traced("group binding agreement", [&]{CollectiveRequire(world,ok,"group runtime binding failed");});
    // Only the subgroup root publishes the identical group document.
    if (static_cast<std::uint64_t>(rank)!=entry.first.front()) metrics.clear();
    const auto all=Traced("group metrics gather", [&]{return GatherStrings(world,metrics);});
    PlannedPhase(world,[&]{measured.push_back(ordered_json::parse(all.at(entry.first.front())));},"group metrics decoding failed");
  }
  progress_group_first=-1;progress_group_size=0;
  std::string receipt,digest,manifest;
  std::optional<sam::platform::VerifiedGenericMpiQualification> authority;
  PlannedPhase(world,[&]{
  ordered_json rank_facts=ordered_json::array();
  for(const auto& f:facts)rank_facts.push_back({{"world_rank",f.world_rank},{"node_id",f.node_id},
      {"numa_id",f.numa_id},{"allowed_cpu_ids",f.allowed_cpu_ids},{"memory_budget_bytes",f.memory.budget_bytes},
      {"memory_evidence_sha256",f.memory.normalized_evidence_sha256}});
  ordered_json receipt_doc={{"schema","sam.lingsheng-live-binding.v1"},
      {"plan_sha256",Sha256(plan_bytes)},{"job_sha256",Sha256(job_bytes)},{"sam_binary_sha256",binary_hash},{"qualifier_binary_sha256",qualifier_hash},
      {"provider_fingerprint",compiled->identity.provider_fingerprint},{"build_fingerprint",compiled->identity.build_fingerprint},
      {"ccs_job_id",job_id},{"threads",threads},{"rank_facts",rank_facts},{"groups",measured}};
  receipt_doc["numerical_evidence"]={{"mode","not-run"}};
  receipt=receipt_doc.dump();
  digest=Sha256(receipt);
  manifest=sam::lingsheng::LiveRuntimeBindingManifest(*compiled,plan->resources.world_ranks,world_grid,digest);
  const sam::lingsheng::LiveQualificationBinding binding{Sha256(plan_bytes),Sha256(job_bytes),binary_hash,qualifier_hash,job_id};
  if(plan->swap_resources)authority.emplace(sam::lingsheng::VerifyLiveQualificationReceipt(
      receipt,binding,*compiled,facts,*plan->swap_resources));
  else authority.emplace(sam::lingsheng::VerifyLiveQualificationReceipt(
      receipt,binding,*compiled,facts,plan->resources));
  },"receipt-materialization");
  const auto& p=*compiled->provider;
  std::optional<sam::platform::RankThreadBudgetSelection> selection;
  PlannedPhase(world,[&]{selection.emplace(SelectThreads(rank,facts,p.provider_fingerprint,Sha256(manifest),threads,plan->resources.required_nodes));},"manual thread selection failed");
  const auto selections=Traced("thread selections gather", [&]{return GatherSelections(world,*selection);});
  bool created=true;
  if(rank==0)try{created=std::filesystem::create_directory(directory);}catch(...){created=false;}
  CollectiveRequire(world,created,"planned output directory must be fresh");
  std::filesystem::path probe_path;
  PlannedPhase(world,[&]{probe_path=directory/"shared-filesystem.probe";},"filesystem probe path");
  const auto fs=Traced("shared filesystem", [&]{return sam::lingsheng::validation::QualifyPlannedSharedFilesystem(world,plan->resources,resources->placement,probe_path,1U<<20U);});
  std::string context;
  PlannedPhase(world,[&]{auto input=BuildContextInput(*compiled,manifest,*resources,selections,fs,&*authority,world_grid);
      context=sam::platform::BuildCompleteProductPlatformContextDocument(input,&*authority);},"planned complete context construction failed");
  std::optional<sam::platform::ProductPlatformValidation> validation;
  PlannedPhase(world,[&]{validation.emplace(sam::platform::VerifyProductPlatformValidationDocument(
      context,{compiled->identity.provider_fingerprint,compiled->identity.build_fingerprint,plan->resources.world_ranks,&*authority}));},
      "planned complete context verification failed");
  const auto candidate=Traced("context collective candidate", [&]{return sam::platform::BuildCollectiveProductPlatformValidationCandidate(world,*validation,*compiled,facts);});
  const auto prepared=Traced("context finalization", [&]{return sam::platform::FinalizeProductPlatformValidation(world,candidate,*selection);});
  CollectiveRequire(world,prepared.formal_product_execution_authorized(),"planned final context preparation failed");
  ProgressPhase publication_progress("context publication");
  bool published=true;
  if(rank==0)try{
    sam::platform::PublishProductPlatformContextDocumentExclusive(directory/"live-qualification.json",receipt);
    sam::platform::PublishProductPlatformContextDocumentExclusive(directory/"world.json",manifest);
    std::set<std::array<std::size_t,3>> emitted;
    for(const auto& group:groups){
      const std::array<std::size_t,3> geometry{group.first.size(),group.second[0],group.second[1]};
      if((geometry[0]==plan->resources.world_ranks&&group.second==world_grid)||!emitted.insert(geometry).second)continue;
      const auto name="group-R"+std::to_string(geometry[0])+"-grid"+std::to_string(geometry[1])+"x"+std::to_string(geometry[2])+".json";
      sam::platform::PublishProductPlatformContextDocumentExclusive(directory/name,sam::lingsheng::LiveRuntimeBindingManifest(*compiled,geometry[0],group.second,digest));
    }
    sam::platform::PublishProductPlatformContextDocumentExclusive(directory/"context.json",context);
  }catch(...){published=false;}
  CollectiveRequire(world,published,"planned qualification publication failed");
  if(rank==0)std::cout<<"SAM_LINGSHENG_RUNTIME_CONTEXT_PASS ranks="<<plan->resources.world_ranks
      <<" nodes="<<plan->resources.required_nodes<<" threads="<<threads<<" receipt_sha256="<<digest<<'\n';
  return 0;
}
}
int main(int argc,char** argv){
  const char* launcher_rank=std::getenv("OMPI_COMM_WORLD_RANK");
  if(launcher_rank && *launcher_rank){
    char* end=nullptr;const auto value=std::strtol(launcher_rank,&end,10);
    if(end && *end==0 && value>=0 && value<=std::numeric_limits<int>::max())progress_rank=static_cast<int>(value);
  }
  OpenProgress(argc,argv);
  Progress("begin","MPI_Init_thread");
  int provided=0;if(MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided)!=MPI_SUCCESS){
    Progress("failed","MPI_Init_thread");return 90;
  }
  int rank=0;MPI_Comm_rank(MPI_COMM_WORLD,&rank);int result=1;
  progress_rank=rank;OpenProgress(argc,argv);Progress("end","MPI_Init_thread");
  try{
    CollectiveRequire(MPI_COMM_WORLD,provided>=MPI_THREAD_FUNNELED,"MPI thread level insufficient");
    std::string encoded_arguments;
    PlannedPhase(MPI_COMM_WORLD,[&]{encoded_arguments=SerializeRawArguments(argc,argv);},"raw arguments");
    const bool arguments_equal=Traced("raw arguments exact broadcast agreement", [&]{
      return sam::lingsheng::validation::AllRanksEqualStrings(MPI_COMM_WORLD,encoded_arguments);});
    CollectiveRequire(MPI_COMM_WORLD,arguments_equal,"planned CLI differs across ranks");
    result=PlannedRun(MPI_COMM_WORLD,rank,argc,argv);
  }catch(const std::exception& e){
    // Retain the full error even if the bounded per-rank progress copy truncates.
    std::fprintf(stderr,"SAM_QUALIFY_ERROR rank=%d %s\n",rank,e.what());
    // Keep each rank's original failure in its existing bounded progress log.
    // No new MPI calls or changes to qualification acceptance/exit status.
    char message[768];
    std::snprintf(message,sizeof(message),"%s",e.what());
    Progress("error",message);
  }
  Progress("begin","MPI_Finalize");
  MPI_Finalize();Progress("end","MPI_Finalize");
  Progress(result==0 ? "passed" : "failed","qualification result");
  if(progress_fd>=0)::close(progress_fd);
  return result;
}
