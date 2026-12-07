#include "platforms/lingsheng/swap_pool_structure.h"
#include "platforms/lingsheng/launch_plan_view.h"
#include "platforms/lingsheng/job_plan_json.h"
#include "platforms/lingsheng/swap_job_plan.h"
#include "platforms/lingsheng/detail/resource_plan_decode.h"
#include "platforms/lingsheng/validation/collective_prepare.h"
#include "platforms/lingsheng/validation/string_agreement.h"
#include "core/strict_json.h"
#include "core/sha256.h"
#include "profiling/profile_memory.h"
#include <chrono>
#include <cstdio>
#include <limits>
#include <map>
#include <set>
#include <numeric>
namespace sam::lingsheng {
namespace {
using Json=nlohmann::ordered_json;
std::string Digest(const std::string& bytes) {
  return Sha256Hex(ComputeSha256(reinterpret_cast<const std::uint8_t*>(bytes.data()),bytes.size()));
}
Json ReceiptBinding(const std::string& bytes,const std::filesystem::path& path,
    const std::string& companion,const std::filesystem::path& binary,const std::filesystem::path& tool) {
  if(bytes.size()>(16U<<20)||companion.size()>(16U<<20))
    throw std::invalid_argument("receipt input exceeds bound");
  ParseStrictJson(bytes);ParseStrictJson(companion);
  const auto plan=Json::parse(bytes);
  if(!IsSwapJobPlanSchema(plan.at("schema").get<std::string>())||!path.is_absolute()||path!=path.lexically_normal())
    throw std::invalid_argument("receipt requires absolute canonical swap plan path");
  return Json{{"schema","sam.lingsheng.swap_plan_receipt.v1"},
    {"rule","deterministic-swap-resource-plan-v1"},
    {"plan_path",path.generic_string()},{"plan_sha256",Digest(bytes)},
    {"companion_path",path.generic_string()+".job.json"},{"companion_sha256",Digest(companion)},
    {"resources_sha256",Digest(plan.at("resources").dump())},
    {"production_binary",std::filesystem::canonical(binary).generic_string()},
    {"production_sha256",Sha256Hex(ComputeFileSha256(binary))},
    {"qualification_tool",std::filesystem::canonical(tool).generic_string()},
    {"qualification_sha256",Sha256Hex(ComputeFileSha256(tool))}};
}
void TraceAuthentication(const char* mode,std::size_t rebuilds,std::chrono::steady_clock::time_point start) {
  std::fprintf(stderr,"SAM_PLAN_AUTH mode=%s full_validations=%zu receipt_hits=%zu seconds=%.9f\n",
    mode,rebuilds,rebuilds?0U:std::size_t{1},std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
}
std::size_t Size(const Json& value) {
  if(!value.is_number_integer()||(!value.is_number_unsigned()&&value.get<std::int64_t>()<0)||
      value.get<std::uint64_t>()>std::numeric_limits<std::size_t>::max())
    throw std::invalid_argument("attested swap size is not an exact nonnegative integer");
  return value.get<std::size_t>();
}
template<class T> std::vector<T> Sizes(const Json& values) {
  if(!values.is_array())throw std::invalid_argument("attested swap sizes must be an array");
  std::vector<T> result;result.reserve(values.size());
  for(const auto& value:values)result.push_back(Size(value));
  return result;
}
// Private decoder: only called after every participant has the exact bytes
// accepted by rank zero's public deterministic validator. Never an authority
// boundary itself, and intentionally unavailable to standalone callers.
SwapJobPlan DecodeSwapFields(const Json& saved,bool structural) {
  SwapJobPlan plan;
  plan.program=structural?distributed::DecodeSwapProgramStructure(saved.at("scientific_plan")):distributed::ParseAuthenticatedSwapProgram(saved.at("scientific_plan"));
  plan.deployment=ResourcePlanRequestFromJson(saved.at("deployment"));
  plan.resources=detail::DecodeResourcePlanStructure(saved.at("resources"));
  const auto& execution=saved.at("execution");
  plan.output_root=execution.at("output_root").get<std::string>();
  plan.context_path=execution.at("platform_context").get<std::string>();
  plan.moment_tile=Size(execution.at("moment_tile"));
  plan.moment_panel_cap=Size(execution.at("moment_panel_cap"));
  plan.moment_workspace_bytes=Size(execution.at("moment_workspace_bytes"));
  if(execution.contains("moment_placement")){
    if(execution.at("moment_placement")!="resident-preferred-v1")throw std::invalid_argument("attested moment placement is unsupported");
    plan.prefer_resident_moments=true;plan.moment_frame_elements=Size(execution.at("moment_frame_elements"));
  }
  for(const auto& j:saved.at("operation_bindings")) {
    plan.operations.push_back({Size(j.at("ordinal")),Size(j.at("compute_owner")),
      Sizes<std::uint64_t>(j.at("task_ids")),Sizes<std::uint64_t>(j.at("before_owners")),
      Sizes<std::uint64_t>(j.at("after_owners")),Sizes<std::uint64_t>(j.at("before_storage")),
      Sizes<std::uint64_t>(j.at("after_storage"))});
  }
  for(const auto& j:saved.at("storage_bindings")) {
    const auto& b=j.at("bound");
    plan.storage.push_back({Size(j.at("storage_id")),Size(j.at("owner_id")),
      Size(j.at("operation")),Size(j.at("block")),Sizes<std::size_t>(j.at("columns")),
      {Size(b.at("id")),Size(b.at("left")),Size(b.at("physical")),Size(b.at("right"))}});
    if(j.contains("tile")){auto& storage=plan.storage.back();storage.tile=Size(j.at("tile"));storage.row_axes=Sizes<std::size_t>(j.at("row_axes"));storage.column_axes=Sizes<std::size_t>(j.at("column_axes"));}
    if(j.contains("prefer_owner_grid")){if(!j.at("prefer_owner_grid").is_boolean())throw std::invalid_argument("storage grid preference must be boolean");plan.storage.back().prefer_owner_grid=j.at("prefer_owner_grid").get<bool>();}
  }
  if(!structural&&(saved.at("schema")=="sam.lingsheng.swap_job_plan.v2"
      ?SwapLaunchPlanToJson(plan):SwapJobPlanToJson(plan))!=saved)
    throw std::invalid_argument("attested swap decoding changed canonical fields");
  return plan;
}
SwapJobPlan DecodeAttestedSwapPlan(const Json& saved){return DecodeSwapFields(saved,false);}
}
SwapJobPlan DecodeSwapLaunchPlanStructure(const Json& saved,const std::filesystem::path& path,const Json& companion) {
  const auto require=[](bool ok,const char* message){if(!ok)throw std::invalid_argument(message);};
  const auto keys=[&](const Json& j,std::initializer_list<const char*> names){require(j.is_object()&&j.size()==names.size(),"direct swap unknown/missing fields");for(auto n:names)require(j.contains(n),"direct swap missing field");};
  const bool compact=saved.at("schema")=="sam.lingsheng.swap_job_plan.v2";
  if(compact){keys(saved,{"schema","scientific_plan","deployment","resources","operation_bindings","storage_bindings","execution","resource_diagnostics"});require(saved.at("resource_diagnostics")=="mps-slices-omitted-v1"&&saved.at("resources").at("mps_slices").is_array()&&saved.at("resources").at("mps_slices").empty(),"invalid omitted slice diagnostics");}
  else keys(saved,{"schema","scientific_plan","deployment","resources","operation_bindings","storage_bindings","execution"});
  require(IsSwapJobPlanSchema(saved.at("schema").get<std::string>())&&path.is_absolute()&&path==path.lexically_normal(),"invalid direct swap schema/path");
  require(saved.at("operation_bindings").is_array()&&saved.at("storage_bindings").is_array(),"swap bindings must be arrays");
  for(const auto& j:saved.at("operation_bindings"))keys(j,{"ordinal","compute_owner","task_ids","before_owners","after_owners","before_storage","after_storage"});
  for(const auto& j:saved.at("storage_bindings")){auto basic=j;basic.erase("row_axes");basic.erase("column_axes");basic.erase("tile");basic.erase("prefer_owner_grid");keys(basic,{"storage_id","owner_id","operation","block","columns","bound"});keys(j.at("bound"),{"id","left","physical","right"});}
  const auto& e=saved.at("execution");
  auto base=e;base.erase("moment_placement");base.erase("moment_frame_elements");
  keys(base,{"output_root","platform_context","moments","moment_tile","moment_panel_cap","moment_workspace_bytes","native_tile_domain","native_storage_grid_policy","tile_and_group_cache_guard_bytes"});
  require(e.contains("moment_placement")==e.contains("moment_frame_elements"),"incomplete moment placement");
  require(e.at("moments")=="t0-and-every-step"&&(e.at("native_storage_grid_policy")=="owner-or-row-v1"||e.at("native_storage_grid_policy")=="owner-or-row-next-v1"),"unsupported swap execution policy");
  auto p=DecodeSwapFields(saved,true);const auto& r=p.resources;
  require(r.schema_version==1,"unsupported resource schema version");
  require(distributed::SwapSpecToJson(distributed::ParseSwapIsingSpec(companion))==distributed::SwapSpecToJson(p.program.spec),"swap companion differs from plan");
  require(p.output_root.is_absolute()&&p.output_root==p.output_root.lexically_normal(),"swap output must be absolute normalized path");
  const auto mul=[&](std::uint64_t a,std::uint64_t b){require(!b||a<=std::numeric_limits<std::uint64_t>::max()/b,"swap dimension overflow");return a*b;};
  const auto positive=[&](std::uint64_t n){require(n&&n<=static_cast<std::uint64_t>(std::numeric_limits<int>::max()),"invalid native descriptor dimension");};
  positive(r.world_ranks);positive(r.threads_per_rank);positive(r.ranks_per_node);positive(r.required_nodes);
  require(mul(r.required_nodes,r.ranks_per_node)==r.world_ranks&&r.rank_peak_bytes.size()==r.world_ranks&&r.node_peak_bytes.size()==r.required_nodes,"incomplete world geometry/estimate vectors");
  require(r.request.budget.performance_profile_enabled==p.deployment.budget.performance_profile_enabled,
          "swap profiler admission differs from deployment");
  const auto capacity=r.request.budget.performance_profile_interval_capacity;
  require(capacity==p.deployment.budget.performance_profile_interval_capacity,
          "swap profiler interval capacity differs from deployment");
  require(!capacity || r.request.budget.performance_profile_enabled,
          "disabled swap profiling rejects interval capacity");
  if(r.request.budget.performance_profile_enabled) {
    const auto peers=r.request.native_resident_memory.world_ranks
        ? r.request.native_resident_memory.world_ranks
        : mul(r.request.resident.maximum_nodes,r.ranks_per_node);
    require(peers>=r.world_ranks,"profiler world bound is smaller than the allocation");
    const auto profile=benchmark::ProfileMemoryEnvelope(peers,
        capacity?capacity:benchmark::kMaxExclusiveIntervalCapacity).UpperBoundBytes();
    const auto overhead=resource::CheckedAddU64({r.request.budget.runtime_guard_bytes,
        r.request.budget.communication_guard_bytes,profile});
    require(r.native_memory_peaks.size()==r.world_ranks,
            "profiled swap plan needs one native lifetime peak per rank");
    std::set<std::uint64_t> profile_ranks;
    for(const auto& peak:r.native_memory_peaks) {
      const auto required=resource::CheckedAddU64({overhead,peak.formal_tensor_bytes,
          peak.operation_bytes,peak.route_bytes,peak.metadata_bytes,peak.workspace_bytes});
      require(peak.rank<r.world_ranks && profile_ranks.insert(peak.rank).second && peak.peak_bytes>=required &&
          r.rank_peak_bytes.at(peak.rank)>=peak.peak_bytes,"swap lifetime peak omits profiler memory");
    }
    for(auto peak:r.rank_peak_bytes)
      require(peak>=profile&&peak<=r.rank_memory_ceiling,"swap rank profiler peak exceeds admission");
    for(auto peak:r.node_peak_bytes)
      require(peak>=mul(profile,r.ranks_per_node)&&peak<=r.node_memory_ceiling,
              "swap node profiler peak exceeds admission");
  }
  positive(p.moment_tile);positive(p.moment_panel_cap);positive(p.moment_frame_elements);require(p.moment_workspace_bytes>0,"missing moment workspace");
  positive(r.request.native_resident_memory.frame_elements);positive(r.request.native_resident_memory.packed_frame_elements);positive(r.request.budget.max_tile);
  const auto ranks=[&](const auto& v,std::uint64_t rows,std::uint64_t cols,std::uint64_t threads){positive(rows);positive(cols);positive(threads);require(mul(rows,cols)==v.size()&&!v.empty(),"owner grid size differs");require(std::is_sorted(v.begin(),v.end()),"rank list is not ascending");std::set<std::uint64_t> seen;for(auto rank:v)require(rank<r.world_ranks&&seen.insert(rank).second,"duplicate/out-of-world rank");};
  std::map<std::uint64_t,const PlannedResidentOwner*> owners;
  for(const auto& owner:r.resident_owners){require(owner.id&&owners.emplace(owner.id,&owner).second,"duplicate owner");ranks(owner.ranks,owner.process_rows,owner.process_cols,owner.threads);}
  std::map<std::uint64_t,const PlannedTask*> tasks;
  for(const auto& stage:r.stages)for(const auto& task:stage.tasks){require(tasks.emplace(task.id,&task).second,"duplicate task");positive(task.tile);ranks(task.ranks,task.process_rows,task.process_cols,task.threads);
    const auto& c=task.core_svd;if(!c.ranks.empty()){positive(c.tile);ranks(c.ranks,c.process_rows,c.process_cols,c.threads);for(auto rank:c.ranks)require(std::find(task.ranks.begin(),task.ranks.end(),rank)!=task.ranks.end(),"core outside task owner");}}
  std::map<std::uint64_t,const MatrixTask*> shapes;
  for(const auto& stage:r.request.stages)for(const auto& task:stage.tasks){require(shapes.emplace(task.id,&task).second,"duplicate task shape");for(const auto& s:MatrixTaskShapes(task)){positive(s.m);positive(s.n);if(task.operation==MatrixOperation::kGemm)positive(s.k);mul(mul(s.m,s.n),16);}}
  require(tasks.size()==shapes.size(),"task shape count differs");for(const auto& task:tasks)require(shapes.count(task.first),"missing task shape");
  std::map<std::uint64_t,const SwapStorageBinding*> storage;
  for(const auto& s:p.storage){require(s.storage_id&&storage.emplace(s.storage_id,&s).second&&owners.count(s.owner_id),"duplicate storage/missing owner");require(s.operation<p.program.operations.size(),"storage operation outside program");const auto& l=p.program.operations[s.operation].after;
    require(s.block<l.columns.size()&&s.columns==l.columns[s.block]&&s.bound.id==s.storage_id&&s.bound.left&&s.bound.physical&&s.bound.right,"invalid storage generation");
    require(s.bound.left==l.bond_bounds[s.block]&&s.bound.physical==l.physical_dimensions[s.block]&&s.bound.right==l.bond_bounds[s.block+1],"storage shape differs from layout");mul(mul(mul(s.bound.left,s.bound.physical),s.bound.right),16);}
  require(p.operations.size()==p.program.operations.size(),"operation binding count differs");std::set<std::uint64_t> used_tasks,used_storage;
  for(std::size_t j=0;j<p.operations.size();++j){const auto& b=p.operations[j];const auto& op=p.program.operations[j];require(b.ordinal==j,"invalid operation ordinal");
    if(b.compute_owner)require(owners.count(b.compute_owner),"missing compute owner");
    for(auto id:b.task_ids){require(tasks.count(id)&&b.compute_owner&&used_tasks.insert(id).second,"missing/duplicate bound task");const auto& t=*tasks.at(id);const auto& o=*owners.at(b.compute_owner);require(t.ranks==o.ranks&&t.process_rows==o.process_rows&&t.process_cols==o.process_cols&&t.threads==o.threads,"task geometry differs from owner");}
    if(j)require(b.before_owners==p.operations[j-1].after_owners&&b.before_storage==p.operations[j-1].after_storage,"storage continuity differs");
    const auto check=[&](const auto& ids,const auto& os,const distributed::SwapLayout& l,bool after){require(ids.size()==l.columns.size()&&os.size()==ids.size(),"binding/layout count differs");for(std::size_t k=0;k<ids.size();++k){require(storage.count(ids[k]),"missing storage binding");const auto& s=*storage.at(ids[k]);require(s.owner_id==os[k]&&s.columns==l.columns[k]&&s.operation<=j,"storage reference differs");if(after&&s.operation==j){require(s.block==k,"storage output position differs");used_storage.insert(s.storage_id);}}};
    check(b.before_storage,b.before_owners,op.before,false);check(b.after_storage,b.after_owners,op.after,true);
  }
  // No-route programs retain the planner's single 1x1 GEMM allocation floor.
  const bool floor=used_tasks.empty()&&tasks.size()==1&&shapes.begin()->second->operation==MatrixOperation::kGemm&&shapes.begin()->second->m==1&&shapes.begin()->second->n==1&&shapes.begin()->second->k==1;
  require((used_tasks.size()==tasks.size()||floor)&&used_storage.size()==storage.size(),"unused task/storage binding");
  const auto actual=SwapNativeTileDomain(p),serialized=Sizes<std::uint64_t>(e.at("native_tile_domain"));require(actual==serialized,"execution tile domain differs");
  const auto& memory=r.request.native_resident_memory;
  require(e.at("native_storage_grid_policy")== (memory.storage_grid_policy.empty()?"owner-or-row-v1":memory.storage_grid_policy),"execution/memory storage policy differs");
  const bool next_grid=memory.storage_grid_policy=="owner-or-row-next-v1";
  require(!next_grid||r.request.resident.operation_pool,"NEXT grid preference requires operation pool");
  for(const auto& storage:saved.at("storage_bindings"))require(storage.contains("prefer_owner_grid")==next_grid,"storage preference field differs from policy");
  for(auto tile:memory.admission_tiles)require(tile<=r.request.budget.max_tile,"admitted tile exceeds configured cap");
  if(!memory.storage_grid_policy.empty()){require(!memory.admission_tiles.empty(),"selected storage plan requires admission tiles");for(auto tile:actual)require(std::binary_search(memory.admission_tiles.begin(),memory.admission_tiles.end(),tile),"execution tile outside admitted domain");}
  const auto guard=r.request.budget.runtime_guard_bytes;const auto cache=Size(e.at("tile_and_group_cache_guard_bytes"));
  require(guard>=p.deployment.budget.runtime_guard_bytes,"swap guard arithmetic underflow");
  auto residual=guard-p.deployment.budget.runtime_guard_bytes;
  for(auto term:{mul(p.program.split_count,4096),mul(p.program.spec.numerics.chi_max,32),std::uint64_t(r.request.resident.operation_pool?0:p.moment_workspace_bytes),std::uint64_t(cache)}){require(residual>=term,"swap guard arithmetic underflow");residual-=term;}
  require(residual==0,"swap guard fields differ");
  ValidateSwapPoolStructure(p);
  return p;
}
std::string CreateSwapPlanReceipt(const std::string& bytes,const std::filesystem::path& path,
    const std::string& companion,const std::filesystem::path& binary,const std::filesystem::path& tool) {
  const auto start=std::chrono::steady_clock::now();
  const auto binding=ReceiptBinding(bytes,path,companion,binary,tool);
  (void)AuthenticateLaunchPlan(Json::parse(bytes),path,Json::parse(companion));
  TraceAuthentication("full-validation",1,start);
  return binding.dump()+"\n";
}
AuthenticatedLaunchPlanView AuthenticateLaunchPlanWithReceipt(const std::string& bytes,
    const std::filesystem::path& path,const std::string& companion,const SwapPlanReceiptInput& receipt,
    std::shared_ptr<const SwapJobPlan>* swap_plan) {
  const auto start=std::chrono::steady_clock::now();
  if(receipt.bytes.empty()||receipt.bytes.size()>(16U<<10)||receipt.expected_sha256.size()!=64||
      Digest(receipt.bytes)!=receipt.expected_sha256)
    throw std::invalid_argument("plan receipt digest or size differs from trusted launch binding");
  ParseStrictJson(receipt.bytes);
  if(Json::parse(receipt.bytes)!=ReceiptBinding(bytes,path,companion,receipt.production_binary,receipt.qualification_tool))
    throw std::invalid_argument("plan receipt identity, resources, rule or path changed");
  auto plan=std::make_shared<const SwapJobPlan>(DecodeAttestedSwapPlan(Json::parse(bytes)));
  AuthenticatedLaunchPlanView view{plan->resources,plan->context_path,plan->deployment.budget.node_memory_bytes,plan->program.fingerprint};
  if(swap_plan)*swap_plan=std::move(plan);
  TraceAuthentication("receipt-hit",0,start);
  return view;
}
AuthenticatedLaunchPlanView AuthenticateLaunchPlan(const nlohmann::ordered_json& document,
    const std::filesystem::path& path,const nlohmann::ordered_json& companion,
    std::shared_ptr<const SwapJobPlan>* swap_plan,
    std::shared_ptr<const PlannedSamJob>* circuit_plan){
  if(swap_plan)swap_plan->reset();
  if(circuit_plan)circuit_plan->reset();
  const auto schema=document.at("schema").get<std::string>();
  const std::filesystem::path companion_path=path.string()+".job.json";
  if(IsSwapJobPlanSchema(schema)){
    auto plan=SwapJobPlanFromJson(document,path);
    if(distributed::SwapSpecToJson(distributed::ParseSwapIsingSpec(companion))!=distributed::SwapSpecToJson(plan.program.spec))
      throw std::invalid_argument("swap scientific companion differs from plan");
    AuthenticatedLaunchPlanView view{plan.resources,plan.context_path,plan.deployment.budget.node_memory_bytes,plan.program.fingerprint};
    if(swap_plan)*swap_plan=std::make_shared<const SwapJobPlan>(std::move(plan));
    return view;
  }
  if(schema=="sam.lingsheng.job_plan.v1"){
    auto plan=JobPlanFromJson(document,path);
    const auto job=app::ParseSamJobRequest(companion,companion_path);
    if(job.fingerprint!=plan.job.fingerprint)throw std::invalid_argument("companion differs from plan");
    AuthenticatedLaunchPlanView view{circuit_plan?plan.resources:std::move(plan.resources),std::filesystem::absolute(companion.at("execution").at("platform_validation").get<std::string>()).lexically_normal(),
      job.stage6.scheduler_allocation_limit_bytes,std::to_string(job.fingerprint)};
    if(circuit_plan)*circuit_plan=std::make_shared<const PlannedSamJob>(std::move(plan));
    return view;
  }
  throw std::invalid_argument("unsupported authenticated launch plan schema");
}
AuthenticatedLaunchPlanView AuthenticateLaunchPlanCollectively(MPI_Comm world,
    const std::string& bytes,const std::filesystem::path& path,
    const std::string& companion_bytes,std::shared_ptr<const SwapJobPlan>* swap_plan,
    const SwapPlanReceiptInput* receipt,
    std::shared_ptr<const PlannedSamJob>* circuit_plan) {
  using validation::CollectivePrepare;
  std::string path_bytes;
  int rank=-1;
  CollectivePrepare(world,"launch authentication input",[&] {
    if(swap_plan)swap_plan->reset();
    if(circuit_plan)circuit_plan->reset();
    // Match the existing launch/qualifier bounded document contract.
    if(bytes.size()>(16U<<20)||companion_bytes.size()>(16U<<20))
      throw std::invalid_argument("launch authentication exceeds JSON bound");
    path_bytes=path.generic_string();
    if(MPI_Comm_rank(world,&rank)!=MPI_SUCCESS)throw std::runtime_error("launch authentication rank failed");
  });
  for(const auto text:std::array<std::string_view,3>{bytes,companion_bytes,path_bytes})
    if(!validation::AllRanksEqualStrings(world,text))
      throw std::invalid_argument("launch authentication bytes or path differ across ranks");
  std::string receipt_agreement;
  CollectivePrepare(world,"launch receipt agreement input",[&] {
    if(receipt) {
      if(receipt->bytes.size()>(16U<<10))throw std::invalid_argument("plan receipt exceeds bound");
      receipt_agreement=Json::array({receipt->bytes,receipt->expected_sha256,
        receipt->production_binary.generic_string(),receipt->qualification_tool.generic_string()}).dump();
    }
  });
  if(!validation::AllRanksEqualStrings(world,receipt_agreement))
    throw std::invalid_argument("launch receipt arguments differ across ranks");
  Json document,companion;
  bool swap=false;
  CollectivePrepare(world,"launch authentication parse",[&] {
    sam::ParseStrictJson(bytes);sam::ParseStrictJson(companion_bytes);
    document=Json::parse(bytes);companion=Json::parse(companion_bytes);
    swap=IsSwapJobPlanSchema(document.at("schema").get<std::string>());
  });
  AuthenticatedLaunchPlanView view;
  std::shared_ptr<const SwapJobPlan> authenticated;
  std::shared_ptr<const PlannedSamJob> authenticated_circuit;
  CollectivePrepare(world,"launch authentication rebuild",[&] {
    if(receipt&&!swap)throw std::invalid_argument("plan receipt requires swap schema");
    if(!swap||rank==0) {
      if(receipt)view=AuthenticateLaunchPlanWithReceipt(bytes,path,companion_bytes,*receipt,&authenticated);
      else {
        const auto start=std::chrono::steady_clock::now();
        view=AuthenticateLaunchPlan(document,path,companion,&authenticated,
            circuit_plan?&authenticated_circuit:nullptr);
        TraceAuthentication("full-validation",1,start);
      }
    }
  });
  CollectivePrepare(world,"launch authentication consume",[&] {
    if(swap&&rank!=0) {
      authenticated=std::make_shared<const SwapJobPlan>(DecodeAttestedSwapPlan(document));
      view={authenticated->resources,authenticated->context_path,
        authenticated->deployment.budget.node_memory_bytes,authenticated->program.fingerprint};
    }
    if(swap)view.swap_resources=std::shared_ptr<const AuthenticatedSwapResources>(
        new AuthenticatedSwapResources(authenticated));
  });
  if(swap_plan)*swap_plan=std::move(authenticated);
  if(circuit_plan)*circuit_plan=std::move(authenticated_circuit);
  return view;
}
}
