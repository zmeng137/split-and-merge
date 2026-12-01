#include "sam_lingsheng/live_qualification.h"
#include "contracts/sha256.h"
#include "contracts/strict_json.h"
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
namespace sam::lingsheng {
namespace {
using Json=nlohmann::ordered_json;
void Require(bool value,const char* message) {
  if(!value)throw std::invalid_argument(message);
}
void Digest(const std::string& text) { (void)sam::ParseSha256Hex(text); }
void Bound(const Json& value,double limit) {
  Require(value.is_number(),"qualification metric is not numeric");
  const auto x=value.get<double>();
  Require(std::isfinite(x)&&x>=0&&x<=limit,"qualification metric exceeds fixed tolerance");
}
std::size_t Size(const Json& value) {
  Require(value.is_number_unsigned()||(value.is_number_integer()&&value.get<std::int64_t>()>=0),
          "qualification count must be nonnegative integer");
  return value.get<std::size_t>();
}
void Numeric(const Json& doc,std::size_t ranks,std::array<std::size_t,2> grid,std::size_t threads,
             bool empty_tiles_required) {
  Require(doc.at("schema")=="sam.lingsheng.bounded_numerics.v1"&&
    doc.at("rank_count")==ranks&&doc.at("process_grid")==grid&&doc.at("threads")==threads&&
    doc.at("tolerance")==1e-11&&doc.at("cases").size()==3,"wrong bounded numerical contract");
  std::size_t index=0;
  for(const auto shape:{std::array<std::size_t,2>{16,12},{8,8},{3,2}}) {
    const auto& row=doc.at("cases").at(index++);
    Require(row.at("matrix_rows")==shape[0]&&row.at("matrix_columns")==shape[1]&&
        row.at("block_rows")==2&&row.at("block_columns")==2,"wrong numerical case geometry");
    for(const char* key:{"spectrum_relative_max","reconstruction_relative_frobenius",
        "u_orthogonality_normalized_frobenius","vh_orthogonality_normalized_frobenius",
        "gemm_relative_frobenius"})Bound(row.at(key),1e-11);
    Require(row.at("singular_values").size()==shape[1],"incomplete singular spectrum");
    for(std::size_t k=0;k<shape[1];++k) {
      const auto value=row.at("singular_values").at(k).get<double>();
      Require(std::isfinite(value)&&std::abs(value-static_cast<double>(shape[1]-k))<=1e-11*shape[1],
              "singular spectrum differs from analytic reference");
    }
  }
  if (ranks>16) {
    const auto& row=doc.at("full_group_case");
    Require(row.at("matrix_rows")==ranks && row.at("matrix_columns")==8 &&
            row.at("kernel_process_grid")==grid &&
            row.at("block_rows")==2 && row.at("block_columns")==2 &&
            row.at("gemm_output_columns")==2 &&
            row.at("singular_values").size()==8,
            "missing actual full-group thin SVD qualification");
    for (const char* key:{"spectrum_relative_max","reconstruction_relative_frobenius",
        "u_orthogonality_normalized_frobenius","vh_orthogonality_normalized_frobenius",
        "gemm_relative_frobenius"}) Bound(row.at(key),1e-11);
    for (std::size_t k=0;k<8;++k) {
      const auto value=row.at("singular_values").at(k).get<double>();
      Require(std::isfinite(value)&&std::abs(value-(8.0-k))<=8e-11,
              "full-group spectrum differs from analytic reference");
    }
  }
  if (!empty_tiles_required && !doc.contains("empty_tile_cases")) return;
  Require(ranks > 0 && grid[0] > 0 && grid[1] > 0 &&
          grid[0] <= ranks && grid[1] == ranks / grid[0] && ranks % grid[0] == 0 && threads > 0,
          "unsupported empty-tile execution geometry");
  const auto& cases = doc.at("empty_tile_cases");
  Require(cases.is_array() && cases.size() == 4, "incomplete empty-tile qualification");
  index = 0;
  for (const auto shape : {std::array<std::size_t, 2>{16, 12}, {1, 12}, {16, 1}, {1, 1}}) {
    const auto& row = cases.at(index++);
    Require(row.at("matrix_rows") == shape[0] && row.at("matrix_columns") == shape[1] &&
        row.at("contraction_rank") == 1 && row.at("block_rows") == 1 && row.at("block_columns") == 1,
        "wrong empty-tile GEMM geometry");
    Bound(row.at("gemm_relative_frobenius"), 1e-11);
  }
}
void RequireEmptyTileSupport(const ResourcePlan& plan) {
  if (!plan.request.budget.empty_tiles_qualified) return;
  for (const auto& stage : plan.stages) for (const auto& task : stage.tasks)
    Require(!task.empty_tiles || task.tile == 1,
            "empty-tile live qualification supports only tile 1");
}
void Occurrence(const Json& doc,std::size_t ranks,std::array<std::size_t,2> grid) {
  const std::size_t full_rank=8;
  Require(doc.at("schema")=="sam.lingsheng.bounded_occurrence.v1"&&doc.at("rank_count")==ranks&&
    doc.at("process_grid")==grid&&doc.at("exterior_rank")==ranks&&
    doc.at("middle_rank")==2&&doc.at("full_rank")==full_rank&&
    doc.at("state_size")==4*ranks*ranks&&Size(doc.at("checks_per_rank"))>=400&&
    doc.at("cases").size()==4,"wrong bounded occurrence contract");
  std::set<std::pair<std::string,std::string>> seen;
  for(const auto& row:doc.at("cases")) {
    const auto route=row.at("core_route").get<std::string>();
    const auto retention=row.at("retention").get<std::string>();
    Require((route=="local-lapack"||route=="distributed-pzgesvd")&&
      (retention=="full"||retention=="relative-error-0.05")&&seen.emplace(route,retention).second,
      "missing or duplicate occurrence path");
    const bool full=retention=="full";const auto kept=Size(row.at("retained_rank"));
    Require(full?kept==full_rank:(kept>0&&kept<full_rank),"wrong measured retained rank");
    Bound(row.at("infidelity"),full?1e-10:.05);
    Bound(row.at("phase_aligned_max_error"),full?1e-10:2.0);
  }
}
Json RankFacts(const std::vector<platform::DonauRankResourceFacts>& facts,const ResourcePlan& plan) {
  Require(facts.size()==plan.world_ranks,"live qualification rank count mismatch");
  Json rows=Json::array();
  std::map<std::string,std::set<std::size_t>> cpus;
  std::map<std::string,std::size_t> occupancy;
  for(std::size_t rank=0;rank<facts.size();++rank) {
    const auto& f=facts[rank];platform::ValidateDonauMemoryEvidence(f.memory);
    Require(f.world_rank==rank&&!f.node_id.empty()&&
      f.allowed_cpu_ids.size()>=plan.threads_per_rank+plan.request.budget.auxiliary_threads&&
      f.memory.budget_bytes==plan.rank_memory_ceiling&&f.memory.local_rank_count==plan.ranks_per_node,
      "live qualification CPU/memory/rank contract mismatch");
    Require(std::is_sorted(f.allowed_cpu_ids.begin(),f.allowed_cpu_ids.end()),"unordered CPU allocation");
    for(auto cpu:f.allowed_cpu_ids)Require(cpus[f.node_id].insert(cpu).second,"live ranks overlap CPUs");
    ++occupancy[f.node_id];
    rows.push_back({{"world_rank",f.world_rank},{"node_id",f.node_id},{"numa_id",f.numa_id},
      {"allowed_cpu_ids",f.allowed_cpu_ids},{"memory_budget_bytes",f.memory.budget_bytes},
      {"memory_evidence_sha256",f.memory.normalized_evidence_sha256}});
  }
  Require(occupancy.size()==plan.required_nodes,"live qualification node count mismatch");
  for(const auto& node:occupancy)Require(node.second==plan.ranks_per_node,"nonuniform rank placement");
  return rows;
}
using Groups=LiveQualificationGroupSet;
Groups ExpectedGroups(const ResourcePlan& plan,const std::vector<platform::DonauRankResourceFacts>& facts) {
  std::vector<std::uint64_t> world(plan.world_ranks);std::iota(world.begin(),world.end(),0);
  Groups result{{world,platform::DefaultGenericMpiQualificationGrid(plan.world_ranks)}};
  for(const auto& stage:plan.stages)for(const auto& task:stage.tasks) {
    Require(task.threads==plan.threads_per_rank,"planned group T differs from qualification T");
    const auto grid=std::array<std::size_t,2>{task.process_rows,task.process_cols};
    result.emplace(task.ranks,grid);
    std::map<std::string,std::size_t> nodes;
    for(auto rank:task.ranks)++nodes[facts.at(rank).node_id];
    Require(nodes.size()==task.nodes,"planned subgroup node count mismatch");
    Require(task.nodes>0 && task.ranks.size()%task.nodes==0,"nonuniform task rank allocation");
    for(const auto& node:nodes)Require(node.second==task.ranks.size()/task.nodes,"subgroup rank occupancy mismatch");
    const auto& core=task.core_svd;
    if(!core.ranks.empty()){
      Require(core.ranks.size()<=task.ranks.size()&&std::is_sorted(core.ranks.begin(),core.ranks.end())&&
          std::adjacent_find(core.ranks.begin(),core.ranks.end())==core.ranks.end()&&
          std::includes(task.ranks.begin(),task.ranks.end(),core.ranks.begin(),core.ranks.end()),"core qualification ranks are not an ordered parent subset");
      Require(core.threads>0&&core.threads<=plan.threads_per_rank&&core.tile>0&&core.tile<=2147483647,
          "core qualification thread/tile policy invalid");
      Require(core.process_rows>0&&core.process_rows<=core.ranks.size()&&core.ranks.size()%core.process_rows==0&&core.process_cols==core.ranks.size()/core.process_rows,"core qualification grid differs from rank count");
      std::set<std::string> core_nodes;for(auto rank:core.ranks)core_nodes.insert(facts.at(rank).node_id);
      Require(core_nodes.size()==core.nodes,"core qualification node count differs");
      result.emplace(core.ranks,std::array<std::size_t,2>{core.process_rows,core.process_cols});
    }
  }
  // Native contained layers use complete frozen storage pools, including
  // zero-work ranks. Qualify missing pools before calculation; preserve the
  // established task geometry whenever the same pool is already present.
  const auto add_pool=[&](std::vector<std::uint64_t> ranks) {
    std::sort(ranks.begin(),ranks.end());
    ranks.erase(std::unique(ranks.begin(),ranks.end()),ranks.end());
    Require(!ranks.empty()&&ranks.back()<plan.world_ranks,"invalid native qualification owner pool");
    if(std::none_of(result.begin(),result.end(),[&](const auto& entry){return entry.first==ranks;}))
      result.emplace(ranks,platform::DefaultGenericMpiQualificationGrid(ranks.size()));
    if(plan.request.native_resident_memory.version==2&&plan.request.native_resident_memory.packed_frame_elements)
      result.emplace(ranks,std::array<std::size_t,2>{1,ranks.size()});
  };
  std::map<std::pair<bool,std::uint64_t>,std::vector<std::uint64_t>> storage;
  for(const auto& slice:plan.mps_slices)
    storage[{slice.candidate,slice.block_id}].push_back(slice.rank);
  for(const auto& entry:storage) add_pool(entry.second);
  for(const auto& pool:plan.resident_owners) {
    Require(pool.threads==plan.threads_per_rank,"native owner T differs from qualification T");
    if(plan.request.native_resident_memory.version==2)
      result.emplace(pool.ranks,std::array<std::size_t,2>{pool.process_rows,pool.process_cols});
    add_pool(pool.ranks);
  }
  return result;
}
void RuntimeGroupBinding(const Json& group,std::uint64_t threads,
    const std::set<std::array<std::uint64_t,2>>& policies){
  Require(group.is_object()&&group.size()==(policies.empty()?3:4)&&group.at("threads")==threads,
      "runtime group binding differs from planned threads");
  if(!policies.empty()){
    Json expected=Json::array();for(const auto& policy:policies)expected.push_back({{"threads",policy[0]},{"tile",policy[1]}});
    Require(group.at("core_policies")==expected,"runtime core thread/tile binding differs from frozen plan");
  }
}
}
namespace {
LiveQualificationGroupSet GroupsForLiveFacts(const ResourcePlan& plan,
    const std::vector<platform::DonauRankResourceFacts>& facts) {
  (void)RankFacts(facts,plan);
  return ExpectedGroups(plan,facts);
}
}
LiveQualificationGroupSet LiveQualificationGroups(const ResourcePlan& plan,
    const std::vector<platform::DonauRankResourceFacts>& facts) {
  ValidateResourcePlan(plan);return GroupsForLiveFacts(plan,facts);
}
LiveQualificationGroupSet LiveQualificationGroups(const AuthenticatedSwapResources& plan,
    const std::vector<platform::DonauRankResourceFacts>& facts) {
  return GroupsForLiveFacts(plan.resources(),facts);
}
std::set<std::array<std::uint64_t,2>> LiveCoreQualificationPolicies(
    const ResourcePlan& plan,const std::vector<std::uint64_t>& ranks,std::array<std::size_t,2> grid){
  std::set<std::array<std::uint64_t,2>> result;
  for(const auto& stage:plan.stages)for(const auto& task:stage.tasks){const auto& core=task.core_svd;
    if(!core.ranks.empty()&&core.ranks==ranks&&core.process_rows==grid[0]&&core.process_cols==grid[1])
      result.insert({core.threads,core.tile});
  }
  return result;
}
namespace {
platform::VerifiedGenericMpiQualification VerifyReceiptForResources(
    std::string_view bytes, const LiveQualificationBinding& expected,
    const platform::CompiledProductPlatformDescriptor& compiled,
    const std::vector<platform::DonauRankResourceFacts>& facts,const ResourcePlan& plan) {
  Require(bytes.size()<=1U<<20,"live qualification receipt exceeds bound");
  RequireEmptyTileSupport(plan);
  Require(compiled.identity.kind==platform::CompiledProductPlatformKind::kLingShengProviderBuild&&
      compiled.provider&&compiled.build,"live qualification requires compiled platform identity");
  const auto p=platform::VerifyProviderIdentity(*compiled.provider);
  const auto b=platform::VerifyProductPlatformBuildIdentity(*compiled.build,p);
  Require(p.fingerprint()==compiled.identity.provider_fingerprint&&b.fingerprint()==compiled.identity.build_fingerprint,
          "compiled platform identity mismatch");
  for(const auto& value:{expected.plan_sha256,expected.job_sha256,expected.sam_binary_sha256,
      expected.qualifier_binary_sha256})Digest(value);
  Require(!expected.ccs_job_id.empty(),"missing allocation job identity");
  (void)sam::ParseStrictJson(std::string(bytes));
  const auto doc=Json::parse(bytes);
  const bool runtime_binding = doc.is_object() &&
      doc.value("schema",std::string{}) == "sam.lingsheng-live-binding.v1";
  Require(doc.dump()==bytes&&doc.is_object()&&
      ((doc.size()==11&&doc.at("schema")=="sam.lingsheng-live-qualification.v1")||
       (doc.size()==12&&doc.at("schema")=="sam.lingsheng-live-qualification.v2")||
       (doc.size()==12&&runtime_binding)),"noncanonical live receipt");
  Require(doc.at("plan_sha256")==expected.plan_sha256&&doc.at("job_sha256")==expected.job_sha256&&
    doc.at("sam_binary_sha256")==expected.sam_binary_sha256&&
    doc.at("qualifier_binary_sha256")==expected.qualifier_binary_sha256&&
    doc.at("provider_fingerprint")==p.fingerprint()&&doc.at("build_fingerprint")==b.fingerprint()&&
    doc.at("ccs_job_id")==expected.ccs_job_id&&doc.at("threads")==plan.threads_per_rank,
    "live qualification differs from current launch identity");
  Require(doc.at("rank_facts")==RankFacts(facts,plan),"live qualification differs from current rank facts");
  if(runtime_binding) {
    const auto& evidence=doc.at("numerical_evidence");
    Require(evidence.is_object()&&evidence.size()==1&&evidence.at("mode")=="not-run",
            "runtime binding cannot claim numerical qualification");
  } else if(doc.at("schema")=="sam.lingsheng-live-qualification.v2") {
    const auto& evidence=doc.at("numerical_evidence");
    Require(evidence.is_object()&&evidence.size()==3&&
        evidence.at("mode")=="historical-reuse", "invalid numerical reuse provenance");
    const auto cached=VerifyReusableNumericalReceipt(
        evidence.at("receipt").get<std::string>(),
        evidence.at("receipt_sha256").get<std::string>(), expected, compiled, facts, plan);
    Require(doc.at("groups").dump()==cached, "reused numerical measurements differ from cache");
  }
  auto groups=ExpectedGroups(plan,facts);
  Require(doc.at("groups").is_array()&&doc.at("groups").size()==groups.size(),"incomplete group qualification");
  for(const auto& group:doc.at("groups")) {
    const auto ranks=group.at("world_ranks").get<std::vector<std::uint64_t>>();
    const auto grid=group.at("process_grid").get<std::array<std::size_t,2>>();
    const auto found=groups.find({ranks,grid});
    Require(found!=groups.end(),"unknown or repeated group qualification");
    const auto policies=LiveCoreQualificationPolicies(plan,ranks,grid);
    if(runtime_binding) {
      RuntimeGroupBinding(group,plan.threads_per_rank,policies);
    } else {
      Require(policies.empty(),"independent core policies require current runtime binding");
      Numeric(group.at("numerics"),ranks.size(),found->second,plan.threads_per_rank,
              plan.request.budget.empty_tiles_qualified);
      Occurrence(group.at("occurrence"),ranks.size(),found->second);
    }
    groups.erase(found);
  }
  const auto digest=sam::Sha256Hex(sam::ComputeSha256(
      reinterpret_cast<const std::uint8_t*>(bytes.data()),bytes.size()));
  const auto grid=platform::DefaultGenericMpiQualificationGrid(plan.world_ranks);
  const auto manifest=runtime_binding
      ? LiveRuntimeBindingManifest(compiled,plan.world_ranks,grid,digest)
      : LiveQualificationManifest(compiled,plan.world_ranks,grid,digest);
  return platform::VerifyGenericMpiQualificationManifest(manifest,{p.family(),b.fingerprint(),b.compiler().sha256,
    b.mpi_compiler_wrapper().sha256,p.fingerprint(),p.integer_abi(),p.complex128_bytes(),p.complex128_alignment(),
    plan.world_ranks,grid,digest,runtime_binding ? platform::GenericMpiQualificationScope::kRuntimeBinding
                                              : platform::GenericMpiQualificationScope::kNumericalPassed});
}
}  // namespace
platform::VerifiedGenericMpiQualification VerifyLiveQualificationReceipt(
    std::string_view bytes,const LiveQualificationBinding& expected,
    const platform::CompiledProductPlatformDescriptor& compiled,
    const std::vector<platform::DonauRankResourceFacts>& facts,const ResourcePlan& plan) {
  Require(bytes.size()<=1U<<20,"live qualification receipt exceeds bound");
  ValidateResourcePlan(plan);return VerifyReceiptForResources(bytes,expected,compiled,facts,plan);
}
platform::VerifiedGenericMpiQualification VerifyLiveQualificationReceipt(
    std::string_view bytes,const LiveQualificationBinding& expected,
    const platform::CompiledProductPlatformDescriptor& compiled,
    const std::vector<platform::DonauRankResourceFacts>& facts,const AuthenticatedSwapResources& plan) {
  return VerifyReceiptForResources(bytes,expected,compiled,facts,plan.resources());
}
std::string VerifyReusableNumericalReceipt(
    std::string_view bytes, const std::string& accepted_sha256,
    const LiveQualificationBinding& expected,
    const platform::CompiledProductPlatformDescriptor& compiled,
    const std::vector<platform::DonauRankResourceFacts>& facts,
    const ResourcePlan& plan) {
  Require(bytes.size()<=1U<<19,"numerical cache exceeds bound");
  Digest(accepted_sha256);
  Require(sam::Sha256Hex(sam::ComputeSha256(
      reinterpret_cast<const std::uint8_t*>(bytes.data()),bytes.size()))==accepted_sha256,
      "numerical cache digest mismatch");
  (void)sam::ParseStrictJson(std::string(bytes));
  auto original=Json::parse(bytes);
  Require(original.is_object()&&original.dump()==bytes&&original.size()==11&&
      original.at("schema")=="sam.lingsheng-live-qualification.v1",
      "unsupported or noncanonical numerical cache");
  // Only allocation-specific fields are replaced. Binary/provider/build/thread
  // identities, group geometry and all measured metrics are checked unchanged.
  Digest(original.at("plan_sha256").get<std::string>());
  Digest(original.at("job_sha256").get<std::string>());
  Require(!original.at("ccs_job_id").get<std::string>().empty()&&
      original.at("rank_facts").is_array()&&original.at("rank_facts").size()==plan.world_ranks,
      "malformed historical allocation identity");
  std::size_t rank=0;
  for(const auto& row:original.at("rank_facts")) {
    Require(row.is_object()&&row.size()==6&&Size(row.at("world_rank"))==rank++&&
        !row.at("node_id").get<std::string>().empty()&&
        Size(row.at("memory_budget_bytes"))>0,"malformed historical rank facts");
    (void)Size(row.at("numa_id"));
    Digest(row.at("memory_evidence_sha256").get<std::string>());
    Require(row.at("allowed_cpu_ids").is_array()&&
        row.at("allowed_cpu_ids").size()>=plan.threads_per_rank,"malformed historical CPU facts");
    std::optional<std::size_t> previous;
    for(const auto& cpu:row.at("allowed_cpu_ids")) {
      const auto value=Size(cpu);
      Require(!previous||value>*previous,"malformed historical CPU order");
      previous=value;
    }
  }
  original["plan_sha256"]=expected.plan_sha256;
  original["job_sha256"]=expected.job_sha256;
  original["ccs_job_id"]=expected.ccs_job_id;
  original["rank_facts"]=RankFacts(facts,plan);
  (void)VerifyLiveQualificationReceipt(original.dump(),expected,compiled,facts,plan);
  return original.at("groups").dump();
}
std::string LiveQualificationManifest(const platform::CompiledProductPlatformDescriptor& compiled,
    std::size_t ranks,std::array<std::size_t,2> grid,const std::string& digest) {
  Require(compiled.provider&&compiled.build,"missing compiled qualification descriptor");Digest(digest);
  const auto& p=*compiled.provider;const auto& b=*compiled.build;
  return platform::BuildGenericMpiQualificationManifest({p.family,b.build_fingerprint,b.compiler.sha256,
    b.mpi_compiler_wrapper.sha256,p.provider_fingerprint,p.integer_abi,p.complex128_bytes,p.complex128_alignment,
    ranks,grid,digest,true,true,true,true,true,true});
}
std::string LiveRuntimeBindingManifest(const platform::CompiledProductPlatformDescriptor& compiled,
    std::size_t ranks,std::array<std::size_t,2> grid,const std::string& digest) {
  Require(compiled.provider&&compiled.build,"missing compiled runtime binding descriptor");Digest(digest);
  const auto& p=*compiled.provider;const auto& b=*compiled.build;
  return platform::BuildGenericMpiQualificationManifest({p.family,b.build_fingerprint,b.compiler.sha256,
    b.mpi_compiler_wrapper.sha256,p.provider_fingerprint,p.integer_abi,p.complex128_bytes,p.complex128_alignment,
    ranks,grid,digest,false,false,false,false,false,false,platform::GenericMpiQualificationScope::kRuntimeBinding});
}
}
