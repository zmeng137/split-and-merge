#include "platforms/lingsheng/job_plan.h"
#include "platforms/lingsheng/stable_owner_assignment.h"
#include "platforms/lingsheng/tensor_lifetime_budget.h"

#include "core/local_errors.h"
#include "linalg/memory_budget.h"
#include "mps/local/regrouping_plan.h"
#include "planning/scientific_geometry.h"
#include "parallel/scalapack_svd_route.h"
#include "profiling/profile_capacity.h"

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <utility>

namespace sam::lingsheng {
namespace {
using U64 = std::uint64_t;
using Widths = std::vector<std::size_t>;
using Interval = std::tuple<std::size_t, std::size_t, U64>;

// One communicator executes these kernels sequentially. Keep each shape paired.
void AppendShape(MatrixTask* task, U64 m, U64 n, U64 k = 0) {
  if (task->m == 0) {
    task->m = m;
    task->n = n;
    task->k = k;
  } else {
    task->subsequent_shapes.push_back({m, n, k});
  }
}

void Require(bool valid, const char* message) {
  if (!valid) throw sam::local::LocalInputError(message);
}
U64 Multiply(U64 a, U64 b) {
  if (b != 0 && a > std::numeric_limits<U64>::max() / b) {
    throw sam::local::ResourceLimit("job geometry exceeds uint64 representation");
  }
  return a * b;
}
U64 PowerOfTwo(std::size_t sites) {
  if (sites >= std::numeric_limits<U64>::digits) {
    throw sam::local::ResourceLimit("physical dimension exceeds uint64 representation");
  }
  return U64{1} << sites;
}
using Topology = sam::planning::CircuitTopology;

class Geometry {
 public:
  Geometry(std::size_t sites, U64 chi, const Topology& topology,
           const std::vector<distributed::LogicalBlockRecord>& resume)
      : sites_(sites), chi_(chi) {
    if (resume.empty()) return;
    std::vector<std::size_t> order;
    Widths widths;
    std::size_t cut = 0;
    U64 previous = 1;
    std::set<std::size_t> ids;
    for (const auto& block : resume) {
      const auto width = block.physical_site_ids.size();
      Require(width > 0 && ids.insert(block.block_id).second &&
                  block.extents[0] == previous && block.extents[2] > 0 &&
                  block.extents[1] == PowerOfTwo(width),
              "resume block dimensions or bond continuity are invalid");
      cut = sam::local::CheckedAdd({cut, width});
      Require(cut <= sites_, "resume block coverage exceeds circuit");
      widths.push_back(width);
      order.insert(order.end(), block.physical_site_ids.begin(), block.physical_site_ids.end());
      previous = block.extents[2];
      resume_bonds_[cut] = previous;
    }
    Require(cut == sites_ && previous == 1 && order == topology.order,
            "resume blocks disagree with circuit physical order");
    Require(std::find(topology.partitions.begin(), topology.partitions.end(), widths) !=
                topology.partitions.end(),
            "resume partition is absent from job candidates");
  }

  U64 Bond(std::size_t cut) const {
    Require(cut <= sites_, "bond cut exceeds site count");
    const U64 bound = sam::planning::BondBound(cut, sites_, chi_);
    const auto actual = resume_bonds_.find(cut);
    return actual == resume_bonds_.end() ? bound : std::max(bound, actual->second);
  }

  MpsBlockBound Block(U64 id, std::size_t begin, std::size_t width) const {
    return {id, Bond(begin), PowerOfTwo(width), Bond(sam::local::CheckedAdd({begin, width}))};
  }

 private:
  std::size_t sites_;
  U64 chi_;
  std::map<std::size_t, U64> resume_bonds_;
};

struct DerivedPlan {
  bool align_resident_output = true;
  bool incremental_qr = false;
  ResourcePlanRequest request;
  std::vector<RegroupTransitionAssignment> transitions;
  std::map<Interval, U64> storage;
  std::map<U64, TaskTensorBounds> tensor_bounds;
  std::map<Widths, std::vector<U64>> partition_owners;
  std::map<U64, U64> task_owners;
  U64 next_stage = 1, next_task = 1;
  U64 next_lease = 1;
  Widths initial_widths;
  std::vector<MpsBlockBound> initial_tensors;
  bool resumed=false;
  std::map<U64,std::vector<std::pair<U64,U64>>> stored_physical_splits;

  void FreezeStoredLayouts() {
    if(request.native_resident_memory.version!=2)return;
    for(auto& phase:request.native_resident_memory.phases)for(auto& value:phase.tensors)if(!value.canonical) {
      const auto found=stored_physical_splits.find(value.tensor.id);
      if(found!=stored_physical_splits.end())for(const auto& split:found->second)
        value.stored_shapes.push_back({Multiply(value.tensor.left,split.first),Multiply(split.second,value.tensor.right),0});
    }
  }

  NativeLifetimePhase Phase(const std::string& label) const {
    NativeLifetimePhase phase;phase.id=request.native_resident_memory.phases.size()+1;
    phase.label=label;return phase;
  }
  void PushNativePhase(NativeLifetimePhase phase,const std::vector<NativeLifetimeTensor>& formal,bool startup=false) {
    request.native_resident_memory.phases.push_back(phase);
    if(!startup)return;
    phase.id=request.native_resident_memory.phases.size()+1;
    phase.label+="-bootstrap-canonical-coexistence";
    const bool working_only=phase.label.find("partition-gate")==0||phase.label.find("transition-commit")==0;
    if(working_only)for(const auto& source:formal)
      phase.tensors.erase(std::remove_if(phase.tensors.begin(),phase.tensors.end(),
          [&](const auto& value){return value.lease_id==source.lease_id;}),phase.tensors.end());
    for(std::size_t i=0;i<formal.size();++i) {
      auto value=formal[i];
      const auto actual=initial_tensors.at(i);value.tensor.left=actual.left;value.tensor.right=actual.right;
      // Imported native source and same-partition gate successors have the
      // known startup bonds. A fresh product state has unit bonds, regardless
      // of the eventual chi bound of this partition.
      for(auto& tensor:phase.tensors)if(tensor.tensor.id==value.tensor.id) {
        tensor.tensor.left=actual.left;tensor.tensor.right=actual.right;
      }
      value.lease_id=next_lease++;value.canonical=true;phase.tensors.push_back(value);
    }
    request.native_resident_memory.phases.push_back(std::move(phase));
  }
  std::vector<NativeLifetimeTensor> PartitionTensors(const Geometry& geometry,const Widths& widths,bool canonical=false) {
    std::vector<NativeLifetimeTensor> result;
    std::size_t begin=0;
    for(std::size_t i=0;i<widths.size();++i) {
      const auto owner=Owner(widths,i);
      result.push_back({next_lease++,owner,geometry.Block(Storage(geometry,begin,widths[i],owner),begin,widths[i]),canonical});
      begin+=widths[i];
    }
    return result;
  }
  void AddPartitionLifetimes(const Geometry& geometry,const Widths& widths) {
    if(request.native_resident_memory.version!=2)return;
    const auto formal=PartitionTensors(geometry,widths);
    auto exchange=Phase("partition-checkpoint-native-canonical-coexistence");
    exchange.tensors=formal;
    const auto canonical=PartitionTensors(geometry,widths,true);
    exchange.tensors.insert(exchange.tensors.end(),canonical.begin(),canonical.end());
    request.native_resident_memory.phases.push_back(std::move(exchange));
    auto gate=Phase("partition-gate-old-formal-and-candidate");
    gate.tensors=formal;
    const auto candidate=PartitionTensors(geometry,widths);
    gate.tensors.insert(gate.tensors.end(),candidate.begin(),candidate.end());
    gate.gate_owner_ids=partition_owners.at(widths);
    if(request.resident.shared_world) {
      std::sort(gate.gate_owner_ids.begin(),gate.gate_owner_ids.end());
      gate.gate_owner_ids.erase(std::unique(gate.gate_owner_ids.begin(),gate.gate_owner_ids.end()),gate.gate_owner_ids.end());
    }
    PushNativePhase(std::move(gate),formal,widths==initial_widths);
  }

  void AddTransitionLifetimes(const Geometry& geometry,const Widths& source,const Widths& target,
      const local::RegroupingPlan& logical,const RegroupTransitionAssignment& assignment) {
    if(request.native_resident_memory.version!=2)return;
    const auto formal=PartitionTensors(geometry,source);
    auto split=Phase("transition-split-source-formal-and-private-factorization");
    split.tensors=formal;
    for(auto id:assignment.source_task_ids)if(id)split.task_ids.push_back(id);
    const bool startup=resumed&&source==initial_widths;
    PushNativePhase(std::move(split),formal,startup);
    std::vector<NativeLifetimeTensor> fragments;
    std::size_t begin=0;
    for(std::size_t i=0;i<source.size();++i) {
      const auto& chain=logical.source_splits().at(i);
      if(chain.refinement_segments.size()==1)fragments.push_back(formal[i]);
      else for(auto width:chain.refinement_segments) {
        fragments.push_back({next_lease++,Owner(source,i),geometry.Block(Storage(geometry,begin,width,Owner(source,i)),begin,width),false});
        begin+=width;
      }
      if(chain.refinement_segments.size()==1)begin+=source[i];
    }
    auto ready=Phase("transition-split-complete-shared-fragments");
    ready.tensors=formal;ready.tensors.insert(ready.tensors.end(),fragments.begin(),fragments.end());
    PushNativePhase(std::move(ready),formal,startup);
    if(incremental_qr){
      // Frozen conservative envelope for moving the center through either the
      // source or its refinement. Immutable source, working tensors, private
      // QR/LQ input/Q, connector on both owners and GEMM output can coexist.
      // Overcounting source and refinement here also covers partial splits.
      auto moving=Phase("incremental-center-source-refinement-and-connector");
      moving.tensors=formal;
      for(const auto* chain:std::array<const std::vector<NativeLifetimeTensor>*,2>{&formal,&fragments})for(const auto& tensor:*chain){
        // Mirrored QR retains caller A, a separate A^H/Qr and returned Qr^H.
        // Transposing the rank map preserves each element's physical owner,
        // so two extra full tensor leases bound both additional allocations.
        const unsigned copies=request.center_lq_route=="adjoint-qr-v1"?6:4;
        for(unsigned copy=0;copy<copies;++copy){auto x=tensor;x.lease_id=next_lease++;moving.tensors.push_back(std::move(x));}
        for(auto bond:{tensor.tensor.left,tensor.tensor.right}){
          auto connector=tensor;connector.lease_id=next_lease++;
          // Connectors are temporary matrices, not stored physical blocks;
          // zero prevents stored physical layouts being attached to them.
          connector.tensor={0,bond,1,bond};
          connector.stored_shapes={{bond,bond,0}};moving.tensors.push_back(std::move(connector));
        }
      }
      for(auto id:assignment.source_task_ids)if(id)moving.task_ids.push_back(id);
      PushNativePhase(std::move(moving),formal,startup);
    }
    const auto outputs=PartitionTensors(geometry,target);
    auto merge=Phase("transition-merge-pending-fragment-and-output-overlap");
    merge.tensors=formal;merge.tensors.insert(merge.tensors.end(),fragments.begin(),fragments.end());
    for(std::size_t i=0;i<outputs.size();++i) {
      if(assignment.target_task_ids[i])merge.task_ids.push_back(assignment.target_task_ids[i]);
      else merge.tensors.push_back(outputs[i]);
    }
    // A target owner's scratch includes its output. Retained fragments on
    // other owners can still be awaiting their independent consumer; reserve
    // that overlap until the safe merge boundary, then release at commit.
    PushNativePhase(std::move(merge),formal,startup);
    auto commit=Phase("transition-commit-source-formal-and-successor");
    commit.tensors=formal;commit.tensors.insert(commit.tensors.end(),outputs.begin(),outputs.end());
    PushNativePhase(std::move(commit),formal,startup);
  }

  U64 Owner(const Widths& widths, std::size_t index) const {
    return request.resident.version ? partition_owners.at(widths).at(index) : 0;
  }

  U64 Storage(const Geometry& geometry, std::size_t begin, std::size_t width, U64 owner = 0) {
    Require(!request.resident.version || owner != 0, "resident storage has no owner");
    const auto key = Interval{begin, width, owner};
    const auto found = storage.find(key);
    if (found != storage.end()) return found->second;
    const U64 id = storage.size() + 1;
    storage.emplace(key, id);
    const auto block = geometry.Block(id, begin, width);
    // The storage catalogue supplies bootstrap/export placements. Native v2
    // admission uses explicit lease phases below, not this interval union.
    request.old_blocks.push_back(block);
    request.candidate_blocks.push_back(block);
    if (request.resident.version) request.resident.storage_bindings.push_back({id, owner});
    return id;
  }

  void AddTransition(const Geometry& geometry, const Widths& source, const Widths& target) {
    const auto logical = sam::local::BuildRegroupingPlan(source, target);
    RegroupTransitionAssignment assignment;
    assignment.source_partition = source;
    assignment.target_partition = target;
    assignment.source_task_ids.resize(source.size());
    assignment.target_task_ids.resize(target.size());
    TaskStage split{next_stage++, {}}, merge{next_stage++, {}};

    std::size_t source_begin = 0;
    for (const auto& chain : logical.source_splits()) {
      const auto index = chain.source_block_index;
      const auto width = source.at(index);
      std::size_t cursor = source_begin;
      MatrixTask task{next_task, MatrixOperation::kSvd, 0, 0, 0, 0};
      TaskTensorBounds memory;
      memory.inputs.push_back(geometry.Block(0, source_begin, width));
      std::vector<MpsBlockBound> earlier_left;
      for (std::size_t i = 0; i < chain.refinement_segments.size(); ++i) {
        const auto part = chain.refinement_segments[i];
        Storage(geometry, cursor, part, Owner(source, index));
        if (i + 1 < chain.refinement_segments.size()) {
          const auto shape = sam::planning::SplitShape(geometry.Bond(cursor), part,
              source_begin + width - cursor - part, geometry.Bond(source_begin + width));
          AppendShape(&task, shape.m, shape.n, shape.k);
          auto earlier=earlier_left;
          if (i) earlier.push_back(geometry.Block(0,cursor,source_begin+width-cursor));
          memory.steps.push_back({std::move(earlier),
              {geometry.Block(0,cursor,part),
               geometry.Block(0,cursor+part,source_begin+width-cursor-part)},
              geometry.Bond(cursor+part)});
        }
        const auto fragment=geometry.Block(0,cursor,part);
        earlier_left.push_back(fragment);
        memory.final_fragments.push_back(fragment);
        cursor = sam::local::CheckedAdd({cursor, part});
      }
      if (chain.refinement_segments.size() > 1) {
        const auto storage_id=Storage(geometry,source_begin,width,Owner(source,index));
        stored_physical_splits[storage_id].push_back({PowerOfTwo(chain.refinement_segments.front()),
            PowerOfTwo(width-chain.refinement_segments.front())});
        assignment.source_task_ids[index] = next_task++;
        split.tasks.push_back(task);
        task_owners.emplace(task.id, Owner(source, index));
        tensor_bounds.emplace(task.id,std::move(memory));
      }
      source_begin = sam::local::CheckedAdd({source_begin, width});
    }

    std::size_t target_begin = 0;
    for (std::size_t index = 0; index < logical.target_merges().size(); ++index) {
      const auto& chain = logical.target_merges()[index];
      const auto& refinement = logical.refinement_partition();
      std::size_t prefix = refinement.at(chain.refinement_begin);
      MatrixTask task{next_task, MatrixOperation::kGemm, 0, 0, 0, 0};
      TaskTensorBounds memory;
      std::size_t input_begin=target_begin;
      for (std::size_t i=0;i<chain.refinement_count;++i) {
        const auto part=refinement.at(chain.refinement_begin+i);
        memory.inputs.push_back(geometry.Block(0,input_begin,part));
        input_begin=sam::local::CheckedAdd({input_begin,part});
      }
      for (std::size_t i = 1; i < chain.refinement_count; ++i) {
        const auto part = refinement.at(chain.refinement_begin + i);
        const auto shape = sam::planning::MergeShape(geometry.Bond(target_begin), prefix,
            part, geometry.Bond(target_begin + prefix + part), geometry.Bond(target_begin + prefix));
        AppendShape(&task, shape.m, shape.n, shape.k);
        std::vector<MpsBlockBound> earlier;
        if (i>1) earlier.push_back(geometry.Block(0,target_begin,prefix));
        memory.steps.push_back({std::move(earlier),
            {geometry.Block(0,target_begin,prefix+part)},0});
        prefix = sam::local::CheckedAdd({prefix, part});
      }
      if (chain.refinement_count > 1) {
        assignment.target_task_ids[index] = next_task++;
        merge.tasks.push_back(task);
        task_owners.emplace(task.id, Owner(target, index));
        tensor_bounds.emplace(task.id,std::move(memory));
      }
      const auto target_storage=Storage(geometry, target_begin, target.at(index), Owner(target, index));
      assignment.target_storage_ids.push_back(target_storage);
      if(request.native_resident_memory.version==2&&chain.refinement_count>1)
        tensor_bounds.at(task.id).steps.back().outputs.front().id=target_storage;
      if(chain.refinement_count>1) {
        const auto last=refinement.at(chain.refinement_begin+chain.refinement_count-1);
        stored_physical_splits[target_storage].push_back({PowerOfTwo(target.at(index)-last),PowerOfTwo(last)});
      }
      if(align_resident_output && request.resident.version && chain.refinement_count==2) {
        // Physical bit zero is in the left factor. Aligned slabs become whole
        // GEMM column intervals without changing any physical owner. All site
        // extents are powers of two, so max is their least common multiple
        // when several incoming transitions share this storage identity.
        auto binding=std::find_if(request.resident.storage_bindings.begin(),request.resident.storage_bindings.end(),
            [&](const auto& value){return value.block_id==target_storage;});
        Require(binding!=request.resident.storage_bindings.end(),"target storage lost its resident binding");
        binding->physical_alignment=std::max(binding->physical_alignment,
            PowerOfTwo(refinement.at(chain.refinement_begin)));
      }
      target_begin = sam::local::CheckedAdd({target_begin, target.at(index)});
    }
    if (!split.tasks.empty()) {
      assignment.split_stage_id = split.id;
      request.stages.push_back(std::move(split));
    }
    if (!merge.tasks.empty()) {
      assignment.merge_stage_id = merge.id;
      request.stages.push_back(std::move(merge));
    }
    AddTransitionLifetimes(geometry,source,target,logical,assignment);
    transitions.push_back(std::move(assignment));
  }
};

// Replace a multiple of full factors with named geometry/lifetime reserves.
// Runtime ledgers count resident objects themselves; these fields are static
// placement bounds and must never be reused as backend workspace allowance.
void ReserveTaskTensors(DerivedPlan* derived,const ResourcePlan& preliminary) {
  std::map<U64,const PlannedTask*> groups;
  for(const auto& stage:preliminary.stages)
    for(const auto& task:stage.tasks) groups.emplace(task.id,&task);
  for(auto& stage:derived->request.stages) for(auto& matrix:stage.tasks) {
    const auto& task=*groups.at(matrix.id);
    const auto found = derived->tensor_bounds.find(matrix.id);
    const auto lifetime = detail::EvaluateTaskTensorLifetime(matrix,
        found == derived->tensor_bounds.end() ? TaskTensorBounds{} : found->second, task);
    matrix.workspace_guard_bytes = sam::local::CheckedAdd(
        {matrix.workspace_guard_bytes, lifetime.balancing_workspace});
    if (found != derived->tensor_bounds.end()) matrix.resident_guard_bytes = lifetime.resident;
  }
  for(const auto& transition:derived->transitions) {
    if(!transition.merge_stage_id)continue;
    std::map<U64,U64> inherited;
    for(const auto id:transition.source_task_ids) {
      if(!id)continue;  // Borrowed unsplit blocks are in the original MPS reserve.
      const auto& task=*groups.at(id);
      const auto& memory=derived->tensor_bounds.at(id);
      const U64 active=detail::SplitFactorOwners(memory,task);
      for(const auto& tensor:memory.final_fragments) {
        const U64 tile=detail::LifetimeDivideUp(tensor.physical,active);
        for(U64 slot=0;slot<active;++slot) {
          const U64 begin=Multiply(slot,tile);
          if(begin>=tensor.physical)break;
          const U64 bytes=sam::local::CheckedMultiply(
              {tensor.left,tensor.right,std::min(tile,tensor.physical-begin),16});
          auto& total=inherited[task.ranks.at(slot)];
          total=sam::local::CheckedAdd({total,bytes});
        }
      }
    }
    auto& stage=*std::find_if(derived->request.stages.begin(),derived->request.stages.end(),
        [&](const TaskStage& value){return value.id==transition.merge_stage_id;});
    for(const auto& value:inherited)stage.inherited_resident.push_back({value.first,value.second});
  }
}

}  // namespace

PlannedSamJob BuildJobResourcePlan(
    const nlohmann::ordered_json& job_document,
    const std::filesystem::path& job_file,
    ResourcePlanRequest deployment, bool diagnostic_retention,
    const std::vector<distributed::LogicalBlockRecord>& resume_blocks, bool align_resident_output, bool balanced_resident_output,
    std::uint64_t native_memory_version, std::uint64_t packed_frame_elements) {
  Require(deployment.stages.empty() && deployment.old_blocks.empty() &&
              deployment.candidate_blocks.empty() && deployment.resident.owner_ids.empty() &&
              deployment.resident.task_bindings.empty() && deployment.resident.storage_bindings.empty() &&
              deployment.resident.stage_retentions.empty(),
          "job deployment must contain profile tables, not preassigned tasks");
  const auto original_deployment = deployment;
  auto normalized = job_document;
  auto& execution = normalized.at("execution");
  Require(!execution.contains("expected_mpi_ranks"),
          "sam_lingsheng derives ranks; remove execution.expected_mpi_ranks");
  // The existing parser requires the launcher field. It is replaced by the
  // final allocation after topology/retention have been validated.
  execution["expected_mpi_ranks"] = 4;
  auto job = sam::app::ParseSamJobRequest(normalized, job_file);
  deployment.budget.performance_profile_enabled =
      deployment.budget.performance_profile_enabled || job.stage6.performance_profile_enabled;
  const auto job_capacity = job.stage6.performance_profile_interval_capacity.value_or(0);
  auto& deployment_capacity = deployment.budget.performance_profile_interval_capacity;
  Require(!job_capacity || !deployment_capacity || job_capacity == deployment_capacity,
          "job and deployment profile interval capacities conflict");
  if (job_capacity || deployment_capacity) {
    Require(deployment.budget.performance_profile_enabled,
            "profile interval capacity requires enabled profiling");
    deployment_capacity = benchmark::ValidateProfileIntervalCapacity(
        job_capacity ? job_capacity : deployment_capacity);
    normalized["execution"]["performance_profile"] =
        {{"enabled", true}, {"interval_capacity", deployment_capacity}};
    job = sam::app::ParseSamJobRequest(normalized, job_file);
  }
  auto original_input = job.canonical_document;
  original_input["execution"].erase("expected_mpi_ranks");
  if (job.stage6.memory_bytes_per_rank) {
    deployment.budget.rank_memory_bytes = std::min(
        deployment.budget.rank_memory_bytes,
        static_cast<U64>(*job.stage6.memory_bytes_per_rank));
  }
  if (job.stage6.scheduler_allocation_limit_bytes) {
    deployment.budget.node_memory_bytes = std::min(
        deployment.budget.node_memory_bytes,
        static_cast<U64>(*job.stage6.scheduler_allocation_limit_bytes));
  }
  const auto& retention = job.stage6.retention;
  Require(diagnostic_retention || retention.kind == "tolerance-with-cap" || retention.kind == "bond-dimension",
          "production deployment requires truncation_tolerance and maximum_bond_dimension");
  const U64 chi = retention.maximum_bond_dimension.value_or(0);
  // chi is a user cap, not an assumed attained bond. Geometry clamps each
  // individual cut to its physical Schmidt capacity, including exact runs
  // whose requested cap equals or exceeds the global physical maximum.
  if (!diagnostic_retention || retention.maximum_bond_dimension.has_value()) {
    Require(chi > 0,"chi_max must be a positive integer");
  }

  const auto topology = sam::planning::ReadCircuitTopology(job);
  sam::planning::ValidateCircuitOperationModel(job);
  const Geometry geometry(job.circuit.num_sites, chi, topology, resume_blocks);
  DerivedPlan derived;
  derived.incremental_qr=job.stage6.regroup_mode=="serial_incremental_qr";
  Require(deployment.resident_tensor_route=="legacy-frame-v1"||derived.incremental_qr,
      "admitted tensor route requires serial incremental regrouping");
  Require(deployment.center_contract_route=="natural-v1"||derived.incremental_qr,
      "center panels require serial incremental regrouping");
  Require(deployment.center_lq_route=="native-lq-v1"||derived.incremental_qr,
      "center adjoint QR requires serial incremental regrouping");
  if(derived.incremental_qr){
    Require(resume_blocks.empty(),"distributed incremental QR currently starts from a product state");
    Require(job.stage6.retention.kind=="bond-dimension",
            "distributed incremental QR requires bond-dimension retention");
    // Threads and the numerical backend come from the qualified resource plan.
  }
  Require(!deployment.resident.shared_world || derived.incremental_qr,
          "shared-world circuit planning requires serial incremental regrouping");
  derived.align_resident_output=align_resident_output;
  derived.request = std::move(deployment);
  derived.request.resident.balanced_outputs=derived.request.resident.version && balanced_resident_output;
  derived.request.retained_chi_max = chi;
  Require(native_memory_version==1||native_memory_version==2,"unsupported requested native memory version");
  derived.request.native_resident_memory = {derived.request.resident.version?native_memory_version:1U,4096};
  if(derived.request.native_resident_memory.version==2)
    derived.request.native_resident_memory.packed_frame_elements=packed_frame_elements;
  derived.resumed=!resume_blocks.empty();
  if(derived.resumed) {
    for(const auto& block:resume_blocks) {
      derived.initial_widths.push_back(block.physical_site_ids.size());
      derived.initial_tensors.push_back({block.block_id,block.extents[0],block.extents[1],block.extents[2]});
    }
  } else for(const auto& block:job.partition_document.at("blocks")) {
    const auto width=block.at("physical_site_ids").size();
    derived.initial_widths.push_back(width);
    derived.initial_tensors.push_back({0,1,PowerOfTwo(width),1});
  }
  if (derived.request.resident.version) {
    const auto mappings = BuildStableOwnerAssignments(topology.partitions);
    std::size_t owners = 0;
    for (const auto& entry : mappings) {
      auto assigned=entry.owners;
      if (derived.request.resident.shared_world) std::fill(assigned.begin(),assigned.end(),1);
      derived.partition_owners.emplace(entry.widths, std::move(assigned));
      owners = derived.request.resident.shared_world ? 1 : std::max(owners, entry.owners.size());
    }
    for (std::size_t i = 0; i < owners; ++i) derived.request.resident.owner_ids.push_back(i + 1);
  }


  // Within-block gates do not factor a balanced cut of their block. Keep only
  // the existing minimum R4 launch/backend floor; dynamic layouts resolve cross
  // boundaries by regrouping, whose real paired shapes are listed below.
  MatrixTask circuit_bound{derived.next_task++, MatrixOperation::kSvd, 4, 4, 0, 0};
  for (const auto& widths : topology.partitions) {
    std::size_t begin = 0;
    for (std::size_t index = 0; index < widths.size(); ++index) {
      const auto width = widths[index];
      derived.Storage(geometry, begin, width, derived.Owner(widths, index));
      begin = sam::local::CheckedAdd({begin, width});
    }
    Require(begin == job.circuit.num_sites, "partition does not cover circuit");
    derived.AddPartitionLifetimes(geometry,widths);
  }
  derived.request.stages.push_back({derived.next_stage++, {circuit_bound}});
  derived.task_owners.emplace(circuit_bound.id, derived.request.resident.version ? 1 : 0);
  for (const auto& transition : topology.transitions) {
    derived.AddTransition(geometry, transition.first, transition.second);
  }
  derived.FreezeStoredLayouts();

  // Old, refinement and candidate Schmidt spectra coexist and are replicated
  // on every rank, including storage-only nodes. Reserve their interval union.
  std::size_t replicated_spectra = 0;
  if(derived.request.native_resident_memory.version==2) {
    for(const auto& phase:derived.request.native_resident_memory.phases) {
      std::size_t bytes=0;std::set<U64> leases;
      for(const auto& tensor:phase.tensors)if(leases.insert(tensor.lease_id).second)
        bytes=sam::local::CheckedAdd({bytes,sam::local::CheckedMultiply({sizeof(double),tensor.tensor.right})});
      replicated_spectra=std::max(replicated_spectra,bytes);
    }
  } else for (const auto& block : derived.request.old_blocks) {
    replicated_spectra = sam::local::CheckedAdd(
        {replicated_spectra,
         sam::local::CheckedMultiply({2, sizeof(double), block.right})});
  }
  derived.request.budget.runtime_guard_bytes = sam::local::CheckedAdd(
      {derived.request.budget.runtime_guard_bytes, replicated_spectra});
  ResourcePlan resources;
  if (derived.request.resident.version) {
    for (const auto& stage : derived.request.stages) for (const auto& task : stage.tasks) {
      const auto memory = derived.tensor_bounds.find(task.id);
      derived.request.resident.task_bindings.push_back({task.id, derived.task_owners.at(task.id),
          memory == derived.tensor_bounds.end() ? TaskTensorBounds{} : memory->second});
    }
    for (const auto& transition : derived.transitions) if (transition.merge_stage_id) {
      ResidentStageRetention retained{transition.merge_stage_id, {}};
      for (const auto id : transition.source_task_ids) if (id) retained.producer_task_ids.push_back(id);
      if (!retained.producer_task_ids.empty()) derived.request.resident.stage_retentions.push_back(std::move(retained));
    }
    // Establish only the small world preparation floor here. A preliminary
    // complete MPS allocation must not fail before the resident growth search.
    derived.request.world_temporary_bytes_per_rank = std::max(
        derived.request.world_temporary_bytes_per_rank,
        detail::WorldBackendTemporaryFloor(derived.request.budget));
    resources = BuildResourcePlan(derived.request);
  } else {
  const auto preliminary = BuildResourcePlan(derived.request);
  // World backend preparation also involves storage-only ranks. Its temporary
  // floor is exclusive of subgroup phases and must not become a resident guard.
  const auto& world_task = preliminary.stages.front().tasks.front();
  derived.request.world_temporary_bytes_per_rank = world_task.temporary_bytes_per_rank;
  ReserveTaskTensors(&derived,preliminary);
  const auto refined = BuildResourcePlan(derived.request);
  derived.request.world_temporary_bytes_per_rank =
      refined.stages.front().tasks.front().temporary_bytes_per_rank;
  resources = BuildResourcePlan(derived.request);
  }
  execution["expected_mpi_ranks"] = resources.world_ranks;
  execution["memory_bytes_per_rank"] = resources.rank_memory_ceiling;
  job = sam::app::ParseSamJobRequest(normalized, job_file);
  std::vector<BlockStorageBinding> storage_bindings;
  if (derived.request.resident.version) {
    for (const auto& partition : derived.partition_owners) {
      std::size_t begin = 0;
      for (std::size_t i = 0; i < partition.first.size(); ++i) {
        const auto width = partition.first[i], end = begin + width;
        storage_bindings.push_back({{topology.order.begin() + begin, topology.order.begin() + end},
            derived.storage.at({begin, width, partition.second[i]}), partition.first});
        begin = end;
      }
    }
  } else {
    for (const auto& entry : derived.storage) {
      const auto begin = std::get<0>(entry.first);
      const auto end = begin + std::get<1>(entry.first);
      storage_bindings.push_back({
          {topology.order.begin() + begin, topology.order.begin() + end}, entry.second});
    }
  }
  return {std::move(job), std::move(resources), std::move(derived.transitions),
          diagnostic_retention, resume_blocks, std::move(original_input),
          std::move(storage_bindings), original_deployment};
}

}  // namespace sam::lingsheng
