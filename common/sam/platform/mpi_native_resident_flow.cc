#include "platform/mpi_native_resident_flow.h"
#include "benchmark/factor_stage_profile.h"
#include "benchmark/native_operation_profile.h"
#include "platform/scalapack_native_mps.h"
#include "platform/native_owner_waves.h"
#include "distributed/native_resident_flow.h"
#include "distributed/distributed_native_storage.h"
#include "distributed/distributed_native_state_transaction.h"
#include "distributed/distributed_product_state_bootstrap.h"
#include "distributed/distributed_layer_session.h"
#include "distributed/collective_transport.h"
#include "local/regrouping_plan.h"
#include "local/local_errors.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>

namespace sam::platform {
namespace {
using namespace native_runtime;
std::vector<S> Widths(const std::vector<DistributedPartitionBlockInput>& blocks){std::vector<S> v;for(const auto& b:blocks)v.push_back(b.physical_site_ids.size());return v;}
std::vector<DistributedPartitionBlockInput> PartitionBlocks(const MaterializedColumnPartition& p){std::vector<DistributedPartitionBlockInput> out;for(S i=0;i<p.ordered_blocks.size();++i)out.push_back({i,p.ordered_blocks[i]});return out;}
DistributedPartitionIdentityInput PartitionInput(const DistributedBlockMps& state){const auto& p=*state.partition_identity();return {p.partition_fingerprint(),p.partition_generation(),p.source_circuit_fingerprint(),p.ordered_blocks()};}
class Storage final:public DistributedNativeMpsStorage {
 public:
  std::vector<Block> values;
  std::vector<DistributedNativeBlockMetadata> metadata;
  std::shared_ptr<local::MemoryLedger> memory;
  U receipt=0;S bytes=0;
  std::optional<NativeRightCanonicalEvidence> gauge;
  std::optional<S> center;
  const std::vector<DistributedNativeBlockMetadata>& blocks()const noexcept override{return metadata;}
  U fingerprint()const noexcept override{return receipt;}
  S local_resident_bytes()const noexcept override{return bytes;}
  const std::shared_ptr<local::MemoryLedger>& ledger()const noexcept override{return memory;}
  const NativeRightCanonicalEvidence* right_canonical_evidence()const noexcept override{return gauge?&*gauge:nullptr;}
  bool ReadLocalCanonicalValue(S,S,sam::Complex*)const override;
  S local_value_count(S)const override;
  void ReadLocalCanonicalValues(S,S,S,DistributedNativeCanonicalValue*)const override;
  void Seal(U execution){receipt=execution;bytes=0;metadata.clear();std::set<const void*> charged;
    for(const auto& b:values){const auto& l=b.tensor.layout;const auto hash=LayoutHash(l);const auto& g=*b.group;
      std::vector<U> owners;for(auto owner:g.owners){U h=execution;Word(h,b.id);Word(h,hash);Word(h,owner);owners.push_back(h?h:1);}
      metadata.push_back({b.id,{l.extents.front(),local::CheckedPowerOfTwo(b.sites.size()),l.extents.back()},l.extents,l.row_axes,l.column_axes,g.grid,l.tile,g.owners,std::move(owners),hash,g.fingerprint});
      if(b.tensor.matrix.lease&&charged.insert(b.tensor.matrix.lease.get()).second)bytes=Add(bytes,b.tensor.matrix.lease->bytes());
      Word(receipt,b.id);Word(receipt,hash);Word(receipt,g.fingerprint);
    }
    if(center){Word(receipt,UINT64_C(0x43454e544552));Word(receipt,*center);}
    if(!receipt)receipt=1;
  }
};
S Storage::local_value_count(S ordinal)const{
  const auto& b=values.at(ordinal);if(!b.group->gemm)return 0;
  const auto l=b.group->gemm->LocalLayout(b.tensor.matrix.global_shape,b.tensor.matrix.tile);
  return Mul(l.local_rows,l.local_columns);
}
void Storage::ReadLocalCanonicalValues(S ordinal,S begin,S count,DistributedNativeCanonicalValue* output)const{
  const auto& b=values.at(ordinal);const S total=local_value_count(ordinal);
  Require(begin<=total&&count<=total-begin&&(!count||output),"native bounded read outside local payload");
  if(!count)return;
  const auto l=b.group->gemm->LocalLayout(b.tensor.matrix.global_shape,b.tensor.matrix.tile);
  for(S i=0;i<count;++i){const auto entry=ReadNative(b,l,begin+i);output[i]={S(entry.index),{entry.value.real,entry.value.imag}};}
}
bool Storage::ReadLocalCanonicalValue(S ordinal,S index,sam::Complex* output)const{
  Require(output,"native local read requires output");*output={};
  const auto& b=values.at(ordinal);const auto& layout=b.tensor.layout;
  const auto shape=NativeTensorMatrixShape(layout);Require(index<Mul(shape[0],shape[1]),"native canonical index outside tensor");
  if(!b.group->gemm)return false;
  std::array<S,64> coordinates{};
  for(S a=layout.extents.size();a-->0;){coordinates[a]=index%layout.extents[a];index/=layout.extents[a];}
  S row=0,column=0;for(auto a:layout.row_axes)row=row*layout.extents[a]+coordinates[a];
  for(auto a:layout.column_axes)column=column*layout.extents[a]+coordinates[a];
  const auto local=b.group->gemm->LocalLayout(b.tensor.matrix.global_shape,layout.tile);
  if(row/layout.tile%b.group->grid[0]!=local.process_row||column/layout.tile%b.group->grid[1]!=local.process_column)return false;
  const S i=row/(layout.tile*b.group->grid[0])*layout.tile+row%layout.tile;
  const S j=column/(layout.tile*b.group->grid[1])*layout.tile+column%layout.tile;
  const auto z=b.tensor.matrix.data[j*b.tensor.matrix.leading_dimension+i];*output={z.real,z.imag};return true;
}
struct Gate {S block;std::vector<S> axes;std::vector<sam::Complex> matrix;};
Gate Describe(const DistributedPlannedTask& task,S bits){Gate g{};
  if(task.kind()==DistributedLayerTaskKind::kWithinBlockOneSite){const auto& t=std::get<local::AuthenticatedLocalOneSiteTask>(task.authenticated_task());g.block=t.block_id();g.axes={bits-t.endpoint().local_position()};g.matrix.assign(t.matrix().begin(),t.matrix().end());}
  else{Require(task.kind()==DistributedLayerTaskKind::kWithinBlockTwoSite,"native resident requires contained gates");const auto& t=std::get<local::AuthenticatedLocalTwoSiteTask>(task.authenticated_task());g.block=t.block_id();g.axes={bits-t.first_endpoint().local_position(),bits-t.second_endpoint().local_position()};g.matrix.assign(t.matrix().begin(),t.matrix().end());}return g;
}
} // namespace

class MpiNativeResidentFlow final:public distributed::NativeResidentFlowExecutor, private MpiNativeTensorRuntime {
 public:
  using MpiNativeTensorRuntime::Duplicate;
  MpiNativeResidentFlow(std::shared_ptr<local::MemoryLedger> ledger,NativeResidentFlowOptions options,std::shared_ptr<NativeContainedGroupPolicy> policy):MpiNativeTensorRuntime(std::move(ledger),{options.frame_elements,options.planned_peak_bytes,options.admitted_route_workspace_bytes},std::move(policy)),options_(std::move(options)){}
  void Execute(DistributedBlockMps*,const DistributedLayerPlan&,DistributedLayerSession*,CollectiveTransport&,U,benchmark::PerformanceProfileRecorder*)override;
  CollectiveReplicatedRegroupReceipt Regroup(DistributedBlockMps*,const MaterializedColumnPartition&,const CollectiveReplicatedRegroupOptions&,CollectiveTransport&,const std::shared_ptr<local::MemoryLedger>&,benchmark::PerformanceProfileRecorder*)override;
  DistributedFinalNormalizationResult RightNormalizeFinal(DistributedBlockMps*,CollectiveTransport&,const std::shared_ptr<local::MemoryLedger>&,U)override;
  DistributedBlockMps MaterializeCanonical(const DistributedBlockMps&,CollectiveTransport&,const std::shared_ptr<local::MemoryLedger>&,U)override;

 private:
  NativeResidentBlockPlacement Placement(const std::vector<DistributedPartitionBlockInput>&,S,const NativeTensorLayout&)const;
  std::vector<Block> ReadBlocks(const DistributedBlockMps&,CollectiveTransport&);
  NativeTensorLayout GateLayout(const Block&,const std::vector<S>&,const std::vector<DistributedPartitionBlockInput>&)const;
  NativeTensorLayout NextLayout(const Block&,S,const std::vector<DistributedPartitionBlockInput>&,bool preserve_gates=false)const;
  std::vector<std::vector<S>> GateWindow(const Block&,S,const std::vector<DistributedPartitionBlockInput>&)const;
  std::optional<NativeTensorLayout> WindowTerminal(const Block&,S,const std::vector<DistributedPartitionBlockInput>&)const;
  NativeTensorLayout MergeWindowLayout(const Block&,const Block&,const Block&,const NativeTensorLayout&,const std::vector<DistributedPartitionBlockInput>&)const;
  std::shared_ptr<Storage> Seal(std::vector<Block>,U,std::optional<S> center=std::nullopt);
  S Center(const DistributedBlockMps&)const;
  void MoveCenter(std::vector<Block>&,S&,S,S terminal_cut);
  CollectiveReplicatedRegroupReceipt RegroupIncremental(DistributedBlockMps*,const MaterializedColumnPartition&,const CollectiveReplicatedRegroupOptions&,CollectiveTransport&,const std::shared_ptr<local::MemoryLedger>&);
  NativeResidentFlowOptions options_;
  U imports_=0,exports_=0;
};

NativeResidentBlockPlacement MpiNativeResidentFlow::Placement(const std::vector<DistributedPartitionBlockInput>& partition,S id,const NativeTensorLayout& shape)const{
  const auto block=std::find_if(partition.begin(),partition.end(),[&](const auto& b){return b.block_id==id;});Require(block!=partition.end(),"native placement block absent");
  const auto widths=Widths(partition);
  for(const auto& p:options_.placements)if(p.physical_site_ids==block->physical_site_ids&&(p.partition_widths.empty()||p.partition_widths==widths)){
    Require(shape.extents.front()<=p.left_bound&&shape.extents.back()<=p.right_bound,"actual native bond exceeds frozen placement capacity");return p;
  }
  Require(options_.placements.empty(),"native flow has no frozen block placement");
  NativeResidentBlockPlacement p;p.partition_widths=widths;p.physical_site_ids=block->physical_site_ids;p.owners.resize(size_);std::iota(p.owners.begin(),p.owners.end(),0);p.grid={1,size_};p.tile=2;p.left_bound=shape.extents.front();p.right_bound=shape.extents.back();return p;
}
NativeTensorLayout MpiNativeResidentFlow::GateLayout(const Block& b,const std::vector<S>& axes,const std::vector<DistributedPartitionBlockInput>& partition)const{
  const auto p=Placement(partition,b.id,b.tensor.layout);NativeTensorLayout bound=b.tensor.layout;bound.row_axes.clear();bound.column_axes.clear();bound.extents.front()=p.left_bound;bound.extents.back()=p.right_bound;
  auto planned=PlanScalapackNativeGateLayout(bound,axes,p.tile,INT_MAX,p.grid);planned.extents=b.tensor.layout.extents;NativeTensorMatrixShape(planned);return planned;
}
std::vector<std::vector<S>> MpiNativeResidentFlow::GateWindow(const Block& b,S first,const std::vector<DistributedPartitionBlockInput>& partition)const{
  const auto widths=Widths(partition);std::vector<std::vector<S>> result;
  const auto axis=[&](S site)->std::optional<S>{const auto it=std::find(b.sites.begin(),b.sites.end(),site);if(it==b.sites.end())return std::nullopt;return b.sites.size()-S(it-b.sites.begin());};
  for(S layer=first;layer<options_.circuit.layers.size();++layer){
    if(options_.schedule&&options_.schedule->layers.at(layer).transition_before_layer){const auto& target=options_.schedule->candidates.at(options_.schedule->layers[layer].candidate_index);if(Widths(PartitionBlocks(target))!=widths)break;}
    for(const auto& gate:options_.circuit.layers[layer].fused_two_site_gates){const auto a=axis(gate.sites.first),c=axis(gate.sites.second);if(a&&c)result.push_back({*a,*c});}
    for(const auto& gate:options_.circuit.layers[layer].unfused_one_site_gates)if(const auto a=axis(gate.site))result.push_back({*a});
  }return result;
}
std::optional<NativeTensorLayout> MpiNativeResidentFlow::WindowTerminal(const Block& block,S first,const std::vector<DistributedPartitionBlockInput>& partition)const{
  if(!options_.schedule)return std::nullopt;
  const auto widths=Widths(partition);
  for(S layer=first;layer<options_.circuit.layers.size();++layer){const auto& choice=options_.schedule->layers.at(layer);const auto target_widths=Widths(PartitionBlocks(options_.schedule->candidates.at(choice.candidate_index)));
    if(choice.transition_before_layer&&target_widths!=widths){const auto source=std::find_if(partition.begin(),partition.end(),[&](const auto& p){return p.block_id==block.id;});Require(source!=partition.end(),"terminal split source block missing");
      const auto topology=local::BuildRegroupingPlan(widths,target_widths);if(topology.source_splits().at(source-partition.begin()).refinement_segments.size()>1)return NextLayout(block,layer,partition,true);return std::nullopt;}
  }return std::nullopt;
}
NativeTensorLayout MpiNativeResidentFlow::MergeWindowLayout(const Block& target,const Block& left,const Block& right,const NativeTensorLayout& admitted,const std::vector<DistributedPartitionBlockInput>& partition)const{
  return PlanMpsMergeWindow(left.tensor.layout,right.tensor.layout,admitted,
      GateWindow(target,current_layer_,partition),WindowTerminal(target,current_layer_,partition),
      target.group->grid,options_.packed_frame_elements,options_.frame_elements);
}
NativeTensorLayout MpiNativeResidentFlow::NextLayout(const Block& b,S first,const std::vector<DistributedPartitionBlockInput>& partition,bool preserve_gates)const{
  const auto widths=Widths(partition);const auto source=std::find_if(partition.begin(),partition.end(),[&](const auto& x){return x.block_id==b.id;});Require(source!=partition.end(),"native lookahead block missing");const S source_index=source-partition.begin();
  const auto frozen=[&](NativeTensorLayout result){const auto p=Placement(partition,b.id,result);auto maximum=result;maximum.extents.front()=p.left_bound;maximum.extents.back()=p.right_bound;NativeTensorMatrixShape(maximum);NativeTensorMatrixShape(result);return result;};
  for(S layer=first;layer<options_.circuit.layers.size();++layer){
    if(options_.schedule&&options_.schedule->layers.at(layer).transition_before_layer){const auto& target=options_.schedule->candidates.at(options_.schedule->layers[layer].candidate_index);const auto target_blocks=PartitionBlocks(target);const auto target_widths=Widths(target_blocks);
      if(target_widths!=widths){const auto topology=local::BuildRegroupingPlan(widths,target_widths);const auto& split=topology.source_splits().at(source_index);if(split.refinement_segments.size()>1)return frozen(PlanScalapackNativeMpsSplitLayout(b.tensor.layout,split.refinement_segments.front(),b.group->tile));
        S fragment=0;for(S i=0;i<source_index;++i)fragment+=topology.source_splits()[i].refinement_segments.size();
        for(const auto& merge:topology.target_merges())if(fragment>=merge.refinement_begin&&fragment<merge.refinement_begin+merge.refinement_count&&merge.refinement_count>1){auto l=b.tensor.layout;l.row_axes.clear();l.column_axes.clear();if(fragment==merge.refinement_begin){for(S a=0;a+1<l.extents.size();++a)l.row_axes.push_back(a);l.column_axes={l.extents.size()-1};}else{l.row_axes={0};for(S a=1;a<l.extents.size();++a)l.column_axes.push_back(a);}return frozen(std::move(l));}
        return frozen(b.tensor.layout);
      }
    }
    const auto axis=[&](S site)->std::optional<S>{const auto it=std::find(b.sites.begin(),b.sites.end(),site);if(it==b.sites.end())return std::nullopt;return b.sites.size()-S(it-b.sites.begin());};
    for(const auto& gate:options_.circuit.layers[layer].fused_two_site_gates){const auto a=axis(gate.sites.first),c=axis(gate.sites.second);if(a&&c)return preserve_gates?frozen(b.tensor.layout):GateLayout(b,{*a,*c},partition);}
    for(const auto& gate:options_.circuit.layers[layer].unfused_one_site_gates)if(const auto a=axis(gate.site))return preserve_gates?frozen(b.tensor.layout):GateLayout(b,{*a},partition);
  }
  return frozen(b.tensor.layout);
}
std::vector<Block> MpiNativeResidentFlow::ReadBlocks(const DistributedBlockMps& state,CollectiveTransport& transport){
  std::vector<Block> result;
  if(state.native_storage()){Phase(world_,[&]{const auto storage=std::dynamic_pointer_cast<const Storage>(state.native_storage());Require(storage&&storage->ledger()==ledger_,"native flow storage implementation/ledger differs");result=storage->values;for(auto& block:result)block.private_storage=false;});return result;}
  const auto& partition=state.partition_identity()->ordered_blocks();
  Phase(world_,[&]{result.reserve(partition.size());});
  for(const auto& part:partition){Block source;NativeResidentBlockPlacement p;std::vector<const LocalTensorShard*> shards;std::vector<S> ends;S count=0;
    Phase(world_,[&]{source.id=part.block_id;source.sites=part.physical_site_ids;const auto manifest=std::find_if(state.manifest().begin(),state.manifest().end(),[&](const auto& x){return x.block_id()==source.id;});Require(manifest!=state.manifest().end(),"native bootstrap manifest block missing");const auto& shape=manifest->global_shape().extents();source.tensor.layout.extents={shape.front()};source.tensor.layout.extents.insert(source.tensor.layout.extents.end(),source.sites.size(),2);source.tensor.layout.extents.push_back(shape.back());p=Placement(partition,source.id,source.tensor.layout);source.tensor.layout.tile=p.tile;source.tensor.layout.row_axes={0};for(S a=1;a<source.tensor.layout.extents.size();++a)source.tensor.layout.column_axes.push_back(a);for(const auto& shard:state.local_shards())if(shard.logical().block_id()==source.id){shards.push_back(&shard);count=Add(count,shard.payload().size());ends.push_back(count);}});
    source.group=GetGroup(p,transport);NativeTensorLayout layout;Phase(world_,[&]{source.tensor.layout=GateLayout(source,{1},partition);layout=NextLayout(source,current_layer_,partition);const auto gates=GateWindow(source,current_layer_,partition);const auto terminal=WindowTerminal(source,current_layer_,partition);if(!gates.empty())layout=PlanWindow(layout,gates,nullptr,nullptr,terminal?&*terminal:nullptr,source.group->grid,options_.packed_frame_elements,options_.frame_elements).layout;});auto b=Allocate(source,source.group,layout);std::optional<Destination> destination;Phase(world_,[&]{destination.emplace(*b.group,layout);});
    NativeTensorStatistics stats;benchmark::NativeOperationScope operation(Operation("bootstrap_import",b,imports_,layout),&stats);
    route_bytes_+=Route(world_,ledger_,count,options_.frame_elements,[&](S at){const S i=std::upper_bound(ends.begin(),ends.end(),at)-ends.begin(),offset=at-(i?ends[i-1]:0);const auto& x=*shards[i];const auto& range=x.logical().logical_range();S q=offset;std::array<S,3> c{};for(S a=3;a-->0;){c[a]=range.begin()[a]+q%range.extent()[a];q/=range.extent()[a];}const auto& shape=x.logical().global_shape().extents();const auto z=x.payload()[offset];return Entry{(c[0]*shape[1]+c[1])*shape[2]+c[2],{z.real(),z.imag()}};},[&](S at){return (*destination)(at);},[&](S at,N z){Require(b.group->gemm&&at<b.tensor.matrix.storage_elements,"native import offset exceeds destination");b.tensor.matrix.data[at]=z;},&stats);
    ++imports_;Phase(world_,[&]{result.push_back(std::move(b));});
  }
  return result;
}
std::shared_ptr<Storage> MpiNativeResidentFlow::Seal(std::vector<Block> values,U receipt,std::optional<S> center){std::shared_ptr<Storage> result;Phase(world_,[&]{result=std::make_shared<Storage>();result->memory=ledger_;result->values=std::move(values);result->center=center;result->Seal(receipt);});Agree(world_,result->fingerprint());return result;}
void MpiNativeResidentFlow::Execute(DistributedBlockMps* state,const DistributedLayerPlan& plan,DistributedLayerSession* session,CollectiveTransport& transport,U event,benchmark::PerformanceProfileRecorder*){
  const double start=MPI_Wtime();const U before_imports=imports_,before_route=route_bytes_;U calls=0;current_layer_=plan.layer_ordinal();
  Phase(world_,[&]{Require(state&&session&&state->memory_ledger()==ledger_&&state->world_size()==size_&&state->logical_rank()==rank_&&plan.source_generation()==state->state_generation(),"native resident layer binding invalid");});
  if(!plan.task_count())return;
  auto blocks=ReadBlocks(*state,transport);const auto& partition=state->partition_identity()->ordered_blocks();
  std::vector<std::array<NativePackedGateContext,2>> packed_contexts;
  Phase(world_,[&]{if(options_.packed_frame_elements)packed_contexts.resize(blocks.size());});
  if(options_.packed_frame_elements)for(S i=0;i<blocks.size();++i)for(S d=2;d<=4;d+=2){
    NativeResidentBlockPlacement placement;
    Phase(world_,[&]{placement.owners=blocks[i].group->owners;placement.grid={1,placement.owners.size()};
      placement.tile=d;placement.threads=blocks[i].group->threads;placement.nodes=blocks[i].group->nodes;});
    const auto group=GetGroup(placement,transport);
    Phase(world_,[&]{auto& context=packed_contexts[i][d/2-1];context.session=group->gemm?&*group->gemm:nullptr;
      context.frame_elements=options_.packed_frame_elements;context.threads=std::max<S>(1,group->threads);
      context.stream_next_output=true;
      if(group->policy)context.activate=[group]{return std::shared_ptr<void>(group->policy->Activate());};});
  }
  struct Work { S ordinal;NativeTensorLayout next;benchmark::NativeOperationMetadata metadata; };
  struct Chain { S block;std::vector<Work> work; };
  std::vector<Gate> gates;std::vector<U> receipts;std::vector<Chain> chains;
  std::vector<std::vector<S>> owner_waves;U execution=plan.fingerprint();
  // Freeze all gate descriptors, layouts and profiler metadata before owners
  // enter independent numerical chains. A gate never crosses an MPS block.
  Phase(world_,[&]{
    gates.reserve(plan.task_count());receipts.reserve(plan.waves().size());
    for(S i=0;i<plan.task_count();++i){const auto& task=plan.TaskInCanonicalOrder(i);Require(task.touched_block_indices().size()==1,"native resident cross-block gate escaped regroup");gates.push_back(Describe(task,blocks.at(task.touched_block_indices().front()).sites.size()));}
    std::map<S,S> chain_for_block;
    for(const auto& wave:plan.waves())for(auto ordinal:wave.task_ordinals()){
      const auto& gate=gates.at(ordinal);const auto found=std::find_if(blocks.begin(),blocks.end(),[&](const auto& b){return b.id==gate.block;});Require(found!=blocks.end(),"native gate block missing");
      const auto inserted=chain_for_block.emplace(gate.block,chains.size());
      if(inserted.second)chains.push_back({S(found-blocks.begin()),{}});
      chains.at(inserted.first->second).work.push_back({ordinal,found->tensor.layout,{}});
    }
    std::vector<std::vector<S>> owners;owners.reserve(chains.size());
    for(auto& chain:chains){const auto& block=blocks[chain.block];
      chain.work.back().next=NextLayout(block,current_layer_+1,partition,true);
      for(auto& task:chain.work)task.metadata=Operation("gate",block,task.ordinal,task.next);
      owners.push_back(block.group->owners);
    }
    owner_waves=PlanNativeOwnerWaves(owners);
  });
  BeginLayerNumerical(session);
  try{
    for(const auto& owner_wave:owner_waves){
      // Each work item is an entire block chain, not an original gate wave.
      // Identical memberships follow the same chain order; disjoint groups
      // progress independently. Partial overlaps reconcile at this boundary.
      Phase(world_,[&]{for(auto index:owner_wave){const auto& chain=chains[index];auto& b=blocks[chain.block];if(!b.group->gemm)continue;
        std::unique_ptr<NativeContainedGroupActivation> authority;
        Phase(b.group->comm,[&]{if(b.group->policy)authority=b.group->policy->Activate();});
        for(const auto& task:chain.work){const auto& gate=gates[task.ordinal];NativeTensorStatistics stats;
          benchmark::NativeOperationScope operation(task.metadata,&stats);
          const auto* packed=packed_contexts.empty()?nullptr:&packed_contexts[chain.block][gate.axes.size()-1];
          // Kernel failures agree within the owner. The enclosing agreement
          // also covers post-kernel bookkeeping before any peer's next gate.
          Phase(b.group->comm,[&]{
            auto output=ApplyScalapackNativeTensorGate(*b.group->gemm,b.tensor,gate.axes,gate.matrix,task.next,b.group->comm,options_.frame_elements,&stats,packed);
            route_bytes_+=stats.remote_sent_values*sizeof(N);if(b.group->gemm->logical_rank()==0)calls+=stats.gemm_calls;b.tensor=std::move(output);
          });
        }
      }});
    }
    // Replicated metadata and original wave receipts become visible only
    // after every numerical chain succeeds; the layer commit stays atomic.
    Phase(world_,[&]{
      for(const auto& chain:chains){auto& b=blocks[chain.block];if(!b.group->gemm)b.tensor.layout=chain.work.back().next;}
      for(const auto& wave:plan.waves()){Word(execution,wave.fingerprint());receipts.push_back(execution?execution:1);}
    });
    Agree(world_,execution);
    auto storage=Seal(std::move(blocks),execution,options_.incremental_qr?std::optional<S>(Center(*state)):std::nullopt);std::optional<DistributedNativeStateTransaction> transaction;
    Phase(world_,[&]{transaction.emplace(BuildDistributedNativeStateTransaction(*state,NativeStateTransition::kLayer,PartitionInput(*state),storage,std::nullopt,execution,ledger_));});
    CommitLayerCandidate(state,plan,session,std::move(*transaction),std::move(receipts),transport,event);
  }catch(...){FailLayer(session);throw;}
  std::array<U,3> counts{calls,route_bytes_-before_route,imports_-before_imports},totals{};
  Mpi(MPI_Allreduce(counts.data(),totals.data(),3,MPI_UINT64_T,MPI_SUM,world_));double seconds=MPI_Wtime()-start;Mpi(MPI_Allreduce(MPI_IN_PLACE,&seconds,1,MPI_DOUBLE,MPI_MAX,world_));
  if(!rank_)std::fprintf(stdout,"[native-resident-layer] layer=%zu gemm_calls=%llu import_blocks=%llu export_blocks=0 route_numeric_bytes=%llu seconds=%.6f\n",current_layer_+1,static_cast<unsigned long long>(totals[0]),static_cast<unsigned long long>(totals[2]/size_),static_cast<unsigned long long>(totals[1]),seconds);
}
CollectiveReplicatedRegroupReceipt MpiNativeResidentFlow::Regroup(DistributedBlockMps* state,const MaterializedColumnPartition& target,const CollectiveReplicatedRegroupOptions& options,CollectiveTransport& transport,const std::shared_ptr<local::MemoryLedger>& ledger,benchmark::PerformanceProfileRecorder*){

  if(options_.incremental_qr)return RegroupIncremental(state,target,options,transport,ledger);
  const auto started=MPI_Wtime();const U route_before=route_bytes_;current_layer_=options.layer_ordinal;
  Phase(world_,[&]{Require(state&&ledger==ledger_&&options.transfer_tile_elements&&options.chi_max.value_or(1)>0,"native regroup binding invalid");});
  DistributedPartitionIdentityInput source_partition;std::vector<DistributedPartitionBlockInput> target_blocks;std::optional<local::RegroupingPlan> topology_storage;
  Phase(world_,[&]{source_partition=PartitionInput(*state);target_blocks=PartitionBlocks(target);topology_storage.emplace(local::BuildRegroupingPlan(Widths(source_partition.ordered_blocks),Widths(target_blocks)));});
  const auto& topology=*topology_storage;
  auto original=ReadBlocks(*state,transport);
  const auto source_widths=Widths(source_partition.ordered_blocks),target_widths=Widths(target_blocks);
  std::vector<Block> fragments;std::vector<std::optional<LeasedBuffer<double>>> boundaries;
  std::vector<RegroupSvdEvidence> evidence;std::vector<std::optional<RegroupSvdEvidence>> cut_evidence;
  std::vector<S> offsets,cut_offsets;std::vector<NativeCoreSvdLayout> core_layouts;
  U execution=state->state_generation();Word(execution,source_partition.partition_fingerprint);Word(execution,options.layer_ordinal);
  Phase(world_,[&]{
    fragments.resize(topology.refinement_partition().size());boundaries.resize(fragments.size()-1);
    offsets.resize(original.size());cut_offsets.resize(original.size());core_layouts.resize(original.size());
    S offset=0,cuts=0;for(S i=0;i<original.size();++i){offsets[i]=offset;cut_offsets[i]=cuts;
      const auto count=topology.source_splits()[i].refinement_segments.size();offset+=count;cuts+=count-1;
      if(i+1<original.size()){const auto& old=state->bonds()[i].singular_values();boundaries[offset-1].emplace(ledger_,old.size());std::copy(old.begin(),old.end(),boundaries[offset-1]->begin());}
      for(const auto& p:options_.split_placements)if(p.source_partition==source_widths&&p.target_partition==target_widths&&p.source_block_index==i)core_layouts[i]=p.core;
      Require(count==1||options_.split_placements.empty()||core_layouts[i].ranks,"native split has no frozen core placement");
    }cut_evidence.resize(cuts);evidence.reserve(cuts);
  });
  // Prepare every production authority before any independent owner enters
  // numerical work. The solver itself constructs the matching mapped subgroup (or legacy prefix).
  for(S i=0;i<original.size();++i)if(core_layouts[i].ranks){
    NativeResidentBlockPlacement core;Phase(world_,[&]{const auto& hint=core_layouts[i];
      Require(hint.ranks<=original[i].group->owners.size(),"native core group exceeds source owners");
      if(hint.parent_ranks.empty())core.owners.assign(original[i].group->owners.begin(),original[i].group->owners.begin()+hint.ranks);
      else {
        Require(hint.parent_ranks.size()==hint.ranks,"native core owner map size differs");
        for(const auto rank:hint.parent_ranks)core.owners.push_back(original[i].group->owners.at(rank));
      }
      core.grid=hint.grid;core.tile=hint.tile;
      for(const auto& p:options_.split_placements)if(p.source_partition==source_widths&&p.target_partition==target_widths&&p.source_block_index==i){core.threads=p.core_threads;core.nodes=p.core_nodes;}
    });const auto core_group=GetGroup(core,transport);
    Phase(world_,[&]{if(core_group->policy)core_layouts[i].activate=[core_group]()->std::shared_ptr<void>{return std::shared_ptr<NativeContainedGroupActivation>(core_group->policy->Activate());};});
  }
  struct SplitChain {Block current;S segment=0;};std::vector<SplitChain> chains;
  Phase(world_,[&]{chains.resize(original.size());for(S i=0;i<original.size();++i){chains[i].current=original[i];if(topology.source_splits()[i].refinement_segments.size()==1)fragments[offsets[i]]=original[i];}});
  for(S round=0;;++round){
    std::vector<S> active;std::vector<std::vector<S>> owners,waves;
    Phase(world_,[&]{for(S i=0;i<chains.size();++i)if(round+1<topology.source_splits()[i].refinement_segments.size()){active.push_back(i);owners.push_back(chains[i].current.group->owners);}waves=PlanNativeOwnerWaves(owners);});
    if(active.empty())break;
    for(const auto& wave:waves){
      std::vector<std::optional<NativeMpsSplitResult>> results;
      Phase(world_,[&]{results.resize(wave.size());});
      Phase(world_,[&]{for(S w=0;w<wave.size();++w){const S i=active[wave[w]],cut=topology.source_splits()[i].refinement_segments[round];auto& current=chains[i].current;auto& group=*current.group;if(!group.gemm)continue;
        auto authority=group.policy?group.policy->Activate():nullptr;NativeTensorStatistics stats;
        NativeTensorLayout layout;benchmark::NativeOperationMetadata metadata;bool copy=false;
        Phase(group.comm,[&]{layout=PlanScalapackNativeMpsSplitLayout(current.tensor.layout,cut,group.tile);
          copy=!current.private_storage&&SameLayout(current.tensor.layout,layout);
          metadata=Operation("split",current,cut_offsets[i]+round,layout);
          metadata.core_ranks=core_layouts[i].ranks?core_layouts[i].ranks:group.owners.size();metadata.core_grid=core_layouts[i].ranks?core_layouts[i].grid:group.grid;
          metadata.core_tile=core_layouts[i].ranks?core_layouts[i].tile:group.tile;
          metadata.core_nodes=group.nodes;metadata.core_threads=group.threads;
          for(const auto& p:options_.split_placements)if(p.source_partition==source_widths&&p.target_partition==target_widths&&p.source_block_index==i){metadata.core_nodes=p.core_nodes;metadata.core_threads=p.core_threads;}
        });
        benchmark::NativeOperationScope operation(metadata,&stats);
        {
          auto input=RedistributeScalapackNativeTensor(*group.gemm,current.tensor,*group.gemm,layout,group.comm,options_.frame_elements,&stats);
          if(copy){auto target=AllocateScalapackNativeTensor(*group.gemm,layout,group.comm);Phase(group.comm,[&]{const auto local=group.gemm->LocalLayout(input.matrix.global_shape,input.matrix.tile);for(S j=0;j<local.local_columns;++j)std::copy_n(input.matrix.data+j*input.matrix.leading_dimension,local.local_rows,target.matrix.data+j*target.matrix.leading_dimension);});input=std::move(target);}
          current.tensor=std::move(input);current.private_storage=true;
        }
        const auto previous=round?&boundaries[offsets[i]+round-1]->values():(i?&state->bonds()[i-1].singular_values():nullptr);
        results[w].emplace(SplitScalapackNativeMpsConsuming(*group.gemm,current.tensor,cut,previous,options.chi_max.value_or(S(INT_MAX)),options.truncation_tolerance,group.comm,options_.frame_elements,&stats,options_.workspace_limit_bytes,core_layouts[i].ranks?&core_layouts[i]:nullptr,options_.wide_svd_route,{},options.fixed_rank));
        operation.metadata().full_rank=results[w]->full_rank;operation.metadata().retained_rank=results[w]->retained_rank;
        // Optional O(number of splits) receipts. No extra numerical pass or
        // collective is introduced; retain every rank so analysis can take maxima.
        if(const char* trace=std::getenv("SAM_BENCH_SPLIT_TIMINGS");trace&&std::strcmp(trace,"1")==0)
          std::fprintf(stdout,"{\"schema\":\"sam.native-split-timing.v1\",\"rank\":%zu,\"layer\":%zu,\"ordinal\":%zu,\"core_shape\":[%zu,%zu],\"core_ranks\":%zu,\"qr_seconds\":%.12g,\"svd_seconds\":%.12g,\"backtransform_seconds\":%.12g,\"core_route_seconds\":%.12g,\"tensor_route_seconds\":%.12g}\n",
              rank_,current_layer_,cut_offsets[i]+round,stats.actual_core_m,stats.actual_core_n,stats.actual_core_ranks,
              stats.core_qr_lq_nanoseconds*1e-9,stats.core_svd_nanoseconds*1e-9,
              stats.core_backtransform_nanoseconds*1e-9,stats.core_route_nanoseconds*1e-9,stats.redistribution_seconds);
        route_bytes_+=stats.remote_sent_values*sizeof(N);
      }});
      // Publish compact Schmidt metadata only after owner computations finish.
      for(S w=0;w<wave.size();++w){const S i=active[wave[w]],cut=topology.source_splits()[i].refinement_segments[round],at=offsets[i]+round;auto& current=chains[i].current;auto& split=results[w];
        std::array<U,4> info{};double discarded=0;const int root=Int(current.group->owners.front());
        if(rank_==S(root)){info={split->full_rank,split->retained_rank,U(split->tolerance_satisfied),U(split->hit_rank_cap)};discarded=split->discarded_weight;}
        Mpi(MPI_Bcast(info.data(),4,MPI_UINT64_T,root,world_));Mpi(MPI_Bcast(&discarded,1,MPI_DOUBLE,root,world_));
        Block left,right;
        Phase(world_,[&]{if(split)Require(split->retained_rank==info[1]&&split->full_rank==info[0],"native SVD retention differs between owners");boundaries[at].emplace(ledger_,S(info[1]));if(rank_==S(root))std::copy(split->lambda.begin(),split->lambda.end(),boundaries[at]->begin());
          left.id=at;right.id=at+1;left.group=right.group=current.group;left.private_storage=right.private_storage=true;left.sites.assign(current.sites.begin(),current.sites.begin()+cut);right.sites.assign(current.sites.begin()+cut,current.sites.end());
          if(split){left.tensor=std::move(split->left);right.tensor=std::move(split->right);}else{
            auto layouts=PlanScalapackNativeMpsSplitFactorLayouts(current.tensor.layout,cut,S(info[1]),current.group->tile);
            left.tensor.layout=std::move(layouts[0]);right.tensor.layout=std::move(layouts[1]);
          }
        });
        Mpi(MPI_Bcast(boundaries[at]->data(),Int(boundaries[at]->size()),MPI_DOUBLE,root,world_));
        Phase(world_,[&]{const auto event=cut_offsets[i]+round;RegroupSvdEvidence record{event,S(info[0]),S(info[1]),discarded,bool(info[2]),bool(info[3]),0,0,0,0,false};U h=UINT64_C(14695981039346656037),weight=0;std::memcpy(&weight,&discarded,sizeof(weight));for(auto word:{U(event),info[0],info[1],weight,info[2],info[3],U(0)})Word(h,word);record.fingerprint=h?h:1;cut_evidence[event]=record;
          fragments[at]=std::move(left);current=std::move(right);if(round+2==topology.source_splits()[i].refinement_segments.size())fragments[at+1]=std::move(current);
        });
      }
    }
  }
  Phase(world_,[&]{for(const auto& record:cut_evidence){Require(bool(record),"native split evidence incomplete");Word(execution,record->fingerprint);evidence.push_back(*record);}chains.clear();});
  struct MergeChain {Block current,target;NativeTensorLayout final_layout;std::shared_ptr<Group> group;S completed=0;};
  std::vector<MergeChain> merges;std::vector<Block> outputs;std::vector<LeasedDistributedSchmidtBondInput> output_bonds;
  Phase(world_,[&]{merges.resize(target_blocks.size());outputs.resize(target_blocks.size());output_bonds.reserve(target_blocks.size()-1);});
  for(S i=0;i<target_blocks.size();++i){const auto& merge=topology.target_merges()[i];auto& chain=merges[i];NativeResidentBlockPlacement p;
    Phase(world_,[&]{chain.target=fragments[merge.refinement_begin];chain.target.id=target_blocks[i].block_id;chain.target.sites=target_blocks[i].physical_site_ids;auto& l=chain.target.tensor.layout;
      l.extents={fragments[merge.refinement_begin].tensor.layout.extents.front()};l.extents.insert(l.extents.end(),chain.target.sites.size(),2);l.extents.push_back(fragments[merge.refinement_begin+merge.refinement_count-1].tensor.layout.extents.back());p=Placement(target_blocks,chain.target.id,l);l.tile=p.tile;l.row_axes={0};l.column_axes.clear();for(S a=1;a<l.extents.size();++a)l.column_axes.push_back(a);
    });chain.group=GetGroup(p,transport);
    Phase(world_,[&]{chain.target.group=chain.group;chain.target.tensor.layout=GateLayout(chain.target,{1},target_blocks);chain.final_layout=NextLayout(chain.target,current_layer_,target_blocks);chain.current=fragments[merge.refinement_begin];
      if(merge.refinement_count==2)chain.final_layout=MergeWindowLayout(chain.target,chain.current,fragments[merge.refinement_begin+1],chain.final_layout,target_blocks);
      else if(merge.refinement_count==1){const auto gates=GateWindow(chain.target,current_layer_,target_blocks);const auto terminal=WindowTerminal(chain.target,current_layer_,target_blocks);if(!gates.empty())chain.final_layout=PlanWindow(chain.final_layout,gates,nullptr,nullptr,terminal?&*terminal:nullptr,chain.target.group->grid,options_.packed_frame_elements,options_.frame_elements).layout;}
    });
    if(merge.refinement_count==1){chain.current=Transfer(chain.current,chain.group,chain.final_layout);chain.completed=1;}
    else{NativeTensorLayout first;Phase(world_,[&]{first=chain.current.tensor.layout;first.tile=p.tile;first.row_axes.clear();first.column_axes={first.extents.size()-1};for(S a=0;a+1<first.extents.size();++a)first.row_axes.push_back(a);
      if(merge.refinement_count==2){const auto& right=fragments[merge.refinement_begin+1];auto generic=chain.final_layout;const S lbits=chain.current.sites.size(),rbits=right.sites.size();for(auto* axes:{&generic.row_axes,&generic.column_axes})for(auto& axis:*axes)if(axis&&axis!=lbits+rbits+1)axis=axis<=rbits?lbits+axis:axis-rbits;
        const auto direct=PlanScalapackNativeTensorMerge(chain.current.tensor.layout,right.tensor.layout,generic);if(direct&&direct->prefer_direct)first=direct->left;}
    });chain.current=PrivateInput(chain.current,chain.group,first);chain.completed=1;}
    Phase(world_,[&]{fragments[merge.refinement_begin].tensor={};chain.target.tensor.matrix={};});
  }
  for(S round=1;;++round){
    std::vector<S> active;std::vector<std::vector<S>> owners,waves;
    Phase(world_,[&]{for(S i=0;i<merges.size();++i)if(round<topology.target_merges()[i].refinement_count){active.push_back(i);owners.push_back(merges[i].group->owners);}waves=PlanNativeOwnerWaves(owners);});
    if(active.empty())break;
    for(const auto& wave:waves){std::vector<Block> rights;std::vector<NativeTensorLayout> next;Phase(world_,[&]{rights.resize(wave.size());next.resize(wave.size());});
      // Cross-owner factor routing is collective on the world. Route each
      // compact fragment once; only then let disjoint GEMM groups run together.
      for(S w=0;w<wave.size();++w){const S i=active[wave[w]];auto& chain=merges[i];const auto& merge=topology.target_merges()[i];const auto& source=fragments[merge.refinement_begin+round];NativeTensorLayout input;
        Phase(world_,[&]{if(round+1==merge.refinement_count)next[w]=merge.refinement_count==2?chain.final_layout:MergeWindowLayout(chain.target,chain.current,source,chain.final_layout,target_blocks);else{auto& l=next[w];l.extents={chain.current.tensor.layout.extents.front()};l.extents.insert(l.extents.end(),chain.current.sites.size()+source.sites.size(),2);l.extents.push_back(source.tensor.layout.extents.back());l.tile=chain.group->tile;for(S a=0;a+1<l.extents.size();++a)l.row_axes.push_back(a);l.column_axes={l.extents.size()-1};}
          input=source.tensor.layout;input.tile=chain.group->tile;input.row_axes={0};input.column_axes.clear();for(S a=1;a<input.extents.size();++a)input.column_axes.push_back(a);
          auto generic=next[w];const S lbits=chain.current.sites.size(),rbits=source.sites.size();for(auto* axes:{&generic.row_axes,&generic.column_axes})for(auto& axis:*axes)if(axis&&axis!=lbits+rbits+1)axis=axis<=rbits?lbits+axis:axis-rbits;
          const auto direct=PlanScalapackNativeTensorMerge(chain.current.tensor.layout,source.tensor.layout,generic);if(direct&&direct->prefer_direct)input=direct->right;
        });rights[w]=Transfer(source,chain.group,input);
      }
      Phase(world_,[&]{for(S w=0;w<wave.size();++w){const S i=active[wave[w]];auto& chain=merges[i];if(!chain.group->gemm)continue;const auto& merge=topology.target_merges()[i];auto authority=chain.group->policy?chain.group->policy->Activate():nullptr;NativeTensorStatistics stats;
        auto metadata=Operation("merge",chain.current,round,next[w]);metadata.block=chain.target.id;
        benchmark::NativeOperationScope operation(metadata,&stats);
        chain.current.tensor=MergeScalapackNativeMpsConsuming(*chain.group->gemm,chain.current.tensor,boundaries[merge.refinement_begin+round-1]->values(),rights[w].tensor,next[w],chain.group->comm,options_.frame_elements,&stats);route_bytes_+=stats.remote_sent_values*sizeof(N);
      }});
      Phase(world_,[&]{for(S w=0;w<wave.size();++w){const S i=active[wave[w]];auto& chain=merges[i];const auto& merge=topology.target_merges()[i];if(!chain.group->gemm)chain.current.tensor.layout=next[w];chain.current.group=chain.group;chain.current.private_storage=true;chain.current.sites.insert(chain.current.sites.end(),rights[w].sites.begin(),rights[w].sites.end());++chain.completed;fragments[merge.refinement_begin+round].tensor={};boundaries[merge.refinement_begin+round-1].reset();}});
    }
  }
  Phase(world_,[&]{for(S i=0;i<merges.size();++i){auto& chain=merges[i];const auto& merge=topology.target_merges()[i];Require(chain.completed==merge.refinement_count,"native merge chain incomplete");chain.current.id=chain.target.id;chain.current.sites=chain.target.sites;outputs[i]=std::move(chain.current);if(i+1<merges.size()){auto& lambda=boundaries[merge.refinement_begin+merge.refinement_count-1];Require(bool(lambda),"native target boundary missing");output_bonds.push_back({target_blocks[i].block_id,target_blocks[i+1].block_id,std::move(*lambda)});lambda.reset();}}original.clear();fragments.clear();merges.clear();});
  auto storage=Seal(std::move(outputs),execution);std::optional<DistributedNativeStateTransaction> transaction;DistributedPartitionIdentityInput successor;
  Phase(world_,[&]{successor=source_partition;Require(successor.partition_generation!=std::numeric_limits<U>::max(),"native partition generation overflow");++successor.partition_generation;successor.ordered_blocks=target_blocks;successor.partition_fingerprint=ComputeDistributedBootstrapPartitionFingerprint(successor.source_circuit_fingerprint,successor.partition_generation,target_blocks);transaction.emplace(BuildDistributedNativeStateTransaction(*state,NativeStateTransition::kRegroup,successor,storage,std::move(output_bonds),execution?execution:1,ledger_));});
  CommitDistributedNativeStateTransaction(state,std::move(*transaction),transport,execution?execution:1);
  U local_bytes=route_bytes_-route_before,total_bytes=0;Mpi(MPI_Allreduce(&local_bytes,&total_bytes,1,MPI_UINT64_T,MPI_SUM,world_));double seconds=MPI_Wtime()-started;Mpi(MPI_Allreduce(MPI_IN_PLACE,&seconds,1,MPI_DOUBLE,MPI_MAX,world_));if(!rank_)std::fprintf(stdout,"[native-resident-regroup] layer=%zu splits=%zu route_numeric_bytes=%llu seconds=%.6f\n",current_layer_+1,evidence.size(),static_cast<unsigned long long>(total_bytes),seconds);
  return {"native-resident-pzgemm-pzgesvd-v1",source_partition.partition_fingerprint,successor.partition_fingerprint,options.memory_bytes_per_rank,std::move(evidence),RegroupPreflightUpperBoundKind::kHardTotalBudgetCeiling};
}
#include "platform/mpi_native_incremental_regroup.inc"

DistributedFinalNormalizationResult MpiNativeResidentFlow::RightNormalizeFinal(
    DistributedBlockMps* state,CollectiveTransport& transport,
    const std::shared_ptr<local::MemoryLedger>& ledger,U event){
  Phase(world_,[&]{Require(state&&ledger==ledger_&&event&&state->formal_bound(),"native final normalization binding invalid");Require(state->state_generation()!=UINT64_MAX,"native final generation overflow");Require(state->logical_rank()==rank_&&state->world_size()==size_&&transport.logical_rank()==rank_&&transport.logical_size()==size_,"native final rank binding invalid");});
  const U source_generation=state->state_generation();
  Agree(world_,event);Agree(world_,source_generation);Agree(world_,state->storage_fingerprint());
  auto blocks=ReadBlocks(*state,transport);
  Require(!blocks.empty(),"native final state has no blocks");
  // Every destructive factorization consumes private successor storage. The
  // original immutable generation remains intact until the atomic commit.
  for(S b=options_.incremental_qr?Center(*state)+1:blocks.size();b-->1;){
    NativeTensorLayout right_layout;
    Phase(world_,[&]{right_layout=blocks[b].tensor.layout;
      right_layout.row_axes={0};right_layout.column_axes.clear();
      for(S a=1;a<right_layout.extents.size();++a)right_layout.column_axes.push_back(a);
    });
    auto right=PrivateInput(blocks[b],blocks[b].group,right_layout);
    const S incoming=right_layout.extents.front();
    const S remaining=NativeTensorMatrixShape(right_layout)[1],keep=std::min(incoming,remaining);
    NativeOrthogonalFactors factors;
    Phase(world_,[&]{if(right.group->gemm){
      std::unique_ptr<NativeContainedGroupActivation> authority;
      Phase(right.group->comm,[&]{
        if(right.group->policy)authority=right.group->policy->Activate();
        const auto& lambda=state->bonds().at(b-1).singular_values();
        Require(lambda.size()==incoming,"native final connector dimensions differ");
        const auto loc=right.group->gemm->LocalLayout(right.tensor.matrix.global_shape,right_layout.tile);
        for(S j=0;j<loc.local_columns;++j)for(S i=0;i<loc.local_rows;++i){
          const S row=(i/right_layout.tile*right.group->grid[0]+loc.process_row)*right_layout.tile+i%right_layout.tile;
          auto& z=right.tensor.matrix.data[j*right.tensor.matrix.leading_dimension+i];z.real*=lambda[row];z.imag*=lambda[row];
          Require(std::isfinite(z.real)&&std::isfinite(z.imag),"native final connector produced nonfinite value");
        }
      });
      factors=FactorizeScalapackNativeOrthogonalConsuming(*right.group->gemm,right.tensor.matrix,NativeOrthogonalization::kLq,options_.workspace_limit_bytes);
    }});
    // T is a small, generally rectangular connector after exact economy LQ.
    Block triangular;Phase(world_,[&]{triangular.id=right.id;triangular.group=right.group;triangular.private_storage=true;
      triangular.tensor.layout={{incoming,keep},{0},{1},right_layout.tile};
      triangular.tensor.matrix=std::move(factors.triangular);
      right.tensor.layout.extents.front()=keep;if(right.group->gemm)right.tensor.matrix=std::move(factors.q);
      blocks[b]=std::move(right);
    });
    NativeTensorLayout left_layout,triangular_layout,output_layout;
    Phase(world_,[&]{left_layout=blocks[b-1].tensor.layout;left_layout.row_axes.clear();
      for(S a=0;a+1<left_layout.extents.size();++a)left_layout.row_axes.push_back(a);
      left_layout.column_axes={left_layout.extents.size()-1};
      triangular_layout=triangular.tensor.layout;triangular_layout.tile=left_layout.tile;
      output_layout=left_layout;output_layout.extents.back()=keep;
    });
    auto left=Transfer(blocks[b-1],blocks[b-1].group,left_layout);
    auto connector=Transfer(triangular,left.group,triangular_layout);
    auto output=Allocate(left,left.group,output_layout);
    Phase(world_,[&]{if(left.group->gemm){std::unique_ptr<NativeContainedGroupActivation> authority;
      Phase(left.group->comm,[&]{if(left.group->policy)authority=left.group->policy->Activate();});
      left.group->gemm->Multiply(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,{1,0},left.tensor.matrix,connector.tensor.matrix,{0,0},output.tensor.matrix);
    }});
    blocks[b-1]=std::move(output);
  }
  // The first center is the complete norm because every suffix is an isometry.
  auto center=PrivateInput(blocks.front(),blocks.front().group,blocks.front().tensor.layout);
  double local_norm=0,norm2=0,compensation=0;
  Phase(world_,[&]{if(center.group->gemm){const auto loc=center.group->gemm->LocalLayout(center.tensor.matrix.global_shape,center.tensor.matrix.tile);
    for(S j=0;j<loc.local_columns;++j)for(S i=0;i<loc.local_rows;++i){const auto z=center.tensor.matrix.data[j*center.tensor.matrix.leading_dimension+i];Require(std::isfinite(z.real)&&std::isfinite(z.imag),"native final center nonfinite");
      // Preserve a long tail of small probabilities after a dominant entry.
      // This remains the one center scan; no second MPS contraction is needed.
      const double adjusted=(z.real*z.real+z.imag*z.imag)-compensation;
      const double next=local_norm+adjusted;compensation=(next-local_norm)-adjusted;local_norm=next;
    }
    Require(std::isfinite(local_norm),"native final center norm overflow");
  }});
  Reduce(world_,&local_norm,&norm2,1,MPI_DOUBLE,MPI_SUM);
  double scale=0;Phase(world_,[&]{Require(std::isfinite(norm2)&&norm2>0,"native final norm must be positive and finite");scale=1/std::sqrt(norm2);Require(std::isfinite(scale)&&scale>0,"native final scale invalid");
    if(center.group->gemm){const auto loc=center.group->gemm->LocalLayout(center.tensor.matrix.global_shape,center.tensor.matrix.tile);
      for(S j=0;j<loc.local_columns;++j)for(S i=0;i<loc.local_rows;++i){auto& z=center.tensor.matrix.data[j*center.tensor.matrix.leading_dimension+i];z.real*=scale;z.imag*=scale;Require(std::isfinite(z.real)&&std::isfinite(z.imag),"native final scaling produced nonfinite value");}
    }
  });
  blocks.front()=std::move(center);
  U execution=UINT64_C(0x52494748544e4f52);Word(execution,event);Word(execution,source_generation);Word(execution,state->storage_fingerprint());
  U norm_bits=0;std::memcpy(&norm_bits,&norm2,sizeof(norm_bits));Word(execution,norm_bits);if(!execution)execution=1;
  auto storage=Seal(std::move(blocks),execution,options_.incremental_qr?std::optional<S>(0):std::nullopt);
  std::vector<LeasedDistributedSchmidtBondInput> bonds;std::optional<DistributedNativeStateTransaction> transaction;
  Phase(world_,[&]{
    for(S b=0;b+1<storage->blocks().size();++b){const auto& m=storage->blocks()[b];LeasedBuffer<double> ones(ledger_,m.canonical_shape[2]);std::fill(ones.begin(),ones.end(),1.0);bonds.push_back({m.block_id,storage->blocks()[b+1].block_id,std::move(ones)});}
    transaction.emplace(BuildDistributedNativeStateTransaction(*state,NativeStateTransition::kFinalNormalization,PartitionInput(*state),storage,std::move(bonds),execution,ledger_));
  });
  const U fingerprint=transaction->fingerprint();const S anchor=storage->blocks().front().block_id;
  storage->gauge=NativeRightCanonicalEvidence(source_generation+1,storage->fingerprint(),fingerprint);
  AppliedNormalizationRecord record{source_generation,source_generation+1,norm2,scale,anchor,fingerprint};
  CommitDistributedNativeStateTransaction(state,std::move(*transaction),transport,event);
  return {record,DerivedNormalizedEvidence{source_generation,source_generation+1,norm2,scale,anchor,fingerprint}};
}
DistributedBlockMps MpiNativeResidentFlow::MaterializeCanonical(const DistributedBlockMps& state,CollectiveTransport& transport,const std::shared_ptr<local::MemoryLedger>& ledger,U event){
  Phase(world_,[&]{Require(ledger==ledger_&&state.native_storage(),"native observation requires native state and matching ledger");});
  std::shared_ptr<const Storage> storage;Phase(world_,[&]{storage=std::dynamic_pointer_cast<const Storage>(state.native_storage());Require(bool(storage),"native observation storage type differs");});
  struct Piece{S block,id,owner,begin,count;std::array<S,3> shape;U checksum=0;};
  std::vector<Piece> pieces;std::vector<LeasedLocalTensorShardInput> payloads;std::vector<LeasedDistributedSchmidtBondInput> bonds;
  Phase(world_,[&]{for(const auto& b:storage->values){const S physical=local::CheckedPowerOfTwo(b.sites.size()),chunk=physical/b.group->owners.size()+(physical%b.group->owners.size()!=0);for(S begin=0,p=0;begin<physical;begin+=chunk,++p){const S count=std::min(chunk,physical-begin);const auto id=pieces.size();pieces.push_back({b.id,id,b.group->owners[p],begin,count,{b.tensor.layout.extents.front(),physical,b.tensor.layout.extents.back()},0});if(b.group->owners[p]==rank_)payloads.push_back({id,LeasedBuffer<sam::Complex>(ledger_,Mul(Mul(b.tensor.layout.extents.front(),count),b.tensor.layout.extents.back()))});}}Require(pieces.size()<=kMaxLogicalTensorShards,"native checkpoint canonical piece limit exceeded");for(const auto& b:state.bonds()){LeasedBuffer<double> x(ledger_,b.singular_values().size());std::copy(b.singular_values().begin(),b.singular_values().end(),x.begin());bonds.push_back({b.left_block_id(),b.right_block_id(),std::move(x)});}});
  for(const auto& b:storage->values){ScalapackLocalMatrixLayout native_local{};std::vector<const Piece*> block_pieces;Phase(world_,[&]{for(const auto& p:pieces)if(p.block==b.id)block_pieces.push_back(&p);if(b.group->gemm)native_local=b.group->gemm->LocalLayout(b.tensor.matrix.global_shape,b.tensor.matrix.tile);});
    NativeTensorStatistics stats;benchmark::NativeOperationScope operation(Operation("checkpoint_export",b,exports_,b.tensor.layout),&stats);
    // The encoded offset is relative to one fixed-size global tensor. It is
    // metadata only and checked before any framed exchange.
    S total=0;Phase(world_,[&]{total=Mul(Mul(block_pieces.front()->shape[0],block_pieces.front()->shape[1]),block_pieces.front()->shape[2]);(void)Mul(pieces.size(),total);});
    route_bytes_+=Route(world_,ledger_,native_local.local_elements,options_.frame_elements,[&](S at){return ReadNative(b,native_local,at);},[&](S index){const auto& shape=block_pieces.front()->shape;const S r=index%shape[2],p=index/shape[2]%shape[1],l=index/(shape[1]*shape[2]);const auto& piece=*block_pieces.at(p/block_pieces.front()->count);const S offset=(l*piece.count+p-piece.begin)*shape[2]+r;return std::pair<S,S>{piece.owner,Add(Mul(piece.id,total),offset)};},[&](S packed,N z){const S id=packed/total,offset=packed%total;auto found=std::find_if(payloads.begin(),payloads.end(),[&](const auto& p){return p.shard_id==id;});Require(found!=payloads.end()&&offset<found->payload.size(),"native observation destination absent");found->payload[offset]={z.real,z.imag};},&stats);++exports_;
  }
  Phase(world_,[&]{for(const auto& p:payloads){U checksum=0;Require(TryComputeFiniteComplex128Checksum(p.payload.values(),&checksum),"native observation result is nonfinite");pieces.at(p.shard_id).checksum=checksum;}});
  for(auto& p:pieces)Mpi(MPI_Bcast(&p.checksum,1,MPI_UINT64_T,Int(p.owner),world_));
  std::optional<DistributedBlockMps> canonical;
  Phase(world_,[&]{std::vector<LogicalTensorShard> manifest;manifest.reserve(pieces.size());for(const auto& p:pieces){const auto shape=BuildTensorShape({p.shape[0],p.shape[1],p.shape[2]},DistributedScalarType::kComplex128);const auto range=BuildTensorIndexRange(shape,{0,p.begin,0},{p.shape[0],p.count,p.shape[2]});const auto shard=BuildLogicalTensorShard({p.id,p.block,state.state_generation(),shape,range,state.process_group_id(),p.owner,p.checksum});manifest.push_back(shard);}canonical.emplace(DistributedBlockMps::CreateFormalLeased(PartitionInput(state),state.state_generation(),rank_,size_,std::move(manifest),std::move(payloads),std::move(bonds),ledger_));});
  Agree(world_,event);(void)transport;return std::move(*canonical);
}
std::shared_ptr<distributed::NativeResidentFlowExecutor> BuildMpiNativeResidentFlow(MPI_Comm world,const std::shared_ptr<local::MemoryLedger>& ledger,NativeResidentFlowOptions options,std::shared_ptr<NativeContainedGroupPolicy> policy){
  Require(world!=MPI_COMM_NULL,"native resident communicator missing");std::shared_ptr<MpiNativeResidentFlow> result;
  Phase(world,[&]{Require(ledger&&options.frame_elements,"native resident memory/frame policy absent");result=std::make_shared<MpiNativeResidentFlow>(ledger,std::move(options),std::move(policy));});result->Duplicate(world);return result;
}
} // namespace sam::platform
