#include "platform/mpi_native_tensor_runtime.h"
#include <cstring>
#include <cmath>
#include <cstdlib>
namespace sam::platform {
using namespace native_runtime;
MpiNativeTensorRuntime::MpiNativeTensorRuntime(std::shared_ptr<local::MemoryLedger> ledger,
    NativeTensorRuntimeLimits limits,std::shared_ptr<NativeContainedGroupPolicy> policy)
    :ledger_(std::move(ledger)),limits_(limits),policy_(std::move(policy)) {
}
void MpiNativeTensorRuntime::Duplicate(MPI_Comm world){
  Require(world!=MPI_COMM_NULL&&world_==MPI_COMM_NULL,"native runtime communicator binding invalid");
  Phase(world,[&]{Require(ledger_&&limits_.frame_elements,"native tensor runtime memory/frame missing");
    int world_size=0;Mpi(MPI_Comm_size(world,&world_size));
    Require(!limits_.admitted_route_workspace_bytes||limits_.admitted_route_workspace_bytes==NativeTensorRouteWorkspaceBytes(limits_.frame_elements,S(world_size)),"native route allowance differs from admitted frame/world component");});
  Mpi(MPI_Comm_dup(world,&world_));int n=0,r=0;
  Mpi(MPI_Comm_size(world_,&n));Mpi(MPI_Comm_rank(world_,&r));size_=S(n);rank_=S(r);
  U route_identity=limits_.frame_elements;Word(route_identity,limits_.admitted_route_workspace_bytes);Agree(world_,route_identity);
}
MpiNativeTensorRuntime::~MpiNativeTensorRuntime(){
  while(routing_groups_){auto next=std::move(routing_groups_->next);routing_groups_.reset();routing_groups_=std::move(next);}
  groups_.clear();if(world_!=MPI_COMM_NULL)MPI_Comm_free(&world_);
}
benchmark::NativeOperationMetadata MpiNativeTensorRuntime::Operation(const char* kind,const Block& block,S ordinal,const NativeTensorLayout& output)const{
  benchmark::NativeOperationMetadata result;result.kind=kind;result.layer=operation_progress_.value_or(current_layer_+1);
  result.ordinal=ordinal;result.block=block.id;result.source_block=block.id;
  result.owner_ranks=block.group->owners.size();result.owner_first_rank=block.group->owners.front();
  result.participants=(std::strcmp(kind,"gate")==0||std::strcmp(kind,"split")==0||std::strcmp(kind,"merge")==0)?result.owner_ranks:size_;
  result.grid=block.group->grid;result.tile=output.tile;result.owner_nodes=block.group->nodes;result.threads=block.group->threads;
  result.input_layout_hash=LayoutHash(block.tensor.layout);result.output_layout_hash=LayoutHash(output);
  result.input_shape=NativeTensorMatrixShape(block.tensor.layout);result.output_shape=NativeTensorMatrixShape(output);
  result.planned_peak_bytes=limits_.planned_peak_bytes;result.memory_context=ledger_.get();
  result.read_memory=[](const void* context,benchmark::NativeOperationMemory* memory){const auto& ledger=*static_cast<const local::MemoryLedger*>(context);
    memory->resident_bytes=ledger.resident_bytes();memory->workspace_bytes=ledger.workspace_bytes();memory->peak_total_bytes=ledger.peak_total_bytes();};return result;
}

std::shared_ptr<Group> MpiNativeTensorRuntime::GetGroup(const NativeResidentBlockPlacement& p,CollectiveTransport* transport,bool charge_cache){
  std::string key;U hash=UINT64_C(14695981039346656037);std::shared_ptr<Group> result;
  Phase(world_,[&]{Require(!p.owners.empty()&&std::is_sorted(p.owners.begin(),p.owners.end())&&std::adjacent_find(p.owners.begin(),p.owners.end())==p.owners.end()&&p.owners.back()<size_&&Mul(p.grid[0],p.grid[1])==p.owners.size()&&p.tile,"native owner grid invalid");std::ostringstream out;for(auto x:p.owners){Word(hash,x);out<<x<<',';}for(auto x:p.grid){Word(hash,x);out<<x<<':';}Word(hash,p.tile);Word(hash,p.threads);out<<p.tile<<':'<<p.threads;key=out.str();const auto found=groups_.find(key);if(found!=groups_.end())result=found->second;});
  U agreement=hash;Word(agreement,charge_cache);
  Agree(world_,agreement);Agree(world_,bool(result));if(result)return result;
  const bool member=std::binary_search(p.owners.begin(),p.owners.end(),rank_);
  Phase(world_,[&]{std::optional<local::MemoryReservation> cache;
    if(charge_cache)cache.emplace(ledger_->ReserveResident(GroupCacheMetadataBytes(p.owners.size())));
    result=std::make_shared<Group>(p,hash);result->cache_memory=std::move(cache);result->prepared_id_=Add(groups_.size(),1);
    Require(result->owners.capacity()<=p.owners.size()&&result->order.capacity()<=p.owners.size(),"native group cache metadata exceeds admission");});
  if(policy_){Require(transport!=nullptr,"native qualified policy requires world transport");result->policy=policy_->Prepare(world_,p.owners,p.grid,p.tile,result->fingerprint,*transport,ledger_,p.threads);}
  Mpi(MPI_Comm_split(world_,member?1:MPI_UNDEFINED,Int(rank_),&result->comm));
  Phase(world_,[&]{if(member){auto authority=result->policy?result->policy->Activate():nullptr;result->assembly.emplace(BuildScalapackNativeGemmForAssembly(result->comm,p.grid,result->order,ledger_,4096));result->gemm.emplace(result->assembly->TakeBackend());}});
  Phase(world_,[&]{groups_.emplace(key,result);});return result;
}
RoutingGroup& MpiNativeTensorRuntime::GetRoutingGroup(const Group& source,const Group& target,NativeTensorStatistics* stats){
  std::optional<local::MemoryReservation> scratch;
  std::vector<S> owners;RoutingGroup* found=nullptr;U hash=UINT64_C(14695981039346656037);
  bool prepared=false;
  std::exception_ptr error;
  try{const Measure measured(stats?&stats->redistribution_setup_seconds:nullptr);
    for(auto* entry=routing_groups_.get();entry;entry=entry->next.get())
      if(entry->source==&source&&entry->target==&target){found=entry;break;}
    // A memoized pair is owned for the cache's whole lifetime. A new pair
    // must prove actual membership, not a recycled runtime address or ordinal.
    const auto owns=[&](const Group& group){for(const auto& entry:groups_)if(entry.second.get()==&group)return true;return false;};
    const bool source_owned=found||owns(source),target_owned=found||owns(target);prepared=source_owned&&target_owned;
    for(const auto* group:{&source,&target}){
      const bool owned=group==&source?source_owned:target_owned;Word(hash,owned);
      if(owned){Word(hash,group->prepared_id_);continue;}
      // Public fallback: foreign descriptors receive the same owner validation
      // and a complete descriptor agreement; their pointers are never memoized.
      Require(!group->owners.empty()&&std::is_sorted(group->owners.begin(),group->owners.end())&&std::adjacent_find(group->owners.begin(),group->owners.end())==group->owners.end()&&group->owners.back()<size_,"native route owners invalid");
      Word(hash,group->owners.size());for(auto x:group->owners)Word(hash,x);
      for(auto x:group->grid)Word(hash,x);
      Word(hash,group->tile);Word(hash,group->threads);
      Word(hash,group->order.size());for(auto x:group->order)Word(hash,x);
    }
    // Distinct grid/tile descriptors can share a union. Compare it as a stream
    // before allocating scratch, so all existing-union hits remain allocation-free.
    if(!found)for(auto* entry=routing_groups_.get();entry;entry=entry->next.get()){
      S a=0,b=0,c=0;bool equal=true;
      while(a<source.owners.size()||b<target.owners.size()){
        const S x=a==source.owners.size()?target.owners[b]:b==target.owners.size()?source.owners[a]:std::min(source.owners[a],target.owners[b]);
        if(c==entry->owners.size()||entry->owners[c++]!=x){equal=false;break;}
        if(a<source.owners.size()&&source.owners[a]==x)++a;
        if(b<target.owners.size()&&target.owners[b]==x)++b;
      }
      if(equal&&c==entry->owners.size()){found=entry;break;}
    }
    if(!found){const auto capacity=Add(source.owners.size(),target.owners.size());scratch.emplace(ledger_->ReserveWorkspace(Mul(capacity,sizeof(S))));owners.resize(capacity);
      Require(owners.capacity()<=capacity,"native route union scratch exceeds admission");
      owners.resize(std::set_union(source.owners.begin(),source.owners.end(),target.owners.begin(),target.owners.end(),owners.begin())-owners.begin());}
  }catch(...){error=std::current_exception();}
  // One public boundary replaces Phase + descriptor Agree + cache-hit Agree.
  // Failures, current source/target choice and cache branch are agreed before
  // any rank returns a handle or enters communicator creation/payload work.
  const std::array<U,5> input{error?0U:1U,hash,~hash,found?1U:0U,found?0U:1U};std::array<U,5> output{};
  Reduce(world_,input.data(),output.data(),Int(input.size()),MPI_UINT64_T,MPI_MIN,stats);
  if(!output[0]){if(error)std::rethrow_exception(error);throw local::InternalFault("native resident peer preparation failed");}
  Require(output[1]==~output[2]&&output[3]+output[4]==1,"native route descriptor or cache disagrees");
  if(found){if(prepared){found->source=&source;found->target=&target;}return *found;}
  std::unique_ptr<RoutingGroup> pending;
  Phase(world_,[&]{const Measure measured(stats?&stats->redistribution_setup_seconds:nullptr);
    auto memory=ledger_->ReserveResident(Add(sizeof(RoutingGroup),Add(Mul(owners.size(),sizeof(S)),Mul(size_,sizeof(int)))));
    pending=std::make_unique<RoutingGroup>(owners,size_);pending->memory.emplace(std::move(memory));
    Require(pending->owners.capacity()<=owners.size()&&pending->world_to_rank.capacity()<=size_,"native route cached metadata exceeds admission");
  },stats);
  // All fallible host allocations agreed before insertion or communicator
  // creation. No cache eviction can free an overlapping communicator early.
  auto& result=*pending;
  Phase(world_,[&]{const Measure measured(stats?&stats->redistribution_setup_seconds:nullptr);
    Mpi(MPI_Comm_split(world_,result.world_to_rank[rank_]>=0?1:MPI_UNDEFINED,Int(rank_),&result.comm));
    if(result.comm!=MPI_COMM_NULL)Mpi(MPI_Comm_set_errhandler(result.comm,MPI_ERRORS_RETURN));
  },stats);
  if(prepared){result.source=&source;result.target=&target;}
  pending->next=std::move(routing_groups_);routing_groups_=std::move(pending);
  return result;
}
Block MpiNativeTensorRuntime::Allocate(const Block& source,std::shared_ptr<Group> group,const NativeTensorLayout& layout,NativeTensorStatistics* stats){Block b;
  Phase(world_,[&]{const Measure measured(stats?&stats->redistribution_setup_seconds:nullptr);b.id=source.id;b.sites=source.sites;b.group=std::move(group);b.tensor.layout=layout;b.private_storage=true;NativeTensorMatrixShape(layout);},stats);
  Phase(world_,[&]{const Measure measured(stats?&stats->redistribution_setup_seconds:nullptr);if(b.group->gemm)b.tensor=AllocateScalapackNativeTensor(*b.group->gemm,layout,b.group->comm);},stats);return b;
}
Block MpiNativeTensorRuntime::Clone(const Block& source){auto b=Allocate(source,source.group,source.tensor.layout);
  Phase(world_,[&]{if(b.group->gemm){const auto local=b.group->gemm->LocalLayout(b.tensor.matrix.global_shape,b.tensor.matrix.tile);for(S j=0;j<local.local_columns;++j)std::copy_n(source.tensor.matrix.data+j*source.tensor.matrix.leading_dimension,local.local_rows,b.tensor.matrix.data+j*b.tensor.matrix.leading_dimension);}});return b;
}
Block MpiNativeTensorRuntime::Transfer(const Block& source,std::shared_ptr<Group> group,const NativeTensorLayout& layout){
  NativeTensorStatistics stats;benchmark::NativeOperationMetadata metadata;
  Phase(world_,[&]{metadata=Operation(source.group==group?"layout_route":"owner_route",source,route_ordinal_++,layout);metadata.owner_ranks=group->owners.size();metadata.owner_first_rank=group->owners.front();metadata.grid=group->grid;metadata.owner_nodes=group->nodes;metadata.threads=group->threads;});
  stats.route_detail_available=true;
  const char* trace=std::getenv("SAM_BENCH_ROUTE_TIMINGS");
  benchmark::NativeOperationScope operation(metadata,&stats,trace&&std::strcmp(trace,"1")==0);
  // Transfer owns the full elapsed interval, including spectator boundary
  // waits. Replace the nested kernel's route total rather than double count it.
  const Measure total(&stats.redistribution_seconds,true);
  if(source.group==group){Block b;Phase(world_,[&]{const Measure measured(&stats.redistribution_setup_seconds);b=source;b.tensor.layout=layout;b.private_storage=source.private_storage||!NativeTensorMatrixLayoutEquivalent(source.tensor.layout,layout);},&stats);Phase(world_,[&]{if(group->gemm){b.tensor=RedistributeScalapackNativeTensor(*group->gemm,source.tensor,*group->gemm,layout,group->comm,limits_.frame_elements,&stats,{limits_.admitted_route_workspace_bytes});route_bytes_+=stats.remote_sent_values*sizeof(N);}},&stats);return b;}
  auto& routing=GetRoutingGroup(*source.group,*group,&stats);
  auto b=Allocate(source,std::move(group),layout,&stats);
  std::optional<local::MemoryReservation> destination_memory,geometry_memory;
  std::optional<Destination> destination;std::unique_ptr<NativeTensorRouteGeometry> geometry;
  ScalapackLocalMatrixLayout local{};NativeTensorRoutePlan plan,batch;plan.frame=limits_.frame_elements;
  Phase(world_,[&]{const Measure measured(&stats.redistribution_setup_seconds);
    if(routing.comm!=MPI_COMM_NULL){
      destination_memory.emplace(ledger_->ReserveWorkspace(Mul(b.group->owners.size(),sizeof(S))));destination.emplace(*b.group,layout);
      if(source.group->gemm)local=source.group->gemm->LocalLayout(source.tensor.matrix.global_shape,source.tensor.matrix.tile);
      const auto shape=NativeTensorMatrixShape(source.tensor.layout);const auto grid=source.group->grid;
      const S maximum=Mul(NativeTensorMaximumLocalExtent(shape[0],source.tensor.layout.tile,grid[0]),NativeTensorMaximumLocalExtent(shape[1],source.tensor.layout.tile,grid[1]));
      // Canonical equal-size reshapes remain on the legacy adapter: compiled
      // tensor-axis geometry proves only permutations of identical extents.
      if(source.tensor.layout.extents==layout.extents){
        plan=PlanNativeTensorRoute(limits_.frame_elements,maximum,source.group->owners.size(),
            Add(Mul(20,routing.owners.size()),Mul(8,b.group->owners.size())),sizeof(NativeTensorRouteGeometry),limits_.admitted_route_workspace_bytes);
        // The conservative suffix must also admit the retained compiled mapper.
        if(plan.optimized)batch=PlanNativeTensorBatchRoute(plan.frame,maximum,routing.owners.size(),
            Add(Add(Mul(28,routing.owners.size()),Mul(8,b.group->owners.size())),sizeof(NativeTensorRouteGeometry)),limits_.admitted_route_workspace_bytes);
      }
    }
  },&stats);
  // The legacy remote-presence scan and local-only route remain unchanged.
  // Activate the mapper inside the existing coordinated remote setup phase.
  U sent=0;Phase(world_,[&]{if(routing.comm!=MPI_COMM_NULL)sent=Route(routing.comm,ledger_,local.local_elements,plan.frame,
    [&](S at){if(!geometry)return ReadNative(source,local,at);return Entry{at,source.tensor.matrix.data[(at/local.local_rows)*source.tensor.matrix.leading_dimension+at%local.local_rows]};},
    [&](S at){std::pair<S,S> result;
      if(!geometry)result=(*destination)(at);
      else{const S tile=source.tensor.layout.tile,i=at%local.local_rows,j=at/local.local_rows;
        const S row=(i/tile*source.group->grid[0]+local.process_row)*tile+i%tile,col=(j/tile*source.group->grid[1]+local.process_column)*tile+j%tile;
        const auto p=geometry->Map(row,col);const S dt=layout.tile;
        const S owner=b.group->order[(p[0]/dt%b.group->grid[0])*b.group->grid[1]+p[1]/dt%b.group->grid[1]];
        result={b.group->owners[owner],(p[1]/dt/b.group->grid[1]*dt+p[1]%dt)*destination->lld[owner]+p[0]/dt/b.group->grid[0]*dt+p[0]%dt};}
      Require(result.first<routing.world_to_rank.size()&&routing.world_to_rank[result.first]>=0,"native route destination outside union");result.first=S(routing.world_to_rank[result.first]);return result;},
    [&](S at,N z){Require(b.group->gemm&&at<b.tensor.matrix.storage_elements,"native migration offset exceeds destination");b.tensor.matrix.data[at]=z;},&stats,false,source.group->owners.size(),[&]{
      if(plan.optimized||batch.optimized){geometry_memory.emplace(ledger_->ReserveWorkspace(sizeof(NativeTensorRouteGeometry)));geometry=std::make_unique<NativeTensorRouteGeometry>(source.tensor.layout,layout);}
    },batch);  },&stats);if(geometry)stats.redistribution_coordinate_decodes=geometry->decodes();route_bytes_+=sent;return b;
}
Block MpiNativeTensorRuntime::PrivateInput(const Block& source,std::shared_ptr<Group> group,const NativeTensorLayout& layout){
  const bool aliases=!source.private_storage&&source.group==group&&NativeTensorMatrixLayoutEquivalent(source.tensor.layout,layout);
  auto result=Transfer(source,std::move(group),layout);
  // A real redistribution already allocated private transaction storage.
  // Copy only an unchanged alias whose source must survive rollback.
  return aliases?Clone(result):std::move(result);
}
}

namespace sam::platform {
MpiNativeTensorRuntime::Block MpiNativeTensorRuntime::ExtractPhysicalPanel(
    const Block& source,S first,S count,const std::vector<double>& lambda,
    NativeTensorStatistics* stats) {
  return ExtractPhysicalPanel(source,first,count,lambda,source.group,stats);
}
MpiNativeTensorRuntime::Block MpiNativeTensorRuntime::ExtractPhysicalPanel(
    const Block& source,S first,S count,const std::vector<double>& lambda,
    std::shared_ptr<Group> target,NativeTensorStatistics* stats) {
  NativeTensorLayout layout;
  S left=0,right=0,physical=0,total=0;
  U identity=UINT64_C(14695981039346656037);
  Phase(world_,[&]{
    Require(bool(target)&&target->tile,"native panel target group invalid");
    Word(identity,target->fingerprint);
    left=source.tensor.layout.extents.front();
    right=source.tensor.layout.extents.back();
    physical=local::CheckedPowerOfTwo(source.sites.size());
    Require(count&&first<physical&&count<=physical-first&&lambda.size()==right,
            "native physical panel range or spectrum invalid");
    total=Mul(Mul(count,left),right);
    Word(identity,first);Word(identity,count);Word(identity,LayoutHash(source.tensor.layout));
    for(double value:lambda){U bits=0;std::memcpy(&bits,&value,sizeof(bits));Word(identity,bits);}
    layout.extents={count,left,right};layout.row_axes={1};
    layout.column_axes={0,2};layout.tile=target->tile;
  },stats);
  Agree(world_,identity,stats);
  auto& routing=GetRoutingGroup(*source.group,*target,stats);
  auto output=Allocate(source,target,layout,stats);
  std::optional<local::MemoryReservation> metadata,indices_memory;
  std::optional<Destination> from,to;
  std::vector<S> selected;
  Phase(world_,[&]{
    if(routing.comm==MPI_COMM_NULL)return;
    metadata.emplace(ledger_->ReserveWorkspace(Mul(Add(source.group->owners.size(),target->owners.size()),sizeof(S))));
    from.emplace(*source.group,source.tensor.layout);to.emplace(*target,layout);
    const auto source_index=[&](S i){const S u=i/(left*right),a=i/right%left,b=i%right;return (a*physical+first+u)*right+b;};
    S local_count=0;
    for(S i=0;i<total;++i)if((*from)(source_index(i)).first==rank_)++local_count;
    indices_memory.emplace(ledger_->ReserveWorkspace(Mul(local_count,sizeof(S))));
    selected.reserve(local_count);
    for(S i=0;i<total;++i)if((*from)(source_index(i)).first==rank_)selected.push_back(i);
    Require(selected.capacity()<=local_count,"native physical panel index capacity exceeds admission");
  },stats);
  U sent=0;
  Phase(world_,[&]{
    if(routing.comm==MPI_COMM_NULL)return;
    sent=Route(routing.comm,ledger_,selected.size(),limits_.frame_elements,
      [&](S at){
        const S i=selected[at],u=i/(left*right),a=i/right%left,b=i%right;
        const auto source_at=(*from)((a*physical+first+u)*right+b).second;
        auto z=source.tensor.matrix.data[source_at];z.real*=lambda[b];z.imag*=lambda[b];
        Require(std::isfinite(z.real)&&std::isfinite(z.imag),"native physical panel is nonfinite");
        return Entry{i,z};
      },
      [&](S i){auto d=(*to)(i);d.first=S(routing.world_to_rank[d.first]);return d;},
      [&](S i,N z){Require(output.group->gemm&&i<output.tensor.matrix.storage_elements,"native panel target exceeds storage");output.tensor.matrix.data[i]=z;},stats);
  },stats);
  route_bytes_+=sent;
  return output;
}
}
