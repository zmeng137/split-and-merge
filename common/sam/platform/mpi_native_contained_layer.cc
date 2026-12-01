#include "platform/mpi_native_contained_layer.h"
#include "platform/scalapack_native_tensor.h"
#include "distributed/distributed_layer_session.h"
#include "distributed/distributed_layer_wave_transaction.h"
#include "distributed/collective_transport.h"
#include "local/local_errors.h"
#include <algorithm>
#include <array>
#include <climits>
#include <exception>
#include <cstdio>
#include <limits>
#include <numeric>
#include <optional>

namespace sam::platform {
namespace {
using S=std::size_t;
using namespace sam::distributed;
void Require(bool x,const char* message){if(!x)throw local::LocalInputError(message);}
void Mpi(int x){if(x!=MPI_SUCCESS)throw local::InternalFault("native contained layer MPI failure");}
S Mul(S a,S b){return local::CheckedMultiply({a,b});}
int Int(S n){Require(n<=INT_MAX,"native contained layer MPI count overflow");return static_cast<int>(n);}
void Word(std::uint64_t& h,std::uint64_t x){for(unsigned k=0;k<64;k+=8){h^=(x>>k)&255;h*=UINT64_C(1099511628211);}}
void Agree(MPI_Comm comm,std::uint64_t value){std::array<std::uint64_t,2> in{value,~value},out{};Mpi(MPI_Allreduce(in.data(),out.data(),2,MPI_UINT64_T,MPI_MIN,comm));Require(out[0]==~out[1],"native contained layer collective identity mismatch");}
template<class F> void Phase(MPI_Comm comm,F body){
  std::exception_ptr error;int bad=0;
  try{body();}catch(...){error=std::current_exception();bad=1;}
  int all=0;Mpi(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm));
  if(all){if(error)std::rethrow_exception(error);throw local::InternalFault("native contained layer peer preparation failed");}
}
struct Entry{std::uint64_t index;ScalapackComplex128 value;};
struct Block {
  S id=0,bits=0;std::vector<S> owners;std::vector<const LogicalTensorShard*> shards;
  MPI_Comm comm=MPI_COMM_NULL;
  std::optional<MpiProviderAssemblyHandle<ScalapackNativeGemm>> assembly;
  std::optional<ScalapackNativeGemm> gemm;
  std::shared_ptr<NativeContainedGroupContext> policy;
  NativeDistributedTensor tensor;
  NativeTensorStatistics stats;
  std::vector<S> import_leading_dimensions;
  std::uint64_t import_sent=0,export_sent=0;
  ~Block(){tensor={};gemm.reset();assembly.reset();policy.reset();if(comm!=MPI_COMM_NULL)MPI_Comm_free(&comm);}
};
std::array<S,3> Decode(S index,const std::vector<S>& shape){return {index/(shape[1]*shape[2]),index/shape[2]%shape[1],index%shape[2]};}
std::optional<S> Offset(const LogicalTensorShard& shard,const std::array<S,3>& c){
  S result=0;for(S a=0;a<3;++a){const auto begin=shard.logical_range().begin()[a],n=shard.logical_range().extent()[a];if(c[a]<begin||c[a]-begin>=n)return std::nullopt;result=result*n+c[a]-begin;}return result;
}
S Canonical(const LogicalTensorShard& shard,S at){
  std::array<S,3> c{};for(S a=3;a-->0;){const auto n=shard.logical_range().extent()[a];c[a]=shard.logical_range().begin()[a]+at%n;at/=n;}
  const auto& shape=shard.global_shape().extents();return (c[0]*shape[1]+c[1])*shape[2]+c[2];
}
std::pair<S,S> NativeDestination(const Block& b,S index){
  std::array<S,64> c{};const auto& l=b.tensor.layout;
  for(S a=l.extents.size();a-->0;){c[a]=index%l.extents[a];index/=l.extents[a];}
  S row=0,col=0;for(auto a:l.row_axes)row=row*l.extents[a]+c[a];for(auto a:l.column_axes)col=col*l.extents[a]+c[a];
  const auto grid=b.gemm->grid();const auto tile=l.tile;
  const auto slot=(row/tile%grid[0])*grid[1]+col/tile%grid[1];
  const auto owner=b.gemm->rank_order()[slot];
  return {owner,(col/(tile*grid[1])*tile+col%tile)*b.import_leading_dimensions[owner]+row/(tile*grid[0])*tile+row%tile};
}
// Every sender exposes at most frame values. Direct owner routing stores only
// bounded send/receive frames, never a whole gathered tensor or dense gate.
template<class Read,class Destination,class Write>
void Route(Block& b,S count,S frame,Read read,Destination destination,Write write, std::uint64_t* sent_values){
  const auto size=b.owners.size();const auto rank=b.gemm->logical_rank();
  // Metadata-only applicability: stop at the first remote destination. An
  // all-local layout never enters count exchange or numeric Alltoallv.
  std::array<int,2> local_route{},global_route{};std::exception_ptr route_error;
  try{for(S at=0;at<count;++at)if(destination(read(at).index).first!=rank){local_route[1]=1;break;}}
  catch(...){route_error=std::current_exception();local_route[0]=1;}
  Mpi(MPI_Allreduce(local_route.data(),global_route.data(),2,MPI_INT,MPI_MAX,b.comm));
  if(global_route[0]){if(route_error)std::rethrow_exception(route_error);throw local::InternalFault("native formal route peer preparation failed");}
  if(!global_route[1]){
    Phase(b.comm,[&]{for(S at=0;at<count;++at){const auto e=read(at);const auto d=destination(e.index);Require(d.first==rank,"native local route changed owner");write(d.second,e.value);}});
    return;
  }
  std::uint64_t maximum=count;Mpi(MPI_Allreduce(MPI_IN_PLACE,&maximum,1,MPI_UINT64_T,MPI_MAX,b.comm));
  std::vector<int> sends,receives,so,ro,cursor;
  std::optional<local::MemoryReservation> metadata;
  Phase(b.comm,[&]{Int(Mul(Mul(frame,size),sizeof(Entry)));metadata.emplace(b.gemm->ledger()->ReserveWorkspace(Mul(size,5*sizeof(int))));sends.resize(size);receives.resize(size);so.resize(size);ro.resize(size);cursor.resize(size);});
  for(std::uint64_t start=0;start<maximum;start+=frame){
    const auto first=static_cast<S>(std::min<std::uint64_t>(start,count));const auto last=first+std::min(frame,count-first);
    Phase(b.comm,[&]{std::fill(sends.begin(),sends.end(),0);for(S at=first;at<last;++at){const auto e=read(at);const auto d=destination(e.index);if(d.first==rank)write(d.second,e.value);else sends[d.first]+=sizeof(Entry);}});
    Mpi(MPI_Alltoall(sends.data(),1,MPI_INT,receives.data(),1,MPI_INT,b.comm));
    std::vector<Entry> out,in;std::optional<local::MemoryReservation> reservation;
    Phase(b.comm,[&]{S sn=0,rn=0;for(S p=0;p<size;++p){Require(receives[p]>=0&&receives[p]%sizeof(Entry)==0,"native formal receive frame is invalid");so[p]=Int(sn);ro[p]=Int(rn);sn=local::CheckedAdd({sn,static_cast<S>(sends[p])});rn=local::CheckedAdd({rn,static_cast<S>(receives[p])});}Int(sn);Int(rn);reservation.emplace(b.gemm->ledger()->ReserveWorkspace(local::CheckedAdd({sn,rn})));out.resize(sn/sizeof(Entry));in.resize(rn/sizeof(Entry));cursor=so;for(S at=first;at<last;++at){auto e=read(at);const auto d=destination(e.index);if(d.first!=rank){e.index=d.second;out[static_cast<S>(cursor[d.first])/sizeof(Entry)]=e;cursor[d.first]+=sizeof(Entry);}}});
    Entry dummy{};Mpi(MPI_Alltoallv(out.empty()?&dummy:out.data(),sends.data(),so.data(),MPI_BYTE,in.empty()?&dummy:in.data(),receives.data(),ro.data(),MPI_BYTE,b.comm));
    Phase(b.comm,[&]{for(const auto& e:in)write(e.index,e.value);});
    *sent_values+=out.size();
  }
}
// Layout permutation and full shape are validated once at Export entry.
S ExportCanonical(const NativeTensorLayout& layout,S row,S col){
  std::array<S,64> coordinates{};
  for(S i=layout.row_axes.size();i-->0;){const auto a=layout.row_axes[i];coordinates[a]=row%layout.extents[a];row/=layout.extents[a];}
  for(S i=layout.column_axes.size();i-->0;){const auto a=layout.column_axes[i];coordinates[a]=col%layout.extents[a];col/=layout.extents[a];}
  Require(row==0&&col==0,"native export matrix index exceeds validated shape");
  S result=0;for(S a=0;a<layout.extents.size();++a)result=result*layout.extents[a]+coordinates[a];return result;
}
struct Gate {S block;std::vector<S> axes;std::vector<sam::Complex> matrix;};
Gate Describe(const DistributedPlannedTask& task,S bits){
  Gate result{};
  if(task.kind()==DistributedLayerTaskKind::kWithinBlockOneSite){const auto& t=std::get<local::AuthenticatedLocalOneSiteTask>(task.authenticated_task());Require(t.endpoint().local_position()<bits,"native one-site position is invalid");result.block=t.block_id();result.axes={bits-t.endpoint().local_position()};result.matrix.assign(t.matrix().begin(),t.matrix().end());}
  else {Require(task.kind()==DistributedLayerTaskKind::kWithinBlockTwoSite,"native layer rejects cross-block tasks");const auto& t=std::get<local::AuthenticatedLocalTwoSiteTask>(task.authenticated_task());Require(t.first_endpoint().local_position()<bits&&t.second_endpoint().local_position()<bits,"native two-site position is invalid");result.block=t.block_id();result.axes={bits-t.first_endpoint().local_position(),bits-t.second_endpoint().local_position()};result.matrix.assign(t.matrix().begin(),t.matrix().end());}return result;
}
NativeTensorLayout GateLayout(const NativeTensorLayout& base,const Gate& gate){return PlanScalapackNativeGateLayout(base,gate.axes,base.tile);}
void Import(Block& b,const DistributedBlockMps& source,S frame){
  std::vector<const LocalTensorShard*> local_shards;std::vector<S> ends;S count=0;
  Phase(b.comm,[&]{b.import_leading_dimensions.reserve(b.owners.size());for(S rank=0;rank<b.owners.size();++rank)b.import_leading_dimensions.push_back(BuildScalapackLocalMatrixLayout(b.tensor.matrix.shape,b.gemm->grid(),{b.tensor.layout.tile,b.tensor.layout.tile},b.gemm->rank_order(),rank).leading_dimension);for(const auto& x:source.local_shards())if(x.logical().block_id()==b.id){local_shards.push_back(&x);count=local::CheckedAdd({count,x.payload().size()});ends.push_back(count);}});
  Route(b,count,frame,[&](S at){const auto i=static_cast<S>(std::upper_bound(ends.begin(),ends.end(),at)-ends.begin());const auto offset=at-(i?ends[i-1]:0);const auto& x=*local_shards[i];const auto z=x.payload()[offset];return Entry{Canonical(x.logical(),offset),{z.real(),z.imag()}};},[&](S at){return NativeDestination(b,at);},[&](S at,ScalapackComplex128 z){Require(at<b.tensor.matrix.storage_elements,"native import destination exceeds allocation");b.tensor.matrix.data[at]=z;},&b.import_sent);
}
void Export(Block& b,std::vector<DistributedLayerWaveReplacementInput>& outputs,S frame){
  Phase(b.comm,[&]{Require(NativeTensorMatrixShape(b.tensor.layout)==b.tensor.matrix.shape,"native export tensor/matrix shape differs");});
  const auto local=b.gemm->LocalLayout(b.tensor.matrix.shape,b.tensor.layout.tile);
  Route(b,local.local_elements,frame,[&](S at){const auto i=at%local.local_rows,j=at/local.local_rows,tile=b.tensor.layout.tile;const auto row=(i/tile*b.gemm->grid()[0]+local.process_row)*tile+i%tile,col=(j/tile*b.gemm->grid()[1]+local.process_column)*tile+j%tile;return Entry{ExportCanonical(b.tensor.layout,row,col),b.tensor.matrix.data[j*b.tensor.matrix.leading_dimension+i]};},[&](S at){const auto c=Decode(at,b.shards.front()->global_shape().extents());for(S i=0;i<b.shards.size();++i){const auto& x=*b.shards[i];const auto offset=Offset(x,c);if(offset){const auto p=std::lower_bound(b.owners.begin(),b.owners.end(),x.owner_rank())-b.owners.begin();return std::pair<S,S>{static_cast<S>(p),local::CheckedAdd({Mul(i,b.shards.front()->global_shape().element_count()),*offset})};}}throw local::InternalFault("native export has no formal destination");},[&](S packed,ScalapackComplex128 z){const auto total=b.shards.front()->global_shape().element_count();const auto shard=packed/total,offset=packed%total;Require(shard<b.shards.size(),"native export shard index is invalid");const auto id=b.shards[shard]->shard_id();auto found=std::find_if(outputs.begin(),outputs.end(),[&](const auto& x){return x.shard_id==id;});Require(found!=outputs.end()&&offset<found->payload.size(),"native export local shard is absent");found->payload[offset]={z.real,z.imag};},&b.export_sent);
}
} // namespace

class MpiNativeContainedLayer final:public distributed::NativeContainedLayerExecutor {
 public:
  MpiNativeContainedLayer(std::shared_ptr<local::MemoryLedger> ledger,S frame,S tile,
      std::shared_ptr<NativeContainedGroupPolicy> policy):ledger_(std::move(ledger)),frame_(frame),tile_(tile),policy_(std::move(policy)){}
  void Duplicate(MPI_Comm comm){Mpi(MPI_Comm_dup(comm,&comm_));}
  ~MpiNativeContainedLayer() override{if(comm_!=MPI_COMM_NULL)MPI_Comm_free(&comm_);}
  void Execute(distributed::DistributedBlockMps* state,const distributed::DistributedLayerPlan& plan,
      distributed::DistributedLayerSession* session,distributed::CollectiveTransport& transport,
      std::uint64_t event,benchmark::PerformanceProfileRecorder*) override;
 private:
  MPI_Comm comm_=MPI_COMM_NULL;std::shared_ptr<local::MemoryLedger> ledger_;S frame_,tile_;
  std::shared_ptr<NativeContainedGroupPolicy> policy_;
};
void MpiNativeContainedLayer::Execute(DistributedBlockMps* state,const DistributedLayerPlan& plan,
    DistributedLayerSession* session,CollectiveTransport& transport,std::uint64_t event,benchmark::PerformanceProfileRecorder*){
  const double started=MPI_Wtime();double import_seconds=0,export_seconds=0;
  int rank=0,size=0;Mpi(MPI_Comm_rank(comm_,&rank));Mpi(MPI_Comm_size(comm_,&size));
  std::vector<std::unique_ptr<Block>> blocks;std::vector<Gate> gates;std::vector<S> changed;
  std::vector<std::uint64_t> receipts;std::optional<local::MemoryReservation> metadata;
  std::uint64_t chain=UINT64_C(1469598103934665603);
  Phase(comm_,[&]{Require(state&&session&&ledger_&&state->formal_bound()&&state->memory_ledger()==ledger_,"native layer formal binding invalid");Require(state->logical_rank()==static_cast<S>(rank)&&state->world_size()==static_cast<S>(size)&&transport.logical_rank()==static_cast<S>(rank)&&transport.logical_size()==static_cast<S>(size),"native layer communicator rank binding invalid");Require(frame_&&tile_&&event,"native layer policy is invalid");Require(plan.source_generation()==state->state_generation()&&plan.partition_fingerprint()==state->partition_identity()->fingerprint()&&session->layer_plan_fingerprint()==plan.fingerprint(),"native layer source identity is stale");
    if(plan.task_count()){Require(state->state_generation()!=std::numeric_limits<std::uint64_t>::max()&&session->status()==runner::DistributedLayerSessionStatus::kReady&&session->current_wave_ordinal()==0&&session->committed_generations().empty(),"native layer session is not initial");}
    Word(chain,UINT64_C(0x6e61746976654c31));Word(chain,plan.fingerprint());Word(chain,plan.partition_fingerprint());Word(chain,state->state_generation());Word(chain,frame_);Word(chain,tile_);Word(chain,size);Word(chain,transport.process_group_fingerprint());Word(chain,4096);Word(chain,static_cast<bool>(policy_));
    if(!plan.task_count()){Require(session->status()==runner::DistributedLayerSessionStatus::kLayerComplete,"empty native layer session incomplete");return;}
    metadata.emplace(ledger_->ReserveWorkspace(local::CheckedAdd({Mul(plan.task_count(),4096),Mul(plan.waves().size(),4*sizeof(std::uint64_t)),Mul(state->manifest().size(),512)})));
    gates.reserve(plan.task_count());receipts.reserve(plan.waves().size());
    for(S i=0;i<plan.task_count();++i){const auto& task=plan.TaskInCanonicalOrder(i);Require(task.kind()!=DistributedLayerTaskKind::kCrossBlockTwoSite&&task.touched_block_indices().size()==1,"native layer rejects unexpected cross-block task");const auto& partition=state->partition_identity()->ordered_blocks().at(task.touched_block_indices()[0]);gates.push_back(Describe(task,partition.physical_site_ids.size()));changed.push_back(gates.back().block);}
    std::sort(changed.begin(),changed.end());changed.erase(std::unique(changed.begin(),changed.end()),changed.end());
    for(auto id:changed){auto b=std::make_unique<Block>();b->id=id;for(const auto& p:state->partition_identity()->ordered_blocks())if(p.block_id==id)b->bits=p.physical_site_ids.size();Require(b->bits&&b->bits<63,"native block physical dimensions invalid");for(const auto& x:state->manifest())if(x.block_id()==id){Require(x.global_shape().rank()==3&&x.global_shape().extents()[1]==local::CheckedPowerOfTwo(b->bits),"native formal tensor shape invalid");b->shards.push_back(&x);b->owners.push_back(x.owner_rank());}Require(!b->shards.empty(),"native block manifest absent");std::sort(b->owners.begin(),b->owners.end());b->owners.erase(std::unique(b->owners.begin(),b->owners.end()),b->owners.end());blocks.push_back(std::move(b));}
    if(policy_) for(auto& b:blocks){
      auto selected=policy_->SelectOwners(*state,b->id,b->owners);
      Require(!selected.empty()&&std::is_sorted(selected.begin(),selected.end())&&std::adjacent_find(selected.begin(),selected.end())==selected.end()&&selected.back()<static_cast<S>(size),"native planned owner group is invalid");
      Require(std::includes(selected.begin(),selected.end(),b->owners.begin(),b->owners.end()),"native planned owners omit formal shard owners");
      b->owners=std::move(selected);
    }
    for(const auto& b:blocks){Word(chain,b->id);Word(chain,b->owners.size());for(auto owner:b->owners)Word(chain,owner);for(auto x:b->shards){Word(chain,x->shard_id());Word(chain,x->checksum());Word(chain,x->owner_rank());Word(chain,x->generation());for(auto n:x->global_shape().extents())Word(chain,n);for(auto n:x->logical_range().begin())Word(chain,n);for(auto n:x->logical_range().extent())Word(chain,n);}}
  });
  Agree(comm_,chain);
  if(plan.task_count()==0){Require(session->status()==runner::DistributedLayerSessionStatus::kLayerComplete,"empty native layer session incomplete");return;}
  for(auto& ptr:blocks){auto& b=*ptr;const bool member=std::binary_search(b.owners.begin(),b.owners.end(),static_cast<S>(rank));if(policy_){std::uint64_t scope=chain;Word(scope,b.id);b.policy=policy_->Prepare(comm_,b.owners,{1,b.owners.size()},tile_,scope,transport,ledger_);Phase(comm_,[&]{Require(static_cast<bool>(b.policy)==member,"native production policy membership differs");});}Mpi(MPI_Comm_split(comm_,member?1:MPI_UNDEFINED,rank,&b.comm));
    Phase(comm_,[&]{if(member){auto authority=b.policy?b.policy->Activate():nullptr;std::vector<S> order;Phase(b.comm,[&]{order.resize(b.owners.size());std::iota(order.begin(),order.end(),0);});b.assembly.emplace(BuildScalapackNativeGemmForAssembly(b.comm,{1,b.owners.size()},order,ledger_,4096));b.gemm.emplace(b.assembly->TakeBackend());NativeTensorLayout layout;Phase(b.comm,[&]{const auto& shape=b.shards.front()->global_shape().extents();layout.extents={shape[0]};layout.extents.insert(layout.extents.end(),b.bits,2);layout.extents.push_back(shape[2]);layout.tile=tile_;const auto first=std::find_if(gates.begin(),gates.end(),[&](const auto& g){return g.block==b.id;});layout=GateLayout(layout,*first);});b.tensor=AllocateScalapackNativeTensor(*b.gemm,layout,b.comm);}});
  }
  session->NoteNumericalPayloadStarted();
  try {
    const auto import_started=MPI_Wtime();
    for(auto& b:blocks)Phase(comm_,[&]{if(b->gemm)Import(*b,*state,frame_);});
    import_seconds=MPI_Wtime()-import_started;
    for(const auto& wave:plan.waves()){
      std::exception_ptr wave_error;
      for(auto ordinal:wave.task_ordinals()){
        const auto& gate=gates.at(ordinal);auto& b=**std::find_if(blocks.begin(),blocks.end(),[&](const auto& x){return x->id==gate.block;});
        try {if(b.gemm){auto authority=b.policy?b.policy->Activate():nullptr;NativeTensorLayout next;Phase(b.comm,[&]{auto later=std::find_if(gates.begin()+ordinal+1,gates.end(),[&](const auto& x){return x.block==gate.block;});next=GateLayout(b.tensor.layout,later==gates.end()?gate:*later);});b.tensor=ApplyScalapackNativeTensorGate(*b.gemm,b.tensor,gate.axes,gate.matrix,next,b.comm,frame_,&b.stats);}} catch(...) {wave_error=std::current_exception();}
      }
      Word(chain,wave.ordinal());Word(chain,wave.fingerprint());for(auto ordinal:wave.task_ordinals()){Word(chain,ordinal);Word(chain,plan.TaskInCanonicalOrder(ordinal).fingerprint());}
      // Owner groups may overlap, so failed ranks still visit all later groups
      // in this wave before the single world completion/identity agreement.
      const std::array<std::uint64_t,3> words{chain,~chain,wave_error?0U:1U};
      std::array<std::uint64_t,3> agreed{};
      Mpi(MPI_Allreduce(words.data(),agreed.data(),3,MPI_UINT64_T,MPI_MIN,comm_));
      Require(agreed[0]==~agreed[1],"native wave execution identity mismatch");
      if(!agreed[2]){if(wave_error)std::rethrow_exception(wave_error);throw local::InternalFault("native contained wave peer execution failed");}
      receipts.push_back(chain);
    }
    std::vector<DistributedLayerWaveReplacementInput> outputs;std::vector<std::uint64_t> checksums;
    Phase(comm_,[&]{checksums.reserve(state->manifest().size());for(const auto& x:state->manifest()){checksums.push_back(x.checksum());if(std::binary_search(changed.begin(),changed.end(),x.block_id())&&x.owner_rank()==state->logical_rank()){auto reservation=ledger_->ReserveResident(Mul(x.logical_range().element_count(),sizeof(sam::Complex)));outputs.push_back({x.shard_id(),std::vector<sam::Complex>(x.logical_range().element_count()),std::move(reservation)});}}});
    const auto export_started=MPI_Wtime();
    for(auto& b:blocks)Phase(comm_,[&]{if(b->gemm)Export(*b,outputs,frame_);});
    export_seconds=MPI_Wtime()-export_started;
    Phase(comm_,[&]{for(const auto& x:outputs){std::uint64_t checksum=0;Require(TryComputeFiniteComplex128Checksum(x.payload,&checksum),"native final output is nonfinite");const auto position=std::find_if(state->manifest().begin(),state->manifest().end(),[&](const auto& m){return m.shard_id()==x.shard_id;})-state->manifest().begin();checksums[static_cast<S>(position)]=checksum;}});
    for(S i=0;i<checksums.size();++i)if(std::binary_search(changed.begin(),changed.end(),state->manifest()[i].block_id()))Mpi(MPI_Bcast(&checksums[i],1,MPI_UINT64_T,Int(state->manifest()[i].owner_rank()),comm_));
    Word(chain,UINT64_C(0x66696e616c747831));for(auto x:checksums)Word(chain,x);Agree(comm_,chain);
    std::optional<DistributedLayerWaveTransaction> transaction;
    std::optional<DistributedLayerSession::PreparedNativeCompletion> completion;
    Phase(comm_,[&]{transaction.emplace(BuildDistributedLayerWaveTransaction(*state,changed,std::move(outputs),checksums,chain,ledger_));completion.emplace(session->PrepareNativeCompletion(plan,*state,std::move(receipts),*transaction));});
    Agree(comm_,transaction->fingerprint());Agree(comm_,chain);
    CommitDistributedLayerWaveTransaction(state,std::move(*transaction),transport,event);
    session->CompleteNative(std::move(*completion));
  }catch(...){session->MarkFailed();throw;}
  // Real-operation attribution only. Publication/session completion above are
  // already atomic; reporting cannot change their truthful completed status.
  std::array<std::uint64_t,7> counters{};
  std::array<double,5> times{MPI_Wtime()-started,import_seconds,export_seconds,0,0};
  for(const auto& b:blocks)if(b->gemm){
    counters[0]+=b->import_sent*sizeof(ScalapackComplex128);
    counters[1]+=b->export_sent*sizeof(ScalapackComplex128);
    counters[2]+=b->stats.remote_sent_values*sizeof(ScalapackComplex128);
    if(b->gemm->logical_rank()==0){counters[3]+=b->stats.gemm_calls;counters[4]+=b->stats.redistribution_passes;++counters[5];++counters[6];}
    times[3]+=b->stats.gemm_seconds;times[4]+=b->stats.redistribution_seconds;
  }
  std::array<std::uint64_t,7> totals{};std::array<double,5> maximum{};
  Mpi(MPI_Allreduce(counters.data(),totals.data(),7,MPI_UINT64_T,MPI_SUM,comm_));
  Mpi(MPI_Allreduce(times.data(),maximum.data(),5,MPI_DOUBLE,MPI_MAX,comm_));
  if(rank==0)std::fprintf(stdout,"[native-contained-layer] layer=%zu generation=%llu gemm_calls=%llu import_passes=%llu export_passes=%llu redistribution_passes=%llu import_numeric_bytes=%llu export_numeric_bytes=%llu redistribution_numeric_bytes=%llu max_rank_seconds=%.6f import_seconds=%.6f export_seconds=%.6f gemm_seconds=%.6f redistribution_seconds=%.6f\n",
      plan.layer_ordinal(),static_cast<unsigned long long>(state->state_generation()),
      static_cast<unsigned long long>(totals[3]),static_cast<unsigned long long>(totals[5]),static_cast<unsigned long long>(totals[6]),static_cast<unsigned long long>(totals[4]),
      static_cast<unsigned long long>(totals[0]),static_cast<unsigned long long>(totals[1]),static_cast<unsigned long long>(totals[2]),maximum[0],maximum[1],maximum[2],maximum[3],maximum[4]);
}
std::shared_ptr<distributed::NativeContainedLayerExecutor> BuildMpiNativeContainedLayerExecutor(MPI_Comm comm,const std::shared_ptr<local::MemoryLedger>& ledger,S frame,S tile,std::shared_ptr<NativeContainedGroupPolicy> policy){
  Require(comm!=MPI_COMM_NULL,"native layer communicator absent");Phase(comm,[&]{Require(ledger&&frame&&tile,"native layer factory options invalid");});
  std::shared_ptr<MpiNativeContainedLayer> result;
  Phase(comm,[&]{result=std::make_shared<MpiNativeContainedLayer>(ledger,frame,tile,std::move(policy));});
  result->Duplicate(comm);
  return result;
}
} // namespace sam::platform
