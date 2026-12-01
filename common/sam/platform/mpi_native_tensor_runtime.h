#ifndef SAM_PLATFORM_MPI_NATIVE_TENSOR_RUNTIME_H_
#define SAM_PLATFORM_MPI_NATIVE_TENSOR_RUNTIME_H_
#include "platform/mpi_native_contained_layer.h"
#include "platform/scalapack_native_tensor.h"
#include "platform/native_tensor_route_geometry.h"
#include "platform/local_threaded_scan.h"
#include "benchmark/native_operation_profile.h"
#include "benchmark/factor_stage_profile.h"
#include "distributed/collective_transport.h"
#include "local/local_errors.h"
#include <algorithm>
#include <climits>
#include <exception>
#include <map>
#include <numeric>
#include <sstream>
#include <optional>
namespace sam::platform {
class MpiNativeTensorRuntime;
struct NativeResidentBlockPlacement {
  std::vector<std::size_t> partition_widths,physical_site_ids,owners;
  std::array<std::size_t,2> grid{1,1};
  std::size_t tile=64,left_bound=1,right_bound=1,threads=0,nodes=0;
};
// Shared native storage machinery. No OBC state or topology is required.
// Every method below is world collective; borrowed payload readers are local.
namespace native_runtime {
using namespace distributed;
using S=std::size_t;
using N=ScalapackComplex128;
using U=std::uint64_t;
inline void Require(bool x,const char* message){if(!x)throw local::LocalInputError(message);}
inline S Mul(S a,S b){return local::CheckedMultiply({a,b});}
inline S Add(S a,S b){return local::CheckedAdd({a,b});}
inline int Int(S n){Require(n<=INT_MAX,"native resident MPI count exceeds LP64");return static_cast<int>(n);}
inline void Mpi(int e){if(e!=MPI_SUCCESS)throw local::InternalFault("native resident MPI failed");}
inline void Word(U& h,U n){for(unsigned b=0;b<64;b+=8){h^=(n>>b)&255;h*=UINT64_C(1099511628211);}}
struct Measure {double* value;double start;bool replace;explicit Measure(double* v,bool overwrite=false):value(v),start(v?MPI_Wtime():0),replace(overwrite){}~Measure(){if(value){const auto elapsed=MPI_Wtime()-start;if(replace)*value=elapsed;else *value+=elapsed;}}};
inline void Reduce(MPI_Comm comm,const void* input,void* output,int count,MPI_Datatype type,MPI_Op op,NativeTensorStatistics* stats=nullptr){const Measure measured(stats?&stats->redistribution_agreement_seconds:nullptr);if(stats)++stats->redistribution_agreement_calls;Mpi(MPI_Allreduce(input,output,count,type,op,comm));}
template<class F>void Phase(MPI_Comm comm,F body,NativeTensorStatistics* stats=nullptr){std::exception_ptr error;int bad=0,all=0;try{body();}catch(...){error=std::current_exception();bad=1;}Reduce(comm,&bad,&all,1,MPI_INT,MPI_MAX,stats);if(all){if(error)std::rethrow_exception(error);throw local::InternalFault("native resident peer preparation failed");}}
inline void Agree(MPI_Comm comm,U value,NativeTensorStatistics* stats=nullptr){std::array<U,2> in{value,~value},out{};Reduce(comm,in.data(),out.data(),2,MPI_UINT64_T,MPI_MIN,stats);Require(out[0]==~out[1],"native resident metadata disagrees");}
inline U LayoutHash(const NativeTensorLayout& l){U h=UINT64_C(14695981039346656037);for(const auto* v:{&l.extents,&l.row_axes,&l.column_axes}){Word(h,v->size());for(auto x:*v)Word(h,x);}Word(h,l.tile);return h?h:1;}
inline bool SameLayout(const NativeTensorLayout& a,const NativeTensorLayout& b){return a.extents==b.extents&&a.row_axes==b.row_axes&&a.column_axes==b.column_axes&&a.tile==b.tile;}
inline NativeTensorGateWindowPlan PlanWindow(const NativeTensorLayout& admitted,const std::vector<std::vector<S>>& gates,const NativeTensorLayout* left=nullptr,const NativeTensorLayout* right=nullptr,const NativeTensorLayout* terminal=nullptr,std::array<S,2> grid={1,1},S packed_frame=0,S exchange_frame=0,const NativeTensorGateWindowPlacement* destination=nullptr){
  const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeLayoutPlan);
  return PlanScalapackNativeGateWindowLayout(admitted,gates,left,right,terminal,grid,packed_frame,exchange_frame,destination);
}
// MPS low-bit-first factors need the same semantic axis relabeling in OBC
// and periodic merges. This changes metadata only, never numerical storage.
inline NativeTensorLayout PlanMpsMergeWindow(const NativeTensorLayout& left,
    const NativeTensorLayout& right,const NativeTensorLayout& admitted,
    std::vector<std::vector<S>> gates,std::optional<NativeTensorLayout> terminal,
    std::array<S,2> grid,S packed_frame,S exchange_frame,const NativeTensorGateWindowPlacement* destination=nullptr){
  if(gates.empty())return admitted;
  const S lbits=left.extents.size()-2,rbits=right.extents.size()-2;auto generic=admitted;
  const auto convert=[&](S axis){if(axis==0||axis==lbits+rbits+1)return axis;return axis<=rbits?lbits+axis:axis-rbits;};
  const auto restore=[&](S axis){if(axis==0||axis==lbits+rbits+1)return axis;return axis<=lbits?rbits+axis:axis-lbits;};
  for(auto* axes:{&generic.row_axes,&generic.column_axes})for(auto& axis:*axes)axis=convert(axis);
  if(terminal)for(auto* axes:{&terminal->row_axes,&terminal->column_axes})for(auto& axis:*axes)axis=convert(axis);
  for(auto& axes:gates)for(auto& axis:axes)axis=convert(axis);
  auto result=PlanWindow(generic,gates,&left,&right,terminal?&*terminal:nullptr,grid,packed_frame,exchange_frame,destination).layout;
  for(auto* axes:{&result.row_axes,&result.column_axes})for(auto& axis:*axes)axis=restore(axis);
  return result;
}
// Ring operations publish compiled plan progress, independently of the OBC
// zero-based current_layer_ counter. Nested routes inherit this scoped value.
class ScopedOperationProgress final {
 public:
  ScopedOperationProgress(std::optional<S>& slot,S progress) noexcept
      :slot_(slot),previous_(slot){slot_=progress;}
  ~ScopedOperationProgress() noexcept{slot_=previous_;}
  ScopedOperationProgress(const ScopedOperationProgress&)=delete;
  ScopedOperationProgress& operator=(const ScopedOperationProgress&)=delete;
 private:
  std::optional<S>& slot_;std::optional<S> previous_;
};
struct Group {
  // Optional additional-group cache charge. Preexisting native groups retain
  // their existing caller-owned admission; moment compute groups own this.
  std::optional<local::MemoryReservation> cache_memory;
  // A runtime-prepared descriptor cannot change after its collective proof.
  // Provider/communicator lifetime remains mutable and owned by this object.
  const std::vector<S> owners,order;
  const std::array<S,2> grid{};const S tile=0,threads=0,nodes=0;const U fingerprint=0;
  Group()=default;
  Group(const NativeResidentBlockPlacement& p,U hash):owners(p.owners),order(Order(p.owners.size())),
      grid(p.grid),tile(p.tile),threads(p.threads),nodes(p.nodes),fingerprint(hash?hash:1){}
  MPI_Comm comm=MPI_COMM_NULL;
  std::shared_ptr<NativeContainedGroupContext> policy;
  std::optional<MpiProviderAssemblyHandle<ScalapackNativeGemm>> assembly;
  std::optional<ScalapackNativeGemm> gemm;
  ~Group(){gemm.reset();assembly.reset();policy.reset();if(comm!=MPI_COMM_NULL)MPI_Comm_free(&comm);}
 private:
  friend class sam::platform::MpiNativeTensorRuntime;
  static std::vector<S> Order(S n){std::vector<S> result(n);std::iota(result.begin(),result.end(),0);return result;}
  U prepared_id_=0;
};
// Same cache key as GetGroup. A decimal size_t occupies at most digits10+1
// bytes. Fixed allowance covers Group, shared ownership and map node; provider
// State has its own exact ledger charge. No opaque MPI memory claim is made.
inline S GroupCacheMetadataBytes(S owners){
  static_assert(sizeof(Group)<=1024);
  return Add(2048,Add(Mul(Mul(2,owners),sizeof(S)),Mul(Add(owners,4),std::numeric_limits<S>::digits10+2)));
}
// Communication-only cache. Every world rank inserts in the same sequential
// payload-route order. Entries live until flow teardown; no owner gate uses them.
struct RoutingGroup {
  std::optional<local::MemoryReservation> memory;
  const std::vector<S> owners;
  const std::vector<int> world_to_rank;
  // Only runtime-owned immutable descriptors may populate this bounded memo.
  // Their lifetime covers every route entry; no tensor payload is retained.
  const Group* source=nullptr;
  const Group* target=nullptr;
  MPI_Comm comm=MPI_COMM_NULL;
  std::unique_ptr<RoutingGroup> next;
  RoutingGroup(const std::vector<S>& selected,S world):owners(selected),world_to_rank(Translation(selected,world)){}
  ~RoutingGroup(){if(comm!=MPI_COMM_NULL)MPI_Comm_free(&comm);}
 private:
  static std::vector<int> Translation(const std::vector<S>& owners,S world){std::vector<int> result(world,-1);for(S i=0;i<owners.size();++i)result[owners[i]]=Int(i);return result;}
};
// Keep the conservative native metadata planner's per-union allowance valid.
static_assert(sizeof(RoutingGroup)<=256&&sizeof(S)==8&&sizeof(int)==4);
struct Block { S id=0;std::vector<S> sites;NativeDistributedTensor tensor;std::shared_ptr<Group> group;bool private_storage=false; };
struct Entry{U index;N value;};
// Shape/permutation validation occurs once on entry; this mapper contains no
// payload probes and no per-value layout reconstruction.
inline S Canonical(const NativeTensorLayout& l,S row,S col){std::array<S,64> c{};for(S i=l.row_axes.size();i-->0;){const auto a=l.row_axes[i];c[a]=row%l.extents[a];row/=l.extents[a];}for(S i=l.column_axes.size();i-->0;){const auto a=l.column_axes[i];c[a]=col%l.extents[a];col/=l.extents[a];}S result=0;for(S a=0;a<l.extents.size();++a)result=result*l.extents[a]+c[a];return result;}
inline Entry ReadNative(const Block& b,const ScalapackLocalMatrixLayout& loc,S at){const auto& t=b.tensor;const S i=at%loc.local_rows,j=at/loc.local_rows,tile=t.matrix.tile;const S row=(i/tile*b.group->grid[0]+loc.process_row)*tile+i%tile,col=(j/tile*b.group->grid[1]+loc.process_column)*tile+j%tile;return {Canonical(t.layout,row,col),t.matrix.data[j*t.matrix.leading_dimension+i]};}
struct Destination {
  const Group& group;const NativeTensorLayout& layout;
  std::vector<S> lld;
  Destination(const Group& g,const NativeTensorLayout& l):group(g),layout(l){const auto shape=NativeTensorMatrixShape(l);lld.resize(g.owners.size());for(S p=0;p<g.owners.size();++p)lld[p]=BuildScalapackLocalMatrixLayout(shape,g.grid,{l.tile,l.tile},g.order,p).leading_dimension;Require(lld.capacity()<=g.owners.size(),"native destination metadata exceeds admission");}
  std::pair<S,S> operator()(S index)const{std::array<S,64> c{};for(S a=layout.extents.size();a-->0;){c[a]=index%layout.extents[a];index/=layout.extents[a];}S row=0,col=0;for(auto a:layout.row_axes)row=row*layout.extents[a]+c[a];for(auto a:layout.column_axes)col=col*layout.extents[a]+c[a];const S tile=layout.tile,slot=(row/tile%group.grid[0])*group.grid[1]+col/tile%group.grid[1],owner=group.order[slot];return {group.owners[owner],(col/(tile*group.grid[1])*tile+col%tile)*lld[owner]+row/(tile*group.grid[0])*tile+row%tile};}
};
struct EmptyRoutePreparation {void operator()()const noexcept{}};
// Independent mapping is opt-in for reentrant, repeatable read and destination
// callbacks over immutable inputs/metadata. They must not call MPI (including
// MPI_Wtime), observe callback ordering, or read storage aliased by writes.
// The probe, all-local path, prepare, and writes always stay on the caller.
enum class RouteMapping {kOrdered,kIndependent};

template<class Read,class DestinationFn>
void StageIndependentRouteMapping(S first,S take,S size,Read& read,DestinationFn& destination,
    const char* bad_rank,std::vector<Entry>& cached,std::vector<S>& owners){
  // Mapping does more work per entry than a scan. Use the existing frame
  // storage and give each worker a disjoint span of entries and owners.
  constexpr S grain=1024;
  detail::ForLocalRanges(take,grain,[&](S begin,S end,S){
    for(S at=begin;at<end;++at){
      auto e=read(first+at);const auto d=destination(e.index);
      Require(d.first<size,bad_rank);
      e.index=d.second;cached[at]=e;owners[at]=d.first;
    }
  });
}

struct BatchRouteResult {U sent=0,processed=0;};
// Fresh, uniquely addressed output ONLY. A batch is staged once, while its
// bounded receiver window may need several payload slices. Counts are known
// for the whole batch. Writes cannot influence any source read. On a local
// write failure drain the agreed schedule, then report it at the next batch
// boundary (or final agreement). Nothing is published on failure.
template<class Read,class DestinationFn,class Write,class Prepare>
BatchRouteResult RouteFreshBatches(MPI_Comm comm,const std::shared_ptr<local::MemoryLedger>& ledger,
    S count,U maximum,S legacy_frame,const NativeTensorRoutePlan& plan,Read read,
    DestinationFn destination,Write write,Prepare prepare,NativeTensorStatistics* stats,
    RouteMapping mapping=RouteMapping::kOrdered){
  int rank=0,size=0;Mpi(MPI_Comm_rank(comm,&rank));Mpi(MPI_Comm_size(comm,&size));
  // Lease precedes buffers so it outlives their allocations.
  std::optional<local::MemoryReservation> memory;
  std::vector<int> sends,receives,base,sc,so,rc,ro;
  std::vector<Entry> cached,out,in;std::vector<S> owners;
  const S capacity=std::min(plan.frame,count),receive=plan.receive_capacity;
  Phase(comm,[&]{const Measure measured(stats?&stats->redistribution_setup_seconds:nullptr);
    prepare();Require(plan.optimized&&receive>S(size),"native batch route window invalid");
    Int(Mul(plan.frame,sizeof(Entry)));Int(Mul(receive,sizeof(Entry)));
    memory.emplace(ledger->ReserveWorkspace(Add(Mul(S(size),7*sizeof(int)),Add(Mul(capacity,56),Mul(receive,24)))));
    for(auto* v:{&sends,&receives,&base,&sc,&so,&rc,&ro}){v->resize(size);Require(v->capacity()<=S(size),"native batch metadata exceeds admission");}
    cached.resize(capacity);owners.resize(capacity);out.resize(capacity);in.resize(receive);
    Require(cached.capacity()<=capacity&&owners.capacity()<=capacity&&out.capacity()<=capacity&&in.capacity()<=receive,
            "native batch payload exceeds admission");
  },stats);
  const auto ceil_div=[](U n,U d){return n/d+(n%d!=0);};
  const U old_frames=ceil_div(maximum,legacy_frame);U completed_frames=0;
  std::exception_ptr error;BatchRouteResult result;
  for(U start=0;start<maximum;){
    const S slots=S(std::min<U>(plan.frame,maximum-start));
    const S first=S(std::min<U>(start,count)),take=std::min(slots,count-first);
    S sn=0,rn=0;
    try{
      if(error)std::rethrow_exception(error);
      {const Measure measured(stats?&stats->redistribution_mapping_seconds:nullptr);
        std::fill(sends.begin(),sends.end(),0);
        if(mapping==RouteMapping::kIndependent){
          StageIndependentRouteMapping(first,take,S(size),read,destination,
              "native batch destination rank invalid",cached,owners);
          for(S at=0;at<take;++at)if(owners[at]!=S(rank))sends[owners[at]]+=sizeof(Entry);
        }else for(S at=0;at<take;++at){auto e=read(first+at);const auto d=destination(e.index);
          Require(d.first<S(size),"native batch destination rank invalid");
          e.index=d.second;cached[at]=e;owners[at]=d.first;
          if(d.first!=S(rank))sends[d.first]+=sizeof(Entry);
        }
        if(stats)stats->redistribution_coordinate_decodes+=take;
      }
      {const Measure measured(stats?&stats->redistribution_packing_seconds:nullptr);
        const Measure packed(stats?&stats->redistribution_send_pack_seconds:nullptr);
        for(S p=0;p<S(size);++p){base[p]=Int(sn);so[p]=base[p];sn=Add(sn,S(sends[p]));}
        Int(sn);
        for(S at=0;at<take;++at)if(owners[at]!=S(rank)){
          const S p=owners[at];out[S(so[p])/sizeof(Entry)]=cached[at];so[p]+=sizeof(Entry);
        }
      }
    }catch(...){error=std::current_exception();std::fill(sends.begin(),sends.end(),-1);}
    {const Measure measured(stats?&stats->redistribution_communication_seconds:nullptr);
      const Measure exchange(stats?&stats->redistribution_counts_exchange_seconds:nullptr);
      if(stats)++stats->redistribution_counts_exchange_calls;
      Mpi(MPI_Alltoall(sends.data(),1,MPI_INT,receives.data(),1,MPI_INT,comm));}
    std::array<U,2> local{0,1},common{};
    try{
      if(error)std::rethrow_exception(error);
      for(S p=0;p<S(size);++p){Require(receives[p]>=0&&receives[p]%sizeof(Entry)==0&&
          S(receives[p])/sizeof(Entry)<=plan.frame,"native batch receive count invalid");rn=Add(rn,S(receives[p])/sizeof(Entry));}
      // At most one rounded entry per peer, even when all peers concentrate.
      local[1]=rn<=receive?1:ceil_div(rn,receive-S(size));
    }catch(...){error=std::current_exception();local[0]=1;}
    Reduce(comm,local.data(),common.data(),2,MPI_UINT64_T,MPI_MAX,stats);
    if(common[0]){if(error)std::rethrow_exception(error);throw local::InternalFault("native batch peer preparation failed");}
    const U rounds=common[1],remaining=maximum-start-slots;
    // Use actual demand, not a favorable assumed receiver distribution. This
    // invariant also bounds cumulative tail rounding across accepted batches.
    if(rounds>old_frames-completed_frames||
       ceil_div(remaining,legacy_frame)>old_frames-completed_frames-rounds){
      result.processed=start;return result;
    }
    // The complete schedule is agreed and buffers are already allocated. The
    // arithmetic below is bounded by validated per-peer totals / LP64 window.
    const auto slice=[](U n,U k,U parts){const U q=n/parts,r=n%parts;
      return std::pair<U,U>{q*k+std::min(k,r),q+(k<r?1:0)};};
    try{const Measure measured(stats?&stats->redistribution_mapping_seconds:nullptr);
      for(S at=0;at<take;++at)if(owners[at]==S(rank)){
        write(cached[at].index,cached[at].value);if(stats)++stats->local_repacked_values;
      }
    }catch(...){error=std::current_exception();}
    for(U k=0;k<rounds;++k){
      S incoming=0;
      for(S p=0;p<S(size);++p){
        const auto a=slice(U(sends[p])/sizeof(Entry),k,rounds),b=slice(U(receives[p])/sizeof(Entry),k,rounds);
        sc[p]=int(a.second*sizeof(Entry));so[p]=base[p]+int(a.first*sizeof(Entry));
        rc[p]=int(b.second*sizeof(Entry));ro[p]=int(incoming*sizeof(Entry));incoming+=S(b.second);
      }
      Entry dummy{};
      {const Measure measured(stats?&stats->redistribution_communication_seconds:nullptr);
        const Measure exchange(stats?&stats->redistribution_payload_exchange_seconds:nullptr);
        if(stats){++stats->redistribution_payload_exchange_calls;++stats->redistribution_frames;}
        Mpi(MPI_Alltoallv(out.empty()?&dummy:out.data(),sc.data(),so.data(),MPI_BYTE,
                         in.data(),rc.data(),ro.data(),MPI_BYTE,comm));}
      if(!error)try{
        const Measure measured(stats?&stats->redistribution_packing_seconds:nullptr);
        const Measure apply(stats?&stats->redistribution_receive_apply_seconds:nullptr);
        for(S at=0;at<incoming;++at)write(in[at].index,in[at].value);
      }catch(...){error=std::current_exception();}
    }
    completed_frames+=rounds;result.sent+=sn/sizeof(Entry);start+=slots;result.processed=start;
    if(stats){stats->remote_sent_values+=sn/sizeof(Entry);stats->remote_received_values+=rn;
      stats->redistribution_wire_sent_bytes+=sn;stats->redistribution_wire_received_bytes+=rn*sizeof(Entry);}
  }
  Phase(comm,[&]{if(error)std::rethrow_exception(error);},stats);
  return result;
}
// All callbacks (read/destination/write/prepare) operate on local storage only:
// no MPI calls or cross-rank synchronization. Previous-frame local writes finish
// before the next read, including aliases. After a peer failure, healthy ranks
// may prepare one more local frame; no next payload or successful route escapes.
template<class Read,class DestinationFn,class Write,class Prepare=EmptyRoutePreparation>
U Route(MPI_Comm world,const std::shared_ptr<local::MemoryLedger>& ledger,S count,S frame,Read read,DestinationFn destination,Write write,NativeTensorStatistics* stats=nullptr,bool measure_total=true,S source_owners=0,Prepare prepare={},NativeTensorRoutePlan fresh_batch={},RouteMapping mapping=RouteMapping::kOrdered){
  const Measure total(stats&&measure_total?&stats->redistribution_seconds:nullptr);
  const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeRedistribution,false);
  if(stats){stats->route_detail_available=true;stats->owner_exchange_detail_available=true;}
  int rank=0,size=0;{const Measure measured(stats?&stats->redistribution_setup_seconds:nullptr);Mpi(MPI_Comm_rank(world,&rank));Mpi(MPI_Comm_size(world,&size));}
  int remote=0,any=0;Phase(world,[&]{const Measure measured(stats?&stats->redistribution_mapping_seconds:nullptr);Require(frame>0,"native route frame must be positive");for(S i=0;i<count;++i)if(destination(read(i).index).first!=S(rank)){remote=1;break;}},stats);
  Reduce(world,&remote,&any,1,MPI_INT,MPI_MAX,stats);
  if(!any){Phase(world,[&]{const Measure measured(stats?&stats->redistribution_mapping_seconds:nullptr);for(S i=0;i<count;++i){const auto e=read(i);write(destination(e.index).second,e.value);}},stats);if(stats){++stats->redistribution_passes;stats->local_repacked_values+=count;stats->redistribution_coordinate_decodes+=count;}return 0;}
  U maximum=count;Reduce(world,MPI_IN_PLACE,&maximum,1,MPI_UINT64_T,MPI_MAX,stats);
  S source_offset=0;U prefix_sent=0;bool prepared=false;
  if(fresh_batch.optimized){
    const auto batch=RouteFreshBatches(world,ledger,count,maximum,frame,fresh_batch,read,destination,write,prepare,stats,mapping);
    if(batch.processed==maximum){if(stats)++stats->redistribution_passes;return batch.sent*sizeof(N);}
    // Buffers of the rejected batch have been released. Source remains intact;
    // the conservative engine resumes only the unprocessed global suffix.
    source_offset=S(std::min<U>(batch.processed,count));count-=source_offset;
    maximum-=batch.processed;prefix_sent=batch.sent;prepared=true;
  }
  std::vector<int> sends,receives,so,ro,cursor;std::vector<Entry> cached;std::vector<S> owners;std::optional<local::MemoryReservation> metadata;U sent=prefix_sent;
  Phase(world,[&]{const Measure measured(stats?&stats->redistribution_setup_seconds:nullptr);if(!prepared)prepare();Int(Mul(Mul(frame,source_owners?source_owners:S(size)),sizeof(Entry)));const auto capacity=std::min(frame,count);metadata.emplace(ledger->ReserveWorkspace(Add(Mul(S(size),5*sizeof(int)),Mul(capacity,sizeof(Entry)+sizeof(S)))));sends.resize(size);receives.resize(size);so.resize(size);ro.resize(size);cursor.resize(size);cached.resize(capacity);owners.resize(capacity);Require(cached.capacity()<=capacity&&owners.capacity()<=capacity,"native route cache exceeds admission");for(const auto* v:{&sends,&receives,&so,&ro,&cursor})Require(v->capacity()<=S(size),"native route metadata exceeds admission");},stats);
  struct PayloadFrame {
    // Destroy payload allocations before releasing their ledger charge.
    std::optional<local::MemoryReservation> memory;
    std::vector<Entry> out,in;
    S source_values=0;
  };
  std::optional<PayloadFrame> pending;
  const auto finish=[&]{
    if(!pending)return;
    {const Measure measured(stats?&stats->redistribution_packing_seconds:nullptr);
      const Measure receive_apply(stats?&stats->redistribution_receive_apply_seconds:nullptr);
      for(const auto& e:pending->in)write(e.index,e.value);}
    sent+=pending->out.size();
    if(stats){++stats->redistribution_frames;stats->redistribution_coordinate_decodes+=pending->source_values;stats->remote_sent_values+=pending->out.size();stats->remote_received_values+=pending->in.size();stats->redistribution_wire_sent_bytes+=pending->out.size()*sizeof(Entry);stats->redistribution_wire_received_bytes+=pending->in.size()*sizeof(Entry);}
    pending.reset();
  };
  for(U start=0;start<maximum;start+=std::min<U>(frame,maximum-start)){const S first=std::min<U>(start,count),last=first+std::min(frame,count-first);
    std::exception_ptr error;
    try{
      // Callbacks access local storage: preserve previous writes before next
      // reads, including aliases, and release the old buffers before either
      // callback allocations or the next frame's payload admission.
      finish();
      const Measure measured(stats?&stats->redistribution_mapping_seconds:nullptr);
      std::fill(sends.begin(),sends.end(),0);
      if(mapping==RouteMapping::kIndependent){
        StageIndependentRouteMapping(source_offset+first,last-first,S(size),read,destination,
            "native route destination rank invalid",cached,owners);
        for(S at=0;at<last-first;++at){
          const auto owner=owners[at];const auto& e=cached[at];
          if(owner==S(rank)){write(e.index,e.value);if(stats)++stats->local_repacked_values;}
          else sends[owner]+=sizeof(Entry);
        }
      }else for(S at=first;at<last;++at){auto e=read(source_offset+at);const auto d=destination(e.index);Require(d.first<S(size),"native route destination rank invalid");e.index=d.second;cached[at-first]=e;owners[at-first]=d.first;if(d.first==S(rank)){write(d.second,e.value);if(stats)++stats->local_repacked_values;}else sends[d.first]+=sizeof(Entry);}
    }catch(...){
      error=std::current_exception();pending.reset();
      // A sentinel is count-exchange DATA, never an MPI payload count. Every
      // peer sees it before the retained allocation/packing failure agreement.
      std::fill(sends.begin(),sends.end(),-1);
    }
    {const Measure measured(stats?&stats->redistribution_communication_seconds:nullptr);const Measure exchange(stats?&stats->redistribution_counts_exchange_seconds:nullptr);if(stats)++stats->redistribution_counts_exchange_calls;Mpi(MPI_Alltoall(sends.data(),1,MPI_INT,receives.data(),1,MPI_INT,world));}
    Phase(world,[&]{
      if(error)std::rethrow_exception(error);
      if(std::find(receives.begin(),receives.end(),-1)!=receives.end())throw local::InternalFault("native resident peer preparation failed");
      const Measure measured(stats?&stats->redistribution_packing_seconds:nullptr);const Measure send_pack(stats?&stats->redistribution_send_pack_seconds:nullptr);
      S sn=0,rn=0;for(S p=0;p<S(size);++p){Require(receives[p]>=0&&receives[p]%sizeof(Entry)==0&&S(receives[p])/sizeof(Entry)<=frame,"native route receive frame invalid");so[p]=Int(sn);ro[p]=Int(rn);sn=Add(sn,S(sends[p]));rn=Add(rn,S(receives[p]));}Int(sn);Int(rn);Require(rn/sizeof(Entry)<=Mul(frame,source_owners?source_owners:S(size)),"native route concentrated receive bound exceeded");
      pending.emplace();pending->source_values=last-first;
      pending->memory.emplace(ledger->ReserveWorkspace(Add(sn,rn)));
      auto& out=pending->out;auto& in=pending->in;
      out.resize(sn/sizeof(Entry));in.resize(rn/sizeof(Entry));Require(out.capacity()<=sn/sizeof(Entry)&&in.capacity()<=rn/sizeof(Entry),"native route payload exceeds admission");cursor=so;for(S at=0;at<last-first;++at){const auto owner=owners[at];if(owner!=S(rank)){out[S(cursor[owner])/sizeof(Entry)]=cached[at];cursor[owner]+=sizeof(Entry);}}
    },stats);
    const auto& out=pending->out;auto& in=pending->in;
    Entry dummy{};{const Measure measured(stats?&stats->redistribution_communication_seconds:nullptr);const Measure exchange(stats?&stats->redistribution_payload_exchange_seconds:nullptr);if(stats)++stats->redistribution_payload_exchange_calls;Mpi(MPI_Alltoallv(out.empty()?&dummy:out.data(),sends.data(),so.data(),MPI_BYTE,in.empty()?&dummy:in.data(),receives.data(),ro.data(),MPI_BYTE,world));}
  }
  // There is no following counts exchange to carry a final receive failure.
  Phase(world,finish,stats);
  if(stats)++stats->redistribution_passes;
  return sent*sizeof(N);
}
} // namespace native_runtime
struct NativeTensorRuntimeLimits {std::size_t frame_elements=4096,planned_peak_bytes=0,admitted_route_workspace_bytes=0;};
class MpiNativeTensorRuntime {
 public:
  using Block=native_runtime::Block;
  using Group=native_runtime::Group;
  using RoutingGroup=native_runtime::RoutingGroup;
  MpiNativeTensorRuntime(std::shared_ptr<local::MemoryLedger>,NativeTensorRuntimeLimits,
      std::shared_ptr<NativeContainedGroupPolicy> = nullptr);
  MpiNativeTensorRuntime(const MpiNativeTensorRuntime&)=delete;
  MpiNativeTensorRuntime& operator=(const MpiNativeTensorRuntime&)=delete;
  virtual ~MpiNativeTensorRuntime();
  void Duplicate(MPI_Comm);
  std::shared_ptr<Group> GetGroup(const NativeResidentBlockPlacement&,distributed::CollectiveTransport* = nullptr,bool charge_cache=false);
  std::shared_ptr<Group> GetGroup(const NativeResidentBlockPlacement& p,distributed::CollectiveTransport& t){return GetGroup(p,&t);}
  // Local identity check only; a prepared handle already passed this runtime's
  // finite policy and provider binding. Never infer authority from its fields.
  bool OwnsGroup(const std::shared_ptr<Group>& group)const noexcept{
    if(!group)return false;
    for(const auto& entry:groups_)if(entry.second==group)return true;
    return false;
  }
  std::size_t prepared_group_count()const noexcept{return groups_.size();}
  // World collective, synchronous owner-to-owner payload route. The callbacks
  // remain caller-owned and must be local: no MPI/cross-rank synchronization.
  // A peer failure may allow healthy ranks to prepare one more local frame,
  // but no next payload or successful return. destination() returns WORLD ranks; only the cached
  // sorted owner union enters Route. Its coordinated errors are agreed with
  // WORLD spectators before return. No communicator or callback escapes.
  template<class Read,class Target,class Write>
  void RouteOwnerPayload(const Group& source,const Group& target,std::size_t count,
      std::size_t frame,Read read,Target destination,Write write,
      NativeTensorStatistics* stats=nullptr){
    using namespace native_runtime;
    const Measure total(stats?&stats->redistribution_seconds:nullptr);
    if(stats)stats->route_detail_available=true;
    auto& routing=GetRoutingGroup(source,target,stats);
    // Members already publish Route's stage. Spectators need their own local
    // boundary, without nesting/counting the member kernel twice.
    std::optional<benchmark::ScopedFactorStage> spectator_timing;
    if(routing.comm==MPI_COMM_NULL)spectator_timing.emplace(benchmark::FactorStage::kNativeRedistribution,false);
    Phase(world_,[&]{
      if(routing.comm==MPI_COMM_NULL){Require(!count,"native route spectator has source payload");return;}
      Route(routing.comm,ledger_,count,frame,read,[&](S at){
        auto d=destination(at);
        Require(d.first<routing.world_to_rank.size()&&routing.world_to_rank[d.first]>=0,
                "native route destination outside union");
        d.first=S(routing.world_to_rank[d.first]);return d;
      },write,stats,false);
    },stats);
    // A pass is one logical route on every world rank. Payload/frame counters
    // remain local to the ranks that actually participated.
    if(stats&&routing.comm==MPI_COMM_NULL)++stats->redistribution_passes;
  }
  Block Allocate(const Block&,std::shared_ptr<Group>,const NativeTensorLayout&,NativeTensorStatistics* = nullptr);
  Block Transfer(const Block&,std::shared_ptr<Group>,const NativeTensorLayout&);
  // Selected physical configurations, each weighted by its right spectrum once.
  Block ExtractPhysicalPanel(const Block&,std::size_t first,std::size_t count,
      const std::vector<double>& right_lambda,NativeTensorStatistics* = nullptr);
  // Direct selected-panel route to a caller-authorized compute group. The
  // physical identities and right spectrum come from the immutable source.
  Block ExtractPhysicalPanel(const Block&,std::size_t first,std::size_t count,
      const std::vector<double>& right_lambda,std::shared_ptr<Group> target,
      NativeTensorStatistics* = nullptr);
  Block Clone(const Block&);
  Block PrivateInput(const Block&,std::shared_ptr<Group>,const NativeTensorLayout&);
  MPI_Comm communicator()const noexcept{return world_;}
  std::size_t rank()const noexcept{return rank_;}
  std::size_t size()const noexcept{return size_;}
  const std::shared_ptr<local::MemoryLedger>& ledger()const noexcept{return ledger_;}
 protected:
  benchmark::NativeOperationMetadata Operation(const char*,const Block&,std::size_t,const NativeTensorLayout&)const;
  MPI_Comm world_=MPI_COMM_NULL;std::size_t size_=0,rank_=0;
  std::shared_ptr<local::MemoryLedger> ledger_;
  NativeTensorRuntimeLimits limits_;
  std::shared_ptr<NativeContainedGroupPolicy> policy_;
  std::uint64_t route_bytes_=0;std::size_t current_layer_=0,route_ordinal_=0;
  std::optional<std::size_t> operation_progress_;
 private:
  RoutingGroup& GetRoutingGroup(const Group&,const Group&,NativeTensorStatistics*);
  std::map<std::string,std::shared_ptr<Group>> groups_;
  std::unique_ptr<RoutingGroup> routing_groups_;
};
} // namespace sam::platform
#endif
