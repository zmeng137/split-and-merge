#include "platform/mpi_measurement_backend.h"
#include "platform/mpi_mps_overlap.h"
#include "platform/scalapack_native_tensor.h"
#include "platform/native_measurement_panel.h"
#include "distributed/leased_buffer.h"
#include "local/local_errors.h"
#include "sam_lingsheng/thread_policy.h"
#include "sam_lingsheng/resource_plan.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <exception>
#include <limits>
#include <numeric>
#include <optional>
#include <utility>
#if defined(_OPENMP)
#include <omp.h>
#endif

namespace sam::platform {
// Private capability: every packed/changed input is checked by this adapter;
// completed GEMM outputs retain the library wrapper's output finite check.
struct NativeMeasurementGemmValidation {
  static void Multiply(const ScalapackNativeGemm& session,NativeGemmOperation aop,
      NativeGemmOperation bop,ScalapackComplex128 alpha,const NativeGemmMatrixView& a,
      const NativeGemmMatrixView& b,ScalapackComplex128 beta,const NativeGemmMatrixView& c,
      NativeGemmStatistics* statistics) {
    session.MultiplyRegularPanelsImpl(aop,bop,alpha,a,b,beta,c,{},statistics,nullptr,true);
  }
};
namespace {
using S=std::size_t;
using C=sam::Complex;
using N=ScalapackComplex128;
using Tensor=NativeDistributedTensor;
using Op=NativeGemmOperation;
using Query=measurement::ContractionQuery;
template<class T> using Buffer=distributed::LeasedBuffer<T>;
constexpr S safety=16384;
S Mul(S a,S b){return local::CheckedMultiply({a,b});}
S Add(S a,S b){return local::CheckedAdd({a,b});}
void Need(bool ok,const char* why){if(!ok)throw local::LocalInputError(why);}
int Int(S x){Need(x<=INT_MAX,"measurement exceeds LP64 bound");return static_cast<int>(x);}
void Mpi(int code){if(code!=MPI_SUCCESS)throw local::InternalFault("measurement backend MPI failed");}
C Complex(N z){return {z.real,z.imag};}
N Native(C z){return {z.real(),z.imag()};}
void Finite(C z){if(!std::isfinite(z.real())||!std::isfinite(z.imag()))throw local::NumericalFailure("measurement backend nonfinite value");}
template<class F> void CollectivePhase(MPI_Comm comm,F body){
  std::exception_ptr error;int code=0,all=0;
  try{body();}catch(const std::bad_alloc&){code=1;error=std::current_exception();}
  catch(const local::ResourceLimit&){code=1;error=std::current_exception();}
  catch(const local::NumericalFailure&){code=2;error=std::current_exception();}
  catch(...){code=3;error=std::current_exception();}
  Mpi(MPI_Allreduce(&code,&all,1,MPI_INT,MPI_MAX,comm));
  if(!all)return;
  if(error)std::rethrow_exception(error);
  if(all==1)throw local::ResourceLimit("measurement backend peer allocation failed");
  if(all==2)throw local::NumericalFailure("measurement backend peer nonfinite result");
  throw local::LocalInputError("measurement backend peer preparation failed");
}
S LocalCount(S n,S tile,S coordinate,S processes){
  const S blocks=n/tile,tail=n%tile;
  return (blocks/processes+(coordinate<blocks%processes))*tile+
      (coordinate==blocks%processes?tail:0);
}
struct Entry {std::uint64_t offset,destination;N value;};
static_assert(sizeof(Entry)==32,"measurement routing ABI differs");
struct Shape {S l,d,r,id;};
NativeTensorLayout Layout(std::array<S,3> shape,bool flat,S tile){
  return {{shape[0],shape[1],shape[2]},flat?std::vector<S>{1,0}:std::vector<S>{0},
      flat?std::vector<S>{2}:std::vector<S>{1,2},tile};
}

class Backend final:public measurement::TransferBackend {
 public:
  Backend(MPI_Comm comm,const distributed::DistributedBlockMps& state,
      std::shared_ptr<local::MemoryLedger> ledger,S threads,
      measurement::TransferProgressSink progress)
      :comm_(comm),state_(state),ledger_(std::move(ledger)),threads_(threads),
       progress_(std::move(progress)),generation_(state.state_generation()),
       fingerprint_(state.storage_fingerprint()) {}
  void Initialize(){
    int rank=0,size=0;Mpi(MPI_Comm_rank(comm_,&rank));Mpi(MPI_Comm_size(comm_,&size));
    rank_=S(rank);world_=S(size);
    Phase(comm_,[&]{Need(ledger_&&threads_&&threads_<=INT_MAX&&state_.formal_bound(),"measurement backend binding invalid");
      Need(state_.logical_rank()==rank_&&state_.world_size()==world_,"measurement backend rank binding invalid");
      session_memory_.emplace(ledger_->ReserveWorkspace(Mul(Add(world_,1),sizeof(std::shared_ptr<ScalapackNativeGemm>))));
      sessions_.resize(Add(world_,1));
    });
    const int enabled=progress_?1:0;const std::array<int,2> local{enabled,-enabled};std::array<int,2> common{};
    Mpi(MPI_Allreduce(local.data(),common.data(),2,MPI_INT,MPI_MIN,comm_));
    Need(common[0]==-common[1],"measurement progress sink presence differs across ranks");
  }
  bool IsBound(const distributed::DistributedBlockMps& state,
      const std::shared_ptr<local::MemoryLedger>& ledger)const noexcept override {
    return &state==&state_&&ledger==ledger_&&state.state_generation()==generation_&&state.storage_fingerprint()==fingerprint_;
  }
  S observed_packing_threads()const noexcept override{return observed_;}
  measurement::TransferBackendStatistics statistics()const noexcept override{return stats_;}
  measurement::TransferBackendWorkspace WorkspaceFloor()const override {return Floor(false);}
  measurement::TransferBackendWorkspace FixedWorkspaceFloor()const override {return Floor(true);}
  measurement::TransferBackendWorkspace Floor(bool query)const {
    measurement::TransferBackendWorkspace result;
    for(const auto& block:state_.partition_identity()->ordered_blocks()){
      S l=0,r=0;
      if(state_.native_storage()){
        const auto& blocks=state_.native_storage()->blocks();const auto it=std::find_if(blocks.begin(),blocks.end(),[&](const auto& b){return b.block_id==block.block_id;});
        Need(it!=blocks.end(),"measurement workspace native block missing");l=it->canonical_shape[0];r=it->canonical_shape[2];
      }else{const auto it=std::find_if(state_.manifest().begin(),state_.manifest().end(),[&](const auto& b){return b.block_id()==block.block_id;});
        Need(it!=state_.manifest().end(),"measurement workspace block missing");l=it->global_shape().extents()[0];r=it->global_shape().extents()[2];}
      result.fixed_bytes=std::max(result.fixed_bytes,Add(Base(l,r),Mul(512,Mul(l,r))));
      result.per_shot_bytes=std::max(result.per_shot_bytes,Add(Add(Mul(64,l),Mul(128,r)),query?Add(QueryCache(l,r),Mul(sizeof(N),Mul(l,r))):512));
    }return result;
  }
  std::vector<std::vector<C>> ContractBlock(S,S,const std::vector<const Query*>&,
      const std::vector<const std::vector<C>*>&,S,const std::vector<S>&)override;
  std::vector<C> ContractRight(S,S,const std::vector<C>&)override;
  std::vector<C> ConditionalWeights(S,S,S,const std::vector<C>&,const std::vector<C>*,S)override;
  bool SupportsStreamingWeights()const noexcept override{return true;}
  void StreamConditionalWeights(S,S,S,const std::vector<C>&,const std::vector<C>*,S,
      const measurement::ConditionalWeightSink&)override;
  bool SupportsRowSampling(S block)const override {
    if(state_.native_storage())return state_.native_storage()->blocks().at(block).canonical_shape[2]==1;
    const auto id=state_.partition_identity()->ordered_blocks().at(block).block_id;
    const auto it=std::find_if(state_.manifest().begin(),state_.manifest().end(),[&](const auto& b){return b.block_id()==id;});
    return it!=state_.manifest().end()&&it->global_shape().extents().at(2)==1;
  }
  measurement::ConditionalChoices SampleRows(S,S,S,const std::vector<C>&,
      const std::vector<C>*,const std::vector<S>&,const std::vector<double>&,
      measurement::ConditionalCdfPolicy,S)override;
  void RecordCdfThreads(S actual)override{stats_.cdf_threads_max=std::max<std::uint64_t>(stats_.cdf_threads_max,actual);}
  void SetSamplingContext(S begin,S shots,S rows)override{
    sampling_begin_=begin;sampling_shots_=shots;sampling_rows_=rows;
    stats_.shared_prefix_rows+=shots-rows;
  }
  std::vector<C> AdvancePrefixes(S,S,const std::vector<S>&,const std::vector<C>&,S)override;
  C CrossOverlap(Backend& ket);
 private:
  std::vector<C> ConditionalWeightsImpl(S,S,S,const std::vector<C>&,const std::vector<C>*,S,
      const measurement::ConditionalWeightSink*);
  MPI_Comm comm_;
  const distributed::DistributedBlockMps& state_;
  std::shared_ptr<local::MemoryLedger> ledger_;
  S threads_,rank_=0,world_=0,observed_=1;
  measurement::TransferProgressSink progress_;
  std::uint64_t generation_,fingerprint_;
  std::optional<local::MemoryReservation> session_memory_;
  std::vector<std::shared_ptr<ScalapackNativeGemm>> sessions_;
  measurement::TransferBackendStatistics stats_;
  measurement::TransferProgress event_;
  Shape shape_{};
  S active_threads_=1,sampling_begin_=0,sampling_shots_=0,sampling_rows_=0;
  std::exception_ptr progress_error_;
  template<class F> void Phase(MPI_Comm comm,F body){
    CollectivePhase(comm,[&]{
      if(progress_error_){auto error=std::exchange(progress_error_,{});std::rethrow_exception(error);}
      body();
      if(progress_error_){auto error=std::exchange(progress_error_,{});std::rethrow_exception(error);}
    });
  }
  static S QueryCache(S l,S r){return Add(Mul(sizeof(N),Add(Mul(l,l),Mul(r,r))),3*sizeof(Tensor)+3*sizeof(C)+7*sizeof(S));}
  S Base(S l,S r)const{return Add(Mul(64,Add(Mul(l,l),Mul(r,r))),Add(safety*4,Mul(world_,256)));}
  std::unique_ptr<lingsheng::ScopedThreadPolicy> SamplingPolicy(S threads){
    std::unique_ptr<lingsheng::ScopedThreadPolicy> result;
    Phase(comm_,[&]{Need(threads&&threads<=threads_,"measurement sampling threads exceed configured capacity");
      if(threads!=threads_){
#if defined(SAM_LOCAL_MATH_BACKEND_KML) && SAM_LOCAL_MATH_BACKEND_KML == 1
        result=lingsheng::ApplyThreadPolicy(lingsheng::BlasThreadApi::kKml,threads);
#else
        result=lingsheng::ApplyThreadPolicy(lingsheng::BlasThreadApi::kOpenBlas,threads);
#endif
      }
    });return result;
  }
  Shape Begin(S block,S owner,const char* stage,S requested_threads=0,S batch_begin=0,S query_id=0){
    Phase(comm_,[&]{Need(IsBound(state_,ledger_)&&owner<world_,"measurement backend stale binding/owner");
      const auto& blocks=state_.partition_identity()->ordered_blocks();Need(block<blocks.size(),"measurement block outside state");
      const S id=blocks[block].block_id;
      if(state_.native_storage()){const auto& b=state_.native_storage()->blocks().at(block);shape_={b.canonical_shape[0],b.canonical_shape[1],b.canonical_shape[2],id};}
      else{auto it=std::find_if(state_.manifest().begin(),state_.manifest().end(),[&](const auto& s){return s.block_id()==id;});Need(it!=state_.manifest().end(),"measurement block missing");const auto& e=it->global_shape().extents();Need(e.size()==3,"measurement tensor must have three canonical axes");shape_={e[0],e[1],e[2],id};}
      Need(shape_.l&&shape_.d&&shape_.r,"measurement empty shape");Int(shape_.l);Int(shape_.r);
      Need(shape_.d==local::CheckedPowerOfTwo(blocks[block].physical_site_ids.size()),"measurement physical extent differs");
      if(block<state_.bonds().size())Need(state_.bonds()[block].singular_values().size()==shape_.r,"measurement Schmidt extent differs");
      observed_=1;active_threads_=requested_threads?requested_threads:threads_;event_={};event_.stage=stage;event_.block=block;event_.shape={shape_.l,shape_.d,shape_.r};event_.configured_threads=active_threads_;event_.batch_begin=batch_begin;event_.query_id=query_id;
    });
    if(requested_threads){event_.batch_begin=sampling_begin_;event_.sampling_shots=sampling_shots_;event_.sampling_rows=sampling_rows_;}
    Emit("begin");return shape_;
  }
  void Emit(const char* phase){
    if(!progress_||progress_error_)return;
    try{event_.phase=phase;event_.totals=stats_;event_.observed_packing_threads=observed_;progress_(event_);}
    catch(...){progress_error_=std::current_exception();}
  }
  double Weight(S block,S right)const{return block<state_.bonds().size()?state_.bonds()[block].singular_values()[right]:1.0;}
  std::pair<S,C> Map(S block,S physical,const std::vector<measurement::SiteOperator>& ops)const{
    C coefficient{1,0};const auto& sites=state_.partition_identity()->ordered_blocks()[block].physical_site_ids;
    for(const auto& op:ops){const auto found=std::find(sites.begin(),sites.end(),op.site_id);if(found==sites.end())continue;
      const S bit=S(found-sites.begin()),value=(physical>>bit)&1;
      switch(op.op){case measurement::LocalSpinOp::kIdentity:break;
      case measurement::LocalSpinOp::kSx:physical^=S(1)<<bit;coefficient*=0.5;break;
      case measurement::LocalSpinOp::kSy:physical^=S(1)<<bit;coefficient*=value?C(0,-0.5):C(0,0.5);break;
      case measurement::LocalSpinOp::kSz:coefficient*=value?-0.5:0.5;break;}
    }return {physical,coefficient};
  }
  struct PhysicalAction {S flip=0,sign=0;C coefficient{1,0};};
  PhysicalAction Compile(S block,const std::vector<measurement::SiteOperator>& ops)const{
    const auto zero=Map(block,0,ops);PhysicalAction result{zero.first,0,zero.second};
    const auto& sites=state_.partition_identity()->ordered_blocks()[block].physical_site_ids;
    for(const auto& op:ops){
      if(op.op!=measurement::LocalSpinOp::kSy&&op.op!=measurement::LocalSpinOp::kSz)continue;
      const auto found=std::find(sites.begin(),sites.end(),op.site_id);
      if(found!=sites.end())result.sign^=S(1)<<S(found-sites.begin());
    }
    return result;
  }
  static double Sign(S physical,S mask){
    S bits=physical&mask;bool odd=false;while(bits){odd=!odd;bits&=bits-1;}return odd?-1.0:1.0;
  }
  std::array<S,2> Grid(S m,S n,S k)const{
    S best=1;long double cost=std::numeric_limits<long double>::infinity();
    for(S rows=1;rows<=world_;++rows){
      if(world_%rows==0){
        const S cols=world_/rows;
        const auto ceil=[](S a,S b){return a/b+(a%b!=0);};
        const long double mr=ceil(m,rows),nc=ceil(n,cols),kr=ceil(k,rows),kc=ceil(k,cols);
        const long double candidate=mr*kc+kr*nc+mr*nc+static_cast<long double>(k)*(mr+nc);
        if(candidate<cost){cost=candidate;best=rows;}
      }
    }
    return {best,world_/best};
  }
  ScalapackNativeGemm& Session(std::array<S,2> grid){
    if(sessions_[grid[0]])return *sessions_[grid[0]];
    std::optional<Buffer<S>> order;
    Phase(comm_,[&]{order.emplace(ledger_,world_,local::MemoryKind::kWorkspace);std::iota(order->begin(),order->end(),0);});
    auto assembly=BuildScalapackNativeGemmForAssembly(comm_,grid,order->values(),ledger_,safety);
    std::shared_ptr<ScalapackNativeGemm> session;
    Phase(comm_,[&]{session=std::make_shared<ScalapackNativeGemm>(assembly.TakeBackend());});
    sessions_[grid[0]]=std::move(session);return *sessions_[grid[0]];
  }
  Tensor Allocate(const ScalapackNativeGemm& session,const NativeTensorLayout& layout){return AllocateScalapackNativeTensor(session,layout,comm_);}
  Tensor Matrix(const ScalapackNativeGemm& session,S rows,S columns,S tile){NativeTensorLayout layout;Phase(comm_,[&]{layout={{rows,columns},{0},{1},tile};});return Allocate(session,layout);}
  Tensor Tensor3(const ScalapackNativeGemm& session,std::array<S,3> shape,bool flat,S tile){NativeTensorLayout layout;Phase(comm_,[&]{layout=Layout(shape,flat,tile);});return Allocate(session,layout);}
  S KernelTile(std::array<S,2> grid,S m,S n,S k)const{
    lingsheng::PlannedTask task;task.process_rows=grid[0];task.process_cols=grid[1];
    return S(lingsheng::SelectRuntimeMatrixTile(task,32,m,n,k,true));
  }
  S Panel(S batch,S additional_fixed=0,S cached_inputs=0){
    std::uint64_t local_bytes=0,bytes=0;S base=0,unit=0,lp=0;
    Phase(comm_,[&]{const auto h=ledger_->available_headroom();local_bytes=std::min(h.available_resident_bytes,h.available_workspace_bytes);if(h.available_total_bytes)local_bytes=std::min<std::uint64_t>(local_bytes,*h.available_total_bytes);
      base=Add(Add(Base(shape_.l,shape_.r),Mul(64,Mul(batch,shape_.l))),additional_fixed);
      unit=Add(Add(Mul(512,Mul(shape_.l,shape_.r)),Mul(128,Mul(batch,shape_.r))),Mul(sizeof(N),Mul(cached_inputs,Mul(shape_.l,shape_.r))));
      lp=std::min<S>({S(INT_MAX)/shape_.l,S(INT_MAX)/shape_.r,S(INT_MAX)/std::max<S>(1,batch)});
    });
    Mpi(MPI_Allreduce(&local_bytes,&bytes,1,MPI_UINT64_T,MPI_MIN,comm_));
    S maximum=0;Phase(comm_,[&]{if(bytes<=base||lp==0)throw local::ResourceLimit("measurement panel minimum exceeds admitted headroom/LP64");maximum=std::min<S>({shape_.d,lp,S((bytes-base)/unit)});if(!maximum)throw local::ResourceLimit("measurement panel minimum exceeds admitted headroom");});
    S panel=1;while(panel<=maximum/2)panel*=2;event_.panel_count=shape_.d/panel;return panel;
  }
  Entry Destination(const ScalapackNativeGemm& session,const Tensor& tensor,S row,S column,C value)const{
    const auto grid=session.grid();const S tile=tensor.layout.tile,pr=row/tile%grid[0],pc=column/tile%grid[1];
    const S lr=row/(tile*grid[0])*tile+row%tile,lc=column/(tile*grid[1])*tile+column%tile;
    const S ld=std::max<S>(1,LocalCount(tensor.matrix.global_shape[0],tile,pr,grid[0]));
    return {lc*ld+lr,pr*grid[1]+pc,Native(value)};
  }
  // Keep both fields initialized: GCC 13 -O2 diagnoses the unused payload
  // of an empty optional when this synchronous routing template is inlined.
  struct RouteDestination {
    S rank;
    bool single;
    RouteDestination(std::nullopt_t=std::nullopt):rank(0),single(false){}
    RouteDestination(S owner):rank(owner),single(true){}
  };
  template<class Fill,class Apply> void Route(S count,Fill fill,Apply apply,bool end=false,
      RouteDestination single_destination={}){
    std::uint64_t maximum_count=0,minimum_bytes=UINT64_MAX;
    std::optional<Buffer<Entry>> entries,send;std::optional<Buffer<int>> metadata;
    std::optional<Buffer<std::uint64_t>> routing;
    std::array<std::uint64_t,2> local{};
    Phase(comm_,[&]{metadata.emplace(ledger_,Mul(world_,5),local::MemoryKind::kWorkspace);
      routing.emplace(ledger_,Mul(world_,2),local::MemoryKind::kWorkspace);
      const auto h=ledger_->available_headroom();local={count,h.available_workspace_bytes};
      if(h.available_total_bytes)local[1]=std::min<std::uint64_t>(local[1],*h.available_total_bytes);
    });
    // Actual senders bound receive fan-in. Ranks with no source still participate
    // as receivers, but must not reduce the frame by the full world size.
    Mpi(MPI_Allgather(local.data(),2,MPI_UINT64_T,routing->data(),2,MPI_UINT64_T,comm_));
    S active=0,single_source=0;
    for(S r=0;r<world_;++r){const auto n=(*routing)[2*r];active+=n!=0;
      if(n)single_source=r;
      maximum_count=std::max(maximum_count,n);minimum_bytes=std::min(minimum_bytes,(*routing)[2*r+1]);}
    if(!maximum_count)return;
    S frame=0;
    Phase(comm_,[&]{const S per_entry=Mul(Add(active,2),sizeof(Entry));
      frame=std::min<S>({S(maximum_count),S(INT_MAX)/Mul(active,sizeof(Entry)),S(minimum_bytes/per_entry)});
      if(!frame)throw local::ResourceLimit("measurement routing frame exceeds live headroom");
      entries.emplace(ledger_,std::min(frame,count),local::MemoryKind::kWorkspace);
      send.emplace(ledger_,std::min(frame,count),local::MemoryKind::kWorkspace);
    });
    for(S begin=0;begin<S(maximum_count);){const S n=begin<count?std::min(frame,count-begin):0;
      const bool last=std::min(frame,S(maximum_count)-begin)==S(maximum_count)-begin;
      ++stats_.route_frames;
      const double pack_start=MPI_Wtime();
      int* sc=metadata->data();int* rc=sc+world_;int* sd=rc+world_;int* rd=sd+world_;int* cursor=rd+world_;
      Phase(comm_,[&]{
        std::fill(metadata->begin(),metadata->end(),0);fill(begin,n,entries->data());
        for(S i=0;i<n;++i){const auto& e=(*entries)[i];
          Need(e.destination<world_,"measurement route destination invalid");
          Need(!single_destination.single||e.destination==single_destination.rank,"measurement single-destination route differs");
          Finite(Complex(e.value));
          if(e.destination==rank_){apply(S(e.offset),Complex(e.value));++stats_.local_routed_values;}
          else sc[S(e.destination)]+=int(sizeof(Entry));
        }
        S bytes=0;
        for(S p=0;p<world_;++p){sd[p]=Int(bytes);cursor[p]=Int(bytes/sizeof(Entry));bytes+=S(sc[p]);}
        for(S i=0;i<n;++i){const auto& e=(*entries)[i];if(e.destination!=rank_)(*send)[S(cursor[S(e.destination)]++)]=e;}
        if(world_==1){stats_.pack_seconds+=MPI_Wtime()-pack_start;if(end&&last)Emit("end");}
      });
      if(world_>1)stats_.pack_seconds+=MPI_Wtime()-pack_start;
      if(world_==1){begin+=std::min(frame,S(maximum_count)-begin);continue;}
      const double communication_start=MPI_Wtime();
      // Preserve the same payload and exception boundaries. The source-count
      // exchange already identifies fan-out; Export supplies its known owner.
      // Sparse personalized Alltoallv serializes badly on some site MPIs.
      if(single_destination.single){
        Mpi(MPI_Gather(sc+single_destination.rank,1,MPI_INT,rc,1,MPI_INT,Int(single_destination.rank),comm_));
      }else if(active==1){
        Mpi(MPI_Scatter(sc,1,MPI_INT,rc+single_source,1,MPI_INT,Int(single_source),comm_));
      }else{
        Mpi(MPI_Alltoall(sc,1,MPI_INT,rc,1,MPI_INT,comm_));
      }
      std::optional<Buffer<Entry>> receive;
      Phase(comm_,[&]{S ns=0,nr=0;for(S p=0;p<world_;++p){Need(sc[p]>=0&&rc[p]>=0&&rc[p]%sizeof(Entry)==0,"measurement route count invalid");sd[p]=Int(ns);rd[p]=Int(nr);ns=Add(ns,S(sc[p]));nr=Add(nr,S(rc[p]));if(p!=rank_)stats_.remote_sent_bytes+=S(sc[p]);}Int(nr);receive.emplace(ledger_,nr/sizeof(Entry),local::MemoryKind::kWorkspace);});
      Entry dummy{};
      const void* sent=send->empty()?&dummy:send->data();
      void* received=receive->empty()?&dummy:receive->data();
      if(single_destination.single){
        Mpi(MPI_Gatherv(sent,sc[single_destination.rank],MPI_BYTE,received,rc,rd,MPI_BYTE,Int(single_destination.rank),comm_));
        ++stats_.gather_route_frames;
      }else if(active==1){
        Mpi(MPI_Scatterv(sent,sc,sd,MPI_BYTE,received,rc[single_source],MPI_BYTE,Int(single_source),comm_));
        ++stats_.scatter_route_frames;
      }else{
        Mpi(MPI_Alltoallv(sent,sc,sd,MPI_BYTE,received,rc,rd,MPI_BYTE,comm_));
      }
      stats_.communication_seconds+=MPI_Wtime()-communication_start;
      Phase(comm_,[&]{for(const auto& e:*receive)apply(S(e.offset),Complex(e.value));if(end&&last)Emit("end");});
      begin+=std::min(frame,S(maximum_count)-begin);
    }
  }
  Tensor Boundary(const ScalapackNativeGemm& session,const std::vector<C>& values,S owner,S rows,S columns,S tile){
    Phase(comm_,[&]{Need(rank_!=owner||values.size()==Mul(rows,columns),"measurement owner boundary shape differs");});
    auto result=Matrix(session,rows,columns,tile);
    Route(rank_==owner?values.size():0,[&](S begin,S n,Entry* out){for(S at=0;at<n;++at){const S index=begin+at;out[at]=Destination(session,result,index/columns,index%columns,values[index]);}},
      [&](S offset,C z){Need(offset<result.matrix.storage_elements,"measurement boundary route outside allocation");result.matrix.data[offset]=Native(z);});
    ++stats_.boundary_imports;return result;
  }
  template<class Consume> S VisitSource(S,S start,S count,S flip,bool read,Consume consume,S offset=0,S maximum=std::numeric_limits<S>::max()){
    S visited=0;const S source_begin=(start^flip)&~(count-1),source_end=source_begin+count;
    if(!state_.native_storage()){
      for(const auto& shard:state_.local_shards()){
        if(shard.logical().block_id()==shape_.id){
          const auto& begin=shard.logical().logical_range().begin();const auto& ext=shard.logical().logical_range().extent();
          const S first=std::max(source_begin,begin[1]),last=std::min(source_end,begin[1]+ext[1]);
          if(last<=first)continue;
          const S shard_count=Mul(Mul(ext[0],last-first),ext[2]);
          const S skip=std::min(offset,shard_count);offset-=skip;
          const S take=std::min(maximum,shard_count-skip);maximum-=take;
          if(read){int actual=1;
#if defined(_OPENMP)
            const int desired=take<16384?1:Int(active_threads_);
#pragma omp parallel num_threads(desired) reduction(max:actual)
            {
              actual=omp_get_num_threads();
#pragma omp for schedule(static)
#endif
              for(S at=skip;at<skip+take;++at){const S j=at%ext[2],p=first+at/ext[2]%(last-first),i=at/(ext[2]*(last-first));
                const S index=((begin[0]+i)*shape_.d+p)*shape_.r+begin[2]+j;
                consume(visited+at-skip,index,shard.payload()[(i*ext[1]+p-begin[1])*ext[2]+j]);
              }
#if defined(_OPENMP)
            }
#endif
            observed_=std::max(observed_,S(actual));
          }
          visited=Add(visited,take);
        }
      }
      return visited;
    }
    throw local::InternalFault("native measurement source requires bounded cursor");
  }
  Tensor Import(ScalapackNativeGemm& session,S block,S start,S count,bool flat,S tile,
      S flip=0){
    auto result=Tensor3(session,{shape_.l,count,shape_.r},flat,tile);S local_count=0;
    std::optional<local::MemoryReservation> plan_memory;
    std::optional<NativeMeasurementPanelPlan> plan;
    std::optional<NativeMeasurementPanelPlan::Cursor> cursor;
    Phase(comm_,[&]{
      if(state_.native_storage()){
        const auto& metadata=state_.native_storage()->blocks()[block];
        plan_memory.emplace(ledger_->ReserveWorkspace(NativeMeasurementPanelPlan::MetadataBytes(metadata)));
        plan.emplace(metadata,rank_,(start^flip)&~(count-1),count);local_count=plan->local_value_count();cursor.emplace(plan->MakeCursor());
      }else local_count=VisitSource(block,start,count,flip,false,[](S,S,C){});
    });
    Route(local_count,[&](S begin,S n,Entry* out){S at=0;
      const auto consume=[&](S output_index,S index,C z){const S j=index%shape_.r,p=index/shape_.r%shape_.d,i=index/(shape_.r*shape_.d),mapped=(p^flip)-start;
        z*=Weight(block,j);
        out[output_index]=Destination(session,result,flat?mapped*shape_.l+i:i,flat?j:mapped*shape_.r+j,z);
      };
      if(cursor){
        std::array<NativeMeasurementPanelEntry,256> indices{};
        std::array<distributed::DistributedNativeCanonicalValue,256> values{};
        while(at<n){const S take=std::min<S>(indices.size(),n-at);
          for(S i=0;i<take;++i)Need(cursor->Next(indices[i]),"native measurement cursor ended early");
          for(S first=0;first<take;){S last=first+1;while(last<take&&indices[last].local_ordinal==indices[last-1].local_ordinal+1)++last;
            state_.native_storage()->ReadLocalCanonicalValues(block,indices[first].local_ordinal,last-first,values.data()+first);first=last;
          }
          for(S i=0;i<take;++i)consume(at+i,indices[i].canonical_index,values[i].value);
          at+=take;
        }
      }else at=VisitSource(block,start,count,flip,true,consume,begin,n);
      Need(at==n,"measurement source count changed");},
      [&](S offset,C z){Need(offset<result.matrix.storage_elements,"measurement source route outside allocation");result.matrix.data[offset]=Native(z);});
    stats_.imported_values+=local_count;return result;
  }
  Tensor Reshape(ScalapackNativeGemm& from,const Tensor& input,ScalapackNativeGemm& to,bool flat,S tile=0){
    NativeTensorLayout layout;Phase(comm_,[&]{layout=Layout({input.layout.extents[0],input.layout.extents[1],input.layout.extents[2]},flat,tile?tile:input.layout.tile);});
    if(&from==&to&&input.layout.tile==layout.tile&&input.layout.row_axes==layout.row_axes&&input.layout.column_axes==layout.column_axes){Tensor alias;Phase(comm_,[&]{alias=input;});return alias;}
    S frame=0;Phase(comm_,[&]{const auto h=ledger_->available_headroom();S bytes=h.available_workspace_bytes;
      const S target=Mul(to.LocalLayout(NativeTensorMatrixShape(layout),layout.tile).storage_elements,sizeof(N));
      if(h.available_total_bytes)bytes=std::min(bytes,*h.available_total_bytes>target?*h.available_total_bytes-target:0);
      const S fixed=Add(safety,Mul(world_,sizeof(S)+5*sizeof(int)));
      if(bytes<=fixed)throw local::ResourceLimit("measurement NEXT routing has no headroom");
      frame=std::min<S>(S(INT_MAX)/Mul(world_,24),(bytes-fixed)/Mul(32,Add(world_,2)));
      if(!frame)throw local::ResourceLimit("measurement NEXT routing frame exceeds headroom");
    });
    NativeTensorStatistics detail;auto result=RedistributeScalapackNativeTensor(from,input,to,layout,comm_,frame,&detail);
    stats_.redistribution_frames+=detail.redistribution_frames;
    stats_.layout_changes+=detail.redistribution_passes;stats_.remote_sent_bytes+=detail.redistribution_wire_sent_bytes;stats_.communication_seconds+=detail.redistribution_communication_seconds;stats_.pack_seconds+=detail.redistribution_packing_seconds;
    return result;
  }
  // A low-bit flip stays within this physical panel. Route its distributed
  // entries directly instead of reading the original MPS owners a second time.
  Tensor PermutePanel(ScalapackNativeGemm& session,const Tensor& input,S flip){
    auto result=Allocate(session,input.layout);
    const auto loc=session.LocalLayout(input.matrix.global_shape,input.layout.tile);
    const auto grid=session.grid();const S tile=input.layout.tile;
    Route(Mul(loc.local_rows,loc.local_columns),[&](S begin,S n,Entry* out){
      for(S at=0;at<n;++at){const S index=begin+at,i=index%loc.local_rows,j=index/loc.local_rows;
        const S row=(i/tile*grid[0]+loc.process_row)*tile+i%tile;
        const S column=(j/tile*grid[1]+loc.process_column)*tile+j%tile;
        const bool flat=input.layout.row_axes.size()==2;
        const S target_row=flat?((row/shape_.l)^flip)*shape_.l+row%shape_.l:row;
        const S target_column=flat?column:((column/shape_.r)^flip)*shape_.r+column%shape_.r;
        out[at]=Destination(session,result,target_row,target_column,
            Complex(input.matrix.data[j*input.matrix.leading_dimension+i]));
      }
    },[&](S offset,C value){Need(offset<result.matrix.storage_elements,"measurement permutation outside allocation");result.matrix.data[offset]=Native(value);});
    return result;
  }
  template<class Scale> Tensor Transform(ScalapackNativeGemm& session,const Tensor& input,Scale scale){
    auto result=Allocate(session,input.layout);const auto loc=session.LocalLayout(input.matrix.global_shape,input.layout.tile);
    const auto grid=session.grid();const S tile=input.layout.tile;int bad=0,actual=1;
    const double began=MPI_Wtime();
    Phase(comm_,[&]{
#if defined(_OPENMP)
      const int desired=Mul(loc.local_rows,loc.local_columns)<16384?1:Int(active_threads_);
#pragma omp parallel num_threads(desired) reduction(|:bad) reduction(max:actual)
      {
        actual=omp_get_num_threads();
#pragma omp for collapse(2) schedule(static)
#endif
        for(S j=0;j<loc.local_columns;++j)for(S i=0;i<loc.local_rows;++i){
          const S row=(i/tile*grid[0]+loc.process_row)*tile+i%tile,column=(j/tile*grid[1]+loc.process_column)*tile+j%tile;
          const C z=Complex(input.matrix.data[j*input.matrix.leading_dimension+i])*scale(row,column);
          bad|=!std::isfinite(z.real())||!std::isfinite(z.imag());result.matrix.data[j*result.matrix.leading_dimension+i]=Native(z);
        }
#if defined(_OPENMP)
      }
#endif
      if(bad)throw local::NumericalFailure("measurement packing produced nonfinite value");
    });observed_=std::max(observed_,S(actual));stats_.pack_seconds+=MPI_Wtime()-began;return result;
  }
  void Gemm(ScalapackNativeGemm& session,Op aop,Op bop,const Tensor& a,const Tensor& b,Tensor& c,bool accumulate=false,C alpha=C(1)){
    event_.gemm_shape={c.matrix.shape[0],c.matrix.shape[1],aop==Op::kNoTranspose?a.matrix.shape[1]:a.matrix.shape[0]};
    event_.gemm_tiles={a.matrix.tile,b.matrix.tile,c.matrix.tile};event_.gemm_grid=session.grid();
    Emit("kernel_begin");const double begin=MPI_Wtime();NativeGemmStatistics details;
    NativeMeasurementGemmValidation::Multiply(session,aop,bop,Native(alpha),a.matrix,b.matrix,{accumulate?1.0:0.0,0},c.matrix,&details);
    stats_.pzgemm_calls+=details.calls;
    stats_.gemm_preparation_seconds+=details.preparation_seconds;stats_.gemm_protocol_seconds+=details.protocol_seconds;
    stats_.gemm_finite_seconds+=details.finite_seconds;stats_.gemm_library_seconds+=details.library_seconds;
    stats_.gemm_protocol_collectives+=details.protocol_collectives;stats_.gemm_finite_collectives+=details.finite_collectives;stats_.kernel_seconds+=MPI_Wtime()-begin;Emit("kernel_end");
  }
  C LocalTerminalDot(ScalapackNativeGemm& session,const Tensor& a,const Tensor& b,S start,S sign){
    const double began=MPI_Wtime();double real=0,imag=0;int actual=1;
    Phase(comm_,[&]{
      Need(a.matrix.global_shape==b.matrix.global_shape&&a.layout.tile==b.layout.tile,
          "terminal inner product layout differs");
      const auto loc=session.LocalLayout(a.matrix.global_shape,a.layout.tile);
      const auto grid=session.grid();const S tile=a.layout.tile;
#if defined(_OPENMP)
      const int desired=Mul(loc.local_rows,loc.local_columns)<16384?1:Int(active_threads_);
#pragma omp parallel num_threads(desired) reduction(+:real,imag) reduction(max:actual)
      {
        actual=omp_get_num_threads();
#pragma omp for collapse(2) schedule(static)
#endif
        for(S j=0;j<loc.local_columns;++j)for(S i=0;i<loc.local_rows;++i){
          const S physical=(j/tile*grid[1]+loc.process_column)*tile+j%tile;
          const C z=std::conj(Complex(a.matrix.data[j*a.matrix.leading_dimension+i]))*
              Complex(b.matrix.data[j*b.matrix.leading_dimension+i])*Sign(start+physical,sign);
          real+=z.real();imag+=z.imag();
        }
#if defined(_OPENMP)
      }
#endif
      Finite(C(real,imag));
    });
    observed_=std::max(observed_,S(actual));++stats_.local_dot_calls;
    stats_.local_contraction_seconds+=MPI_Wtime()-began;return {real,imag};
  }
  template<class Consume> void Export(ScalapackNativeGemm& session,const Tensor& input,S owner,Consume consume,bool end=false){
    const auto loc=session.LocalLayout(input.matrix.global_shape,input.layout.tile);const auto grid=session.grid();const S tile=input.layout.tile;
    ++stats_.boundary_exports;
    Route(Mul(loc.local_rows,loc.local_columns),[&](S begin,S n,Entry* out){for(S at=0;at<n;++at){const S index=begin+at,i=index%loc.local_rows,j=index/loc.local_rows;const S row=(i/tile*grid[0]+loc.process_row)*tile+i%tile,col=(j/tile*grid[1]+loc.process_column)*tile+j%tile;
      out[at]={row*input.matrix.shape[1]+col,owner,input.matrix.data[j*input.matrix.leading_dimension+i]};}},[&](S index,C z){Need(rank_==owner,"measurement output reached wrong owner");Finite(z);consume(index,z);},end,owner);
  }
  template<class Selected,class Consume> void SelectedProducts(S block,S owner,S batch,
      const std::vector<C>& prefixes,Selected selected,Consume consume,
      const std::vector<S>* query_ids=nullptr,bool end_stage=true){
    std::optional<Buffer<S>> order;
    Phase(comm_,[&]{order.emplace(ledger_,batch,local::MemoryKind::kWorkspace);
      std::iota(order->begin(),order->end(),0);
      std::sort(order->begin(),order->end(),[&](S a,S b){return selected(a)==selected(b)?a<b:selected(a)<selected(b);});
    });
    event_.panel_count=0;
    for(S i=0;i<batch;++i)event_.panel_count+=i==0||selected((*order)[i])!=selected((*order)[i-1]);
    S group=0;
    for(S begin=0;begin<batch;){S end=begin+1;const S physical=selected((*order)[begin]);
      while(end<batch&&selected((*order)[end])==physical)++end;
      const S count=end-begin;event_.panel=group++;event_.query=(*order)[begin];
      if(query_ids)event_.query_id=(*query_ids)[event_.query];
      const auto grid=Grid(count,shape_.r,shape_.l);event_.process_grid=grid;event_.next_grid=grid;
      auto& session=Session(grid);const S tile=KernelTile(grid,count,shape_.r,shape_.l);
      auto prefix=Matrix(session,count,shape_.l,tile);
      Route(rank_==owner?Mul(count,shape_.l):0,[&](S first,S n,Entry* out){
        for(S at=0;at<n;++at){const S index=first+at;
          out[at]=Destination(session,prefix,index/shape_.l,index%shape_.l,
              prefixes[(*order)[begin+index/shape_.l]*shape_.l+index%shape_.l]);}
      },[&](S offset,C z){Need(offset<prefix.matrix.storage_elements,"group prefix route outside allocation");prefix.matrix.data[offset]=Native(z);});
      ++stats_.boundary_imports;++stats_.panels;stats_.selected_prefix_rows+=count;Emit("panel");
      auto a=Import(session,block,physical,1,false,KernelTile(grid,shape_.l,shape_.r,shape_.l));
      auto result=Matrix(session,count,shape_.r,tile);
      Gemm(session,Op::kNoTranspose,Op::kNoTranspose,prefix,a,result);
      Export(session,result,owner,[&](S index,C z){consume((*order)[begin+index/shape_.r]*shape_.r+index%shape_.r,z);},end_stage&&end==batch);
      begin=end;
    }
  }
};

C Backend::CrossOverlap(Backend& ket){
  S largest=1;
  Phase(comm_,[&]{
    Need(ledger_==ket.ledger_&&ledger_==state_.memory_ledger()&&ledger_==ket.state_.memory_ledger(),
        "cross overlap requires the states' shared memory ledger");
    const auto& a=state_.partition_identity()->ordered_blocks();
    const auto& b=ket.state_.partition_identity()->ordered_blocks();
    Need(!a.empty()&&a.size()==b.size(),"cross overlap physical partition differs");
    for(S block=0;block<a.size();++block)
      Need(a[block].physical_site_ids==b[block].physical_site_ids,
          "cross overlap requires identical ordered physical blocks");
    const auto maximum=[&](const distributed::DistributedBlockMps& state){
      if(state.native_storage())for(const auto& block:state.native_storage()->blocks())
        largest=std::max({largest,block.canonical_shape[0],block.canonical_shape[2]});
      else for(const auto& shard:state.manifest()){
        const auto& ext=shard.global_shape().extents();
        Need(ext.size()==3,"cross overlap tensor axes invalid");
        largest=std::max({largest,ext[0],ext[2]});
      }
    };maximum(state_);maximum(ket.state_);Int(largest);
  });
  // One reusable BLACS grid keeps every inter-block environment distributed.
  const auto grid=Grid(largest,largest,largest);
  auto& session=Session(grid);const S tile=KernelTile(grid,largest,largest,largest);
  std::vector<C> initial;Phase(comm_,[&]{if(rank_==0)initial.emplace_back(1);});
  auto environment=Boundary(session,initial,0,1,1,tile);
  const S blocks=state_.partition_identity()->ordered_blocks().size();
  for(S block=0;block<blocks;++block){
    const auto a=Begin(block,0,"cross_overlap"),b=ket.Begin(block,0,"cross_overlap_ket");
    Phase(comm_,[&]{Need(a.d==b.d&&environment.matrix.shape==std::array<S,2>{a.l,b.l},
        "cross overlap bond/physical shape differs");
      Need(block+1<blocks||(a.r==1&&b.r==1),"cross overlap final bond is not scalar");
    });
    auto output=Matrix(session,a.r,b.r,tile);
    std::uint64_t available=0,common=0;S unit=0,limit=0;
    Phase(comm_,[&]{
      const auto h=ledger_->available_headroom();
      available=std::min(h.available_workspace_bytes,h.available_resident_bytes);
      if(h.available_total_bytes)available=std::min<std::uint64_t>(available,*h.available_total_bytes);
      unit=Mul(128,Add(Add(Mul(a.l,a.r),Mul(b.l,b.r)),Mul(a.l,b.r)));
      limit=std::min<S>({a.d,S(INT_MAX)/a.l,S(INT_MAX)/b.l,S(INT_MAX)/a.r,S(INT_MAX)/b.r});
    });
    Mpi(MPI_Allreduce(&available,&common,1,MPI_UINT64_T,MPI_MIN,comm_));
    S panel=1;
    Phase(comm_,[&]{const S fixed=Add(safety*8,Mul(world_,256));
      if(common<=fixed)throw local::ResourceLimit("cross overlap has no panel headroom");
      const S maximum=std::min<S>(limit,S((common-fixed)/unit));
      if(!maximum)throw local::ResourceLimit("cross overlap minimum panel exceeds memory/LP64 limit");
      while(panel<=maximum/2)panel*=2;
      event_.panel_count=a.d/panel;event_.process_grid=grid;event_.next_grid=grid;
    });
    for(S start=0;start<a.d;start+=panel){
      event_.panel=start/panel;++stats_.panels;Emit("panel");
      auto left=Import(session,block,start,panel,true,tile);
      auto right=ket.Import(session,block,start,panel,false,tile);
      // Imports on the second read-only binding belong to this contraction's
      // same progress record, including its explicit communication and packing.
      stats_.imported_values+=ket.stats_.imported_values;
      stats_.route_frames+=ket.stats_.route_frames;
      stats_.scatter_route_frames+=ket.stats_.scatter_route_frames;
      stats_.gather_route_frames+=ket.stats_.gather_route_frames;
      stats_.remote_sent_bytes+=ket.stats_.remote_sent_bytes;
      stats_.local_routed_values+=ket.stats_.local_routed_values;
      stats_.pack_seconds+=ket.stats_.pack_seconds;
      stats_.communication_seconds+=ket.stats_.communication_seconds;
      observed_=std::max(observed_,ket.observed_);ket.stats_={};
      auto weighted=Tensor3(session,{a.l,panel,b.r},false,tile);
      Gemm(session,Op::kNoTranspose,Op::kNoTranspose,environment,right,weighted);
      auto flat=Reshape(session,weighted,session,true,tile);
      Gemm(session,Op::kConjugateTranspose,Op::kNoTranspose,left,flat,output,start!=0);
    }
    environment=std::move(output);if(block+1<blocks)Emit("end");
  }
  C result{};
  Export(session,environment,0,[&](S index,C z){Need(index==0,"cross overlap terminal is not scalar");result=z;},true);
  Mpi(MPI_Bcast(&result,1,MPI_CXX_DOUBLE_COMPLEX,0,comm_));
  Finite(result);return result;
}

std::vector<std::vector<C>> Backend::ContractBlock(S block,S owner,const std::vector<const Query*>& queries,
    const std::vector<const std::vector<C>*>& left,S batch_begin,const std::vector<S>& query_ids){
  const auto s=Begin(block,owner,"expectation",0,batch_begin,query_ids.empty()?0:query_ids.front());std::vector<std::vector<C>> output;
  Phase(comm_,[&]{Need(!queries.empty()&&left.size()==queries.size()&&query_ids.size()==queries.size(),"measurement query batch invalid");event_.batch_begin=batch_begin;output.resize(queries.size());
    for(S q=0;q<queries.size();++q){Need(queries[q]&&left[q],"measurement query is null");const bool expectation=queries[q]->kind==Query::Kind::kExpectation;
      Need(rank_!=owner||left[q]->size()==(expectation?Mul(s.l,s.l):s.l),"measurement owner boundary shape differs");
      if(expectation&&s.l==1&&rank_==owner)Finite((*left[q])[0]);
      if(!expectation)Need(queries[q]->physical_indices.size()>block&&queries[q]->physical_indices[block]<s.d,"measurement amplitude physical index invalid");
      if(rank_==owner)output[q].resize(expectation?Mul(s.r,s.r):s.r);}
  });
  const bool expectations=std::any_of(queries.begin(),queries.end(),[](const Query* q){return q->kind==Query::Kind::kExpectation;});
  if(!expectations){
    std::optional<Buffer<C>> prefixes;
    Phase(comm_,[&]{prefixes.emplace(ledger_,rank_==owner?Mul(queries.size(),s.l):0,local::MemoryKind::kWorkspace);
      if(rank_==owner)for(S q=0;q<queries.size();++q)std::copy(left[q]->begin(),left[q]->end(),prefixes->begin()+q*s.l);});
    // Caller query cache admission covers this small owner prefix staging.
    SelectedProducts(block,owner,queries.size(),prefixes->values(),[&](S q){return queries[q]->physical_indices[block];},
      [&](S index,C z){output[index/s.r][index%s.r]=z;},&query_ids);
    return output;
  }
  // Selected amplitudes need only their selected slices, not a full expectation
  // panel. Keep their work from imposing a scalar-row layout on the Gram path.
  const S amplitude_count=S(std::count_if(queries.begin(),queries.end(),
      [](const Query* q){return q->kind==Query::Kind::kAmplitude;}));
  if(amplitude_count){
    std::optional<Buffer<C>> prefixes;
    std::optional<Buffer<S>> indices,ids;
    Phase(comm_,[&]{
      prefixes.emplace(ledger_,rank_==owner?Mul(amplitude_count,s.l):0,local::MemoryKind::kWorkspace);
      indices.emplace(ledger_,amplitude_count,local::MemoryKind::kWorkspace);
      ids.emplace(ledger_,amplitude_count,local::MemoryKind::kWorkspace);
      S at=0;
      for(S q=0;q<queries.size();++q)if(queries[q]->kind==Query::Kind::kAmplitude){
        (*indices)[at]=q;(*ids)[at]=query_ids[q];
        if(rank_==owner)std::copy(left[q]->begin(),left[q]->end(),prefixes->begin()+at*s.l);
        ++at;
      }
    });
    SelectedProducts(block,owner,amplitude_count,prefixes->values(),
        [&](S q){return queries[(*indices)[q]]->physical_indices[block];},
        [&](S index,C z){output[(*indices)[index/s.r]][index%s.r]=z;},&ids->values(),false);
  }
  // Physical panels are shared by every expectation query in this batch.
  S cache_bytes=0;Phase(comm_,[&]{cache_bytes=Mul(queries.size(),QueryCache(s.l,s.r));});
  // Two source panels and their consumer views may coexist during an orbit.
  const S panel=Panel(queries.size(),cache_bytes,Add(s.l==1?0:queries.size(),4));
  const bool terminal=s.r==1,direct_flat=s.l==1&&!terminal;
  const auto first_grid=direct_flat?Grid(s.r,s.r,Mul(panel,s.l)):Grid(s.l,Mul(panel,s.r),s.l);
  const auto next_grid=terminal?first_grid:Grid(s.r,s.r,Mul(panel,s.l));
  const S tile=direct_flat?KernelTile(next_grid,s.r,s.r,Mul(panel,s.l)):KernelTile(first_grid,s.l,Mul(panel,s.r),s.l);
  const S next_tile=terminal?tile:KernelTile(next_grid,s.r,s.r,Mul(panel,s.l));
  event_.process_grid=first_grid;event_.next_grid=next_grid;
  auto& first=Session(first_grid);auto& next=Session(next_grid);
  std::optional<Buffer<Tensor>> environments,results,weighted;
  std::optional<Buffer<C>> scalars,terminal_sums,terminal_total;
  std::optional<Buffer<S>> parents,order,representatives;
  std::optional<Buffer<PhysicalAction>> actions;
  S expectation_count=0;int parent_bytes=0;
  Phase(comm_,[&]{
    environments.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    results.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    weighted.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    scalars.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    if(terminal){
      terminal_sums.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
      if(rank_==owner)terminal_total.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    }
    parents.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    representatives.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    order.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    actions.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    parent_bytes=Int(Mul(queries.size(),sizeof(S)));
    for(S q=0;q<queries.size();++q){
      (*parents)[q]=q;
      if(queries[q]->kind!=Query::Kind::kExpectation)continue;
      (*actions)[q]=Compile(block,queries[q]->operators);(*order)[expectation_count++]=q;
      if(rank_==owner)for(S p=0;p<q;++p)if(queries[p]->kind==Query::Kind::kExpectation&&left[p]==left[q]){(*parents)[q]=(*parents)[p];break;}
    }
    std::sort(order->begin(),order->begin()+expectation_count,[&](S a,S b){
      return (*actions)[a].flip==(*actions)[b].flip?a<b:(*actions)[a].flip<(*actions)[b].flip;
    });
  });
  // Only owner boundary identity is authoritative. Nonowners may use one
  // common empty vector; distribute the small schedule once per block.
  Mpi(MPI_Bcast(parents->data(),parent_bytes,MPI_BYTE,Int(owner),comm_));
  Phase(comm_,[&]{
    for(S q=0;q<queries.size();++q){
      (*representatives)[q]=q;
      if(queries[q]->kind!=Query::Kind::kExpectation)continue;
      for(S p=0;p<q;++p)if(queries[p]->kind==Query::Kind::kExpectation&&
          (s.l==1||(*parents)[q]==(*parents)[p])&&
          (*actions)[q].flip==(*actions)[p].flip&&(*actions)[q].sign==(*actions)[p].sign){
        (*representatives)[q]=(*representatives)[p];break;
      }
    }
  });
  for(S q=0;q<queries.size();++q){const bool expectation=queries[q]->kind==Query::Kind::kExpectation;
    if(!expectation)continue;
    if(expectation&&s.l==1){if(rank_==owner)(*scalars)[q]=(*left[q])[0];}
    else if(expectation&&(*parents)[q]!=q){++stats_.shared_environment_reuses;}
    else (*environments)[q]=Boundary(first,*left[q],owner,expectation?s.l:1,s.l,tile);
    if(!terminal&&(*representatives)[q]==q)(*results)[q]=Matrix(next,s.r,s.r,next_tile);
  }
  if(s.l==1)Mpi(MPI_Bcast(scalars->data(),Int(scalars->size()),MPI_CXX_DOUBLE_COMPLEX,Int(owner),comm_));
  // A high-bit XOR is an involution: retain the two partners and visit each
  // once. Other high-bit masks keep the bounded import fallback.
  S pair_flip=0,pair_uses=0;
  for(S at=0;at<expectation_count;++at){const S high=(*actions)[(*order)[at]].flip&~(panel-1);
    if(!high)continue;
    S uses=0;for(S q=0;q<expectation_count;++q)uses+=((*actions)[(*order)[q]].flip&~(panel-1))==high;
    if(uses>pair_uses){pair_uses=uses;pair_flip=high;}
  }
  S completed_panels=0;
  for(S base=0;base<s.d;base+=panel){
    if(pair_flip&&(base^pair_flip)<base)continue;
    const S partners=pair_flip?2:1;
    const std::array<S,2> starts{base,base^pair_flip};
    std::array<std::optional<Tensor>,2> sources,flats;
    for(S part=0;part<partners;++part){
      sources[part]=Import(first,block,starts[part],panel,direct_flat,tile);
      if(direct_flat||terminal)flats[part]=*sources[part];
    }
    for(S part=0;part<partners;++part){
    const S start=starts[part];event_.panel=completed_panels++;++stats_.panels;Emit("panel");
    const auto& a=*sources[part];
    auto& raw_flat=flats[part];
    Phase(comm_,[&]{for(auto& cached:*weighted)cached=Tensor{};});
    std::optional<Tensor> flipped;
    S previous_flip=std::numeric_limits<S>::max();
    for(S at=0;at<expectation_count;++at){
      const S q=(*order)[at],parent=(*parents)[q];const auto action=(*actions)[q];
      event_.query=q;event_.query_id=query_ids[q];
      if((*representatives)[q]!=q){++stats_.shared_gemm_reuses;continue;}
      if(!raw_flat&&(s.l==1||action.flip<panel))raw_flat=Reshape(first,a,next,!terminal,next_tile);
      const Tensor* x_next=nullptr;
      if(s.l==1)x_next=&*raw_flat;
      else{
        auto& cached=(*weighted)[parent];
        if(cached.matrix.global_shape[0]==0){
          auto x=Tensor3(first,{s.l,panel,s.r},false,tile);
          Gemm(first,Op::kTranspose,Op::kNoTranspose,(*environments)[parent],a,x);
          cached=Reshape(first,x,next,!terminal,next_tile);
        }else ++stats_.shared_gemm_reuses;
        x_next=&cached;
      }
      if(action.flip!=previous_flip){
        flipped.reset();
        if(action.flip&&action.flip<panel)flipped=PermutePanel(next,*raw_flat,action.flip);
        else if(action.flip){
          const S high=action.flip&~(panel-1),low=action.flip&(panel-1);
          if(pair_flip&&high==pair_flip){
            auto& partner=flats[1-part];
            if(!partner)partner=Reshape(first,*sources[1-part],next,!terminal,next_tile);
            flipped=low?PermutePanel(next,*partner,low):*partner;
            ++stats_.paired_panel_reuses;
          }else flipped=Import(next,block,start,panel,!terminal,next_tile,action.flip);
        }
        previous_flip=action.flip;
      }else ++stats_.shared_input_reuses;
      const Tensor& input=action.flip?*flipped:*raw_flat;
      if(terminal){
        (*terminal_sums)[q]+=LocalTerminalDot(next,input,*x_next,start,action.sign);
        continue;
      }
      std::optional<Tensor> signed_input;
      if(action.sign)signed_input=Transform(next,input,[&](S row,S){return Sign(start+row/s.l,action.sign);});
      Gemm(next,Op::kConjugateTranspose,Op::kNoTranspose,signed_input?*signed_input:input,*x_next,(*results)[q],event_.panel!=0);
    }
    // Release cached panels before admitting the next physical panel.
    Phase(comm_,[&]{for(auto& cached:*weighted)cached=Tensor{};});
    }
  }
  S last_expectation=0;
  for(S q=0;q<queries.size();++q)if(queries[q]->kind==Query::Kind::kExpectation&&(*representatives)[q]==q)last_expectation=q;
  if(terminal){
    const double began=MPI_Wtime();C dummy{};
    Mpi(MPI_Reduce(terminal_sums->data(),rank_==owner?terminal_total->data():&dummy,
        Int(queries.size()),MPI_CXX_DOUBLE_COMPLEX,MPI_SUM,Int(owner),comm_));
    stats_.communication_seconds+=MPI_Wtime()-began;
    if(rank_!=owner)stats_.remote_sent_bytes+=Mul(queries.size(),sizeof(C));
    Phase(comm_,[&]{
      for(S q=0;q<queries.size();++q)if(queries[q]->kind==Query::Kind::kExpectation&&(*representatives)[q]==q){
        ++stats_.boundary_exports;
        if(rank_==owner){Finite((*terminal_total)[q]);output[q][0]=(*terminal_total)[q];}
      }
    });
    event_.query=last_expectation;event_.query_id=query_ids[last_expectation];Emit("end");
  }else for(S q=0;q<queries.size();++q)if(queries[q]->kind==Query::Kind::kExpectation&&(*representatives)[q]==q){
    event_.query=q;event_.query_id=query_ids[q];
    Export(next,(*results)[q],owner,[&](S index,C z){output[q][(index%s.r)*s.r+index/s.r]=z;},q==last_expectation);
  }
  Phase(comm_,[&]{if(rank_==owner){
    // Copy followers before scaling representatives. Never divide by a small
    // coefficient: underflowed or zero factors remain finite zero outputs.
    for(int pass=0;pass<2;++pass)for(S q=0;q<queries.size();++q){
      if(queries[q]->kind!=Query::Kind::kExpectation)continue;
      const S representative=(*representatives)[q];
      if((representative==q)!=(pass==1))continue;
      const C factor=(*actions)[q].coefficient*(s.l==1?(*scalars)[q]:C(1));Finite(factor);
      for(S at=0;at<output[q].size();++at){const C z=output[representative][at]*factor;Finite(z);output[q][at]=z;}
    }
  }});
  return output;
}

std::vector<C> Backend::ContractRight(S block,S owner,const std::vector<C>& right){
  const auto s=Begin(block,owner,"right_environment");std::vector<C> output;
  Phase(comm_,[&]{if(rank_==owner)output.resize(Mul(s.l,s.l));});const S panel=Panel(1);
  if(s.r==1){
    C scalar{};Phase(comm_,[&]{if(rank_==owner){Need(right.size()==1,"scalar right boundary shape differs");scalar=right[0];Finite(scalar);}});
    Mpi(MPI_Bcast(&scalar,1,MPI_CXX_DOUBLE_COMPLEX,Int(owner),comm_));++stats_.boundary_imports;
    const auto grid=Grid(s.l,s.l,panel);event_.process_grid=grid;event_.next_grid=grid;
    auto& session=Session(grid);const S tile=KernelTile(grid,s.l,s.l,panel);
    auto result=Matrix(session,s.l,s.l,tile);
    for(S start=0;start<s.d;start+=panel){
      event_.panel=start/panel;++stats_.panels;Emit("panel");
      auto a=Import(session,block,start,panel,false,tile);
      Gemm(session,Op::kNoTranspose,Op::kConjugateTranspose,a,a,result,start!=0,scalar);
    }
    Export(session,result,owner,[&](S index,C z){output[index]=z;},true);return output;
  }
  const auto first_grid=Grid(Mul(panel,s.l),s.r,s.r),next_grid=Grid(s.l,s.l,Mul(panel,s.r));event_.process_grid=first_grid;event_.next_grid=next_grid;
  auto& first=Session(first_grid);auto& next=Session(next_grid);
  const S tile=KernelTile(first_grid,Mul(panel,s.l),s.r,s.r),next_tile=KernelTile(next_grid,s.l,s.l,Mul(panel,s.r));
  auto environment=Boundary(first,right,owner,s.r,s.r,tile),result=Matrix(next,s.l,s.l,next_tile);
  for(S start=0;start<s.d;start+=panel){event_.panel=start/panel;++stats_.panels;Emit("panel");
    auto a=Import(first,block,start,panel,true,tile);
    auto y=Tensor3(first,{s.l,panel,s.r},true,tile);Gemm(first,Op::kNoTranspose,Op::kNoTranspose,a,environment,y);
    auto y_next=Reshape(first,y,next,false,next_tile),a_next=Reshape(first,a,next,false,next_tile);
    Gemm(next,Op::kNoTranspose,Op::kConjugateTranspose,y_next,a_next,result,start!=0);
  }
  Export(next,result,owner,[&](S index,C z){output[index]=z;},true);return output;
}

measurement::ConditionalChoices Backend::SampleRows(S block,S owner,S rows,
    const std::vector<C>& prefixes,const std::vector<C>* right,
    const std::vector<S>& shot_rows,const std::vector<double>& owner_uniforms,
    measurement::ConditionalCdfPolicy policy,S threads){
  auto thread_policy=SamplingPolicy(threads);
  const auto s=Begin(block,owner,"conditional_weights",threads);
  const S shots=shot_rows.size();
  std::optional<local::MemoryReservation> metadata_memory;
  std::vector<double> uniforms;C scalar{1,0};
  std::array<double,4> wire_policy{};
  Phase(comm_,[&]{
    Need(s.r==1&&rows&&shots&&rows<=shots,"row sampling shape invalid");Int(shots);
    metadata_memory.emplace(ledger_->ReserveWorkspace(Mul(shots,512)));
    uniforms.resize(shots);
    if(rank_==owner){
      Need(owner_uniforms.size()==shots,"row sampling uniforms missing");uniforms=owner_uniforms;
      if(right){Need(right->size()==1,"row sampling scalar environment differs");scalar=right->at(0);Finite(scalar);}
      wire_policy={policy.mass,policy.negative_absolute,policy.imaginary_absolute,policy.imaginary_relative};
    }
  });
  Mpi(MPI_Bcast(uniforms.data(),Int(shots),MPI_DOUBLE,Int(owner),comm_));
  Mpi(MPI_Bcast(wire_policy.data(),4,MPI_DOUBLE,Int(owner),comm_));
  Mpi(MPI_Bcast(&scalar,1,MPI_CXX_DOUBLE_COMPLEX,Int(owner),comm_));
  ++stats_.boundary_imports;
  policy={wire_policy[0],wire_policy[1],wire_policy[2],wire_policy[3]};
  const S panel=Panel(rows);const std::array<S,2> grid{world_,1};
  event_.process_grid=grid;event_.next_grid=grid;
  auto& session=Session(grid);const S tile=KernelTile(grid,rows,panel,s.l);
  auto prefix=Boundary(session,prefixes,owner,rows,s.l,tile);
  std::vector<S> local_rows;std::optional<measurement::StreamingConditionalCdf> cdf;
  Phase(comm_,[&]{
    const auto loc=session.LocalLayout({rows,panel},tile);local_rows.resize(loc.local_rows);
    for(S i=0;i<local_rows.size();++i)local_rows[i]=(i/tile*grid[0]+loc.process_row)*tile+i%tile;
    cdf.emplace(s.d,rows,local_rows,shot_rows,uniforms,policy);
  });
  for(S start=0;start<s.d;start+=panel){
    event_.panel=start/panel;++stats_.panels;Emit("panel");
    auto a=Import(session,block,start,panel,false,tile);
    auto x=Tensor3(session,{rows,panel,1},false,tile);
    Gemm(session,Op::kNoTranspose,Op::kNoTranspose,prefix,a,x);
    Emit("cdf_begin");
    Phase(comm_,[&]{
      const double began=MPI_Wtime();
      const S actual=measurement::ParallelCdfRows(local_rows.size(),threads,[&](S i){
        for(S p=0;p<panel;++p){const auto z=Complex(x.matrix.data[p*x.matrix.leading_dimension+i]);
          const double probability=std::norm(z);
          if(scalar.imag()==0)cdf->ConsumeReal(i,start+p,scalar.real()*probability);
          else cdf->Consume(i,start+p,scalar*probability);
        }
        if(start+panel==s.d)cdf->Finish(i);
      });
      stats_.cdf_seconds+=MPI_Wtime()-began;
      stats_.cdf_threads_max=std::max<std::uint64_t>(stats_.cdf_threads_max,actual);
      ++stats_.distributed_cdf_panels;
    });
    Emit("cdf_end");
  }
  measurement::ConditionalChoices local,result;
  Phase(comm_,[&]{local=cdf->Take();if(rank_==owner){result.indices_plus_one.resize(shots);result.masses.resize(shots);}});
  const double began=MPI_Wtime();std::uint64_t dummy_index=0;double dummy_mass=0;
  Mpi(MPI_Reduce(local.indices_plus_one.data(),rank_==owner?result.indices_plus_one.data():&dummy_index,
      Int(shots),MPI_UINT64_T,MPI_MAX,Int(owner),comm_));
  Mpi(MPI_Reduce(local.masses.data(),rank_==owner?result.masses.data():&dummy_mass,
      Int(shots),MPI_DOUBLE,MPI_SUM,Int(owner),comm_));
  const double elapsed=MPI_Wtime()-began;stats_.communication_seconds+=elapsed;stats_.probability_reduce_seconds+=elapsed;
  stats_.probability_reduce_calls+=2;stats_.probability_reduce_values+=Mul(shots,2);
  if(rank_!=owner)stats_.remote_sent_bytes+=Mul(shots,sizeof(double)+sizeof(std::uint64_t));
  Phase(comm_,[&]{
    if(rank_==owner){
      for(S i=0;i<shots;++i){
        Need(result.indices_plus_one[i]>0&&result.indices_plus_one[i]<=s.d&&
            std::isfinite(result.masses[i])&&result.masses[i]>0,"row sampling choice invalid");
      }
    }
    Emit("end");
  });
  return result;
}

std::vector<C> Backend::ConditionalWeights(S block,S owner,S batch,const std::vector<C>& prefixes,const std::vector<C>* right,S threads){
  return ConditionalWeightsImpl(block,owner,batch,prefixes,right,threads,nullptr);
}
void Backend::StreamConditionalWeights(S block,S owner,S batch,const std::vector<C>& prefixes,
    const std::vector<C>* right,S threads,const measurement::ConditionalWeightSink& sink){
  ConditionalWeightsImpl(block,owner,batch,prefixes,right,threads,&sink);
}
std::vector<C> Backend::ConditionalWeightsImpl(S block,S owner,S batch,const std::vector<C>& prefixes,
    const std::vector<C>* right,S threads,const measurement::ConditionalWeightSink* sink){
  auto policy=SamplingPolicy(threads);
  const auto s=Begin(block,owner,"conditional_weights",threads);std::vector<C> output;
  Phase(comm_,[&]{Need(batch>0,"measurement prefix batch is empty");if(rank_==owner&&!sink)output.resize(Mul(batch,s.d));});const S panel=Panel(batch);
  const bool scalar_prefix=s.l==1&&batch==1;
  const auto next_grid=Grid(Mul(panel,batch),s.r,s.r);
  const auto first_grid=scalar_prefix?next_grid:Grid(batch,Mul(panel,s.r),s.l);
  event_.process_grid=first_grid;event_.next_grid=next_grid;
  auto& first=Session(first_grid);auto& next=Session(next_grid);
  const S next_tile=KernelTile(next_grid,Mul(panel,batch),s.r,s.r);
  const S tile=scalar_prefix?next_tile:KernelTile(first_grid,batch,Mul(panel,s.r),s.l);
  Tensor prefix,environment;C scalar{};
  if(scalar_prefix){
    Phase(comm_,[&]{if(rank_==owner){Need(prefixes.size()==1,"scalar prefix shape differs");scalar=prefixes[0];Finite(scalar);}});
    Mpi(MPI_Bcast(&scalar,1,MPI_CXX_DOUBLE_COMPLEX,Int(owner),comm_));++stats_.boundary_imports;
  }else prefix=Boundary(first,prefixes,owner,batch,s.l,tile);
  if(right)environment=Boundary(next,*right,owner,s.r,s.r,next_tile);
  for(S start=0;start<s.d;start+=panel){event_.panel=start/panel;++stats_.panels;Emit("panel");
    Tensor flat;
    if(scalar_prefix){
      flat=Import(next,block,start,panel,true,next_tile);
      if(scalar!=C(1))flat=Transform(next,flat,[&](S,S){return scalar;});
    }else{
      auto a=Import(first,block,start,panel,false,tile);
      auto x=Tensor3(first,{batch,panel,s.r},false,tile);
      Gemm(first,Op::kNoTranspose,Op::kNoTranspose,prefix,a,x);
      flat=Reshape(first,x,next,true,next_tile);
    }
    Tensor y;
    if(right){y=Allocate(next,flat.layout);Gemm(next,Op::kNoTranspose,Op::kNoTranspose,flat,environment,y);}else Phase(comm_,[&]{y=flat;});
    std::optional<Buffer<C>> sums,total;const double allocation_begin=MPI_Wtime();Phase(comm_,[&]{sums.emplace(ledger_,Mul(batch,panel),local::MemoryKind::kWorkspace);if(rank_==owner)total.emplace(ledger_,Mul(batch,panel),local::MemoryKind::kWorkspace);});stats_.probability_buffer_seconds+=MPI_Wtime()-allocation_begin;
    Phase(comm_,[&]{const auto loc=next.LocalLayout(flat.matrix.global_shape,next_tile);const auto grid=next.grid();
      for(S j=0;j<loc.local_columns;++j)for(S i=0;i<loc.local_rows;++i){const S row=(i/next_tile*grid[0]+loc.process_row)*next_tile+i%next_tile;const S index=j*flat.matrix.leading_dimension+i;(*sums)[row]+=Complex(y.matrix.data[index])*std::conj(Complex(flat.matrix.data[index]));}
    });
    const double begin=MPI_Wtime();C dummy{};Mpi(MPI_Reduce(sums->data(),rank_==owner?total->data():&dummy,Int(sums->size()),MPI_CXX_DOUBLE_COMPLEX,MPI_SUM,Int(owner),comm_));const double elapsed=MPI_Wtime()-begin;stats_.communication_seconds+=elapsed;stats_.probability_reduce_seconds+=elapsed;++stats_.probability_reduce_calls;stats_.probability_reduce_values+=sums->size();if(rank_!=owner)stats_.remote_sent_bytes+=Mul(sums->size(),sizeof(C));
    Phase(comm_,[&]{if(rank_==owner){if(sink){++stats_.streamed_weight_panels;stats_.peak_weight_panel_values=std::max<std::uint64_t>(stats_.peak_weight_panel_values,Mul(batch,panel));const double cdf_begin=MPI_Wtime();(*sink)(start,panel,total->data());stats_.cdf_seconds+=MPI_Wtime()-cdf_begin;}
      else for(S p=0;p<panel;++p)for(S b=0;b<batch;++b){const C z=(*total)[p*batch+b];Finite(z);output[b*s.d+start+p]=z;}}
      if(start+panel==s.d)Emit("end");});
  }return output;
}

std::vector<C> Backend::AdvancePrefixes(S block,S owner,const std::vector<S>& physical,const std::vector<C>& prefixes,S threads){
  auto policy=SamplingPolicy(threads);
  sampling_shots_=physical.size();sampling_rows_=physical.size();
  const auto s=Begin(block,owner,"advance_prefixes",threads);const S batch=physical.size();std::vector<C> output;
  Phase(comm_,[&]{Need(batch>0,"measurement advance batch is empty");for(auto p:physical)Need(p<s.d,"measurement advance physical index invalid");if(rank_==owner)output.resize(Mul(batch,s.r));});
  Phase(comm_,[&]{Need(rank_!=owner||prefixes.size()==Mul(batch,s.l),"grouped prefix shape differs");});
  SelectedProducts(block,owner,batch,prefixes,[&](S q){return physical[q];},[&](S index,C z){output[index]=z;});
  return output;
}
}  // namespace

sam::Complex ContractMpiMpsOverlap(MPI_Comm comm,
    const distributed::DistributedBlockMps& bra,const distributed::DistributedBlockMps& ket,
    const std::shared_ptr<local::MemoryLedger>& ledger,S threads,measurement::TransferProgressSink progress){
  std::shared_ptr<Backend> a,b;
  CollectivePhase(comm,[&]{
    a=std::make_shared<Backend>(comm,bra,ledger,threads,std::move(progress));
    b=std::make_shared<Backend>(comm,ket,ledger,threads,measurement::TransferProgressSink{});
  });
  a->Initialize();b->Initialize();return a->CrossOverlap(*b);
}

std::shared_ptr<measurement::TransferBackend> BuildMpiMeasurementBackend(MPI_Comm comm,
    const distributed::DistributedBlockMps& state,const std::shared_ptr<local::MemoryLedger>& ledger,
    S threads,measurement::TransferProgressSink progress){
  std::shared_ptr<Backend> result;CollectivePhase(comm,[&]{result=std::make_shared<Backend>(comm,state,ledger,threads,std::move(progress));});result->Initialize();return result;
}
}  // namespace sam::platform
