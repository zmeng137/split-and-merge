#include "measurement/mpi_measurement_backend.h"
#include "measurement/measurement_group_source.h"
#include "measurement/measurement_ready_plan.h"
#include "measurement/measurement_ready_coalesce.h"
#include "measurement/measurement_ready_cost.h"
#include "measurement/mpi_mps_overlap.h"
#include "parallel/scalapack_native_tensor.h"
#include "measurement/native_measurement_panel.h"
#include "measurement/measurement_panel_xor.h"
#include "measurement/measurement_panel_permutation.h"
#include "measurement/measurement_probability_panel.h"
#include "measurement/measurement_right_window.h"
#include "measurement/measurement_spin_copy_cost.h"
#include "parallel/leased_buffer.h"
#include "core/local_errors.h"
#include "platforms/lingsheng/thread_policy.h"
#include "platforms/lingsheng/resource_plan.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <exception>
#include <dlfcn.h>
#include <functional>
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
template<class F> void CollectivePhase(MPI_Comm comm,F body,double* agreement=nullptr){
  std::exception_ptr error;int code=0,all=0;
  try{body();}catch(const std::bad_alloc&){code=1;error=std::current_exception();}
  catch(const local::ResourceLimit&){code=1;error=std::current_exception();}
  catch(const local::NumericalFailure&){code=2;error=std::current_exception();}
  catch(...){code=3;error=std::current_exception();}
  const double began=MPI_Wtime();
  Mpi(MPI_Allreduce(&code,&all,1,MPI_INT,MPI_MAX,comm));
  if(agreement)*agreement+=MPI_Wtime()-began;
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
struct WireEntry {std::uint64_t offset;N value;};
static_assert(sizeof(WireEntry)==24,"measurement compact routing ABI differs");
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
  void Initialize(bool compute_only=false){
    int rank=0,size=0;Mpi(MPI_Comm_rank(comm_,&rank));Mpi(MPI_Comm_size(comm_,&size));
    rank_=S(rank);world_=S(size);
    Phase(comm_,[&]{Need(ledger_&&threads_&&threads_<=INT_MAX&&state_.formal_bound(),"measurement backend binding invalid");
      Need(compute_only||(state_.logical_rank()==rank_&&state_.world_size()==world_),"measurement backend rank binding invalid");
      Need(!compute_only||group_source_,"measurement compute-only source is missing");
      session_memory_.emplace(ledger_->ReserveWorkspace(Mul(Add(world_,1),sizeof(std::shared_ptr<ScalapackNativeGemm>))));
      sessions_.resize(Add(world_,1));
      route_metadata_.emplace(ledger_,Mul(world_,5),local::MemoryKind::kWorkspace);
      route_routing_.emplace(ledger_,Mul(world_,2),local::MemoryKind::kWorkspace);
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
  S ReadyBatchCapacity()const noexcept override{return group_source_?1:world_;}
  void ContractReadyBatches(const std::vector<measurement::TransferReadyBatch>&,
      measurement::TransferReadyResult&)override;
  measurement::TransferBackendWorkspace WorkspaceFloor()const override {return Floor(false);}
  measurement::TransferBackendWorkspace FixedWorkspaceFloor()const override {return Floor(true);}
  measurement::TransferBackendWorkspace Floor(bool query)const {
    measurement::TransferBackendWorkspace result;
    // The flip table is allocated before Panel takes its headroom snapshot;
    // its one word/query is additional to the kernel's eight table words.
    if(query)result.per_result_bytes=4*sizeof(Tensor)+4*sizeof(C)+9*sizeof(S);
    for(const auto& block:state_.partition_identity()->ordered_blocks()){
      S l=0,r=0;
      if(state_.native_storage()){
        const auto& blocks=state_.native_storage()->blocks();const auto it=std::find_if(blocks.begin(),blocks.end(),[&](const auto& b){return b.block_id==block.block_id;});
        Need(it!=blocks.end(),"measurement workspace native block missing");l=it->canonical_shape[0];r=it->canonical_shape[2];
      }else{const auto it=std::find_if(state_.manifest().begin(),state_.manifest().end(),[&](const auto& b){return b.block_id()==block.block_id;});
        Need(it!=state_.manifest().end(),"measurement workspace block missing");l=it->global_shape().extents()[0];r=it->global_shape().extents()[2];}
      // One minimum physical panel, including six source/consumer views and
      // the optional right environment. Each live left input may own both its
      // transformed panel and its right-weighted panel.
      const S fixed=Add(Base(l,r),Mul(512,Mul(l,r)));
      result.fixed_bytes=std::max(result.fixed_bytes,query?Add(fixed,Add(Add(Mul(6*sizeof(N),Mul(l,r)),Mul(sizeof(N),Mul(r,r))),SharedPanelPlanBytes(l,r,1,1))):fixed);
      result.per_shot_bytes=std::max(result.per_shot_bytes,Add(Add(Mul(64,l),Mul(128,r)),query?Add(QueryCache(l,r),Mul(2*sizeof(N),Mul(l,r))):512));
    }return result;
  }
  std::vector<std::vector<C>> ContractBlock(S,S,const std::vector<const Query*>&,
      const std::vector<const std::vector<C>*>&,S,const std::vector<S>&)override;
  bool SupportsFusedClosures()const noexcept override{return true;}
  std::vector<std::vector<C>> ContractBlockAndClose(S b,S owner,const std::vector<const Query*>& q,
      const std::vector<const std::vector<C>*>& left,S begin,const std::vector<S>& ids,
      const std::vector<bool>& close,const std::vector<C>* right)override{
    return ContractBlockImpl(b,owner,q,left,begin,ids,close,right);
  }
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
  void SetFixedContext(S completed,S requested)override{fixed_completed_=completed;fixed_requested_=requested;}
  void SetFixedGraphContext(S done,S total)override{Need(done<=total,"fixed graph progress exceeds total");fixed_nodes_done_=done;fixed_nodes_total_=total;}
  void RecordFixedGraphBatchComplete(S count)override{if(!fixed_nodes_total_)return;Need(count<=fixed_nodes_total_-fixed_nodes_done_,"fixed graph batch exceeds remaining nodes");fixed_nodes_done_+=count;}
  void PlanFixedClosures(const std::vector<measurement::FixedClosureReuse>&)override;
  void BeginFixedCacheScope(S limit)override{
    EndFixedCacheScope();fixed_limit_=limit;
    fixed_resident_=ledger_->resident_bytes();fixed_workspace_=ledger_->workspace_bytes();
    fixed_cache_scope_=true;
  }
  void EndFixedCacheScope()noexcept override{DropTerminalCache();DropSuffixCache();decltype(suffix_caches_)().swap(suffix_caches_);suffix_domains_memory_.reset();suffix_plan_.reset();suffix_plan_count_=0;fixed_cache_scope_=false;}
  S FixedAvailableBytes()const override{
    const auto h=Headroom();S free=std::min(h.available_workspace_bytes,h.available_resident_bytes);
    if(h.available_total_bytes)free=std::min(free,*h.available_total_bytes);
    return free;
  }
  void TrimFixedCache(S required)noexcept override{
    const auto h=Headroom();
    if(h.available_workspace_bytes<required||h.available_resident_bytes<required||
       (h.available_total_bytes&&*h.available_total_bytes<required)){DropTerminalCache();DropSuffixCache();}
  }
  void RecordInitialDistributionCache(bool hit)override{if(hit)++stats_.initial_distribution_hits;else ++stats_.initial_distribution_builds;}
  void RecordCdfThreads(S actual)override{stats_.cdf_threads_max=std::max<std::uint64_t>(stats_.cdf_threads_max,actual);}
  void SetSamplingContext(S begin,S shots,S rows)override{
    sampling_begin_=begin;sampling_shots_=shots;sampling_rows_=rows;
    stats_.shared_prefix_rows+=shots-rows;
  }
  std::vector<C> AdvancePrefixes(S,S,const std::vector<S>&,const std::vector<C>&,S)override;
  C CrossOverlap(Backend& ket);
 private:
  bool SuffixPlanned(S,const std::vector<const Query*>&,bool require_all=true)const;
  bool ContractSuffixCache(S,S,const std::vector<const Query*>&,
      const std::vector<const std::vector<C>*>&,const std::vector<S>&,
      const std::vector<C>*,std::vector<std::vector<C>>&);
  std::vector<std::vector<C>> ContractBlockImpl(S,S,const std::vector<const Query*>&,
      const std::vector<const std::vector<C>*>&,S,const std::vector<S>&,
      const std::vector<bool>&,const std::vector<C>*);
  bool ContractClosedCache(S,S,const std::vector<const Query*>&,
      const std::vector<const std::vector<C>*>&,const std::vector<S>&,
      const std::vector<C>*,std::vector<std::vector<C>>&);
  bool ContractTerminalCache(S,S,const std::vector<const Query*>&,
      const std::vector<const std::vector<C>*>&,const std::vector<S>&,
      const std::vector<C>*,std::vector<std::vector<C>>&);
  bool ContractSpinPrefixes(S,S,const std::vector<const Query*>&,
      const std::vector<const std::vector<C>*>&,const std::vector<S>&,
      std::vector<std::vector<C>>&);
  std::vector<C> ConditionalWeightsImpl(S,S,S,const std::vector<C>&,const std::vector<C>*,S,
      const measurement::ConditionalWeightSink*);
  const MeasurementGroupSource* group_source_=nullptr;
  S ready_wave_id_=0;
  bool TryContractReadyGroups(const std::vector<measurement::TransferReadyBatch>&,
      measurement::TransferReadyResult&);
  void AccumulateGroupStatistics(const measurement::TransferBackendStatistics&);
  MPI_Comm comm_;
  const distributed::DistributedBlockMps& state_;
  std::shared_ptr<local::MemoryLedger> ledger_;
  S threads_,rank_=0,world_=0,observed_=1;
  measurement::TransferProgressSink progress_;
  std::uint64_t generation_,fingerprint_;
  std::optional<local::MemoryReservation> session_memory_;
  std::vector<std::shared_ptr<ScalapackNativeGemm>> sessions_;
  std::optional<Buffer<int>> route_metadata_;
  std::optional<Buffer<std::uint64_t>> route_routing_;
  measurement::TransferBackendStatistics stats_;
  measurement::TransferProgress event_;
  Shape shape_{};
  struct TerminalCache {S block;Tensor source;};
  std::optional<TerminalCache> terminal_cache_;
  struct SuffixPlan {S block=0,flip=0,sign=0,uses=0;bool ever_built=false;};
  std::optional<Buffer<SuffixPlan>> suffix_plan_;
  S suffix_plan_count_=0;
  struct SuffixEntry {S flip=0,sign=0;Tensor tensor;};
  struct SuffixCache {
    S block=0,owner=0,l=0,r=0,tile=0;
    std::array<S,2> grid{};
    bool has_right=false;
    std::optional<Buffer<C>> right;
    std::optional<local::MemoryReservation> metadata;
    std::vector<SuffixEntry> entries;
  };
  std::vector<std::unique_ptr<SuffixCache>> suffix_caches_;
  std::optional<local::MemoryReservation> suffix_domains_memory_;
  void DropSuffixCache()noexcept{for(auto& cache:suffix_caches_)if(cache){cache.reset();++stats_.suffix_cache_evictions;}}
  S fixed_limit_=0,fixed_resident_=0,fixed_workspace_=0;
  bool fixed_cache_scope_=false;
  void DropTerminalCache()noexcept{if(terminal_cache_){terminal_cache_.reset();++stats_.terminal_cache_evictions;}}
  local::MemoryHeadroom Headroom()const{
    auto h=ledger_->available_headroom();
    if(fixed_cache_scope_){
      const S resident=ledger_->resident_bytes(),workspace=ledger_->workspace_bytes();
      // Scope admission counts actual resident and workspace growth together,
      // including cached sources. It works with asymmetric/no-total ledgers;
      // do not fake an allocation by withholding just one memory category.
      S remaining=fixed_limit_;
      for(S growth:{resident>fixed_resident_?resident-fixed_resident_:0,
                    workspace>fixed_workspace_?workspace-fixed_workspace_:0})
        remaining=growth<remaining?remaining-growth:0;
      h.available_resident_bytes=std::min(h.available_resident_bytes,remaining);
      h.available_workspace_bytes=std::min(h.available_workspace_bytes,remaining);
      h.available_total_bytes=std::min(h.available_total_bytes.value_or(remaining),remaining);
    }
    return h;
  }
  S active_threads_=1,sampling_begin_=0,sampling_shots_=0,sampling_rows_=0;
  S fixed_completed_=0,fixed_requested_=0;
  S fixed_nodes_done_=0,fixed_nodes_total_=0;
  std::exception_ptr progress_error_,local_error_;
  struct RouteWorkspace {
    std::optional<Buffer<Entry>> entries;
    std::optional<Buffer<WireEntry>> send,receive;
  };
  RouteWorkspace* retained_route_workspace_=nullptr;
  class RouteWorkspaceScope {
    Backend& backend_;
    RouteWorkspace workspace_;
   public:
    explicit RouteWorkspaceScope(Backend& backend):backend_(backend){backend_.retained_route_workspace_=&workspace_;}
    ~RouteWorkspaceScope(){backend_.retained_route_workspace_=nullptr;}
    RouteWorkspaceScope(const RouteWorkspaceScope&)=delete;
    RouteWorkspaceScope& operator=(const RouteWorkspaceScope&)=delete;
  };
  template<class F> void LocalPhase(F body){
    if(local_error_||progress_error_)return;
    try{body();}catch(...){local_error_=std::current_exception();}
  }
  template<class F> void Phase(MPI_Comm comm,F body){
    CollectivePhase(comm,[&]{
      if(local_error_){auto error=std::exchange(local_error_,{});std::rethrow_exception(error);}
      if(progress_error_){auto error=std::exchange(progress_error_,{});std::rethrow_exception(error);}
      body();
      if(progress_error_){auto error=std::exchange(progress_error_,{});std::rethrow_exception(error);}
    },&stats_.agreement_seconds);
    ++stats_.agreement_calls;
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
  Shape Begin(S block,S owner,const char* stage,S requested_threads=0,S batch_begin=0,S query_id=0,
      const measurement::TransferProgress* ready_context=nullptr){
    Phase(comm_,[&]{Need(IsBound(state_,ledger_)&&owner<world_,"measurement backend stale binding/owner");
      const auto& blocks=state_.partition_identity()->ordered_blocks();Need(block<blocks.size(),"measurement block outside state");
      Need(!group_source_||group_source_->block==block,"measurement group source block differs");
      const S id=blocks[block].block_id;
      if(state_.native_storage()){const auto& b=state_.native_storage()->blocks().at(block);shape_={b.canonical_shape[0],b.canonical_shape[1],b.canonical_shape[2],id};}
      else{auto it=std::find_if(state_.manifest().begin(),state_.manifest().end(),[&](const auto& s){return s.block_id()==id;});Need(it!=state_.manifest().end(),"measurement block missing");const auto& e=it->global_shape().extents();Need(e.size()==3,"measurement tensor must have three canonical axes");shape_={e[0],e[1],e[2],id};}
      Need(shape_.l&&shape_.d&&shape_.r,"measurement empty shape");Int(shape_.l);Int(shape_.r);
      Need(shape_.d==local::CheckedPowerOfTwo(blocks[block].physical_site_ids.size()),"measurement physical extent differs");
      if(block<state_.bonds().size())Need(state_.bonds()[block].singular_values().size()==shape_.r,"measurement Schmidt extent differs");
      observed_=1;active_threads_=requested_threads?requested_threads:threads_;
      event_=ready_context?*ready_context:measurement::TransferProgress{};
      event_.stage=stage;event_.block=block;event_.shape={shape_.l,shape_.d,shape_.r};event_.configured_threads=active_threads_;event_.batch_begin=batch_begin;event_.query_id=query_id;
    });
    if(requested_threads){event_.batch_begin=sampling_begin_;event_.sampling_shots=sampling_shots_;event_.sampling_rows=sampling_rows_;}
    event_.fixed_completed=fixed_completed_;event_.fixed_requested=fixed_requested_;event_.group_size=world_;
    event_.fixed_nodes_completed=fixed_nodes_done_;event_.fixed_nodes_total=fixed_nodes_total_;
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
  struct PhysicalActionOrder {
    const PhysicalAction* actions;
    S panel;
    MeasurementPanelXor plan;
    bool operator()(S a,S b)const noexcept {
      const S fa=actions[a].flip,fb=actions[b].flip;
      const S ha=fa/panel,hb=fb/panel;if(ha!=hb)return ha<hb;
      const S pa=plan.peer_mask(fa%panel),pb=plan.peer_mask(fb%panel);
      if(pa!=pb)return pa<pb;
      return fa==fb?a<b:fa<fb;
    }
  };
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
  static long double GridCost(S m,S n,S k,std::array<S,2> grid){
    const auto ceil=[](S a,S b){return a/b+(a%b!=0);};
    const long double mr=ceil(m,grid[0]),nc=ceil(n,grid[1]),kr=ceil(k,grid[0]),kc=ceil(k,grid[1]);
    return mr*kc+kr*nc+mr*nc+static_cast<long double>(k)*(mr+nc);
  }
  std::array<S,2> Grid(S m,S n,S k)const{
    S best=1;long double cost=std::numeric_limits<long double>::infinity();
    for(S rows=1;rows<=world_;++rows){
      if(world_%rows==0){
        const S cols=world_/rows;
        const long double candidate=GridCost(m,n,k,{rows,cols});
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
#include "measurement/measurement_spin_plan.inc"
  S SharedPanelPlanBytes(S l,S r,S panel,S flips)const{
    const bool terminal=r==1;const S stride=terminal?r:l;
    const auto grid=terminal?Grid(l,Mul(panel,r),l):Grid(Mul(panel,l),r,r);
    const S tile=terminal?KernelTile(grid,l,Mul(panel,r),l):KernelTile(grid,r,r,Mul(panel,l));
    const S processes=terminal?grid[1]:grid[0];
    if(MeasurementPanelXor{stride,tile,processes}.enabled())return 0;
    // Coordinate zero bounds every block-cyclic local axis. Share this
    // accounting with the one-query floor used for graph/cache admission.
    const S axis=Mul(panel,stride),orthogonal=LocalCount(terminal?l:r,tile,0,terminal?grid[0]:grid[1]);
    const S bytes=Mul(Mul(LocalCount(axis,tile,0,processes),orthogonal),sizeof(N));
    return Add(Mul(std::min(flips,panel),MeasurementPanelPermutation::MetadataBytes(axis,tile,processes,0)),
        Add(Mul(2,bytes),Mul(Mul(2,Add(processes,bytes/S(INT_MAX))),sizeof(MPI_Request))));
  }
  S Panel(S batch,S additional_fixed=0,S cached_inputs=0,
      const std::function<S(S)>& extra_panel_bytes={}){
    std::uint64_t local_bytes=0,bytes=0;S base=0,unit=0,lp=0;
    Phase(comm_,[&]{const auto h=Headroom();local_bytes=std::min(h.available_resident_bytes,h.available_workspace_bytes);if(h.available_total_bytes)local_bytes=std::min<std::uint64_t>(local_bytes,*h.available_total_bytes);
      base=Add(Add(Base(shape_.l,shape_.r),Mul(64,Mul(batch,shape_.l))),additional_fixed);
      unit=Add(Add(Mul(512,Mul(shape_.l,shape_.r)),Mul(128,Mul(batch,shape_.r))),Mul(sizeof(N),Mul(cached_inputs,Mul(shape_.l,shape_.r))));
      lp=std::min<S>({S(INT_MAX)/shape_.l,S(INT_MAX)/shape_.r,S(INT_MAX)/std::max<S>(1,batch)});
    });
    Mpi(MPI_Allreduce(&local_bytes,&bytes,1,MPI_UINT64_T,MPI_MIN,comm_));
    S maximum=0;Phase(comm_,[&]{if(bytes<=base||lp==0)throw local::ResourceLimit("measurement panel minimum exceeds admitted headroom/LP64");maximum=std::min<S>({shape_.d,lp,S((bytes-base)/unit)});if(!maximum)throw local::ResourceLimit("measurement panel minimum exceeds admitted headroom");});
    S panel=1;while(panel<=maximum/2)panel*=2;
    if(extra_panel_bytes)Phase(comm_,[&]{
      while(Add(base,Add(Mul(panel,unit),extra_panel_bytes(panel)))>bytes){
        if(panel==1)throw local::ResourceLimit("measurement panel plan exceeds admitted headroom");
        panel/=2;
      }
    });
    event_.panel_count=shape_.d/panel;return panel;
  }
#include "measurement/measurement_sampling_plan.inc"
#include "measurement/measurement_right_window.inc"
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
      RouteDestination single_destination={},bool deferred_apply=false){
    std::uint64_t maximum_count=0,minimum_bytes=UINT64_MAX;
    RouteWorkspace transient;
    auto& workspace=retained_route_workspace_?*retained_route_workspace_:transient;
    auto& entries=workspace.entries;auto& send=workspace.send;auto& receive=workspace.receive;
    auto& metadata=route_metadata_;auto& routing=route_routing_;
    std::array<std::uint64_t,2> local{};
    Phase(comm_,[&]{
      const auto h=Headroom();local={count,h.available_workspace_bytes};
      if(h.available_total_bytes)local[1]=std::min<std::uint64_t>(local[1],*h.available_total_bytes);
      // Existing charged buffers can be reused or released before growth. They
      // remain bounded by the admitted panel, not by the number of operators.
      local[1]=Add(S(local[1]),Add(entries?Mul(entries->size(),sizeof(Entry)):0,
          Add(send?Mul(send->size(),sizeof(WireEntry)):0,receive?Mul(receive->size(),sizeof(WireEntry)):0)));
    });
    // Actual senders bound receive fan-in. Ranks with no source still participate
    // as receivers, but must not reduce the frame by the full world size.
    const double metadata_began=MPI_Wtime();
    Mpi(MPI_Allgather(local.data(),2,MPI_UINT64_T,routing->data(),2,MPI_UINT64_T,comm_));
    stats_.route_metadata_seconds+=MPI_Wtime()-metadata_began;++stats_.route_workspace_reuses;
    S active=0,single_source=0;
    for(S r=0;r<world_;++r){const auto n=(*routing)[2*r];active+=n!=0;
      if(n)single_source=r;
      maximum_count=std::max(maximum_count,n);minimum_bytes=std::min(minimum_bytes,(*routing)[2*r+1]);}
    if(!maximum_count)return;
    S frame=0;
    const auto allocate_frame=[&]{const S per_entry=Add(sizeof(Entry),Mul(Add(active,1),sizeof(WireEntry)));
      frame=std::min<S>({S(maximum_count),S(INT_MAX)/Mul(active,sizeof(WireEntry)),S(minimum_bytes/per_entry)});
      if(!frame)throw local::ResourceLimit("measurement routing frame exceeds live headroom");
      const S needed=std::min(frame,count);
      // Discard obsolete capacities before acquiring a larger buffer. The
      // shared admission above includes these reclaimable leases; retained
      // capacities must fit the newly admitted frame even when owners change.
      if(entries&&entries->size()!=needed)entries.reset();
      if(send&&send->size()!=needed)send.reset();
      if(receive&&receive->size()>Mul(frame,active))receive.reset();
      if(!entries||entries->size()<needed)entries.emplace(ledger_,needed,local::MemoryKind::kWorkspace);
      if(!send||send->size()<needed)send.emplace(ledger_,needed,local::MemoryKind::kWorkspace);
    };
    // No MPI lies between allocation and packing. Coordinate failures together
    // before exchanging counts, while every rank still follows the same frame.
    if(deferred_apply)LocalPhase(allocate_frame);else Phase(comm_,allocate_frame);
    for(S begin=0;begin<S(maximum_count);){const S n=begin<count?std::min(frame,count-begin):0;
      const bool last=std::min(frame,S(maximum_count)-begin)==S(maximum_count)-begin;
      ++stats_.route_frames;
      const double pack_start=MPI_Wtime();
      int* sc=metadata->data();int* rc=sc+world_;int* sd=rc+world_;int* rd=sd+world_;int* cursor=rd+world_;
      Phase(comm_,[&]{
        const double local_began=MPI_Wtime();
        std::fill(metadata->begin(),metadata->end(),0);fill(begin,n,entries->data());
        for(S i=0;i<n;++i){const auto& e=(*entries)[i];
          Need(e.destination<world_,"measurement route destination invalid");
          Need(!single_destination.single||e.destination==single_destination.rank,"measurement single-destination route differs");
          Finite(Complex(e.value));
          if(e.destination==rank_){apply(S(e.offset),Complex(e.value));++stats_.local_routed_values;}
          else sc[S(e.destination)]+=int(sizeof(WireEntry));
        }
        S bytes=0;
        for(S p=0;p<world_;++p){sd[p]=Int(bytes);cursor[p]=Int(bytes/sizeof(WireEntry));bytes+=S(sc[p]);}
        for(S i=0;i<n;++i){const auto& e=(*entries)[i];if(e.destination!=rank_)(*send)[S(cursor[S(e.destination)]++)]={e.offset,e.value};}
        stats_.route_pack_local_seconds+=MPI_Wtime()-local_began;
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
      stats_.route_metadata_seconds+=MPI_Wtime()-communication_start;
      S received_entries=0;
      Phase(comm_,[&]{const double began=MPI_Wtime();S ns=0,nr=0;for(S p=0;p<world_;++p){Need(sc[p]>=0&&rc[p]>=0&&rc[p]%sizeof(WireEntry)==0,"measurement route count invalid");sd[p]=Int(ns);rd[p]=Int(nr);ns=Add(ns,S(sc[p]));nr=Add(nr,S(rc[p]));if(p!=rank_)stats_.remote_sent_bytes+=S(sc[p]);}Int(nr);
        received_entries=nr/sizeof(WireEntry);
        if(!receive||receive->size()<received_entries)receive.emplace(ledger_,received_entries,local::MemoryKind::kWorkspace);
        stats_.route_allocation_seconds+=MPI_Wtime()-began;});
      WireEntry dummy{};
      const void* sent=send->empty()?&dummy:send->data();
      void* received=receive->empty()?&dummy:receive->data();
      const double payload_began=MPI_Wtime();
      if(single_destination.single){
        Mpi(MPI_Gatherv(sent,sc[single_destination.rank],MPI_BYTE,received,rc,rd,MPI_BYTE,Int(single_destination.rank),comm_));
        ++stats_.gather_route_frames;
      }else if(active==1){
        Mpi(MPI_Scatterv(sent,sc,sd,MPI_BYTE,received,rc[single_source],MPI_BYTE,Int(single_source),comm_));
        ++stats_.scatter_route_frames;
      }else{
        Mpi(MPI_Alltoallv(sent,sc,sd,MPI_BYTE,received,rc,rd,MPI_BYTE,comm_));
      }
      stats_.route_payload_seconds+=MPI_Wtime()-payload_began;
      stats_.communication_seconds+=MPI_Wtime()-communication_start;
      const auto apply_received=[&]{const double began=MPI_Wtime();for(S i=0;i<received_entries;++i){const auto& e=(*receive)[i];apply(S(e.offset),Complex(e.value));}
        stats_.route_apply_seconds+=MPI_Wtime()-began;if(end&&last)Emit("end");};
      if(deferred_apply&&!end)LocalPhase(apply_received);else Phase(comm_,apply_received);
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
    if(group_source_&&!group_source_->original)return group_source_->Visit(shape_.d,shape_.r,start,count,flip,read,consume,offset,maximum);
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
    auto result=Tensor3(session,{shape_.l,count,shape_.r},flat,tile);
    ImportInto(session,block,start,count,flat,result,flip);return result;
  }
  void ImportInto(ScalapackNativeGemm& session,S block,S start,S count,bool flat,
      Tensor& result,S flip=0,bool physical_rows=false){
    S local_count=0;
    std::optional<local::MemoryReservation> plan_memory;
    std::optional<NativeMeasurementPanelPlan> plan;
    std::optional<NativeMeasurementPanelPlan::Cursor> cursor;
    const auto prepare_source=[&]{
      if(state_.native_storage()&&(!group_source_||group_source_->original)){
        const auto& metadata=state_.native_storage()->blocks()[block];
        plan_memory.emplace(ledger_->ReserveWorkspace(NativeMeasurementPanelPlan::MetadataBytes(metadata)));
        plan.emplace(metadata,state_.logical_rank(),(start^flip)&~(count-1),count);local_count=plan->local_value_count();cursor.emplace(plan->MakeCursor());
      }else local_count=VisitSource(block,start,count,flip,false,[](S,S,C){});
    };
    // Route's headroom boundary propagates source-plan failures as well.
    if(retained_route_workspace_)LocalPhase(prepare_source);else Phase(comm_,prepare_source);
    Route(local_count,[&](S begin,S n,Entry* out){S at=0;
      const auto consume=[&](S output_index,S index,C z){const S j=index%shape_.r,p=index/shape_.r%shape_.d,i=index/(shape_.r*shape_.d),mapped=(p^flip)-start;
        if(!group_source_||!group_source_->weighted)z*=Weight(block,j);
        out[output_index]=physical_rows?Destination(session,result,mapped,i,z):
            Destination(session,result,flat?mapped*shape_.l+i:i,flat?j:mapped*shape_.r+j,z);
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
      [&](S offset,C z){Need(offset<result.matrix.storage_elements,"measurement source route outside allocation");result.matrix.data[offset]=Native(z);},false,std::nullopt,retained_route_workspace_!=nullptr);
    stats_.imported_values+=local_count;
  }
  Tensor Reshape(ScalapackNativeGemm& from,const Tensor& input,ScalapackNativeGemm& to,bool flat,S tile=0){
    NativeTensorLayout layout;Phase(comm_,[&]{layout=Layout({input.layout.extents[0],input.layout.extents[1],input.layout.extents[2]},flat,tile?tile:input.layout.tile);});
    if(&from==&to&&input.layout.tile==layout.tile&&input.layout.row_axes==layout.row_axes&&input.layout.column_axes==layout.column_axes){Tensor alias;Phase(comm_,[&]{alias=input;});return alias;}
    S frame=0;Phase(comm_,[&]{const auto h=Headroom();S bytes=h.available_workspace_bytes;
      const S target=Mul(to.LocalLayout(NativeTensorMatrixShape(layout),layout.tile).storage_elements,sizeof(N));
      if(h.available_total_bytes)bytes=std::min(bytes,*h.available_total_bytes>target?*h.available_total_bytes-target:0);
      const S fixed=Add(safety,Mul(world_,sizeof(S)+5*sizeof(int)));
      if(bytes<=fixed)throw local::ResourceLimit("measurement NEXT routing has no headroom");
      frame=std::min<S>(S(INT_MAX)/Mul(world_,24),(bytes-fixed)/Mul(32,Add(world_,2)));
      if(!frame)throw local::ResourceLimit("measurement NEXT routing frame exceeds headroom");
    });
    NativeTensorStatistics detail;auto result=RedistributeScalapackNativeTensor(from,input,to,layout,comm_,frame,&detail);
    stats_.redistribution_frames+=detail.redistribution_frames;
    stats_.redistribution_mapping_seconds+=detail.redistribution_mapping_seconds;
    stats_.redistribution_setup_seconds+=detail.redistribution_setup_seconds;
    stats_.redistribution_send_pack_seconds+=detail.redistribution_send_pack_seconds;
    stats_.redistribution_receive_apply_seconds+=detail.redistribution_receive_apply_seconds;
    stats_.redistribution_agreement_seconds+=detail.redistribution_agreement_seconds;
    stats_.redistribution_agreement_calls+=detail.redistribution_agreement_calls;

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
  // The XOR plan fixes the sole peer and receive size on every rank. Reuse
  // one admitted tensor; send values only, without per-element wire offsets.
  void ExchangePanel(ScalapackNativeGemm& session,const Tensor& input,
      Tensor& receive,S peer_mask,bool flat){
    const auto grid=session.grid();const auto loc=session.LocalLayout(input.matrix.global_shape,input.layout.tile);
    // Shapes, masks and buffer sizes are admitted once before panel execution.
    // A deferred local failure must still follow the same peer schedule, then
    // propagates at the next collective boundary before results are published.
    const S peer=flat?(loc.process_row^peer_mask)*grid[1]+loc.process_column:
        loc.process_row*grid[1]+(loc.process_column^peer_mask);
    const S bytes=input.matrix.storage_elements*sizeof(N);
    const double began=MPI_Wtime();
    // Matching XOR peers have identical local extents, including empty ranks.
    // Bounded transfers retain the MPI LP64 limit. All MPI stays on the caller.
    for(S offset=0;offset<bytes;){const int count=Int(std::min<S>(bytes-offset,INT_MAX));
      Mpi(MPI_Sendrecv(reinterpret_cast<const char*>(input.matrix.data)+offset,count,MPI_BYTE,Int(peer),0,
          reinterpret_cast<char*>(receive.matrix.data)+offset,count,MPI_BYTE,Int(peer),0,comm_,MPI_STATUS_IGNORE));
      offset+=S(count);
    }
    const double elapsed=MPI_Wtime()-began;
    stats_.peer_panel_seconds+=elapsed;stats_.communication_seconds+=elapsed;
    stats_.remote_sent_bytes+=bytes;stats_.peer_panel_bytes+=bytes;++stats_.peer_panel_exchanges;
  }
  void ExchangePermutedPanel(ScalapackNativeGemm& session,const Tensor& input,Tensor& output,
      const MeasurementPanelPermutation& plan,bool flat,Buffer<N>& sent,Buffer<N>& received,
      Buffer<MPI_Request>& requests){
    const auto grid=session.grid();const auto loc=session.LocalLayout(input.matrix.global_shape,input.layout.tile);
    const double packing=MPI_Wtime();
    int actual=1;
    LocalPhase([&]{
#if defined(_OPENMP)
      const int desired=plan.values()<16384?1:Int(active_threads_);
#pragma omp parallel num_threads(desired) reduction(max:actual)
      {
        actual=omp_get_num_threads();
#pragma omp for collapse(2) schedule(static)
#endif
      for(S b=0;b<plan.orthogonal_size();++b)for(S a=0;a<plan.axis_size();++a)
        sent[plan.SendIndex(a,b)]=input.matrix.data[flat?b*input.matrix.leading_dimension+a:a*input.matrix.leading_dimension+b];
#if defined(_OPENMP)
      }
#endif
    });
    observed_=std::max(observed_,S(actual));
    stats_.peer_panel_pack_seconds+=MPI_Wtime()-packing;
    const double began=MPI_Wtime();S request_count=0,remote=0,peers=0;
    for(S peer=0;peer<plan.processes();++peer){
      const S bytes=plan.peer_values(peer)*sizeof(N),offset=plan.peer_offset(peer)*sizeof(N);
      if(peer==plan.coordinate()){
        if(bytes)std::copy_n(sent.data()+plan.peer_offset(peer),plan.peer_values(peer),received.data()+plan.peer_offset(peer));
        continue;
      }
      if(!bytes)continue;
      const S target=flat?peer*grid[1]+loc.process_column:loc.process_row*grid[1]+peer;
      for(S at=0;at<bytes;){const int count=static_cast<int>(std::min<S>(bytes-at,INT_MAX));
        Mpi(MPI_Irecv(reinterpret_cast<char*>(received.data())+offset+at,count,MPI_BYTE,static_cast<int>(target),0,comm_,&requests[request_count++]));
        Mpi(MPI_Isend(reinterpret_cast<const char*>(sent.data())+offset+at,count,MPI_BYTE,static_cast<int>(target),0,comm_,&requests[request_count++]));
        at+=S(count);
      }
      remote+=bytes;++peers;
    }
    if(request_count)Mpi(MPI_Waitall(static_cast<int>(request_count),requests.data(),MPI_STATUSES_IGNORE));
    const double elapsed=MPI_Wtime()-began;
    stats_.peer_panel_seconds+=elapsed;stats_.communication_seconds+=elapsed;
    stats_.peer_panel_bytes+=remote;stats_.remote_sent_bytes+=remote;stats_.peer_panel_exchanges+=peers;
    const double apply=MPI_Wtime();
    LocalPhase([&]{
#if defined(_OPENMP)
      const int desired=plan.values()<16384?1:Int(active_threads_);
#pragma omp parallel num_threads(desired) reduction(max:actual)
      {
        actual=omp_get_num_threads();
#pragma omp for collapse(2) schedule(static)
#endif
      for(S b=0;b<plan.orthogonal_size();++b)for(S a=0;a<plan.axis_size();++a)
        output.matrix.data[flat?b*output.matrix.leading_dimension+a:a*output.matrix.leading_dimension+b]=received[plan.ReceiveIndex(a,b)];
#if defined(_OPENMP)
      }
#endif
    });
    observed_=std::max(observed_,S(actual));
    stats_.peer_panel_pack_seconds+=MPI_Wtime()-apply;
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
  C LocalTerminalDot(ScalapackNativeGemm& session,const Tensor& a,const Tensor& b,S start,S sign,bool flat=false){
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
          const S physical=flat?((i/tile*grid[0]+loc.process_row)*tile+i%tile)/shape_.l:
              (j/tile*grid[1]+loc.process_column)*tile+j%tile;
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
  void LocalTerminalDots(ScalapackNativeGemm& session,const Tensor& a,const Tensor& b,
      S start,bool flat,const Buffer<S>& order,const Buffer<PhysicalAction>& actions,
      const Buffer<S>& representatives,S begin,S end,Buffer<C>& sums,S local_mask=0){
    const double began=MPI_Wtime();int actual=1;
    LocalPhase([&]{
      Need(a.matrix.global_shape==b.matrix.global_shape&&a.layout.tile==b.layout.tile,
          "batched terminal inner product layout differs");
      const auto loc=session.LocalLayout(a.matrix.global_shape,a.layout.tile);
      const auto grid=session.grid();const S tile=a.layout.tile;
      const S count=flat?a.matrix.global_shape[0]/shape_.l:a.matrix.global_shape[1];
      Buffer<C> physical(ledger_,count,local::MemoryKind::kWorkspace);
      // Contract virtual indices once for the entire shared flip group, then
      // apply the different Z/Y parity masks to this small physical vector.
      // Physical entries remain rank-local partial sums; the existing final
      // query reduction sums all process rows/columns exactly once.
#if defined(_OPENMP)
      const int desired=Mul(loc.local_rows,loc.local_columns)<16384?1:Int(active_threads_);
#pragma omp parallel num_threads(desired) reduction(max:actual)
      {
        actual=omp_get_num_threads();
#pragma omp for schedule(static)
#endif
        for(S p=0;p<count;++p){
          C sum{};
          if(flat){
            const S first=LocalCount(Mul(p,shape_.l),tile,loc.process_row,grid[0]);
            const S last=LocalCount(Mul(p+1,shape_.l),tile,loc.process_row,grid[0]);
            for(S j=0;j<loc.local_columns;++j)for(S i=first;i<last;++i)
              sum+=std::conj(Complex(a.matrix.data[j*a.matrix.leading_dimension+(i^local_mask)]))*
                  Complex(b.matrix.data[j*b.matrix.leading_dimension+i]);
          }else if(p/tile%grid[1]==loc.process_column){
            const S j=p/(tile*grid[1])*tile+p%tile;
            for(S i=0;i<loc.local_rows;++i)
              sum+=std::conj(Complex(a.matrix.data[(j^local_mask)*a.matrix.leading_dimension+i]))*
                  Complex(b.matrix.data[j*b.matrix.leading_dimension+i]);
          }
          physical[p]=sum;
        }
#if defined(_OPENMP)
      }
#pragma omp parallel for num_threads(desired) schedule(static)
#endif
      for(S at=begin;at<end;++at){
        const S q=order[at];if(representatives[q]!=q)continue;
        C sum{};for(S p=0;p<count;++p)sum+=physical[p]*Sign(start+p,actions[q].sign);
        sums[q]+=sum;
      }
      for(S at=begin;at<end;++at)if(representatives[order[at]]==order[at])Finite(sums[order[at]]);
    });
    for(S at=begin;at<end;++at)stats_.local_dot_calls+=representatives[order[at]]==order[at];
    ++stats_.local_dot_batches;++stats_.deferred_local_groups;observed_=std::max(observed_,S(actual));
    stats_.local_contraction_seconds+=MPI_Wtime()-began;
  }
  template<class Consume> void Export(ScalapackNativeGemm& session,const Tensor& input,S owner,Consume consume,bool end=false){
    const auto loc=session.LocalLayout(input.matrix.global_shape,input.layout.tile);const auto grid=session.grid();const S tile=input.layout.tile;
    ++stats_.boundary_exports;
    Route(Mul(loc.local_rows,loc.local_columns),[&](S begin,S n,Entry* out){for(S at=0;at<n;++at){const S index=begin+at,i=index%loc.local_rows,j=index/loc.local_rows;const S row=(i/tile*grid[0]+loc.process_row)*tile+i%tile,col=(j/tile*grid[1]+loc.process_column)*tile+j%tile;
      out[at]={row*input.matrix.shape[1]+col,owner,input.matrix.data[j*input.matrix.leading_dimension+i]};}},[&](S index,C z){Need(rank_==owner,"measurement output reached wrong owner");Finite(z);consume(index,z);},end,owner);
  }
#include "measurement/measurement_selected_prefix.inc"
  template<class Selected,class Consume> void SelectedProducts(S block,S owner,S batch,
      const std::vector<C>& prefixes,Selected selected,Consume consume,
      const std::vector<S>* query_ids=nullptr,bool end_stage=true){
    std::optional<Buffer<S>> order;
    Phase(comm_,[&]{order.emplace(ledger_,batch,local::MemoryKind::kWorkspace);
      std::iota(order->begin(),order->end(),0);
      std::sort(order->begin(),order->end(),[&](S a,S b){return selected(a)==selected(b)?a<b:selected(a)<selected(b);});
    });
    if(SelectedScalarProducts(block,owner,batch,prefixes,*order,selected,consume,query_ids,end_stage))return;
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

#include "measurement/measurement_closed_cache.inc"
#include "measurement/measurement_terminal_cache.inc"
#include "measurement/measurement_spin_prefix.inc"
#include "measurement/measurement_suffix_cache.inc"
#include "measurement/measurement_ready_groups.inc"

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
      const auto h=Headroom();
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
  return ContractBlockImpl(block,owner,queries,left,batch_begin,query_ids,{},nullptr);
}
std::vector<std::vector<C>> Backend::ContractBlockImpl(S block,S owner,const std::vector<const Query*>& queries,
    const std::vector<const std::vector<C>*>& left,S batch_begin,const std::vector<S>& query_ids,
    const std::vector<bool>& close,const std::vector<C>* right){
  const auto s=Begin(block,owner,"expectation",0,batch_begin,query_ids.empty()?0:query_ids.front());std::vector<std::vector<C>> output;
  const auto closes=[&](S q){return !close.empty()&&close[q];};
  const bool fused=std::find(close.begin(),close.end(),true)!=close.end();
  Phase(comm_,[&]{Need(close.empty()||close.size()==queries.size(),"measurement closure flags differ");
    Need(!queries.empty()&&left.size()==queries.size()&&query_ids.size()==queries.size(),"measurement query batch invalid");event_.batch_begin=batch_begin;output.resize(queries.size());
    for(S q=0;q<queries.size();++q){Need(queries[q]&&left[q],"measurement query is null");const bool expectation=queries[q]->kind==Query::Kind::kExpectation;
      Need(rank_!=owner||left[q]->size()==(expectation?Mul(s.l,s.l):s.l),"measurement owner boundary shape differs");
      Need(!closes(q)||expectation,"amplitude cannot use expectation closure");
      if(expectation&&s.l==1&&rank_==owner)Finite((*left[q])[0]);
      if(!expectation)Need(queries[q]->physical_indices.size()>block&&queries[q]->physical_indices[block]<s.d,"measurement amplitude physical index invalid");
      if(rank_==owner)output[q].resize(closes(q)?1:expectation?Mul(s.r,s.r):s.r);}
  });
  if(fused&&std::find(close.begin(),close.end(),false)==close.end()&&
      ContractSuffixCache(block,owner,queries,left,query_ids,right,output))return output;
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
  // Only owner pointers identify shared parents. Other ranks may receive the
  // same empty vector for unrelated parents. Scalar-left panels share raw data
  // even when the scalar coefficients differ; outputs remain query-specific.
  std::array<S,2> batch_plan{1,0};
  Phase(comm_,[&]{if(rank_==owner){
    for(S q=0;q<queries.size();++q){
      if(queries[q]->kind!=Query::Kind::kExpectation){batch_plan[0]=0;continue;}
      if(!closes(q)||(s.l!=1&&left[q]!=left[0]))batch_plan[0]=0;
      bool unique=true;
      for(S p=0;p<q;++p)if(queries[p]->kind==Query::Kind::kExpectation&&left[p]==left[q]){unique=false;break;}
      if(unique)++batch_plan[1];
    }
    if(s.l==1)batch_plan[1]=1;
    Need(batch_plan[1]>0&&batch_plan[1]<=queries.size(),"measurement input parent count invalid");
  }});
  Mpi(MPI_Bcast(batch_plan.data(),Int(sizeof(batch_plan)),MPI_BYTE,Int(owner),comm_));
  const bool shared_closed=batch_plan[0]!=0;
  if(shared_closed&&ContractTerminalCache(block,owner,queries,left,query_ids,right,output))return output;
  if(shared_closed&&ContractClosedCache(block,owner,queries,left,query_ids,right,output))return output;
  if(!fused&&!amplitude_count&&ContractSpinPrefixes(block,owner,queries,left,query_ids,output))return output;
  const S live_inputs=batch_plan[1];
  const bool terminal=s.r==1,weighted_closure=fused&&right&&!terminal;
  const S physical_stride=terminal?s.r:s.l;
  std::optional<Buffer<S>> plan_flips;
  S plan_flip_count=0;
  if(shared_closed)Phase(comm_,[&]{
    plan_flips.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    for(S q=0;q<queries.size();++q)(*plan_flips)[q]=Compile(block,queries[q]->operators).flip;
    std::sort(plan_flips->begin(),plan_flips->end());
    plan_flip_count=S(std::unique(plan_flips->begin(),plan_flips->end())-plan_flips->begin());
  });
  S cache_bytes=0;Phase(comm_,[&]{
    // Transformed inputs are shared; propagated R-square outputs and all query
    // tables are not. Keep the graph's per-result reservations unchanged.
    const S tables=Mul(queries.size(),3*sizeof(Tensor)+4*sizeof(C)+8*sizeof(S));
    if(shared_closed){
      // Preserve the proven closed-batch floor: Q tables and one shared
      // environment/cache, without Q copies of an unused propagated result.
      cache_bytes=Add(QueryCache(s.l,s.r),tables);
    }else cache_bytes=Add(Add(Mul(live_inputs,Mul(sizeof(N),Mul(s.l,s.l))),
        Mul(queries.size(),Mul(sizeof(N),Mul(s.r,s.r)))),
        Add(Mul(queries.size(),QueryCache(0,0)),tables));
  });
  // Two source panels and their consumer views may coexist during an orbit.
  const S extra=weighted_closure?Add(Mul(queries.size(),sizeof(Tensor)),Mul(sizeof(N),Mul(s.r,s.r))):0;
  const auto plan_bytes=[&](S p)->S{
    return shared_closed?SharedPanelPlanBytes(s.l,s.r,p,plan_flip_count):0;
  };
  const S panel=Panel(live_inputs,Add(cache_bytes,extra),
      Add(Add(s.l==1?0:live_inputs,6),weighted_closure?(s.l==1?1:live_inputs):0),plan_bytes);
  const bool direct_flat=s.l==1&&!terminal;
  const auto closure_grid=Grid(Mul(panel,s.l),s.r,s.r);
  const auto first_grid=direct_flat?(shared_closed?closure_grid:Grid(s.r,s.r,Mul(panel,s.l))):Grid(s.l,Mul(panel,s.r),s.l);
  const auto next_grid=terminal?first_grid:shared_closed?closure_grid:Grid(s.r,s.r,Mul(panel,s.l));
  const S tile=direct_flat?KernelTile(next_grid,s.r,s.r,Mul(panel,s.l)):KernelTile(first_grid,s.l,Mul(panel,s.r),s.l);
  const S next_tile=terminal?tile:KernelTile(next_grid,s.r,s.r,Mul(panel,s.l));
  event_.process_grid=first_grid;event_.next_grid=next_grid;
  auto& first=Session(first_grid);auto& next=Session(next_grid);
  std::optional<Buffer<Tensor>> environments,results,weighted,closed_weighted;
  Tensor right_boundary;
  C right_scalar{1,0};
  if(fused&&right){
    if(terminal){
      Phase(comm_,[&]{if(rank_==owner){Need(right->size()==1,"scalar closure right shape differs");right_scalar=right->at(0);Finite(right_scalar);}});
      Mpi(MPI_Bcast(&right_scalar,1,MPI_CXX_DOUBLE_COMPLEX,Int(owner),comm_));++stats_.boundary_imports;
    }else right_boundary=Boundary(next,*right,owner,s.r,s.r,next_tile);
  }
  std::optional<Buffer<C>> scalars,terminal_sums,terminal_total;
  std::optional<Buffer<S>> parents,order,representatives;
  std::optional<Buffer<PhysicalAction>> actions;
  S expectation_count=0;int parent_bytes=0;
  Phase(comm_,[&]{
    environments.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    results.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    weighted.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    if(weighted_closure)closed_weighted.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    scalars.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    if(terminal||fused){
      terminal_sums.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
      if(rank_==owner)terminal_total.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    }
    parents.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    representatives.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    order.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    actions.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    parent_bytes=Int(Mul(queries.size(),sizeof(S)));
    for(S q=0;q<queries.size();++q){
      (*parents)[q]=shared_closed?0:q;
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
  if(!shared_closed)Mpi(MPI_Bcast(parents->data(),parent_bytes,MPI_BYTE,Int(owner),comm_));
  Phase(comm_,[&]{
    for(S q=0;q<queries.size();++q){
      (*representatives)[q]=q;
      if(queries[q]->kind!=Query::Kind::kExpectation)continue;
      for(S p=0;p<q;++p)if(queries[p]->kind==Query::Kind::kExpectation&&
          closes(q)==closes(p)&&(s.l==1||(*parents)[q]==(*parents)[p])&&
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
    if(!terminal&&!closes(q)&&(*representatives)[q]==q)(*results)[q]=Matrix(next,s.r,s.r,next_tile);
    if(closes(q))++stats_.fused_closure_queries;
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
  const MeasurementPanelXor xor_plan{terminal?s.r:s.l,next_tile,terminal?next_grid[1]:next_grid[0]};
  const bool panel_views=shared_closed&&xor_plan.enabled();
  const bool general_views=shared_closed&&!panel_views;
  std::optional<RouteWorkspaceScope> retained_route_scope;
  if(shared_closed)retained_route_scope.emplace(*this);
  std::optional<Tensor> peer_panel;
  std::optional<Tensor> shared_high_source;
  std::optional<local::MemoryReservation> permutation_memory;
  std::vector<MeasurementPanelPermutation> permutation_plans;
  std::optional<Buffer<N>> permutation_sent,permutation_received;
  std::optional<Buffer<MPI_Request>> permutation_requests;
  if(shared_closed){
    peer_panel=Tensor3(next,{s.l,panel,s.r},!terminal,next_tile);
    shared_high_source=Tensor3(next,{s.l,panel,s.r},!terminal,next_tile);
    Phase(comm_,[&]{
      const auto loc=next.LocalLayout(peer_panel->matrix.global_shape,next_tile);
      if(panel_views){
        Mul(peer_panel->matrix.storage_elements,sizeof(N));
        for(S q=0;q<queries.size();++q){
          const S mask=xor_plan.peer_mask((*actions)[q].flip&(panel-1));
          const S peer=terminal?loc.process_row*next_grid[1]+(loc.process_column^mask):
              (loc.process_row^mask)*next_grid[1]+loc.process_column;
          Need(peer<world_,"measurement XOR peer outside admitted grid");
          const S rows=LocalCount(peer_panel->matrix.global_shape[0],next_tile,peer/next_grid[1],next_grid[0]);
          const S columns=LocalCount(peer_panel->matrix.global_shape[1],next_tile,peer%next_grid[1],next_grid[1]);
          Need(rows==loc.local_rows&&columns==loc.local_columns,"measurement XOR peer extent differs");
        }
      }else{
        Need(plan_flips.has_value(),"general panel plan was not budgeted");
        for(S q=0;q<plan_flip_count;++q)(*plan_flips)[q]&=panel-1;
        std::sort(plan_flips->begin(),plan_flips->begin()+plan_flip_count);
        plan_flip_count=S(std::unique(plan_flips->begin(),plan_flips->begin()+plan_flip_count)-plan_flips->begin());
        const S axis=terminal?peer_panel->matrix.global_shape[1]:peer_panel->matrix.global_shape[0];
        const S processes=terminal?next_grid[1]:next_grid[0],coordinate=terminal?loc.process_column:loc.process_row;
        const S orthogonal=terminal?loc.local_rows:loc.local_columns;
        permutation_memory.emplace(ledger_->ReserveWorkspace(Mul(plan_flip_count,
            MeasurementPanelPermutation::MetadataBytes(axis,next_tile,processes,coordinate))));
        permutation_plans.reserve(plan_flip_count);
        for(S i=0;i<plan_flip_count;++i)permutation_plans.emplace_back(axis,physical_stride,next_tile,processes,coordinate,orthogonal,(*plan_flips)[i]);
        const S values=Mul(loc.local_rows,loc.local_columns),bytes=Mul(values,sizeof(N));
        permutation_sent.emplace(ledger_,values,local::MemoryKind::kWorkspace);
        permutation_received.emplace(ledger_,values,local::MemoryKind::kWorkspace);
        const S requests=Mul(2,Add(processes,bytes/S(INT_MAX)));Int(requests);
        permutation_requests.emplace(ledger_,requests,local::MemoryKind::kWorkspace);
        stats_.panel_permutation_plans+=plan_flip_count;
      }
    });
  }
  if(panel_views)Phase(comm_,[&]{
    // Keep each physical flip's sign variants together, while grouping flips
    // that consume the same high source and the same remote owner panel.
    const PhysicalActionOrder ordering{actions.value().data(),panel,xor_plan};
    std::sort(order.value().begin(),order.value().begin()+expectation_count,std::cref(ordering));
  });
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
    Phase(comm_,[&]{for(auto& cached:*weighted)cached=Tensor{};if(closed_weighted)for(auto& cached:*closed_weighted)cached=Tensor{};});
    std::optional<Tensor> flipped,high_source;
    S previous_high=std::numeric_limits<S>::max(),peer_high=std::numeric_limits<S>::max(),previous_peer=0;
    S input_local_mask=0;const Tensor* viewed_input=nullptr;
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
      input_local_mask=0;
      if(action.flip!=previous_flip){
        flipped.reset();
        const S high=action.flip&~(panel-1);S low=action.flip&(panel-1);
        const Tensor* source=nullptr;
        if(!high)source=&*raw_flat;
        else if(pair_flip&&high==pair_flip){
          auto& partner=flats[1-part];
          if(!partner)partner=Reshape(first,*sources[1-part],next,!terminal,next_tile);
          source=&*partner;++stats_.paired_panel_reuses;
        }else if(!shared_closed){
          // Propagating/specified-query work keeps its direct full-mask import;
          // a one-off high+low flip must not acquire a second routing pass.
          high_source.reset();high_source=Import(next,block,start,panel,!terminal,next_tile,action.flip);
          source=&*high_source;low=0;
        }else{
          if(high!=previous_high){
            ImportInto(next,block,start,panel,!terminal,*shared_high_source,high);
            previous_high=high;
          }else ++stats_.panel_source_reuses;
          source=&*shared_high_source;
        }
        if(panel_views){
          const S peer_mask=xor_plan.peer_mask(low);
          if(!peer_mask){viewed_input=source;++stats_.local_panel_views;}
          else{
            if(peer_high!=high||previous_peer!=peer_mask){
              ExchangePanel(next,*source,*peer_panel,peer_mask,!terminal);
              peer_high=high;previous_peer=peer_mask;
            }else ++stats_.peer_panel_reuses;
            viewed_input=&*peer_panel;
          }
        }else if(general_views&&low){
          const auto at_plan=std::lower_bound(permutation_plans.begin(),permutation_plans.end(),low,
              [](const MeasurementPanelPermutation& plan,S mask){return plan.flip()<mask;});
          ExchangePermutedPanel(next,*source,*peer_panel,*at_plan,!terminal,
              *permutation_sent,*permutation_received,*permutation_requests);
          viewed_input=&*peer_panel;
        }else if(low){
          flipped=PermutePanel(next,*source,low);viewed_input=&*flipped;
        }else viewed_input=source;
        previous_flip=action.flip;
      }else ++stats_.shared_input_reuses;
      if(panel_views)input_local_mask=xor_plan.local_mask(action.flip&(panel-1));
      const Tensor& input=*viewed_input;
      if(terminal||closes(q)){
        const Tensor* closed_input=x_next;
        if(closes(q)&&right&&!terminal){
          auto& cached=(*closed_weighted)[s.l==1?0:parent];
          if(cached.matrix.global_shape[0]==0){
            cached=Allocate(next,x_next->layout);
            Gemm(next,Op::kNoTranspose,Op::kNoTranspose,*x_next,right_boundary,cached);
          }else ++stats_.shared_right_gemm_reuses;
          closed_input=&cached;
        }
        if(shared_closed){
          S end=at+1;
          while(end<expectation_count&&(*actions)[(*order)[end]].flip==action.flip)++end;
          LocalTerminalDots(next,input,*closed_input,start,!terminal,*order,*actions,*representatives,
              at,end,*terminal_sums,input_local_mask);
          Emit("local_group");
          at=end-1;
        }else (*terminal_sums)[q]+=LocalTerminalDot(next,input,*closed_input,start,action.sign,!terminal);
        continue;
      }
      std::optional<Tensor> signed_input;
      if(action.sign)signed_input=Transform(next,input,[&](S row,S){return Sign(start+row/s.l,action.sign);});
      Gemm(next,Op::kConjugateTranspose,Op::kNoTranspose,signed_input?*signed_input:input,*x_next,(*results)[q],event_.panel!=0);
    }
    // Release cached panels before admitting the next physical panel.
    Phase(comm_,[&]{for(auto& cached:*weighted)cached=Tensor{};if(closed_weighted)for(auto& cached:*closed_weighted)cached=Tensor{};});
    }
  }
  S last_expectation=0;
  for(S q=0;q<queries.size();++q)if(queries[q]->kind==Query::Kind::kExpectation&&(*representatives)[q]==q)last_expectation=q;
  if(terminal||fused){
    const double began=MPI_Wtime();C dummy{};
    Mpi(MPI_Reduce(terminal_sums->data(),rank_==owner?terminal_total->data():&dummy,
        Int(queries.size()),MPI_CXX_DOUBLE_COMPLEX,MPI_SUM,Int(owner),comm_));
    stats_.communication_seconds+=MPI_Wtime()-began;
    if(rank_!=owner)stats_.remote_sent_bytes+=Mul(queries.size(),sizeof(C));
    Phase(comm_,[&]{
      for(S q=0;q<queries.size();++q)if(queries[q]->kind==Query::Kind::kExpectation&&(*representatives)[q]==q&&(terminal||closes(q))){
        ++stats_.boundary_exports;
        if(rank_==owner){Finite((*terminal_total)[q]);output[q][0]=(*terminal_total)[q];}
      }
    });
    event_.query=last_expectation;event_.query_id=query_ids[last_expectation];
  }
  if(!terminal)for(S q=0;q<queries.size();++q)if(queries[q]->kind==Query::Kind::kExpectation&&(*representatives)[q]==q&&!closes(q)){
    event_.query=q;event_.query_id=query_ids[q];
    Export(next,(*results)[q],owner,[&](S index,C z){output[q][(index%s.r)*s.r+index/s.r]=z;});
  }
  Phase(comm_,[&]{if(rank_==owner){
    // Copy followers before scaling representatives. Never divide by a small
    // coefficient: underflowed or zero factors remain finite zero outputs.
    for(int pass=0;pass<2;++pass)for(S q=0;q<queries.size();++q){
      if(queries[q]->kind!=Query::Kind::kExpectation)continue;
      const S representative=(*representatives)[q];
      if((representative==q)!=(pass==1))continue;
      const C factor=(*actions)[q].coefficient*(s.l==1?(*scalars)[q]:C(1))*(closes(q)?right_scalar:C(1));Finite(factor);
      for(S at=0;at<output[q].size();++at){const C z=output[representative][at]*factor;Finite(z);output[q][at]=z;}
    }
  } Emit("end");});
  return output;
}

std::vector<C> Backend::ContractRight(S block,S owner,const std::vector<C>& right){
  const auto s=Begin(block,owner,"right_environment");std::vector<C> output;
  Phase(comm_,[&]{if(rank_==owner)output.resize(Mul(s.l,s.l));});S panel=Panel(1);
  if(s.r==1){
    C scalar{};Phase(comm_,[&]{if(rank_==owner){Need(right.size()==1,"scalar right boundary shape differs");scalar=right[0];Finite(scalar);}});
    Mpi(MPI_Bcast(&scalar,1,MPI_CXX_DOUBLE_COMPLEX,Int(owner),comm_));++stats_.boundary_imports;
    const auto grid=Grid(s.l,s.l,panel);event_.process_grid=grid;event_.next_grid=grid;
    auto& session=Session(grid);const S tile=KernelTile(grid,s.l,s.l,panel);
    const auto budget=RightWindow(block,session,tile,panel);
    std::optional<local::MemoryReservation> library_memory;
    Phase(comm_,[&]{if(budget.library_bytes)library_memory.emplace(ledger_->ReserveWorkspace(budget.library_bytes));
      Emit(budget.count>panel?"right_window":"right_window_fallback");});
    panel=budget.count;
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
  const auto budget=SamplingPanel(block,rows,false,Panel(rows));
  std::optional<local::MemoryReservation> library_memory;
  Phase(comm_,[&]{library_memory.emplace(ledger_->ReserveWorkspace(budget.library_bytes));});
  const S panel=budget.count;const std::array<S,2> grid{world_,1};
  const auto compute_grid=SamplingRowGrid(rows,panel);
  event_.process_grid=compute_grid;event_.next_grid=grid;
  auto& session=Session(grid);auto& compute=Session(compute_grid);
  const S tile=KernelTile(grid,rows,panel,s.l),compute_tile=KernelTile(compute_grid,rows,panel,s.l);
  auto prefix=Boundary(compute,prefixes,owner,rows,s.l,compute_tile);
  std::vector<S> local_rows;std::optional<measurement::StreamingConditionalCdf> cdf;
  Phase(comm_,[&]{
    const auto loc=session.LocalLayout({rows,panel},tile);local_rows.resize(loc.local_rows);
    for(S i=0;i<local_rows.size();++i)local_rows[i]=(i/tile*grid[0]+loc.process_row)*tile+i%tile;
    cdf.emplace(s.d,rows,local_rows,shot_rows,uniforms,policy);
  });
  const bool remap=compute_grid!=grid||compute_tile!=tile;
  std::optional<local::MemoryReservation> probability_metadata;
  std::optional<MeasurementProbabilityPanel> probability_plan;
  std::optional<Buffer<double>> sent_probabilities,received_probabilities;
  // Reuse counts, offsets and storage across physical panels. Geometry is
  // already collective and fixed for this block/batch: no counts exchange.
  if(remap)Phase(comm_,[&]{
    probability_metadata.emplace(ledger_->ReserveWorkspace(MeasurementProbabilityPanel::MetadataBytes(rows,world_)));
    probability_plan.emplace(rows,panel,compute_grid,compute_tile,tile,rank_);
    sent_probabilities.emplace(ledger_,probability_plan->send_size(),local::MemoryKind::kWorkspace);
    received_probabilities.emplace(ledger_,probability_plan->receive_size(),local::MemoryKind::kWorkspace);
    ++stats_.probability_route_plans;
  });
  for(S start=0;start<s.d;start+=panel){
    event_.panel=start/panel;++stats_.panels;Emit("panel");
    auto a=Import(compute,block,start,panel,false,compute_tile);
    auto product=Tensor3(compute,{rows,panel,1},false,compute_tile);
    Gemm(compute,Op::kNoTranspose,Op::kNoTranspose,prefix,a,product);
    if(remap){
      const auto& plan=*probability_plan;
      Phase(comm_,[&]{
        const double began=MPI_Wtime();
        const S actual=measurement::ParallelCdfRows(plan.local_source_columns(),threads,[&](S j){
          for(S i=0;i<plan.local_source_rows();++i){
            const double value=std::norm(Complex(product.matrix.data[j*product.matrix.leading_dimension+i]));
            if(!std::isfinite(value))throw local::NumericalFailure("probability panel nonfinite squared norm");
            (*sent_probabilities)[plan.PackIndex(i,j)]=value;
          }
        });
        stats_.probability_route_pack_seconds+=MPI_Wtime()-began;
        observed_=std::max(observed_,actual);
      });
      double dummy=0;const double began=MPI_Wtime();
      Mpi(MPI_Alltoallv(sent_probabilities->empty()?&dummy:sent_probabilities->data(),
          plan.send_counts.data(),plan.send_offsets.data(),MPI_DOUBLE,
          received_probabilities->empty()?&dummy:received_probabilities->data(),
          plan.receive_counts.data(),plan.receive_offsets.data(),MPI_DOUBLE,comm_));
      const double elapsed=MPI_Wtime()-began;
      stats_.probability_route_seconds+=elapsed;stats_.communication_seconds+=elapsed;
      ++stats_.probability_route_calls;
      const S bytes=Mul(plan.remote_values(),sizeof(double));
      stats_.probability_route_bytes+=bytes;stats_.remote_sent_bytes+=bytes;
    }
    Emit("cdf_begin");
    Phase(comm_,[&]{
      const double began=MPI_Wtime();
      const S actual=measurement::ParallelCdfRows(local_rows.size(),threads,[&](S i){
        for(S p=0;p<panel;++p){
          const double probability=remap?(*received_probabilities)[probability_plan->ReceiveIndex(i,p)]:
              std::norm(Complex(product.matrix.data[p*product.matrix.leading_dimension+i]));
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
  Phase(comm_,[&]{Need(batch>0,"measurement prefix batch is empty");if(rank_==owner&&!sink)output.resize(Mul(batch,s.d));});S panel=Panel(batch);
  const bool scalar_prefix=s.l==1&&batch==1;
  std::optional<local::MemoryReservation> library_memory;
  const auto budget=scalar_prefix?SamplingPanel(block,batch,true,panel):
      GenericSamplingPanel(block,batch,owner,right!=nullptr,panel);panel=budget.count;
  Phase(comm_,[&]{library_memory.emplace(ledger_->ReserveWorkspace(budget.library_bytes));});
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
