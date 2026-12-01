#include "platform/scalapack_native_tensor.h"
#include "platform/native_tensor_route_geometry.h"
#include "platform/native_gate_layout_policy.h"
#include "benchmark/factor_stage_profile.h"
#include "local/local_errors.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <exception>
#include <limits>
#include <numeric>
#include <optional>
#include <type_traits>
#if defined(_OPENMP)
#include <omp.h>
#endif

namespace sam::platform {
// Defined only in this numerical producer/consumer translation unit.
struct NativeTensorGemmValidation {
  static void Cover(NativeGemmPanelCallbacks& callbacks){callbacks.tensor_finite_coverage_=true;}
};
namespace {
using S=std::size_t;
using N=ScalapackComplex128;
S Mul(S a,S b){return local::CheckedMultiply({a,b});}
void Require(bool b,const char* s){if(!b)throw local::LocalInputError(s);}
void Mpi(int r){if(r!=MPI_SUCCESS)throw local::InternalFault("native tensor MPI failure");}
int Int(S n){Require(n<=INT_MAX,"native tensor MPI count exceeds INT_MAX");return static_cast<int>(n);}
int PackingThreads(S elements,int maximum,S threshold) noexcept {
  return elements==0||elements<threshold?1:maximum;
}
template<class F> void Agreement(NativeTensorStatistics* stats,F body){
  const double began=stats?MPI_Wtime():0;body();
  if(stats){stats->redistribution_agreement_seconds+=MPI_Wtime()-began;++stats->redistribution_agreement_calls;}
}
template<class F> void Phase(MPI_Comm comm,F body,NativeTensorStatistics* stats=nullptr){
  std::exception_ptr error;int code=0;
  try{body();}catch(const std::bad_alloc&){error=std::current_exception();code=1;}
  catch(const local::ResourceLimit&){error=std::current_exception();code=1;}
  catch(const local::NumericalFailure&){error=std::current_exception();code=2;}
  catch(...){error=std::current_exception();code=3;}
  int all=0;Agreement(stats,[&]{Mpi(MPI_Allreduce(&code,&all,1,MPI_INT,MPI_MAX,comm));});
  if(!all)return;
  if(error)std::rethrow_exception(error);
  if(all==1)throw local::ResourceLimit("native tensor peer allocation failed");
  if(all==2)throw local::NumericalFailure("native tensor peer nonfinite result");
  throw local::LocalInputError("native tensor peer preparation failed");
}
S Extent(const NativeTensorLayout& l,const std::vector<S>& axes){S n=1;for(auto a:axes)n=Mul(n,l.extents.at(a));return n;}
// Sufficient metadata-only proof, after layout validation. With identical
// grid/tile/rank order, owner coordinates cannot change on an undistributed
// dimension, on an unchanged matrix coordinate, or within its first tile.
// Unproved cases retain the normal bounded-route eligibility calculation.
bool ProvablyLocalTensorRoute(const ScalapackNativeGemm& from,const NativeTensorLayout& source,
    const ScalapackNativeGemm& to,const NativeTensorLayout& target){
  if(from.grid()!=to.grid()||from.rank_order()!=to.rank_order()||source.tile!=target.tile)return false;
  for(S dimension=0;dimension<2;++dimension){
    if(from.grid()[dimension]==1)continue;
    const auto& a=dimension?source.column_axes:source.row_axes;
    const auto& b=dimension?target.column_axes:target.row_axes;
    S i=0,j=0;
    for(;;){while(i<a.size()&&source.extents[a[i]]==1)++i;while(j<b.size()&&target.extents[b[j]]==1)++j;
      if(i==a.size()||j==b.size()||a[i]!=b[j])break;
      ++i;++j;
    }
    if(i==a.size()&&j==b.size())continue;
    if(Extent(source,a)<=source.tile&&Extent(target,b)<=target.tile)continue;
    return false;
  }
  return true;
}
std::array<S,64> Coordinates(const NativeTensorLayout& l,S row,S col){
  std::array<S,64> result{};
  for(S k=l.row_axes.size();k-->0;){const auto a=l.row_axes[k];result[a]=row%l.extents[a];row/=l.extents[a];}
  for(S k=l.column_axes.size();k-->0;){const auto a=l.column_axes[k];result[a]=col%l.extents[a];col/=l.extents[a];}
  return result;
}
bool Same(const NativeTensorLayout& a,const NativeTensorLayout& b){return a.extents==b.extents&&a.row_axes==b.row_axes&&a.column_axes==b.column_axes&&a.tile==b.tile;}
bool Transposed(const NativeTensorLayout& a,const NativeTensorLayout& b){return a.extents==b.extents&&a.row_axes==b.column_axes&&a.column_axes==b.row_axes;}
void Word(std::uint64_t& h,S x){for(unsigned i=0;i<64;i+=8){h^=(static_cast<std::uint64_t>(x)>>i)&255;h*=UINT64_C(1099511628211);}}
void AgreeLayout(MPI_Comm comm,const NativeTensorLayout& l,NativeTensorStatistics* stats=nullptr){
  std::uint64_t h=UINT64_C(1469598103934665603);
  for(const auto* v:{&l.extents,&l.row_axes,&l.column_axes}){Word(h,v->size());for(auto x:*v)Word(h,x);}Word(h,l.tile);
  const std::array<std::uint64_t,2> in{h,~h};std::array<std::uint64_t,2> out{};
  Agreement(stats,[&]{Mpi(MPI_Allreduce(in.data(),out.data(),2,MPI_UINT64_T,MPI_MIN,comm));});
  Require(out[0]==~out[1],"native tensor layouts disagree across ranks");
}
ScalapackLocalMatrixLayout Validate(const ScalapackNativeGemm& session,const NativeDistributedTensor& t){
  const auto shape=NativeTensorMatrixShape(t.layout);const auto& v=t.matrix;
  Require(v.grid_identity==session.grid_identity()&&v.global_shape==shape&&v.shape==shape&&v.origin==std::array<S,2>{0,0}&&v.tile==t.layout.tile,"native tensor matrix binding differs");
  Require(v.lifetime&&v.lease&&v.lease->BelongsTo(session.ledger()),"native tensor has no matching lease");
  const auto local=session.LocalLayout(shape,v.tile);
  Int(v.leading_dimension);
  Require(v.leading_dimension>=local.leading_dimension&&v.storage_elements>=Mul(v.leading_dimension,local.local_columns),"native tensor local capacity differs");
  Require(v.storage_elements==0||v.data,"native tensor data is absent");
  Require(reinterpret_cast<std::uintptr_t>(v.data)%alignof(N)==0,"native tensor data alignment differs");
  Require(Mul(v.storage_elements,sizeof(N))<=v.lease->bytes(),"native tensor allocation exceeds lease");return local;
}
std::array<S,2> Global(const ScalapackNativeGemm& s,const ScalapackLocalMatrixLayout& l,S tile,S i,S j){return {(i/tile*s.grid()[0]+l.process_row)*tile+i%tile,(j/tile*s.grid()[1]+l.process_column)*tile+j%tile};}
struct Entry { std::uint64_t offset; N value; };
struct Elapsed {
  double* result;double start;
  explicit Elapsed(double* output):result(output),start(output?MPI_Wtime():0){}
  ~Elapsed(){if(result)*result+=MPI_Wtime()-start;}
};
static_assert(sizeof(Entry)==24,"native transfer entry ABI differs");
// One bounded frame engine for tensor permutations and streamed gate outputs.
// Each sender contributes at most F entries; an arbitrary NEXT can concentrate
// all P senders on one receiver, so receive capacity is bounded by P*F.
class TensorRedistribution {
 public:
  using Route=std::pair<S,Entry>;
  TensorRedistribution(const ScalapackNativeGemm& from,const NativeTensorLayout& source,
      const ScalapackNativeGemm& to,NativeDistributedTensor& destination,MPI_Comm comm,
      S frame,S count,NativeTensorStatistics* stats,bool retain_safety=true,bool compiled=false)
      :source_(source),to_(to),destination_(destination),comm_(comm),stats_(stats),
       size_(from.logical_size()),rank_(from.logical_rank()){
    std::uint64_t local_frame=frame,common_frame=0,local_count=count,maximum=0;
    Agreement(stats_,[&]{Mpi(MPI_Allreduce(&local_frame,&common_frame,1,MPI_UINT64_T,MPI_MIN,comm_));});
    Agreement(stats_,[&]{Mpi(MPI_Allreduce(&local_count,&maximum,1,MPI_UINT64_T,MPI_MAX,comm_));});
    frame_=static_cast<S>(common_frame);maximum_=static_cast<S>(maximum);
    Phase(comm_,[&]{Elapsed setup(stats_?&stats_->redistribution_setup_seconds:nullptr);
      Require(frame_>0,"native tensor frame is zero");Int(Mul(Mul(frame_,size_),sizeof(Entry)));
      safety_.emplace(to_.ledger()->ReserveWorkspace(to_.safety_reserve_bytes()));
      metadata_.emplace(to_.ledger()->ReserveWorkspace(Mul(size_,sizeof(S)+5*sizeof(int))));
      const S capacity=std::min(frame_,count);
      route_lease_.emplace(to_.ledger()->ReserveWorkspace(Mul(capacity,sizeof(Entry)+sizeof(S))));
      routes_.resize(capacity);owners_.resize(capacity);leading_.resize(size_);
      counts_.resize(size_);incoming_.resize(size_);offsets_.resize(size_);in_offsets_.resize(size_);cursor_.resize(size_);
      Require(routes_.capacity()<=capacity&&owners_.capacity()<=capacity&&leading_.capacity()<=size_,"native tensor route cache exceeds admission");
      for(const auto* v:{&counts_,&incoming_,&offsets_,&in_offsets_,&cursor_})Require(v->capacity()<=size_,"native tensor route metadata exceeds admission");
      if(compiled){geometry_lease_.emplace(to_.ledger()->ReserveWorkspace(sizeof(NativeTensorRouteGeometry)));geometry_=std::make_unique<NativeTensorRouteGeometry>(source_,destination_.layout);}
      const auto& target=destination_.layout;
      for(S slot=0;slot<size_;++slot){const S pr=slot/to_.grid()[1],blocks=destination_.matrix.global_shape[0]/target.tile;
        leading_[to_.rank_order()[slot]]=std::max<S>(1,(blocks/to_.grid()[0]+(pr<blocks%to_.grid()[0]?1:0))*target.tile+(pr==blocks%to_.grid()[0]?destination_.matrix.global_shape[0]%target.tile:0));}
      for(S dimension=0;dimension<2;++dimension){S factor=1;const auto& axes=dimension?target.column_axes:target.row_axes;
        for(S k=axes.size();k-->0;){stride_[axes[k]][dimension]=factor;factor=Mul(factor,target.extents[axes[k]]);}}
    },stats_);
    // During streamed callbacks the enclosing GEMM already holds at least this
    // guard in the same ledger. Do not double-charge the frozen envelope.
    if(!retain_safety)safety_.reset();
  }
  S maximum()const noexcept{return maximum_;}
  S frame()const noexcept{return frame_;}
  Route Map(S row,S column,N value){
    const auto contribution=[&](const std::vector<S>& axes,S coordinate){std::array<S,2> p{};
      for(S k=axes.size();k-->0;){const S axis=axes[k],digit=coordinate%source_.extents[axis];coordinate/=source_.extents[axis];p[0]+=digit*stride_[axis][0];p[1]+=digit*stride_[axis][1];}return p;};
    std::array<S,2> p{};
    if(geometry_){const auto before=geometry_->decodes();p=geometry_->Map(row,column);if(stats_)stats_->redistribution_coordinate_decodes+=geometry_->decodes()-before;}
    else{if(column!=cached_column_){column_=contribution(source_.column_axes,column);cached_column_=column;if(stats_)++stats_->redistribution_coordinate_decodes;}
    p=contribution(source_.row_axes,row);p[0]+=column_[0];p[1]+=column_[1];if(stats_)++stats_->redistribution_coordinate_decodes;}
    const S tile=destination_.layout.tile,pr=p[0]/tile%to_.grid()[0],pc=p[1]/tile%to_.grid()[1];
    const S owner=to_.rank_order()[pr*to_.grid()[1]+pc];
    const S li=p[0]/tile/to_.grid()[0]*tile+p[0]%tile,lj=p[1]/tile/to_.grid()[1]*tile+p[1]%tile;
    return {owner,{static_cast<std::uint64_t>(lj*leading_[owner]+li),value}};
  }
  // slots is uniform across ranks. A missing local source consumes a slot,
  // without a payload; empty senders still execute every frame agreement.
  // A partially filled cache survives packed callbacks, without extra storage.
  template<class Producer> void Consume(S slots,Producer producer,bool final){
    S consumed=0;
    while(consumed<slots){const S take=std::min(frame_-pending_,slots-consumed);
      const bool flush=pending_+take==frame_||(final&&consumed+take==slots);
      Phase(comm_,[&]{{Elapsed mapping(stats_?&stats_->redistribution_mapping_seconds:nullptr);
        for(S at=0;at<take;++at)if(const auto e=producer(consumed+at)){
          Require(used_<routes_.size()&&e->first<size_,"native tensor route exceeds bounded capacity");
          if(!std::isfinite(e->second.value.real)||!std::isfinite(e->second.value.imag))throw local::NumericalFailure("native tensor input is nonfinite");
          routes_[used_]=e->second;owners_[used_++]=e->first;}}
        if(flush)Prepare();
      },stats_);
      pending_+=take;consumed+=take;
      if(flush)Exchange();
    }
    if(final&&pending_){Phase(comm_,[&]{Prepare();},stats_);Exchange();}
  }
  void Record(){if(stats_){++stats_->redistribution_passes;stats_->remote_sent_values+=sent_;stats_->remote_received_values+=received_;stats_->local_repacked_values+=local_values_;
    stats_->redistribution_wire_sent_bytes+=sent_*sizeof(Entry);stats_->redistribution_wire_received_bytes+=received_*sizeof(Entry);}}
 private:
  void Prepare(){
    {Elapsed mapping(stats_?&stats_->redistribution_mapping_seconds:nullptr);std::fill(counts_.begin(),counts_.end(),0);remote_=0;
      for(S at=0;at<used_;++at)if(owners_[at]!=rank_){counts_[owners_[at]]+=sizeof(Entry);remote_=1;}}
    {Elapsed apply(stats_?&stats_->redistribution_receive_apply_seconds:nullptr);for(S at=0;at<used_;++at)if(owners_[at]==rank_){const auto& e=routes_[at];
      Require(e.offset<destination_.matrix.storage_elements,"native tensor local offset exceeds destination");destination_.matrix.data[e.offset]=e.value;++local_values_;}}
  }
  void Exchange(){
    int any=0;
    {Elapsed communication(stats_?&stats_->redistribution_communication_seconds:nullptr);Agreement(stats_,[&]{Mpi(MPI_Allreduce(&remote_,&any,1,MPI_INT,MPI_MAX,comm_));});}
    if(stats_)++stats_->redistribution_frames;
    if(any){
      {Elapsed communication(stats_?&stats_->redistribution_communication_seconds:nullptr);Mpi(MPI_Alltoall(counts_.data(),1,MPI_INT,incoming_.data(),1,MPI_INT,comm_));}
      std::optional<local::MemoryReservation> buffers;std::vector<Entry> send,recv;
      Phase(comm_,[&]{Elapsed packing(stats_?&stats_->redistribution_packing_seconds:nullptr);Elapsed send_packing(stats_?&stats_->redistribution_send_pack_seconds:nullptr);
        S send_total=0,recv_total=0;
        for(S peer=0;peer<size_;++peer){Require(incoming_[peer]>=0&&incoming_[peer]%sizeof(Entry)==0&&S(incoming_[peer])/sizeof(Entry)<=frame_,"native tensor receive frame is malformed");
          offsets_[peer]=Int(send_total);in_offsets_[peer]=Int(recv_total);send_total=local::CheckedAdd({send_total,S(counts_[peer])});recv_total=local::CheckedAdd({recv_total,S(incoming_[peer])});}
        Int(send_total);Int(recv_total);buffers.emplace(to_.ledger()->ReserveWorkspace(local::CheckedAdd({send_total,recv_total})));
        send.resize(send_total/sizeof(Entry));recv.resize(recv_total/sizeof(Entry));Require(send.capacity()<=send_total/sizeof(Entry)&&recv.capacity()<=recv_total/sizeof(Entry),"native tensor route payload exceeds admission");cursor_=offsets_;
        for(S at=0;at<used_;++at)if(owners_[at]!=rank_){send[S(cursor_[owners_[at]])/sizeof(Entry)]=routes_[at];cursor_[owners_[at]]+=sizeof(Entry);}
      },stats_);
      Entry dummy{};
      {Elapsed communication(stats_?&stats_->redistribution_communication_seconds:nullptr);Mpi(MPI_Alltoallv(send.empty()?&dummy:send.data(),counts_.data(),offsets_.data(),MPI_BYTE,recv.empty()?&dummy:recv.data(),incoming_.data(),in_offsets_.data(),MPI_BYTE,comm_));}
      Phase(comm_,[&]{Elapsed packing(stats_?&stats_->redistribution_packing_seconds:nullptr);Elapsed apply(stats_?&stats_->redistribution_receive_apply_seconds:nullptr);
        for(const auto& e:recv){Require(e.offset<destination_.matrix.storage_elements,"native tensor received offset exceeds destination");destination_.matrix.data[e.offset]=e.value;}
      },stats_);
      sent_+=send.size();received_+=recv.size();
    }
    used_=pending_=0;
  }
  const NativeTensorLayout& source_;const ScalapackNativeGemm& to_;NativeDistributedTensor& destination_;
  MPI_Comm comm_;NativeTensorStatistics* stats_;S size_,rank_,frame_=0,maximum_=0,used_=0,pending_=0;
  S cached_column_=std::numeric_limits<S>::max();std::array<S,2> column_{};std::array<std::array<S,2>,64> stride_{};
  std::optional<local::MemoryReservation> safety_,metadata_,route_lease_,geometry_lease_;
  std::unique_ptr<NativeTensorRouteGeometry> geometry_;
  std::vector<Entry> routes_;std::vector<S> owners_,leading_;std::vector<int> counts_,incoming_,offsets_,in_offsets_,cursor_;
  int remote_=0;std::uint64_t sent_=0,received_=0,local_values_=0;
};
struct PackedAxes {
  bool preserving=true;
  std::array<S,2> counts{};
  std::array<std::array<S,2>,2> local_strides{};
  std::array<std::array<S,2>,4> deltas{};
};
struct PartnerAxes {
  PackedAxes local;
  bool supported=true;
  S partners=1;
  std::array<S,2> process_masks{};
  std::array<std::array<S,2>,4> processes{};
};
PartnerAxes DescribePartnerAxes(const NativeTensorLayout& layout,const std::vector<S>& axes,std::array<S,2> grid){
  NativeTensorMatrixShape(layout);PartnerAxes out;
  const auto power=[](S value){return value&&!(value&(value-1));};
  if(!power(layout.tile)||!power(grid[0])||!power(grid[1])){out.supported=false;return out;}
  Require(axes.size()==1||axes.size()==2,"native partner gate needs physical axes");
  std::array<S,64> strides{},dimensions{};
  for(S dim=0;dim<2;++dim){S stride=1;const auto& order=dim?layout.column_axes:layout.row_axes;
    for(S at=order.size();at-->0;){strides[order[at]]=stride;dimensions[order[at]]=dim;stride=Mul(stride,layout.extents[order[at]]);}}
  for(S at=0;at<axes.size();++at){const S axis=axes[at];
    Require(axis&&axis+1<layout.extents.size()&&layout.extents[axis]==2&&std::find(axes.begin(),axes.begin()+at,axis)==axes.begin()+at,"native partner gate axis is invalid");
    const S dim=dimensions[axis],stride=strides[axis],period=Mul(layout.tile,grid[dim]);
    if(!power(stride)){out.supported=false;return out;}
    const bool process=stride>=layout.tile&&stride<period;
    const S delta=process?stride/layout.tile:stride>=period?stride/grid[dim]:stride;
    if(process){out.process_masks[dim]|=delta;out.partners*=2;}
    else out.local.local_strides[dim][out.local.counts[dim]++]=delta;
    for(S basis=0;basis<(S(1)<<axes.size());++basis)if(basis&(S(1)<<(axes.size()-at-1)))
      (process?out.processes[basis][dim]:out.local.deltas[basis][dim])+=delta;
  }
  for(S dim=0;dim<2;++dim)std::sort(out.local.local_strides[dim].begin(),out.local.local_strides[dim].begin()+out.local.counts[dim]);
  return out;
}
PackedAxes DescribePackedAxes(const NativeTensorLayout& layout,const std::vector<S>& axes,std::array<S,2> grid){
  NativeTensorMatrixShape(layout);Require(grid[0]&&grid[1],"native packed gate process grid is empty");
  Require(axes.size()==1||axes.size()==2,"native packed gate needs one or two axes");
  std::array<S,64> strides{},dimensions{};PackedAxes result;
  for(S dimension=0;dimension<2;++dimension){S stride=1;const auto& order=dimension?layout.column_axes:layout.row_axes;
    for(S at=order.size();at-->0;){strides[order[at]]=stride;dimensions[order[at]]=dimension;stride=Mul(stride,layout.extents[order[at]]);}}
  for(S at=0;at<axes.size();++at){const auto axis=axes[at];Require(axis&&axis+1<layout.extents.size()&&layout.extents[axis]==2&&std::find(axes.begin(),axes.begin()+at,axis)==axes.begin()+at,"native packed gate physical axis is invalid");
    const S dimension=dimensions[axis],stride=strides[axis],period=Mul(layout.tile,grid[dimension]);S local_stride=0;
    if(grid[dimension]==1)local_stride=stride;
    else if(stride%period==0)local_stride=stride/grid[dimension];
    else if(stride<=layout.tile/2&&layout.tile%(2*stride)==0)local_stride=stride;
    else{result.preserving=false;continue;}
    result.local_strides[dimension][result.counts[dimension]++]=local_stride;
    for(S basis=0;basis<(S(1)<<axes.size());++basis)if(basis&(S(1)<<(axes.size()-at-1)))result.deltas[basis][dimension]+=local_stride;
  }
  for(S dimension=0;dimension<2;++dimension)std::sort(result.local_strides[dimension].begin(),result.local_strides[dimension].begin()+result.counts[dimension]);
  return result;
}
NativeDistributedTensor PackedGate(const ScalapackNativeGemm& source_session,const NativeDistributedTensor& source,
    const std::vector<S>& axes,const std::vector<sam::Complex>& gate,const NativePackedGateContext& context,
    const NativeTensorPackedGatePlan& plan,MPI_Comm comm,NativeTensorStatistics* stats,
    const NativeTensorLayout* next=nullptr,S route_frame=0){
  const auto& packed=*context.session;ScalapackLocalMatrixLayout source_local{};PackedAxes mapping;
  S row_groups=0,local_groups=0;std::array<S,4> offsets{};int threads=1;
  Phase(comm,[&]{source_local=Validate(source_session,source);mapping=DescribePackedAxes(source.layout,axes,source_session.grid());
    Require(mapping.preserving,"native packed gate changes an input owner");threads=Int(context.threads);Require(threads>0,"native packed gate thread count is zero");
    const S row_factor=S(1)<<mapping.counts[0],column_factor=S(1)<<mapping.counts[1];
    Require(source_local.local_rows%row_factor==0&&source_local.local_columns%column_factor==0,"native packed gate local orbit is incomplete");
    row_groups=source_local.local_rows/row_factor;local_groups=Mul(row_groups,source_local.local_columns/column_factor);
    for(S basis=0;basis<plan.dimension;++basis)offsets[basis]=local::CheckedAdd({mapping.deltas[basis][0],Mul(mapping.deltas[basis][1],source.matrix.leading_dimension)});
  });
  auto output=AllocateScalapackNativeTensor(source_session,next?*next:source.layout,comm);
  std::optional<TensorRedistribution> route;
  double route_seconds=0;
  if(next){Elapsed elapsed(&route_seconds);const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeRedistribution,false);
    route.emplace(source_session,source.layout,source_session,output,comm,route_frame,source_local.local_elements,stats,false);}
  std::array<S,4> output_offsets{};if(!next)for(S basis=0;basis<plan.dimension;++basis)output_offsets[basis]=mapping.deltas[basis][0]+mapping.deltas[basis][1]*output.matrix.leading_dimension;
  std::shared_ptr<void> activation;Phase(comm,[&]{if(context.activate)activation=context.activate();});
  packed.ValidateCommunicator(comm);
  NativeTensorLayout data_layout,gate_layout;Phase(comm,[&]{data_layout={{plan.dimension,Mul(plan.columns_per_rank,packed.logical_size())},{0},{1},plan.dimension};gate_layout={{plan.dimension,plan.dimension},{0},{1},plan.dimension};});
  auto input=AllocateScalapackNativeTensor(packed,data_layout,comm),result=AllocateScalapackNativeTensor(packed,data_layout,comm),small=AllocateScalapackNativeTensor(packed,gate_layout,comm);
  const S d=plan.dimension,capacity=plan.columns_per_rank;
  Phase(comm,[&]{const auto gl=packed.LocalLayout({d,d},d);for(S j=0;j<gl.local_columns;++j)for(S i=0;i<gl.local_rows;++i){const auto g=Global(packed,gl,d,i,j);const auto z=gate[g[1]*d+g[0]];small.matrix.data[j*small.matrix.leading_dimension+i]={z.real(),z.imag()};}
    Require(input.matrix.leading_dimension==d&&input.matrix.storage_elements==Mul(d,capacity),"native packed gate local descriptor capacity differs");});
  const auto base_offset=[&](S group,S leading) noexcept {S row=group%row_groups,column=group/row_groups;
    for(S at=0;at<mapping.counts[0];++at){const S stride=mapping.local_strides[0][at];row=(row/stride)*(2*stride)+row%stride;}
    for(S at=0;at<mapping.counts[1];++at){const S stride=mapping.local_strides[1][at];column=(column/stride)*(2*stride)+column%stride;}
    return column*leading+row;};
  NativeGemmPanelCallbacks callbacks;NativeTensorGemmValidation::Cover(callbacks);int actual_threads=1;
  Phase(comm,[&]{callbacks.before_frame=[&](S frame){const S begin=frame*capacity,count=begin<local_groups?std::min(capacity,local_groups-begin):0;actual_threads=1;
    Elapsed measured(stats?&stats->packed_pack_seconds:nullptr);int nonfinite=0;
    [[maybe_unused]] const int workers=PackingThreads(Mul(capacity,d),threads,context.packing_parallel_min_elements);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(workers) reduction(|:nonfinite) reduction(max:actual_threads)
#endif
      for(S column=0;column<capacity;++column){
#if defined(_OPENMP)
        actual_threads=omp_get_num_threads();
#endif
        if(column<count){const S base=base_offset(begin+column,source.matrix.leading_dimension);for(S basis=0;basis<d;++basis){const auto z=source.matrix.data[base+offsets[basis]];input.matrix.data[column*d+basis]=z;nonfinite|=!std::isfinite(z.real)||!std::isfinite(z.imag);}}
        else for(S basis=0;basis<d;++basis)input.matrix.data[column*d+basis]={0,0};
      }
      if(nonfinite)throw local::NumericalFailure("native packed gate input is nonfinite");};
    callbacks.after_frame=[&](S frame){const S begin=frame*capacity,count=begin<local_groups?std::min(capacity,local_groups-begin):0;
      const double unpack_started=stats?MPI_Wtime():0;int nonfinite=0;
      [[maybe_unused]] const int workers=PackingThreads(Mul(capacity,d),threads,context.packing_parallel_min_elements);
      // The shared route engine validates each valid panel value as it enters
      // its cache. Only padding needs a separate scan in the streamed branch.
      const S scan_begin=route?count:0;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(workers) reduction(|:nonfinite)
#endif
      for(S column=scan_begin;column<capacity;++column){const S base=!route&&column<count?base_offset(begin+column,output.matrix.leading_dimension):0;for(S basis=0;basis<d;++basis){const auto z=result.matrix.data[column*d+basis];nonfinite|=!std::isfinite(z.real)||!std::isfinite(z.imag);if(!route&&column<count)output.matrix.data[base+output_offsets[basis]]=z;}}
      if(stats)stats->packed_unpack_seconds+=MPI_Wtime()-unpack_started;
      // The callback's outer GEMM phase suffices without communication. A
      // streamed sink must agree before any rank enters a route collective.
      const auto finite=[&]{if(nonfinite)throw local::NumericalFailure("native packed gate output is nonfinite; private output is unusable");};
      if(route){Elapsed elapsed(&route_seconds);const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeRedistribution,false);Phase(comm,finite,stats);
        const S first=Mul(begin,d),slots=first<route->maximum()?std::min(Mul(capacity,d),route->maximum()-first):0;
        route->Consume(slots,[&](S at)->std::optional<TensorRedistribution::Route>{
          const S column=at/d,basis=at%d;if(column>=count)return std::nullopt;
          const S offset=base_offset(begin+column,source.matrix.leading_dimension)+offsets[basis];
          const auto g=Global(source_session,source_local,source.layout.tile,offset%source.matrix.leading_dimension,offset/source.matrix.leading_dimension);
          return route->Map(g[0],g[1],result.matrix.data[column*d+basis]);
        },frame+1==plan.frames);
      }else finite();
    if(stats){++stats->gemm_calls;++stats->packed_gate_frames;stats->packed_local_values+=count*d;stats->packed_padded_values+=(capacity-count)*d;
      stats->packed_pack_bytes+=count*d*sizeof(N);stats->packed_unpack_bytes+=count*d*sizeof(N);stats->packed_complex_multiply_adds+=capacity*d*d;
      stats->packed_threads=std::max(stats->packed_threads,std::uint64_t(actual_threads));stats->packed_dimension=d;}
    };
  });
  NativeGemmPanelSequence sequence;sequence.count=plan.frames;
  const double started=stats?MPI_Wtime():0,pack_before=stats?stats->packed_pack_seconds:0,unpack_before=stats?stats->packed_unpack_seconds:0,route_before=route_seconds;
  packed.MultiplyRegularPanels(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,{1,0},small.matrix,input.matrix,{0,0},result.matrix,sequence,stats?&stats->gemm_details:nullptr,&callbacks);
  if(route)route->Record();
  if(stats){stats->redistribution_seconds+=route_seconds;stats->gemm_seconds+=MPI_Wtime()-started-(stats->packed_pack_seconds-pack_before)-(stats->packed_unpack_seconds-unpack_before)-(route_seconds-route_before);}
  if(stats){++stats->packed_gate_outputs;++stats->retained_gate_outputs;}
  return output;
}
// The general orbit enumeration below remains serial: its append/cursor state
// is shared. Only the already-disjoint exchange packing uses the local threshold.
// General compact orbit route. Frames contain at most frame_elements values
// (or one d-element orbit). Each value has exactly one source and destination;
// local routes are copied, remote routes use directed Alltoallv, never replicated
// numeric collectives. Only bounded panels accompany the full private output.
// Every producer supplies a unique (owner,offset) for each value. Local and
// received writes are disjoint; input orbits partition sources and output
// orbits partition destinations. No MPI or throwing operation runs on workers.
struct CompactGateExchange {
  S bound,size,rank,parallel_min_elements;int threads;MPI_Comm comm;NativeTensorStatistics* stats;
  local::MemoryReservation workspace;
  std::vector<Entry> routes,send,recv;
  std::vector<S> owners,positions;
  std::vector<int> counts,incoming,offsets,in_offsets,cursor;
  CompactGateExchange(const ScalapackNativeGemm& session,S values,int workers,S threshold,MPI_Comm communicator,NativeTensorStatistics* statistics)
      :bound(values),size(session.logical_size()),rank(session.logical_rank()),parallel_min_elements(threshold),threads(workers),comm(communicator),stats(statistics),
       workspace(session.ledger()->ReserveWorkspace(local::CheckedAdd({Mul(values,3*sizeof(Entry)+2*sizeof(S)),Mul(size,5*sizeof(int))}))){
    Int(Mul(values,sizeof(Entry)));routes.reserve(values);send.reserve(values);recv.reserve(values);owners.reserve(values);positions.resize(values);
    counts.resize(size);incoming.resize(size);offsets.resize(size);in_offsets.resize(size);cursor.resize(size);
  }
  // Only the trusted GEMM frame callbacks call this private helper. Produce
  // routes and pack them in one failure phase before the first communication.
  template<class Producer>void Apply(NativeGemmMatrixView& destination,bool input_direction,Producer produce){
    Phase(comm,[&]{produce();Elapsed elapsed(stats?&stats->redistribution_send_pack_seconds:nullptr);std::fill(counts.begin(),counts.end(),0);
      Require(routes.size()<=bound&&owners.size()==routes.size(),"native partner route exceeds bound");
      for(S at=0;at<routes.size();++at){Require(owners[at]<=size,"native partner route owner is invalid");if(owners[at]<size&&owners[at]!=rank)counts[owners[at]]+=sizeof(Entry);}
      S total=0;for(S peer=0;peer<size;++peer){offsets[peer]=Int(total);total+=S(counts[peer]);}send.resize(total/sizeof(Entry));cursor=offsets;
      for(S at=0;at<routes.size();++at)if(owners[at]<size&&owners[at]!=rank){positions[at]=S(cursor[owners[at]])/sizeof(Entry);cursor[owners[at]]+=sizeof(Entry);}
      int invalid=0,actual_threads=1;S local_values=0;
      [[maybe_unused]] const int workers=PackingThreads(routes.size(),threads,parallel_min_elements);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(workers) reduction(|:invalid) reduction(+:local_values) reduction(max:actual_threads)
#endif
      for(S at=0;at<routes.size();++at){
#if defined(_OPENMP)
        actual_threads=omp_get_num_threads();
#endif
        if(owners[at]==rank){const auto& entry=routes[at];if(entry.offset<destination.storage_elements){destination.data[entry.offset]=entry.value;++local_values;}else invalid=1;}
        else if(owners[at]<size)send[positions[at]]=routes[at];}
      Require(!invalid,"native partner local offset exceeds storage");if(stats){stats->local_repacked_values+=local_values;stats->packed_threads=std::max(stats->packed_threads,std::uint64_t(actual_threads));}
    },stats);
    {Elapsed elapsed(stats?&stats->redistribution_communication_seconds:nullptr);Mpi(MPI_Alltoall(counts.data(),1,MPI_INT,incoming.data(),1,MPI_INT,comm));}
    Phase(comm,[&]{S received=0;for(S peer=0;peer<size;++peer){Require(incoming[peer]>=0&&incoming[peer]%sizeof(Entry)==0,"native partner receive count is invalid");in_offsets[peer]=Int(received);received=local::CheckedAdd({received,S(incoming[peer])});}
      Require(received<=Mul(bound,sizeof(Entry)),"native partner receive exceeds frame bound");Int(received);recv.resize(received/sizeof(Entry));
    },stats);
    Entry dummy{};{Elapsed elapsed(stats?&stats->redistribution_communication_seconds:nullptr);Mpi(MPI_Alltoallv(send.empty()?&dummy:send.data(),counts.data(),offsets.data(),MPI_BYTE,recv.empty()?&dummy:recv.data(),incoming.data(),in_offsets.data(),MPI_BYTE,comm));}
    {Elapsed elapsed(stats?&stats->redistribution_receive_apply_seconds:nullptr);int invalid=0;
      [[maybe_unused]] const int workers=PackingThreads(recv.size(),threads,parallel_min_elements);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(workers) reduction(|:invalid)
#endif
      for(S at=0;at<recv.size();++at){const auto& entry=recv[at];if(entry.offset<destination.storage_elements)destination.data[entry.offset]=entry.value;else invalid=1;}
      Require(!invalid,"native partner received offset exceeds storage");
    }
    // No MPI follows receive application in this callback. Its immediately
    // enclosing GEMM callback phase propagates bounds/allocation failures to
    // every owner before another frame or library call can begin.
    if(stats){++stats->redistribution_frames;stats->remote_sent_values+=send.size();stats->remote_received_values+=recv.size();stats->redistribution_wire_sent_bytes+=send.size()*sizeof(Entry);stats->redistribution_wire_received_bytes+=recv.size()*sizeof(Entry);
      (input_direction?stats->input_redistribution_wire_bytes:stats->output_redistribution_wire_bytes)+=send.size()*sizeof(Entry);}
  }
};
NativeDistributedTensor PartnerGate(const ScalapackNativeGemm& session,const NativeDistributedTensor& source,
    const std::vector<S>& axes,const std::vector<sam::Complex>& gate,const NativePackedGateContext& context,
    const NativeTensorPackedGatePlan& plan,MPI_Comm comm,NativeTensorStatistics* stats){
  const auto& packed=*context.session;const S d=plan.dimension,capacity=plan.columns_per_rank,size=session.logical_size();
  const auto phase=[&](auto body){Phase(comm,std::move(body),stats);};
  ScalapackLocalMatrixLayout local{};PartnerAxes mapping;S row_groups=0,groups=0,gather=0;bool gathering=false;int threads=1;
  std::array<S,4> destinations{},source_offsets{},output_offsets{};std::array<bool,4> present{};
  std::unique_ptr<CompactGateExchange> exchange;
  phase([&]{Elapsed elapsed(stats?&stats->redistribution_setup_seconds:nullptr);local=Validate(session,source);mapping=DescribePartnerAxes(source.layout,axes,session.grid());
    Require(mapping.supported&&mapping.partners==plan.partner_ranks,"native partner proof differs");threads=Int(context.threads);Require(threads>0,"native partner threads are zero");
    row_groups=local.local_rows/(S(1)<<mapping.local.counts[0]);groups=Mul(row_groups,local.local_columns/(S(1)<<mapping.local.counts[1]));
    const S pr=local.process_row&~mapping.process_masks[0],pc=local.process_column&~mapping.process_masks[1];gather=session.rank_order()[pr*session.grid()[1]+pc];gathering=gather==session.logical_rank();
    for(S basis=0;basis<d;++basis){destinations[basis]=session.rank_order()[(pr+mapping.processes[basis][0])*session.grid()[1]+pc+mapping.processes[basis][1]];present[basis]=destinations[basis]==session.logical_rank();
      source_offsets[basis]=local::CheckedAdd({mapping.local.deltas[basis][0],Mul(mapping.local.deltas[basis][1],source.matrix.leading_dimension)});}
    exchange=std::make_unique<CompactGateExchange>(session,Mul(capacity,d),threads,context.packing_parallel_min_elements,comm,stats);
  });
  if(stats)stats->route_detail_available=true;
  auto output=AllocateScalapackNativeTensor(session,source.layout,comm);
  for(S basis=0;basis<d;++basis)output_offsets[basis]=mapping.local.deltas[basis][0]+mapping.local.deltas[basis][1]*output.matrix.leading_dimension;
  std::shared_ptr<void> activation;phase([&]{if(context.activate)activation=context.activate();});packed.ValidateCommunicator(comm);
  NativeTensorLayout panel_layout,gate_layout;phase([&]{panel_layout={{d,Mul(capacity,size)},{0},{1},d};gate_layout={{d,d},{0},{1},d};});
  auto input=AllocateScalapackNativeTensor(packed,panel_layout,comm),result=AllocateScalapackNativeTensor(packed,panel_layout,comm),small=AllocateScalapackNativeTensor(packed,gate_layout,comm);
  phase([&]{const auto gl=packed.LocalLayout({d,d},d);Require(input.matrix.leading_dimension==d&&input.matrix.storage_elements==Mul(d,capacity),"native partner panel descriptor differs");
    for(S j=0;j<gl.local_columns;++j)for(S i=0;i<gl.local_rows;++i){const auto g=Global(packed,gl,d,i,j);const auto z=gate[g[1]*d+g[0]];small.matrix.data[j*small.matrix.leading_dimension+i]={z.real(),z.imag()};}});
  const auto base_offset=[&](S group,S leading) noexcept {S row=group%row_groups,column=group/row_groups;
    for(S at=0;at<mapping.local.counts[0];++at){const S stride=mapping.local.local_strides[0][at];row=(row/stride)*(2*stride)+row%stride;}
    for(S at=0;at<mapping.local.counts[1];++at){const S stride=mapping.local.local_strides[1][at];column=(column/stride)*(2*stride)+column%stride;}return column*leading+row;};
  NativeGemmPanelCallbacks callbacks;NativeTensorGemmValidation::Cover(callbacks);int actual_threads=1;
  phase([&]{callbacks.before_frame=[&](S frame){const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeRedistribution,false);Elapsed route(stats?&stats->redistribution_seconds:nullptr);const S begin=frame*capacity,count=begin<groups?std::min(capacity,groups-begin):0;
    exchange->Apply(input.matrix,true,[&]{Elapsed elapsed(stats?&stats->packed_pack_seconds:nullptr);Elapsed mapping_time(stats?&stats->redistribution_mapping_seconds:nullptr);exchange->routes.resize(count*d);exchange->owners.resize(count*d);int nonfinite=0;actual_threads=1;
      [[maybe_unused]] const int workers=PackingThreads(Mul(capacity,d),threads,context.packing_parallel_min_elements);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(workers) reduction(|:nonfinite) reduction(max:actual_threads)
#endif
      for(S column=0;column<capacity;++column){
#if defined(_OPENMP)
        actual_threads=omp_get_num_threads();
#endif
        for(S basis=0;basis<d;++basis){input.matrix.data[column*d+basis]={0,0};if(column<count){const S at=column*d+basis;exchange->owners[at]=present[basis]?gather:size;
          if(present[basis]){const auto z=source.matrix.data[base_offset(begin+column,source.matrix.leading_dimension)+source_offsets[basis]];nonfinite|=!std::isfinite(z.real)||!std::isfinite(z.imag);exchange->routes[at]={at,z};}}}}
      if(nonfinite)throw local::NumericalFailure("native partner gate input is nonfinite");});
    };
    callbacks.after_frame=[&](S frame){const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeRedistribution,false);Elapsed route(stats?&stats->redistribution_seconds:nullptr);const S begin=frame*capacity,count=begin<groups?std::min(capacity,groups-begin):0;
      exchange->Apply(output.matrix,false,[&]{Elapsed elapsed(stats?&stats->packed_unpack_seconds:nullptr);Elapsed mapping_time(stats?&stats->redistribution_mapping_seconds:nullptr);exchange->routes.resize(gathering?count*d:0);exchange->owners.resize(exchange->routes.size());int nonfinite=0;
        [[maybe_unused]] const int workers=PackingThreads(Mul(capacity,d),threads,context.packing_parallel_min_elements);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(workers) reduction(|:nonfinite)
#endif
        for(S column=0;column<capacity;++column)for(S basis=0;basis<d;++basis){const auto z=result.matrix.data[column*d+basis];nonfinite|=!std::isfinite(z.real)||!std::isfinite(z.imag);
          if(gathering&&column<count){const S at=column*d+basis;exchange->routes[at]={base_offset(begin+column,output.matrix.leading_dimension)+output_offsets[basis],z};exchange->owners[at]=destinations[basis];}}
        if(nonfinite)throw local::NumericalFailure("native partner gate output is nonfinite; private output is unusable");});
      if(stats){++stats->gemm_calls;++stats->packed_gate_frames;const S values=count*d/plan.partner_ranks;stats->packed_local_values+=values;stats->packed_padded_values+=capacity*d-(gathering?count*d:0);
        stats->packed_pack_bytes+=values*sizeof(N);stats->packed_unpack_bytes+=values*sizeof(N);stats->packed_complex_multiply_adds+=capacity*d*d;stats->packed_dimension=d;stats->packed_threads=std::max(stats->packed_threads,std::uint64_t(actual_threads));}
    };});
  NativeGemmPanelSequence sequence;sequence.count=plan.frames;const double began=stats?MPI_Wtime():0,route_before=stats?stats->redistribution_seconds:0;
  packed.MultiplyRegularPanels(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,{1,0},small.matrix,input.matrix,{0,0},result.matrix,sequence,stats?&stats->gemm_details:nullptr,&callbacks);
  if(stats){stats->gemm_seconds+=MPI_Wtime()-began-(stats->redistribution_seconds-route_before);++stats->packed_gate_outputs;++stats->exchanged_gate_outputs;++stats->partner_gate_outputs;++stats->retained_gate_outputs;}return output;
}
NativeDistributedTensor ExchangedGate(const ScalapackNativeGemm& source_session,const NativeDistributedTensor& source,
    const std::vector<S>& axes,const std::vector<sam::Complex>& gate,const NativeTensorLayout& next,MPI_Comm comm,S frame_elements,
    NativeTensorStatistics* stats,const NativePackedGateContext* context){
  const auto& packed=context?*context->session:source_session;
  const S d=S(1)<<axes.size();
  S capacity=0,groups=0,row_groups=0;
  std::array<std::array<S,2>,64> stride{};
  std::array<std::array<S,2>,2> active_strides{};std::array<S,2> active_counts{};
  std::array<std::array<S,2>,4> deltas{};
  const auto phase=[&](auto body){Phase(comm,std::move(body),stats);};
  std::unique_ptr<CompactGateExchange> transfer;
  phase([&]{Elapsed setup(stats?&stats->redistribution_setup_seconds:nullptr);Require(frame_elements>0,"native compact gate frame is empty");
    capacity=std::max<S>(1,std::min(frame_elements/d,S(INT_MAX)/sizeof(Entry)/d));
    const auto shape=NativeTensorMatrixShape(source.layout);groups=Mul(shape[0],shape[1])/d;capacity=std::min(capacity,groups);
    const S values=Mul(capacity,d);Int(Mul(values,sizeof(Entry)));
    transfer=std::make_unique<CompactGateExchange>(source_session,values,context?Int(context->threads):1,context?context->packing_parallel_min_elements:16384,comm,stats);
    for(S dimension=0;dimension<2;++dimension){S step=1;const auto& order=dimension?source.layout.column_axes:source.layout.row_axes;
      for(S at=order.size();at-->0;){stride[order[at]][dimension]=step;step=Mul(step,source.layout.extents[order[at]]);}}
    for(S at=0;at<axes.size();++at)for(S dimension=0;dimension<2;++dimension)if(stride[axes[at]][dimension]){
      active_strides[dimension][active_counts[dimension]++]=stride[axes[at]][dimension];
      for(S basis=0;basis<d;++basis)if(basis&(S(1)<<(axes.size()-at-1)))deltas[basis][dimension]+=stride[axes[at]][dimension];}
    for(S dimension=0;dimension<2;++dimension)std::sort(active_strides[dimension].begin(),active_strides[dimension].begin()+active_counts[dimension]);
    row_groups=shape[0]/(S(1)<<active_counts[0]);
  });
  if(stats)stats->route_detail_available=true;
  auto output=AllocateScalapackNativeTensor(source_session,next,comm);
  std::shared_ptr<void> activation;phase([&]{if(context&&context->activate)activation=context->activate();});
  packed.ValidateCommunicator(comm);
  NativeTensorLayout panel_layout,small_layout;
  phase([&]{panel_layout={{d,capacity},{0},{1},d};small_layout={{d,d},{0},{1},d};});
  auto input=AllocateScalapackNativeTensor(packed,panel_layout,comm),result=AllocateScalapackNativeTensor(packed,panel_layout,comm),small=AllocateScalapackNativeTensor(packed,small_layout,comm);
  const auto pl=packed.LocalLayout({d,capacity},d),gl=packed.LocalLayout({d,d},d);
  phase([&]{for(S j=0;j<gl.local_columns;++j)for(S i=0;i<gl.local_rows;++i){const auto g=Global(packed,gl,d,i,j);const auto z=gate[g[1]*d+g[0]];small.matrix.data[j*small.matrix.leading_dimension+i]={z.real(),z.imag()};}});
  const auto expand=[&](S value,S dimension,S basis){for(S at=0;at<active_counts[dimension];++at){const S step=active_strides[dimension][at];value=(value/step)*(2*step)+value%step;}return value+deltas[basis][dimension];};
  const auto coordinate=[&](S group,S basis){return std::array<S,2>{expand(group%row_groups,0,basis),expand(group/row_groups,1,basis)};};
  const auto source_local=source_session.LocalLayout(source.matrix.global_shape,source.layout.tile);
  // For a fixed active basis, compressed spectator coordinates map monotonically
  // to original rows/columns. Jump across unowned tiles by inverse binary search;
  // never enumerate all global payload values on every rank or scan a full
  // local tensor again for each frame. At most two inserted active bits.
  const auto owned=[&](S first,S end,S dimension,S basis,const auto& visit){
    const S tile=source.layout.tile,peers=source_session.grid()[dimension],mine=dimension?source_local.process_column:source_local.process_row;
    const auto lower=[&](S first_value,S target){S low=first_value,high=end;while(low<high){const S middle=low+(high-low)/2;if(expand(middle,dimension,basis)<target)low=middle+1;else high=middle;}return low;};
    while(first<end){const S g=expand(first,dimension,basis),block=g/tile,who=block%peers;
      if(who!=mine){first=lower(first+1,(block+(mine+peers-who)%peers)*tile);continue;}
      const S stop=lower(first+1,(block+1)*tile);for(;first<stop;++first)visit(first,expand(first,dimension,basis));}
  };
  const auto owner=[&](const ScalapackNativeGemm& session,S tile,std::array<S,2> g){return session.rank_order()[(g[0]/tile%session.grid()[0])*session.grid()[1]+g[1]/tile%session.grid()[1]];};
  const auto offset=[&](const ScalapackNativeGemm& session,S tile,std::array<S,2> shape,std::array<S,2> g){
    const S pr=g[0]/tile%session.grid()[0],blocks=shape[0]/tile;
    const S leading=std::max<S>(1,(blocks/session.grid()[0]+(pr<blocks%session.grid()[0]?1:0))*tile+(pr==blocks%session.grid()[0]?shape[0]%tile:0));
    return (g[1]/tile/session.grid()[1]*tile+g[1]%tile)*leading+g[0]/tile/session.grid()[0]*tile+g[0]%tile;};
  auto& routes=transfer->routes;auto& owners=transfer->owners;
  const auto output_shape=output.matrix.global_shape;
  const bool same_output=Same(source.layout,next);
  const auto output_coordinate=[&](std::array<S,2> g){if(same_output)return g;
    const auto digits=Coordinates(source.layout,g[0],g[1]);std::array<S,2> result_coordinate{};
    for(auto axis:next.row_axes)result_coordinate[0]=result_coordinate[0]*next.extents[axis]+digits[axis];
    for(auto axis:next.column_axes)result_coordinate[1]=result_coordinate[1]*next.extents[axis]+digits[axis];
    return result_coordinate;};
  NativeGemmPanelCallbacks callbacks;NativeTensorGemmValidation::Cover(callbacks);S local_values=0;
  phase([&]{callbacks.before_frame=[&](S frame){const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeRedistribution,false);Elapsed route(stats?&stats->redistribution_seconds:nullptr);const S begin=frame*capacity,count=std::min(capacity,groups-begin);local_values=0;
    transfer->Apply(input.matrix,true,[&]{Elapsed elapsed(stats?&stats->packed_pack_seconds:nullptr);Elapsed mapping_time(stats?&stats->redistribution_mapping_seconds:nullptr);routes.clear();owners.clear();
      for(S j=0;j<pl.local_columns;++j)for(S i=0;i<pl.local_rows;++i)input.matrix.data[j*input.matrix.leading_dimension+i]={0,0};
      for(S basis=0;basis<d;++basis)owned(begin/row_groups,(begin+count-1)/row_groups+1,1,basis,[&](S column_group,S global_column){
        const S column_begin=column_group*row_groups,first=begin>column_begin?begin-column_begin:0,end=std::min(row_groups,begin+count-column_begin);
        owned(first,end,0,basis,[&](S row_group,S global_row){
        const S tile=source.layout.tile,i=global_row/tile/source_session.grid()[0]*tile+global_row%tile,j=global_column/tile/source_session.grid()[1]*tile+global_column%tile;
        const auto z=source.matrix.data[j*source.matrix.leading_dimension+i];if(!std::isfinite(z.real)||!std::isfinite(z.imag))throw local::NumericalFailure("native compact gate input is nonfinite");
        const std::array<S,2> target{basis,column_begin+row_group-begin};routes.push_back({offset(packed,d,{d,capacity},target),z});owners.push_back(owner(packed,d,target));++local_values;});});
    });
    };
    callbacks.after_frame=[&](S frame){const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeRedistribution,false);Elapsed route(stats?&stats->redistribution_seconds:nullptr);const S begin=frame*capacity,count=std::min(capacity,groups-begin);S padding=0;
    transfer->Apply(output.matrix,false,[&]{Elapsed elapsed(stats?&stats->packed_unpack_seconds:nullptr);Elapsed mapping_time(stats?&stats->redistribution_mapping_seconds:nullptr);routes.clear();owners.clear();
      for(S j=0;j<pl.local_columns;++j)for(S i=0;i<pl.local_rows;++i){const auto p=Global(packed,pl,d,i,j);const auto z=result.matrix.data[j*result.matrix.leading_dimension+i];
        if(!std::isfinite(z.real)||!std::isfinite(z.imag))throw local::NumericalFailure("native compact gate output is nonfinite; private output is unusable");
        if(p[1]<count){const auto g=output_coordinate(coordinate(begin+p[1],p[0]));routes.push_back({offset(source_session,next.tile,output_shape,g),z});owners.push_back(owner(source_session,next.tile,g));}else ++padding;}
    });
    if(stats){++stats->gemm_calls;++stats->packed_gate_frames;stats->packed_local_values+=local_values;stats->packed_padded_values+=padding;stats->packed_pack_bytes+=local_values*sizeof(N);stats->packed_unpack_bytes+=local_values*sizeof(N);stats->packed_complex_multiply_adds+=pl.local_elements*d;stats->packed_dimension=d;stats->packed_threads=std::max<std::uint64_t>(stats->packed_threads,1);}
    };});
  NativeGemmPanelSequence sequence;sequence.count=(groups+capacity-1)/capacity;
  const double started=stats?MPI_Wtime():0,redistribution_before=stats?stats->redistribution_seconds:0;
  packed.MultiplyRegularPanels(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,{1,0},small.matrix,input.matrix,{0,0},result.matrix,sequence,stats?&stats->gemm_details:nullptr,&callbacks);
  if(stats)stats->gemm_seconds+=MPI_Wtime()-started-(stats->redistribution_seconds-redistribution_before);
  if(stats){++stats->packed_gate_outputs;++stats->exchanged_gate_outputs;++stats->retained_gate_outputs;}return output;
}

void ValidatePhysicalGateAxes(const NativeTensorLayout& layout,const std::vector<S>& axes){
  Require(axes.size()==1||axes.size()==2,"native tensor gate needs one or two sites");
  for(S i=0;i<axes.size();++i){const auto axis=axes[i];
    Require(axis>0&&axis<layout.extents.size()-1&&layout.extents[axis]==2&&
      std::find(axes.begin(),axes.begin()+i,axis)==axes.begin()+i,"native tensor physical gate axis is invalid");}
}
void AgreePhysicalGate(MPI_Comm comm,const std::vector<sam::Complex>& gate){
  // Exact finite coefficient identity, preserving the ordinary public gate
  // contract rather than relying on a cached classification or matrix hash.
  std::array<double,32> words{},low{},high{};
  for(S i=0;i<gate.size();++i){words[2*i]=gate[i].real();words[2*i+1]=gate[i].imag();}
  Mpi(MPI_Allreduce(words.data(),low.data(),Int(2*gate.size()),MPI_DOUBLE,MPI_MIN,comm));
  Mpi(MPI_Allreduce(words.data(),high.data(),Int(2*gate.size()),MPI_DOUBLE,MPI_MAX,comm));
  Require(low==high,"native gates disagree across ranks");
}
struct CompiledDiagonalGate {
  S arity=0;
  std::array<S,2> strides{},dimensions{};
  std::array<N,4> diagonal{};
};
struct PreparedDiagonalChain {
  // The reservation outlives the compiled vector, including failed output
  // allocation. Preparation runs inside the caller's existing input phase.
  std::optional<local::MemoryReservation> metadata;
  std::vector<CompiledDiagonalGate> compiled;
  S multiplies=0;int maximum_threads=1;
};
PreparedDiagonalChain PrepareDiagonalChain(const ScalapackNativeGemm& session,const NativeDistributedTensor& source,
    const ScalapackLocalMatrixLayout& local,const NativeTensorPhysicalGateView* gates,S count,NativeTensorLocalGateContext context){
    PreparedDiagonalChain prepared;auto& compiled=prepared.compiled;
    Require(count>0&&context.threads>0&&context.threads<=INT_MAX,"native diagonal chain context is invalid");
    prepared.maximum_threads=Int(context.threads);prepared.multiplies=Mul(local.local_elements,count);
    prepared.metadata.emplace(session.ledger()->ReserveWorkspace(Mul(count,sizeof(CompiledDiagonalGate))));
    compiled.resize(count);Require(compiled.capacity()==count,"native diagonal metadata exceeds gate-list bound");
    std::array<S,64> strides{},dimensions{};
    for(S dim=0;dim<2;++dim){S stride=1;const auto& axes=dim?source.layout.column_axes:source.layout.row_axes;
      for(S at=axes.size();at-->0;){strides[axes[at]]=stride;dimensions[axes[at]]=dim;stride=Mul(stride,source.layout.extents[axes[at]]);}}
    for(S index=0;index<count;++index){auto& out=compiled[index];const auto& gate=gates[index];out.arity=gate.axes.size();
      for(S at=0;at<out.arity;++at){out.strides[at]=strides[gate.axes[at]];out.dimensions[at]=dimensions[gate.axes[at]];}
      const S d=S(1)<<out.arity;for(S b=0;b<d;++b){const auto z=gate.matrix[b*d+b];out.diagonal[b]={z.real(),z.imag()};}}
    return prepared;
}
NativeDistributedTensor DiagonalChain(const ScalapackNativeGemm& session,const NativeDistributedTensor& source,
    const ScalapackLocalMatrixLayout& local,const PreparedDiagonalChain& prepared,
    const NativeTensorLayout& next,MPI_Comm comm,S frame,NativeTensorStatistics* stats,NativeTensorLocalGateContext context){
  const auto& compiled=prepared.compiled;const S count=compiled.size();
  auto output=AllocateScalapackNativeTensor(session,source.layout,comm);
  int actual_threads=1;
  Phase(comm,[&]{Elapsed elapsed(stats?&stats->diagonal_local_seconds:nullptr);int nonfinite=0;
    [[maybe_unused]] const int workers=PackingThreads(local.local_elements,prepared.maximum_threads,context.parallel_min_elements);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(workers) reduction(|:nonfinite) reduction(max:actual_threads)
#endif
    for(S at=0;at<local.local_elements;++at){
#if defined(_OPENMP)
      actual_threads=omp_get_num_threads();
#endif
      const S i=at%local.local_rows,j=at/local.local_rows;
      const auto coordinate=Global(session,local,source.layout.tile,i,j);
      N value=source.matrix.data[j*source.matrix.leading_dimension+i];
      nonfinite|=!std::isfinite(value.real)||!std::isfinite(value.imag);
      for(const auto& gate:compiled){S basis=0;for(S bit=0;bit<gate.arity;++bit)basis=2*basis+(coordinate[gate.dimensions[bit]]/gate.strides[bit])%2;
        const auto factor=gate.diagonal[basis];
        value={value.real*factor.real-value.imag*factor.imag,value.real*factor.imag+value.imag*factor.real};
        nonfinite|=!std::isfinite(value.real)||!std::isfinite(value.imag);}
      output.matrix.data[j*output.matrix.leading_dimension+i]=value;
    }
    if(nonfinite)throw local::NumericalFailure("native diagonal gate input/intermediate/output is nonfinite; private output is unusable");
  },stats);
  if(stats){stats->tensor_path_statistics_available=true;stats->route_detail_available=true;
    ++stats->diagonal_chains;stats->diagonal_gates+=count;stats->diagonal_local_values+=local.local_elements;
    stats->diagonal_complex_multiplies+=prepared.multiplies;stats->diagonal_threads=std::max(stats->diagonal_threads,std::uint64_t(actual_threads));
    stats->diagonal_metadata_bytes=std::max(stats->diagonal_metadata_bytes,std::uint64_t(count*sizeof(CompiledDiagonalGate)));++stats->retained_gate_outputs;}
  if(Same(source.layout,next))return output;
  const auto passes=stats?stats->redistribution_passes:0,wire=stats?stats->redistribution_wire_sent_bytes:0;
  auto final=RedistributeScalapackNativeTensor(session,output,session,next,comm,frame,stats);
  if(stats){stats->output_redistribution_passes+=stats->redistribution_passes-passes;stats->output_redistribution_wire_bytes+=stats->redistribution_wire_sent_bytes-wire;}
  return final;
}
}

bool NativeTensorPhysicalGateIsDiagonal(const std::vector<sam::Complex>& gate,S arity){
  Require(arity==1||arity==2,"native physical gate arity is invalid");const S d=S(1)<<arity;
  Require(gate.size()==d*d,"native physical gate dimensions differ");bool diagonal=true;
  for(S input=0;input<d;++input)for(S output=0;output<d;++output){const auto z=gate[input*d+output];
    if(!std::isfinite(z.real())||!std::isfinite(z.imag()))throw local::NumericalFailure("native gate is nonfinite");
    if(input!=output&&z!=sam::Complex{})diagonal=false;}
  return diagonal;
}
NativeDistributedTensor ApplyScalapackNativeTensorDiagonalChain(const ScalapackNativeGemm& session,const NativeDistributedTensor& source,
    const std::vector<NativeTensorPhysicalGateView>& gates,const NativeTensorLayout& next,MPI_Comm comm,S frame,
    NativeTensorStatistics* stats,NativeTensorLocalGateContext context){
  const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeGate);
  session.ValidateCommunicator(comm);ScalapackLocalMatrixLayout local{};std::uint64_t hash=UINT64_C(1469598103934665603);std::optional<PreparedDiagonalChain> prepared;
  Phase(comm,[&]{local=Validate(session,source);NativeTensorMatrixShape(next);
    Require(!gates.empty()&&next.extents==source.layout.extents,"native diagonal chain/next dimensions differ");
    Require(context.threads>0&&context.threads<=INT_MAX,"native diagonal chain threads are invalid");
    Word(hash,gates.size());Word(hash,context.threads);Word(hash,context.parallel_min_elements);
    for(const auto& gate:gates){ValidatePhysicalGateAxes(source.layout,gate.axes);
      Require(NativeTensorPhysicalGateIsDiagonal(gate.matrix,gate.axes.size()),"native diagonal chain contains a non-diagonal gate");
      Word(hash,gate.axes.size());for(auto axis:gate.axes)Word(hash,axis);Word(hash,gate.matrix.size());}
    prepared.emplace(PrepareDiagonalChain(session,source,local,gates.data(),gates.size(),context));
  });
  AgreeLayout(comm,source.layout);AgreeLayout(comm,next);
  const std::array<std::uint64_t,2> words{hash,~hash};std::array<std::uint64_t,2> agreed{};
  Mpi(MPI_Allreduce(words.data(),agreed.data(),2,MPI_UINT64_T,MPI_MIN,comm));Require(agreed[0]==~agreed[1],"native diagonal chains disagree across ranks");
  for(const auto& gate:gates)AgreePhysicalGate(comm,gate.matrix);
  return DiagonalChain(session,source,local,*prepared,next,comm,frame,stats,context);
}
std::array<S,2> NativeTensorMatrixShape(const NativeTensorLayout& l){
  Require(!l.extents.empty()&&l.extents.size()<=64&&l.tile>0,"native tensor dimensions or tile are invalid");
  Int(l.tile);
  std::array<bool,64> seen{};S count=0;
  for(const auto* axes:{&l.row_axes,&l.column_axes})for(auto a:*axes){Require(a<l.extents.size()&&!seen[a],"native tensor axes must be a permutation");seen[a]=true;++count;}
  Require(count==l.extents.size(),"native tensor axes are incomplete");
  for(auto d:l.extents)Require(d>0,"native tensor extent is zero");
  const std::array<S,2> shape{Extent(l,l.row_axes),Extent(l,l.column_axes)};Int(shape[0]);Int(shape[1]);Mul(shape[0],shape[1]);return shape;
}
NativeTensorGateExecutionCost PlanScalapackNativeRetainedGate(const NativeTensorLayout& layout,const std::vector<S>& axes,S frame){
  const auto shape=NativeTensorMatrixShape(layout);DescribePackedAxes(layout,axes,{1,1});
  const S d=S(1)<<axes.size(),groups=Mul(shape[0],shape[1])/d;
  const S capacity=std::min(groups,std::max<S>(1,std::min(frame/d,S(INT_MAX)/sizeof(Entry)/d)));
  NativeTensorGateExecutionCost cost;cost.panel=d;cost.calls=(groups+capacity-1)/capacity;
  if(frame)Require(cost.calls<=INT_MAX,"native compact gate panel count exceeds LP64");
  cost.global_complex_multiply_adds=Mul(Mul(Mul(cost.calls,capacity),d),d);return cost;
}
NativeTensorPackedGatePlan PlanScalapackNativePackedGate(const NativeTensorLayout& layout,const std::vector<S>& axes,std::array<S,2> grid,S frame){
  NativeTensorPackedGatePlan result;const auto mapping=DescribePackedAxes(layout,axes,grid);result.dimension=S(1)<<axes.size();if(!mapping.preserving||!frame)return result;
  const S ranks=Mul(grid[0],grid[1]),d=result.dimension;const auto shape=NativeTensorMatrixShape(layout);
  const auto maximum=[&](S n,S p){const S base=n/layout.tile/p*layout.tile;return base+std::min(layout.tile,n-base*p);};
  const S max_values=Mul(maximum(shape[0],grid[0]),maximum(shape[1],grid[1]));Require(max_values%d==0,"native packed gate maximum local orbit is incomplete");
  const S max_groups=max_values/d,desired=std::max(d,frame/(d*d)*d),limit=S(INT_MAX)/ranks/d*d;
  if(limit<d)return result;
  const S capacity=std::min({desired,limit,((max_groups+d-1)/d)*d});
  result.owner_preserving=true;result.columns_per_rank=capacity;result.frames=(max_groups+capacity-1)/capacity;
  if(result.frames>INT_MAX){result.owner_preserving=false;return result;}
  result.global_complex_multiply_adds=Mul(Mul(Mul(Mul(result.frames,ranks),capacity),d),d);
  result.global_pack_bytes=Mul(Mul(Mul(shape[0],shape[1]),sizeof(N)),S(2));
  result.scratch_bytes_per_rank=local::CheckedAdd({Mul(Mul(capacity,d),2*sizeof(N)),Mul(d*d,sizeof(N))});return result;
}
NativeTensorPackedGatePlan PlanScalapackNativePartnerGate(const NativeTensorLayout& layout,const std::vector<S>& axes,std::array<S,2> grid,S frame){
  NativeTensorPackedGatePlan result;const auto mapping=DescribePartnerAxes(layout,axes,grid);
  if(!mapping.supported||mapping.partners==1||!frame)return result;
  const auto shape=NativeTensorMatrixShape(layout);const S d=S(1)<<axes.size(),ranks=Mul(grid[0],grid[1]);
  const auto maximum=[&](S n,S p){const S base=n/layout.tile/p*layout.tile;return base+std::min(layout.tile,n-base*p);};
  std::array<S,2> maximum_local{};
  // A physical process bit has a carry-free binary stride. Its full 0/1
  // period divides the dimension, so partner process coordinates have equal
  // NUMROC sizes. Local physical bits likewise form complete local orbits.
  for(S dim=0;dim<2;++dim){maximum_local[dim]=maximum(shape[dim],grid[dim]);
    const S divisor=S(1)<<mapping.local.counts[dim];
    if(maximum_local[dim]%divisor)return result;
    for(S p=0;p<grid[dim];++p){const S blocks=shape[dim]/layout.tile,rows=(blocks/grid[dim]+(p<blocks%grid[dim]?1:0))*layout.tile+(p==blocks%grid[dim]?shape[dim]%layout.tile:0);
      if(rows%divisor)return result;
      const S base=p&~mapping.process_masks[dim],base_rows=(blocks/grid[dim]+(base<blocks%grid[dim]?1:0))*layout.tile+(base==blocks%grid[dim]?shape[dim]%layout.tile:0);
      if(rows!=base_rows)return result;}}
  const S max_groups=Mul(maximum_local[0],maximum_local[1])/(d/mapping.partners);
  const S limit=std::min(S(INT_MAX)/ranks,S(INT_MAX)/sizeof(Entry)/d)/d*d;
  if(limit<d||!max_groups)return result;
  const S desired=std::max(d,frame/(d*d)*d),capacity=std::min({desired,limit,((max_groups+d-1)/d)*d});
  result.dimension=d;result.partner_ranks=mapping.partners;result.columns_per_rank=capacity;result.frames=(max_groups+capacity-1)/capacity;
  if(result.frames>INT_MAX){result.partner_ranks=0;return result;}
  result.global_complex_multiply_adds=Mul(Mul(Mul(Mul(result.frames,ranks),capacity),d),d);
  const S values=Mul(shape[0],shape[1]);result.global_pack_bytes=Mul(Mul(values,sizeof(N)),S(2));
  const auto fallback=PlanScalapackNativeRetainedGate(layout,axes,frame);
  // Include empty ranks and final-frame alignment, not just the ideal P-fold
  // orbit duplication. Allow at most another factor two for NUMROC/tail
  // padding; the exact structural bound is 2P (at most eight), never a timing
  // fitted selector. More sparsely occupied geometries keep the general route.
  if((result.global_complex_multiply_adds-1)/(2*mapping.partners)>=fallback.global_complex_multiply_adds){result.partner_ranks=0;return result;}
  result.global_remote_values=Mul(values/mapping.partners,2*(mapping.partners-1));
  result.scratch_bytes_per_rank=local::CheckedAdd({Mul(Mul(capacity,d),2*sizeof(N)+3*sizeof(Entry)+2*sizeof(S)),Mul(d*d,sizeof(N)),Mul(ranks,5*sizeof(int))});
  return result;
}
bool NativeTensorAxisPartitionEquivalent(const NativeTensorLayout& a,const NativeTensorLayout& b){
  if(a.extents!=b.extents||a.tile!=b.tile)return false;
  auto ar=a.row_axes,ac=a.column_axes,br=b.row_axes,bc=b.column_axes;
  std::sort(ar.begin(),ar.end());std::sort(ac.begin(),ac.end());std::sort(br.begin(),br.end());std::sort(bc.begin(),bc.end());
  return ar==br&&ac==bc;
}
NativeTensorLayout PlanScalapackNativeGateLayout(const NativeTensorLayout& source,
    const std::vector<S>& axes,S tile,S maximum_columns,std::array<S,2> process_grid){
  Require(!source.extents.empty()&&source.extents.size()<=64&&tile>0&&maximum_columns>0&&maximum_columns<=INT_MAX,"native gate planning policy invalid");
  NativeTensorLayout active;active.extents=source.extents;active.tile=tile;
  Require(axes.size()==1||axes.size()==2,"native gate planning needs one or two sites");
  for(S i=0;i<axes.size();++i){const auto a=axes[i];Require(a>0&&a<active.extents.size()-1&&active.extents[a]==2,"native gate axis is not a physical bit");Require(std::find(axes.begin(),axes.begin()+i,a)==axes.begin()+i,"native gate axis is duplicated");}
  // Preserve a legal existing spectator fold before attempting a fresh one.
  // A greedy new partition may exceed LP64 even when this partition fits.
  if(source.row_axes.size()>=axes.size()&&
      source.row_axes.size()+source.column_axes.size()==source.extents.size()&&
      std::equal(axes.rbegin(),axes.rend(),source.row_axes.rbegin())){
    const auto shape=NativeTensorMatrixShape(source);
    if(shape[1]<=maximum_columns){active=source;active.tile=tile>256?std::gcd(tile,S(256)):tile;return active;}
  }
  for(S a=0;a<active.extents.size();++a){Require(active.extents[a]>0,"native gate extent is zero");if(std::find(axes.begin(),axes.end(),a)==axes.end())active.column_axes.push_back(a);}
  const bool qubit_spectators=std::all_of(active.column_axes.begin(),active.column_axes.end(),[&](S a){return a==0||a+1==active.extents.size()||active.extents[a]==2;});
  if(qubit_spectators){
    // Two arbitrary bond dimensions plus equal binary spectator axes admit
    // an exact O(bits) shape search. Greedy folding can overshoot LP64 even
    // when moving the other bond gives a legal distribution.
    std::vector<S> physical;for(auto a:active.column_axes)if(a&&a+1<active.extents.size())physical.push_back(a);
    const auto chosen=PlanNativeBinaryGateShape(active.extents.front(),active.extents.back(),
        physical.size()+axes.size(),axes.size(),tile>256?std::gcd(tile,S(256)):tile,
        {process_grid[0],process_grid[1]},maximum_columns);
    std::vector<S> ra,ca;
    for(auto a:active.column_axes){const bool in_row=a==0?bool(chosen.bond_mask&1):a+1==active.extents.size()?bool(chosen.bond_mask&2):S(std::find(physical.begin(),physical.end(),a)-physical.begin())<chosen.physical_rows;
      (in_row?ra:ca).push_back(a);
    }
    active.row_axes=std::move(ra);active.column_axes=std::move(ca);
  }
  while(!qubit_spectators&&Extent(active,active.column_axes)>maximum_columns){
    const auto found=std::min_element(active.column_axes.begin(),active.column_axes.end(),[&](S a,S b){const auto x=active.extents[a],y=active.extents[b];return (x==1?std::numeric_limits<S>::max():x)<(y==1?std::numeric_limits<S>::max():y);});
    Require(found!=active.column_axes.end()&&active.extents[*found]>1,"native gate spectator extent cannot be partitioned");
    active.row_axes.push_back(*found);active.column_axes.erase(found);
  }
  active.row_axes.insert(active.row_axes.end(),axes.begin(),axes.end());
  // Panel boundaries and the small repeated gate must have matching offsets.
  active.tile=tile>256?std::gcd(tile,S(256)):tile;
  NativeTensorMatrixShape(active);return active;
}
S NativeTensorCanonicalIndex(const NativeTensorLayout& l,S row,S col){
  const auto shape=NativeTensorMatrixShape(l);Require(row<shape[0]&&col<shape[1],"native tensor coordinate exceeds shape");
  const auto c=Coordinates(l,row,col);S n=0;for(S a=0;a<l.extents.size();++a)n=n*l.extents[a]+c[a];return n;
}
std::optional<NativeRightBondPanelPlan> PlanScalapackNativeRightBondPanels(
    const NativeTensorLayout& source,const NativeTensorLayout& output){
  const auto a=NativeTensorMatrixShape(source),c=NativeTensorMatrixShape(output);
  if(source.extents.size()<2||source.extents.size()!=output.extents.size()||
      source.row_axes!=output.row_axes||source.column_axes!=output.column_axes||
      source.tile!=output.tile||source.column_axes.empty()||
      source.column_axes.back()!=source.extents.size()-1)return std::nullopt;
  for(S axis=0;axis+1<source.extents.size();++axis)
    if(source.extents[axis]!=output.extents[axis])return std::nullopt;
  const S incoming=source.extents.back(),kept=output.extents.back();
  // Bound PBLAS operands to 256 MiB, including internal replicated panels.
  // Larger bonds and excessive panel counts keep the established fallback.
  constexpr S elements=(S{256}<<20)/sizeof(N);
  const S panels=a[1]/incoming;
  if(incoming>4096||kept>4096||panels>4096)return std::nullopt;
  Require(a[0]==c[0]&&c[1]/kept==panels,"native right-bond panel geometry differs");
  return NativeRightBondPanelPlan{a[0],panels,incoming,kept,
      std::min(a[0],elements/std::max(incoming,kept))};
}
void ContractScalapackNativeRightBondPanels(const ScalapackNativeGemm& session,
    const NativeDistributedTensor& source,const NativeDistributedTensor& connector,
    const NativeDistributedTensor& output,MPI_Comm comm,NativeGemmStatistics* stats){
  session.ValidateCommunicator(comm);
  std::optional<NativeRightBondPanelPlan> plan;
  Phase(comm,[&]{
    Validate(session,source);Validate(session,connector);Validate(session,output);
    plan=PlanScalapackNativeRightBondPanels(source.layout,output.layout);
    Require(bool(plan),"native right-bond panels unsupported layout");
    const NativeTensorLayout expected{{plan->incoming,plan->kept},{0},{1},source.layout.tile};
    Require(NativeTensorMatrixLayoutEquivalent(connector.layout,expected),
        "native right-bond panels connector layout differs");
  });
  // Agreement precedes any shape-dependent collective loop.
  AgreeLayout(comm,source.layout);AgreeLayout(comm,connector.layout);AgreeLayout(comm,output.layout);
  const auto& p=*plan;
  NativeGemmPanelSequence sequence;sequence.count=p.panels;
  sequence.origin_steps[0][1]=p.incoming;sequence.origin_steps[2][1]=p.kept;
  for(S row=0;row<p.rows;row+=p.rows_per_call){
    const S rows=std::min(p.rows_per_call,p.rows-row);
    auto a=source.matrix,c=output.matrix;
    a.origin={row,0};a.shape={rows,p.incoming};
    c.origin={row,0};c.shape={rows,p.kept};
    session.MultiplyRegularPanels(NativeGemmOperation::kNoTranspose,
        NativeGemmOperation::kNoTranspose,{1,0},a,connector.matrix,{0,0},c,sequence,stats);
  }
}
std::optional<NativeTensorMergePlan> PlanScalapackNativeTensorMerge(
    const NativeTensorLayout& left,const NativeTensorLayout& right,const NativeTensorLayout& next){
  NativeTensorMatrixShape(left);NativeTensorMatrixShape(right);const auto output_shape=NativeTensorMatrixShape(next);
  Require(left.extents.size()>=2&&right.extents.size()>=2&&left.extents.back()==right.extents.front(),"native merge planner bond dimensions differ");
  const S boundary=left.extents.size()-1,k=left.extents.back();
  std::vector<S> extents(left.extents.begin(),left.extents.end()-1);extents.insert(extents.end(),right.extents.begin()+1,right.extents.end());
  Require(extents==next.extents,"native merge planner output extents differ");
  const auto side=[&](S axis){return axis<boundary?S(0):S(1);};
  const auto source_axis=[&](S axis){return axis<boundary?axis:axis-boundary+1;};
  std::optional<NativeTensorMergePlan> best;
  NativeTensorLayout natural_left=left,natural_right=right;natural_left.tile=natural_right.tile=next.tile;
  natural_left.row_axes.clear();natural_left.column_axes={boundary};for(S a=0;a<boundary;++a)natural_left.row_axes.push_back(a);
  natural_right.row_axes={0};natural_right.column_axes.clear();for(S a=1;a<right.extents.size();++a)natural_right.column_axes.push_back(a);
  const auto left_values=Extent(left,left.row_axes)*Extent(left,left.column_axes),right_values=Extent(right,right.row_axes)*Extent(right,right.column_axes);
  const auto baseline_reorders=local::CheckedAdd({Same(left,natural_left)?0:left_values,Same(right,natural_right)?0:right_values});
  for(S row_side=0;row_side<2;++row_side){NativeTensorMergePlan plan;plan.left=left;plan.right=right;plan.left.tile=plan.right.tile=next.tile;plan.swapped_operands=row_side!=0;
    std::array<bool,64> free{};std::array<std::vector<S>,2> free_axes,fixed_axes;
    for(S dimension=0;dimension<2;++dimension){const auto& axes=dimension?next.column_axes:next.row_axes;const S desired=dimension?1-row_side:row_side;S first=axes.size();
      while(first&&(side(axes[first-1])==desired||extents[axes[first-1]]==1))--first;
      for(S at=first;at<axes.size();++at)if(side(axes[at])==desired){free[axes[at]]=true;free_axes[desired].push_back(source_axis(axes[at]));}
    }
    std::vector<S> fixed;for(const auto* axes:{&next.row_axes,&next.column_axes})for(auto axis:*axes)if(!free[axis]){fixed.push_back(axis);fixed_axes[side(axis)].push_back(source_axis(axis));}
    auto& row_factor=row_side?plan.right:plan.left;auto& column_factor=row_side?plan.left:plan.right;
    row_factor.row_axes=free_axes[row_side];row_factor.column_axes=fixed_axes[row_side];row_factor.column_axes.push_back(row_side?0:boundary);
    column_factor.row_axes=fixed_axes[1-row_side];column_factor.row_axes.push_back(row_side?boundary:0);column_factor.column_axes=free_axes[1-row_side];
    try{const auto a_shape=NativeTensorMatrixShape(row_factor),b_shape=NativeTensorMatrixShape(column_factor);
      plan.output_panel_shape={a_shape[0],b_shape[1]};plan.panel_count=1;plan.output_elements=Mul(output_shape[0],output_shape[1]);
      std::array<std::array<S,2>,64> output_strides{};std::array<S,64> factor_strides{};
      for(S dimension=0;dimension<2;++dimension){S stride=1;const auto& axes=dimension?next.column_axes:next.row_axes;for(S at=axes.size();at-->0;){output_strides[axes[at]][dimension]=stride;stride=Mul(stride,extents[axes[at]]);}}
      std::array<S,2> factor_stride{k,k};for(S at=fixed.size();at-->0;){const auto axis=fixed[at],owner=side(axis);factor_strides[axis]=factor_stride[owner];factor_stride[owner]=Mul(factor_stride[owner],extents[axis]);}
      for(auto axis:fixed)if(extents[axis]>1){const auto at=plan.panels.axis_count++;plan.panels.axis_extents[at]=extents[axis];plan.panel_count=Mul(plan.panel_count,extents[axis]);
        auto& steps=plan.panels.axis_origin_steps[at];steps[2]=output_strides[axis];
        if(side(axis)==row_side)steps[0][1]=factor_strides[axis];else steps[1][0]=factor_strides[axis];}
      if(plan.panel_count>INT_MAX)continue;
      plan.panels.count=plan.panel_count;plan.input_reordered_elements=local::CheckedAdd({Same(left,plan.left)?0:left_values,Same(right,plan.right)?0:right_values});
      // Protocol work belongs to the current contraction. A future tiny
      // storage tile must not multiply the allowed number of PZGEMM calls.
      const auto current_tile=std::max(next.tile,std::gcd(left.tile,right.tile));
      const auto panel_budget=std::min(local::CheckedAdd({(output_shape[0]+current_tile-1)/current_tile,(output_shape[1]+current_tile-1)/current_tile}),
          Mul(S(64),(std::min(output_shape[0],output_shape[1])+current_tile-1)/current_tile));
      plan.prefer_direct=plan.panel_count<=panel_budget&&plan.input_reordered_elements<=local::CheckedAdd({baseline_reorders,plan.output_elements});
      if(!best||std::tie(plan.panel_count,plan.input_reordered_elements)<std::tie(best->panel_count,best->input_reordered_elements))best=std::move(plan);
    }catch(const local::LocalInputError&){/* This factor partition exceeds LP64. */}
    catch(const local::ResourceLimit&){/* Keep the other legal orientation. */}
  }
  return best;
}
NativeTensorGateWindowPlan PlanScalapackNativeGateWindowLayout(
    const NativeTensorLayout& admitted,const std::vector<std::vector<S>>& gates,
    const NativeTensorLayout* left,const NativeTensorLayout* right,const NativeTensorLayout* terminal,std::array<S,2> source_grid,S packed_frame,S exchange_frame,const NativeTensorGateWindowPlacement* destination,bool bounded_actual_shape_chain){
  const auto admitted_shape=NativeTensorMatrixShape(admitted);
  Require(source_grid[0]&&source_grid[1],"native gate window process grid is empty");
  Require(bool(left)==bool(right),"native gate window requires both merge factors");
  if(terminal){NativeTensorMatrixShape(*terminal);Require(terminal->extents==admitted.extents,"native gate window terminal extents differ");}
  const S last=admitted.extents.size()-1,boundary=left?left->extents.size()-1:last;
  std::optional<NativeTensorLayout> natural_merge;
  if(left){auto layout=admitted;layout.row_axes.clear();layout.column_axes.clear();
    for(S axis=0;axis<admitted.extents.size();++axis)(axis<boundary?layout.row_axes:layout.column_axes).push_back(axis);
    try{NativeTensorMatrixShape(layout);natural_merge=std::move(layout);}catch(const local::LocalInputError&){/* LP64 cannot represent natural output. */}}
  for(S axis=1;axis<last;++axis)Require(admitted.extents[axis]==2,"native gate window physical axis is not binary");
  std::array<S,64> frequency{};for(const auto& gate:gates){DescribePackedAxes(admitted,gate,{1,1});for(auto axis:gate)++frequency[axis];}
  const auto side=[&](S axis){return left&&axis>=boundary?S(1):S(0);};
  std::optional<NativeTensorGateWindowPlan> best;
  const auto score=[&](const NativeTensorGateWindowPlan& x){
    const auto routed=local::CheckedAdd({x.merge_output_redistribution_elements,x.terminal_redistribution_elements,x.gate_routed_elements_upper_bound,x.publication_redistribution_elements});
    const auto tile_values=Mul(admitted.tile,admitted.tile);
    const auto arithmetic_unit=Mul(Mul(tile_values,admitted.tile),Mul(x.gate_grid[0],x.gate_grid[1]));
    const auto pack_unit=Mul(Mul(tile_values,sizeof(N)),S(8));
    return local::CheckedAdd({x.gate_calls,x.merge_calls,routed/tile_values+(routed%tile_values?1U:0U),
        x.gate_complex_multiply_adds/arithmetic_unit,x.gate_local_pack_bytes/pack_unit});};
  const auto better=[&](const NativeTensorGateWindowPlan& a,const NativeTensorGateWindowPlan& b){
    return std::make_tuple(score(a),a.gate_calls+a.merge_calls,a.input_reordered_elements,a.layout.row_axes,a.layout.column_axes)<
      std::make_tuple(score(b),b.gate_calls+b.merge_calls,b.input_reordered_elements,b.layout.row_axes,b.layout.column_axes);};
  const auto evaluate=[&](const NativeTensorLayout& layout){
    NativeTensorGateWindowPlan candidate;candidate.layout=layout;
    candidate.gate_grid=source_grid;
    if(destination){const auto target=(*destination)(layout);Require(target.grid[0]&&target.grid[1],"native gate window destination grid is empty");candidate.gate_grid=target.grid;candidate.publication_redistribution_elements=target.publication_redistribution_elements;
      if(target.maximum_local_elements){const auto shape=NativeTensorMatrixShape(layout);const auto maximum=[&](S n,S p){const S base=n/layout.tile/p*layout.tile;return base+std::min(layout.tile,n-base*p);};
        if(Mul(maximum(shape[0],target.grid[0]),maximum(shape[1],target.grid[1]))>target.maximum_local_elements)return;}}
    Require(candidate.gate_grid[0]&&candidate.gate_grid[1],"native gate window destination grid is empty");
    const bool extra=(terminal&&NativeTensorAxisPartitionEquivalent(layout,*terminal))||(natural_merge&&NativeTensorAxisPartitionEquivalent(layout,*natural_merge));
    Require(bounded_actual_shape_chain||NativeTensorMatrixShape(layout)==admitted_shape||extra,"native gate window changed admitted matrix shape");
    const auto values=Mul(admitted_shape[0],admitted_shape[1]);
    if(left){const auto merge=PlanScalapackNativeTensorMerge(*left,*right,layout);
      candidate.merge_direct=merge&&merge->prefer_direct;candidate.merge_calls=candidate.merge_direct?merge->panel_count:1;
      candidate.input_reordered_elements=merge?merge->input_reordered_elements:0;candidate.merge_output_redistribution_elements=candidate.merge_direct?0:values;}
    candidate.terminal_redistribution_elements=terminal&&!NativeTensorAxisPartitionEquivalent(layout,*terminal)?values:0;
    for(const auto& gate:gates){const auto packed=packed_frame?PlanScalapackNativePackedGate(layout,gate,candidate.gate_grid,packed_frame):NativeTensorPackedGatePlan{};
      const auto partner=packed.owner_preserving?NativeTensorPackedGatePlan{}:PlanScalapackNativePartnerGate(layout,gate,candidate.gate_grid,packed_frame);
      const auto retained=packed.owner_preserving||partner.partner_ranks?NativeTensorGateExecutionCost{}:PlanScalapackNativeRetainedGate(layout,gate,packed_frame?packed_frame:exchange_frame);
      candidate.gate_calls=local::CheckedAdd({candidate.gate_calls,packed.owner_preserving?packed.frames:partner.partner_ranks?partner.frames:retained.calls});
      candidate.gate_complex_multiply_adds=local::CheckedAdd({candidate.gate_complex_multiply_adds,packed.owner_preserving?packed.global_complex_multiply_adds:partner.partner_ranks?partner.global_complex_multiply_adds:retained.global_complex_multiply_adds});
      candidate.gate_local_pack_bytes=local::CheckedAdd({candidate.gate_local_pack_bytes,packed.owner_preserving?packed.global_pack_bytes:Mul(values,2*sizeof(N))});
      if(!packed.owner_preserving)candidate.gate_routed_elements_upper_bound=local::CheckedAdd({candidate.gate_routed_elements_upper_bound,partner.partner_ranks?partner.global_remote_values:Mul(values,S(2))});
      if(packed.owner_preserving)++candidate.packed_gates;else ++candidate.selector_gates;}
    if(!best||better(candidate,*best))best=std::move(candidate);
  };
  evaluate(admitted);
  std::array<std::vector<S>,2> physical,bonds;S row_bits=0;
  for(S axis=1;axis<last;++axis)physical[side(axis)].push_back(axis);
  for(auto axis:admitted.row_axes)if(axis&&axis<last)++row_bits;else bonds[0].push_back(axis);
  for(auto axis:admitted.column_axes)if(!axis||axis==last)bonds[1].push_back(axis);
  // A bounded O(bits) family exposes low physical strides independently of
  // odd retained bonds and fills narrow process-grid dimensions. Keeping the
  // arbitrary bonds outermost makes physical orbit strides powers of two.
  if(bounded_actual_shape_chain)for(S count=0;count<last;++count)for(S ordering=0;ordering<3;++ordering){
    std::vector<S> axes;for(S axis=1;axis<last;++axis)axes.push_back(axis);
    if(ordering==1)std::reverse(axes.begin(),axes.end());
    if(ordering==2)std::stable_sort(axes.begin(),axes.end(),[&](S a,S b){return frequency[a]<frequency[b];});
    auto layout=admitted;layout.row_axes=bonds[0];layout.column_axes=bonds[1];
    layout.row_axes.insert(layout.row_axes.end(),axes.begin(),axes.begin()+count);
    layout.column_axes.insert(layout.column_axes.end(),axes.begin()+count,axes.end());
    try{evaluate(layout);}catch(const local::LocalInputError&){/* LP64 shape unavailable. */}
    catch(const local::ResourceLimit&){/* Keep a representable bounded fold. */}
  }
  // Runtime chains use only this linear family; no full window refinement or
  // structural-plan traversal occurs on a cache miss. Other callers preserve
  // the established admitted-shape Sycamore selector and its defaults.
  if(bounded_actual_shape_chain){Require(best.has_value(),"native gate window has no layout within temporary bound");return *best;}
  // Different physical counts in each factor and both factor orientations
  // explore all grouped memberships. Three deterministic orders seed a bounded
  // local search; neither tensor data nor a list of panels is materialized.
  for(S row_left=0;row_left<=physical[0].size();++row_left){
    if(row_left>row_bits||row_bits-row_left>physical[1].size())continue;
    for(S ordering=0;ordering<3;++ordering)for(S row_side=0;row_side<(left?2U:1U);++row_side){
      auto ordered=physical;
      for(auto& axes:ordered){if(ordering==1)std::reverse(axes.begin(),axes.end());
        if(ordering==2)std::stable_sort(axes.begin(),axes.end(),[&](S a,S b){return frequency[a]<frequency[b];});}
      NativeTensorLayout layout=admitted;layout.row_axes.clear();layout.column_axes.clear();
      std::array<std::array<std::vector<S>,2>,2> groups;
      for(S factor=0;factor<2;++factor){const S count=factor?row_bits-row_left:row_left;
        for(S at=0;at<ordered[factor].size();++at)groups[at<count?0:1][factor].push_back(ordered[factor][at]);}
      for(S dimension=0;dimension<2;++dimension){for(auto axis:bonds[dimension])groups[dimension][side(axis)].push_back(axis);
        auto& axes=dimension?layout.column_axes:layout.row_axes;const S suffix=dimension?1-row_side:row_side;
        for(S factor:{1-suffix,suffix})axes.insert(axes.end(),groups[dimension][factor].begin(),groups[dimension][factor].end());}
      evaluate(layout);
    }
  }
  for(S pass=0;pass<2&&best;++pass){const auto start=*best;const auto rows=start.layout.row_axes.size(),count=admitted.extents.size();
    for(S a=0;a<count;++a)for(S b=a+1;b<count;++b){auto candidate=start.layout;
      auto& x=a<rows?candidate.row_axes[a]:candidate.column_axes[a-rows];auto& y=b<rows?candidate.row_axes[b]:candidate.column_axes[b-rows];
      if(left&&side(x)!=side(y))continue;
      if((a<rows)!=(b<rows)&&(!x||x==last||!y||y==last))continue;
      std::swap(x,y);evaluate(candidate);
      // Exchanging membership can temporarily put a frequently used bit at a
      // costly low column stride. Also try its final column position in the
      // same step, avoiding that artificial single-swap cost barrier.
      if(a<rows&&b>=rows)for(S at=0;at<candidate.column_axes.size();++at){
        if(at==b-rows||(left&&side(candidate.column_axes[at])!=side(candidate.column_axes[b-rows])))continue;
        auto rotated=candidate;std::swap(rotated.column_axes[at],rotated.column_axes[b-rows]);evaluate(rotated);}
    }
    if(!better(*best,start))break;
  }
  std::vector<NativeTensorLayout> extras;if(natural_merge)extras.push_back(*natural_merge);if(terminal)extras.push_back(*terminal);
  for(const auto& extra:extras){
    std::vector<NativeTensorLayout> seeds{extra};
    for(S ordering=0;ordering<6;++ordering){auto candidate=extra;
      for(auto* axes:{&candidate.row_axes,&candidate.column_axes})std::stable_sort(axes->begin(),axes->end(),[&](S a,S b){
        if((!a||a==last)!=(!b||b==last))return ordering<3?bool(a&&a!=last):bool(!a||a==last);
        if(ordering%3==0)return a<b;
        if(ordering%3==1)return a>b;
        return std::tie(frequency[a],a)<std::tie(frequency[b],b);});
      if(std::none_of(seeds.begin(),seeds.end(),[&](const NativeTensorLayout& x){return Same(x,candidate);}))seeds.push_back(std::move(candidate));}
    for(const auto& seed:seeds){const auto earlier=best;best.reset();evaluate(seed);
    if(!best){best=earlier;continue;}
    for(S pass=0;pass<std::min(S(16),admitted.extents.size());++pass){const auto start=*best;
      for(S dimension=0;dimension<2;++dimension){const auto& axes=dimension?start.layout.column_axes:start.layout.row_axes;
        for(S a=0;a<axes.size();++a)for(S b=a+1;b<axes.size();++b){auto candidate=start.layout;auto& order=dimension?candidate.column_axes:candidate.row_axes;std::swap(order[a],order[b]);evaluate(candidate);}}
      if(!better(*best,start))break;
    }
    // Compare complete executable windows, including their selectors. A very
    // narrow seed can have four ordinary row panels yet need thousands of
    // retained column calls, so its hypothetical active-row cost is no bound.
    // Bound arithmetic, including actual padded packed frames, relative to
    // the complete current window. Compact packing can therefore admit a
    // terminal-compatible middle layout that was too expensive with selectors.
    if(earlier){const auto arithmetic_limit=Mul(S(16),std::max(S(1),S(earlier->gate_complex_multiply_adds)));
      if((NativeTensorMatrixShape(best->layout)!=admitted_shape&&best->gate_complex_multiply_adds>arithmetic_limit)||better(*earlier,*best))best=earlier;}
    }
  }
  Require(best.has_value(),"native gate window has no layout within temporary bound");return *best;
}
namespace {
NativeDistributedTensor AllocateTensor(const ScalapackNativeGemm& session,const NativeTensorLayout& layout,MPI_Comm comm,NativeTensorStatistics* stats){
  {Elapsed setup(stats?&stats->redistribution_setup_seconds:nullptr);session.ValidateCommunicator(comm);}NativeDistributedTensor t;
  Phase(comm,[&]{Elapsed setup(stats?&stats->redistribution_setup_seconds:nullptr);const auto shape=NativeTensorMatrixShape(layout);const auto local=session.LocalLayout(shape,layout.tile);
    const auto safety=session.ledger()->ReserveWorkspace(session.safety_reserve_bytes());
    auto lease=std::make_shared<local::MemoryReservation>(session.ledger()->ReserveResident(Mul(local.storage_elements,sizeof(N))));
    auto values=std::make_shared<std::vector<N>>(local.storage_elements,N{});
    t.layout=layout;t.matrix={values->data(),values->size(),local.leading_dimension,shape,{0,0},shape,layout.tile,values,lease,session.grid_identity()};},stats);
  AgreeLayout(comm,layout,stats);return t;
}
}
NativeDistributedTensor AllocateScalapackNativeTensor(const ScalapackNativeGemm& session,const NativeTensorLayout& layout,MPI_Comm comm){
  return AllocateTensor(session,layout,comm,nullptr);
}
NativeDistributedTensor RedistributeScalapackNativeTensor(const ScalapackNativeGemm& from,const NativeDistributedTensor& source,
    const ScalapackNativeGemm& to,const NativeTensorLayout& target,MPI_Comm comm,S frame,NativeTensorStatistics* stats,NativeTensorRoutePolicy route_policy){
  const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeRedistribution,false);
  Elapsed elapsed(stats?&stats->redistribution_seconds:nullptr);
  const auto phase=[&](auto body){Phase(comm,std::move(body),stats);};ScalapackLocalMatrixLayout input{};NativeTensorRoutePlan route_plan;route_plan.frame=frame;
  {Elapsed setup(stats?&stats->redistribution_setup_seconds:nullptr);from.ValidateCommunicator(comm);to.ValidateCommunicator(comm);}
  phase([&]{Elapsed setup(stats?&stats->redistribution_setup_seconds:nullptr);input=Validate(from,source);NativeTensorMatrixShape(target);Require(source.layout.extents==target.extents,"native tensor redistribution changes extents");Require(frame>0,"native tensor frame is zero");
    if(from.logical_size()>1&&!ProvablyLocalTensorRoute(from,source.layout,to,target)){const auto shape=source.matrix.global_shape,grid=from.grid();
      const S maximum=Mul(NativeTensorMaximumLocalExtent(shape[0],source.layout.tile,grid[0]),NativeTensorMaximumLocalExtent(shape[1],source.layout.tile,grid[1]));
      route_plan=PlanNativeTensorRoute(frame,maximum,from.logical_size(),Mul(28,from.logical_size()),sizeof(NativeTensorRouteGeometry),route_policy.admitted_workspace_bytes);}
  });
  AgreeLayout(comm,source.layout,stats);AgreeLayout(comm,target,stats);
  if(stats)stats->route_detail_available=true;
  int reuse=NativeTensorMatrixLayoutEquivalent(source.layout,target)&&from.grid()==to.grid()&&from.rank_order()==to.rank_order()&&from.ledger()==to.ledger();
  Agreement(stats,[&]{Mpi(MPI_Allreduce(MPI_IN_PLACE,&reuse,1,MPI_INT,MPI_MIN,comm));});
  if(reuse){
    NativeDistributedTensor result;phase([&]{Elapsed setup(stats?&stats->redistribution_setup_seconds:nullptr);result=source;result.layout=target;result.matrix.grid_identity=to.grid_identity();});if(stats)++stats->reused_buffers;return result;
  }
  auto result=AllocateTensor(to,target,comm,stats);
  TensorRedistribution route(from,source.layout,to,result,comm,route_plan.frame,input.local_elements,stats,true,route_plan.optimized);
  for(S start=0;start<route.maximum();){
    const S slots=std::min(route.frame(),route.maximum()-start);
    route.Consume(slots,[&](S at)->std::optional<TensorRedistribution::Route>{
      const S index=start+at;if(index>=input.local_elements)return std::nullopt;
      const S i=index%input.local_rows,j=index/input.local_rows;
      const auto g=Global(from,input,source.layout.tile,i,j);
      return route.Map(g[0],g[1],source.matrix.data[j*source.matrix.leading_dimension+i]);
    },start+slots==route.maximum());
    start+=slots;
  }
  route.Record();return result;
}
NativeTensorMergePreparation PrepareScalapackNativeTensorMerge(
    const NativeTensorLayout& left,const NativeTensorLayout& right,const NativeTensorLayout& next,NativeTensorMergeOutput output){
    NativeTensorMatrixShape(left);NativeTensorMatrixShape(right);NativeTensorMatrixShape(next);
    Require(left.extents.size()>=3&&right.extents.size()>=3,"native merge needs MPS blocks");
    Require(left.extents.back()==right.extents.front(),"native merge bond dimensions differ");
    NativeTensorMergePreparation result;auto& a=result.left_;auto& b=result.right_;auto& c=result.natural_;
    result.next_=next;a=left;b=right;a.row_axes.clear();a.column_axes={a.extents.size()-1};
    for(S i=0;i+1<a.extents.size();++i)a.row_axes.push_back(i);
    b.row_axes={0};b.column_axes.clear();for(S i=1;i<b.extents.size();++i)b.column_axes.push_back(i);
    c.extents.assign(a.extents.begin(),a.extents.end()-1);
    c.extents.insert(c.extents.end(),b.extents.begin()+1,b.extents.end());c.tile=next.tile;
    for(S i=0;i<c.extents.size();++i)(i+1<a.extents.size()?c.row_axes:c.column_axes).push_back(i);
    Require(c.extents==next.extents,"native merge output axes differ");
    Require(output==NativeTensorMergeOutput::kNext||output==NativeTensorMergeOutput::kKernel,"native merge output policy invalid");
    result.direct_=PlanScalapackNativeTensorMerge(left,right,next);
    result.route_output_=output==NativeTensorMergeOutput::kNext;
    result.output_=result.route_output_||result.direct()||Transposed(c,next)?next:c;
    return result;
}
NativeDistributedTensor MergeScalapackNativeTensorsConsuming(const ScalapackNativeGemm& session,
    const NativeDistributedTensor& left,const std::vector<double>& lambda,const NativeDistributedTensor& right,
    const NativeTensorLayout& next,MPI_Comm comm,S frame,NativeTensorStatistics* stats,NativeTensorRoutePolicy route_policy){
  session.ValidateCommunicator(comm);std::optional<NativeTensorMergePreparation> prepared;
  Phase(comm,[&]{prepared=PrepareScalapackNativeTensorMerge(left.layout,right.layout,next);});
  // The general public entry point still accepts unprepared storage.
  const auto passes=stats?stats->redistribution_passes:0,wire=stats?stats->redistribution_wire_sent_bytes:0;
  auto a=RedistributeScalapackNativeTensor(session,left,session,prepared->left(),comm,frame,stats,route_policy);
  auto b=RedistributeScalapackNativeTensor(session,right,session,prepared->right(),comm,frame,stats,route_policy);
  if(stats){stats->input_redistribution_passes+=stats->redistribution_passes-passes;stats->input_redistribution_wire_bytes+=stats->redistribution_wire_sent_bytes-wire;}
  return MergeScalapackNativeTensorsConsuming(session,std::move(a),lambda,std::move(b),*prepared,comm,frame,stats,route_policy);
}
NativeDistributedTensor MergeScalapackNativeTensorsConsuming(const ScalapackNativeGemm& session,
    NativeDistributedTensor&& left,const std::vector<double>& lambda,NativeDistributedTensor&& right,
    const NativeTensorMergePreparation& prepared,MPI_Comm comm,S frame,NativeTensorStatistics* stats,NativeTensorRoutePolicy route_policy){
  session.ValidateCommunicator(comm);
  const auto& a=prepared.left_;const auto& c=prepared.natural_;
  const auto& next=prepared.next_;const auto& direct=prepared.direct_;
  Phase(comm,[&]{
    Validate(session,left);Validate(session,right);NativeTensorMatrixShape(next);
    Require(Same(left.layout,prepared.left())&&Same(right.layout,prepared.right()),"native merge prepared factor layout differs");
    const auto bond=left.layout.extents.back();
    Require(bond==right.layout.extents.front()&&lambda.size()==bond,"native merge bond dimensions differ");
    for(double x:lambda)if(!std::isfinite(x)||x<0)throw local::NumericalFailure("native merge Lambda is invalid");
  });
  AgreeLayout(comm,prepared.left());AgreeLayout(comm,prepared.right());AgreeLayout(comm,next);
  std::uint64_t hash=UINT64_C(1469598103934665603);for(double x:lambda){const auto* bytes=reinterpret_cast<const unsigned char*>(&x);for(S i=0;i<sizeof(x);++i){hash^=bytes[i];hash*=UINT64_C(1099511628211);}}
  Word(hash,prepared.direct());Word(hash,prepared.swapped());
  Word(hash,prepared.route_output_);
  if(prepared.direct()){Word(hash,direct->panel_count);for(auto d:direct->output_panel_shape)Word(hash,d);}
  const std::array<std::uint64_t,2> in{hash,~hash};std::array<std::uint64_t,2> out{};
  Mpi(MPI_Allreduce(in.data(),out.data(),2,MPI_UINT64_T,MPI_MIN,comm));Require(out[0]==~out[1],"native merge Lambda differs across ranks");
  // Keep the existing preparation failure boundary; no second layout choice.
  Phase(comm,[&]{Require(frame>0,"native merge frame is zero");});
  // No allocating layout copy may escape the coordinated failure boundary.
  // Moving also empties wrapper temporaries so fallback can release the routes.
  static_assert(std::is_nothrow_move_constructible_v<NativeDistributedTensor>);
  static_assert(std::is_nothrow_move_assignable_v<NativeDistributedTensor>);
  auto x=std::move(left);auto y=std::move(right);
  // NativeGemmMatrixView has a destructor and therefore copies its shared
  // tokens during the tensor move. Clear those tokens in the caller as well.
  left={};right={};
  if(stats)stats->tensor_path_statistics_available=true;
  const auto input_passes=stats?stats->redistribution_passes:0,input_wire=stats?stats->redistribution_wire_sent_bytes:0;
  if(direct&&direct->prefer_direct){
    if(stats){stats->input_redistribution_passes+=stats->redistribution_passes-input_passes;stats->input_redistribution_wire_bytes+=stats->redistribution_wire_sent_bytes-input_wire;}
    auto result=AllocateScalapackNativeTensor(session,next,comm);
    const auto local=session.LocalLayout(x.matrix.global_shape,x.layout.tile);const auto bond=lambda.size();
    Phase(comm,[&]{for(S j=0;j<local.local_columns;++j)for(S i=0;i<local.local_rows;++i){const auto g=Global(session,local,x.layout.tile,i,j);
      const auto weight=lambda[(direct->swapped_operands?g[0]:g[1])%bond];auto& value=x.matrix.data[j*x.matrix.leading_dimension+i];value.real*=weight;value.imag*=weight;}});
    auto row=direct->swapped_operands?y.matrix:x.matrix,column=direct->swapped_operands?x.matrix:y.matrix,c_view=result.matrix;
    row.shape={direct->output_panel_shape[0],bond};column.shape={bond,direct->output_panel_shape[1]};c_view.shape=direct->output_panel_shape;
    {Elapsed elapsed(stats?&stats->gemm_seconds:nullptr);
      session.MultiplyRegularPanels(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,{1,0},row,column,{0,0},c_view,direct->panels,stats?&stats->gemm_details:nullptr);}
    if(stats){stats->gemm_calls+=direct->panel_count;++stats->merge_direct_outputs;}
    return result;
  }
  if(stats){stats->input_redistribution_passes+=stats->redistribution_passes-input_passes;stats->input_redistribution_wire_bytes+=stats->redistribution_wire_sent_bytes-input_wire;}
  const bool transpose=Transposed(c,next);
  auto result=AllocateScalapackNativeTensor(session,transpose?next:c,comm);
  const auto local=session.LocalLayout(x.matrix.global_shape,x.layout.tile);
  Phase(comm,[&]{for(S j=0;j<local.local_columns;++j){const auto k=(j/a.tile*session.grid()[1]+local.process_column)*a.tile+j%a.tile;
    for(S i=0;i<local.local_rows;++i){auto& z=x.matrix.data[j*x.matrix.leading_dimension+i];z.real*=lambda[k];z.imag*=lambda[k];}}});
  {Elapsed elapsed(stats?&stats->gemm_seconds:nullptr);
    if(transpose)session.MultiplyRegularPanels(NativeGemmOperation::kTranspose,NativeGemmOperation::kTranspose,{1,0},y.matrix,x.matrix,{0,0},result.matrix,NativeGemmPanelSequence{},stats?&stats->gemm_details:nullptr);
    else session.MultiplyRegularPanels(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,{1,0},x.matrix,y.matrix,{0,0},result.matrix,NativeGemmPanelSequence{},stats?&stats->gemm_details:nullptr);}
  if(stats)++stats->gemm_calls;
  x={};y={};
  // The outer runtime already owns the final storage descriptor. Preserve the
  // efficient current GEMM and hand its actual layout to that single route.
  if(!prepared.route_output_)return result;
  const auto output_passes=stats?stats->redistribution_passes:0,output_wire=stats?stats->redistribution_wire_sent_bytes:0;
  auto final=RedistributeScalapackNativeTensor(session,result,session,next,comm,frame,stats,route_policy);
  if(stats){stats->output_redistribution_passes+=stats->redistribution_passes-output_passes;stats->output_redistribution_wire_bytes+=stats->redistribution_wire_sent_bytes-output_wire;if(Same(result.layout,next))++stats->merge_direct_outputs;}
  return final;
}
NativeDistributedTensor ApplyScalapackNativeTensorGate(const ScalapackNativeGemm& session,const NativeDistributedTensor& source,
    const std::vector<S>& axes,const std::vector<sam::Complex>& gate,const NativeTensorLayout& next,MPI_Comm comm,S frame,NativeTensorStatistics* stats,const NativePackedGateContext* packed){
  const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeGate);
  session.ValidateCommunicator(comm);ScalapackLocalMatrixLayout local{};bool diagonal=false;NativeTensorPackedGatePlan packed_plan,partner_plan;
  std::optional<PreparedDiagonalChain> prepared;const NativeTensorPhysicalGateView one{axes,gate};
  const NativeTensorLocalGateContext local_context{packed?packed->threads:1,packed?packed->packing_parallel_min_elements:16384};
  Phase(comm,[&]{local=Validate(session,source);ValidatePhysicalGateAxes(source.layout,axes);
    diagonal=NativeTensorPhysicalGateIsDiagonal(gate,axes.size());
    NativeTensorMatrixShape(next);Require(next.extents==source.layout.extents,"native tensor gate/next dimensions differ");
    if(!diagonal)PlanScalapackNativeGateLayout(source.layout,axes,source.layout.tile,INT_MAX,session.grid());
    if(packed){Require(packed->session&&packed->frame_elements&&packed->threads&&packed->threads<=INT_MAX,"native packed gate context is incomplete");
      Require(packed->session->grid()==std::array<S,2>{1,session.logical_size()}&&packed->session->logical_rank()==session.logical_rank()&&packed->session->ledger()==session.ledger(),"native packed gate authority differs from source owners");
      if(!diagonal){packed_plan=PlanScalapackNativePackedGate(source.layout,axes,session.grid(),packed->frame_elements);
        if(!packed_plan.owner_preserving&&Same(source.layout,next))partner_plan=PlanScalapackNativePartnerGate(source.layout,axes,session.grid(),packed->frame_elements);}}
    if(diagonal)prepared.emplace(PrepareDiagonalChain(session,source,local,&one,1,local_context));});
  AgreeLayout(comm,source.layout);AgreeLayout(comm,next);
  std::uint64_t axis_hash=UINT64_C(1469598103934665603);Word(axis_hash,axes.size());for(auto axis:axes)Word(axis_hash,axis);Word(axis_hash,gate.size());
  Word(axis_hash,packed!=nullptr);if(packed){Word(axis_hash,packed->frame_elements);Word(axis_hash,packed->threads);Word(axis_hash,packed->packing_parallel_min_elements);Word(axis_hash,bool(packed->activate));Word(axis_hash,packed->stream_next_output);}
  const std::array<std::uint64_t,2> axis_words{axis_hash,~axis_hash};std::array<std::uint64_t,2> axis_agreement{};
  Mpi(MPI_Allreduce(axis_words.data(),axis_agreement.data(),2,MPI_UINT64_T,MPI_MIN,comm));
  Require(axis_agreement[0]==~axis_agreement[1],"native gate axes disagree across ranks");
  AgreePhysicalGate(comm,gate);
  if(stats){stats->tensor_path_statistics_available=true;stats->route_detail_available=true;}
  if(diagonal)return DiagonalChain(session,source,local,*prepared,next,comm,frame,stats,local_context);
  if(packed_plan.owner_preserving){
    if(packed->stream_next_output&&packed->session->safety_reserve_bytes()>=session.safety_reserve_bytes()&&!NativeTensorMatrixLayoutEquivalent(source.layout,next)){
      const auto passes=stats?stats->redistribution_passes:0,wire=stats?stats->redistribution_wire_sent_bytes:0;
      auto output=PackedGate(session,source,axes,gate,*packed,packed_plan,comm,stats,&next,frame);
      if(stats){stats->output_redistribution_passes+=stats->redistribution_passes-passes;stats->output_redistribution_wire_bytes+=stats->redistribution_wire_sent_bytes-wire;}return output;
    }
    auto output=PackedGate(session,source,axes,gate,*packed,packed_plan,comm,stats);
    if(Same(source.layout,next))return output;
    const auto passes=stats?stats->redistribution_passes:0,wire=stats?stats->redistribution_wire_sent_bytes:0;
    auto final=RedistributeScalapackNativeTensor(session,output,session,next,comm,frame,stats);
    if(stats){stats->output_redistribution_passes+=stats->redistribution_passes-passes;stats->output_redistribution_wire_bytes+=stats->redistribution_wire_sent_bytes-wire;}return final;
  }
  if(partner_plan.partner_ranks)return PartnerGate(session,source,axes,gate,*packed,partner_plan,comm,stats);
  return ExchangedGate(session,source,axes,gate,next,comm,packed?packed->frame_elements:frame,stats,packed);
}
}  // namespace sam::platform
