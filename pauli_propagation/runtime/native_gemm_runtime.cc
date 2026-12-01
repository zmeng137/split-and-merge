#include "platform/scalapack_native_gemm.h"
#include "native_parallel_work.h"
#include "benchmark/factor_stage_profile.h"
#include "platform/mpi_uint64_range.h"
#include "platform/mpi_uint64_sequence_agreement.h"
#include "platform/scalapack_lp64_abi.h"
#include "local/local_errors.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <optional>
#include <utility>

namespace sam::platform {
namespace {
using S=std::size_t;
using N=ScalapackComplex128;
void Require(bool ok,const char* message){if(!ok)throw sam::local::LocalInputError(message);}
void Mpi(int status){if(status!=MPI_SUCCESS)throw sam::local::InternalFault("native GEMM MPI collective failed");}
int Integer(S x){Require(x<=static_cast<S>(std::numeric_limits<int>::max()),"native GEMM exceeds LP64 range");return static_cast<int>(x);}
S Mul(S x,S y){return sam::local::CheckedMultiply({x,y});}
S Add(S x,S y){return sam::local::CheckedAdd({x,y});}
void Status(MPI_Comm comm,int local,NativeGemmStatistics* stats=nullptr){
  const double start=stats?MPI_Wtime():0;
  int global=0;Mpi(MPI_Allreduce(&local,&global,1,MPI_INT,MPI_MAX,comm));
  if(stats){stats->protocol_seconds+=MPI_Wtime()-start;++stats->protocol_collectives;}
  if(global==1)throw sam::local::ResourceLimit("native GEMM rank-local memory admission failed");
  if(global==2)throw sam::local::LocalInputError("native GEMM preflight rejected on at least one member");
  if(global!=0)throw sam::local::InternalFault("native GEMM rank-local setup failed");
}
template<class Fn> void Phase(MPI_Comm comm,Fn action,NativeGemmStatistics* stats=nullptr){
  int status=0;
  try{action();}catch(const std::bad_alloc&){status=1;}
  catch(const sam::local::ResourceLimit&){status=1;}
  catch(const sam::local::LocalInputError&){status=2;}
  catch(...){status=3;}
  Status(comm,status,stats);
}
struct Elapsed {
  double* result;double start;
  explicit Elapsed(double* value):result(value),start(value?MPI_Wtime():0){}
  ~Elapsed(){if(result)*result+=MPI_Wtime()-start;}
};
void Agree(MPI_Comm comm,std::uint64_t value){
  std::uint64_t lo=0,hi=0;Mpi(AllreduceUint64Range(comm,value,&lo,&hi));
  Require(lo==hi,"native GEMM collective metadata differs");
}
std::uint64_t Bits(double x){std::uint64_t result=0;static_assert(sizeof(result)==sizeof(x));std::memcpy(&result,&x,sizeof(x));return result;}
bool Finite(N z){return std::isfinite(z.real)&&std::isfinite(z.imag);}
char Operation(NativeGemmOperation op){
  switch(op){case NativeGemmOperation::kNoTranspose:return 'N';case NativeGemmOperation::kTranspose:return 'T';case NativeGemmOperation::kConjugateTranspose:return 'C';}
  throw sam::local::LocalInputError("native GEMM unsupported operation");
}
std::array<S,2> Effective(const NativeGemmMatrixView& v,char op){return op=='N'?v.shape:std::array<S,2>{v.shape[1],v.shape[0]};}
bool Overlap(const NativeGemmMatrixView& a,const NativeGemmMatrixView& b){
  if(!a.storage_elements||!b.storage_elements)return false;
  const auto a0=reinterpret_cast<std::uintptr_t>(a.data),b0=reinterpret_cast<std::uintptr_t>(b.data);
  const auto an=Mul(a.storage_elements,sizeof(N)),bn=Mul(b.storage_elements,sizeof(N));
  Require(a0<=std::numeric_limits<std::uintptr_t>::max()-an&&b0<=std::numeric_limits<std::uintptr_t>::max()-bn,"native GEMM storage address overflow");
  return a0<b0+bn&&b0<a0+an;
}
bool AddressedFinite(const NativeGemmMatrixView& v,const ScalapackLocalMatrixLayout& l,std::array<S,2> grid){
  // A spectator panel is a submatrix of a much larger resident allocation.
  // Count locally owned indices before each endpoint instead of scanning the
  // full parent allocation again for every panel.
  const auto prefix=[&](S end,S processes,S coordinate){
    const auto blocks=end/v.tile;const auto tail=blocks%processes;
    return blocks/processes*v.tile+(coordinate<tail?v.tile:coordinate==tail?end%v.tile:0);
  };
  const auto first_row=prefix(v.origin[0],grid[0],l.process_row),last_row=prefix(Add(v.origin[0],v.shape[0]),grid[0],l.process_row);
  const auto first_col=prefix(v.origin[1],grid[1],l.process_column),last_col=prefix(Add(v.origin[1],v.shape[1]),grid[1],l.process_column);
  return sam::mpo_measurement::parallel_work::Finite(v.data,v.leading_dimension,first_row,last_row,first_col,last_col);
}
std::array<int,9> Descriptor(const NativeGemmMatrixView& v,int context){
  std::array<int,9> d{};int info=0;
  const int m=Integer(v.global_shape[0]),n=Integer(v.global_shape[1]),b=Integer(v.tile),lld=Integer(v.leading_dimension),zero=0;
  descinit_(d.data(),&m,&n,&b,&b,&zero,&zero,&context,&lld,&info);
  Require(info==0,"native GEMM descriptor rejected");return d;
}
}
struct ScalapackNativeGemm::State {
  // Reservation outlives rank_order; all owned metadata stays charged.
  std::optional<sam::local::MemoryReservation> metadata_lease;
  std::vector<S> rank_order;
  std::shared_ptr<sam::local::MemoryLedger> ledger;
  std::array<S,2> grid{};
  S rank=0,slot=0,safety=0;
  MPI_Comm communicator=MPI_COMM_NULL,grid_communicator=MPI_COMM_NULL;
  std::array<MPI_Comm,2> row_column{MPI_COMM_NULL,MPI_COMM_NULL};
  bool row_column_ready=false,row_column_failed=false;
  int system=-1,context=-1;
  ~State(){
    int initialized=0,finalized=0;MPI_Initialized(&initialized);
    if(initialized)MPI_Finalized(&finalized);
    if(!initialized||finalized)return;
    for(auto& group:row_column)if(group!=MPI_COMM_NULL)MPI_Comm_free(&group);
    if(context>=0)Cblacs_gridexit(context);
    if(system>=0)Cfree_blacs_system_handle(system);
    if(grid_communicator!=MPI_COMM_NULL)MPI_Comm_free(&grid_communicator);
    if(communicator!=MPI_COMM_NULL)MPI_Comm_free(&communicator);
  }
};
S ScalapackNativeGemm::MetadataResidentBytes(S ranks){return Add(sizeof(State),Mul(ranks,sizeof(S)));}
ScalapackNativeGemm::ScalapackNativeGemm(std::shared_ptr<State> state) noexcept:state_(std::move(state)){}
const std::array<S,2>& ScalapackNativeGemm::grid()const{Require(bool(state_),"native GEMM session was moved");return state_->grid;}
const std::vector<S>& ScalapackNativeGemm::rank_order()const{Require(bool(state_),"native GEMM session was moved");return state_->rank_order;}
S ScalapackNativeGemm::logical_rank()const{Require(bool(state_),"native GEMM session was moved");return state_->rank;}
S ScalapackNativeGemm::logical_size()const{Require(bool(state_),"native GEMM session was moved");return state_->rank_order.size();}
S ScalapackNativeGemm::safety_reserve_bytes()const{Require(bool(state_),"native GEMM session was moved");return state_->safety;}
const std::shared_ptr<sam::local::MemoryLedger>& ScalapackNativeGemm::ledger()const{Require(bool(state_),"native GEMM session was moved");return state_->ledger;}
int ScalapackNativeGemm::borrowed_context()const{Require(bool(state_),"native GEMM session was moved");return state_->context;}
MPI_Comm ScalapackNativeGemm::borrowed_communicator()const{Require(bool(state_),"native GEMM session was moved");return state_->communicator;}
std::array<MPI_Comm,2> ScalapackNativeGemm::BorrowRowColumnCommunicators()const{
  Require(bool(state_),"native GEMM session was moved");
  auto& s=*state_;
  if(s.row_column_ready)return s.row_column;
  Require(!s.row_column_failed,"native GEMM row/column initialization previously failed");
  s.row_column_failed=true;
  const int row=Integer(s.slot/s.grid[1]),column=Integer(s.slot%s.grid[1]);
  // Setup failures are agreed on the full parent before entering the next
  // split. Partial successful handles remain session-owned for safe teardown.
  Status(s.communicator,MPI_Comm_split(s.communicator,row,column,&s.row_column[0])==MPI_SUCCESS?0:3);
  Status(s.communicator,MPI_Comm_set_errhandler(s.row_column[0],MPI_ERRORS_RETURN)==MPI_SUCCESS?0:3);
  Status(s.communicator,MPI_Comm_split(s.communicator,column,row,&s.row_column[1])==MPI_SUCCESS?0:3);
  Status(s.communicator,MPI_Comm_set_errhandler(s.row_column[1],MPI_ERRORS_RETURN)==MPI_SUCCESS?0:3);
  s.row_column_ready=true;s.row_column_failed=false;return s.row_column;
}
void ScalapackNativeGemm::ValidateCommunicator(MPI_Comm comm)const{
  Require(bool(state_),"native GEMM session was moved");
  Phase(state_->communicator,[&]{
    Require(comm!=MPI_COMM_NULL,"native GEMM compared communicator is null");
    int relation=MPI_UNEQUAL,rank=-1,size=0;Mpi(MPI_Comm_compare(state_->communicator,comm,&relation));
    Mpi(MPI_Comm_rank(comm,&rank));Mpi(MPI_Comm_size(comm,&size));
    Require((relation==MPI_IDENT||relation==MPI_CONGRUENT)&&rank==Integer(state_->rank)&&size==Integer(state_->rank_order.size()),"native GEMM ordered communicator differs");
  });
}
ScalapackLocalMatrixLayout ScalapackNativeGemm::LocalLayout(std::array<S,2> shape,S tile)const{
  Require(bool(state_),"native GEMM session was moved");
  Require(shape[0]&&shape[1]&&tile,"native GEMM layout shape/tile must be positive");
  // The immutable session rank permutation was validated at grid creation.
  const auto& s=*state_;const S pr=s.slot/s.grid[1],pc=s.slot%s.grid[1];
  const auto extent=[&](S n,S p,S c){const auto blocks=n/tile;
    return Add(Mul(blocks/p+(c<blocks%p?1:0),tile),c==blocks%p?n%tile:0);};
  const auto rows=extent(shape[0],s.grid[0],pr),columns=extent(shape[1],s.grid[1],pc),lld=std::max<S>(1,rows);
  return {s.slot,pr,pc,rows,columns,lld,Mul(rows,columns),Mul(lld,columns)};
}
MpiProviderAssemblyHandle<ScalapackNativeGemm> BuildScalapackNativeGemmForAssembly(
    MPI_Comm comm,std::array<S,2> grid,const std::vector<S>& order,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger,S safety){
  Require(comm!=MPI_COMM_NULL,"native GEMM requires actual communicator");
  int rank=0,size=0;Mpi(MPI_Comm_rank(comm,&rank));Mpi(MPI_Comm_size(comm,&size));
  std::shared_ptr<ScalapackNativeGemm::State> state;
  S slot=0;
  Phase(comm,[&]{
    Require(ledger&&safety&&grid[0]&&grid[1]&&Mul(grid[0],grid[1])==static_cast<S>(size),"native GEMM invalid grid or ledger");
    Require(order.size()==static_cast<S>(size),"native GEMM rank map size differs");
    Integer(grid[0]);Integer(grid[1]);
    for(S r=0;r<order.size();++r)Require(std::count(order.begin(),order.end(),r)==1,"native GEMM rank map is not a permutation");
    slot=static_cast<S>(std::find(order.begin(),order.end(),static_cast<S>(rank))-order.begin());
    auto lease=ledger->ReserveResident(ScalapackNativeGemm::MetadataResidentBytes(order.size()));
    state=std::make_shared<ScalapackNativeGemm::State>();
    state->metadata_lease.emplace(std::move(lease));state->rank_order=order;
    Require(Mul(state->rank_order.capacity(),sizeof(S))<=Mul(order.size(),sizeof(S)),"native GEMM rank map capacity exceeds admission");
    state->ledger=ledger;state->grid=grid;state->rank=static_cast<S>(rank);state->slot=slot;state->safety=safety;
  });
  Agree(comm,grid[0]);Agree(comm,grid[1]);Agree(comm,safety);
  bool same_order=false;
  Mpi(detail::AllreduceUint64SequenceAgreement(comm,order.size(),[&](S j){return order[j];},&same_order));
  Require(same_order,"native GEMM collective metadata differs");
  // No fallible C++ allocation follows communicator creation. The state and
  // factory-local shared owner survive every setup agreement before cleanup.
  Mpi(MPI_Comm_dup(comm,&state->communicator));
  Status(comm,MPI_Comm_set_errhandler(state->communicator,MPI_ERRORS_RETURN)==MPI_SUCCESS?0:3);
  Mpi(MPI_Comm_split(state->communicator,0,Integer(slot),&state->grid_communicator));
  Status(comm,MPI_Comm_set_errhandler(state->grid_communicator,MPI_ERRORS_RETURN)==MPI_SUCCESS?0:3);
  state->system=Csys2blacs_handle(state->grid_communicator);
  Status(comm,state->system>=0?0:3);
  state->context=state->system;
  Cblacs_gridinit(&state->context,"R",Integer(grid[0]),Integer(grid[1]));
  int pr=0,pc=0,r=-1,c=-1;Cblacs_gridinfo(state->context,&pr,&pc,&r,&c);
  Status(comm,pr==Integer(grid[0])&&pc==Integer(grid[1])&&r==Integer(slot/grid[1])&&c==Integer(slot%grid[1])?0:3);
  return {ScalapackNativeGemm(state),state};
}
void ScalapackNativeGemm::Multiply(NativeGemmOperation aop,NativeGemmOperation bop,N alpha,
    const NativeGemmMatrixView& a,const NativeGemmMatrixView& b,N beta,const NativeGemmMatrixView& c)const{
  MultiplyRegularPanels(aop,bop,alpha,a,b,beta,c,NativeGemmPanelSequence{});
}
void ScalapackNativeGemm::MultiplyBoundedNoTranspose(const NativeGemmMatrixView& a,
    const NativeGemmMatrixView& b,const NativeGemmMatrixView& c)const{
  Require(bool(state_),"native GEMM session was moved");
  const auto comm=state_->communicator;
  Phase(comm,[&]{
    Require(a.shape[0]&&a.shape[1]&&b.shape[1]&&a.shape[1]==b.shape[0]&&
        c.shape==std::array<S,2>{a.shape[0],b.shape[1]},"bounded GEMM operation shapes differ");
    for(const auto* v:{&a,&b,&c})for(S d=0;d<2;++d)
      Require(v->origin[d]<v->global_shape[d]&&v->shape[d]<=v->global_shape[d]-v->origin[d],
          "bounded GEMM invalid original submatrix bounds");
  });
  for(const auto* v:{&a,&b,&c})for(auto n:v->shape)Agree(comm,n);
  // The limit also bounds replicated PBLAS panels, not only rank-local data.
  // Subdivide K only when necessary; the chi=2048 center path keeps K intact.
  constexpr S elements=(S{256}<<20)/sizeof(N);
  const S dk=std::min<S>(a.shape[1],4096);
  const S dm=std::min(a.shape[0],elements/dk);
  const S dn=std::min(b.shape[1],elements/std::max(dm,dk));
  for(S row=0;row<c.shape[0];row+=dm)for(S inner=0;inner<a.shape[1];inner+=dk){
    auto av=a,bv=b,cv=c;
    const S rows=std::min(dm,c.shape[0]-row),depth=std::min(dk,a.shape[1]-inner);
    av.origin={Add(a.origin[0],row),Add(a.origin[1],inner)};av.shape={rows,depth};
    bv.origin[0]=Add(b.origin[0],inner);bv.shape={depth,dn};
    cv.origin[0]=Add(c.origin[0],row);cv.shape={rows,dn};
    NativeGemmPanelSequence panels;panels.count=(c.shape[1]-1)/dn+1;
    panels.origin_steps[1][1]=panels.origin_steps[2][1]=dn;
    panels.final_shapes[1][1]=panels.final_shapes[2][1]=(c.shape[1]-1)%dn+1;
    MultiplyRegularPanels(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,
        {1,0},av,bv,{inner?1.:0.,0},cv,panels);
  }
}
void ScalapackNativeGemm::MultiplyRegularPanels(NativeGemmOperation aop,NativeGemmOperation bop,N alpha,
    const NativeGemmMatrixView& a,const NativeGemmMatrixView& b,N beta,const NativeGemmMatrixView& c,
    const NativeGemmPanelSequence& sequence,NativeGemmStatistics* stats,const NativeGemmPanelCallbacks* callbacks)const{
  MultiplyRegularPanelsImpl(aop,bop,alpha,a,b,beta,c,sequence,stats,callbacks,false);
}
void ScalapackNativeGemm::MultiplyRegularPanelsImpl(NativeGemmOperation aop,NativeGemmOperation bop,N alpha,
    const NativeGemmMatrixView& a,const NativeGemmMatrixView& b,N beta,const NativeGemmMatrixView& c,
    const NativeGemmPanelSequence& sequence,NativeGemmStatistics* stats,const NativeGemmPanelCallbacks* callbacks,bool inputs_finite)const{
  stats=ResolveNativeGemmStatistics(stats);
  Require(bool(state_),"native GEMM session was moved");
  const auto& s=*state_;const auto comm=s.communicator;
  const bool fused=callbacks&&callbacks->tensor_finite_coverage_;
  std::optional<sam::local::MemoryReservation> reserve;
  std::array<ScalapackLocalMatrixLayout,3> locals{};
  std::array<std::array<int,9>,3> descriptors{};
  char opa='N',opb='N';int m=0,n=0,k=0;
  const std::array<const NativeGemmMatrixView*,3> views{&a,&b,&c};
  std::array<NativeGemmMatrixView,3> last;
  Phase(comm,[&]{
    Elapsed preparation(stats?&stats->preparation_seconds:nullptr);
    Require(!inputs_finite||!callbacks,"checked measurement input cannot use mutable callbacks");
    reserve.emplace(s.ledger->ReserveWorkspace(s.safety));
    Require(sequence.count>0,"native GEMM panel sequence is empty");Integer(sequence.count);
    Require(sequence.axis_count<=64,"native GEMM spectator axis count exceeds bound");
    if(callbacks){Require(callbacks->before_frame&&callbacks->after_frame&&!sequence.axis_count,"native GEMM streaming callbacks are incomplete");
      // Generic callbacks may consume a validated sequence of input subviews
      // while reusing one output. Trusted tensor packing certifies fixed input
      // frames, so its stronger origin/shape restriction remains unchanged.
      for(S v=0;v<3;++v)if(fused||v==2){
        for(auto value:sequence.origin_steps[v])Require(value==0,"native GEMM streaming output/tensor origins must stay fixed");
        for(auto value:sequence.final_shapes[v])Require(value==0,"native GEMM streaming output/tensor shapes must stay fixed");}}
    if(sequence.axis_count){S count=1;auto span=c.shape;
      for(S axis=sequence.axis_count;axis-->0;){const auto extent=sequence.axis_extents[axis];Require(extent>1,"native GEMM spectator extent must exceed one");count=Mul(count,extent);
        const auto& step=sequence.axis_origin_steps[axis][2];
        Require((step[0]>0)!=(step[1]>0),"native GEMM Cartesian output axis is not rectangular");const S d=step[0]?0:1;
        Require(step[d]>=span[d],"native GEMM Cartesian output panels overlap");span[d]=Add(span[d],Mul(extent-1,step[d]));
      }
      Require(count==sequence.count,"native GEMM Cartesian panel count differs");
      for(const auto& shape:sequence.final_shapes)for(auto extent:shape)Require(!extent,"native GEMM Cartesian tail shape is unsupported");
    }
    opa=Operation(aop);opb=Operation(bop);
    Require(Finite(alpha)&&Finite(beta),"native GEMM nonfinite alpha/beta");
    Require(!fused||(beta.real==0&&beta.imag==0),"native GEMM checked tensor callback requires beta zero");
    for(S v=0;v<views.size();++v){
      const auto& x=*views[v];
      Require(x.tile&&x.grid_identity==state_.get(),"native GEMM view tile/grid is invalid");
      Integer(x.tile);
      Require(x.lifetime&&x.lease&&x.lease->BelongsTo(s.ledger),"native GEMM view lacks actual storage lifetime/ledger lease");
      Require(Mul(x.storage_elements,sizeof(N))<=x.lease->bytes(),"native GEMM borrowed storage exceeds reservation");
      for(S d=0;d<2;++d){
        Require(x.global_shape[d]&&x.shape[d]&&x.origin[d]<x.global_shape[d]&&x.shape[d]<=x.global_shape[d]-x.origin[d],"native GEMM invalid submatrix bounds");
        Integer(x.global_shape[d]);Integer(x.shape[d]);Integer(Add(x.origin[d],1));
      }
      auto& l=locals[v];l=LocalLayout(x.global_shape,x.tile);
      Require(x.leading_dimension>=std::max<S>(1,l.local_rows),"native GEMM LLD is too small");Integer(x.leading_dimension);
      const auto required=l.local_elements?Mul(x.leading_dimension,l.local_columns):0;
      Require(x.storage_elements>=required&&(!x.storage_elements||x.data),"native GEMM local storage is too small or null");
      Require(!x.data||reinterpret_cast<std::uintptr_t>(x.data)%alignof(N)==0,"native GEMM local storage alignment differs");
      last[v]=x;
      for(S d=0;d<2;++d){
        const auto step=sequence.origin_steps[v][d];
        if(sequence.axis_count){for(S axis=0;axis<sequence.axis_count;++axis)
          last[v].origin[d]=Add(last[v].origin[d],Mul(sequence.axis_extents[axis]-1,sequence.axis_origin_steps[axis][v][d]));
        }else last[v].origin[d]=Add(x.origin[d],Mul(sequence.count-1,step));
        if(sequence.final_shapes[v][d])last[v].shape[d]=sequence.final_shapes[v][d];
        Require(last[v].shape[d]<=x.shape[d],"native GEMM last panel must not grow");
        Require(last[v].origin[d]<x.global_shape[d]&&last[v].shape[d]<=x.global_shape[d]-last[v].origin[d],"native GEMM last panel exceeds matrix");
        if(!sequence.axis_count&&sequence.count>1){const auto penultimate=Add(x.origin[d],Mul(sequence.count-2,step));
          Require(x.shape[d]<=x.global_shape[d]-penultimate,"native GEMM regular panel exceeds matrix");}
      }
    }
    const auto ashape=Effective(a,opa),bshape=Effective(b,opb);
    Require(ashape[1]==bshape[0]&&c.shape==std::array<S,2>{ashape[0],bshape[1]},"native GEMM operation shapes differ");
    Require(!Overlap(a,c)&&!Overlap(b,c),"native GEMM output aliases borrowed input");
    const auto last_a=Effective(last[0],opa),last_b=Effective(last[1],opb);
    Require(last_a[1]==last_b[0]&&last[2].shape==std::array<S,2>{last_a[0],last_b[1]},"native GEMM final operation shapes differ");
    Require(callbacks||sequence.axis_count||sequence.count==1||sequence.origin_steps[2][0]>=c.shape[0]||sequence.origin_steps[2][1]>=c.shape[1],"native GEMM output panels overlap");
    m=Integer(c.shape[0]);n=Integer(c.shape[1]);k=Integer(ashape[1]);
  },stats);
  // Exact global metadata agreement. Rank-local pointers, LLD and capacity
  // legitimately differ and were checked, not compared across ranks.
  std::array<std::uint64_t,980> metadata{},range{};
  S at=0;
  const auto append=[&](std::uint64_t value){metadata[at++]=value;metadata[at++]=~value;};
  append(static_cast<std::uint64_t>(aop));append(static_cast<std::uint64_t>(bop));
  for(double value:{alpha.real,alpha.imag,beta.real,beta.imag})append(Bits(value));
  for(const auto* view:{&a,&b,&c}){
    for(auto value:view->global_shape)append(value);
    for(auto value:view->origin)append(value);
    for(auto value:view->shape)append(value);
    append(view->tile);
  }
  append(sequence.count);
  append(callbacks!=nullptr);
  append(fused?1:inputs_finite?2:0);
  for(const auto& step:sequence.origin_steps)for(auto value:step)append(value);
  for(const auto& shape:sequence.final_shapes)for(auto value:shape)append(value);
  append(sequence.axis_count);
  for(S axis=0;axis<sequence.axis_count;++axis){append(sequence.axis_extents[axis]);
    for(const auto& step:sequence.axis_origin_steps[axis])for(auto value:step)append(value);}
  // One bounded metadata collective checks all active exact values. Complement
  // reverses unsigned order, so each adjacent pair contains min and ~max.
  {Elapsed protocol(stats?&stats->protocol_seconds:nullptr);
  // Always send the fixed capacity: disagreeing axis_count must not give MPI
  // mismatched collective counts before the metadata disagreement is detected.
  Mpi(MPI_Allreduce(metadata.data(),range.data(),Integer(metadata.size()),MPI_UINT64_T,MPI_MIN,comm));}
  if(stats)++stats->protocol_collectives;
  for(S i=0;i<at;i+=2)Require(range[i]==~range[i+1],"native GEMM collective metadata differs");
  Phase(comm,[&]{Elapsed preparation(stats?&stats->preparation_seconds:nullptr);descriptors={Descriptor(a,s.context),Descriptor(b,s.context),Descriptor(c,s.context)};},stats);
  if(stats){++stats->preparations;++stats->batches;stats->first_m=m;stats->first_n=n;stats->first_k=k;
    stats->grid_rows=s.grid[0];stats->grid_columns=s.grid[1];stats->left_tile=a.tile;stats->right_tile=b.tile;stats->output_tile=c.tile;
    stats->left_operation=opa;stats->right_operation=opb;
    stats->last_m=last[2].shape[0];stats->last_n=last[2].shape[1];stats->last_k=Effective(last[0],opa)[1];}
  const auto panel=[&](S index){std::array<NativeGemmMatrixView,3> result{a,b,c};
    if(sequence.axis_count){for(S axis=sequence.axis_count;axis-->0;){const auto digit=index%sequence.axis_extents[axis];index/=sequence.axis_extents[axis];
      for(S v=0;v<3;++v)for(S d=0;d<2;++d)result[v].origin[d]+=digit*sequence.axis_origin_steps[axis][v][d];}return result;}
    for(S v=0;v<3;++v){if(index+1==sequence.count)result[v]=last[v];
      else for(S d=0;d<2;++d)result[v].origin[d]+=index*sequence.origin_steps[v][d];}
    return result;};
  N adummy{},bdummy{},cdummy{};
  // Fixed-size chunks bound error propagation while amortizing global setup.
  // No per-panel allocation, descriptor construction, or rank-map validation.
  const S chunk=callbacks?1:64;
  // Inputs cannot alias C or be mutated during this synchronous invocation.
  // Repeated identical input views therefore need only one scan, including
  // across chunks. Callback-fed inputs retain their original per-frame checks.
  std::array<bool,2> scanned{};
  std::array<NativeGemmMatrixView,2> scanned_views{a,b};
  for(S begin=0;begin<sequence.count;begin+=chunk){const auto end=begin+std::min(chunk,sequence.count-begin);
    if(callbacks)Phase(comm,[&]{callbacks->before_frame(begin);},stats);
    if(!fused&&!inputs_finite)Phase(comm,[&]{Elapsed finite_time(stats?&stats->finite_seconds:nullptr);
      for(S index=begin;index<end;++index){const auto current=panel(index);
        for(S v=0;v<3;++v)if((v<2&&(alpha.real!=0||alpha.imag!=0))||(v==2&&(beta.real!=0||beta.imag!=0))){
          if(v<2&&!callbacks&&scanned[v]&&current[v].origin==scanned_views[v].origin&&
              current[v].shape==scanned_views[v].shape)continue;
          Require(AddressedFinite(current[v],locals[v],s.grid),"native GEMM nonfinite input");
          if(v<2){scanned[v]=true;scanned_views[v]=current[v];}
        }}
    },stats);
    int finite=1,all=0;
    for(S index=begin;index<end;++index){const auto current=panel(index);
      m=static_cast<int>(current[2].shape[0]);n=static_cast<int>(current[2].shape[1]);k=static_cast<int>(Effective(current[0],opa)[1]);
      const int ia=static_cast<int>(current[0].origin[0]+1),ja=static_cast<int>(current[0].origin[1]+1),ib=static_cast<int>(current[1].origin[0]+1),jb=static_cast<int>(current[1].origin[1]+1),ic=static_cast<int>(current[2].origin[0]+1),jc=static_cast<int>(current[2].origin[1]+1);
      {const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeGemm,false);
      Elapsed library(stats?&stats->library_seconds:nullptr);
      pzgemm_(&opa,&opb,&m,&n,&k,&alpha,a.data?a.data:&adummy,&ia,&ja,descriptors[0].data(),
          b.data?b.data:&bdummy,&ib,&jb,descriptors[1].data(),&beta,c.data?c.data:&cdummy,&ic,&jc,descriptors[2].data());}
      if(stats)++stats->calls;
      if(!fused){Elapsed finite_time(stats?&stats->finite_seconds:nullptr);if(!AddressedFinite(current[2],locals[2],s.grid))finite=0;}
    }
    if(!fused){
      {Elapsed protocol(stats?&stats->protocol_seconds:nullptr);Mpi(MPI_Allreduce(&finite,&all,1,MPI_INT,MPI_MIN,comm));}
      if(stats){++stats->protocol_collectives;++stats->finite_collectives;}
      if(!all)throw sam::local::NumericalFailure("native PZGEMM returned nonfinite output; caller output is unusable");
    }
    if(callbacks)Phase(comm,[&]{callbacks->after_frame(begin);},stats);
  }
}
}  // namespace sam::platform
