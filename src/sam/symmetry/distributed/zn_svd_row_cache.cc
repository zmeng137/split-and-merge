#include "symmetry/distributed/zn_svd_row_cache.h"
#include "runtime/local_threaded_scan.h"
#include "symmetry/distributed/zn_svd_row_cache_layout.h"
#include "symmetry/distributed/zn_svd_orientation.h"
#include "runtime/mpi_uint64_sequence_agreement.h"
#include "core/local_errors.h"
#include <algorithm>
#include <climits>
#include <cstring>
#include <limits>
#include <optional>
#include <vector>

extern "C" void zgemm_(const char*,const char*,const int*,const int*,const int*,
    const sam::platform::ScalapackComplex128*,const sam::platform::ScalapackComplex128*,const int*,
    const sam::platform::ScalapackComplex128*,const int*,const sam::platform::ScalapackComplex128*,
    sam::platform::ScalapackComplex128*,const int*);

namespace sam::platform {
namespace {
using S=std::size_t;using N=ScalapackComplex128;using Stats=ZnSvdRowCacheStatistics;
void Require(bool valid,const char* why){if(!valid)throw local::LocalInputError(why);}
void Mpi(int code){if(code!=MPI_SUCCESS)throw local::InternalFault("SVD row cache MPI failure");}
S Mul(S a,S b){return local::CheckedMultiply({a,b});}
S Add(S a,S b){return local::CheckedAdd({a,b});}
int Int(S n){Require(n<=S(INT_MAX),"SVD row cache LP64 extent overflow");return static_cast<int>(n);}
struct Timer {
  double* destination;double start;
  explicit Timer(double* dst):destination(dst),start(dst?MPI_Wtime():0){}
  ~Timer(){if(destination)*destination+=MPI_Wtime()-start;}
};
int Maximum(MPI_Comm comm,int value,Stats* stats){
  Timer timer(stats?&stats->agreement_seconds:nullptr);int all=0;
  Mpi(MPI_Allreduce(&value,&all,1,MPI_INT,MPI_MAX,comm));return all;
}
template<class F>void Phase(MPI_Comm comm,Stats* stats,F action){
  int bad=0;
  try{action();}catch(const std::bad_alloc&){bad=1;}catch(const local::ResourceLimit&){bad=1;}
  catch(const local::LocalInputError&){bad=2;}catch(const local::NumericalFailure&){bad=3;}catch(...){bad=4;}
  const int any=Maximum(comm,bad,stats);
  if(any==1)throw local::ResourceLimit("SVD row cache member allocation rejected");
  if(any==2)throw local::LocalInputError("SVD row cache member input rejected");
  if(any==3)throw local::NumericalFailure("SVD row cache member has nonfinite values");
  if(any)throw local::InternalFault("SVD row cache member setup failed");
}
template<std::size_t Count>void Agree(MPI_Comm comm,const std::array<std::uint64_t,Count>& fields,Stats* stats){
  Timer timer(stats?&stats->agreement_seconds:nullptr);bool same=false;
  Mpi(detail::AllreduceUint64SequenceAgreement(comm,fields.size(),[&](S i){return fields[i];},&same));
  Require(same,"SVD row cache metadata differs across ranks");
}
ScalapackLocalMatrixLayout Validate(const ScalapackNativeGemm& s,const NativeGemmMatrixView& a){
  Require(a.shape[0]&&a.shape[1]&&a.tile&&a.shape==a.global_shape&&a.origin==std::array<S,2>{0,0},"SVD row cache requires full origin-zero matrices");
  Int(a.shape[0]);Int(a.shape[1]);Int(a.tile);Int(a.leading_dimension);
  Require(a.grid_identity==s.grid_identity()&&a.lifetime&&a.lease&&a.lease->BelongsTo(s.ledger()),"SVD row cache matrix session/lease differs");
  const auto l=s.LocalLayout(a.shape,a.tile);
  Require(a.leading_dimension>=l.leading_dimension&&a.storage_elements>=Mul(a.leading_dimension,l.local_columns),"SVD row cache local allocation too small");
  Require(a.lease->bytes()>=Mul(a.storage_elements,sizeof(N))&&(!a.storage_elements||a.data),"SVD row cache storage exceeds lease");
  Require(!a.data||reinterpret_cast<std::uintptr_t>(a.data)%alignof(N)==0,"SVD row cache misaligned matrix");
  return l;
}
bool Overlap(const NativeGemmMatrixView& a,const NativeGemmMatrixView& b){
  if(!a.storage_elements||!b.storage_elements)return false;
  const auto x=reinterpret_cast<std::uintptr_t>(a.data),y=reinterpret_cast<std::uintptr_t>(b.data);
  const S ax=Mul(a.storage_elements,sizeof(N)),by=Mul(b.storage_elements,sizeof(N));
  Require(x<=std::numeric_limits<std::uintptr_t>::max()-ax&&y<=std::numeric_limits<std::uintptr_t>::max()-by,"SVD row cache address overflow");
  return x<y+by&&y<x+ax;
}
void Finite(const NativeGemmMatrixView& a,const ScalapackLocalMatrixLayout& l){
  if(!detail::LocalComplexAllFinite(a.data,l.local_rows,l.local_columns,a.leading_dimension))
    throw local::NumericalFailure("nonfinite SVD row cache matrix");
}
} // namespace
struct ZnSvdRowPanelCache::Impl {
  const ScalapackNativeGemm& session;
  NativeGemmMatrixView a;
  S maximum_columns,workspace_limit,mandatory_resident_bytes,mandatory_workspace_bytes;
  Stats* stats;
  bool ready=false;
  ScalapackLocalMatrixLayout al{};
  std::array<MPI_Comm,2> communicators{MPI_COMM_NULL,MPI_COMM_NULL};
  MPI_Datatype complex_type=MPI_DATATYPE_NULL;
  // Reservation precedes every cache allocation and outlives it.
  std::optional<local::MemoryReservation> reservation;
  std::vector<S> b_rows;
  detail::RowCacheGatherPlan a_plan,b_plan;
  detail::RowCachePackingPlan packing_plan;
  std::unique_ptr<N[]> cached_a,raw_b,packed_b;
  S cached_elements=0,b_elements=0;
  Impl(const ScalapackNativeGemm& s,const NativeGemmMatrixView& matrix,S columns,S limit,Stats* sink,S mandatory,S mandatory_work)
      :session(s),a(matrix),maximum_columns(columns),workspace_limit(limit),mandatory_resident_bytes(mandatory),
       mandatory_workspace_bytes(mandatory_work),stats(sink){}
  ~Impl(){if(complex_type!=MPI_DATATYPE_NULL)(void)MPI_Type_free(&complex_type);}
  bool Initialize(){
    const auto comm=session.borrowed_communicator();const auto grid=session.grid();const S k=a.shape[1];
    const std::array<std::uint64_t,10> fields{a.shape[0],a.shape[1],a.global_shape[0],a.global_shape[1],a.origin[0],a.origin[1],a.tile,maximum_columns,workspace_limit,1};
    Agree(comm,fields,stats);
    Phase(comm,stats,[&]{al=Validate(session,a);Require(maximum_columns>0,"SVD row cache maximum width is zero");Int(maximum_columns);});
    int unavailable=0;
    try{
      const auto bl=session.LocalLayout({k,maximum_columns},a.tile);
      cached_elements=Mul(al.local_rows,k);b_elements=Mul(k,bl.local_columns);
      // Counts/displacements are complex elements, not signed byte counts.
      if(cached_elements>S(INT_MAX)||b_elements>S(INT_MAX))unavailable=1;
      const S run_capacity=k/a.tile+(k%a.tile!=0);
      static_assert(sizeof(Impl)<=detail::kZnRowCacheObjectBytes);
      const S bytes=detail::ZnRowCacheBytes(a.shape[0],k,maximum_columns,a.tile,grid,
          al.process_row*grid[1]+al.process_column,session.safety_reserve_bytes());
      if(bytes>workspace_limit)unavailable=1;
      const auto room=session.ledger()->available_headroom();
      const S total=room.available_total_bytes.value_or(std::numeric_limits<S>::max());
      const S mandatory=Add(mandatory_resident_bytes,mandatory_workspace_bytes);
      if(mandatory_resident_bytes>room.available_resident_bytes||mandatory>total||
          bytes>total-std::min(total,mandatory)||mandatory_workspace_bytes>room.available_workspace_bytes||
          bytes>room.available_workspace_bytes-std::min(room.available_workspace_bytes,mandatory_workspace_bytes))unavailable=1;
      if(!unavailable){
        reservation.emplace(session.ledger()->ReserveWorkspace(bytes));
        std::vector<S> a_columns(grid[1]);b_rows.resize(grid[0]);
        for(S c=0;c<grid[1];++c)a_columns[c]=detail::RowCacheLocalCount(k,a.tile,c,grid[1]);
        for(S r=0;r<grid[0];++r)b_rows[r]=detail::RowCacheLocalCount(k,a.tile,r,grid[0]);
        a_plan=detail::BuildRowCacheGatherPlan(a_columns,al.local_rows);
        b_plan=detail::BuildRowCacheGatherPlan(b_rows,bl.local_columns);
        packing_plan=detail::BuildRowCachePackingPlan(k,a.tile,grid);
        if(packing_plan.runs.capacity()>run_capacity)throw local::ResourceLimit("SVD row cache packing plan exceeds reservation");
        if(cached_elements)cached_a.reset(new N[cached_elements]);
        if(b_elements){raw_b.reset(new N[b_elements]);packed_b.reset(new N[b_elements]);}
        if(stats){stats->workspace_bytes=bytes;stats->a_cached_elements=cached_elements;stats->maximum_b_elements=b_elements;}
      }
    }catch(const std::bad_alloc&){unavailable=1;}catch(const local::ResourceLimit&){unavailable=1;}
    catch(const std::overflow_error&){unavailable=1;}
    if(Maximum(comm,unavailable,stats)){if(stats){stats->memory_fallback=true;stats->active=false;stats->workspace_bytes=0;stats->a_cached_elements=0;stats->maximum_b_elements=0;}return false;}
    // All admission succeeds before the first cache payload collective.
    communicators=session.BorrowRowColumnCommunicators();
    Phase(comm,stats,[&]{
      int row_rank=-1,column_rank=-1;Mpi(MPI_Comm_rank(communicators[0],&row_rank));Mpi(MPI_Comm_rank(communicators[1],&column_rank));
      Require(S(row_rank)==al.process_column&&S(column_rank)==al.process_row,"SVD row cache communicator coordinate order differs");
      Mpi(MPI_Type_contiguous(2,MPI_DOUBLE,&complex_type));Mpi(MPI_Type_commit(&complex_type));
      {Timer timer(stats?&stats->finite_seconds:nullptr);Finite(a,al);}
      {Timer timer(stats?&stats->packing_seconds:nullptr);
        const S offset=S(a_plan.displacements[al.process_column]);
        for(S j=0;j<al.local_columns;++j)if(al.local_rows)
          std::memcpy(cached_a.get()+offset+j*al.local_rows,a.data+j*a.leading_dimension,Mul(al.local_rows,sizeof(N)));
      }
    });
    Phase(comm,stats,[&]{Timer timer(stats?&stats->a_collective_seconds:nullptr);N dummy{};
      Mpi(MPI_Allgatherv(MPI_IN_PLACE,0,complex_type,cached_a?cached_a.get():&dummy,a_plan.counts.data(),a_plan.displacements.data(),complex_type,communicators[0]));
    });
    ready=true;if(stats)stats->active=true;return true;
  }
  void AgreeMultiply(const NativeGemmMatrixView& b,const NativeGemmMatrixView& c,bool adjoint)const{
    const std::array<std::uint64_t,15> fields{b.shape[0],b.shape[1],b.global_shape[0],b.global_shape[1],b.origin[0],b.origin[1],b.tile,
        c.shape[0],c.shape[1],c.global_shape[0],c.global_shape[1],c.origin[0],c.origin[1],c.tile,adjoint};
    Agree(session.borrowed_communicator(),fields,stats);
  }
  void ValidateMultiply(const NativeGemmMatrixView& b,const NativeGemmMatrixView& c,bool adjoint,
      ScalapackLocalMatrixLayout& bl,ScalapackLocalMatrixLayout& cl)const{
    bl=Validate(session,b);cl=Validate(session,c);
    const S input_rows=adjoint?a.shape[0]:a.shape[1];
    const S output_rows=adjoint?a.shape[1]:a.shape[0];
    Require(b.shape[0]==input_rows&&c.shape==std::array<S,2>{output_rows,b.shape[1]}&&
        b.shape[1]<=maximum_columns&&b.tile==a.tile&&c.tile==a.tile,
        "SVD row cache GEMM shape/tile exceeds frozen contract");
    Require(!Overlap(a,b)&&!Overlap(a,c)&&!Overlap(b,c),"SVD row cache matrices overlap");
    Require((adjoint?bl.local_rows:cl.local_rows)==al.local_rows&&cl.local_columns==bl.local_columns,
        "SVD row cache local geometry differs");
  }
  void SetBPlan(S columns){
    S total=0;
    for(S r=0;r<b_rows.size();++r){
      const S count=Mul(b_rows[r],columns);
      b_plan.displacements[r]=Int(total);b_plan.counts[r]=Int(count);total=Add(total,count);
    }
    Require(total<=b_elements&&total<=S(INT_MAX),"SVD row cache B payload exceeds admitted buffer");
    b_plan.total=total;
  }
  bool Multiply(const NativeGemmMatrixView& b,const NativeGemmMatrixView& c){
    const auto comm=session.borrowed_communicator();
    AgreeMultiply(b,c,false);
    ScalapackLocalMatrixLayout bl{},cl{};
    Phase(comm,stats,[&]{
      ValidateMultiply(b,c,false,bl,cl);
      SetBPlan(bl.local_columns);
      {Timer timer(stats?&stats->finite_seconds:nullptr);Finite(b,bl);}
      {Timer timer(stats?&stats->packing_seconds:nullptr);const S offset=S(b_plan.displacements[bl.process_row]);
        for(S j=0;j<bl.local_columns;++j)if(bl.local_rows)
          std::memcpy(raw_b.get()+offset+j*bl.local_rows,b.data+j*b.leading_dimension,Mul(bl.local_rows,sizeof(N)));
      }
    });
    Phase(comm,stats,[&]{Timer timer(stats?&stats->b_collective_seconds:nullptr);N dummy{};
      Mpi(MPI_Allgatherv(MPI_IN_PLACE,0,complex_type,raw_b?raw_b.get():&dummy,b_plan.counts.data(),b_plan.displacements.data(),complex_type,communicators[1]));
    });
    Phase(comm,stats,[&]{
      {Timer timer(stats?&stats->packing_seconds:nullptr);
        detail::PackRowCacheForward(raw_b.get(),packed_b.get(),packing_plan,b_rows,b_plan,bl.local_columns);
      }
      {Timer timer(stats?&stats->blas_seconds:nullptr);
        const int m=Int(al.local_rows),n=Int(bl.local_columns),k=Int(a.shape[1]),lda=std::max(1,m),ldb=std::max(1,k),ldc=Int(c.leading_dimension);
        const char normal='N';const N one{1,0},zero{0,0};
        if(m&&n)zgemm_(&normal,&normal,&m,&n,&k,&one,cached_a.get(),&lda,packed_b.get(),&ldb,&zero,c.data,&ldc);
      }
      {Timer timer(stats?&stats->finite_seconds:nullptr);Finite(c,cl);}
    });
    if(stats)++stats->calls;
    return true;
  }
  bool MultiplyAdjoint(const NativeGemmMatrixView& b,const NativeGemmMatrixView& c){
    const auto comm=session.borrowed_communicator();
    AgreeMultiply(b,c,true);
    ScalapackLocalMatrixLayout bl{},cl{};
    bool count_fits=false;
    Phase(comm,stats,[&]{
      ValidateMultiply(b,c,true,bl,cl);
      {Timer timer(stats?&stats->finite_seconds:nullptr);Finite(b,bl);}
      count_fits=detail::RowCacheAdjointCountFits(a.shape[1],b.shape[1],a.tile,session.grid()[1]);
      if(!count_fits||!bl.local_columns)return;
      SetBPlan(bl.local_columns);
      Require(cl.local_rows==b_rows[cl.process_row],"SVD row cache adjoint output row count differs");
      {
        Timer timer(stats?&stats->adjoint_blas_seconds:nullptr);
        const int m=Int(a.shape[1]),n=Int(bl.local_columns),k=Int(al.local_rows);
        const int lda=std::max(1,k),ldb=Int(b.leading_dimension);
        const char adjoint='C',normal='N';
        const N one{1,0},zero{0,0};
        if(k)zgemm_(&adjoint,&normal,&m,&n,&k,&one,cached_a.get(),&lda,b.data,&ldb,&zero,raw_b.get(),&m);
        else std::fill_n(raw_b.get(),b_plan.total,zero);
      }
      {
        Timer timer(stats?&stats->adjoint_packing_seconds:nullptr);
        detail::PackRowCacheAdjoint(raw_b.get(),packed_b.get(),packing_plan,b_rows,b_plan,bl.local_columns);
        // MPI_SUM on MPI_DOUBLE sums the two components independently.
        // The grid-wide bound covers the sum of all doubled segment counts.
        // SetBPlan resets the scratch counts before the next product.
        for(int& count:b_plan.counts)count*=2;
      }
    });
    if(!count_fits){
      if(stats)++stats->adjoint_count_fallbacks;
      return false;
    }
    Phase(comm,stats,[&]{
      // All ranks of a process column have the same width.
      if(!bl.local_columns)return;
      static_assert(offsetof(N,imag)==sizeof(double));
      // The reduction already produces dense local columns. A compact output
      // can receive them directly; padded output retains the copy below.
      const bool direct=c.leading_dimension==cl.local_rows;
      {
        Timer timer(stats?&stats->adjoint_reduce_seconds:nullptr);
        Mpi(MPI_Reduce_scatter(packed_b.get(),direct?c.data:raw_b.get(),b_plan.counts.data(),MPI_DOUBLE,MPI_SUM,communicators[1]));
      }
      if(stats){
        stats->adjoint_reduce_send_bytes+=b_plan.total*sizeof(N);
        stats->adjoint_reduce_recv_bytes+=cl.local_elements*sizeof(N);
      }
      if(!direct){
        Timer timer(stats?&stats->adjoint_packing_seconds:nullptr);
        for(S j=0;j<cl.local_columns;++j)if(cl.local_rows)
          std::memcpy(c.data+j*c.leading_dimension,raw_b.get()+j*cl.local_rows,Mul(cl.local_rows,sizeof(N)));
      }
      {Timer timer(stats?&stats->finite_seconds:nullptr);Finite(c,cl);}
    });
    if(stats)++stats->adjoint_calls;
    return true;
  }
};
ZnSvdRowPanelCache::ZnSvdRowPanelCache(const ScalapackNativeGemm& s,const NativeGemmMatrixView& a,
    S columns,S workspace,bool enabled,Stats* stats,S mandatory,S mandatory_work){
  if(!enabled)return;
  const double started=stats?MPI_Wtime():0;if(stats)stats->attempted=true;
  int failed=0;try{state_=std::make_unique<Impl>(s,a,columns,workspace,stats,mandatory,mandatory_work);}catch(const std::bad_alloc&){failed=1;}
  if(Maximum(s.borrowed_communicator(),failed,stats)){state_.reset();if(stats){stats->memory_fallback=true;stats->setup_seconds+=MPI_Wtime()-started;}return;}
  if(!state_->Initialize())state_.reset();
  if(stats)stats->setup_seconds+=MPI_Wtime()-started;
}
ZnSvdRowPanelCache::~ZnSvdRowPanelCache()=default;
bool ZnSvdRowPanelCache::active()const noexcept{return state_&&state_->ready;}
bool ZnSvdRowPanelCache::Multiply(const NativeGemmMatrixView& b,const NativeGemmMatrixView& c){return state_?state_->Multiply(b,c):false;}
bool ZnSvdRowPanelCache::MultiplyAdjoint(const NativeGemmMatrixView& b,const NativeGemmMatrixView& c){
  return state_?state_->MultiplyAdjoint(b,c):false;
}
} // namespace sam::platform
