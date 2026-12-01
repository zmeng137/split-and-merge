#include "platform/scalapack_native_factorization.h"
#include "platform/bounded_transpose.h"
#include "benchmark/factor_stage_profile.h"
#include "platform/scalapack_lp64_abi.h"
#include "platform/scalapack_svd_route.h"
#include "platform/mpi_uint64_range.h"
#include "local/local_errors.h"
#include "local/zn_projected_core_limits.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <new>
#include <numeric>
#include <optional>
#include <cstdlib>
#include <cstring>

// QL/RQ entry points use the same LP64 ABI as the existing QR/LQ entries.
extern "C" {
void zgesdd_(const char*,const int*,const int*,sam::platform::ScalapackComplex128*,const int*,double*,sam::platform::ScalapackComplex128*,const int*,sam::platform::ScalapackComplex128*,const int*,sam::platform::ScalapackComplex128*,const int*,double*,int*,int*);
void pzgerqf_(const int*,const int*,sam::platform::ScalapackComplex128*,
    const int*,const int*,const int*,sam::platform::ScalapackComplex128*,
    sam::platform::ScalapackComplex128*,const int*,int*);
void pzungrq_(const int*,const int*,const int*,sam::platform::ScalapackComplex128*,
    const int*,const int*,const int*,const sam::platform::ScalapackComplex128*,
    sam::platform::ScalapackComplex128*,const int*,int*);
void pzgeqlf_(const int*,const int*,sam::platform::ScalapackComplex128*,
    const int*,const int*,const int*,sam::platform::ScalapackComplex128*,
    sam::platform::ScalapackComplex128*,const int*,int*);
void pzungql_(const int*,const int*,const int*,sam::platform::ScalapackComplex128*,
    const int*,const int*,const int*,const sam::platform::ScalapackComplex128*,
    sam::platform::ScalapackComplex128*,const int*,int*);
}
namespace sam::platform {
namespace {
using S=std::size_t;using N=ScalapackComplex128;
void Require(bool good,const char* why){if(!good)throw sam::local::LocalInputError(why);}
void Mpi(int status){if(status!=MPI_SUCCESS)throw sam::local::InternalFault("native factorization MPI failed");}
S Mul(S a,S b){return sam::local::CheckedMultiply({a,b});}
S Add(S a,S b){return sam::local::CheckedAdd({a,b});}
int Integer(S n){Require(n<=static_cast<S>(std::numeric_limits<int>::max()),"native factorization exceeds LP64");return static_cast<int>(n);}
void ReportMemberFailure(MPI_Comm comm,int category,const char* reason) noexcept {
  // Error path only: preserve the local cause before collective classification.
  // No extra collective or dynamic allocation, including allocation failures.
  int member=-1,world=-1;
  (void)MPI_Comm_rank(comm,&member);(void)MPI_Comm_rank(MPI_COMM_WORLD,&world);
  std::fprintf(stderr,"[sam.native_factorization] world_rank=%d member_rank=%d category=%d reason=%.400s\n",
      world,member,category,reason);
  std::fflush(stderr);
}
template<class Fn> void Phase(MPI_Comm comm,Fn action){
  int status=0,global=0;
  try{action();}catch(const std::bad_alloc& e){status=1;ReportMemberFailure(comm,status,e.what());}
  catch(const sam::local::ResourceLimit& e){status=1;ReportMemberFailure(comm,status,e.what());}
  catch(const sam::local::LocalInputError& e){status=2;ReportMemberFailure(comm,status,e.what());}
  catch(const sam::local::NumericalFailure& e){status=3;ReportMemberFailure(comm,status,e.what());}
  catch(const std::exception& e){status=4;ReportMemberFailure(comm,status,e.what());}
  catch(...){status=4;ReportMemberFailure(comm,status,"unknown exception");}
  Mpi(MPI_Allreduce(&status,&global,1,MPI_INT,MPI_MAX,comm));
  if(global==1)throw sam::local::ResourceLimit("native factorization memory admission failed on a member");
  if(global==2)throw sam::local::LocalInputError("native factorization preflight rejected on a member");
  if(global==3)throw sam::local::NumericalFailure("native factorization failed or returned nonfinite values; consumed input unusable");
  if(global)throw sam::local::InternalFault("native factorization setup failed on a member");
}
void Agree(MPI_Comm comm,S value){std::uint64_t lo=0,hi=0;Mpi(AllreduceUint64Range(comm,value,&lo,&hi));Require(lo==hi,"native factorization metadata differs");}
void Info(MPI_Comm comm,int info){Phase(comm,[&]{if(info!=0)throw sam::local::NumericalFailure("native factorization PZ routine failed");});}
bool Finite(N z){return std::isfinite(z.real)&&std::isfinite(z.imag);}
void FiniteView(const ScalapackNativeGemm& s,const NativeGemmMatrixView& v){
  const auto l=s.LocalLayout(v.global_shape,v.tile);
  for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i){
    const S gi=(i/v.tile*s.grid()[0]+l.process_row)*v.tile+i%v.tile;
    const S gj=(j/v.tile*s.grid()[1]+l.process_column)*v.tile+j%v.tile;
    if(gi<v.shape[0]&&gj<v.shape[1]&&!Finite(v.data[j*v.leading_dimension+i]))throw sam::local::NumericalFailure("native factorization nonfinite values");
  }
}
void ValidateStructure(const ScalapackNativeGemm& s,const NativeGemmMatrixView& v){
  Require(v.tile&&v.grid_identity==s.grid_identity(),"native factorization incompatible grid/tile");Integer(v.tile);
  Require(v.lifetime&&v.lease&&v.lease->BelongsTo(s.ledger()),"native factorization missing storage lifetime or ledger lease");
  Require(Mul(v.storage_elements,sizeof(N))<=v.lease->bytes(),"native factorization storage exceeds lease");
  for(S d=0;d<2;++d){Require(v.origin[d]==0&&v.shape[d]&&v.shape[d]<=v.global_shape[d],"native factorization illegal shape or origin");Integer(v.global_shape[d]);Integer(v.shape[d]);}
  const auto l=s.LocalLayout(v.global_shape,v.tile);
  Require(v.leading_dimension>=l.leading_dimension,"native factorization LLD too small");Integer(v.leading_dimension);
  const auto count=l.local_elements?Mul(v.leading_dimension,l.local_columns):0;
  Require(v.storage_elements>=count&&(!v.storage_elements||v.data),"native factorization storage missing");
  Require(!v.data||reinterpret_cast<std::uintptr_t>(v.data)%alignof(N)==0,"native factorization misaligned storage");
}
void Validate(const ScalapackNativeGemm& s,const NativeGemmMatrixView& v){ValidateStructure(s,v);FiniteView(s,v);}
std::array<int,9> Descriptor(const ScalapackNativeGemm& s,const NativeGemmMatrixView& v){
  std::array<int,9> d{};int info=0;const int m=Integer(v.global_shape[0]),n=Integer(v.global_shape[1]),b=Integer(v.tile),lld=Integer(v.leading_dimension),zero=0,context=s.borrowed_context();
  descinit_(d.data(),&m,&n,&b,&b,&zero,&zero,&context,&lld,&info);Require(info==0,"native factorization descriptor rejected");return d;
}
void Metadata(MPI_Comm comm,const NativeGemmMatrixView& v,S operation,S vectors,
    S workspace=0,std::array<S,2> prefix={0,0},const NativeCoreSvdLayout* core=nullptr,
    NativeWideSvdRoute wide_route=NativeWideSvdRoute::kNativeLq){
  // The same fixed count precedes every operation-dependent branch, including
  // absent core layouts and different rank-map lengths. Complement/min gives
  // an exact range for each field; the rank map retains its existing digest.
  std::array<std::uint64_t,18> fields{operation,vectors,v.global_shape[0],v.global_shape[1],
      v.shape[0],v.shape[1],v.tile,workspace,prefix[0],prefix[1],core?1ULL:0ULL};
  if(core){
    std::uint64_t hash=1469598103934665603ULL;
    for(const auto rank:core->parent_ranks){hash^=rank;hash*=1099511628211ULL;}
    fields[11]=core->ranks;fields[12]=core->grid[0];fields[13]=core->grid[1];
    fields[14]=core->tile;fields[15]=core->parent_ranks.size();fields[16]=hash;
  }
  fields[17]=static_cast<S>(wide_route);
  std::array<std::uint64_t,36> local{},reduced{};
  for(S i=0;i<fields.size();++i){local[2*i]=fields[i];local[2*i+1]=~fields[i];}
  Mpi(MPI_Allreduce(local.data(),reduced.data(),static_cast<int>(local.size()),MPI_UINT64_T,MPI_MIN,comm));
  for(S i=0;i<fields.size();++i)Require(reduced[2*i]==~reduced[2*i+1],"native factorization metadata differs");
}
struct Storage {
  std::shared_ptr<const sam::local::MemoryReservation> lease;
  std::unique_ptr<N[]> values;
};
NativeGemmMatrixView Allocate(const ScalapackNativeGemm& s,std::array<S,2> shape,S tile){
  const auto l=s.LocalLayout(shape,tile);const S count=std::max<S>(1,l.storage_elements);
  auto lease=std::make_shared<sam::local::MemoryReservation>(s.ledger()->ReserveResident(Mul(count,sizeof(N))));
  auto storage=std::make_shared<Storage>();storage->lease=lease;storage->values=std::make_unique<N[]>(count);
  return {storage->values.get(),count,l.leading_dimension,shape,{0,0},shape,tile,storage,lease,s.grid_identity()};
}
NativeGemmMatrixView Adjoint(const ScalapackNativeGemm& source,const ScalapackNativeGemm& destination,
    const NativeGemmMatrixView& a,S workspace_limit){
  const auto comm=source.borrowed_communicator();NativeGemmMatrixView b;
  source.ValidateCommunicator(destination.borrowed_communicator());
  const auto grid=source.grid();
  bool mirrored=destination.grid()==std::array<S,2>{grid[1],grid[0]};
  if(mirrored)for(S row=0;row<grid[0];++row)for(S col=0;col<grid[1];++col)
    mirrored=mirrored&&source.rank_order()[row*grid[1]+col]==destination.rank_order()[col*grid[0]+row];
  Agree(comm,mirrored?1:0);
  std::optional<sam::local::MemoryReservation> guard,safety;
  std::array<int,9> da{},db{};
  Phase(comm,[&]{
    ValidateStructure(source,a);
    Require(source.ledger()==destination.ledger(),"native adjoint ledger differs");
    Require(workspace_limit,"native adjoint requires a positive workspace guard");
    // Mirrored adjoints use only owner-local copies and ledger-charged
    // matrices. Only PZTRANU panels require a finite transfer-workspace cap.
    Require(mirrored||workspace_limit!=std::numeric_limits<S>::max(),
        "native non-mirrored adjoint requires a finite frozen workspace guard");
    safety.emplace(source.ledger()->ReserveWorkspace(source.safety_reserve_bytes()));
    if(!mirrored){
      Require(source.grid_identity()==destination.grid_identity(),"native adjoint requires a mirrored or identical grid");
      const auto plan=bounded_transpose::Plan(a.shape[1],a.shape[0],a.tile,workspace_limit);
      guard.emplace(source.ledger()->ReserveWorkspace(plan.maximum_bytes));
    }
    b=Allocate(destination,{a.shape[1],a.shape[0]},a.tile);
    if(!mirrored){da=Descriptor(source,a);db=Descriptor(destination,b);}
  });
  if(mirrored){
    // Transposing both the grid and its rank map preserves every element's
    // owner. Copy directly to the next descriptor, without MPI matrix traffic
    // or the provider's signed-int byte-count/buffer multiplication.
    Phase(comm,[&]{
      const auto from=source.LocalLayout(a.shape,a.tile),to=destination.LocalLayout(b.shape,b.tile);
      Require(from.local_rows==to.local_columns&&from.local_columns==to.local_rows,
          "native mirrored adjoint local shape differs");
      constexpr S block=32;
      const S strips=from.local_columns/block+(from.local_columns%block!=0);
      int finite=1;
#pragma omp parallel for reduction(&:finite)
      for(S strip=0;strip<strips;++strip){
        const S j0=strip*block,jend=j0+std::min(block,from.local_columns-j0);
        for(S i0=0;i0<from.local_rows;i0+=block){
          const S iend=i0+std::min(block,from.local_rows-i0);
          for(S j=j0;j<jend;++j)for(S i=i0;i<iend;++i){
            const auto z=a.data[j*a.leading_dimension+i];
            b.data[i*b.leading_dimension+j]={z.real,-z.imag};finite&=Finite(z)?1:0;
          }
        }
      }
      if(!finite)throw sam::local::NumericalFailure("native adjoint returned nonfinite values");
    });
  }else{
    // Same-grid callers retain the independently validated bounded provider
    // route. No PZTRANU panel can overflow its LP64 internal byte count.
    const N alpha{1,0},beta{0,0};
    bounded_transpose::Dispatch(b.shape[0],b.shape[1],a.tile,workspace_limit,
      [&](int m,int n,int ia,int ja,int ib,int jb){
        pztranu_(&m,&n,&alpha,a.data,&ia,&ja,da.data(),&beta,b.data,&ib,&jb,db.data());
      });
    Phase(comm,[&]{const auto local=destination.LocalLayout(b.global_shape,b.tile);
      for(S j=0;j<local.local_columns;++j)for(S i=0;i<local.local_rows;++i){auto& z=b.data[j*b.leading_dimension+i];z.imag=-z.imag;
        if(!Finite(z))throw sam::local::NumericalFailure("native adjoint returned nonfinite values");}
    });
  }
  return b;
}
template<class T> struct Workspace {
  std::optional<sam::local::MemoryReservation> lease;
  std::unique_ptr<T[]> values;
  void Allocate(const ScalapackNativeGemm& s,S n){
    Require(!values,"native workspace double allocation");n=std::max<S>(1,n);
    lease.emplace(s.ledger()->ReserveWorkspace(Mul(n,sizeof(T))));values=std::make_unique<T[]>(n);
  }
  void Release(){values.reset();lease.reset();}
};
S WorkSize(double n){Require(std::isfinite(n)&&n>=1&&n<=std::numeric_limits<int>::max()&&std::floor(n)==n,"native factorization invalid workspace query");return static_cast<S>(n);}
S SvdQueryRealCount(S extent){return Add(1,Mul(4,extent));}
S DistributedSvdWorkspaceBytes(S extent,S work,S real_work){
  return Add(Mul(work,sizeof(N)),Mul(Add(SvdQueryRealCount(extent),real_work),sizeof(double)));
}
void RequireSvdWorkspace(S bytes,S limit,int m,int n,std::array<S,2> grid,S tile,const char* stage) {
  if(bytes<=limit)return;
  char reason[320]{};
  std::snprintf(reason,sizeof(reason),"native SVD %s workspace exceeds frozen limit: shape=%dx%d grid=%zux%zu tile=%zu required_bytes=%zu limit_bytes=%zu",
      stage,m,n,grid[0],grid[1],tile,bytes,limit);
  throw sam::local::LocalInputError(reason);
}
// Only this translation unit can select the structural-only instantiation.
// Its call sites immediately consume unchanged, producer-checked factors;
// no persistent flag or public unchecked entry can outlive those boundaries.
template<void (*CheckInput)(const ScalapackNativeGemm&,const NativeGemmMatrixView&)>
void CompactPrefix(const ScalapackNativeGemm& s,
    NativeGemmMatrixView& factor,std::array<S,2> shape){
  const auto comm=s.borrowed_communicator();
  Phase(comm,[&]{CheckInput(s,factor);for(S d=0;d<2;++d)Require(shape[d]>0&&shape[d]<=factor.shape[d],"native compact prefix outside factor");});
  Metadata(comm,factor,6,0,0,shape);
  if(factor.global_shape==shape){factor.shape=shape;return;}
  const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeSvdCompact);
  NativeGemmMatrixView compact;
  Phase(comm,[&]{
    compact=Allocate(s,shape,factor.tile);
    const auto local=s.LocalLayout(shape,factor.tile);
    // Origin-zero leading rectangles keep owners and local indices. Only LLD
    // changes, so this copy needs neither communication nor a route buffer.
    for(S j=0;j<local.local_columns;++j)
      std::copy_n(factor.data+j*factor.leading_dimension,local.local_rows,
          compact.data+j*compact.leading_dimension);
  });
  factor=std::move(compact);
}
NativeSvdResult SubgroupSvd(const ScalapackNativeGemm&,NativeGemmMatrixView&,
    S,S,const NativeCoreSvdLayout&,NativeSvdStatistics*,bool=true);
std::array<S,2> SmallCoreGrid(S ranks) {
  S rows=1;
  for(S candidate=1;candidate<=ranks/candidate;++candidate)
    if(ranks%candidate==0)rows=candidate;
  return {rows,ranks/rows};
}
#include "platform/local_lapack_svd.inc"
template<void (*CheckInput)(const ScalapackNativeGemm&,const NativeGemmMatrixView&)>
NativeSvdResult FactorSvd(
    const ScalapackNativeGemm& s,const NativeGemmMatrixView& a,S maximum_vectors,S workspace_limit,NativeSvdStatistics* stats){
  if(s.logical_size()==1&&std::getenv("SAM_LOCAL_CORE_SVD")&&std::strcmp(std::getenv("SAM_LOCAL_CORE_SVD"),"1")==0)
    return LocalLapackSvd<CheckInput>(s,a,maximum_vectors,workspace_limit);
  const auto comm=s.borrowed_communicator();
  std::optional<sam::local::MemoryReservation> safety;
  NativeSvdResult result;Workspace<double> query_real;Workspace<N> work;Workspace<double> real_work;
  std::array<int,9> da{},du{},dv{};int m=0,n=0,k=0;S keep=0;
  Phase(comm,[&]{safety.emplace(s.ledger()->ReserveWorkspace(s.safety_reserve_bytes()));CheckInput(s,a);Require(maximum_vectors>0,"native SVD requires positive vector limit");m=Integer(a.shape[0]);n=Integer(a.shape[1]);k=std::min(m,n);keep=std::min(maximum_vectors,static_cast<S>(k));});
  Metadata(comm,a,0,maximum_vectors,workspace_limit);
  const S actual_extent=static_cast<S>(std::max(m,n));
  if(actual_extent<s.logical_size()) {
    // PZGESVD uses internal 1D grids. Ranks with neither U nor VT data can
    // take a different LAPACK path and report INFO=k+1 from roundoff alone.
    // Retain the distributed provider, with a bounded actual-size subgroup.
    safety.reset();
    const NativeCoreSvdLayout small{actual_extent,SmallCoreGrid(actual_extent),1};
    auto borrowed=a;
    return SubgroupSvd(s,borrowed,keep,workspace_limit,small,stats,false);
  }
  Phase(comm,[&]{
    const auto planned_descriptor=[&](std::array<S,2> shape){
      NativeGemmMatrixView view;view.global_shape=shape;view.tile=a.tile;
      view.leading_dimension=s.LocalLayout(shape,a.tile).leading_dimension;
      return Descriptor(s,view);
    };
    da=Descriptor(s,a);du=planned_descriptor({S(m),S(k)});dv=planned_descriptor({S(k),S(n)});
    const S query_count=SvdQueryRealCount(actual_extent);
    RequireSvdWorkspace(Mul(query_count,sizeof(double)),workspace_limit,m,n,s.grid(),a.tile,"query");
    query_real.Allocate(s,query_count);
  });
  const int one=1,query_length=-1;int info=0;N query{},dummy{};
  N* const input=a.data?a.data:&dummy;
  double sigma_placeholder=0;
  pzgesvd_("V","V",&m,&n,input,&one,&one,da.data(),&sigma_placeholder,&dummy,&one,&one,du.data(),&dummy,&one,&one,dv.data(),&query,&query_length,query_real.values.get(),&info);
  Info(comm,info);int length=0;
  Phase(comm,[&]{length=Integer(WorkSize(query.real));const S real_length=WorkSize(query_real.values[0]);
    const S bytes=DistributedSvdWorkspaceBytes(actual_extent,S(length),real_length);
    RequireSvdWorkspace(bytes,workspace_limit,m,n,s.grid(),a.tile,"provider");
    result.spectrum_lease=std::make_shared<sam::local::MemoryReservation>(s.ledger()->ReserveResident(Mul(S(k),sizeof(double))));
    result.singular_values.resize(S(k));Require(result.singular_values.capacity()==S(k),"native SVD spectrum capacity exceeds reservation");
    result.u=Allocate(s,{S(m),S(k)},a.tile);result.vh=Allocate(s,{S(k),S(n)},a.tile);
    work.Allocate(s,static_cast<S>(length));real_work.Allocate(s,real_length);});
  {benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeSvd);
  pzgesvd_("V","V",&m,&n,input,&one,&one,da.data(),result.singular_values.data(),result.u.data,&one,&one,du.data(),result.vh.data,&one,&one,dv.data(),work.values.get(),&length,real_work.values.get(),&info);
  Info(comm,info);}
  Phase(comm,[&]{for(S i=0;i<result.singular_values.size();++i){const double value=result.singular_values[i];if(!std::isfinite(value)||value<0||(i&&value>result.singular_values[i-1]))throw sam::local::NumericalFailure("native SVD invalid spectrum");}FiniteView(s,result.u);FiniteView(s,result.vh);});
  // Compaction overlap is resident storage only: provider work is no longer
  // live. Compact sequentially so both complete factors never coexist with
  // both retained allocations.
  work.Release();real_work.Release();query_real.Release();
  CompactPrefix<ValidateStructure>(s,result.u,{static_cast<S>(m),keep});
  CompactPrefix<ValidateStructure>(s,result.vh,{keep,static_cast<S>(n)});
  return result;
}
// A non-null retained_tau keeps A in Householder form for the balanced SVD.
// The public orthogonalization contract still materializes explicit thin Q.
template<void (*CheckInput)(const ScalapackNativeGemm&,const NativeGemmMatrixView&)>
NativeOrthogonalFactors FactorOrthogonal(
    const ScalapackNativeGemm& s,const NativeGemmMatrixView& a,NativeOrthogonalization operation,S workspace_limit,
    Workspace<N>* retained_tau=nullptr,bool materialize_triangular=true){
  const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kQrLq);
  const auto comm=s.borrowed_communicator();std::optional<sam::local::MemoryReservation> safety;
  NativeOrthogonalFactors result;Workspace<N> explicit_tau,work;
  auto& tau=retained_tau?*retained_tau:explicit_tau;
  std::array<int,9> da{},dt{};int m=0,n=0,k=0;bool wide=false,lower=false;
  Phase(comm,[&]{
    safety.emplace(s.ledger()->ReserveWorkspace(s.safety_reserve_bytes()));CheckInput(s,a);
    Require(operation==NativeOrthogonalization::kQr||operation==NativeOrthogonalization::kQl||operation==NativeOrthogonalization::kLq||operation==NativeOrthogonalization::kRq,"native factorization invalid orthogonalization");
    Require(materialize_triangular||(!retained_tau&&operation==NativeOrthogonalization::kQr),"Q-only factorization requires explicit QR");
    wide=operation==NativeOrthogonalization::kLq||operation==NativeOrthogonalization::kRq;
    lower=operation==NativeOrthogonalization::kQl||operation==NativeOrthogonalization::kLq;
    Require(operation==NativeOrthogonalization::kLq||operation==NativeOrthogonalization::kQr||(wide?a.shape[0]<=a.shape[1]:a.shape[0]>=a.shape[1]),"native orthogonalization shape incompatible with side");
    m=Integer(a.shape[0]);n=Integer(a.shape[1]);k=std::min(m,n);
  });
  Metadata(comm,a,1+static_cast<S>(operation),0,workspace_limit,{S(materialize_triangular),S(retained_tau!=nullptr)});
  S tau_count=0;
  const int triangular_rows=operation==NativeOrthogonalization::kLq?m:k;
  const int triangular_columns=operation==NativeOrthogonalization::kQr?n:k;
  const int q_rows=wide?k:m,q_columns=wide?n:k;
  Phase(comm,[&]{
    result.q=a;da=Descriptor(s,a);
    if(materialize_triangular){result.triangular=Allocate(s,{static_cast<S>(triangular_rows),static_cast<S>(triangular_columns)},a.tile);dt=Descriptor(s,result.triangular);}
    const auto local=s.LocalLayout(a.global_shape,a.tile);tau_count=Add(wide?local.local_rows:local.local_columns,a.tile);
    Require(Mul(tau_count,sizeof(N))<=workspace_limit,"native orthogonal tau exceeds frozen workspace limit");tau.Allocate(s,tau_count);
  });
  const int one=1,query_length=-1;N query_factor{},query_q{},dummy{};N* const input=a.data?a.data:&dummy;int info=0;
  const auto factor=operation==NativeOrthogonalization::kQr?pzgeqrf_:operation==NativeOrthogonalization::kQl?pzgeqlf_:operation==NativeOrthogonalization::kLq?pzgelqf_:pzgerqf_;
  const auto generate=operation==NativeOrthogonalization::kQr?pzungqr_:operation==NativeOrthogonalization::kQl?pzungql_:operation==NativeOrthogonalization::kLq?pzunglq_:pzungrq_;
  int length=0;
  {
    const benchmark::ScopedFactorStage stage(benchmark::FactorStage::kOrthogonalWorkspace);
    factor(&m,&n,input,&one,&one,da.data(),tau.values.get(),&query_factor,&query_length,&info);Info(comm,info);
    if(!retained_tau){generate(&q_rows,&q_columns,&k,input,&one,&one,da.data(),tau.values.get(),&query_q,&query_length,&info);Info(comm,info);}
    Phase(comm,[&]{length=Integer(retained_tau?WorkSize(query_factor.real):std::max(WorkSize(query_factor.real),WorkSize(query_q.real)));Require(Mul(Add(tau_count,S(length)),sizeof(N))<=workspace_limit,"native orthogonal provider workspace exceeds frozen limit");work.Allocate(s,static_cast<S>(length));});
  }
  {
    const benchmark::ScopedFactorStage stage(benchmark::FactorStage::kOrthogonalFactor);
    factor(&m,&n,input,&one,&one,da.data(),tau.values.get(),work.values.get(),&length,&info);Info(comm,info);
  }
  // QL stores L in the bottom k rows; RQ stores R in the rightmost k columns.
  // Redistribute these possibly tile-unaligned offsets before generating Q.
  const int source_row=operation==NativeOrthogonalization::kQl?m-k+1:1;
  const int source_column=operation==NativeOrthogonalization::kRq?n-k+1:1;
  const int context=s.borrowed_context();
  if(materialize_triangular){
    const benchmark::ScopedFactorStage stage(benchmark::FactorStage::kOrthogonalExtract);
    pzgemr2d_(&triangular_rows,&triangular_columns,input,&source_row,&source_column,da.data(),result.triangular.data,&one,&one,dt.data(),&context);
    Phase(comm,[&]{
      auto& t=result.triangular;const auto local=s.LocalLayout(t.global_shape,t.tile);
      for(S j=0;j<local.local_columns;++j)for(S i=0;i<local.local_rows;++i){
        const S gi=(i/t.tile*s.grid()[0]+local.process_row)*t.tile+i%t.tile,gj=(j/t.tile*s.grid()[1]+local.process_column)*t.tile+j%t.tile;
        auto& value=t.data[j*t.leading_dimension+i];
        if(lower?gi<gj:gi>gj)value={0,0};
        if(!Finite(value))throw sam::local::NumericalFailure("native factorization nonfinite values");
      }
    });
  }
  if(!retained_tau){
    const benchmark::ScopedFactorStage stage(benchmark::FactorStage::kOrthogonalGenerateQ);
    generate(&q_rows,&q_columns,&k,input,&one,&one,da.data(),tau.values.get(),work.values.get(),&length,&info);Info(comm,info);
    if(operation==NativeOrthogonalization::kLq)result.q.shape[0]=static_cast<S>(k);
    if(operation==NativeOrthogonalization::kQr)result.q.shape[1]=static_cast<S>(k);
  }
  {
    const benchmark::ScopedFactorStage stage(benchmark::FactorStage::kOrthogonalFinite);
    Phase(comm,[&]{FiniteView(s,result.q);if(retained_tau)for(S i=0;i<tau_count;++i)if(!Finite(tau.values[i]))throw sam::local::NumericalFailure("native factorization nonfinite reflector tau");});
  }
  return result;
}
}  // namespace
S QueryNativeQrLqWorkspace(const ScalapackNativeGemm& s,std::array<S,2> shape,
    S tile,NativeOrthogonalization operation){
  const auto comm=s.borrowed_communicator();
  const bool qr=operation==NativeOrthogonalization::kQr;
  std::array<int,9> descriptor{};
  S tau_count=0;
  int m=0,n=0;
  Phase(comm,[&]{
    Require(qr||operation==NativeOrthogonalization::kLq,"retry workspace query requires QR or LQ");
    Require(local::ZnQrLqShapeFits(shape[0],shape[1],tile,s.grid()),
        "retry QR/LQ workspace exceeds LP64 geometry");
    const auto layout=s.LocalLayout(shape,tile);
    NativeGemmMatrixView view;view.global_shape=shape;view.tile=tile;view.leading_dimension=layout.leading_dimension;
    descriptor=Descriptor(s,view);
    m=Integer(shape[0]);n=Integer(shape[1]);
    tau_count=Add(qr?layout.local_columns:layout.local_rows,tile);
  });
  const int one=1,query_length=-1,k=std::min(m,n),q_rows=qr?m:k,q_columns=qr?k:n;
  N matrix{},tau{},factor_work{},generate_work{};int info=0;
  // ScaLAPACK LWORK=-1 reads descriptors and returns only WORK(1).
  const auto factor=qr?pzgeqrf_:pzgelqf_;
  const auto generate=qr?pzungqr_:pzunglq_;
  factor(&m,&n,&matrix,&one,&one,descriptor.data(),&tau,&factor_work,&query_length,&info);Info(comm,info);
  generate(&q_rows,&q_columns,&k,&matrix,&one,&one,descriptor.data(),&tau,&generate_work,&query_length,&info);Info(comm,info);
  S bytes=0;
  Phase(comm,[&]{
    bytes=Mul(Add(tau_count,std::max(WorkSize(factor_work.real),WorkSize(generate_work.real))),sizeof(N));
  });
  return bytes;
}
S QueryNativeSingletonSquareSvdWorkspace(S width){
  Require(local::ZnProjectedCoreShapeFits(width,1,{1,1},false),
      "retry singleton SVD exceeds LP64 workspace indices");
  return QueryLocalSvdWorkspace(Integer(width),Integer(width)).bytes;
}
S QueryNativeDistributedSquareSvdWorkspace(const ScalapackNativeGemm& s,S width,S tile){
  const auto comm=s.borrowed_communicator();
  std::array<int,9> desc{};
  Phase(comm,[&]{
    Require(local::ZnProjectedCoreShapeFits(width,tile,s.grid(),true),
        "retry distributed workspace query exceeds full-group LP64 geometry");
    NativeGemmMatrixView view;view.global_shape={width,width};view.tile=tile;
    view.leading_dimension=s.LocalLayout(view.global_shape,tile).leading_dimension;
    desc=Descriptor(s,view);
  });
  // As in SmallScalapackSvd, LWORK=-1 returns only WORK(1), RWORK(1).
  // None of the scalar placeholders is used as matrix payload.
  const int k=Integer(width),one=1,query_length=-1;
  N matrix{},u{},vh{},work{};double sigma=0,real=0;int info=0;
  pzgesvd_("V","V",&k,&k,&matrix,&one,&one,desc.data(),&sigma,
      &u,&one,&one,desc.data(),&vh,&one,&one,desc.data(),&work,&query_length,&real,&info);
  Info(comm,info);
  S bytes=0;
  Phase(comm,[&]{bytes=DistributedSvdWorkspaceBytes(width,WorkSize(work.real),WorkSize(real));});
  return bytes;
}
void CompactScalapackNativePrefix(const ScalapackNativeGemm& s,
    NativeGemmMatrixView& factor,std::array<S,2> shape){
  CompactPrefix<Validate>(s,factor,shape);
}
NativeGemmMatrixView AdjointScalapackNativeMatrix(const ScalapackNativeGemm& s,
    const NativeGemmMatrixView& a,S workspace_limit,S* admitted_workspace_bytes){
  const auto comm=s.borrowed_communicator();
  Metadata(comm,a,32,0,workspace_limit);
  S limit=0;
  Phase(comm,[&]{
    ValidateStructure(s,a);
    Require(workspace_limit&&workspace_limit!=std::numeric_limits<S>::max(),
        "same-grid adjoint requires finite workspace");
    const auto destination=s.LocalLayout({a.shape[1],a.shape[0]},a.tile);
    const S bytes=Mul(std::max<S>(1,destination.storage_elements),sizeof(N));
    const auto room=s.ledger()->available_headroom();
    const S total=room.available_total_bytes.value_or(std::numeric_limits<S>::max());
    const S safety=s.safety_reserve_bytes();
    Require(bytes<=room.available_resident_bytes&&bytes<=total&&safety<=total-bytes&&
        safety<=room.available_workspace_bytes,"same-grid adjoint destination exceeds live budget");
    const S stripe=Mul(Mul(a.tile,bounded_transpose::Round(std::min(a.shape[0],a.shape[1]),a.tile)),32);
    limit=std::min({workspace_limit,stripe,room.available_workspace_bytes-safety,total-bytes-safety});
  });
  const std::uint64_t local=limit;std::uint64_t agreed=0;
  if(MPI_Allreduce(&local,&agreed,1,MPI_UINT64_T,MPI_MIN,comm)!=MPI_SUCCESS)
    throw sam::local::InternalFault("same-grid adjoint budget agreement failed");
  limit=static_cast<S>(agreed);
  const auto plan=bounded_transpose::Plan(a.shape[1],a.shape[0],a.tile,limit);
  if(admitted_workspace_bytes)*admitted_workspace_bytes=plan.maximum_bytes;
  return Adjoint(s,s,a,limit);
}
NativeSvdResult FactorizeScalapackNativeSvdConsuming(
    const ScalapackNativeGemm& s,const NativeGemmMatrixView& a,S maximum_vectors,S workspace_limit,NativeSvdStatistics* stats){
  return FactorSvd<Validate>(s,a,maximum_vectors,workspace_limit,stats);
}
NativeGemmMatrixView AllocateNativeSvdMatrix(const ScalapackNativeGemm& session,
    std::array<S,2> shape, S tile){
  return Allocate(session,shape,tile);
}
NativeSvdResult FactorizeNativeSingletonLapack(const ScalapackNativeGemm& singleton,
    const NativeGemmMatrixView& input, S maximum_vectors, S workspace_limit){
  return LocalLapackSvd<Validate>(singleton,input,maximum_vectors,workspace_limit,LocalSvdUse::kSector);
}
namespace {
void Count(std::uint64_t& value,std::uint64_t amount,NativeSvdStatistics& stats)noexcept{
  if(amount>std::numeric_limits<std::uint64_t>::max()-value){value=std::numeric_limits<std::uint64_t>::max();stats.counter_overflow=true;}
  else value+=amount;
}
struct SvdTime {
  NativeSvdStatistics* stats;std::uint64_t* counter;
  std::uint64_t begin=benchmark::FactorStageClock();
  ~SvdTime(){if(stats){const auto now=benchmark::FactorStageClock();if(now>=begin)Count(*counter,now-begin,*stats);else stats->counter_overflow=true;}}
};
template<void (*CheckInput)(const ScalapackNativeGemm&,const NativeGemmMatrixView&)>
NativeSvdResult SolveCore(const ScalapackNativeGemm& parent,const ScalapackNativeGemm* solver,
    const NativeGemmMatrixView& input,S keep,S workspace_limit,const NativeCoreSvdLayout* layout,
    NativeSvdStatistics* stats){
  std::shared_ptr<void> authority;
  const bool activation_ran=solver&&layout&&bool(layout->activate);
  Phase(parent.borrowed_communicator(),[&]{if(activation_ran){authority=layout->activate();Require(bool(authority),"native core authority activation returned no lifetime");}});
  NativeSvdResult result;
  Phase(parent.borrowed_communicator(),[&]{if(solver){
    const SvdTime timing{stats,stats?&stats->core_svd_nanoseconds:nullptr};
    // Activation is arbitrary caller code: it may modify an input alias, so
    // retain the full public finite boundary whenever that callback ran, even
    // if it changed or emptied its own slot through an alias to the layout.
    result=activation_ran?FactorSvd<Validate>(*solver,input,keep,workspace_limit,stats):
        FactorSvd<CheckInput>(*solver,input,keep,workspace_limit,stats);
  }});
  authority.reset();
  return result;
}
struct CoreRuntime {
  // Every owner survives until the surrounding parent agreement has finished.
  std::optional<sam::local::MemoryReservation> order_lease;
  std::vector<S> order;
  MPI_Comm comm=MPI_COMM_NULL;
  std::optional<MpiProviderAssemblyHandle<ScalapackNativeGemm>> assembly;
  std::optional<ScalapackNativeGemm> session;
  ~CoreRuntime(){session.reset();assembly.reset();if(comm!=MPI_COMM_NULL)MPI_Comm_free(&comm);}
};
struct RouteSpec {
  std::array<S,2> shape,grid;
  S tile;
  const std::vector<S>& order;
};
struct RouteEntry {std::uint64_t row,column;N value;};
static_assert(sizeof(RouteEntry)==kNativeCoreSvdRouteEntryBytes);
S Owner(const RouteSpec& spec,S row,S column){
  return spec.order[(row/spec.tile%spec.grid[0])*spec.grid[1]+column/spec.tile%spec.grid[1]];
}
// All parent ranks participate, including ranks with no source or destination.
// Only bounded frames enter MPI; complete matrices remain block-cyclic.
void RouteCoreMatrix(const ScalapackNativeGemm& parent,
    const ScalapackNativeGemm* source_session,const NativeGemmMatrixView* source,const RouteSpec& from,
    NativeGemmMatrixView* destination,const RouteSpec& to,S workspace_limit,NativeSvdStatistics* stats){
  const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeCoreRoute);
  const SvdTime elapsed{stats,stats?&stats->core_route_nanoseconds:nullptr};
  if(stats)Count(stats->core_route_calls,1,*stats);
  const auto comm=parent.borrowed_communicator();const S size=parent.logical_size(),rank=parent.logical_rank();
  Workspace<int> metadata;Workspace<RouteEntry> send,receive;
  std::optional<sam::local::MemoryReservation> safety;
  ScalapackLocalMatrixLayout local{};S count=0,frame=0;
  Phase(comm,[&]{
    Require(from.shape==to.shape,"native core route changes matrix shape");
    frame=PlanNativeCoreRouteWorkspace(size,workspace_limit).frame_elements;
    safety.emplace(parent.ledger()->ReserveWorkspace(parent.safety_reserve_bytes()));
    metadata.Allocate(parent,Mul(5,size));send.Allocate(parent,frame);receive.Allocate(parent,Mul(frame,size));
    if(source){
      Require(source_session!=nullptr,"native core route source session missing");
      local=source_session->LocalLayout(from.shape,from.tile);
      count=local.local_elements;
    }
  });
  Agree(comm,frame);
  std::uint64_t maximum=0,own=count;
  Mpi(MPI_Allreduce(&own,&maximum,1,MPI_UINT64_T,MPI_MAX,comm));
  auto* send_counts=metadata.values.get();auto* receive_counts=send_counts+size;
  auto* send_offsets=receive_counts+size;auto* receive_offsets=send_offsets+size;auto* cursor=receive_offsets+size;
  for(std::uint64_t begin=0;begin<maximum;begin+=frame){
    const S first=static_cast<S>(std::min(begin,own)),length=std::min(frame,count-first);
    const auto coordinate=[&](S at){
      const S i=at%local.local_rows,j=at/local.local_rows;
      return std::array<S,2>{(i/from.tile*from.grid[0]+local.process_row)*from.tile+i%from.tile,
          (j/from.tile*from.grid[1]+local.process_column)*from.tile+j%from.tile};
    };
    Phase(comm,[&]{
      std::fill_n(send_counts,size,0);
      for(S p=0;p<length;++p){const auto rc=coordinate(first+p);send_counts[Owner(to,rc[0],rc[1])]+=sizeof(RouteEntry);}
      S offset=0;for(S peer=0;peer<size;++peer){send_offsets[peer]=Integer(offset);cursor[peer]=Integer(offset/sizeof(RouteEntry));offset=Add(offset,S(send_counts[peer]));}
      for(S p=0;p<length;++p){const S at=first+p;const auto rc=coordinate(at);const auto value=source->data[at/local.local_rows*source->leading_dimension+at%local.local_rows];
        send.values[cursor[Owner(to,rc[0],rc[1])]++]={rc[0],rc[1],value};}
    });
    Mpi(MPI_Alltoall(send_counts,1,MPI_INT,receive_counts,1,MPI_INT,comm));
    S received=0;
    Phase(comm,[&]{for(S peer=0;peer<size;++peer){Require(receive_counts[peer]>=0&&S(receive_counts[peer])%sizeof(RouteEntry)==0,"native core route malformed count");receive_offsets[peer]=Integer(received);received=Add(received,S(receive_counts[peer]));}
      Require(received<=Mul(Mul(frame,size),sizeof(RouteEntry)),"native core receive exceeds admitted frame");});
    Mpi(MPI_Alltoallv(send.values.get(),send_counts,send_offsets,MPI_BYTE,
        receive.values.get(),receive_counts,receive_offsets,MPI_BYTE,comm));
    if(stats){Count(stats->core_route_frames,1,*stats);for(S peer=0;peer<size;++peer)if(peer!=rank){
      Count(stats->core_sent_values,S(send_counts[peer])/sizeof(RouteEntry),*stats);
      Count(stats->core_received_values,S(receive_counts[peer])/sizeof(RouteEntry),*stats);
      Count(stats->core_wire_bytes,S(send_counts[peer]),*stats);
      Count(stats->core_received_wire_bytes,S(receive_counts[peer]),*stats);
    }}
    Phase(comm,[&]{for(S at=0;at<received/sizeof(RouteEntry);++at){const auto& entry=receive.values[at];
      Require(destination&&entry.row<to.shape[0]&&entry.column<to.shape[1]&&Owner(to,entry.row,entry.column)==rank,"native core route destination differs");
      const S i=entry.row/to.tile/to.grid[0]*to.tile+entry.row%to.tile;
      const S j=entry.column/to.tile/to.grid[1]*to.tile+entry.column%to.tile;
      const S index=Add(Mul(j,destination->leading_dimension),i);
      Require(index<destination->storage_elements,"native core route destination outside storage");
      if(!Finite(entry.value))throw sam::local::NumericalFailure("native core route nonfinite value");
      destination->data[index]=entry.value;
    }});
  }
}
NativeSvdResult SubgroupSvd(const ScalapackNativeGemm& parent,NativeGemmMatrixView& input,
    S keep,S workspace_limit,const NativeCoreSvdLayout& layout,NativeSvdStatistics* stats,bool profile_core){
  const auto comm=parent.borrowed_communicator();
  const auto found=std::lower_bound(layout.parent_ranks.begin(),layout.parent_ranks.end(),parent.logical_rank());
  const bool member=layout.parent_ranks.empty()?parent.logical_rank()<layout.ranks:
      found!=layout.parent_ranks.end()&&*found==parent.logical_rank();
  const S slot=layout.parent_ranks.empty()?parent.logical_rank():S(found-layout.parent_ranks.begin());
  const auto shape=input.shape;const S parent_tile=input.tile,k=std::min(shape[0],shape[1]);
  CoreRuntime runtime;NativeGemmMatrixView child_input;NativeSvdResult child,result;
  Phase(comm,[&]{
    runtime.order_lease.emplace(parent.ledger()->ReserveWorkspace(Mul(layout.ranks,sizeof(S))));
    runtime.order.resize(layout.ranks);Require(runtime.order.capacity()==layout.ranks,"native core rank order exceeds reservation");
    std::iota(runtime.order.begin(),runtime.order.end(),S(0));
  });
  Mpi(MPI_Comm_split(comm,member?0:MPI_UNDEFINED,Integer(slot),&runtime.comm));
  Phase(comm,[&]{if(member){
    runtime.assembly.emplace(BuildScalapackNativeGemmForAssembly(runtime.comm,layout.grid,runtime.order,parent.ledger(),parent.safety_reserve_bytes()));
    runtime.session.emplace(runtime.assembly->TakeBackend());
  }});
  Phase(comm,[&]{
    if(!layout.parent_ranks.empty())std::copy(layout.parent_ranks.begin(),layout.parent_ranks.end(),runtime.order.begin());
    if(member)child_input=Allocate(*runtime.session,shape,layout.tile);
  });
  RouteCoreMatrix(parent,&parent,&input,{shape,parent.grid(),parent_tile,parent.rank_order()},
      member?&child_input:nullptr,{shape,layout.grid,layout.tile,runtime.order},workspace_limit,stats);
  input={}; // Releases the parent triangular core; caller-owned direct A persists.
  child=SolveCore<Validate>(parent,member?&*runtime.session:nullptr,child_input,keep,workspace_limit,&layout,profile_core?stats:nullptr);
  child_input={};
  // Parent outputs coexist only with compact child factors. Do one factor at
  // a time, releasing each child allocation before allocating the next parent.
  Phase(comm,[&]{result.u=Allocate(parent,{shape[0],keep},parent_tile);});
  RouteCoreMatrix(parent,member?&*runtime.session:nullptr,member?&child.u:nullptr,{{shape[0],keep},layout.grid,layout.tile,runtime.order},
      &result.u,{{shape[0],keep},parent.grid(),parent_tile,parent.rank_order()},workspace_limit,stats);
  child.u={};
  Phase(comm,[&]{result.vh=Allocate(parent,{keep,shape[1]},parent_tile);});
  RouteCoreMatrix(parent,member?&*runtime.session:nullptr,member?&child.vh:nullptr,{{keep,shape[1]},layout.grid,layout.tile,runtime.order},
      &result.vh,{{keep,shape[1]},parent.grid(),parent_tile,parent.rank_order()},workspace_limit,stats);
  child.vh={};
  Phase(comm,[&]{if(member){result.spectrum_lease=std::move(child.spectrum_lease);result.singular_values=std::move(child.singular_values);}
    else{result.spectrum_lease=std::make_shared<sam::local::MemoryReservation>(parent.ledger()->ReserveResident(Mul(k,sizeof(double))));result.singular_values.resize(k);Require(result.singular_values.capacity()==k,"native core spectrum exceeds reservation");}
  });
  Mpi(MPI_Bcast(result.singular_values.data(),Integer(k),MPI_DOUBLE,layout.parent_ranks.empty()?0:Integer(layout.parent_ranks.front()),comm));
  // All parent ranks have completed transfers before collective subgroup
  // runtime destruction; the same agreement also guards exceptional cleanup.
  Phase(comm,[]{});
  return result;
}
}  // namespace
NativeOrthogonalFactors FactorizeScalapackNativeOrthogonalConsuming(
    const ScalapackNativeGemm& s,const NativeGemmMatrixView& a,NativeOrthogonalization operation,S workspace_limit,
    NativeCenterLqRoute center_lq_route){
  const auto comm=s.borrowed_communicator();
  // Agree before any route-dependent collective, including invalid/mixed flags.
  Metadata(comm,a,16+S(operation),0,workspace_limit,{S(center_lq_route),0});
  Phase(comm,[&]{Require(center_lq_route==NativeCenterLqRoute::kNativeLq||
      center_lq_route==NativeCenterLqRoute::kAdjointQr,"native center LQ route invalid");});
  // A one-row distributed LQ must also use the established adjoint QR path.
  // The native multi-column 1 x n path failed the complex rank-one residual
  // control; this correctness guard is independent of the 8:1 tuning switch.
  const bool adjoint=operation==NativeOrthogonalization::kLq&&
      ((a.shape[0]==1&&a.shape[1]>1)||
       (center_lq_route==NativeCenterLqRoute::kAdjointQr&&
        UseWideAdjointQr(a.shape[0],a.shape[1],NativeWideSvdRoute::kAdjointQr)));
  if(adjoint){
    Phase(comm,[&]{Validate(s,a);});
    CoreRuntime mirrored;
    Phase(comm,[&]{
      mirrored.order_lease.emplace(s.ledger()->ReserveWorkspace(Mul(s.logical_size(),sizeof(S))));
      mirrored.order.resize(s.logical_size());
      Require(mirrored.order.capacity()==s.logical_size(),"native center adjoint rank map exceeds reservation");
      for(S row=0;row<s.grid()[0];++row)for(S col=0;col<s.grid()[1];++col)
        mirrored.order[col*s.grid()[0]+row]=s.rank_order()[row*s.grid()[1]+col];
    });
    Phase(comm,[&]{
      mirrored.assembly.emplace(BuildScalapackNativeGemmForAssembly(comm,{s.grid()[1],s.grid()[0]},
          mirrored.order,s.ledger(),s.safety_reserve_bytes()));
      mirrored.session.emplace(mirrored.assembly->TakeBackend());
    });
    const auto& qr=*mirrored.session;
    if(s.logical_rank()==0){
      std::fprintf(stderr,"[sam.native_center_lq] route=adjoint-qr-v1 input=%zux%zu storage=%zux%zu qr=%zux%zu tile=%zu adjoint=local_blocked\n",
          a.shape[0],a.shape[1],s.grid()[0],s.grid()[1],qr.grid()[0],qr.grid()[1],a.tile);
      std::fflush(stderr);
    }
    // A^H = Qr R, so A = R^H Qr^H. This generates the same complete
    // economy Q required by center movement; it does not truncate vectors.
    auto b=Adjoint(s,qr,a,workspace_limit);
    auto factors=FactorOrthogonal<ValidateStructure>(qr,b,NativeOrthogonalization::kQr,workspace_limit);
    auto triangular=Adjoint(qr,s,factors.triangular,workspace_limit);
    factors.triangular={};
    auto q=Adjoint(qr,s,factors.q,workspace_limit);
    factors.q={};b={};
    // Returned matrices belong to the original session; mirrored descriptors
    // and all workspaces die here. A remains charged through caller aliases.
    return {std::move(q),std::move(triangular)};
  }
  auto result=FactorOrthogonal<Validate>(s,a,operation,workspace_limit);
  if((operation==NativeOrthogonalization::kLq&&a.shape[0]>a.shape[1])||
     (operation==NativeOrthogonalization::kQr&&a.shape[0]<a.shape[1]))
    CompactPrefix<ValidateStructure>(s,result.q,result.q.shape);
  return result;
}
NativeGemmMatrixView GenerateScalapackNativeQrConsuming(
    const ScalapackNativeGemm& s,const NativeGemmMatrixView& a,S workspace_limit){
  // Match the public orthogonal wrapper's first collective. Mixed full/Q-only
  // entry points fail here, before any provider call or conditional extraction.
  Metadata(s.borrowed_communicator(),a,16+S(NativeOrthogonalization::kQr),0,
      workspace_limit,{S(NativeCenterLqRoute::kNativeLq),1});
  auto result=FactorOrthogonal<Validate>(s,a,NativeOrthogonalization::kQr,workspace_limit,nullptr,false);
  if(a.shape[0]<a.shape[1])CompactPrefix<ValidateStructure>(s,result.q,result.q.shape);
  return std::move(result.q);
}
NativeSvdResult FactorizeScalapackNativeBalancedSvdConsuming(
    const ScalapackNativeGemm& s,const NativeGemmMatrixView& a,S maximum_vectors,S workspace_limit,
    const NativeCoreSvdLayout* core_layout,NativeSvdStatistics* stats,NativeWideSvdRoute wide_route){
  const auto comm=s.borrowed_communicator();S k=0;
  Phase(comm,[&]{Require(maximum_vectors>0&&a.shape[0]>0&&a.shape[1]>0,"native balanced SVD requires positive dimensions and limit");Integer(a.shape[0]);Integer(a.shape[1]);k=std::min(a.shape[0],a.shape[1]);});
  Metadata(comm,a,5,maximum_vectors,workspace_limit,{0,0},core_layout,wide_route);
  Phase(comm,[&]{Validate(s,a);
    Require(wide_route==NativeWideSvdRoute::kNativeLq||wide_route==NativeWideSvdRoute::kAdjointQr,"native balanced SVD wide route invalid");
    Require(!core_layout||core_layout->ranks||core_layout->parent_ranks.empty(),"native core rank map requires a nonzero rank count");
    if(core_layout&&core_layout->ranks){
    Require(core_layout->ranks<=s.logical_size()&&core_layout->grid[0]&&core_layout->grid[1]&&Mul(core_layout->grid[0],core_layout->grid[1])==core_layout->ranks&&core_layout->tile,"native core SVD layout invalid");
    Integer(core_layout->tile);Integer(core_layout->grid[0]);Integer(core_layout->grid[1]);
    const auto& ranks=core_layout->parent_ranks;
    Require(ranks.empty()||(ranks.size()==core_layout->ranks&&ranks.back()<s.logical_size()&&
        std::is_sorted(ranks.begin(),ranks.end())&&std::adjacent_find(ranks.begin(),ranks.end())==ranks.end()),
        "native core rank map is not a strictly ordered parent subset");
  }});
  const auto route=SelectScalapackSvdRoute(a.shape[0],a.shape[1]);
  // Keep complete SVD's private LQ path consistent with the public LQ guard.
  const bool adjoint=(a.shape[0]==1&&a.shape[1]>1)||
      UseWideAdjointQr(a.shape[0],a.shape[1],wide_route);
  if(stats){stats->actual_factor_m=a.shape[adjoint?1:0];stats->actual_factor_n=a.shape[adjoint?0:1];}
  if(adjoint){
    if(stats)stats->used_wide_adjoint_qr=true;
    CoreRuntime qr_runtime;
    Phase(comm,[&]{
      qr_runtime.order_lease.emplace(s.ledger()->ReserveWorkspace(Mul(s.logical_size(),sizeof(S))));
      qr_runtime.order.resize(s.logical_size());
      Require(qr_runtime.order.capacity()==s.logical_size(),"native adjoint rank map exceeds reservation");
      for(S row=0;row<s.grid()[0];++row)for(S col=0;col<s.grid()[1];++col)
        qr_runtime.order[col*s.grid()[0]+row]=s.rank_order()[row*s.grid()[1]+col];
    });
    Phase(comm,[&]{
      qr_runtime.assembly.emplace(BuildScalapackNativeGemmForAssembly(comm,{s.grid()[1],s.grid()[0]},
          qr_runtime.order,s.ledger(),s.safety_reserve_bytes()));
      qr_runtime.session.emplace(qr_runtime.assembly->TakeBackend());
    });
    const auto& qr=*qr_runtime.session;
    if(s.logical_rank()==0){
      std::fprintf(stderr,"[sam.native_factor_grid] input=%zux%zu storage=%zux%zu qr=%zux%zu shape=%zux%zu tile=%zu adjoint=local_blocked\n",
          a.shape[0],a.shape[1],s.grid()[0],s.grid()[1],qr.grid()[0],qr.grid()[1],a.shape[1],a.shape[0],a.tile);
      std::fflush(stderr);
    }
    NativeGemmMatrixView b;
    {const benchmark::ScopedFactorStage stage(benchmark::FactorStage::kQrLq);
      const SvdTime total{stats,stats?&stats->qr_lq_nanoseconds:nullptr};
      const SvdTime detail{stats,stats?&stats->input_adjoint_nanoseconds:nullptr};b=Adjoint(s,qr,a,workspace_limit);}
    auto result=FactorizeScalapackNativeBalancedSvdConsuming(qr,b,maximum_vectors,workspace_limit,core_layout,stats,NativeWideSvdRoute::kNativeLq);
    // Returned compact factors do not alias B. The caller still owns A.
    b={};
    {const benchmark::ScopedFactorStage stage(benchmark::FactorStage::kBackTransform);
      const SvdTime total{stats,stats?&stats->backtransform_nanoseconds:nullptr};
      const SvdTime detail{stats,stats?&stats->output_adjoint_nanoseconds:nullptr};
      auto u=Adjoint(qr,s,result.vh,workspace_limit);result.vh={};
      auto vh=Adjoint(qr,s,result.u,workspace_limit);result.u={};
      result.u=std::move(u);result.vh=std::move(vh);
    }
    return result;
  }
  if(stats){
    const auto core_shape=route==ScalapackSvdRoute::kDirect?a.shape:std::array<S,2>{k,k};
    const S planned=core_layout&&core_layout->ranks?core_layout->ranks:s.logical_size();
    const S effective=std::min(planned,std::max(core_shape[0],core_shape[1]));
    const auto grid=effective<planned?SmallCoreGrid(effective):(core_layout&&core_layout->ranks?core_layout->grid:s.grid());
    stats->actual_core_m=core_shape[0];stats->actual_core_n=core_shape[1];stats->actual_core_ranks=effective;
    stats->actual_core_grid_rows=grid[0];stats->actual_core_grid_columns=grid[1];
    stats->actual_core_tile=effective<planned?1:(core_layout&&core_layout->ranks?core_layout->tile:a.tile);
  }
  const bool routed=core_layout&&core_layout->ranks&&!(core_layout->ranks==s.logical_size()&&core_layout->grid==s.grid()&&core_layout->tile==a.tile&&
      (core_layout->parent_ranks.empty()?std::is_sorted(s.rank_order().begin(),s.rank_order().end()):core_layout->parent_ranks==s.rank_order()));
  if(route==ScalapackSvdRoute::kDirect){if(!routed)return SolveCore<ValidateStructure>(s,&s,a,maximum_vectors,workspace_limit,core_layout,stats);auto borrowed=a;return SubgroupSvd(s,borrowed,std::min(maximum_vectors,k),workspace_limit,*core_layout,stats);}
  const bool wide=route==ScalapackSvdRoute::kWideLq;
  NativeOrthogonalFactors orthogonal;Workspace<N> tau;
  {const SvdTime elapsed{stats,stats?&stats->qr_lq_nanoseconds:nullptr};orthogonal=FactorOrthogonal<ValidateStructure>(s,a,wide?NativeOrthogonalization::kLq:NativeOrthogonalization::kQr,workspace_limit,&tau);}
  // PZGESVD still produces its complete spectrum/economy factors. Only the
  // retained prefix can reach MPS truncation, so never back-transform the
  // discarded vectors into the much larger physical space.
  const S keep=std::min(maximum_vectors,k);
  auto core=routed?SubgroupSvd(s,orthogonal.triangular,keep,workspace_limit,*core_layout,stats):SolveCore<ValidateStructure>(s,&s,orthogonal.triangular,keep,workspace_limit,core_layout,stats);
  orthogonal.triangular={};
  const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kBackTransform);
  const SvdTime elapsed{stats,stats?&stats->backtransform_nanoseconds:nullptr};
  NativeGemmMatrixView transformed;Workspace<N> work;
  std::optional<sam::local::MemoryReservation> safety;
  std::array<int,9> da{},dc{};int m=0,n=0,reflectors=0;S minimum_work=0;
  auto& retained=wide?core.vh:core.u;
  Phase(comm,[&]{
    safety.emplace(s.ledger()->ReserveWorkspace(s.safety_reserve_bytes()));
    // Parent core routing restores the original grid/tile. With origins zero,
    // this satisfies PZUNMQR(L)'s row alignment and PZUNMLQ(R)'s column
    // alignment while preserving A's actual (possibly larger) descriptor.
    Validate(s,retained);Require(retained.tile==a.tile,"native apply Q core tile differs");
    transformed=Allocate(s,wide?std::array<S,2>{keep,a.shape[1]}:std::array<S,2>{a.shape[0],keep},a.tile);
    da=Descriptor(s,orthogonal.q);dc=Descriptor(s,transformed);
    m=Integer(transformed.shape[0]);n=Integer(transformed.shape[1]);reflectors=Integer(k);
    // Netlib PZUNMQR(L) / PZUNMLQ(R), with all offsets zero. Check
    // intermediate LP64 products before entering the provider's query.
    const auto output_local=s.LocalLayout(transformed.global_shape,a.tile);
    const S square=Mul(a.tile,a.tile),triangle=Mul(a.tile,a.tile-1);
    Integer(square);Integer(triangle);
    minimum_work=Add(std::max(triangle/2,Mul(Add(output_local.local_rows,output_local.local_columns),a.tile)),square);
    Integer(minimum_work);
    // Allocate value-initializes every local element, including the embedded
    // zero tail. Equal parent ownership makes the retained prefix a local copy.
    const auto local=s.LocalLayout(retained.global_shape,retained.tile);
    for(S j=0;j<local.local_columns;++j)for(S i=0;i<local.local_rows;++i)
      transformed.data[j*transformed.leading_dimension+i]=retained.data[j*retained.leading_dimension+i];
  });
  retained={}; // Drop the small source factor before allocating apply-Q WORK.
  const auto apply=wide?pzunmlq_:pzunmqr_;
  const char* side=wide?"R":"L";const int one=1,query_length=-1;
  N query{},dummy{};N* const input=orthogonal.q.data?orthogonal.q.data:&dummy;
  int info=0,length=0;
  apply(side,"N",&m,&n,&reflectors,input,&one,&one,da.data(),tau.values.get(),transformed.data,&one,&one,dc.data(),&query,&query_length,&info);Info(comm,info);
  Phase(comm,[&]{
    length=Integer(WorkSize(query.real));
    Require(S(length)>=minimum_work,"native apply Q workspace query below documented minimum");
    Require(Add(tau.lease->bytes(),Mul(S(length),sizeof(N)))<=workspace_limit,"native apply Q provider workspace exceeds frozen limit");
    work.Allocate(s,S(length));
  });
  {
    const benchmark::ScopedFactorStage stage(benchmark::FactorStage::kOrthogonalApplyQ);
    apply(side,"N",&m,&n,&reflectors,input,&one,&one,da.data(),tau.values.get(),transformed.data,&one,&one,dc.data(),work.values.get(),&length,&info);Info(comm,info);
  }
  Phase(comm,[&]{FiniteView(s,transformed);});
  retained=std::move(transformed);
  core.u.shape[1]=keep;core.vh.shape[0]=keep;
  return core;
}
}  // namespace sam::platform
