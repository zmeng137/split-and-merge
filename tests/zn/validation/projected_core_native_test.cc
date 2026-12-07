// Four real MPI ranks. Count the ranks entering the native SVD independently
// of its dispatch trace, then reconstruct the complex retained matrix.
#include "profiling/factor_stage_profile.h"
#include "symmetry/distributed/zn_projected_owner_svd.h"
#include "core/local_errors.h"
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace {
namespace p=sam::platform;
namespace ex=p::experimental;
namespace b=sam::benchmark;
using S=std::size_t;
using C=std::complex<long double>;
constexpr S budget=S{64}<<20;
void Check(bool good,const char* why){if(!good)throw std::runtime_error(why);}
void Set(const char* name,const char* value){
#ifdef _WIN32
  Check(_putenv_s(name,value?value:"")==0,"cannot set environment");
#else
  Check((value?setenv(name,value,1):unsetenv(name))==0,"cannot set environment");
#endif
}
template<class F> void Entries(const p::ScalapackNativeGemm& s,const p::NativeGemmMatrixView& a,F visit){
  const auto l=s.LocalLayout(a.global_shape,a.tile);
  for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i){
    const S r=(i/a.tile*s.grid()[0]+l.process_row)*a.tile+i%a.tile;
    const S c=(j/a.tile*s.grid()[1]+l.process_column)*a.tile+j%a.tile;
    visit(r,c,a.data[j*a.leading_dimension+i]);
  }
}
std::vector<C> Dense(const p::ScalapackNativeGemm& s,const p::NativeGemmMatrixView& a){
  std::vector<double> raw(2*a.shape[0]*a.shape[1]);
  Entries(s,a,[&](S i,S j,const auto& z){
    const auto index=2*(i+a.shape[0]*j);
    raw[index]=z.real;raw[index+1]=z.imag;
  });
  Check(MPI_Allreduce(MPI_IN_PLACE,raw.data(),int(raw.size()),MPI_DOUBLE,MPI_SUM,
      s.borrowed_communicator())==MPI_SUCCESS,"factor gather failed");
  std::vector<C> result(raw.size()/2);
  for(S i=0;i<result.size();++i)result[i]={raw[2*i],raw[2*i+1]};
  return result;
}
C Entry(S i,S j,S width,S retained){
  // Real two-row rotations on the left, two disjoint complex coordinates
  // per right singular vector. Singular values are width, width-1, ..., 1.
  if(j>=2*width)return {};
  const S k=j%width;
  if(k>=retained||i/2!=k/2)return {};
  const long double left=(i==k ? .8L : i%2 ? .6L : -.6L);
  const C right=(j<width ? C(.6L,.8L) : C(0,1))/std::sqrt(2.L);
  return left*static_cast<long double>(width-k)*right;
}
void Run(const p::ScalapackNativeGemm& s,const char* mode,S width,S keep,S expected_ranks,
    S core_ranks=0,S rows=0,S columns=0,S tile=2){
  Set("SAM_ZN_PROJECTED_CORE",mode);
  Set("SAM_ZN_PROJECTED_CORE_RANKS",core_ranks?std::to_string(core_ranks).c_str():nullptr);
  Set("SAM_ZN_PROJECTED_CORE_ROWS",rows?std::to_string(rows).c_str():nullptr);
  Set("SAM_ZN_PROJECTED_CORE_COLUMNS",columns?std::to_string(columns).c_str():nullptr);
  const S n=2*width+3;
  auto input=ex::AllocateCollective(s,{width,n},tile);
  Entries(s,input,[&](S i,S j,auto& value){
    const auto x=Entry(i,j,width,width);value={double(x.real()),double(x.imag())};
  });
  b::factor_stage_counters={};
  b::factor_stage_observer.publish=[](void*,const char*) noexcept {};
  auto result=ex::ProjectedSvdFast(s,input,keep,budget);
  b::factor_stage_observer.publish=nullptr;
  const auto calls=b::factor_stage_counters[S(b::FactorStage::kNativeSvd)].calls;
  std::uint64_t total=0;
  Check(MPI_Allreduce(&calls,&total,1,MPI_UINT64_T,MPI_SUM,s.borrowed_communicator())==MPI_SUCCESS,
      "SVD participant count failed");
  Check(total==expected_ranks&&calls<=1,"actual native SVD participant count differs");
  Check(result.u.shape==std::array<S,2>{width,keep}&&result.vh.shape==std::array<S,2>{keep,n}
      &&result.singular_values.size()==width,"compact factors or complete projected spectrum differ");
  const auto u=Dense(s,result.u),vh=Dense(s,result.vh);
  long double error=0,residual=0,tail=0;
  for(S k=0;k<width;++k){
    Check(std::abs(result.singular_values[k]-double(width-k))<1e-10,"analytic spectrum mismatch");
    if(k>=keep)tail+=(width-k)*(width-k);
  }
  for(S j=0;j<n;++j)for(S i=0;i<width;++i){
    C value{};
    for(S k=0;k<keep;++k)value+=u[i+width*k]*static_cast<long double>(result.singular_values[k])*vh[k+keep*j];
    error+=std::norm(value-Entry(i,j,width,keep));
    residual+=std::norm(value-Entry(i,j,width,width));
  }
  Check(std::sqrt(error)<1e-10L&&std::abs(residual-tail)<1e-10L,"retained reconstruction or discarded weight mismatch");
  if(!s.logical_rank())std::printf("SAM_PROJECTED_CORE_CASE mode=%s width=%zu participants=%llu retained_error=%.12g residual_weight=%.12g expected_tail=%.12g\n",
      mode?mode:"unset",width,static_cast<unsigned long long>(total),double(std::sqrt(error)),double(residual),double(tail));
}
void WorkspaceBoundary(const p::ScalapackNativeGemm& s){
  constexpr S width=17,tile=2;
  const auto comm=s.borrowed_communicator();
  // Query the production retry width with scalar placeholders under this
  // tiny ledger. Neither provider may allocate the projected matrix.
  const auto before=s.ledger()->resident_bytes(),work_before=s.ledger()->workspace_bytes();
  const ex::ZnProjectedCoreSettings subset{true,false,2,{1,2}};
  const auto planned=ex::QueryZnProjectedSubgroupMemory(s,width,3,tile,subset);
  Check(planned.workspace>0&&(planned.resident>0)==(s.logical_rank()<2),
      "subgroup memory query did not follow participant geometry");
  Check(before==s.ledger()->resident_bytes()&&work_before==s.ledger()->workspace_bytes(),
      "subgroup query leaked reservations");
  // Only selected parent rank zero overflows while planning compact storage.
  // Every parent must reject before another child enters the collective
  // workspace query, including the excluded parent ranks.
  bool asymmetric_rejected=false;
  try{(void)ex::QueryZnProjectedSubgroupMemory(s,width,
      s.logical_rank()==0?std::numeric_limits<S>::max():S{3},tile,subset);}
  catch(const std::exception&){asymmetric_rejected=true;}
  Check(asymmetric_rejected&&before==s.ledger()->resident_bytes()&&work_before==s.ledger()->workspace_bytes(),
      "asymmetric subgroup planning failure did not coordinate or leaked reservations");
  if(!s.logical_rank())std::puts("SAM_PROJECTED_CORE_ASYMMETRIC_PLAN_REJECTION PASS");
  const auto route_cap=5*s.logical_size()*sizeof(int)+
      (s.logical_size()+1)*p::kNativeCoreSvdRouteEntryBytes*(p::kNativeCoreSvdRouteFrameElements/2);
  const auto limited=ex::QueryZnProjectedSubgroupMemory(s,width,3,tile,subset,route_cap);
  Check(limited.admitted&&limited.operation_workspace<=route_cap&&limited.workspace>route_cap,
      "subgroup order was charged to operation cap or route frame did not shrink");
  Check(p::PlanNativeCoreRouteWorkspace(s.logical_size(),route_cap).frame_elements==
      p::kNativeCoreSvdRouteFrameElements/2,"query and actual route use different frame plan");
  constexpr S retry_width=9831;
  Check(p::QueryNativeSingletonSquareSvdWorkspace(retry_width)>5*retry_width*retry_width*sizeof(double),
      "large owner workspace query rejected or too small");
  Check(p::QueryNativeDistributedSquareSvdWorkspace(s,retry_width,64)>0,
      "large group workspace query rejected");
  Check(before==s.ledger()->resident_bytes()&&work_before==s.ledger()->workspace_bytes(),
      "large projected query left ledger allocations");
  const std::uint64_t local=p::QueryNativeDistributedSquareSvdWorkspace(s,width,tile);
  std::uint64_t limit=0;
  Check(MPI_Allreduce(&local,&limit,1,MPI_UINT64_T,MPI_MAX,comm)==MPI_SUCCESS&&limit>1,
      "workspace query failed");
  auto a=ex::AllocateCollective(s,{width,width},tile);
  Entries(s,a,[](S i,S j,auto& z){z={i==j?double(i+1):0.,0.};});
  const auto resident=s.ledger()->resident_bytes(),workspace=s.ledger()->workspace_bytes();
  bool owner_rejected=false;
  try{(void)ex::ProjectedOwnerCore(s,a,3,width*width*sizeof(p::ScalapackComplex128));}
  catch(const std::runtime_error&){owner_rejected=true;}
  Check(owner_rejected&&s.ledger()->resident_bytes()==resident&&s.ledger()->workspace_bytes()==workspace,
      "owner with insufficient LAPACK workspace succeeded or leaked a reservation");
  bool rejected=false;
  try{(void)p::FactorizeScalapackNativeSvdConsuming(s,a,3,limit-1);}
  catch(const sam::local::LocalInputError&){rejected=true;}
  Check(rejected&&s.ledger()->resident_bytes()==resident&&s.ledger()->workspace_bytes()==workspace,
      "sub-budget distributed SVD succeeded or leaked a reservation");
  auto f=p::FactorizeScalapackNativeSvdConsuming(s,a,3,limit);
  Check(f.singular_values.size()==width&&std::abs(f.singular_values[0]-width)<1e-10,
      "exactly admitted workspace failed");
  p::NativeCoreSvdLayout child;child.ranks=2;child.grid={1,2};child.tile=tile;
  Entries(s,a,[](S i,S j,auto& z){z={i==j?double(i+1):0.,0.};});
  const auto limited_result=p::FactorizeScalapackNativeBalancedSvdConsuming(s,a,3,route_cap,&child);
  Check(limited_result.singular_values.size()==width&&std::abs(limited_result.singular_values[0]-width)<1e-10,
      "admitted reduced-frame subgroup SVD failed");
  const auto failed_resident=s.ledger()->resident_bytes(),failed_work=s.ledger()->workspace_bytes();
  rejected=false;
  try{(void)p::FactorizeScalapackNativeBalancedSvdConsuming(s,a,3,1,&child);}
  catch(const sam::local::LocalInputError&){rejected=true;}
  Check(rejected&&s.ledger()->resident_bytes()==failed_resident&&s.ledger()->workspace_bytes()==failed_work,
      "subgroup with insufficient route workspace succeeded or leaked reservations");
  if(!s.logical_rank())std::printf("SAM_PROJECTED_CORE_WORKSPACE exact_bytes=%llu one_byte_short_rejected=1\n",
      static_cast<unsigned long long>(limit));
}
}  // namespace
int main(int argc,char** argv){
  int provided=0;MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
  try{
    int ranks=0,rank=0;MPI_Comm_size(MPI_COMM_WORLD,&ranks);MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    Check(provided>=MPI_THREAD_FUNNELED&&ranks==4,"requires four ranks and MPI_THREAD_FUNNELED");
    auto ledger=sam::local::MemoryLedger::Create({budget,budget,2*budget});
    {
      auto assembly=p::BuildScalapackNativeGemmForAssembly(MPI_COMM_WORLD,{2,2},{3,2,1,0},ledger,4096);
      auto s=assembly.TakeBackend();
      Set("SAM_ZN_PARTIAL_TRACE","1");
      Run(s,nullptr,8,3,1);
      Run(s,"owner",8,3,1);
      Run(s,"group",8,3,4);
      Run(s,"group",2,1,1);
      Run(s,"group",10,3,2,2,1,2,3);
      Run(s,"group",10,3,2,2,2,1,3);
      Run(s,"group",10,3,3,3,1,3,3);
      Set("SAM_ZN_PROJECTED_CORE_RANKS",nullptr);
      Set("SAM_ZN_PROJECTED_CORE_ROWS",nullptr);
      Set("SAM_ZN_PROJECTED_CORE_COLUMNS",nullptr);
      WorkspaceBoundary(s);
    }
    Check(!ledger->resident_bytes()&&!ledger->workspace_bytes(),"projected core leaked ledger reservations");
    if(!rank)std::puts("SAM_PROJECTED_CORE_CONTROL PASS");
    return MPI_Finalize();
  }catch(const std::exception& e){
    std::fprintf(stderr,"SAM_PROJECTED_CORE_CONTROL FAIL %s\n",e.what());MPI_Abort(MPI_COMM_WORLD,2);return 2;
  }
}
