// Development-only controls for the selected shared solver and its consumers.
#include "platform/sector_parallel/sector_parallel_runtime.h"
#include "local/zn_retained_acceptance.h"
#include "sam_lingsheng/thread_policy.h"
#include "candidate_control.h"
#include "norm_control.h"
#include <cstdio>
#include <numeric>

namespace {
namespace p=sam::platform;namespace ex=p::experimental;namespace loc=sam::local;
using S=std::size_t;
void Require(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
template<class F> void Reject(MPI_Comm comm,F f){
  bool rejected=false;try{ex::OwnerPhase(comm,f);}catch(const std::exception&){rejected=true;}
  int local=rejected,all=0;MPI_Allreduce(&local,&all,1,MPI_INT,MPI_MIN,comm);
  Require(all,"expected collective rejection missing");
}
void Diagnostics(MPI_Comm comm){
  int rank=0;MPI_Comm_rank(comm,&rank);
  const auto good=[](const std::vector<double>& r,const std::vector<double>& a,bool fast,bool boundary){
    return loc::RequireZnRetainedCandidate(r,a,1,1,fast,5e-4,boundary,5e-4);
  };
  // Reproduce why inspecting only finite summaries used to miss a raw NaN.
  const auto old=loc::CheckZnRetainedResidual({NAN},{0},1,1);
  Require(!old.accepted&&std::isfinite(old.maximum_relative),"legacy regression trigger missing");
  ex::OwnerPhase(comm,[&]{
    Require(good({1e-13},{1e-13},false,false).accepted,"legacy valid result rejected");
    Require(!good({1e-4},{1e-4},true,false).accepted,"fast override did not preserve diagnostic");
    Require(!good({1e-4},{1e-4},false,true).accepted,"boundary override did not preserve diagnostic");
  });
  Reject(comm,[&]{good({1e-4},{1e-4},false,false);});
  for(bool fast:{false,true})for(int variant=0;variant<8;++variant){
    std::vector<double> r{1e-4},a{1e-4};long double weight=1;
    if(!rank)switch(variant){
      case 0:r[0]=NAN;break;case 1:a[0]=INFINITY;break;
      case 2:r[0]=-1;break;case 3:a[0]=-1;break;
      case 4:r.clear();break;case 5:a.clear();break;
      case 6:weight=NAN;break;case 7:weight=0;break;
    }
    Reject(comm,[&]{loc::RequireZnRetainedCandidate(r,a,1,weight,fast,5e-4,!fast,5e-4);});
  }
  for(double bad:std::array<double,3>{-1.,std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()})Reject(comm,[&]{
    loc::RequireZnRetainedCandidate({1e-4},{1e-4},1,1,true,rank?5e-4:bad,false,0);
  });
  if(!rank)std::printf("CONSUMER_DIAGNOSTIC_CONTROL PASS raw_invalid=16 invalid_bound=3 legacy_regression=1\n");
}
void Metadata(MPI_Comm comm){
  int rank=0;MPI_Comm_rank(comm,&rank);
  for(S n:{S{1},S{2},S{14}}){
    const S bytes=ex::ZnBoundaryMetadataBytes(n);
    Require(bytes==n*(sizeof(loc::ZnBoundarySectorEvidence)+14*sizeof(long double)),"metadata formula differs");
    ex::ZnRetryMemory batch;batch.workspace=bytes;
    loc::MemoryHeadroom headroom{0,bytes,bytes};
    Require(bool(ex::AgreeZnRetryHeadroom(comm,batch,headroom).cache_workspace),"exact metadata budget rejected");
    if(!rank)--headroom.available_workspace_bytes;
    Require(!ex::AgreeZnRetryHeadroom(comm,batch,headroom).cache_workspace,"one deficient rank admitted");
    auto ledger=loc::MemoryLedger::Create({0,bytes,bytes});
    {auto reservation=ledger->ReserveWorkspace(bytes);Require(ledger->workspace_bytes()==bytes,"metadata ledger mismatch");}
    Require(ledger->workspace_bytes()==0,"metadata ledger not released");
  }
  Reject(comm,[&]{ex::ZnBoundaryMetadataBytes(std::numeric_limits<S>::max());});
  if(!rank)std::printf("CANDIDATE_METADATA_CONTROL PASS exact=1 deficient_rank=1 overflow=1 ledger_released=1\n");
}
std::vector<p::ScalapackComplex128> Gather(const p::ScalapackNativeGemm& s,const p::NativeGemmMatrixView& a){
  std::vector<p::ScalapackComplex128> local(a.shape[0]*a.shape[1]),full(local.size());
  const auto layout=s.LocalLayout(a.global_shape,a.tile);
  for(S j=0;j<layout.local_columns;++j)for(S i=0;i<layout.local_rows;++i){
    const S row=ex::GlobalIndex(i,layout.process_row,s.grid()[0],a.tile),col=ex::GlobalIndex(j,layout.process_column,s.grid()[1],a.tile);
    local[row+col*a.shape[0]]=a.data[i+j*a.leading_dimension];
  }
  Require(MPI_Allreduce(local.data(),full.data(),int(2*full.size()),MPI_DOUBLE,MPI_SUM,s.borrowed_communicator())==MPI_SUCCESS,"small independent gather failed");
  return full;
}
void PublicConsumer(MPI_Comm comm,bool grouped,bool finite_tail){
  int rank=0;MPI_Comm_rank(comm,&rank);constexpr S budget=S{256}<<20;
  // The production randomized path requires min(m,n)>=2048.
  constexpr S rows=2051,columns=2049;
  auto ledger=loc::MemoryLedger::Create({budget,budget,2*budget});double max_error=0;
  {
    auto assembly=p::BuildScalapackNativeGemmForAssembly(comm,{2,2},{0,1,2,3},ledger,4096);
    auto session=assembly.TakeBackend();
    std::vector<p::NativeGemmMatrixView> input(2);
    for(auto& a:input){
      a=ex::AllocateCollective(session,{rows,columns},32);
      candidate_control::Fill(session,a,[&](S i,S j,auto& z){
        const double values[]{1,finite_tail?.02:1e-6,finite_tail?.01:5e-7,finite_tail?.001:1e-7};
        z={i==j&&j<4?values[j]:0.,0.};
      });
    }
    loc::ZnTruncationConfig config;config.dmax=2;config.trunc_tol=1e-10;
    p::detail::SectorGroupRequest groups;groups.count=grouped?2:1;
    const auto result=p::detail::FactorizeScalapackZnConfiguredSvdConsuming(
        session,input,config,budget,false,true,groups,true,p::NativeWideSvdRoute::kNativeLq);
    Require(result.partial_svd_used&&result.partial_fallback_reason.empty()&&result.truncation.retained_rank==2,"consumer path was not partial rank two");
    for(const auto& sector:result.sectors){
      Require(!sector.spectrum_complete&&sector.retained_rank==1&&sector.lambda.size()==1,"unexpected consumer sector rank");
      const auto u=Gather(session,sector.u),v=Gather(session,sector.vh);
      for(S i=0;i<rows;++i)for(S j=0;j<columns;++j){
        const auto x=u[i],y=v[j];const double scale=sector.lambda[0];
        const double re=scale*(x.real*y.real-x.imag*y.imag),im=scale*(x.real*y.imag+x.imag*y.real);
        max_error=std::max(max_error,std::hypot(re-(i==0&&j==0?1.:0.),im));
      }
    }
    ex::OwnerPhase(comm,[&]{Require(max_error<1e-10,"exported same-chi matrix differs from independent analytic answer");});
  }
  Require(!ledger->resident_bytes()&&!ledger->workspace_bytes(),"public consumer leaked ledger");
  if(!rank)std::printf("PUBLIC_CONSUMER_CONTROL PASS grouped=%d finite_tail=%d max_matrix_error=%.17g ledger_released=1\n",int(grouped),int(finite_tail),max_error);
}
}
int main(int argc,char** argv){
  int provided=0;if(MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided)!=MPI_SUCCESS)return 2;
  try{
    int size=0,rank=0;MPI_Comm_size(MPI_COMM_WORLD,&size);MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    Require(size==4&&provided>=MPI_THREAD_FUNNELED,"integration requires R4 FUNNELED");
    const auto threads=sam::lingsheng::ApplyThreadPolicy(sam::lingsheng::BlasThreadApi::kKml,8);
    Require(threads->applied_threads()==8,"thread policy differs");
    Diagnostics(MPI_COMM_WORLD);Metadata(MPI_COMM_WORLD);
    candidate_control::Run(false,MPI_COMM_WORLD);candidate_control::Run(true,MPI_COMM_WORLD);
    // Explicit initial effort exercises the current extra-argument/metadata path.
    setenv("SAM_ZN_SVD_BENCHMARK_NO_COMPLETE","1",1);
    setenv("SAM_ZN_SVD_INITIAL_PREFIX","2",1);setenv("SAM_ZN_SVD_INITIAL_WIDTH","8",1);
    setenv("SAM_ZN_SVD_INITIAL_POWERS","2",1);
    for(bool grouped:{false,true})for(bool tail:{false,true})PublicConsumer(MPI_COMM_WORLD,grouped,tail);
    if(!rank)std::printf("MAINLINE_CERTIFICATE_INTEGRATION PASS\n");
    MPI_Finalize();return 0;
  }catch(const std::exception& e){std::fprintf(stderr,"MAINLINE_CERTIFICATE_INTEGRATION_FAILED %s\n",e.what());MPI_Abort(MPI_COMM_WORLD,2);return 2;}
}
