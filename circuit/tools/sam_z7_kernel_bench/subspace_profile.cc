#include "tools/sam_z7_kernel_bench/subspace_profile.h"
#include "platform/scalapack_lp64_abi.h"
#include <json.hpp>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <sys/resource.h>

namespace sam_subspace_profile {
thread_local State state;
static const char* phase_names[]={"allocate_z","gemm_ah_q","release_q","qr_z","release_z_and_r","allocate_y","gemm_a_v","release_v","qr_y","release_y_and_r"};
static const char* qr_names[]={"sam_wrapper","pzgeqrf","pzungqr","pzgemr2d","pzgeqrf_query","pzungqr_query"};
const char* mpi_names[]={"Allreduce","Bcast","Reduce","Barrier","Send","Recv","Sendrecv","Isend","Irecv","Wait","Waitall","Waitany","Test","Testall","Probe","Iprobe","Allgather","Allgatherv","Alltoall","Alltoallv","Gather","Gatherv","Scatter","Scatterv","Ibcast","Ireduce","Rsend","Waitsome","Pack","Unpack","Win_allocate_shared","Win_free","Win_shared_query"};
static void Noop(void*,const char*) noexcept {}
Run::Run(const sam::platform::ScalapackNativeGemm& s,const sam::platform::NativeGemmMatrixView& a,
         std::size_t width,std::size_t first,std::size_t last)
    :session_(s),shape_(a.shape),width_(width),first_(first),last_(last) {
  const auto* path=std::getenv("SAM_SUBSPACE_PROFILE_ROOT");enabled_=path&&*path;
  if(!enabled_)return;
  if(state.active)throw std::runtime_error("nested subspace profile");
  state=State{};
  observer_=sam::benchmark::factor_stage_observer;
  if(!observer_.publish)sam::benchmark::factor_stage_observer.publish=Noop;
  resident_before_=s.ledger()->resident_bytes();workspace_before_=s.ledger()->workspace_bytes();
  rusage usage{};getrusage(RUSAGE_SELF,&usage);faults_before_=usage.ru_minflt;
  state.active=true;begin_=PMPI_Wtime();
}
Run::~Run(){if(enabled_&&!finished_){state.active=false;sam::benchmark::factor_stage_observer=observer_;}}
void Run::Finish(){
  if(!enabled_||finished_)return;
  const double elapsed=PMPI_Wtime()-begin_;state.active=false;finished_=true;
  sam::benchmark::factor_stage_observer=observer_;
  rusage usage{};getrusage(RUSAGE_SELF,&usage);
  using J=nlohmann::json;
  int world=0;PMPI_Comm_rank(MPI_COMM_WORLD,&world);
  static thread_local unsigned long long invocation=0;
  J result{{"schema","sam.subspace_profile.v2"},{"rank",session_.logical_rank()},
    {"world_rank",world},{"invocation",invocation++},
    {"shape",shape_},{"grid",session_.grid()},{"width",width_},{"first_power",first_},
    {"last_power",last_},{"seconds",elapsed},{"resident_before",resident_before_},
    {"resident_after",session_.ledger()->resident_bytes()},{"workspace_before",workspace_before_},
    {"workspace_after",session_.ledger()->workspace_bytes()},
    {"ledger_lifetime_peak_bytes",session_.ledger()->peak_total_bytes()},
    {"process_lifetime_maxrss_kib",usage.ru_maxrss},{"minor_faults",usage.ru_minflt-faults_before_}};
  double sum=0;
  for(std::size_t i=0;i<phases;++i){const auto& p=state.counts[i];sum+=p.seconds;
    J item{{"seconds",p.seconds},{"calls",p.calls},
      {"net_resident_increase_bytes",p.resident_increase_bytes},{"net_resident_decrease_bytes",p.resident_decrease_bytes}};
    for(std::size_t j=0;j<mpi_kinds;++j)if(p.mpi[j].calls)
      item["mpi"][mpi_names[j]]={{"seconds",p.mpi[j].seconds},{"calls",p.mpi[j].calls},{"declared_payload_bytes",p.mpi[j].payload_bytes}};
    for(std::size_t j=0;j<p.factor_calls.size();++j)if(p.factor_calls[j])
      item["factor"][sam::benchmark::kFactorStageNames[j]]={{"seconds",p.factor_seconds[j]},{"calls",p.factor_calls[j]}};
    if(i==QrZ||i==QrY){
      double library_seconds=0;
      for(std::size_t j=1;j<qr_regions;++j)library_seconds+=p.qr[j].seconds;
      for(std::size_t j=0;j<qr_regions;++j){
        const auto& q=p.qr[j];
        J region{{"seconds",j?q.seconds:p.seconds-library_seconds},{"calls",j?q.calls:p.calls}};
        for(std::size_t k=0;k<mpi_kinds;++k)if(q.mpi[k].calls)
          region["mpi"][mpi_names[k]]={{"seconds",q.mpi[k].seconds},{"calls",q.mpi[k].calls},{"declared_payload_bytes",q.mpi[k].payload_bytes}};
        item["qr_regions"][qr_names[j]]=region;
      }
    }
    result["phases"][phase_names[i]]=item;
  }
  result["outside_phase_seconds"]=elapsed-sum;
  for(std::size_t i=0;i<gemm_.size();++i){const auto& g=gemm_[i];
    result["gemm"][i?"a_v":"ah_q"]={{"preparation_seconds",g.preparation_seconds},
      {"protocol_seconds",g.protocol_seconds},{"finite_seconds",g.finite_seconds},
      {"library_seconds",g.library_seconds},{"calls",g.calls},
      {"protocol_collectives",g.protocol_collectives},{"finite_collectives",g.finite_collectives}};
  }
  std::ostringstream filename;filename<<std::getenv("SAM_SUBSPACE_PROFILE_ROOT")<<"/rank-"<<std::setw(6)<<std::setfill('0')<<world<<".jsonl";
  std::ofstream out(filename.str(),std::ios::app);out<<result.dump()<<'\n';
  if(!out)throw std::runtime_error("cannot write subspace profile");
}
// MPI wall time includes waiting and progress, NOT just wire transfer. Payload
// counters are declared local bytes, not physical network traffic. Only C MPI
// entry points below are intercepted; symbol coverage is audited separately.
template<class F> int Timed(int kind,unsigned long long bytes,F&& f){
  if(!state.active||state.in_mpi)return f();
  state.in_mpi=true;const double begin=PMPI_Wtime();const int rc=f();
  const double elapsed=PMPI_Wtime()-begin;
  auto& p=state.counts[state.phase];auto& c=p.mpi[kind];c.seconds+=elapsed;
  ++c.calls;c.payload_bytes+=bytes;
  if(state.phase==QrZ||state.phase==QrY){
    auto& q=p.qr[state.qr_region].mpi[kind];q.seconds+=elapsed;++q.calls;q.payload_bytes+=bytes;
  }
  state.in_mpi=false;return rc;
}
// Linker --wrap intercepts application calls, including function-pointer calls.
// The vendor routine runs unchanged; its nested MPI calls inherit this region.
// No barrier is added. Queries have their own region and actual call count.
template<class F> void QrTimed(QrRegion region,F&& f){
  if(!state.active||(state.phase!=QrZ&&state.phase!=QrY)){f();return;}
  if(state.qr_region!=Wrapper)throw std::runtime_error("nested QR library profile");
  state.qr_region=region;
  const double begin=PMPI_Wtime();
  f();
  auto& q=state.counts[state.phase].qr[region];q.seconds+=PMPI_Wtime()-begin;++q.calls;
  state.qr_region=Wrapper;
}
unsigned long long Bytes(int count,MPI_Datatype type){
  if(!state.active||count<=0)return 0;
  int size=0;PMPI_Type_size(type,&size);return static_cast<unsigned long long>(count)*size;
}
} // namespace sam_subspace_profile
using Z=sam::platform::ScalapackComplex128;
extern "C" {
void __real_pzgeqrf_(const int*,const int*,Z*,const int*,const int*,const int*,Z*,Z*,const int*,int*);
void __wrap_pzgeqrf_(const int* m,const int* n,Z* a,const int* ia,const int* ja,const int* d,Z* tau,Z* w,const int* lw,int* info){
  sam_subspace_profile::QrTimed(*lw==-1?sam_subspace_profile::GeqrfQuery:sam_subspace_profile::Geqrf,[&]{__real_pzgeqrf_(m,n,a,ia,ja,d,tau,w,lw,info);});
}
void __real_pzungqr_(const int*,const int*,const int*,Z*,const int*,const int*,const int*,const Z*,Z*,const int*,int*);
void __wrap_pzungqr_(const int* m,const int* n,const int* k,Z* a,const int* ia,const int* ja,const int* d,const Z* tau,Z* w,const int* lw,int* info){
  sam_subspace_profile::QrTimed(*lw==-1?sam_subspace_profile::UngqrQuery:sam_subspace_profile::Ungqr,[&]{__real_pzungqr_(m,n,k,a,ia,ja,d,tau,w,lw,info);});
}
void __real_pzgemr2d_(const int*,const int*,const Z*,const int*,const int*,const int*,Z*,const int*,const int*,const int*,const int*);
void __wrap_pzgemr2d_(const int* m,const int* n,const Z* a,const int* ia,const int* ja,const int* da,Z* b,const int* ib,const int* jb,const int* db,const int* ctx){
  sam_subspace_profile::QrTimed(sam_subspace_profile::Gemr2d,[&]{__real_pzgemr2d_(m,n,a,ia,ja,da,b,ib,jb,db,ctx);});
}
}
using sam_subspace_profile::Timed;
using sam_subspace_profile::Bytes;
#define WRAP(N,I,S,A,B) extern "C" int MPI_##N S {return Timed(I,B,[&]{return PMPI_##N A;});}
WRAP(Allreduce,0,(const void* s,void* r,int n,MPI_Datatype t,MPI_Op o,MPI_Comm c),(s,r,n,t,o,c),Bytes(n,t))
WRAP(Bcast,1,(void* b,int n,MPI_Datatype t,int root,MPI_Comm c),(b,n,t,root,c),Bytes(n,t))
WRAP(Reduce,2,(const void* s,void* r,int n,MPI_Datatype t,MPI_Op o,int root,MPI_Comm c),(s,r,n,t,o,root,c),Bytes(n,t))
WRAP(Barrier,3,(MPI_Comm c),(c),0)
WRAP(Send,4,(const void* b,int n,MPI_Datatype t,int peer,int tag,MPI_Comm c),(b,n,t,peer,tag,c),Bytes(n,t))
WRAP(Recv,5,(void* b,int n,MPI_Datatype t,int peer,int tag,MPI_Comm c,MPI_Status* st),(b,n,t,peer,tag,c,st),Bytes(n,t))
WRAP(Sendrecv,6,(const void* s,int sn,MPI_Datatype st,int dest,int stag,void* r,int rn,MPI_Datatype rt,int src,int rtag,MPI_Comm c,MPI_Status* status),(s,sn,st,dest,stag,r,rn,rt,src,rtag,c,status),Bytes(sn,st)+Bytes(rn,rt))
WRAP(Isend,7,(const void* b,int n,MPI_Datatype t,int peer,int tag,MPI_Comm c,MPI_Request* r),(b,n,t,peer,tag,c,r),Bytes(n,t))
WRAP(Irecv,8,(void* b,int n,MPI_Datatype t,int peer,int tag,MPI_Comm c,MPI_Request* r),(b,n,t,peer,tag,c,r),Bytes(n,t))
WRAP(Wait,9,(MPI_Request* r,MPI_Status* s),(r,s),0)
WRAP(Waitall,10,(int n,MPI_Request* r,MPI_Status* s),(n,r,s),0)
WRAP(Waitany,11,(int n,MPI_Request* r,int* index,MPI_Status* s),(n,r,index,s),0)
WRAP(Test,12,(MPI_Request* r,int* flag,MPI_Status* s),(r,flag,s),0)
WRAP(Testall,13,(int n,MPI_Request* r,int* flag,MPI_Status* s),(n,r,flag,s),0)
WRAP(Probe,14,(int source,int tag,MPI_Comm c,MPI_Status* s),(source,tag,c,s),0)
WRAP(Iprobe,15,(int source,int tag,MPI_Comm c,int* flag,MPI_Status* s),(source,tag,c,flag,s),0)
WRAP(Allgather,16,(const void* s,int sn,MPI_Datatype st,void* r,int rn,MPI_Datatype rt,MPI_Comm c),(s,sn,st,r,rn,rt,c),Bytes(sn,st))
WRAP(Allgatherv,17,(const void* s,int sn,MPI_Datatype st,void* r,const int* rn,const int* d,MPI_Datatype rt,MPI_Comm c),(s,sn,st,r,rn,d,rt,c),Bytes(sn,st))
WRAP(Alltoall,18,(const void* s,int sn,MPI_Datatype st,void* r,int rn,MPI_Datatype rt,MPI_Comm c),(s,sn,st,r,rn,rt,c),Bytes(sn,st))
WRAP(Alltoallv,19,(const void* s,const int* sn,const int* sd,MPI_Datatype st,void* r,const int* rn,const int* rd,MPI_Datatype rt,MPI_Comm c),(s,sn,sd,st,r,rn,rd,rt,c),0)
WRAP(Gather,20,(const void* s,int sn,MPI_Datatype st,void* r,int rn,MPI_Datatype rt,int root,MPI_Comm c),(s,sn,st,r,rn,rt,root,c),Bytes(sn,st))
WRAP(Gatherv,21,(const void* s,int sn,MPI_Datatype st,void* r,const int* rn,const int* d,MPI_Datatype rt,int root,MPI_Comm c),(s,sn,st,r,rn,d,rt,root,c),Bytes(sn,st))
WRAP(Scatter,22,(const void* s,int sn,MPI_Datatype st,void* r,int rn,MPI_Datatype rt,int root,MPI_Comm c),(s,sn,st,r,rn,rt,root,c),Bytes(rn,rt))
WRAP(Scatterv,23,(const void* s,const int* sn,const int* d,MPI_Datatype st,void* r,int rn,MPI_Datatype rt,int root,MPI_Comm c),(s,sn,d,st,r,rn,rt,root,c),Bytes(rn,rt))
WRAP(Ibcast,24,(void* b,int n,MPI_Datatype t,int root,MPI_Comm c,MPI_Request* r),(b,n,t,root,c,r),Bytes(n,t))
WRAP(Ireduce,25,(const void* s,void* r,int n,MPI_Datatype t,MPI_Op o,int root,MPI_Comm c,MPI_Request* request),(s,r,n,t,o,root,c,request),Bytes(n,t))
WRAP(Rsend,26,(const void* b,int n,MPI_Datatype t,int peer,int tag,MPI_Comm c),(b,n,t,peer,tag,c),Bytes(n,t))
WRAP(Waitsome,27,(int n,MPI_Request* r,int* outcount,int* indices,MPI_Status* st),(n,r,outcount,indices,st),0)
WRAP(Pack,28,(const void* s,int n,MPI_Datatype t,void* out,int size,int* pos,MPI_Comm c),(s,n,t,out,size,pos,c),Bytes(n,t))
WRAP(Unpack,29,(const void* s,int size,int* pos,void* out,int n,MPI_Datatype t,MPI_Comm c),(s,size,pos,out,n,t,c),Bytes(n,t))
WRAP(Win_allocate_shared,30,(MPI_Aint size,int unit,MPI_Info info,MPI_Comm c,void* base,MPI_Win* win),(size,unit,info,c,base,win),0)
WRAP(Win_free,31,(MPI_Win* win),(win),0)
WRAP(Win_shared_query,32,(MPI_Win win,int rank,MPI_Aint* size,int* unit,void* base),(win,rank,size,unit,base),0)
#undef WRAP
