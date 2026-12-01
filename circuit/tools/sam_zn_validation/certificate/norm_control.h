#pragma once
#include "platform/zn_boundary_products.h"
#include <atomic>

namespace certificate_norm_control {
namespace ex=sam::platform::experimental;
namespace b=ex::boundary;
using S=std::size_t;
inline void Run(const sam::platform::ScalapackNativeGemm& session) {
  const auto comm=session.borrowed_communicator();
  const auto Check=[&](bool ok,const char* message){
    ex::OwnerPhase(comm,[&]{if(!ok)throw std::runtime_error(message);});
  };
  // Non-divisible dimensions exercise both block-cyclic tails and empty owners.
  for(const auto shape:{std::array<S,2>{3,1},std::array<S,2>{67,65},std::array<S,2>{1027,1025}}){
    auto a=ex::AllocateCollective(session,{shape[0]+4*session.grid()[0],shape[1]},2);
    for(S at=0;at<a.storage_elements;++at)a.data[at]={std::numeric_limits<double>::quiet_NaN(),0};
    a.shape=a.global_shape=shape;
    const auto layout=session.LocalLayout(shape,2);
    if(shape[0]>1000){
      std::atomic<unsigned> participants{0};
      sam::platform::detail::ForLocalRanges(layout.local_rows*layout.local_columns,
          sam::platform::detail::kLocalScanGrain,[&](S,S,S) noexcept {
#ifdef _OPENMP
            participants.fetch_or(1U<<omp_get_thread_num(),std::memory_order_relaxed);
#else
            participants.fetch_or(1U,std::memory_order_relaxed);
#endif
          });
      Check(participants.load()==255,"large norm scan does not use eight actual threads");
    }
    for(S j=0;j<layout.local_columns;++j)for(S i=0;i<layout.local_rows;++i){
      const S row=ex::GlobalIndex(i,layout.process_row,session.grid()[0],2);
      const S col=ex::GlobalIndex(j,layout.process_column,session.grid()[1],2);
      a.data[j*a.leading_dimension+i]={double(int((row+3*col)%17)-8)/16.,double(int((2*row+col)%13)-6)/32.};
    }
    for(bool adjoint:{false,true}){
      std::vector<double> weights(shape[adjoint?0:1]);
      for(S k=0;k<weights.size();++k)weights[k]=double(k%7+1)/8.;
      long double reference=0;
      for(S j=0;j<shape[1];++j)for(S i=0;i<shape[0];++i){
        const long double re=static_cast<long double>(int((i+3*j)%17)-8)/16;
        const long double im=static_cast<long double>(int((2*i+j)%13)-6)/32;
        const long double w=weights[adjoint?i:j];reference+=(re*re+im*im)*w*w;
      }
      reference=std::sqrt(reference);
      b::OperandNorms norms(session);
      const auto first=norms.Get(a,&weights,adjoint),second=norms.Get(a,&weights,adjoint);
      Check(first==second&&norms.scans()==1,"immutable norm cache did not reuse one measurement");
      Check(first>=reference&&first-reference<=1e-12L*std::max(1.L,reference),"weighted norm envelope misses independent reference");
      const auto unweighted=norms.Get(a);
      Check(unweighted>=first&&norms.scans()==2,"weighted and unweighted cache identities alias");
    }
    // A later certificate must not reuse a norm from before a mutation.
    const auto before=b::NormUpper(session,a);
    for(S j=0;j<layout.local_columns;++j)for(S i=0;i<layout.local_rows;++i){
      auto& z=a.data[j*a.leading_dimension+i];z.real*=2;z.imag*=2;
    }
    b::OperandNorms fresh(session);
    Check(std::abs(fresh.Get(a)-2*before)<1e-12L*std::max(1.L,before),"cache escaped one immutable certificate lifetime");
    if(layout.process_row==0&&layout.process_column==0)a.data[0].real=std::numeric_limits<double>::quiet_NaN();
    bool rejected=false;try{b::OperandNorms invalid(session);invalid.Get(a);}catch(const std::exception&){rejected=true;}
    int local=rejected,all=0;
    Check(MPI_Allreduce(&local,&all,1,MPI_INT,MPI_MIN,comm)==MPI_SUCCESS&&all,"nonfinite norm accepted on a member");
  }
  if(!session.logical_rank())std::fprintf(stdout,"CERTIFICATE_NORM_CONTROL PASS weighted=1 adjoint=1 empty_owner=1 cache_scope=1 nonfinite=1\n");
}
}
