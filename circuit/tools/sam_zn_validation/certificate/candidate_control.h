// Development-only analytic regression; never linked into the production binary.
#include "platform/zn_adaptive_partial_svd.h"
#include "platform/zn_candidate_certificate.h"
#include "sam_lingsheng/thread_policy.h"
#include <cstdio>
#include <numeric>

namespace candidate_control {
namespace p=sam::platform;
namespace ex=p::experimental;
namespace loc=sam::local;
using S=std::size_t;
void Require(bool v,const char* why){if(!v)throw std::runtime_error(why);}
template<class F> void Fill(const p::ScalapackNativeGemm& s,const p::NativeGemmMatrixView& a,F fn){
  const auto l=s.LocalLayout(a.global_shape,a.tile);
  for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i)
    fn(ex::GlobalIndex(i,l.process_row,s.grid()[0],a.tile),
       ex::GlobalIndex(j,l.process_column,s.grid()[1],a.tile),a.data[j*a.leading_dimension+i]);
}
void Run(bool grouped,MPI_Comm control_comm){
  int rank=0;MPI_Comm_rank(control_comm,&rank);
  constexpr S budget=S{256}<<20;
  auto ledger=loc::MemoryLedger::Create({budget,budget,2*budget});
  double old_bound=0,new_bound=0;
  {
    auto parent_assembly=p::BuildScalapackNativeGemmForAssembly(control_comm,{2,2},{0,1,2,3},ledger,4096);
    auto parent=parent_assembly.TakeBackend();
    MPI_Comm child=MPI_COMM_NULL;
    MPI_Comm_split(control_comm,grouped?rank/2:0,rank,&child);
    {
      const std::array<S,2> grid=grouped?std::array<S,2>{2,1}:std::array<S,2>{2,2};
      const std::vector<S> order=grouped?std::vector<S>{0,1}:std::vector<S>{0,1,2,3};
      auto assembly=p::BuildScalapackNativeGemmForAssembly(child,grid,order,ledger,4096);
      auto owner=assembly.TakeBackend();
      const auto owns=[&](S q){return !grouped||q==S(rank/2);};
      std::vector<p::NativeGemmMatrixView> inputs(2);
      std::vector<ex::PartialSvd> factors(2);
      const std::vector<std::vector<double>> spectra{{1,.02,.01},{1,.02,.01}};
      const std::vector<bool> complete(2,false);
      loc::ZnTruncationConfig cfg;cfg.dmax=2;cfg.trunc_tol=1e-10;
      loc::ZnTruncationDecision decision;
      decision.retained_by_charge={1,1};decision.retained_rank=2;decision.full_rank=130;
      decision.kept_weight=2;decision.total_weight=2*(1+.0004+.0001+.000001);
      for(S q=0;q<2;++q)if(owns(q)){
        // Cross multiple 32-wide panels and include a one-column final panel.
        inputs[q]=ex::AllocateCollective(owner,{67,65},2);
        auto& f=factors[q];f.total_weight=decision.total_weight/2;
        f.factors.u=ex::AllocateCollective(owner,{67,3},2);
        f.factors.vh=ex::AllocateCollective(owner,{3,65},2);
        f.factors.singular_values=spectra[q];
        f.factors.spectrum_lease=std::make_shared<loc::MemoryReservation>(ledger->ReserveResident(3*sizeof(double)));
        Fill(owner,inputs[q],[](S i,S j,auto& z){
          const double values[]{1,.02,.01,.001,0};z={i==j&&j<5?values[j]:0.,0.};});
        Fill(owner,f.factors.u,[](S i,S j,auto& z){z={i==j?1.:0.,0.};});
        Fill(owner,f.factors.vh,[](S i,S j,auto& z){z={i==j?1.:0.,0.};});
      }
      // Analytically exact same-chi answer, despite an unavoidable discarded tail.
      const auto old=ex::CheckZnProbeCandidate(parent,owner,inputs,factors,decision,cfg,1e-3,1,owns);
      Require(!old.accepted&&old.distance_bound>.01,"finite-chi regression no longer reproduces old rejection");
      old_bound=double(old.distance_bound);
      const auto good=ex::CheckZnCandidateBoundary(parent,owner,inputs,factors,complete,spectra,decision,cfg,1e-3,1,owns);
      Require(good.accepted&&good.distance_bound<1e-3,"exact same-chi candidate rejected");
      new_bound=good.distance_bound;
      // Rotation gives an analytic normalized error 2 sin(.01/2) > 1e-3.
      for(S q=0;q<2;++q)if(owns(q))Fill(owner,factors[q].factors.u,[](S i,S j,auto& z){
        z={j==0?(i==0?std::cos(.01):i==4?std::sin(.01):0.):i==j?1.:0.,0.};});
      Require(2*std::sin(.01/2)>1e-3,"bad candidate oracle differs");
      const auto bad=ex::CheckZnCandidateBoundary(parent,owner,inputs,factors,complete,spectra,decision,cfg,1e-3,2,owns);
      Require(!bad.accepted,"wrong retained subspace accepted");
      for(S q=0;q<2;++q)if(owns(q)){
        Fill(owner,factors[q].factors.u,[](S i,S j,auto& z){z={i==j?1.:0.,0.};});
        Fill(owner,inputs[q],[](S i,S j,auto& z){
          const double values[]{1,.02,.01,.001,3};z={i==j&&j<5?values[j]:0.,0.};});
        factors[q].total_weight=decision.total_weight/2+9;
      }
      const auto hidden=ex::CheckZnCandidateBoundary(parent,owner,inputs,factors,complete,spectra,decision,cfg,1e-3,3,owns);
      Require(!hidden.accepted,"unrepresented dominant singular direction accepted");
      if(owns(0))Fill(owner,inputs[0],[](S i,S j,auto& z){
        if(i==0&&j==0)z.real=std::numeric_limits<double>::quiet_NaN();});
      bool nonfinite_rejected=false;
      try{nonfinite_rejected=!ex::CheckZnCandidateBoundary(parent,owner,inputs,factors,complete,
          spectra,decision,cfg,1e-3,4,owns).accepted;}
      catch(const std::exception&){nonfinite_rejected=true;}
      Require(nonfinite_rejected,"rank-local nonfinite input accepted");
    }
    MPI_Comm_free(&child);
  }
  Require(!ledger->resident_bytes()&&!ledger->workspace_bytes(),"candidate certificate leaked memory ledger");
  if(!rank){std::printf("SAM_CANDIDATE_CERTIFICATE_CONTROL PASS grouped=%d exact_same_chi_distance=0 old_bound=%.17g new_bound=%.17g bad_rotation=1 hidden_dominant_tail=1 nonfinite_rejected=1 ledger_released=1\n",int(grouped),old_bound,new_bound);std::fflush(stdout);}
}
}
