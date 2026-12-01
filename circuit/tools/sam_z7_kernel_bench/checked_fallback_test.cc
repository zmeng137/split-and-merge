#include "platform/sector_parallel/sector_parallel_runtime.h"
#include "sam_lingsheng/thread_policy.h"
#include <iostream>

// One allocated node, 16 MPI ranks. The identity spectrum cannot satisfy the
// missing-prefix check; it must either stop explicitly or finish a full SVD.
// A nearly rank-one matrix independently exercises checked fast acceptance.
using namespace sector_parallel;
int main(int argc,char** argv) {
  int rank=0,size=0,provided=0;
  MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
  MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);
  try {
    Check(argc==2&&size==16&&provided>=MPI_THREAD_FUNNELED,"output path; 16 ranks required");
    {
      auto threads=sam::lingsheng::ApplyThreadPolicy(sam::lingsheng::BlasThreadApi::kKml,1);
      auto ledger=sam::local::MemoryLedger::Create({S{1}<<30,S{2}<<30,S{3}<<30});
      std::vector<S> order(size);std::iota(order.begin(),order.end(),0);
      auto assembly=BuildScalapackNativeGemmForAssembly(MPI_COMM_WORLD,{4,4},order,ledger,1U<<20);
      auto s=assembly.TakeBackend();
      const auto flag=[](const char* name,const char* value){Check(setenv(name,value,1)==0,"set test policy");};
      flag("SAM_ZN_SVD_EARLY_EXIT","1");flag("SAM_ZN_SVD_COMPACT_WIDTH","0");
      flag("SAM_ZN_SVD_BOUNDARY_REFINE","0");flag("SAM_ZN_SVD_CUTOFF_MILLI","1");
      flag("SAM_ZN_PARTIAL_TRACE","1");
      J record{{"schema","sam.z7.checked_fallback_regression.v1"},{"cases",J::array()}};
      sam::local::ZnTruncationConfig cfg;cfg.dmax=8;
      const auto matrix=[&](bool plateau){
        auto a=AllocateCollective(s,{2048,2048},32);const auto l=s.LocalLayout(a.shape,a.tile);
        for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i){
          const S row=GlobalIndex(i,l.process_row,s.grid()[0],a.tile);
          const S col=GlobalIndex(j,l.process_column,s.grid()[1],a.tile);
          a.data[j*a.leading_dimension+i]={row==col?(plateau||row==0?1.:1e-14):0.,0.};
        }
        return a;
      };
      // Parse the actual collective flags, including the legacy implication.
      flag("SAM_ZN_SVD_CHECKED","0");flag("SAM_ZN_SVD_CHECKED_NO_FALLBACK","0");
      Check(!ReadZnCheckedEnabled(MPI_COMM_WORLD,ReadZnCheckedNoFallback(MPI_COMM_WORLD)),"default checked policy changed");
      flag("SAM_ZN_SVD_CHECKED_NO_FALLBACK","1");
      Check(ReadZnCheckedEnabled(MPI_COMM_WORLD,ReadZnCheckedNoFallback(MPI_COMM_WORLD)),"legacy checked implication lost");
      flag("SAM_ZN_SVD_CHECKED","invalid");
      bool rejected=false;
      try{(void)ReadZnCheckedEnabled(MPI_COMM_WORLD,false);}catch(const std::invalid_argument&){rejected=true;}
      Check(rejected,"invalid policy accepted");
      flag("SAM_ZN_SVD_CHECKED",rank==0?"1":"0");rejected=false;
      try{(void)ReadZnCheckedEnabled(MPI_COMM_WORLD,false);}catch(const std::invalid_argument&){rejected=true;}
      Check(rejected,"inconsistent rank policies accepted");

      for(const bool grouped:{false,true})for(int mode=0;mode<5;++mode){
        const bool plateau=mode==1||mode==2||mode==4,no_retry=mode==1;
        cfg.trunc_tol=mode==3?1e-8:(mode==4?0.999:0.);
        const S expected_rank=mode==3?1:(mode==4?3:8);
        flag("SAM_ZN_SVD_CHECKED",no_retry?"0":"1");
        flag("SAM_ZN_SVD_CHECKED_NO_FALLBACK",no_retry?"1":"0");
        Check(ReadZnCheckedCutoffLimit(MPI_COMM_WORLD)==1e-3,"cutoff policy lost");
        std::vector<NativeGemmMatrixView> input{matrix(plateau)};
        const double begin=MPI_Wtime();bool refused=false;AdaptiveZnSvd out;
        try {
          if(grouped){Groups groups(s,1);groups.Load(input);out=FactorizeGroupedZn(s,input,cfg,S{2}<<30,groups,false);}
          else out=FactorizeAdaptiveZn(s,input,cfg,S{2}<<30);
        }catch(const std::runtime_error& e){
          const std::string text(e.what());
          if(!no_retry||(text.find("refusing complete SVD retry")==std::string::npos&&text!="one sector group failed"))throw;
          refused=true;
        }
        Check(refused==no_retry,"full retry refusal policy mismatch");
        J row{{"grouped",grouped},{"input",plateau?"identity":"near_rank_one"},
              {"no_retry",no_retry},{"refused",refused},{"trunc_tol",cfg.trunc_tol},{"expected_rank",expected_rank},{"seconds",MPI_Wtime()-begin}};
        if(!refused){
          Check(out.complete.size()==1&&out.complete[0]==plateau,"wrong partial/full path");
          Check(out.truncation.retained_rank==expected_rank,"global rank/tolerance mismatch");
          Check(std::abs(out.truncation.total_weight-(plateau?2048.L:1.L))<1e-9L,"input norm mismatch");
          Check(std::abs(out.truncation.kept_weight-(plateau?static_cast<long double>(expected_rank):1.L))<1e-9L,"known singular weight mismatch");
          if(plateau)Check(out.attempts[0]>1,"identity did not exercise a full retry");
          else Check(out.fallback_reason.empty(),"checked fast acceptance lost");
          auto original=matrix(plateau);
          const auto residual=ZnReconstructionResidualUpper(s,original,out.sectors[0].factors,expected_rank,out.truncation.total_weight);
          const long double tail=2048.L-expected_rank;
          const long double expected=plateau?std::sqrt(tail):std::sqrt(tail)*1e-14L;
          Check(std::abs(residual-expected)<1e-8L,"known rank-eight reconstruction residual mismatch");
          row["complete"]=out.complete;row["attempts"]=out.attempts;
          row["kept_weight"]=double(out.truncation.kept_weight);row["reconstruction_residual"]=double(residual);
        }
        row["status"]="PASS";record["cases"].push_back(row);
        if(!rank)std::cout<<row.dump()<<std::endl;
      }
      record["status"]="PASS";record["scope"]="synthetic control-flow and known-spectrum regression; not a chi8192 trajectory or performance prediction";
      if(!rank)Write(argv[1],record);
    }
    MPI_Finalize();return 0;
  }catch(const std::exception& e){std::cerr<<"FALLBACK_TEST_ERROR rank="<<rank<<" "<<e.what()<<std::endl;MPI_Abort(MPI_COMM_WORLD,2);return 2;}
}
