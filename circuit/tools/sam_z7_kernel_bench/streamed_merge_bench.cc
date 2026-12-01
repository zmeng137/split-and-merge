#include "platform/sector_parallel/scaling_matrix_io.h"
#include "platform/scalapack_zn_tensor.h"
#include "sam_lingsheng/thread_policy.h"
#include "benchmark/factor_stage_profile.h"
#include <iomanip>
#include <iostream>
#include <sstream>
using namespace sam_scaling;
namespace bmk=sam::benchmark;
void Noop(void*,const char*) noexcept {}
void StartCounters(){bmk::factor_stage_counters={};bmk::factor_stage_observer.publish=Noop;}
J EndCounters(MPI_Comm comm){
 bmk::factor_stage_observer.publish=nullptr;J out=J::object();int size;MPI_Comm_size(comm,&size);
 for(S i=0;i<bmk::kFactorStageNames.size();++i){
  auto c=bmk::factor_stage_counters[i];double value=c.nanoseconds*1e-9,lo=0,hi=0,sum=0;
  std::uint64_t calls=c.calls,cmin=0,cmax=0;
  MPI_Allreduce(&value,&lo,1,MPI_DOUBLE,MPI_MIN,comm);MPI_Allreduce(&value,&hi,1,MPI_DOUBLE,MPI_MAX,comm);MPI_Allreduce(&value,&sum,1,MPI_DOUBLE,MPI_SUM,comm);
  MPI_Allreduce(&calls,&cmin,1,MPI_UINT64_T,MPI_MIN,comm);MPI_Allreduce(&calls,&cmax,1,MPI_UINT64_T,MPI_MAX,comm);
  if(cmax)out[bmk::kFactorStageNames[i]]={{"seconds_min",lo},{"seconds_max",hi},{"seconds_mean",sum/size},{"calls_min",cmin},{"calls_max",cmax}};
 }return out;
}
NativeGemmMatrixView LoadReal(const ScalapackNativeGemm& s,const fs::path& input){
 auto meta=Read(input/"capture.json");Check(meta.at("status")=="PASS"&&meta.at("grid").get<std::array<S,2>>()==s.grid(),"capture/grid mismatch");
 std::ostringstream name;name<<"rank-"<<std::setw(6)<<std::setfill('0')<<s.logical_rank();auto dir=input/name.str();
 for(auto block:Read(dir/"blocks.json")) {
  if(block.at("charge")==0){
  auto file=dir/"q0.bin";Check(sam::Sha256Hex(sam::ComputeFileSha256(file))==block.at("sha256"),"capture checksum mismatch");
  auto a=experimental::AllocateCollective(s,block.at("shape").get<std::array<S,2>>(),block.at("tile"));auto l=s.LocalLayout(a.global_shape,a.tile);
  Check(block.at("local_rows")==l.local_rows&&block.at("local_columns")==l.local_columns,"shard shape mismatch");
  std::ifstream f(file,std::ios::binary);for(S j=0;j<l.local_columns;++j)if(l.local_rows)f.read(reinterpret_cast<char*>(a.data+j*a.leading_dimension),l.local_rows*sizeof(ScalapackComplex128));
  Check(bool(f),"short capture read");return a;
  }
 }
 throw std::runtime_error("missing q0 capture");
}
void Fill(const ScalapackNativeGemm& s,NativeZnTensor& t,std::uint64_t seed){
 for(S q=0;q<t.blocks.size();++q){auto& a=t.blocks[q].matrix;auto l=s.LocalLayout(a.global_shape,a.tile);
  for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i){
   S row=experimental::GlobalIndex(i,l.process_row,s.grid()[0],a.tile),col=experimental::GlobalIndex(j,l.process_column,s.grid()[1],a.tile);
   auto h=experimental::Mix(seed+q*9029947721ULL+row+col*a.shape[0]);a.data[j*a.leading_dimension+i]={(h&1)?0.01:-0.01,(h&2)?0.01:-0.01};
  }
 }
}

J Difference(const ScalapackNativeGemm& s,const NativeZnTwoColumn& a,const NativeZnTwoColumn& b){
 long double error=0,norm=0,total[2]{};double maxerr=0,maxref=0,maxima[2]{};
 for(S q=0;q<a.sectors.size();++q){const auto& x=a.sectors[q].matrix;const auto& y=b.sectors[q].matrix;
  Check(x.shape==y.shape,"merge shape mismatch");if(!x.shape[0]||!x.shape[1])continue;auto l=s.LocalLayout(x.shape,x.tile);
  for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i){
   auto u=x.data[i+j*x.leading_dimension],v=y.data[i+j*y.leading_dimension];
   Check(std::isfinite(v.real)&&std::isfinite(v.imag),"nonfinite merge output");
   const double dr=u.real-v.real,di=u.imag-v.imag;
   error+=static_cast<long double>(dr)*dr+static_cast<long double>(di)*di;
   norm+=static_cast<long double>(u.real)*u.real+static_cast<long double>(u.imag)*u.imag;
   maxerr=std::max(maxerr,std::hypot(dr,di));maxref=std::max(maxref,std::hypot(u.real,u.imag));
  }
 }
 long double local[2]{error,norm};double values[2]{maxerr,maxref};
 MPI_Allreduce(local,total,2,MPI_LONG_DOUBLE,MPI_SUM,s.borrowed_communicator());MPI_Allreduce(values,maxima,2,MPI_DOUBLE,MPI_MAX,s.borrowed_communicator());
 const double rel=std::sqrt(double(total[0]/std::max(total[1],1e-300L)));
 return J{{"relative_frobenius",rel},{"maximum_absolute",maxima[0]},{"maximum_reference",maxima[1]},
  {"pass",rel<5e-13&&maxima[0]<1e-11*std::max(1.,maxima[1])}};
}
int main(int argc,char**argv){
 int provided,rank,size;MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);
 try{Check(argc==5&&provided>=MPI_THREAD_FUNNELED,"mode output grid_rows grid_cols required");
  {auto authority=sam::lingsheng::ApplyThreadPolicy(sam::lingsheng::BlasThreadApi::kKml,16);
   const std::string mode=argv[1];std::array<S,2> grid{std::stoul(argv[3]),std::stoul(argv[4])};Check(grid[0]*grid[1]==S(size),"grid mismatch");
   auto ledger=sam::local::MemoryLedger::Create({S{8}<<30,S{8}<<30,S{12}<<30});std::vector<S> order(size);std::iota(order.begin(),order.end(),0);
   if(mode=="edge")std::reverse(order.begin(),order.end());
   auto assembly=BuildScalapackNativeGemmForAssembly(MPI_COMM_WORLD,grid,order,ledger,1U<<20);auto s=assembly.TakeBackend();
   sam::symmetry::ZnColumnBasis basis(7);
   std::vector<S> ld=mode=="large"?std::vector<S>{586,585,585,585,585,585,585}:std::vector<S>{51,23,0,30,73,40,39};
   auto mid=mode=="large"?ld:std::vector<S>{44,0,51,30,63,34,34};auto rd=mode=="large"?ld:std::vector<S>{23,61,42,0,65,39,47};
   sam::symmetry::ZnTensorLayout ll(basis,sam::symmetry::ZnChargeSpace(ld),sam::symmetry::ZnChargeSpace(mid)),rr(basis,sam::symmetry::ZnChargeSpace(mid),sam::symmetry::ZnChargeSpace(rd));
   auto left=AllocateScalapackZnTensor(s,ll,32),right=AllocateScalapackZnTensor(s,rr,32);Fill(s,left,722123);Fill(s,right,439923);
   std::vector<J> identities;for(auto* t:{&left,&right})for(const auto& b:t->blocks)identities.push_back(Fingerprint(s,b.matrix));
   J out{{"schema","sam.z7.merge_optimization.v1"},{"mode",mode},{"nodes",size/16},{"ranks",size},{"threads",16},{"grid",grid},{"reversed_rank_order",mode=="edge"},{"cases",J::array()}};
   NativeZnTwoColumn reference;double baseline=0;
   const std::vector<std::string> cases=mode=="edge"?std::vector<std::string>{"baseline","panels","streamed","budget_fallback"}:std::vector<std::string>{"baseline","panels"};
   for(const auto& name:cases){
    setenv("SAM_ZN_MERGE_PANELS",name=="baseline"?"0":"1",1);setenv("SAM_ZN_MERGE_PANEL_BYTES",name=="budget_fallback"?"1":"536870912",1);
    setenv("SAM_ZN_MERGE_PANEL_K",name=="streamed"?"8":"8192",1);
    NativeZnTensorOptions opts;opts.tile=32;opts.frame_elements=16384;opts.factor_workspace_limit_bytes=S{8}<<30;
    NativeZnMergeRoute route;StartCounters();MPI_Barrier(MPI_COMM_WORLD);double begin=MPI_Wtime();
    auto candidate=MergeScalapackZnTensors(s,left,right,opts,route);
    double elapsed=MPI_Wtime()-begin,maximum;MPI_Allreduce(&elapsed,&maximum,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    J record{{"name",name},{"seconds",maximum},{"route",int(route)},{"counters",EndCounters(MPI_COMM_WORLD)}};
    if(name=="baseline"){baseline=maximum;reference=std::move(candidate);record["comparison"]=Difference(s,reference,reference);}
    else record["comparison"]=Difference(s,reference,candidate);
    Check(record["comparison"]["pass"].get<bool>(),"merge numerical mismatch");
    Check(route==((name=="panels"||name=="streamed")?NativeZnMergeRoute::kReplicatedPanels:NativeZnMergeRoute::kDistributedPblas),"unexpected merge route");
    record["speedup"]=baseline/maximum;out["cases"].push_back(record);
    if(!rank){Write(std::string(argv[2])+"."+name,record);std::cout<<"MERGE_CASE "<<name<<" "<<maximum<<std::endl;}
   }
   S n=0;for(auto* t:{&left,&right})for(const auto& b:t->blocks)Check(Fingerprint(s,b.matrix)==identities[n++],"merge changed input");
   out["status"]="PASS";out["input_unchanged"]=true;if(!rank)Write(argv[2],out);
  }MPI_Finalize();return 0;
 }catch(const std::exception& e){std::cerr<<"MERGE_ERROR rank="<<rank<<" "<<e.what()<<std::endl;MPI_Abort(MPI_COMM_WORLD,2);return 2;}
}
