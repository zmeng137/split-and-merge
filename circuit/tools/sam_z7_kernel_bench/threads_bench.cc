#include "scaling_matrix_io.h"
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
int main(int argc,char**argv){
 int provided,rank,size;MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);
 try{Check(argc==7&&provided>=MPI_THREAD_FUNNELED,"mode input output grid_rows grid_cols required");
  {auto threads=sam::lingsheng::ApplyThreadPolicy(sam::lingsheng::BlasThreadApi::kKml,std::stoul(argv[6]));
   std::array<S,2> grid{std::stoul(argv[4]),std::stoul(argv[5])};Check(grid[0]*grid[1]==S(size),"grid mismatch");
   auto ledger=sam::local::MemoryLedger::Create({S{8}<<30,S{8}<<30,S{12}<<30});std::vector<S> order(size);std::iota(order.begin(),order.end(),0);
   auto assembly=BuildScalapackNativeGemmForAssembly(MPI_COMM_WORLD,grid,order,ledger,1U<<20);auto s=assembly.TakeBackend();
   std::string mode=argv[1];J out{{"mode",mode},{"nodes",size/16},{"ranks",size},{"threads",std::stoul(argv[6])},{"grid",grid},{"timing_note","Instrumented one-shot run; counters can be nested and must not be summed indiscriminately. Disk I/O excluded from kernel time."}};
   NativeGemmMatrixView a;S keep,verified;
   if(mode=="real1024"){
    a=LoadReal(s,argv[2]);keep=256;verified=147;
    out["input_scope"]="Verified actual chi1024 final-state-derived q0 matrix; not a full trajectory nor the chi4096 input.";
    out["capture"]=Read(fs::path(argv[2])/"capture.json");
   }else{
    Check(mode=="shape4096","unknown mode");sam::symmetry::ZnColumnBasis basis(7);
    std::vector<S> dims{586,585,585,585,585,585,585};sam::symmetry::ZnChargeSpace bond(dims);
    sam::symmetry::ZnTensorLayout layout(basis,bond,bond);auto left=AllocateScalapackZnTensor(s,layout,32),right=AllocateScalapackZnTensor(s,layout,32);
    Fill(s,left,722123);Fill(s,right,439923);
    NativeZnTensorOptions opts;opts.tile=32;opts.frame_elements=16384;opts.factor_workspace_limit_bytes=S{8}<<30;
    NativeZnMergeRoute route;StartCounters();MPI_Barrier(MPI_COMM_WORLD);double start=MPI_Wtime();
    auto pair=MergeScalapackZnTensors(s,left,right,opts,route);
    double elapsed=MPI_Wtime()-start,maximum;MPI_Allreduce(&elapsed,&maximum,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    out["merge"]={{"seconds",maximum},{"route",int(route)},{"factor_counters",EndCounters(MPI_COMM_WORLD)},{"bond_multiplicities",dims}};
    S products=0;for(const auto& sector:pair.layout->sectors())products+=sector.row_fusions.size()*sector.column_fusions.size();out["merge"]["fusion_product_count"]=products;
    a=pair.sectors[0].matrix;pair={};left={};right={};keep=1024;verified=585;
    out["input_scope"]="Deterministic synthetic Z7 tensor contraction at global chi4096 with production-size charge blocks; arithmetic profiling only, no physical-trajectory accuracy claim.";
    if(!rank)Write(std::string(argv[3])+".merge",out);
   }
   out["shape"]=a.shape;out["fingerprint_before"]=Fingerprint(s,a);
   StartCounters();MPI_Barrier(MPI_COMM_WORLD);double begin=MPI_Wtime();
   auto partial=experimental::RandomizedSvd(s,a,keep,keep,8,S{8}<<30,experimental::Mix(20261108),false,true,true);
   double elapsed=MPI_Wtime()-begin,maximum;MPI_Allreduce(&elapsed,&maximum,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
   auto counters=EndCounters(MPI_COMM_WORLD);
   auto check=sam::local::CheckZnRetainedResidual(partial.relative_triplet_residual,partial.absolute_triplet_residual,verified,partial.total_weight);
   bool finite=std::isfinite(double(partial.total_weight));for(double x:partial.factors.singular_values)finite=finite&&std::isfinite(x)&&x>=0;
   Check(finite&&Fingerprint(s,a)==out["fingerprint_before"],"nonfinite result or modified input");
   out["partial"]={{"seconds",maximum},{"factor_seconds",partial.seconds},{"validation_seconds",partial.validation_seconds},{"stages",partial.stage_seconds},{"factor_counters",counters},{"powers",8},{"keep",keep},{"oversampling",keep},{"verified_prefix",verified},{"residual_accepted",check.accepted},{"relative_residual",check.maximum_relative},{"normalized_residual",check.normalized_frobenius},{"projection_residual_bound",partial.projection_residual_upper},{"weight",double(partial.total_weight)}};
   out["status"]=check.accepted?"PASS":"RESIDUAL_FAILED";Check(check.accepted,"retained residual rejected");
   if(!rank){Write(argv[3],out);std::cout<<"PROFILE_COMPLETE "<<mode<<" seconds="<<maximum<<std::endl;}
  }MPI_Finalize();return 0;
 }catch(const std::exception& e){std::cerr<<"PROFILE_ERROR rank="<<rank<<" "<<e.what()<<std::endl;MPI_Abort(MPI_COMM_WORLD,2);return 2;}
}
