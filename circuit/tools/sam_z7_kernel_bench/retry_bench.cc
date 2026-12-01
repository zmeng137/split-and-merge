#include "platform/sector_parallel/precision_compare.h"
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

J Distance(const ScalapackNativeGemm& s,NativeSvdResult a,NativeSvdResult b,S kept){
 a.u.shape[1]=kept;a.vh.shape[0]=kept;b.u.shape[1]=kept;b.vh.shape[0]=kept;
 auto aa=precision_check::Inner(s,a,a,kept,kept),bb=precision_check::Inner(s,b,b,kept,kept),ab=precision_check::Inner(s,a,b,kept,kept);
 long double overlap=std::hypot(ab.real,ab.imag)/std::sqrt(aa.real*bb.real);
 double distance=double(std::sqrt(std::max(0.L,2-2*overlap))),sigma=0;
 for(S i=0;i<kept;++i)sigma=std::max(sigma,std::abs(a.singular_values[i]-b.singular_values[i])/std::max(a.singular_values[i],1e-300));
 Check(std::isfinite(distance)&&overlap<=1+1e-10L&&distance<2e-5,"retained factor distance failed");
 return {{"phase_aligned_distance",distance},{"relative_singular_max",sigma},{"overlap",double(overlap)},{"distance_resolution_note","factored inner products have a cancellation floor near 1e-8"}};
}
int main(int argc,char**argv){
 int provided,rank,size;MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);
 try{Check(argc==4&&provided>=MPI_THREAD_FUNNELED,"input output threads required");
  {S nt=std::stoul(argv[3]);auto threads=sam::lingsheng::ApplyThreadPolicy(sam::lingsheng::BlasThreadApi::kKml,nt);
   std::array<S,2> grid{16,16};Check(size==256,"16-node real fixture required");
   auto ledger=sam::local::MemoryLedger::Create({S{8}<<30,S{8}<<30,S{12}<<30});std::vector<S> order(size);std::iota(order.begin(),order.end(),0);
   auto assembly=BuildScalapackNativeGemmForAssembly(MPI_COMM_WORLD,grid,order,ledger,1U<<20);auto s=assembly.TakeBackend();
   auto a=LoadReal(s,argv[1]);auto before=Fingerprint(s,a);
   J out{{"schema","sam.z7.retry_reuse.v1"},{"nodes",16},{"ranks",256},{"threads",nt},{"grid",grid},{"shape",a.shape},{"cases",J::array()}};
   experimental::PartialSvdRangeCache cache,reference_cache;
   auto solve=[&](const std::string& name,S keep,S powers,std::uint64_t seed,experimental::PartialSvdRangeCache* state){
    StartCounters();MPI_Barrier(MPI_COMM_WORLD);double begin=MPI_Wtime();
    auto v=experimental::RandomizedSvd(s,a,keep,keep,powers,S{8}<<30,seed,false,true,true,state);
    double elapsed=MPI_Wtime()-begin,seconds=0;MPI_Allreduce(&elapsed,&seconds,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    auto c=EndCounters(MPI_COMM_WORLD);auto check=sam::local::CheckZnRetainedResidual(v.relative_triplet_residual,v.absolute_triplet_residual,147,v.total_weight);
    out["cases"].push_back({{"name",name},{"seconds",seconds},{"powers",powers},{"reused_powers",v.reused_power_steps},{"stages",v.stage_seconds},{"counters",c},{"residual_accepted",check.accepted},{"normalized_residual",check.normalized_frobenius}});
    if(powers>=8)Check(check.accepted,"retained residual rejected");
    if(!rank){Write(std::string(argv[2])+"."+name,out);std::cout<<name<<" "<<seconds<<std::endl;}
    return v;
   };
   auto first=solve("initial8",256,8,experimental::Mix(20261108),&cache);first={};
   auto reused=solve("continued12",256,12,experimental::Mix(20261109),&cache);
   Check(reused.reused_power_steps==8,"range not reused");cache={};
   auto fresh=solve("fresh12_same_seed",256,12,experimental::Mix(20261108),&reference_cache);
   out["same_seed_comparison"]=Distance(s,fresh.factors,reused.factors,147);
   Check(out["same_seed_comparison"]["relative_singular_max"].get<double>()<1e-10,"continuation differs from same-seed fresh solve");
   fresh={};reference_cache={};
   auto old=solve("legacy12_new_seed",256,12,experimental::Mix(20261109),nullptr);
   out["old_policy_comparison"]=Distance(s,old.factors,reused.factors,147);old={};reused={};
   // Width change and lower iteration count must reject a prior cached range.
   auto short_run=solve("cache_setup",256,0,experimental::Mix(15),&cache);short_run={};
   auto wider=solve("changed_width",320,0,experimental::Mix(16),&cache);
   Check(wider.reused_power_steps==0&&cache.width==640,"width mismatch reused stale range");wider={};cache={};
   Check(Fingerprint(s,a)==before,"input modified");out["input_unchanged"]=true;out["status"]="PASS";
   if(!rank)Write(argv[2],out);
  }MPI_Finalize();return 0;
 }catch(const std::exception& e){std::cerr<<"RETRY_ERROR rank="<<rank<<" "<<e.what()<<std::endl;MPI_Abort(MPI_COMM_WORLD,2);return 2;}
}
