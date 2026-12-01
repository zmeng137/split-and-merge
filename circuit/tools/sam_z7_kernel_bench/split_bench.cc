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

J TensorDifference(const ScalapackNativeGemm& s,const NativeZnTensor& a,const NativeZnTensor& b){
 NativeZnTwoColumn x,y;x.sectors=a.blocks;y.sectors=b.blocks;return Difference(s,x,y);
}
int main(int argc,char**argv){
 int provided,rank,size;MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);
 try{Check((argc==5||argc==6)&&provided>=MPI_THREAD_FUNNELED,"mode output grid_rows grid_cols [frame] required");
  {auto authority=sam::lingsheng::ApplyThreadPolicy(sam::lingsheng::BlasThreadApi::kKml,16);
   const std::string mode=argv[1];std::array<S,2> grid{std::stoul(argv[3]),std::stoul(argv[4])};Check(grid[0]*grid[1]==S(size),"grid mismatch");
   auto ledger=sam::local::MemoryLedger::Create({S{8}<<30,S{8}<<30,S{12}<<30});std::vector<S> order(size);std::iota(order.begin(),order.end(),0);
   if(mode=="edge")std::reverse(order.begin(),order.end());
   auto assembly=BuildScalapackNativeGemmForAssembly(MPI_COMM_WORLD,grid,order,ledger,1U<<20);auto s=assembly.TakeBackend();
   sam::symmetry::ZnColumnBasis basis(7);
   std::vector<S> ld=mode=="large"?std::vector<S>{1171,1171,1170,1170,1170,1170,1170}:std::vector<S>{51,23,0,30,73,40,39};
   auto rd=mode=="large"?ld:std::vector<S>{23,61,42,0,65,39,47};
   auto kd=mode=="large"?ld:std::vector<S>{14,0,11,10,13,4,14};
   sam::symmetry::ZnTwoColumnLayout layout(sam::symmetry::ZnChargeSpace(ld),sam::symmetry::ZnChargeSpace::Physical(basis),sam::symmetry::ZnChargeSpace::Physical(basis),sam::symmetry::ZnChargeSpace(rd));
   NativeZnSvdResult factors;factors.sectors.resize(7);NativeZnTensor fill;
   for(S q=0;q<7;++q){auto& f=factors.sectors[q];f.retained_rank=kd[q];if(!kd[q])continue;
    f.u=experimental::AllocateCollective(s,{layout.sector(q).rows,kd[q]},32);f.vh=experimental::AllocateCollective(s,{kd[q],layout.sector(q).columns},32);
    f.spectrum_lease=std::make_shared<sam::local::MemoryReservation>(ledger->ReserveResident(kd[q]*sizeof(double)));
    f.lambda.resize(kd[q]);for(S k=0;k<kd[q];++k)f.lambda[k]=1./double(k+q+1);
    NativeDistributedTensor u,v;u.matrix=f.u;v.matrix=f.vh;fill.blocks.push_back(u);fill.blocks.push_back(v);
   }
   Fill(s,fill,621385);std::vector<J> identities;for(const auto& a:fill.blocks)identities.push_back(Fingerprint(s,a.matrix));
   const S frame=argc==6?std::stoul(argv[5]):4096;Check(frame>0,"frame must be positive");
   J out{{"schema","sam.z7.direct_split_test.v1"},{"mode",mode},{"ranks",size},{"grid",grid},{"frame_elements",frame},{"cases",J::array()}};
   for(auto side:{NativeZnLambdaSide::kLeft,NativeZnLambdaSide::kRight}){
    NativeZnTensorPair reference;
    for(int direct=0;direct<2;++direct){
     setenv("SAM_ZN_SPLIT_DIRECT",direct?"1":"0",1);NativeZnTensorOptions opts;opts.tile=mode=="edge"?16:32;opts.frame_elements=frame;
     StartCounters();MPI_Barrier(MPI_COMM_WORLD);const double start=MPI_Wtime();auto result=SplitScalapackZnSvd(s,layout,factors,side,opts);
     const double seconds=MPI_Wtime()-start;double wall;MPI_Allreduce(&seconds,&wall,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
     J item{{"direct",direct},{"side",side==NativeZnLambdaSide::kLeft?"left":"right"},{"seconds",wall},{"counters",EndCounters(MPI_COMM_WORLD)}};
     if(direct){item["left"]=TensorDifference(s,reference.left,result.left);item["right"]=TensorDifference(s,reference.right,result.right);Check(item["left"]["pass"].get<bool>()&&item["right"]["pass"].get<bool>(),"split mismatch");}
     else reference=std::move(result);
     out["cases"].push_back(item);if(!rank){Write(std::string(argv[2])+"."+(side==NativeZnLambdaSide::kLeft?"left":"right")+(direct?".direct":".legacy"),out);std::cout<<"SPLIT "<<item.dump()<<std::endl;}
    }
   }
   for(S i=0;i<fill.blocks.size();++i)Check(Fingerprint(s,fill.blocks[i].matrix)==identities[i],"changed factor input");
   out["status"]="PASS";out["input_unchanged"]=true;if(!rank)Write(argv[2],out);
  }MPI_Finalize();return 0;
 }catch(const std::exception& e){std::cerr<<"SPLIT_ERROR rank="<<rank<<" "<<e.what()<<std::endl;MPI_Abort(MPI_COMM_WORLD,2);return 2;}
}
