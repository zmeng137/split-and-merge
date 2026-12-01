#include "platform/sector_parallel/sector_parallel_runtime.h"
#include "platform/scalapack_zn_gates.h"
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
 try{Check(argc==5&&size>=112&&provided>=MPI_THREAD_FUNNELED,"mode output grid_rows grid_cols; >=112 ranks");
  {auto authority=sam::lingsheng::ApplyThreadPolicy(sam::lingsheng::BlasThreadApi::kKml,16);
   std::array<S,2> grid{std::stoul(argv[3]),std::stoul(argv[4])};Check(grid[0]*grid[1]==S(size),"grid mismatch");
   auto ledger=sam::local::MemoryLedger::Create({S{16}<<30,S{16}<<30,S{24}<<30});std::vector<S> order(size);std::iota(order.begin(),order.end(),0);
   auto assembly=BuildScalapackNativeGemmForAssembly(MPI_COMM_WORLD,grid,order,ledger,1U<<20);auto s=assembly.TakeBackend();
   sam::symmetry::ZnColumnBasis basis(7);auto physical=sam::symmetry::ZnChargeSpace::Physical(basis);
   std::vector<S> dims{1337,1137,1138,1160,1140,1142,1138},rd{1170,1169,1171,1170,1172,1170,1170};
   sam::symmetry::ZnTwoColumnLayout layout(sam::symmetry::ZnChargeSpace(dims),physical,physical,sam::symmetry::ZnChargeSpace(rd));
   auto source=AllocateScalapackZnTwoColumn(s,layout,32);NativeZnTensor fill;fill.blocks=source.sectors;Fill(s,fill,392894);
   std::vector<NativeGemmMatrixView> input;std::vector<J> fingerprints;
   for(const auto& a:source.sectors){input.push_back(a.matrix);fingerprints.push_back(Fingerprint(s,a.matrix));}
   J out{{"schema","sam.z7.fused_swap_transfer.v1"},{"ranks",size},{"grid",grid},{"cases",J::array()}};
   for(S q=0;q<7;++q)out["sector_shapes"].push_back({layout.sector(q).rows,layout.sector(q).columns});
   out["baseline_frame_elements"]=16384;out["fused_frame_elements"]=4096;out["data_kind"]="synthetic values with actual operation42 shapes";
   sector_parallel::Groups reference(s,7);
   MPI_Barrier(MPI_COMM_WORLD);double start=MPI_Wtime();
   NativeZnGateOptions opts;opts.output_tile=32;opts.route_frame_elements=16384;
   auto swapped=SwapScalapackZnColumns(s,layout,input,layout,opts);reference.Load(swapped.matrices);
   double elapsed=MPI_Wtime()-start,old_wall;MPI_Allreduce(&elapsed,&old_wall,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
   swapped={};sector_parallel::Groups candidate(s,7);MPI_Barrier(MPI_COMM_WORLD);start=MPI_Wtime();candidate.LoadSwapped(input,layout);
   elapsed=MPI_Wtime()-start;double new_wall;MPI_Allreduce(&elapsed,&new_wall,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
   double error=0,maxerr=0;
   for(S q=0;q<7;++q)if(reference.Owns(q)){
    const auto& a=reference.input[q];const auto& b=candidate.input[q];const auto l=reference.local->LocalLayout(a.shape,a.tile);
    for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i){auto x=a.data[i+a.leading_dimension*j],y=b.data[i+b.leading_dimension*j];error=std::max(error,std::hypot(x.real-y.real,x.imag-y.imag));}
   }
   MPI_Allreduce(&error,&maxerr,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);Check(maxerr==0,"fused swap differs from separate permutation and transfer");
   for(S q=0;q<7;++q)Check(Fingerprint(s,input[q])==fingerprints[q],"fused swap changed input");
   out["baseline_seconds"]=old_wall;out["fused_seconds"]=new_wall;out["speedup"]=old_wall/new_wall;out["maximum_absolute_error"]=maxerr;out["status"]="PASS";
   if(!rank){Write(argv[2],out);std::cout<<out.dump()<<std::endl;}
  }MPI_Finalize();return 0;
 }catch(const std::exception& e){std::cerr<<"SWAP_ERROR rank="<<rank<<" "<<e.what()<<std::endl;MPI_Abort(MPI_COMM_WORLD,2);return 2;}
}
