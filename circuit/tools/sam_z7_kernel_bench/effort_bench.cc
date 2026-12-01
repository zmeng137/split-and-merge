#include "effort_compare.h"
#include "sam_lingsheng/thread_policy.h"
using namespace sam_scaling;
int main(int argc,char**argv){
  int rank,size,provided;MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
  MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);
  try{Check(argc==3&&provided>=MPI_THREAD_FUNNELED&&size==256,"capture output; 256 ranks required");
    {auto threads=sam::lingsheng::ApplyThreadPolicy(sam::lingsheng::BlasThreadApi::kKml,16);
      auto ledger=sam::local::MemoryLedger::Create({S{8}<<30,S{8}<<30,S{12}<<30});
      std::vector<S> order(size);std::iota(order.begin(),order.end(),0);
      auto assembly=BuildScalapackNativeGemmForAssembly(MPI_COMM_WORLD,{16,16},order,ledger,1U<<20);auto s=assembly.TakeBackend();
      const fs::path root(argv[1]);auto meta=Read(root/"capture.json");
      Check(meta.at("status")=="PASS"&&meta.at("grid").get<std::array<S,2>>()==s.grid(),"capture identity/grid");
      std::ostringstream name;name<<"rank-"<<std::setw(6)<<std::setfill('0')<<s.logical_rank();auto dir=root/name.str();
      std::vector<NativeGemmMatrixView> input(7);
      for(const auto& block:Read(dir/"blocks.json")){
        const S q=block.at("charge");Check(q<7,"bad charge");auto file=dir/("q"+std::to_string(q)+".bin");
        Check(sam::Sha256Hex(sam::ComputeFileSha256(file))==block.at("sha256"),"capture checksum mismatch");
        auto a=experimental::AllocateCollective(s,block.at("shape").get<std::array<S,2>>(),block.at("tile"));
        const auto l=s.LocalLayout(a.global_shape,a.tile);
        Check(block.at("local_rows")==l.local_rows&&block.at("local_columns")==l.local_columns,"capture shard geometry");
        std::ifstream f(file,std::ios::binary);
        for(S j=0;j<l.local_columns;++j)if(l.local_rows)f.read(reinterpret_cast<char*>(a.data+j*a.leading_dimension),l.local_rows*sizeof(ScalapackComplex128));
        Check(bool(f),"short capture read");input[q]=a;
      }
      for(const auto& a:input)Check(a.shape[0]&&a.shape[1],"missing captured sector");
      sam::local::ZnTruncationConfig cfg;cfg.dmax=1024;
      effort_bench::ComparePolicies(s,input,cfg,S{8}<<30,argv[2],1);
    }MPI_Finalize();return 0;
  }catch(const std::exception& e){std::cerr<<"EFFORT_ERROR rank="<<rank<<" "<<e.what()<<std::endl;MPI_Abort(MPI_COMM_WORLD,2);return 2;}
}
