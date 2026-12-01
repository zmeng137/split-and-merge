#include "sector_parallel_benchmark.h"
#include "sam_lingsheng/thread_policy.h"
using namespace sector_parallel;
int main(int argc,char** argv){
 int provided=0,rank=0,size=0;MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);
 try{
  Check(argc==4&&provided>=MPI_THREAD_FUNNELED,"output grid_rows grid_columns required");
  {
   auto policy=sam::lingsheng::ApplyThreadPolicy(sam::lingsheng::BlasThreadApi::kKml,16);
   std::array<S,2> grid{std::stoul(argv[2]),std::stoul(argv[3])};Check(grid[0]*grid[1]==S(size),"grid mismatch");
   auto ledger=sam::local::MemoryLedger::Create({S{8}<<30,S{8}<<30,S{12}<<30});
   std::vector<S> order(size);std::iota(order.begin(),order.end(),0);
   auto assembly=BuildScalapackNativeGemmForAssembly(MPI_COMM_WORLD,grid,order,ledger,1U<<20);auto session=assembly.TakeBackend();
   const S n=2048;sam::local::ZnTruncationConfig cfg;cfg.dmax=128;
   std::vector<NativeGemmMatrixView> input;
   for(S q=0;q<7;++q){
    std::vector<double> values(n);for(S i=0;i<n;++i)values[i]=(1+0.013*q)*std::exp(-0.12*i);
    for(S width=1;width<n;width*=2)for(S base=0;base<n;base+=2*width)for(S j=0;j<width;++j){double a=values[base+j],b=values[base+j+width];values[base+j]=a+b;values[base+j+width]=a-b;}
    auto a=AllocateCollective(session,{n,n},32);auto l=session.LocalLayout(a.global_shape,a.tile);
    for(S j=0;j<l.local_columns;++j){for(S i=0;i<l.local_rows;++i){
     S gi=GlobalIndex(i,l.process_row,session.grid()[0],a.tile),gj=GlobalIndex(j,l.process_column,session.grid()[1],a.tile);
     double angle=.017*(gi+3*q)-.023*(gj+5*q),x=values[gi^gj]/n;
     a.data[j*a.leading_dimension+i]={x*std::cos(angle),x*std::sin(angle)};
    }}input.push_back(std::move(a));
   }
   auto result=Benchmark(session,input,cfg,S{8}<<30,argv[1],"known-spectrum2048-seven-sectors",true);
   Check(result.at("status")=="PASS","grouped smoke precision failed");
  }
  MPI_Finalize();return 0;
 }catch(const std::exception& e){std::cerr<<"sector smoke rank="<<rank<<" error="<<e.what()<<std::endl;MPI_Abort(MPI_COMM_WORLD,2);return 2;}
}
