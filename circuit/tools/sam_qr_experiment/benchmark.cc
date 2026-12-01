#include "linalg.h"
#include "mgs2.h"
#include "tsqr.h"
#include <json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>

namespace {
using namespace qrtest;
using J=nlohmann::json;
std::vector<double> singular_values(Matrix input){
  const int k=std::min(input.m,input.n),one=1,query=-1;
  std::vector<double> values(k),realwork(std::max(1,5*k));Z unused{},w{};int info=0;const char no='N';
  zgesvd_(&no,&no,&input.m,&input.n,input.a.data(),&input.m,values.data(),&unused,&one,&unused,&one,&w,&query,realwork.data(),&info);
  require(info==0,"ZGESVD query failed");const int lw=std::max(1,int(w.real()));std::vector<Z> work(lw);
  zgesvd_(&no,&no,&input.m,&input.n,input.a.data(),&input.m,values.data(),&unused,&one,&unused,&one,work.data(),&lw,realwork.data(),&info);
  require(info==0,"ZGESVD failed");return values;
}
J validate(const Matrix& original,const Matrix& q,const Matrix& r,const std::vector<double>& reference,int rank){
  const int n=q.n;Matrix gram(n,n);const Z one{1},zero{};const char conj='C',no='N';
  if(q.m)zgemm_(&conj,&no,&n,&n,&q.m,&one,q.a.data(),&q.m,q.a.data(),&q.m,&zero,gram.a.data(),&n);
  mpi(MPI_Allreduce(MPI_IN_PLACE,gram.a.data(),n*n,MPI_C_DOUBLE_COMPLEX,MPI_SUM,MPI_COMM_WORLD));
  long double orth=0;for(int j=0;j<n;++j)for(int i=0;i<n;++i)orth+=std::norm(gram(i,j)-(i==j?Z{1}:Z{}));
  auto reconstructed=multiply(q,r);long double sums[2]{};int finite=1;
  for(int j=0;j<q.n;++j)for(int i=0;i<q.m;++i){
    const auto a=original(i,j),d=a-reconstructed(i,j),v=q(i,j);
    sums[0]+=static_cast<long double>(d.real())*d.real()+static_cast<long double>(d.imag())*d.imag();
    sums[1]+=static_cast<long double>(a.real())*a.real()+static_cast<long double>(a.imag())*a.imag();
    finite=finite&&std::isfinite(v.real())&&std::isfinite(v.imag())&&std::isfinite(d.real())&&std::isfinite(d.imag());
  }
  for(const auto& v:r.a)finite=finite&&std::isfinite(v.real())&&std::isfinite(v.imag());
  mpi(MPI_Allreduce(MPI_IN_PLACE,sums,2,MPI_LONG_DOUBLE,MPI_SUM,MPI_COMM_WORLD));
  mpi(MPI_Allreduce(MPI_IN_PLACE,&finite,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD));
  const double residual=sums[1]>0?double(std::sqrt(sums[0]/sums[1])):double(std::sqrt(sums[0]));
  double spectral_error=0;
  if(rank==0&&finite){const auto actual=singular_values(r);
    for(int i=0;i<n;++i)spectral_error=std::max(spectral_error,std::abs(actual[i]-reference[i]));
    if(reference[0]>0)spectral_error/=reference[0];
  }
  mpi(MPI_Bcast(&spectral_error,1,MPI_DOUBLE,0,MPI_COMM_WORLD));
  const double orthogonality=double(std::sqrt(orth));
  return J{{"finite",bool(finite)},{"orthogonality_frobenius",orthogonality},
    {"relative_reconstruction_frobenius",residual},{"relative_spectrum_max_error",spectral_error},
    {"passed",finite&&std::isfinite(orthogonality)&&std::isfinite(residual)&&orthogonality<=1e-10&&residual<=1e-10&&spectral_error<=1e-10}};
}
void run(int argc,char** argv,int rank,int ranks){
  require(argc==5,"usage: qr-benchmark MANIFEST OUTPUT REPETITIONS WARMUPS");
  const std::filesystem::path manifest_path=argv[1],output=argv[2];
  const int repetitions=std::stoi(argv[3]),warmups=std::stoi(argv[4]);
  require(repetitions>0&&warmups>=0,"invalid repetitions");
  const unsigned short endian=1;require(*reinterpret_cast<const unsigned char*>(&endian)==1,"little endian input required");
  J manifest;{std::ifstream input(manifest_path);require(bool(input),"manifest open failed");input>>manifest;}
  std::ofstream out;if(rank==0){require(!std::filesystem::exists(output),"refuse result overwrite");out.open(output);require(bool(out),"output open failed");}
  int pr=int(std::sqrt(ranks));while(ranks%pr)--pr;const int pc=ranks/pr;
  Grid grid(pr,pc),rowgrid(ranks,1);
  int matrix_index=0;
  for(const auto& item:manifest.at("matrices")){
    const int m=item.at("rows"),n=item.at("columns");
    require(m>=n&&n>0&&m<=1000000&&n<=8192,"unsupported input shape");
    require(std::size_t(m)*n<=std::size_t(std::numeric_limits<int>::max()),"MPI count overflow");
    Matrix full(m,n);const auto path=manifest_path.parent_path()/item.at("file").get<std::string>();
    if(rank==0){std::ifstream file(path,std::ios::binary);require(bool(file),"matrix open failed");
      require(std::filesystem::file_size(path)==16*std::size_t(m)*n,"matrix size mismatch");
      file.read(reinterpret_cast<char*>(full.a.data()),std::streamsize(16*std::size_t(m)*n));require(bool(file),"matrix read failed");}
    mpi(MPI_Bcast(full.a.data(),m*n,MPI_C_DOUBLE_COMPLEX,0,MPI_COMM_WORLD));
    for(const auto& z:full.a)require(std::isfinite(z.real())&&std::isfinite(z.imag()),"nonfinite input");
    Distributed input(grid,m,n,16,16);
    for(int j=0;j<input.lc;++j)for(int i=0;i<input.lr;++i)
      input.a[std::size_t(j)*input.lld+i]=full(global_index(i,16,grid.row,grid.pr),global_index(j,16,grid.col,grid.pc));
    const int rb=(m+ranks-1)/ranks;
    Distributed original_row(rowgrid,m,n,rb,n);redistribute(input,original_row,grid.context);
    const Matrix original=row_matrix(original_row);
    // Verify the 2-D -> row adapter directly against original canonical bytes.
    for(int j=0;j<n;++j)for(int i=0;i<original.m;++i)require(original(i,j)==full(rank*rb+i,j),"input redistribution mismatch");
    std::vector<double> reference(n);
    if(rank==0)reference=singular_values(local_qr(full).r);
    mpi(MPI_Bcast(reference.data(),n,MPI_DOUBLE,0,MPI_COMM_WORLD));
    for(int rep=-warmups;rep<repetitions;++rep){
      std::array<std::string,3> methods{"scalapack","mgs2","tsqr"};
      std::mt19937 rng(73199+matrix_index*97+rep+warmups);std::shuffle(methods.begin(),methods.end(),rng);
      for(const auto& method:methods){
        Distributed result=input;Matrix r;bool success=true;
        double timings[4]{};
        mpi(MPI_Barrier(MPI_COMM_WORLD));const double begin=MPI_Wtime();
        if(method=="scalapack"){
          const double t=MPI_Wtime();r=scalapack_qr(result,grid);timings[1]=MPI_Wtime()-t;
        }else{
          const double t=MPI_Wtime();Distributed rows(rowgrid,m,n,rb,n);redistribute(result,rows,grid.context);
          auto a=row_matrix(rows);timings[0]=MPI_Wtime()-t;
          const double factor_begin=MPI_Wtime();
          if(method=="mgs2")success=mgs2(a,r);
          else {auto f=tsqr(std::move(a),rank,ranks);a=std::move(f.q);r=std::move(f.r);}
          timings[1]=MPI_Wtime()-factor_begin;
          const double back=MPI_Wtime();
          if(success){set_row(rows,a);redistribute(rows,result,grid.context);}
          timings[2]=MPI_Wtime()-back;
        }
        const double elapsed=MPI_Wtime()-begin;
        timings[3]=elapsed-timings[0]-timings[1]-timings[2];
        struct {double time;int rank;} local{elapsed,rank},critical{};
        mpi(MPI_Allreduce(&local,&critical,1,MPI_DOUBLE_INT,MPI_MAXLOC,MPI_COMM_WORLD));
        mpi(MPI_Bcast(timings,4,MPI_DOUBLE,critical.rank,MPI_COMM_WORLD));
        J validation;
        if(success){Distributed rows(rowgrid,m,n,rb,n);redistribute(result,rows,grid.context);validation=validate(original,row_matrix(rows),r,reference,rank);}
        else validation=J{{"passed",false},{"reason","MGS zero/nonfinite pivot: no fallback or column dropping"}};
        if(rank==0){
          const double condition=reference.back()>0?reference.front()/reference.back():std::numeric_limits<double>::infinity();
          J row{{"schema","sam.qr_benchmark.v1"},{"matrix",item.at("id")},{"input_sha256",item.at("sha256")},
            {"rows",m},{"columns",n},{"ranks",ranks},{"grid",{pr,pc}},{"tile",16},
            {"method",method},{"repeat",rep},{"warmup",rep<0},{"status",success?"completed":"breakdown"},
            {"seconds",critical.time},{"timing_rank",critical.rank},{"to_row_seconds",timings[0]},
            {"core_seconds",timings[1]},{"from_row_seconds",timings[2]},{"other_seconds",timings[3]},
            {"validation",validation},{"sigma_max",reference.front()},{"sigma_min",reference.back()},
            {"condition_estimate",std::isfinite(condition)?J(condition):J(nullptr)}};
          out<<row.dump()<<'\n';out.flush();require(bool(out),"result write failed");
        }
      }
    }
    ++matrix_index;if(rank==0)std::cerr<<"MATRIX_DONE "<<matrix_index<<' '<<item.at("id")<<'\n';
  }
}
} // namespace
int main(int argc,char** argv){
  MPI_Init(&argc,&argv);int rank=0,ranks=0;MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&ranks);
  try{run(argc,argv,rank,ranks);}catch(const std::exception& e){std::cerr<<"rank "<<rank<<": "<<e.what()<<'\n';MPI_Abort(MPI_COMM_WORLD,2);return 2;}
  MPI_Finalize();return 0;
}
