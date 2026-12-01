#pragma once
#include <mpi.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <vector>

namespace qrtest {
using Z=std::complex<double>;
static_assert(sizeof(Z)==2*sizeof(double));
inline void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
inline void mpi(int rc){require(rc==MPI_SUCCESS,"MPI failure");}
struct Matrix {
  int m=0,n=0;
  std::vector<Z> a{Z{}};
  Matrix()=default;
  Matrix(int rows,int cols):m(rows),n(cols),a(std::max<std::size_t>(1,std::size_t(rows)*cols)){}
  Z& operator()(int i,int j){return a[std::size_t(j)*m+i];}
  const Z& operator()(int i,int j)const{return a[std::size_t(j)*m+i];}
};
extern "C" {
void zgeqrf_(const int*,const int*,Z*,const int*,Z*,Z*,const int*,int*);
void zungqr_(const int*,const int*,const int*,Z*,const int*,const Z*,Z*,const int*,int*);
void zgemm_(const char*,const char*,const int*,const int*,const int*,const Z*,const Z*,const int*,const Z*,const int*,const Z*,Z*,const int*);
void zgemv_(const char*,const int*,const int*,const Z*,const Z*,const int*,const Z*,const int*,const Z*,Z*,const int*);
void zgerc_(const int*,const int*,const Z*,const Z*,const int*,const Z*,const int*,Z*,const int*);
void zgesvd_(const char*,const char*,const int*,const int*,Z*,const int*,double*,Z*,const int*,Z*,const int*,Z*,const int*,double*,int*);
void Cblacs_get(int,int,int*);
void Cblacs_gridinit(int*,const char*,int,int);
void Cblacs_gridinfo(int,int*,int*,int*,int*);
void Cblacs_gridexit(int);
void descinit_(int*,const int*,const int*,const int*,const int*,const int*,const int*,const int*,const int*,int*);
void pzgeqrf_(const int*,const int*,Z*,const int*,const int*,const int*,Z*,Z*,const int*,int*);
void pzungqr_(const int*,const int*,const int*,Z*,const int*,const int*,const int*,const Z*,Z*,const int*,int*);
void pzgemr2d_(const int*,const int*,const Z*,const int*,const int*,const int*,Z*,const int*,const int*,const int*,const int*);
}
inline Matrix multiply(const Matrix& a,const Matrix& b){
  require(a.n==b.m,"matrix product dimension mismatch");Matrix out(a.m,b.n);
  if(a.m&&b.n&&a.n){const Z one{1},zero{};const char no='N';
    zgemm_(&no,&no,&a.m,&b.n,&a.n,&one,a.a.data(),&a.m,b.a.data(),&b.m,&zero,out.a.data(),&out.m);}
  return out;
}
struct Factors {Matrix q,r;};
inline Factors local_qr(Matrix input){
  const int m=input.m,n=input.n,k=std::min(m,n),lda=std::max(1,m),query=-1;
  if(k==0)return {Matrix(m,0),Matrix(0,n)};
  std::vector<Z> tau(k);Z w1{},w2{};int info=0;
  zgeqrf_(&m,&n,input.a.data(),&lda,tau.data(),&w1,&query,&info);require(info==0,"ZGEQRF query failed");
  zungqr_(&m,&k,&k,input.a.data(),&lda,tau.data(),&w2,&query,&info);require(info==0,"ZUNGQR query failed");
  const int lw=std::max(1,int(std::max(w1.real(),w2.real())));std::vector<Z> work(lw);
  zgeqrf_(&m,&n,input.a.data(),&lda,tau.data(),work.data(),&lw,&info);require(info==0,"ZGEQRF failed");
  Matrix r(k,n);for(int j=0;j<n;++j)for(int i=0;i<std::min(j+1,k);++i)r(i,j)=input(i,j);
  zungqr_(&m,&k,&k,input.a.data(),&lda,tau.data(),work.data(),&lw,&info);require(info==0,"ZUNGQR failed");
  Matrix q(m,k);std::copy_n(input.a.begin(),std::size_t(m)*k,q.a.begin());return {std::move(q),std::move(r)};
}
inline int local_size(int total,int block,int coord,int processes){
  const int cycles=total/(block*processes),remain=total%(block*processes);
  return cycles*block+std::max(0,std::min(block,remain-coord*block));
}
inline int global_index(int i,int block,int coord,int processes){return (i/block*processes+coord)*block+i%block;}
struct Grid {
  int context=0,pr=0,pc=0,row=0,col=0;
  Grid(int rows,int cols){Cblacs_get(-1,0,&context);Cblacs_gridinit(&context,"Row",rows,cols);Cblacs_gridinfo(context,&pr,&pc,&row,&col);}
  ~Grid(){Cblacs_gridexit(context);}
  Grid(const Grid&)=delete;Grid& operator=(const Grid&)=delete;
};
struct Distributed {
  int m,n,mb,nb,lr,lc,lld;
  std::array<int,9> desc{};
  std::vector<Z> a;
  Distributed(const Grid& g,int rows,int cols,int rowblock,int colblock):m(rows),n(cols),mb(rowblock),nb(colblock),
    lr(local_size(m,mb,g.row,g.pr)),lc(local_size(n,nb,g.col,g.pc)),lld(std::max(1,lr)),
    a(std::max<std::size_t>(1,std::size_t(lld)*lc)){
    int zero=0,info=0;descinit_(desc.data(),&m,&n,&mb,&nb,&zero,&zero,&g.context,&lld,&info);require(info==0,"DESCINIT failed");
  }
};
inline void redistribute(const Distributed& a,Distributed& b,int context){
  require(a.m==b.m&&a.n==b.n,"redistribution shape mismatch");const int one=1;
  pzgemr2d_(&a.m,&a.n,a.a.data(),&one,&one,a.desc.data(),b.a.data(),&one,&one,b.desc.data(),&context);
}
inline Matrix row_matrix(const Distributed& a){
  Matrix out(a.lr,a.n);require(a.lc==a.n,"not a row distribution");
  for(int j=0;j<a.n;++j)for(int i=0;i<a.lr;++i)out(i,j)=a.a[std::size_t(j)*a.lld+i];return out;
}
inline void set_row(Distributed& a,const Matrix& q){
  require(q.m==a.lr&&q.n==a.n,"row output shape mismatch");
  for(int j=0;j<a.n;++j)for(int i=0;i<a.lr;++i)a.a[std::size_t(j)*a.lld+i]=q(i,j);
}
inline Matrix scalapack_qr(Distributed& a,const Grid& g){
  const int one=1,query=-1,k=a.n;int info=0;Z w1{},w2{};
  std::vector<Z> tau(std::max(1,a.lc+a.nb));
  pzgeqrf_(&a.m,&a.n,a.a.data(),&one,&one,a.desc.data(),tau.data(),&w1,&query,&info);require(info==0,"PZGEQRF query failed");
  pzungqr_(&a.m,&a.n,&k,a.a.data(),&one,&one,a.desc.data(),tau.data(),&w2,&query,&info);require(info==0,"PZUNGQR query failed");
  const int lw=std::max(1,int(std::max(w1.real(),w2.real())));std::vector<Z> work(lw);
  pzgeqrf_(&a.m,&a.n,a.a.data(),&one,&one,a.desc.data(),tau.data(),work.data(),&lw,&info);require(info==0,"PZGEQRF failed");
  Matrix r(a.n,a.n);
  for(int j=0;j<a.lc;++j)for(int i=0;i<a.lr;++i){
    const int gi=global_index(i,a.mb,g.row,g.pr),gj=global_index(j,a.nb,g.col,g.pc);
    if(gi<a.n&&gi<=gj)r(gi,gj)=a.a[std::size_t(j)*a.lld+i];
  }
  mpi(MPI_Allreduce(MPI_IN_PLACE,r.a.data(),a.n*a.n,MPI_C_DOUBLE_COMPLEX,MPI_SUM,MPI_COMM_WORLD));
  pzungqr_(&a.m,&a.n,&k,a.a.data(),&one,&one,a.desc.data(),tau.data(),work.data(),&lw,&info);require(info==0,"PZUNGQR failed");
  return r;
}
inline double global_norm(const Z* x,int n){
  double scale=0;for(int i=0;i<n;++i)scale=std::max(scale,std::abs(x[i]));
  mpi(MPI_Allreduce(MPI_IN_PLACE,&scale,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD));
  if(scale==0)return 0;
  double sum=0;for(int i=0;i<n;++i)sum+=std::norm(x[i]/scale);
  mpi(MPI_Allreduce(MPI_IN_PLACE,&sum,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD));return scale*std::sqrt(sum);
}
} // namespace qrtest
