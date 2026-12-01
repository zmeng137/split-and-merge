#pragma once
#include "linalg.h"
namespace qrtest {
// Right-looking MGS: one batched projection reduction per column. A second
// complete MGS pass reorthogonalizes Q1; R=R2*R1 preserves reconstruction.
// Exact zero pivots report breakdown; no silent column dropping or fallback.
inline bool mgs_pass(Matrix& a,Matrix& r){
  const int one=1;const Z plus{1},minus{-1},zero{};const char conjugate='C';
  r=Matrix(a.n,a.n);
  for(int j=0;j<a.n;++j){
    Z* q=a.a.data()+std::size_t(j)*a.m;
    const double norm=global_norm(q,a.m);
    if(!(norm>0)||!std::isfinite(norm))return false;
    r(j,j)=norm;for(int i=0;i<a.m;++i)q[i]/=norm;
    const int remaining=a.n-j-1;
    if(!remaining)continue;
    std::vector<Z> products(remaining);
    Z* trailing=a.a.data()+std::size_t(j+1)*a.m;
    if(a.m)zgemv_(&conjugate,&a.m,&remaining,&plus,trailing,&a.m,q,&one,&zero,products.data(),&one);
    mpi(MPI_Allreduce(MPI_IN_PLACE,products.data(),remaining,MPI_C_DOUBLE_COMPLEX,MPI_SUM,MPI_COMM_WORLD));
    for(int k=0;k<remaining;++k)r(j,j+1+k)=std::conj(products[k]);
    if(a.m)zgerc_(&a.m,&remaining,&minus,q,&one,products.data(),&one,trailing,&a.m);
  }
  return true;
}
inline bool mgs2(Matrix& a,Matrix& r){
  Matrix r1,r2;if(!mgs_pass(a,r1)||!mgs_pass(a,r2))return false;
  r=multiply(r2,r1);return true;
}
} // namespace qrtest
