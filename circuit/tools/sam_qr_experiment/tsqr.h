#pragma once
#include "linalg.h"
#include <map>
namespace qrtest {
// Binary-tree TSQR with variable-height R blocks. Supports non-power-of-two
// rank counts, empty ranks, and local blocks shorter than the matrix width.
inline Factors tsqr(Matrix input,int rank,int ranks){
  const int width=input.n;auto leaf=local_qr(std::move(input));Matrix r=leaf.r;
  struct Node {Matrix q;int left,right;};std::map<int,Node> nodes;
  int largest=1;
  for(int stride=1;stride<ranks;stride*=2){
    largest=stride;
    if(rank%(2*stride)==stride){
      mpi(MPI_Send(&r.m,1,MPI_INT,rank-stride,100,MPI_COMM_WORLD));
      mpi(MPI_Send(r.a.data(),r.m*width,MPI_C_DOUBLE_COMPLEX,rank-stride,101,MPI_COMM_WORLD));break;
    }
    if(rank%(2*stride)==0&&rank+stride<ranks){
      int other=0;mpi(MPI_Recv(&other,1,MPI_INT,rank+stride,100,MPI_COMM_WORLD,MPI_STATUS_IGNORE));
      Matrix right(other,width);mpi(MPI_Recv(right.a.data(),other*width,MPI_C_DOUBLE_COMPLEX,rank+stride,101,MPI_COMM_WORLD,MPI_STATUS_IGNORE));
      Matrix stack(r.m+other,width);
      for(int j=0;j<width;++j){for(int i=0;i<r.m;++i)stack(i,j)=r(i,j);for(int i=0;i<other;++i)stack(r.m+i,j)=right(i,j);}
      const int left=r.m;auto joined=local_qr(std::move(stack));
      nodes.emplace(stride,Node{std::move(joined.q),left,other});r=std::move(joined.r);
    }
  }
  Matrix final_r(width,width);if(rank==0){require(r.m==width,"global matrix is not tall");final_r=r;}
  mpi(MPI_Bcast(final_r.a.data(),width*width,MPI_C_DOUBLE_COMPLEX,0,MPI_COMM_WORLD));
  Matrix transform;
  if(rank==0){transform=Matrix(width,width);for(int i=0;i<width;++i)transform(i,i)=1;}
  // Every rank must traverse the full tree, including levels above its send.
  largest=1;while(largest<ranks)largest*=2;largest/=2;
  for(int stride=largest;stride>=1;stride/=2){
    if(rank%(2*stride)==0&&rank+stride<ranks){
      const auto& node=nodes.at(stride);auto expanded=multiply(node.q,transform);
      Matrix left(node.left,width),right(node.right,width);
      for(int j=0;j<width;++j){for(int i=0;i<node.left;++i)left(i,j)=expanded(i,j);for(int i=0;i<node.right;++i)right(i,j)=expanded(node.left+i,j);}
      mpi(MPI_Send(right.a.data(),node.right*width,MPI_C_DOUBLE_COMPLEX,rank+stride,102,MPI_COMM_WORLD));transform=std::move(left);
    }else if(rank%(2*stride)==stride){
      transform=Matrix(r.m,width);
      mpi(MPI_Recv(transform.a.data(),r.m*width,MPI_C_DOUBLE_COMPLEX,rank-stride,102,MPI_COMM_WORLD,MPI_STATUS_IGNORE));
    }
  }
  return {multiply(leaf.q,transform),std::move(final_r)};
}
} // namespace qrtest
