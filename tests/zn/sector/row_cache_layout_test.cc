#include "symmetry/distributed/zn_svd_row_cache_layout.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <iostream>
#include <limits>
using namespace sam::platform::detail;
using S=std::size_t;
using Z=std::complex<double>;
void Check(bool v,const char* reason="row cache K permutation"){
  if(!v){std::cerr<<"FAIL "<<reason<<"\n";std::exit(1);}
}
S Global(S local,S tile,S processes,S owner){
  return (local/tile*processes+owner)*tile+local%tile;
}
Z A(S i,S j){return {double(i+j+1)/17,double(i)-double(j)/11};}
Z B(S i,S j){return {double(2+3*i+j)/13,double(j)-double(i)/7};}
S CheckAdjointPacking(){
  S checks=0;
  for(S m:{S{1},S{7},S{11}})for(S n:{S{2},S{13}})
    for(S tile:{S{1},S{3},S{8}})for(S pr:{S{1},S{2},S{5}})for(S pc:{S{1},S{3},S{4}})
      for(S width:{S{2},S{7}}){
        const auto packing=BuildRowCachePackingPlan(n,tile,{pr,pc});
        std::vector<S> output_rows(pr);
        for(S r=0;r<pr;++r)output_rows[r]=RowCacheLocalCount(n,tile,r,pr);
        for(S c=0;c<pc;++c){
          const S columns=RowCacheLocalCount(width,tile,c,pc);
          const auto plan=BuildRowCacheGatherPlan(output_rows,columns);
          std::vector<Z> partial(n*columns),packed(n*columns),sum(n*columns);
          for(S r=0;r<pr;++r){
            std::fill(partial.begin(),partial.end(),Z{});
            S row_in_cache=0;
            for(S owner=0;owner<pc;++owner)for(S col=0;col<n;++col)if(col/tile%pc==owner){
              for(S i=0;i<m;++i)if(i/tile%pr==r)for(S j=0;j<columns;++j)
                partial[row_in_cache+n*j]+=std::conj(A(i,col))*B(i,Global(j,tile,pc,c));
              ++row_in_cache;
            }
            PackRowCacheAdjoint(partial.data(),packed.data(),packing,output_rows,plan,columns);
            for(S i=0;i<sum.size();++i)sum[i]+=packed[i];
          }
          for(S r=0;r<pr;++r)for(S j=0;j<columns;++j)for(S i=0;i<output_rows[r];++i){
            Z dense=0;
            for(S k=0;k<m;++k)dense+=std::conj(A(k,Global(i,tile,pr,r)))*B(k,Global(j,tile,pc,c));
            const S offset=S(plan.displacements[r])+j*output_rows[r]+i;
            Check(std::abs(sum[offset]-dense)<3e-12*std::max(1.,std::abs(dense)),"adjoint packed segment disagrees with dense reference");
          }
        }
        ++checks;
      }
  const S max_complex=S(INT_MAX)/2;
  Check(RowCacheAdjointCountFits(max_complex,1,1,2),"valid doubled MPI count rejected");
  Check(!RowCacheAdjointCountFits(max_complex+1,1,1,2),"overflowing doubled MPI count accepted");
  Check(!RowCacheAdjointCountFits(max_complex,3,1,2),"overflowing busiest process column accepted");
  Check(RowCacheAdjointCountFits(max_complex,2,1,2),"distributed MPI count rejected");
  return checks;
}
int main(){S checks=0;
  for(S k:{S{1},S{7},S{13},S{31}})for(S tile:{S{1},S{3},S{8}})
    for(S pr:{S{1},S{2},S{5}})for(S pc:{S{1},S{3},S{4}}){
      const auto map=BuildRowCacheKMap(k,tile,{pr,pc});Check(map.size()==k);std::vector<bool> seen(k,false);S position=0;
      for(S owner=0;owner<pc;++owner)for(S global=0;global<k;++global)if(global/tile%pc==owner){
        const auto& src=map[position++];const S recovered=(src.local_row/tile*pr+src.process_row)*tile+src.local_row%tile;
        Check(recovered==global&&!seen[global]);seen[global]=true;
      }
      std::vector<S> extents(pr);for(S r=0;r<pr;++r)extents[r]=RowCacheLocalCount(k,tile,r,pr);
      const auto gather=BuildRowCacheGatherPlan(extents,5);Check(gather.total==k*5);
      std::vector<S> raw(k*5);for(S r=0;r<pr;++r)for(S col=0;col<5;++col)for(S i=0;i<extents[r];++i){
        const S global=(i/tile*pr+r)*tile+i%tile;raw[gather.displacements[r]+col*extents[r]+i]=3*global+col+1;
      }
      const auto packing=BuildRowCachePackingPlan(k,tile,{pr,pc});
      std::vector<S> packed(k*5);
      PackRowCacheForward(raw.data(),packed.data(),packing,extents,gather,5);
      for(S col=0;col<5;++col){S direct=0,expected=0;
        for(S at=0;at<k;++at){const auto& src=map[at];const S global=(src.local_row/tile*pr+src.process_row)*tile+src.local_row%tile;
          Check(packed[at+k*col]==3*global+col+1,"forward copy runs disagree with independent labels");
          direct+=(2*global+1)*raw[gather.displacements[src.process_row]+col*extents[src.process_row]+src.local_row];}
        for(S global=0;global<k;++global)expected+=(2*global+1)*(3*global+col+1);
        Check(direct==expected);
      }++checks;
    }
  bool rejected=false;try{(void)BuildRowCacheGatherPlan({std::size_t(std::numeric_limits<int>::max()),1},1);}catch(const std::overflow_error&){rejected=true;}Check(rejected);
  rejected=false;try{(void)BuildRowCacheGatherPlan({std::size_t(std::numeric_limits<int>::max())},2);}catch(const std::overflow_error&){rejected=true;}Check(rejected);
  std::cout<<"PASS immutable A/B K permutation controls="<<checks<<" including empty shards/tails and MPI complex-element counts\n";
  const S adjoint_checks=CheckAdjointPacking();
  std::cout<<"PASS adjoint packing and dense reference controls="<<adjoint_checks<<" including empty shards/tails and doubled MPI counts\n";
}
