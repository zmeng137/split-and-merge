#ifndef SAM_MPO_MEASUREMENT_NATIVE_GROUPED_MPS_GEOMETRY_H_
#define SAM_MPO_MEASUREMENT_NATIVE_GROUPED_MPS_GEOMETRY_H_
#include "native_operator_source.h"
#include "symmetry/zn_column_product.h"
namespace sam::mpo_measurement::grouped_mps {
using S=std::size_t;
struct Panels {
  S right=1,j=1,v=1,w=1;
  bool prepared=true;
  bool pauli_grouped=false;
  bool Reduce(bool allow_optional_fallback){
    if(allow_optional_fallback&&prepared){prepared=false;return true;}
    if(allow_optional_fallback&&pauli_grouped){pauli_grouped=false;return true;}
    S* largest=&right;
    for(S* x:{&j,&v,&w})if(*x>*largest)largest=x;
    if(*largest==1)return false;
    *largest=1+(*largest-1)/2;return true;
  }
};
inline S RequestedRightPanel(const Options& o,S site){
  return o.column_right_panels.empty()?o.right_panel:o.column_right_panels[site];
}
inline Panels Preferred(const Options& o,S site,const symmetry::ZnTensorLayout& layout,const symmetry::ZnColumnBasis& basis,S width=2){
  const auto& rights=layout.right().multiplicities();
  const S right=std::min(*std::max_element(rights.begin(),rights.end()),RequestedRightPanel(o,site));
  const bool prepared=o.enable_prepared_routes&&o.prepared_cache_limit_bytes;
  if(width==1)return {right,1,1,1,prepared};
  S max_sector=1;
  for(S k=0;k<basis.rows();++k)max_sector=std::max(max_sector,basis.charge_size(k));
  const S spectator=std::min(o.tile,max_sector);
  return {right,spectator,spectator,spectator,prepared};
}
inline S Metadata(S h){
  return admission::BoundSum({sizeof(symmetry::ZnColumnProduct),
      admission::BoundProduct({32,512+sizeof(platform::NativeDistributedTensor)+16*(h+6)*sizeof(S)})});
}
// All products below are monotone upper bounds for the active sectors and tails.
// Evaluate every flattening on this rank; the retained A and B are separate allocations.
template<class Storage> S Temporary(Storage storage,const symmetry::ZnTensorLayout& layout,
    const symmetry::ZnColumnBasis& basis,ColumnSpins spins,S tile,Panels p,bool streaming_g=true){
  using admission::BoundProduct;using admission::BoundSum;
  auto bytes=[&](std::initializer_list<S> rows,std::initializer_list<S> cols){
    S r=BoundProduct(rows),c=BoundProduct(cols);
    if(r>INT_MAX||c>INT_MAX)return admission::saturated;
    return BoundProduct({sizeof(platform::ScalapackComplex128),storage(r,c,tile)});
  };
  const auto& l=layout.left().multiplicities();const auto& r=layout.right().multiplicities();
  const S left=*std::max_element(l.begin(),l.end()),right=*std::max_element(r.begin(),r.end());
  const S h=basis.rows(),d=basis.dimension(),din=spins[0].left_dim,mid=spins[h-1].right_dim,dout=spins[2*h-1].right_dim;
  S m=0;for(S a=0;a<h;++a)m=std::max(m,basis.charge_size(a));
  S peak=0;
  auto phase=[&](std::initializer_list<S> set){peak=std::max(peak,BoundSum(set));};
  const S x=bytes({left,din},{p.j,m,p.right}),xr=bytes({m},{p.j,left,din,p.right});
  phase({x,bytes({left},{p.right})});
  phase({x,xr});
  phase({xr,bytes({d},{m}),bytes({d},{p.j,left,din,p.right})});
  auto factors=[&](S first,S spectators,S retained){
    for(S i=0;i<h;++i){
      const auto g=spins[first+i];
      const S in=bytes({2,g.left_dim},{d/2,spectators,left,p.right}),out=bytes({2,g.right_dim},{d/2,spectators,left,p.right});
      if(i==0)phase({retained,in,bytes({d},{spectators,left,g.left_dim,p.right})});
      if(i)phase({retained,in,in}); // prior spin row axes and current row axes differ
      phase({retained,in,out,streaming_g?bytes({2,g.right_dim},{2,g.left_dim}):0});
      if(i==h-1)phase({retained,out,bytes({d},{spectators,left,g.right_dim,p.right})});
    }
  };
  factors(0,p.j,0);
  const S a=bytes({d},{p.j,left,mid,p.right}),s=bytes({p.v},{p.j,left,mid,p.right});
  const S sr=bytes({p.j},{p.v,left,mid,p.right}),b=bytes({d},{p.v,left,dout,p.right});
  phase({a,bytes({p.v},{d}),s});phase({a,s,sr});
  phase({a,sr,bytes({d},{p.j}),bytes({d},{p.v,left,mid,p.right})});
  factors(h,p.v,a);
  const S rr=bytes({p.w},{p.v,left,dout,p.right}),rp=bytes({p.w,p.v,left},{dout,p.right});
  phase({a,b,bytes({p.w},{d}),rr});phase({a,b,rr,rp});
  const S bra=bytes({p.v,left},{right}),contrib=bytes({right},{dout,p.right});
  phase({a,b,rp,bra,contrib});phase({a,b,rp,contrib,bytes({right,dout},{p.right})});
  // Fixed maximum live tensor descriptors, route/axis vectors and product table.
  return BoundSum({peak,Metadata(h)});
}
}
#endif
