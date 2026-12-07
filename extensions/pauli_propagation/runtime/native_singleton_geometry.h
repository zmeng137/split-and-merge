#ifndef SAM_MPO_MEASUREMENT_NATIVE_SINGLETON_GEOMETRY_H_
#define SAM_MPO_MEASUREMENT_NATIVE_SINGLETON_GEOMETRY_H_

#include "native_operator_source.h"
#include <climits>
#include <limits>

namespace sam::mpo_measurement::singleton {
using S=std::size_t;
using admission::BoundProduct;
inline bool ExactIdentity(const SpinMpoTensor& t) {
  return t.left_dim==1&&t.right_dim==1&&t.coefficients.size()==4&&
      t.coefficients[0]==1.&&t.coefficients[1]==0.&&t.coefficients[2]==0.&&t.coefficients[3]==0.;
}
inline bool IdentityColumn(ColumnSpins spins,S order,bool shortcuts){
  if(!shortcuts||spins.query.physical_source)return false;
  for(S i=0;i<order;++i)if(!ExactIdentity(spins.query.spins[spins.first+i]))return false;
  return true;
}

struct PauliPreparation {
  // Word addressing, rather than a particular lattice height, bounds metadata.
  static constexpr S max_order=std::numeric_limits<S>::digits-1,max_cache_bytes=S{64}<<20;
  S largest_bond=0;
  std::array<S,max_order+1> offsets{};
};
inline std::optional<PauliPreparation> PauliShape(const symmetry::ZnColumnBasis& basis,ColumnSpins spins,
    S limit=PauliPreparation::max_cache_bytes){
  const S order=basis.rows(),physical=basis.dimension();
  if(order>PauliPreparation::max_order)return std::nullopt;
  PauliPreparation plan;
  for(S i=0;i<order;++i){
    const auto f=spins[i];
    plan.largest_bond=std::max({plan.largest_bond,f.left_dim,f.right_dim});
    plan.offsets[i+1]=admission::BoundSum({plan.offsets[i],BoundProduct({4,f.left_dim,f.right_dim})});
  }
  const S dl=spins[0].left_dim,dr=spins[order-1].right_dim;
  const S elements=BoundProduct({physical,physical,dl,dr});
  const S scratch=admission::BoundSum({BoundProduct({2,physical,plan.largest_bond}),
      plan.offsets[order],BoundProduct({physical,order})});
  const auto madds=BoundProduct({physical,physical,dl,plan.offsets[order]/2});
  if(elements>limit/sizeof(platform::ScalapackComplex128)||
     scratch>limit/sizeof(platform::ScalapackComplex128)||plan.offsets[order]>INT_MAX/2||
     madds>(UINT64_C(1)<<33))return std::nullopt;
  return plan;
}

struct WorkingSet {
  S bytes=0;
  bool lp64=true;
};
// A full panel is the worst tail for its charge. Full ket/bra routes retain
// their original right extent. For a singleton every incoming ket block sees
// the same set of active bra-left charges, so their largest multiplicity can
// be paired with any ket rectangle. The bra layouts still use their own block.
template<class Storage>
WorkingSet Temporary(Storage storage,const symmetry::ZnTensorLayout& layout,const symmetry::ZnColumnBasis& basis,
    ColumnSpins spins,S tile,S right_panel,bool shortcuts,bool pauli_grouped){
  const S h=basis.rows(),d=basis.dimension(),din=spins[0].left_dim,dout=spins[h-1].right_dim;
  const bool identity=IdentityColumn(spins,h,shortcuts);
  const auto& left=layout.left().multiplicities();
  const S bl_max=*std::max_element(left.begin(),left.end());
  S largest=0,max_panel=0;
  WorkingSet result;
  auto include=[&](std::initializer_list<S> rows,std::initializer_list<S> cols){
    const S r=BoundProduct(rows),c=BoundProduct(cols);
    if(r>INT_MAX||c>INT_MAX){result.lp64=false;return;}
    largest=std::max(largest,storage(r,c,tile));
  };
  for(const auto& ket:layout.blocks()){
    const S kp=ket.physical_size,w=std::min(ket.right_size,right_panel);
    max_panel=std::max(max_panel,w);
    include({ket.left_size},{kp,ket.right_size});
    include({bl_max,din},{kp,w});
    if(identity)continue;
    include({kp},{bl_max,din,w});         // reshape before Fourier expansion
    include({d},{kp});                    // forward Fourier matrix
    if(pauli_grouped)include({kp,din},{bl_max,w});
  }
  if(!max_panel)return result;
  if(!identity){
    include({d},{bl_max,din,max_panel});  // word input
    for(S i=0;i<h;++i){
      if(shortcuts&&!spins.query.physical_source&&ExactIdentity(spins.query.spins[spins.first+i]))continue;
      const auto g=spins[i];
      include({2,g.left_dim},{d/2,bl_max,max_panel});
      include({2,g.right_dim},{d/2,bl_max,max_panel});
      include({2,g.right_dim},{2,g.left_dim});
    }
    include({d},{bl_max,dout,max_panel}); // final unfolded word
  }
  for(const auto& bra:layout.blocks()){
    const S bp=bra.physical_size,bl=bra.left_size,br=bra.right_size;
    S w=max_panel;
    if(identity){
      w=0;
      for(S q=0;q<h;++q)if(const auto* ket=layout.block(q,bra.physical_charge))
        w=std::max(w,std::min(ket->right_size,right_panel));
    }
    if(!w)continue;
    if(!identity){
      include({bp},{d});                  // backward Fourier matrix
      include({bp},{bl,dout,w});
      if(pauli_grouped)include({bp,dout},{bl,w});
    }
    include({bp,bl},{dout,w});             // bra projection after route
    include({bp,bl},{br});                 // routed bra
    include({br},{dout,w});                // bra GEMM output
    include({br,dout},{w});                // routed contribution
  }
  // At most eight simultaneously live matrices, including both sides of a
  // route. The grouped operator cache itself has a separate allowance.
  result.bytes=BoundProduct({8,largest,sizeof(platform::ScalapackComplex128)});
  return result;
}
}
#endif
