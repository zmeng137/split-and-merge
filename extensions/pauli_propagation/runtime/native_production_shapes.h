#ifndef SAM_MPO_MEASUREMENT_NATIVE_PRODUCTION_SHAPES_H_
#define SAM_MPO_MEASUREMENT_NATIVE_PRODUCTION_SHAPES_H_
#include "native_lane_model.h"
#include "native_shape_grid.h"
#include "native_route_cost.h"

namespace sam::mpo_measurement::production_cost {
using S=std::size_t;
using lane_cost::Family;
using lane_cost::Mul;
using lane_partition::CheckedAdd;
using Dimensions=std::array<S,3>;
struct Bounds {
  Dimensions low{},high{};
  void Add(Dimensions x){
    for(S i=0;i<x.size();++i){
      low[i]=low[i]?std::min(low[i],x[i]):x[i];high[i]=std::max(high[i],x[i]);
    }
  }
  bool Contains(const Bounds& sub)const{
    if(!sub.high[0])return true;
    for(S i=0;i<low.size();++i)if(!low[i]||sub.low[i]<low[i]||sub.high[i]>high[i])return false;
    return true;
  }
};
inline S Product(std::initializer_list<S> factors){
  S out=1;for(S f:factors)out=Mul(out,f);return out;
}
// Full panels and their one distinct tail. A logical column and its sites
// retain their actual panel widths; no padding or synthetic GEMM is counted.
template<class F> void Classes(S extent,S step,F visit){
  if(!step)throw std::invalid_argument("zero production panel");
  if(extent/step)visit(step,extent/step);
  if(extent%step)visit(extent%step,1);
}
struct Work {
  shape_grid::Cost geometric;
  std::array<Dimensions,3> features{}; // sum of local work, surface and physical calls
  std::array<Bounds,3> dimensions{},geometry{};
  std::array<lane_model::Range,3> per_call{};
  S macs=0,route_entries=0,route_calls=0,factor_entries=0,factor_uses=0;
  S unique_factor_entries=0,unique_factors=0,load_entries=0,loads=0;
  void FactorMode(bool cached){
    load_entries=cached?unique_factor_entries:factor_entries;loads=cached?unique_factors:factor_uses;
  }
  S publication_entries=0,publication_wire=0,terms=0;
  void Gemm(Family family,S m,S n,S k,S times,S elements,lane_cost::GridGeometry grid){
    if(++terms>32768)throw std::length_error("production shape planning work bound");
    const auto x=lane_cost::LogicalFeatures(m,n,k,lane_cost::GemmPanel(m,n,k,elements),grid,family);
    const S f=static_cast<S>(family);
    geometric.macs+=double(x[0])*times;geometric.scan+=double(x[1])*times;
    geometric.wire+=(double(m)*k*(grid.columns-1)+double(k)*n*(grid.rows-1))*times;
    for(S value:x)(void)lane_model::Exact(value);
    per_call[f].Include(x,!features[f][2]);
    dimensions[f].Add({m,n,k});geometry[f].Add(x);
    for(S i=0;i<3;++i)features[f][i]=CheckedAdd(features[f][i],Mul(x[i],times));
    macs=CheckedAdd(macs,Product({m,n,k,times}));
  }
  void Route(S entries,S occurrences){
    route_entries=CheckedAdd(route_entries,Mul(entries,occurrences));
    route_calls=CheckedAdd(route_calls,occurrences);
  }
  void Factor(S entries,S occurrences){
    factor_entries=CheckedAdd(factor_entries,Mul(entries,occurrences));
    factor_uses=CheckedAdd(factor_uses,occurrences);
  }
};
// Count locally produced coordinates whose destination is also local. Child
// columns restart at zero; the parent consumes them at the actual interval
// offset, including sub-tile cuts. Iterate tile boundaries, never elements.
inline S SharedAxis(S length,S offset,S tile,S child_size,S child_rank,S parent_size,S parent_rank){
  S same=0,steps=0;
  for(S first=0;first<length;){
    if(++steps>4096)throw std::length_error("publication tile planning bound");
    const S dest=CheckedAdd(offset,first);
    const S n=std::min({length-first,tile-first%tile,tile-dest%tile});
    if(first/tile%child_size==child_rank&&dest/tile%parent_size==parent_rank)same=CheckedAdd(same,n);
    first+=n;
  }
  return same;
}
// Enumerate the file/physical-source operator path. Widths, bond dimensions,
// charge blocks and tensor routing requests are read from the same descriptors
// consumed by ColumnStep, Fourier, ApplyWordFactors and DoublePanel. No tensors
// or per-GEMM list are allocated. Repetitions compress equal full/tail shapes.
template<class Layout,class Basis,class Spins,class Panels,class LocalEntries>
Work Describe(const Layout& l,const Basis& basis,Spins spins,S site_width,Panels p,
    const lane_partition::Intervals* owned,S elements,lane_cost::GridGeometry grid,LocalEntries local,
    route_cost::Sampler* routing=nullptr,bool borrow_bra=true){
  Work out;
  const S h=basis.rows(),d=basis.dimension(),din=spins[0].left_dim,dout=spins[h*site_width-1].right_dim;
  const auto gemm=[&](Family f,S m,S n,S k,S t){out.Gemm(f,m,n,k,t,elements,grid);};
  const auto tensor=[&](std::vector<S> dims,std::vector<S> ar,std::vector<S> ac,
      std::vector<S> br,std::vector<S> bc,S rep){
    if(routing)out.geometric.route+=routing->Tensor(dims,ar,ac,br,bc)*rep;
  };
  const auto merge=[&](S rows,S w,S span,S rep,S multiplier=1){
    if(!routing)return;
    // Actual panel origins, including the distinct short final panel. Bound
    // the number of origin classes sampled independently of Dmax.
    const S count=std::min(rep,S{16});double total=0;
    for(S i=0;i<count;++i){
      const S index=(rep/count)*i+std::min(i,rep%count);
      const S offset=w==p.right?Mul(index,w):span-w;
      total+=routing->Rectangle(rows,w,0,0,0,offset);
    }
    out.geometric.route+=total*double(rep)*multiplier/count;
  };
  const auto factors=[&](S first,S spectator,S width,S rep){
    std::vector<S> ext(h,2),bits(h),tail{h,h+1,h+2},ar,ac;
    for(S i=0;i<h;++i)bits[i]=i;
    ext.insert(ext.end(),{spectator,spins[first].left_dim,width});ar=bits;ac=tail;
    for(S i=0;i<h;++i){
      const auto edge=spins[first+i];const S m=Mul(2,edge.right_dim),k=Mul(2,edge.left_dim);
      const S n=Product({d/2,spectator,width});
      std::vector<S> rest;for(S a=0;a<h+3;++a)if(a!=h-1-i&&a!=h+1)rest.push_back(a);
      const std::vector<S> row{h+1,h-1-i};tensor(ext,ar,ac,row,rest,rep);
      ext[h+1]=edge.right_dim;ar=row;ac=std::move(rest);
      out.Route(Mul(k,n),rep);out.Factor(Mul(m,k),rep);gemm(Family::op,m,n,k,rep);
    }
    tensor(ext,ar,ac,bits,tail,rep);
    out.Route(Product({d,spectator,spins[first+h-1].right_dim,width}),rep);
  };
  for(S q=0;q<h;++q){
    const auto* part=owned?lane_partition::Find(*owned,q):nullptr;
    const S w=owned?(part?part->width:0):l.right().multiplicity(q);
    if(w)for(S br:l.right().multiplicities())if(br)
      out.publication_entries=CheckedAdd(out.publication_entries,local(Mul(br,dout),w));
  }
  const bool compiled=site_width==1&&p.pauli_grouped;
  // A ket layout is retained for every bra-left charge, not re-routed for each.
  if(site_width==1)for(const auto& kb:l.blocks()){
    if(owned&&!lane_partition::Find(*owned,kb.right_charge))continue;
    out.Route(Product({kb.left_size,kb.physical_size,kb.right_size}),1);
    tensor({kb.left_size,kb.physical_size,kb.right_size},{1,0},{2},{0},{1,2},1);
  }
  if(compiled)for(S i=0;i<h;++i)
    out.Factor(Product({4,spins[i].left_dim,spins[i].right_dim}),1);
  for(S qb=0;qb<h;++qb){
    const S bl=l.left().multiplicity(qb);if(!bl)continue;
    for(const auto& kb:l.blocks()){
      const auto* part=owned?lane_partition::Find(*owned,kb.right_charge):nullptr;
      if(owned&&!part)continue;
      const S span=owned?part->width:kb.right_size,kl=kb.left_size,kp=kb.physical_size;
      Classes(span,p.right,[&](S w,S rep){
        const S bw=Mul(bl,w);
        if(site_width==1){
          gemm(Family::ket,Mul(bl,din),w,kl,Mul(rep,kp));
          out.Route(Product({kp,din,bw}),rep);
          if(compiled)tensor({bl,din,kp,w},{0,1},{2,3},{2,1},{0,3},rep);
          else{
            tensor({bl,din,kp,w},{0,1},{2,3},{2},{0,1,3},rep);
            gemm(Family::op,d,Mul(bw,din),kp,rep);factors(0,bl,w,rep);
          }
          for(const auto& bb:l.blocks())if(bb.left_charge==qb){
            if(compiled)gemm(Family::op,Mul(bb.physical_size,dout),bw,Mul(kp,din),rep);
            else gemm(Family::op,bb.physical_size,Mul(bw,dout),d,rep);
            out.Route(Product({bb.physical_size,bw,dout}),rep);
            if(compiled)tensor({bb.physical_size,bl,dout,w},{0,2},{1,3},{0,1},{2,3},rep);
            else tensor({bb.physical_size,bl,dout,w},{0},{1,2,3},{0,1},{2,3},rep);
            if(!borrow_bra)out.Route(Product({bl,bb.physical_size,bb.right_size}),rep);
            gemm(Family::bra,bb.right_size,Mul(dout,w),Mul(bb.physical_size,bl),rep);
            out.Route(Product({bb.right_size,dout,w}),Mul(2,rep));
            tensor({bb.right_size,dout,w},{0},{1,2},{0,1},{2},rep);
            merge(Mul(bb.right_size,dout),w,span,rep);
          }
          return;
        }
        const S mid=spins[h-1].right_dim;
        for(S a=0;a<h;++a){
          const S ma=basis.charge_size(a),mb=basis.charge_size((kb.physical_charge+h-a)%h);
          if(!ma||!mb)continue;
          Classes(mb,p.j,[&](S j,S jc){
            const S jr=Mul(rep,jc),ket=Product({jr,j,ma});
            out.Route(Mul(kl,w),ket);gemm(Family::ket,Mul(bl,din),w,kl,ket);
            // Grouped physical-index copies have product-basis offsets.
            // Use a conservative all-remote bound for these two copy kinds.
            if(routing&&grid.rows*grid.columns>1)out.geometric.route+=double(kl)*w*ket;
            out.Route(Product({bw,din,j,ma}),jr);
            tensor({bl,din,j,ma,w},{0,1},{2,3,4},{3},{2,0,1,4},jr);
            gemm(Family::op,d,Product({j,bw,din}),ma,jr);factors(0,Mul(j,bl),w,jr);
            for(S ap=0;ap<h;++ap)Classes(basis.charge_size(ap),p.v,[&](S v,S vc){
              const S vr=Mul(jr,vc),cols=Product({j,bw,mid});
              gemm(Family::op,v,cols,d,vr);out.Route(Mul(v,cols),vr);
              tensor({v,j,bl,mid,w},{0},{1,2,3,4},{1},{0,2,3,4},vr);
              gemm(Family::op,d,Product({v,bw,mid}),j,vr);factors(h,Mul(v,bl),w,vr);
              for(const auto& bb:l.blocks())if(bb.left_charge==qb)
                Classes(basis.charge_size((bb.physical_charge+h-ap)%h),p.w,[&](S z,S zc){
                  const S zr=Mul(vr,zc),br=Mul(zr,z),rhs=Product({v,bw,dout});
                  gemm(Family::op,z,rhs,d,zr);out.Route(Mul(z,rhs),zr);
                  tensor({z,v,bl,dout,w},{0},{1,2,3,4},{0,1,2},{3,4},zr);
                  out.Route(Product({v,bl,bb.right_size}),br);
                  if(routing&&grid.rows*grid.columns>1)out.geometric.route+=double(v)*bl*bb.right_size*br;
                  gemm(Family::bra,bb.right_size,Mul(dout,w),Mul(v,bl),br);
                  out.Route(Product({bb.right_size,dout,w}),Mul(2,br));
                  tensor({bb.right_size,dout,w},{0},{1,2},{0,1},{2},br);
                  merge(Mul(bb.right_size,dout),w,span,rep,br/rep);
                });
            });
          });
        }
      });
    }
  }
  if(out.factor_uses){
    out.unique_factors=Mul(h,site_width);
    for(S i=0;i<out.unique_factors;++i)
      out.unique_factor_entries=CheckedAdd(out.unique_factor_entries,Product({4,spins[i].left_dim,spins[i].right_dim}));
  }
  out.FactorMode(false);
  return out;
}
}
#endif
