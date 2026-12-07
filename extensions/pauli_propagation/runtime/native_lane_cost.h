#ifndef SAM_MPO_MEASUREMENT_NATIVE_LANE_COST_H_
#define SAM_MPO_MEASUREMENT_NATIVE_LANE_COST_H_

#include "native_column_lane_partition.h"
#include <cmath>
#include <array>
#include <map>
#include <tuple>

namespace sam::mpo_measurement::lane_cost {
using S=std::size_t;
using lane_partition::CheckedAdd;
using lane_partition::Intervals;
using Groups=std::vector<Intervals>;
inline S Mul(S a,S b) {
  if(a && b>std::numeric_limits<S>::max()/a)throw std::overflow_error("lane cost product overflow");
  return a*b;
}
struct Panel { S dm,dn,dk; };
inline Panel GemmPanel(S m,S n,S k,S elements) {
  if(!m||!n||!k||!elements)throw std::invalid_argument("empty lane GEMM panel");
  const S dk=std::min({k,S{4096},elements});
  const S dm=std::min(m,elements/dk);
  return {dm,std::min(n,elements/std::max(dm,dk)),dk};
}
enum class Family { ket,op,bra };
struct Term { S m,columns_per_width,k,repetitions; Family family=Family::ket; };
struct GridGeometry { S rows,columns,tile; };
// In every cyclic period an owner has tile entries. An arbitrary subwindow
// of the remaining period contains at most one tile's worth for that owner.
// This expression also works when processes*tile is unrepresentable.
inline S OwnerBound(S length,S processes,S tile) {
  if(!processes||!tile)throw std::invalid_argument("empty lane ownership geometry");
  const S blocks=length/tile;
  return CheckedAdd(Mul(blocks/processes,tile),blocks%processes?tile:length%tile);
}
inline S PanelOwnerSum(S length,S step,S processes,S tile) {
  return CheckedAdd(Mul(length/step,OwnerBound(step,processes,tile)),
                    OwnerBound(length%step,processes,tile));
}
struct Shape {
  std::vector<Term> gemms;
  // Global tensor entries presented to the routes. Includes aliasable routes.
  S fixed_route_elements=0,route_elements_per_width=0;
  S donor_rows=0; // Sum of owner-zero row counts across nonempty publication slots.
};
struct Features {
  S multiply_adds=0,gemm_calls=0,route_elements=0,pieces=0,critical_local_macs=0,surface=0,donor=0;
};
inline Features Add(Features a,Features b) {
  return {CheckedAdd(a.multiply_adds,b.multiply_adds),CheckedAdd(a.gemm_calls,b.gemm_calls),
          CheckedAdd(a.route_elements,b.route_elements),CheckedAdd(a.pieces,b.pieces),
          CheckedAdd(a.critical_local_macs,b.critical_local_macs),CheckedAdd(a.surface,b.surface),CheckedAdd(a.donor,b.donor)};
}
// Separability sums the eight Cartesian full/tail classes without enumerating them.
inline std::array<S,3> LogicalFeatures(S m,S n,S k,Panel p,const GridGeometry& g,Family family) {
  if(!m||!n||!k||!p.dm||!p.dn||!p.dk||p.dm>m||p.dn>n||p.dk>k)
    throw std::invalid_argument("invalid logical GEMM panel geometry");
  const S nm=1+(m-1)/p.dm,nn=1+(n-1)/p.dn,nk=1+(k-1)/p.dk;
  const S rm=PanelOwnerSum(m,p.dm,g.rows,g.tile),cn=PanelOwnerSum(n,p.dn,g.columns,g.tile);
  const S rk=PanelOwnerSum(k,p.dk,g.rows,g.tile);
  const S lhs=family==Family::bra?Mul(rk,PanelOwnerSum(m,p.dm,g.columns,g.tile)):
      Mul(rm,PanelOwnerSum(k,p.dk,g.columns,g.tile));
  return {Mul(Mul(rm,cn),k),CheckedAdd(Mul(lhs,nn),CheckedAdd(Mul(Mul(rk,cn),nm),Mul(Mul(rm,cn),nk))),
          Mul(Mul(nm,nn),nk)};
}
inline Features Measure(const Shape& shape,S width,S elements,const GridGeometry* grid=nullptr,bool unified=false) {
  if(shape.gemms.empty()||!width)throw std::invalid_argument("empty lane shape");
  Features f{0,0,CheckedAdd(shape.fixed_route_elements,Mul(width,shape.route_elements_per_width)),1};
  if(unified) {
    if(!grid||!shape.donor_rows)throw std::invalid_argument("missing unified output geometry");
    f.donor=Mul(shape.donor_rows,OwnerBound(width,grid->columns,grid->tile));
  }
  for(const auto& term:shape.gemms) {
    if(!term.repetitions)throw std::invalid_argument("empty lane GEMM multiplicity");
    const S n=Mul(width,term.columns_per_width);
    const Panel p=GemmPanel(term.m,n,term.k,elements);
    const S calls=Mul(Mul(1+(term.m-1)/p.dm,1+(n-1)/p.dn),1+(term.k-1)/p.dk);
    f.gemm_calls=CheckedAdd(f.gemm_calls,Mul(term.repetitions,calls));
    f.multiply_adds=CheckedAdd(f.multiply_adds,Mul(Mul(term.m,n),Mul(term.k,term.repetitions)));
    if(unified) {
      const auto x=LogicalFeatures(term.m,n,term.k,p,*grid,term.family);
      f.critical_local_macs=CheckedAdd(f.critical_local_macs,Mul(term.repetitions,x[0]));
      f.surface=CheckedAdd(f.surface,Mul(term.repetitions,x[1]));
    } else if(grid) {
      // Sum the full and tail row/column panel classes. Inner panel lengths
      // sum exactly to k, independent of their subdivision.
      const S rows=PanelOwnerSum(term.m,p.dm,grid->rows,grid->tile);
      const S columns=PanelOwnerSum(n,p.dn,grid->columns,grid->tile);
      f.critical_local_macs=CheckedAdd(f.critical_local_macs,Mul(Mul(rows,columns),Mul(term.k,term.repetitions)));
    }
  }
  return f;
}
struct Model : Features {
  double kernel_seconds=0,library_seconds=0,protocol_seconds=0,route_seconds=0;
  double seconds_per_mac=0,seconds_per_call=0,seconds_per_route_element=0,seconds_per_piece=0;
  double seconds_per_critical_local_mac=0;
  bool unified=false;
  std::array<double,3> coefficients{};
};
inline void Nonnegative(double v) {
  if(!std::isfinite(v)||v<0)throw std::invalid_argument("invalid lane cost or timing");
}
inline Model Fit(Features seen,double kernel,double library,double protocol,double route) {
  for(double t:{kernel,library,protocol,route})Nonnegative(t);
  if(!seen.multiply_adds||!seen.gemm_calls||!seen.route_elements||!seen.pieces||!kernel||
      seen.critical_local_macs>seen.multiply_adds)
    throw std::invalid_argument("missing lane calibration work or elapsed time");
  // Use disjoint observed timers. Bound rounding at timer resolution. All rates
  // are effective rates for this allocation and this finite reference workload.
  const double parts=library+protocol+route;
  Nonnegative(parts);
  const double scale=parts>kernel?kernel/parts:1.;
  Model m;static_cast<Features&>(m)=seen;
  m.kernel_seconds=kernel;m.library_seconds=library;m.protocol_seconds=protocol;m.route_seconds=route;
  m.seconds_per_mac=scale*library/seen.multiply_adds;
  if(seen.critical_local_macs)m.seconds_per_critical_local_mac=scale*library/seen.critical_local_macs;
  m.seconds_per_call=scale*protocol/seen.gemm_calls;
  m.seconds_per_route_element=scale*route/seen.route_elements;
  m.seconds_per_piece=std::max(0.,kernel-parts)/seen.pieces;
  return m;
}
inline double Seconds(const Model& m,Features f) {
  for(double v:{m.seconds_per_mac,m.seconds_per_critical_local_mac,m.seconds_per_call,
                m.seconds_per_route_element,m.seconds_per_piece})Nonnegative(v);
  if(bool(m.critical_local_macs)!=bool(f.critical_local_macs)||f.critical_local_macs>f.multiply_adds)
    throw std::invalid_argument("inconsistent lane ownership cost");
  if(m.unified)for(double v:m.coefficients)Nonnegative(v);
  const double library=m.unified?m.coefficients[0]*f.critical_local_macs+m.coefficients[1]*f.surface+m.coefficients[2]*f.gemm_calls:
      m.critical_local_macs?m.seconds_per_critical_local_mac*f.critical_local_macs:
                                             m.seconds_per_mac*f.multiply_adds;
  const double t=library+m.seconds_per_call*f.gemm_calls+
                 m.seconds_per_route_element*f.route_elements+m.seconds_per_piece*f.pieces;
  Nonnegative(t);
  if(f.pieces && !t)throw std::invalid_argument("zero lane work prediction");
  return t;
}
inline Features GroupFeatures(const Intervals& owned,const Intervals& input,
                             const std::vector<Shape>& shapes,S elements,const GridGeometry* grid=nullptr,bool unified=false) {
  Features sum;
  for(const auto& p:owned) {
    const auto* origin=lane_partition::Find(input,p.right_charge);
    if(!origin||p.first<origin->first||CheckedAdd(p.first,p.width)>CheckedAdd(origin->first,origin->width))
      throw std::invalid_argument("lane cost interval outside input");
    const auto f=Measure(shapes.at(static_cast<S>(origin-input.data())),p.width,elements,grid,unified);
    if(f.multiply_adds!=p.multiply_adds)throw std::invalid_argument("lane shape MAC mismatch");
    sum=Add(sum,f);
  }
  return sum;
}
struct PlanResult { Groups groups; bool fallback=false; const char* reason="none"; };
constexpr S max_atoms=128,max_transitions=500000;
inline S BoundedAtoms(const Intervals& input,S tile) {
  if(!tile||input.empty())throw std::invalid_argument("empty lane cost geometry");
  S atoms=0;
  for(S i=0;i<input.size();++i) {
    const auto& p=input[i];
    if(!p.width||!p.multiply_adds||p.multiply_adds%p.width||(i&&p.right_charge<=input[i-1].right_charge))
      throw std::invalid_argument("invalid lane cost interval");
    const S end=CheckedAdd(p.first,p.width);
    const S count=1+(end-1)/tile-p.first/tile;
    atoms=CheckedAdd(atoms,count);
  }
  return atoms;
}
inline bool Fits(S atoms,S groups) {
  return atoms && atoms<=max_atoms && groups && groups<=max_transitions/atoms/atoms;
}
// Search only the geometry, never the dynamic program, when choosing resolution.
inline bool RefinedFits(S atoms,S groups,S max_terms) {
  if(!Fits(atoms,groups))return false;
  // Two complete DP passes and the per-span GEMM term evaluations. The
  // conservative bound is independent of bond dimension and number of charges.
  const S transitions=2*groups*(atoms*(atoms+1)/2);
  const S spans=atoms*(atoms+1)/2;
  return transitions<=max_transitions && max_terms<=(max_transitions-transitions)/spans;
}
inline S RefinedStep(const Intervals& input,S tile,S groups,S max_terms=1) {
  S step=tile;
  while(step>1) {
    const S finer=step/2;
    if(!RefinedFits(BoundedAtoms(input,finer),groups,max_terms))break;
    step=finer;
  }
  return step;
}
inline void ValidateReference(const Intervals& input,const Groups& ref,S teams) {
  if(input.empty()||!teams||ref.size()!=teams)throw std::invalid_argument("inconsistent lane reference geometry");
  S charge=0,next=input[0].first;
  for(const auto& assigned:ref) {
    if(assigned.empty())throw std::invalid_argument("empty lane reference group");
    for(S i=0;i<assigned.size();++i) {
      const auto& p=assigned[i];
      if(charge>=input.size()||!p.width||p.first!=next||p.right_charge!=input[charge].right_charge||
          (i && assigned[i-1].right_charge==p.right_charge))
        throw std::invalid_argument("discontinuous lane reference");
      const auto& origin=input[charge];
      if(!origin.width||!origin.multiply_adds||origin.multiply_adds%origin.width||
          p.multiply_adds!=Mul(origin.multiply_adds/origin.width,p.width))
        throw std::invalid_argument("lane reference MAC mismatch");
      next=CheckedAdd(next,p.width);
      const S end=CheckedAdd(origin.first,origin.width);
      if(next>end)throw std::invalid_argument("lane reference exceeds input");
      if(next==end && ++charge<input.size())next=input[charge].first;
    }
  }
  if(charge!=input.size())throw std::invalid_argument("incomplete lane reference");
}
struct Score {
  double critical=std::numeric_limits<double>::infinity();
  S pieces=0,calls=0,routes=0;
};
inline auto CompactKey(const Score& score) {
  return std::tie(score.calls,score.routes,score.pieces,score.critical);
}
// Bounds the DP matrix, two state rows, predecessor table, atom lists and
// temporary interval vectors. Shape/telemetry and returned arms are separate.
inline S PlannerBytes(S atoms,S groups,bool unified=false) {
  if(!Fits(atoms,groups))return 0;
  const S side=atoms+1;
  return CheckedAdd(Mul(Mul(side,side),sizeof(Features)+(unified?sizeof(Features)+12*sizeof(S):0)),
      Mul(side,groups*sizeof(S)+2*sizeof(Score)+24*sizeof(S)+4*sizeof(ColumnLaneInterval)));
}
inline PlanResult Plan(const Intervals& input,const std::vector<Shape>& shapes,const Groups& coarse,
                       const std::vector<Model>& models,S tile,S elements,bool refined=false,
                       const GridGeometry* grid=nullptr,const Model* shared=nullptr) {
  const S teams=models.size(),atoms=BoundedAtoms(input,tile);
  if(shared&&(!shared->unified||!grid||!refined))
    throw std::invalid_argument("invalid shared lane model configuration");
  if(!teams||(!refined&&(teams>atoms||grid))||coarse.size()!=teams||shapes.size()!=input.size()||!elements)
    throw std::invalid_argument("inconsistent lane cost descriptions");
  ValidateReference(input,coarse,teams);
  Score reference;reference.critical=0;
  S donor_cap=0;
  for(S g=0;g<teams;++g) {
    const auto& model=shared?*shared:models[g];
    if(!model.multiply_adds||!model.gemm_calls||!model.route_elements||!model.pieces||!model.kernel_seconds)
      throw std::invalid_argument("incomplete group model");
    for(double t:{model.kernel_seconds,model.library_seconds,model.protocol_seconds,model.route_seconds})Nonnegative(t);
    const auto f=GroupFeatures(coarse[g],input,shapes,elements,grid,shared!=nullptr);
    donor_cap=std::max(donor_cap,f.donor);
    reference.critical=std::max(reference.critical,Seconds(model,f));
    if(grid) {
      reference.calls=CheckedAdd(reference.calls,f.gemm_calls);
      reference.routes=CheckedAdd(reference.routes,f.route_elements);
      reference.pieces=CheckedAdd(reference.pieces,f.pieces);
    }
  }
  if(!refined) {
    for(const auto& group:coarse)for(const auto& p:group) {
      const auto* origin=lane_partition::Find(input,p.right_charge);
      const S end=CheckedAdd(p.first,p.width);
      if(end!=CheckedAdd(origin->first,origin->width)&&end%tile)
        throw std::invalid_argument("invalid coarse lane cut");
    }
  } else {
    for(const auto& shape:shapes)if(!RefinedFits(atoms,teams,Mul(shape.gemms.size(),shared?8:1)))
      return {coarse,true,"planner_bound"};
  }
  if(teams>atoms||!Fits(atoms,teams))return {coarse,true,"planner_bound"};
  const S side=atoms+1;
  Intervals units;units.reserve(atoms);
  lane_partition::ForAtoms(input,tile,[&](auto p){units.push_back(p);});
  std::vector<Features> spans(side*side);
  std::map<std::pair<S,S>,Features> by_width;
  for(S start=0;start<atoms;++start) {
    Features completed;S width=0;
    for(S end=start;end<atoms;++end) {
      if(end!=start&&units[end].right_charge!=units[end-1].right_charge) {
        completed=spans[start*side+end];width=0;
      }
      width=CheckedAdd(width,units[end].width);
      const auto* base=lane_partition::Find(input,units[end].right_charge);
      const S q=static_cast<S>(base-input.data());
      if(shared) {
        auto cached=by_width.try_emplace({q,width});
        if(cached.second)cached.first->second=Measure(shapes[q],width,elements,grid,true);
        spans[start*side+end+1]=Add(completed,cached.first->second);
      } else spans[start*side+end+1]=Add(completed,Measure(shapes[q],width,elements,grid));
    }
  }
  std::vector<S> predecessor(teams*side);
  std::vector<Score> prev(side),curr(side);
  double limit=std::numeric_limits<double>::infinity();
  // Minimax first. Within its 2% band the legacy policy prefers fewer
  // fragments; the grid policy prefers fewer calls, route entries, fragments.
  for(int pass=0;pass<2;++pass) {
    std::fill(prev.begin(),prev.end(),Score{});prev[0].critical=0;
    for(S g=0;g<teams;++g) {
      std::fill(curr.begin(),curr.end(),Score{});
      for(S end=g+1;end<=atoms-(teams-g-1);++end)for(S start=g;start<end;++start) {
        if(!std::isfinite(prev[start].critical))continue;
        const auto& f=spans[start*side+end];
        if(shared&&f.donor>donor_cap)continue;
        Score trial{std::max(prev[start].critical,Seconds(shared?*shared:models[g],f)),
                    CheckedAdd(prev[start].pieces,f.pieces),CheckedAdd(prev[start].calls,f.gemm_calls),
                    grid?CheckedAdd(prev[start].routes,f.route_elements):0};
        if(trial.critical>limit)continue;
        const auto key=[pass](Score x){return std::make_tuple(pass?x.pieces:S{},pass?x.calls:S{},x.critical);};
        const bool better=pass&&grid?CompactKey(trial)<CompactKey(curr[end]):key(trial)<key(curr[end]);
        if(!std::isfinite(curr[end].critical)||better) {
          curr[end]=trial;predecessor[g*side+end]=start;
        }
      }
      prev.swap(curr);
    }
    if(!std::isfinite(prev[atoms].critical)) {
      if(shared)return {coarse,true,"donor_cap"};
      throw std::runtime_error("no finite adaptive lane partition");
    }
    if(!pass && refined && prev[atoms].critical>reference.critical)return {coarse,true,"reference_faster"};
    if(!pass)limit=prev[atoms].critical<=std::numeric_limits<double>::max()/1.02?
        prev[atoms].critical*1.02:std::numeric_limits<double>::max();
    if(refined)limit=std::min(limit,reference.critical);
  }
  if(grid && reference.critical<=limit && CompactKey(reference)<=CompactKey(prev[atoms]))
    return {coarse,true,"reference_preferred"};
  Groups result(teams);
  for(S g=teams,end=atoms;g>0;--g) {
    const S start=predecessor[(g-1)*side+end];
    auto& out=result[g-1];
    for(S i=start;i<end;++i) {
      const auto& u=units[i];
      if(out.empty()||out.back().right_charge!=u.right_charge)out.push_back(u);
      else {
        out.back().width=CheckedAdd(out.back().width,u.width);
        out.back().multiply_adds=CheckedAdd(out.back().multiply_adds,u.multiply_adds);
      }
    }
    end=start;
  }
  return {std::move(result),false};
}
} // namespace sam::mpo_measurement::lane_cost
#endif
