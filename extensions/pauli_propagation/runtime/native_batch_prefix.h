#ifndef SAM_MPO_MEASUREMENT_NATIVE_BATCH_PREFIX_H_
#define SAM_MPO_MEASUREMENT_NATIVE_BATCH_PREFIX_H_
#include "native_mpo.h"
#include "native_operator_source.h"
#include "native_grouped_mps_geometry.h"
#include "native_singleton_geometry.h"
#include "native_column_lanes.h"
#include "native_complete_column_geometry.h"
#include "mps/native/mpi_native_tensor_runtime.h"
#include "mps/native/native_tensor_route_budget.h"
#include <algorithm>
#include <cstring>
#include <limits>

namespace sam::mpo_measurement::batch_prefix {
namespace p=platform;
namespace n=platform::native_runtime;
using S=std::size_t;
using N=p::ScalapackComplex128;
inline S ResultBytes(S count){
  return n::Add(256,n::Mul(count,sizeof(Result)+sizeof(double)));
}
struct BatchMetadata {
  S result=0,profiles=0;
  bool Fits(S limit)const{return result<=limit&&profiles<=limit-result;}
};
inline BatchMetadata RequiredBatchMetadata(S count,S sites,const Options& o){
  if(!count)return {};
  const bool profiles=o.column_groups!=1||o.column_grid[0];
  return {ResultBytes(count),profiles?n::Add(ColumnTeamSelections::Pool::HeaderBytes(n::Add(count,1)),
      n::Mul(count,ColumnTeamSelections::Pool::PageBytes(sites))):0};
}
inline bool SameFactorDescriptor(const MpoQuery& a,const MpoQuery& b,S i){
  if(a.physical_source||b.physical_source){
    if(!a.physical_source||!b.physical_source)return false;
    const auto& x=a.physical_source->catalog();const auto& y=b.physical_source->catalog();
    return x.generation()==y.generation()&&x[i].logical_site==y[i].logical_site&&
        x[i].left_dim==y[i].left_dim&&x[i].right_dim==y[i].right_dim&&x[i].content==y[i].content;
  }
  const auto& x=a.spins[i];const auto& y=b.spins[i];
  return x.left_dim==y.left_dim&&x.right_dim==y.right_dim&&x.coefficients.size()==y.coefficients.size()&&
      !std::memcmp(x.coefficients.data(),y.coefficients.data(),x.coefficients.size()*sizeof(double));
}
// Check agreed the complete descriptors. Only handle identity and previously
// earned content proofs can differ by rank and require a vote.
template<class Vote> bool DuplicateWithVote(const MpoQuery& a,const MpoQuery& b,Vote vote){
  for(S i=0;i<SpinCount(a);++i){
    if(!SameFactorDescriptor(a,b,i))return false;
  }
  if(!a.physical_source)return true;
  bool known=true;
  if(a.physical_source!=b.physical_source)for(S i=0;i<SpinCount(a)&&known;++i)
    known=a.physical_source->VerifiedContent(i)&&b.physical_source->VerifiedContent(i);
  return vote(known);
}
inline bool ProvenDuplicate(const MpoQuery& a,const MpoQuery& b){
  return DuplicateWithVote(a,b,[](bool known){return known;});
}
// Check() validated all factors and collectively agreed the complete queries.
// A caller supplies at least one query and a positive physical column order.
inline S CommonColumns(const std::vector<MpoQuery>& queries,S order,const MpsSiteMap* map=nullptr) {
  auto cut=[&](S matched){return map?map->CompleteSites(matched,order):matched/order;};
  const auto& first=queries.front();
  for(S i=0;i<SpinCount(first);++i) {
    for(S q=1;q<queries.size();++q) {
      const auto& second=queries[q];
      if(!SameFactorDescriptor(first,second,i))return cut(i);
      if(first.physical_source!=second.physical_source&&
          (!first.physical_source->VerifiedContent(i)||!second.physical_source->VerifiedContent(i)))return cut(i);
    }
  }
  return cut(SpinCount(first));
}
inline S EnvironmentPayload(const p::ScalapackNativeGemm& s,const symmetry::ZnChargeSpace& space,S bond,S tile) {
  S bytes=0;
  for(S bra:space.multiplicities())for(S ket:space.multiplicities())if(bra&&ket) {
    const auto local=s.LocalLayout({n::Mul(bra,bond),ket},tile);
    bytes=n::Add(bytes,n::Mul(local.storage_elements,sizeof(N)));
  }
  return bytes;
}
using admission::BoundProduct;
using admission::BoundSum;
using admission::Peak;
inline S ProfileBytes(S columns) {
  return n::Add(ColumnTeamSelections::Pool::HeaderBytes(1),ColumnTeamSelections::Pool::PageBytes(columns));
}
inline S EnvironmentMetadataBytes(S order){
  return n::Add(256,n::Mul(n::Mul(order,order),sizeof(p::NativeDistributedTensor)+512));
}
inline S RollingMetadataBytes(S order,bool active){
  return active?n::Mul(2,EnvironmentMetadataBytes(order)):0;
}
inline S DescriptorBytes(S blocks,S env_slots) {
  return n::Add(4096,n::Mul(n::Add(blocks,n::Mul(2,env_slots)),sizeof(p::NativeDistributedTensor)+512));
}
inline S PlanningBytes(S order,S groups) {
  return n::Add(n::Mul(n::Mul(2,groups),sizeof(lane_partition::Intervals)),
      n::Mul(n::Mul(order,n::Add(4,n::Mul(2,groups))),sizeof(ColumnLaneInterval)));
}
inline S GroupedAllowance(const Options& o) {
  return o.enable_grouped_columns?std::min(o.compiled_cache_limit_bytes,o.workspace_limit_bytes/4):0;
}
inline S PreparedAllowance(const Options& o) {
  return o.enable_prepared_routes?o.prepared_cache_limit_bytes:0;
}
inline S GroupedStageLimit(const Options& o) {return o.workspace_limit_bytes-GroupedAllowance(o);}
inline bool GroupedRouteFits(const Options& o,S peers){
  const S limit=GroupedStageLimit(o);
  return limit>=3*sizeof(N)&&p::NativeTensorRouteWorkspaceBytes(o.frame_elements,peers)<=limit;
}
inline grouped_mps::Panels PreferredSitePanels(const Options& o,S site,const symmetry::ZnTensorLayout& layout,
    const symmetry::ZnColumnBasis& basis,ColumnSpins spins,S width,S peers,bool mapped){
  auto plan=grouped_mps::Preferred(o,site,layout,basis,width);
  plan.pauli_grouped=width==1&&o.enable_grouped_columns&&
      (!mapped||(!singleton::IdentityColumn(spins,basis.rows(),o.enable_identity_shortcuts)&&
          singleton::PauliShape(basis,spins,GroupedAllowance(o)).has_value()&&GroupedRouteFits(o,peers)));
  return plan;
}
inline grouped_mps::Panels MinimumSitePanels() {return {1,1,1,1,false};}
template<class Fits>
std::optional<grouped_mps::Panels> SelectSitePanels(grouped_mps::Panels plan,bool mapped,Fits fits) {
  // The caller votes on every candidate on the session that owns admission.
  do{
    if(fits(plan))return plan;
  }while(mapped&&plan.Reduce(true));
  return std::nullopt;
}
inline void ApplySitePanels(Options& o,S site,const grouped_mps::Panels* plan) {
  o.right_panel=plan?plan->right:grouped_mps::RequestedRightPanel(o,site);
  if(plan){
    o.enable_prepared_routes=plan->prepared;
    o.enable_grouped_columns=plan->pauli_grouped;
  }
}
// Retain the positional entry's conservative workspace model.
template<class Storage> S ColumnTemporaryBytes(Storage storage,const symmetry::ZnTensorLayout& layout,
    ColumnSpins spins,S tile,S right_panel,const symmetry::ZnColumnBasis& basis) {
  const auto& left=layout.left().multiplicities();const auto& right=layout.right().multiplicities();
  const S bl=*std::max_element(left.begin(),left.end()),br=*std::max_element(right.begin(),right.end());
  const S panel=std::min(br,right_panel);
  S bond=spins[0].left_dim;
  for(S i=0;i<basis.rows();++i)bond=std::max(bond,spins[i].right_dim);
  const S phys=basis.dimension();
  const auto& sizes=layout.physical().multiplicities();
  const S pmax=*std::max_element(sizes.begin(),sizes.end());
  // LocalLayout includes block-cyclic tails and the rank's minimum leading
  // dimension. Local extents are monotone in each global dimension. Cover
  // each actual flattening from ColumnStep with the maximum active extent.
  S largest=0;
  auto include=[&](std::initializer_list<S> rows,std::initializer_list<S> columns) {
    const S r=BoundProduct(rows),c=BoundProduct(columns);
    if(r>INT_MAX||c>INT_MAX||BoundProduct({r,c})==admission::saturated)largest=admission::saturated;
    else largest=std::max(largest,storage(r,c,tile));
  };
  include({bl},{pmax,br});                 // routed ket
  include({bl,bond},{pmax,panel});         // contracted incoming environment
  include({pmax,bond},{bl,panel});         // grouped operator input / output
  include({pmax},{bl,bond,panel});         // physical projection
  include({phys},{bl,bond,panel});         // computational basis
  include({2,bond},{phys/2,bl,panel});     // sequential spin operator input / output
  include({2,bond},{2,bond});              // sequential spin operator
  include({phys},{pmax});include({pmax},{phys});
  include({pmax,bl},{bond,panel});         // projected bra
  include({pmax,bl},{br});                 // routed bra
  include({br},{bond,panel});              // bra GEMM output
  include({br,bond},{panel});              // routed contribution
  // ket, x, y, projected, bra, contribution, small operator and one route copy.
  return BoundProduct({8,largest,sizeof(N)});
}
template<class Storage> S SiteTemporary(Storage storage,const symmetry::ZnTensorLayout& layout,
    const symmetry::ZnColumnBasis& basis,ColumnSpins spins,S tile,S width,grouped_mps::Panels plan,
    bool streaming_g=true,const Options* mapped=nullptr) {
  if(width==2)return grouped_mps::Temporary(storage,layout,basis,spins,tile,plan,streaming_g);
  if(!mapped)return ColumnTemporaryBytes(storage,layout,spins,tile,plan.right,basis);
  const auto need=singleton::Temporary(storage,layout,basis,spins,tile,plan.right,
      mapped->enable_identity_shortcuts,plan.pauli_grouped);
  if(need.lp64)return need.bytes;
  if(plan.right==1&&!plan.prepared&&!plan.pauli_grouped)
    throw std::overflow_error("MPO minimum mapped singleton matrix exceeds LP64");
  return admission::saturated;
}
inline complete_column::Topology ColumnTopology(const p::ScalapackNativeGemm& s,const Options& o,
    const std::vector<S>& widths,S right_bond) {
  const S rows=n::Mul(*std::max_element(widths.begin(),widths.end()),right_bond);
  return complete_column::Choose(s.logical_size(),s.grid(),o.column_groups,o.column_grid,widths,rows,o.tile);
}
// Unit-width grouped GEMM work is a metadata-only scheduling proxy. The
// sequential kernel and grouped fallbacks use the same proven output partition.
inline lane_partition::Intervals CompleteIntervals(const symmetry::ZnTensorLayout& layout,
    ColumnSpins spins,bool identity,S width,const symmetry::ZnColumnBasis& basis,grouped_mps::Panels panels) {
  const auto& widths=layout.right().multiplicities();
  const S dl=spins[0].left_dim,dr=spins[width*layout.order()-1].right_dim;
  std::vector<S> units(widths.size());
  for(const auto& ket:layout.blocks()) {
    auto& unit=units[ket.right_charge];
    for(S qb=0;qb<layout.order();++qb) {
      const S bl=layout.left().multiplicity(qb);
      if(!bl)continue;
      if(width==2){
        // Per right-ket coordinate, using the preferred pre-shrink geometry.
        // This is a partition weight only. Actual GEMMs count their own MACs.
        const S h=basis.rows(),d=basis.dimension(),mid=spins[h-1].right_dim;
        S factor_cost[2]{};
        for(S i=0;i<2*h;++i)factor_cost[i/h]=n::Add(factor_cost[i/h],
            n::Mul(n::Mul(2*d,spins[i].left_dim),spins[i].right_dim));
        for(S a=0;a<h;++a){
          const S ma=basis.charge_size(a),mb=basis.charge_size((ket.physical_charge+h-a)%h);
          if(!ma||!mb)continue;
          const S ket_work=n::Mul(n::Mul(dl,ma),n::Add(ket.left_size,d));
          unit=n::Add(unit,n::Mul(n::Mul(bl,mb),n::Add(ket_work,factor_cost[0])));
          const S tiles=1+(mb-1)/panels.j;
          for(S ap=0;ap<h;++ap){
            const S v=basis.charge_size(ap);
            S per_v=n::Add(n::Mul(n::Mul(2*d,mb),mid),n::Mul(tiles,factor_cost[1]));
            for(const auto& bra:layout.blocks())if(bra.left_charge==qb){
              const S mw=basis.charge_size((bra.physical_charge+h-ap)%h);
              per_v=n::Add(per_v,n::Mul(n::Mul(tiles,mw),n::Mul(dr,n::Add(d,bra.right_size))));
            }
            unit=n::Add(unit,n::Mul(n::Mul(bl,v),per_v));
          }
        }
        continue;
      }
      const S ket_input=n::Mul(ket.physical_size,dl);
      unit=n::Add(unit,n::Mul(n::Mul(bl,ket.left_size),ket_input));
      for(const auto& bra:layout.blocks())if(bra.left_charge==qb) {
        if(identity&&bra.physical_charge!=ket.physical_charge)continue;
        const S projection=n::Mul(n::Mul(bl,dr),bra.physical_size);
        if(!identity)unit=n::Add(unit,n::Mul(projection,ket_input));
        unit=n::Add(unit,n::Mul(projection,bra.right_size));
      }
    }
  }
  lane_partition::Intervals source;source.reserve(widths.size());
  for(S q=0;q<widths.size();++q)if(widths[q])
    source.push_back({q,0,widths[q],n::Mul(widths[q],std::max(S{1},units[q]))});
  return source;
}

inline S StreamingColumnBytes(S kernel,ColumnSpins spins) {
  // ColumnTemporaryBytes already covers the active G. Only its descriptor
  // lease is additional in streaming mode. Whole-column residency is optional.
  return BoundSum({kernel,spins.query.physical_source?ColumnFactorCache::MetadataBytes(1):0});
}
inline bool SourceFits(ColumnSpins spins,S count,S rank,S peers,S safety,S workspace,Statistics* stats){
  if(!spins.query.physical_source)return true;
  for(S i=0;i<count;++i){
    const auto rejection=spins.query.physical_source->LoadRejection(spins.first+i,rank,peers,safety,workspace);
    if(!rejection)continue;
    if(stats&&!stats->source_workspace_rejection)stats->source_workspace_rejection=rejection;
    return false;
  }
  return true;
}
// Metadata-only upper envelope before the batch allocates its common cut.
// Child layouts have identity BLACS order. Bounding each compact interval by
// its entire right charge avoids constructing any child session or partition.
inline Peak ForecastColumn(const p::ScalapackNativeGemm& s,const p::NativeZnTensor& column,
    ColumnSpins spins,const Options& o,S col,const symmetry::ZnColumnBasis& basis,Statistics* stats=nullptr,S width=1,bool mapped=false) {
  const auto& layout=*column.layout;
  const auto& widths=layout.right().multiplicities();
  const S order=basis.rows(),dl=spins[0].left_dim,dr=spins[width*order-1].right_dim;
  const S published=EnvironmentPayload(s,layout.right(),dr,o.tile);
  const auto parent_storage=[&](S r,S c,S tile){return s.LocalLayout({r,c},tile).storage_elements;};
  const S scratch=BoundSum({o.workspace_limit_bytes,s.safety_reserve_bytes()});
  // A mapped site can always reach this plan collectively at execution.
  // Legacy positional forecasts still reserve the requested panel and cache.
  const auto selection=ColumnTopology(s,o,widths,dr);
  const S peers=s.logical_size()/selection.count;
  const auto plan=mapped?MinimumSitePanels():PreferredSitePanels(o,col,layout,basis,spins,width,peers,false);
  const S grouped=plan.pauli_grouped?GroupedAllowance(o):0;
  const S prepared=plan.prepared?PreparedAllowance(o):0;
  if(!SourceFits(spins,width*order,s.logical_rank()%peers,peers,s.safety_reserve_bytes(),o.workspace_limit_bytes,stats))
    return {admission::saturated,admission::saturated,admission::saturated};
  auto temporary=[&](auto storage){return SiteTemporary(storage,layout,basis,spins,o.tile,width,plan,true,mapped?&o:nullptr);};
  if(selection.count==1) {
    const S tmp=temporary(parent_storage);
    return admission::KernelPhase(BoundSum({published,StreamingColumnBytes(tmp,spins)}),
        scratch,grouped,prepared);
  }
  const S size=s.logical_size()/selection.count,slot=s.logical_rank()%size;
  const auto grid=selection.grid;
  const auto child_storage=[&](S r,S c,S tile) {
    const S local_rows=panel::OwnedPrefix(r,tile,grid[0],slot/grid[1]);
    const S local_cols=panel::OwnedPrefix(c,tile,grid[1],slot%grid[1]);
    return BoundProduct({std::max(S{1},local_rows),local_cols});
  };
  S copies=0,transfers=column.blocks.size(),partial=0;
  for(const auto& block:column.blocks) {
    const auto& a=block.matrix;
    copies=BoundSum({copies,BoundProduct({sizeof(N),child_storage(a.shape[0],a.shape[1],a.tile)})});
  }
  const auto& left=layout.left().multiplicities();
  for(S bra:left)if(bra)for(S ket:left)if(ket) {
    transfers=n::Add(transfers,1);
    copies=BoundSum({copies,BoundProduct({sizeof(N),child_storage(n::Mul(bra,dl),ket,o.tile)})});
  }
  for(S bra:widths)if(bra)for(S ket:widths)if(ket)
    partial=BoundSum({partial,BoundProduct({sizeof(N),child_storage(n::Mul(bra,dr),ket,o.tile)})});
  const S tmp=StreamingColumnBytes(temporary(child_storage),spins);
  const S env_slots=n::Mul(order,order);
  Peak phases=admission::NestedPhases(copies,partial,tmp,published,lanes::TransferMetadataBytes(transfers),
      lanes::TransferMetadataBytes(env_slots),scratch,grouped,prepared);
  // TryNestedColumn probes child creation while its temporary planning lease
  // is still live. Include that check as well as the execution phases.
  phases.Include(Peak{}.WithLive(0,PlanningBytes(order,selection.count)));
  return phases.WithLive(p::ScalapackNativeGemm::MetadataResidentBytes(size),
      BoundSum({lanes::GroupWorkspace(size),DescriptorBytes(column.blocks.size(),env_slots)}));
}

// First suffix reads the already charged cut. Later suffixes additionally own
// their incoming parent environment. Prefix construction starts with InitialEnv.
inline Peak QueryPeak(const p::ScalapackNativeGemm& s,const std::vector<p::NativeZnTensor>& state,
    const MpoQuery& query,const Options& o,S first,S end,const symmetry::ZnColumnBasis& basis,Statistics* stats=nullptr,const MpsSiteMap* map=nullptr) {
  Peak peak;
  for(S col=first;col<end;++col) {
    const auto& column=state[col];
    const auto site=SiteAt(map,col,basis.rows());
    const ColumnSpins spins{query,site.first_spin};
    const S incoming=(col==first&&first)?0:EnvironmentPayload(s,column.layout->left(),spins[0].left_dim,o.tile);
    peak.Include(ForecastColumn(s,column,spins,o,col,basis,stats,site.width(),map!=nullptr).WithLive(incoming,0));
  }
  return peak;
}
} // namespace sam::mpo_measurement::batch_prefix
#endif
