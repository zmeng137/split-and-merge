#include "native_mpo.h"
#include "symmetry/distributed/scalapack_zn_swap_runtime.h"
#include "native_batch_prefix.h"
#include "native_environment_tree.h"
#include "native_column_lanes.h"
#include "native_complete_column_geometry.h"
#include "native_production_selector.h"
#include "native_grouped_column.h"
#include "native_panel.h"
#include "native_prepared_route.h"
#include "native_panel_geometry.h"
#if !defined(SAM_MPO_LIVE_PRODUCT)
#include "profiling/native_operation_profile.h"
#endif
#include "mps/native/mpi_native_tensor_runtime.h"
#include "mps/native/native_tensor_route_budget.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>

namespace sam::mpo_measurement {
namespace {
namespace p=platform;
namespace n=platform::native_runtime;
using S=std::size_t;
using T=p::NativeDistributedTensor;
using L=p::NativeTensorLayout;
using N=p::ScalapackComplex128;
using V=p::NativeGemmMatrixView;
using Op=p::NativeGemmOperation;
using C=std::complex<double>;
L Layout(std::vector<S> ext,std::vector<S> r,std::vector<S> c,S tile) {
  return {std::move(ext),std::move(r),std::move(c),tile};
}
template<class E,class R,class Cc>
L SafeLayout(const p::ScalapackNativeGemm& s,const E& ext,const R& rows,const Cc& columns,S tile) {
  L result;
  n::Phase(s.borrowed_communicator(),[&]{result=Layout(std::vector<S>(ext.begin(),ext.end()),
      std::vector<S>(rows.begin(),rows.end()),std::vector<S>(columns.begin(),columns.end()),tile);});
  return result;
}
L SafeLayout(const p::ScalapackNativeGemm& s,std::initializer_list<S> ext,
    std::initializer_list<S> rows,std::initializer_list<S> columns,S tile) {
  return SafeLayout<std::initializer_list<S>,std::initializer_list<S>,std::initializer_list<S>>(s,ext,rows,columns,tile);
}
L SafeLayout(const p::ScalapackNativeGemm& s,const std::vector<S>& ext,
    std::initializer_list<S> rows,const std::vector<S>& columns,S tile) {
  return SafeLayout<std::vector<S>,std::initializer_list<S>,std::vector<S>>(s,ext,rows,columns,tile);
}
T Allocate(const p::ScalapackNativeGemm& s,const L& l) {
  return p::AllocateScalapackNativeTensor(s,l,s.borrowed_communicator());
}
T Route(const p::ScalapackNativeGemm& s,const T& x,const L& l,const Options& o,Statistics& stats,PreparedRoutes& prepared) {
  if(o.production_model)o.production_model->Movement(x.matrix.shape[0],x.matrix.shape[1],false);
  const double start=MPI_Wtime();
  T result;
  if((s.logical_size()!=1&&!o.enable_prepared_routes)||!prepared.TensorRoute(x,l,result))
    result=p::RedistributeScalapackNativeTensor(s,x,s,l,s.borrowed_communicator(),o.frame_elements,
      &stats.routes,{o.workspace_limit_bytes});
  stats.route_seconds+=MPI_Wtime()-start;return result;
}
template<class F> T Matrix(const p::ScalapackNativeGemm& s,S rows,S columns,S tile,F f) {
  auto result=Allocate(s,SafeLayout(s,{rows,columns},{0},{1},tile));
  n::Phase(s.borrowed_communicator(),[&]{
    const auto local=s.LocalLayout({rows,columns},tile);
    for(S j=0;j<local.local_columns;++j)for(S i=0;i<local.local_rows;++i) {
      const S row=panel::Global(i,tile,s.grid()[0],local.process_row);
      const S col=panel::Global(j,tile,s.grid()[1],local.process_column);
      const C v=f(row,col);
      n::Require(std::isfinite(v.real())&&std::isfinite(v.imag()),"MPO small matrix nonfinite");
      result.matrix.data[i+j*result.matrix.leading_dimension]={v.real(),v.imag()};
    }
  });
  return result;
}
// Bound each global operand panel, including the potentially transposed bra.
S GemmElements(const Options& o) {
  return std::min<S>((S{256}<<20)/sizeof(N),o.workspace_limit_bytes/(3*sizeof(N)));
}
void Gemm(const p::ScalapackNativeGemm& s,Op ao,const V& a,const V& b,const V& c,
    const Options& o,Statistics& stats,lane_model::Arm* record=nullptr,lane_cost::Family family=lane_cost::Family::ket) {
  const S m=c.shape[0],nn=c.shape[1],k=a.shape[ao==Op::kConjugateTranspose?0:1];
  stats.multiply_adds=n::Add(stats.multiply_adds,n::Mul(n::Mul(m,nn),k));
  const auto [dm,dn,dk]=lane_cost::GemmPanel(m,nn,k,GemmElements(o));
  const bool observe=record||(o.production_model&&o.production_model->Recording());
  const auto calls=observe?stats.gemm.calls:0;
  const double library=observe?stats.gemm.library_seconds:0,protocol=observe?stats.gemm.protocol_seconds:0;
  for(S row=0;row<m;row+=dm)for(S inner=0;inner<k;inner+=dk) {
    auto av=a,bv=b,cv=c;const S mr=std::min(dm,m-row),ki=std::min(dk,k-inner);
    av.origin=ao==Op::kConjugateTranspose?std::array<S,2>{n::Add(av.origin[0],inner),n::Add(av.origin[1],row)}:
        std::array<S,2>{n::Add(av.origin[0],row),n::Add(av.origin[1],inner)};
    av.shape=ao==Op::kConjugateTranspose?std::array<S,2>{ki,mr}:std::array<S,2>{mr,ki};
    bv.origin[0]=n::Add(bv.origin[0],inner);bv.shape={ki,dn};
    cv.origin[0]=n::Add(cv.origin[0],row);cv.shape={mr,dn};
    p::NativeGemmPanelSequence seq;seq.count=(nn-1)/dn+1;
    seq.origin_steps[1][1]=seq.origin_steps[2][1]=dn;
    seq.final_shapes[1][1]=seq.final_shapes[2][1]=(nn-1)%dn+1;
    s.MultiplyRegularPanels(ao,Op::kNoTranspose,{1,0},av,bv,{inner?1.:0.,0},cv,seq,&stats.gemm);
  }
  if(o.production_model&&observe)
    o.production_model->Gemm(family,m,nn,k,{dm,dn,dk},{s.grid()[0],s.grid()[1],o.tile},
        stats.gemm.library_seconds-library,stats.gemm.protocol_seconds-protocol,stats.gemm.calls-calls);
  if(record) {
    n::Require(a.tile==o.tile&&b.tile==o.tile&&c.tile==o.tile&&
        (ao==Op::kConjugateTranspose)==(family==lane_cost::Family::bra)&&stats.gemm.calls>=calls,
        "inconsistent grouped GEMM geometry or calls");
    const lane_cost::GridGeometry grid{s.grid()[0],s.grid()[1],o.tile};
    record->Record(family,lane_cost::LogicalFeatures(m,nn,k,{dm,dn,dk},grid,family),
        stats.gemm.library_seconds-library,stats.gemm.protocol_seconds-protocol,stats.gemm.calls-calls);
  }
}
C Pauli(S a,S out,S in) {
  if(a==0)return out==in?C{1,0}:C{};
  if(a==1)return out!=in?C{1,0}:C{};
  if(a==2)return out==in?C{}:(out==0?C{0,-1}:C{0,1});
  return out==in?(out==0?C{1,0}:C{-1,0}):C{};
}
using singleton::ExactIdentity;
// All physical slices share E. One metadata/descriptor protocol covers them;
// oversized operands retain the original bounded distributed tiling.
void KetBatch(const p::ScalapackNativeGemm& s,const V& e,const V& ket,const V& output,
    S physical,S right,S start,S width,const Options& o,Statistics& stats,lane_model::Arm* record){
  const S m=e.shape[0],k=e.shape[1];
  const auto panel_shape=lane_cost::GemmPanel(m,width,k,GemmElements(o));
  if(panel_shape.dm<m||panel_shape.dn<width||panel_shape.dk<k){
    for(S z=0;z<physical;++z){auto b=ket,c=output;
      b.origin={0,n::Add(n::Mul(z,right),start)};b.shape={k,width};
      c.origin={0,n::Mul(z,width)};c.shape={m,width};
      Gemm(s,Op::kNoTranspose,e,b,c,o,stats,record);++stats.ket_gemms;
    }
    return;
  }
  auto b=ket,c=output;b.origin={0,start};b.shape={k,width};c.shape={m,width};
  p::NativeGemmPanelSequence sequence;sequence.count=physical;
  sequence.origin_steps[1][1]=right;sequence.origin_steps[2][1]=width;
  const auto calls=stats.gemm.calls;
  const double library=stats.gemm.library_seconds,protocol=stats.gemm.protocol_seconds;
  stats.multiply_adds=n::Add(stats.multiply_adds,n::Mul(n::Mul(n::Mul(m,width),k),physical));
  s.MultiplyRegularPanels(Op::kNoTranspose,Op::kNoTranspose,{1,0},e,b,{0,0},c,sequence,&stats.gemm);
  n::Require(stats.gemm.calls-calls==physical,"MPO physical ket batch count differs");
  ++stats.ket_batches;stats.ket_gemms=n::Add(stats.ket_gemms,physical);
  const double elapsed_library=(stats.gemm.library_seconds-library)/physical;
  const double elapsed_protocol=(stats.gemm.protocol_seconds-protocol)/physical;
  const lane_cost::GridGeometry grid{s.grid()[0],s.grid()[1],o.tile};
  for(S z=0;z<physical;++z){
    if(o.production_model)o.production_model->Gemm(lane_cost::Family::ket,m,width,k,panel_shape,grid,
        elapsed_library,elapsed_protocol,1);
    if(record)record->Record(lane_cost::Family::ket,
        lane_cost::LogicalFeatures(m,width,k,panel_shape,grid,lane_cost::Family::ket),elapsed_library,elapsed_protocol,1);
  }
}
void Observe(const p::ScalapackNativeGemm& s,const ProgressObserver& observer,const char* stage,S col,S panel,
    Statistics& stats,const std::vector<T>* environment=nullptr,const lane_partition::Intervals* child_intervals=nullptr) {
  n::Phase(s.borrowed_communicator(),[&]{if(observer)observer(Progress{stage,col,panel,&stats,environment,child_intervals});});
}
S BlockIndex(const symmetry::ZnTensorLayout& layout,S left,S phys) {
  const auto* found=layout.block(left,phys);n::Require(found,"MPO block absent");
  return static_cast<S>(found-layout.blocks().data());
}
using Environments=std::vector<T>;
Environments Env(const p::ScalapackNativeGemm& s,const symmetry::ZnChargeSpace& space,S bond,S tile) {
  Environments result;const S order=space.order();
  n::Phase(s.borrowed_communicator(),[&]{result.resize(n::Mul(order,order));});
  for(S a=0;a<order;++a)for(S b=0;b<order;++b)
    if(space.multiplicity(a)&&space.multiplicity(b))
      result[a*order+b]=Allocate(s,SafeLayout(s,{space.multiplicity(a),bond,space.multiplicity(b)},{0,1},{2},tile));
  return result;
}
struct GroupedColumn {
  std::optional<local::MemoryReservation> metadata;
  std::vector<T> blocks;
};

#include "native_compiled_column.inc"
void CheckQuery(const p::ScalapackNativeGemm& session,const MpoQuery& query,S spins,n::U& hash,const MpsSiteMap* map,S rows) {
  n::Word(hash,query.physical_source?1:0);
  if(query.physical_source) {
    const auto& catalog=query.physical_source->catalog();
    n::Require(query.spins.empty()&&catalog.size()==spins&&catalog.BoundTo(session.ledger()),
        "MPO physical source representation/count/session mismatch");
    if(map){
      n::Require(catalog.generation()==map->generation,"MPO source map generation mismatch");
      for(S i=0;i<spins;++i)n::Require(catalog[i].logical_site==map->LogicalSpin(i,rows),"MPO factor chain disagrees with site map");
    }else catalog.RequireCanonicalOrder();
    for(auto byte:catalog.generation())n::Word(hash,byte);
    // Catalog construction verified spin order, LP64 geometry, endpoints,
    // continuity and nonempty identities before publishing the immutable handle.
    for(S i=0;i<spins;++i) {
      const auto& d=catalog[i];n::Word(hash,d.index);n::Word(hash,d.logical_site);
      n::Word(hash,d.left_dim);n::Word(hash,d.right_dim);
      for(auto byte:d.content)n::Word(hash,byte);
    }
    return;
  }
  if(map)for(S i=0;i<spins;++i)n::Require(map->LogicalSpin(i,rows)==i,"MPO legacy factors require canonical logical order");
  n::Require(query.spins.size()==spins,"MPO spin count differs from state");
  for(S i=0;i<spins;++i) {
    const auto& t=query.spins[i];
    n::Require(t.left_dim&&t.right_dim&&t.coefficients.size()==n::Mul(n::Mul(t.left_dim,4),t.right_dim),"MPO malformed spin factor");
    n::Require(t.left_dim==(i?query.spins[i-1].right_dim:1),"MPO bond mismatch");
    n::Word(hash,t.left_dim);n::Word(hash,t.right_dim);
    for(double x:t.coefficients) {
      n::Require(std::isfinite(x),"MPO nonfinite coefficient");
      std::uint64_t bits;std::memcpy(&bits,&x,sizeof(bits));n::Word(hash,bits);
    }
  }
  n::Require(query.spins.back().right_dim==1,"MPO right boundary is not singleton");
}
void Check(const p::ScalapackNativeGemm& s,const std::vector<p::NativeZnTensor>& state,
    const MpoQuery* queries,S count,const Options& o,const MpsSiteMap* map=nullptr) {
  const auto comm=s.borrowed_communicator();n::U hash=UINT64_C(14695981039346656037);
  n::Phase(comm,[&]{
    n::Require(!state.empty()&&o.tile&&o.frame_elements&&o.right_panel&&o.workspace_limit_bytes&&
        o.workspace_limit_bytes!=std::numeric_limits<S>::max(),"MPO invalid state/options");
    n::Word(hash,o.production_model!=nullptr);
    if(o.production_model)n::Require(o.production_model->Attached(&s)&&map,"MPO cost model requires its mapped resident team");
    n::Require(o.column_right_panels.empty()||o.column_right_panels.size()==state.size(),
        "MPO column_right_panels length differs from state");
    n::Require(!o.column_groups||s.logical_size()%o.column_groups==0,"MPO column groups must divide query team");
    const auto grid=o.column_grid;
    n::Require(bool(grid[0])==bool(grid[1]),"MPO incomplete column grid");
    if(grid[0]) {
      const S child=n::Mul(grid[0],grid[1]);
      n::Require(s.logical_size()%child==0&&(!o.column_groups||o.column_groups==s.logical_size()/child)&&
          (child!=s.logical_size()||grid==s.grid()),"MPO column grid incompatible with query team");
    }
    n::Require(!o.profile_column||o.column_groups==1,"MPO panel profiling requires a direct column");
    n::Word(hash,o.column_groups);n::Word(hash,grid[0]);n::Word(hash,grid[1]);
    n::Word(hash,o.column_right_panels.size());
    for(S panel:o.column_right_panels) {
      n::Require(panel>0,"MPO column_right_panels entries must be positive");
      n::Word(hash,panel);
    }
    n::Require((o.profile_column==0)==(o.profile_panel==0)&&o.profile_column<=state.size(),
        "MPO invalid profile boundary");
    n::Require(p::NativeTensorRouteWorkspaceBytes(o.frame_elements,s.logical_size())<=o.workspace_limit_bytes &&
        o.workspace_limit_bytes>=3*sizeof(N),"MPO workspace rejected");
    n::Require(state[0].layout!=nullptr,"MPO missing layout");
    const S order=state[0].layout->order();symmetry::ZnColumnBasis basis(order);
    n::Word(hash,count);
    n::Require(o.operator_cache_limit_bytes!=std::numeric_limits<S>::max(),"MPO physical cache requires finite limit");
    const S total=map?n::Add(map->sites.back().first_spin,n::Mul(map->sites.back().width(),order)):n::Mul(state.size(),order);
    n::Word(hash,map!=nullptr);
    if(map){
      for(auto b:map->generation)n::Word(hash,b);
      for(auto b:map->boundary)n::Word(hash,b);
      n::Word(hash,map->center);
      std::uint64_t norm;std::memcpy(&norm,&map->source_norm,sizeof(norm));n::Word(hash,norm);
      for(auto site:map->sites){n::Word(hash,site.first_spin);n::Word(hash,site.columns[0]);n::Word(hash,site.columns[1]);}
    }
    for(S q=0;q<count;++q)CheckQuery(s,queries[q],total,hash,map,order);
    for(S c=0;c<state.size();++c) {
      const auto& st=state[c];n::Require(st.layout&&st.layout->order()==order&&st.blocks.size()==st.layout->blocks().size(),"MPO state layout mismatch");
      n::Require(st.layout->physical()==symmetry::ZnColumnProduct(symmetry::ZnChargeSpace::Physical(basis),SiteAt(map,c,order).width()).space(),"MPO physical basis mismatch");
      if(!o.column_groups&&grid[0]) {
        // An exact auto grid must have a nonempty tile assignment on every
        // column. Reject an impossible grid before the first contraction.
        (void)complete_column::Choose(s.logical_size(),s.grid(),0,grid,st.layout->right().multiplicities(),1,o.tile);
      }
      if(c)n::Require(st.layout->left()==state[c-1].layout->right(),"MPO state bond mismatch");
      for(const auto& space:{&st.layout->left(),&st.layout->right()})for(auto x:space->multiplicities())n::Word(hash,x);
      for(S i=0;i<st.blocks.size();++i) {
        const auto& t=st.blocks[i];const auto& b=st.layout->blocks()[i];const auto& v=t.matrix;
        n::Word(hash,t.layout.tile);
        n::Require(t.layout.extents==std::vector<S>({b.left_size,b.physical_size,b.right_size})&&
            t.layout.row_axes==std::vector<S>({1,0})&&t.layout.column_axes==std::vector<S>({2}),"MPO source tensor layout mismatch");
        const std::array<S,2> sh{n::Mul(b.left_size,b.physical_size),b.right_size};
        n::Require(v.shape==sh&&v.global_shape==sh&&v.origin==std::array<S,2>{0,0}&&v.tile==t.layout.tile&&
            v.grid_identity==s.grid_identity()&&v.lifetime&&v.lease&&v.lease->BelongsTo(s.ledger()),"MPO source binding mismatch");
        n::Int(sh[0]);n::Int(sh[1]);n::Int(v.tile);
        const auto local=s.LocalLayout(sh,v.tile);
        n::Int(v.leading_dimension);
        n::Require(reinterpret_cast<std::uintptr_t>(v.data)%alignof(N)==0,"MPO source data alignment");
        n::Require(v.leading_dimension>=local.leading_dimension&&v.storage_elements>=n::Mul(v.leading_dimension,local.local_columns)&&
            n::Mul(v.storage_elements,sizeof(N))<=v.lease->bytes()&&(!v.storage_elements||v.data),"MPO source storage mismatch");
      }
    }
    for(const auto* edge:{&state.front().layout->left(),&state.back().layout->right()}) {
      S total=0;for(auto x:edge->multiplicities())total=n::Add(total,x);
      n::Require(total==1,"MPO state boundary not singleton");
    }
    n::Word(hash,state.size());n::Word(hash,order);n::Word(hash,o.tile);n::Word(hash,o.frame_elements);n::Word(hash,o.right_panel);n::Word(hash,o.workspace_limit_bytes);n::Word(hash,o.enable_identity_shortcuts);
    n::Word(hash,o.enable_grouped_columns);n::Word(hash,o.compiled_cache_limit_bytes);n::Word(hash,o.enable_prepared_routes);
    n::Word(hash,o.prepared_cache_limit_bytes);n::Word(hash,o.profile_column);n::Word(hash,o.profile_panel);
  });
  n::Agree(comm,hash);
}
Environments ColumnOutput(const p::ScalapackNativeGemm& s,const symmetry::ZnChargeSpace& space,
    S bond,S tile,const ColumnLaneOptions* slice,const lane_partition::Intervals* owned) {
  if(!slice&&!owned)return Env(s,space,bond,tile);
  const S order=space.order();Environments result;
  n::Phase(s.borrowed_communicator(),[&]{result.resize(n::Mul(order,order));});
  for(S a=0;a<order;++a)for(S b=0;b<order;++b) {
    const S right=space.multiplicity(b);
    const auto* part=owned?lane_partition::Find(*owned,b):nullptr;
    const S width=owned?(part?part->width:0):(right>slice->first?std::min(slice->width,right-slice->first):0);
    if(space.multiplicity(a)&&width)
      result[a*order+b]=Allocate(s,SafeLayout(s,{space.multiplicity(a),bond,width},{0,1},{2},tile));
  }
  return result;
}
#include "native_grouped_mps_step.inc"

bool ColumnStep(const p::ScalapackNativeGemm& s,const p::NativeZnTensor& column,
    const symmetry::ZnColumnBasis& basis,const MpoQuery& query,S col,const Options& requested,
    const Environments& env,Environments& next,Statistics& stats,const ProgressObserver& observer,
    const ColumnLaneOptions* slice=nullptr,const lane_partition::Intervals* owned=nullptr,
    lane_partition::Intervals* measured=nullptr,S* grouped_gemm_elements=nullptr,lane_model::Arm* record=nullptr,
    const MpsSiteMap* map=nullptr,grouped_mps::Panels panels={}) {
  const auto comm=s.borrowed_communicator();const S order=basis.rows(),physical=basis.dimension();
  const double model_start=requested.production_model?MPI_Wtime():0.;
  const auto kernel_wire=stats.routes.redistribution_wire_sent_bytes;
  const auto kernel_macs=stats.multiply_adds,kernel_calls=stats.gemm.calls;
  const auto file_wire=stats.operator_input.route.redistribution_wire_sent_bytes;
  const auto head_wire=stats.operator_input.head_sent_bytes;
  const auto initial_loads=stats.operator_source_loads,initial_hits=stats.operator_cache_hits;
  const double network_start=stats.routes.redistribution_communication_seconds+
      stats.operator_input.route.redistribution_communication_seconds+stats.operator_input.head_scatter_seconds+
      stats.compiled_factor_reduce_seconds;
  Options o;
  n::Phase(comm,[&]{o=requested;});
    batch_prefix::ApplySitePanels(o,col,map?&panels:nullptr);
    panels.right=o.right_panel;
    // Grouped operator preparation can reduce the workspace for this column.
    o.workspace_limit_bytes=requested.workspace_limit_bytes;
    S column_panels=0;
    Observe(s,observer,"column_start",col,0,stats);
    const auto& layout=*column.layout;
    const auto site=SiteAt(map,col,order);
    const S count=n::Mul(site.width(),order);
    const ColumnSpins spins{query,site.first_spin};
    const S dl=spins[0].left_dim,dr=spins[count-1].right_dim;
    std::optional<local::MemoryReservation> metadata;
    std::optional<symmetry::ZnColumnProduct> product;
    if(site.width()==2){
      n::Phase(comm,[&]{
        metadata.emplace(s.ledger()->ReserveResident(grouped_mps::Metadata(order)));
        product.emplace(symmetry::ZnChargeSpace::Physical(basis),2);
      });
      stats.grouped_panels_selected={panels.right,panels.j,panels.v,panels.w};
    }
    const bool identity_column=!product&&singleton::IdentityColumn(spins,order,o.enable_identity_shortcuts);
    if(identity_column)++stats.identity_columns;
    next=ColumnOutput(s,layout.right(),dr,o.tile,slice,owned);
    GroupedColumn operators;
    bool grouped_column=false;
    if(!product&&o.enable_grouped_columns&&!identity_column) {
      const double start=MPI_Wtime();
      const double acquisition=stats.operator_input.source_acquisition_seconds;
      grouped_column=PrepareGroupedColumn(s,basis,spins,o,operators,stats);
      const double elapsed=MPI_Wtime()-start;
      stats.grouped_prepare_seconds+=elapsed;
      stats.operator_seconds+=std::max(0.,elapsed-(stats.operator_input.source_acquisition_seconds-acquisition));
      if(grouped_column)++stats.grouped_columns;
      else {++stats.grouped_fallback_columns;
        if(o.production_model&&query.physical_source)o.production_model->Invalid("compiled_admission_fallback");}
    }
    std::optional<PhysicalColumnFactors> physical_factors;
    if(query.physical_source&&!grouped_column) {
      S resident=0,workspace=0;
      n::Phase(comm,[&]{
        if(!o.operator_cache_limit_bytes)return;
        const auto storage=[&](S r,S c,S tile){return s.LocalLayout({r,c},tile).storage_elements;};
        resident=batch_prefix::SiteTemporary(storage,layout,basis,spins,o.tile,site.width(),panels,false,map?&o:nullptr);
        if(metadata)resident-=metadata->bytes();
        workspace=admission::BoundSum({o.workspace_limit_bytes,s.safety_reserve_bytes(),batch_prefix::PreparedAllowance(o)});
      });
      physical_factors.emplace(s,*query.physical_source,site.first_spin,count,o.tile,o.frame_elements,o.workspace_limit_bytes,
          o.operator_cache_limit_bytes,resident,workspace,stats);
      if(o.production_model)o.production_model->BindFactors(physical_factors->caches_column());
    }
    PreparedRoutes prepared(s,o,stats);
    if(grouped_gemm_elements)*grouped_gemm_elements=grouped_column?GemmElements(o):0;
    if(!grouped_column)record=nullptr;
    if(record)record->elements=GemmElements(o);
    for(const auto& kb:layout.blocks()) {
        const S qk=kb.left_charge,kl=kb.left_size;
        const auto* part=owned?lane_partition::Find(*owned,kb.right_charge):nullptr;
        if((owned&&!part)||(slice&&(qk!=slice->left_ket||slice->first>=kb.right_size)))continue;
        const auto& original=column.blocks[BlockIndex(layout,qk,kb.physical_charge)];
        T ket;
        if(!product){ket=Route(s,original,SafeLayout(s,{kl,kb.physical_size,kb.right_size},{0},{1,2},o.tile),o,stats,prepared);++stats.ket_layout_builds;}
        bool visited=false;
        for(S qb=0;qb<order;++qb){
        const S bl=layout.left().multiplicity(qb);
        if(!bl||(slice&&qb!=slice->left_bra))continue;
        if(!product&&visited)++stats.ket_layout_reuses;
        visited=true;
        const auto& e=env[qb*order+qk];
        const auto previous_work=stats.multiply_adds;
        const S kr=kb.right_size;
        const S first=part?part->first:(slice?slice->first:0);
        const S stop=part?n::Add(first,part->width):(slice?n::Add(first,std::min(slice->width,kr-first)):kr);
        const S panel_width=slice?slice->width:o.right_panel;
        for(S start=first;start<stop;start+=std::min(panel_width,stop-start)) {
          const S width=std::min(panel_width,stop-start);++stats.panels;++column_panels;
          if(grouped_column)++stats.grouped_panels;
          if(o.profile_column==col+1&&o.profile_panel==column_panels) {
            Observe(s,observer,"profile_boundary",col,start,stats);
            return true;
          }
          Observe(s,observer,"ket",col,start,stats);
          if(product){
            DoublePanel(s,column,basis,*product,spins,kb,qb,e,start,width,first,next,panels,o,stats,prepared,
                physical_factors?&*physical_factors:nullptr);
            continue;
          }
          auto x=Allocate(s,SafeLayout(s,{bl,dl,kb.physical_size,width},{0,1},{2,3},o.tile));
          const double ket_start=MPI_Wtime();
          KetBatch(s,e.matrix,ket.matrix,x.matrix,kb.physical_size,kr,start,width,o,stats,record);
          stats.ket_seconds+=MPI_Wtime()-ket_start;
          const double operator_start=MPI_Wtime();
          const double operator_route_start=stats.route_seconds;
          const double operator_acquisition_start=stats.operator_input.source_acquisition_seconds;
          T y;
          if(grouped_column) {
            // F consumes (ket physical, left MPO) and leaves the virtual
            // bra-left index with the panel columns throughout the GEMM.
            x=Route(s,x,SafeLayout(s,{bl,dl,kb.physical_size,width},{2,1},{0,3},o.tile),o,stats,prepared);
          } else if(!identity_column) {
          x=Route(s,x,SafeLayout(s,{bl,dl,kb.physical_size,width},{2},{0,1,3},o.tile),o,stats,prepared);
          y=Fourier(s,basis,kb.physical_charge,0,kb.physical_size,false,x,o,stats);x={};
          ApplyWordFactors(s,y,basis,spins,0,bl,width,o,stats,prepared,
              physical_factors?&*physical_factors:nullptr,true);
          }
          stats.RecordOperatorStage(MPI_Wtime()-operator_start,operator_route_start,operator_acquisition_start);
          for(const auto& bb:layout.blocks()) {
            if(bb.left_charge!=qb)continue;
            if(identity_column&&bb.physical_charge!=kb.physical_charge)continue;
            Observe(s,observer,"bra",col,start,stats);
            T projected;
            if(grouped_column) {
              const double start_group=MPI_Wtime();
              const auto& op=operators.blocks[bb.physical_charge*order+kb.physical_charge];
              projected=Allocate(s,SafeLayout(s,{bb.physical_size,bl,dr,width},{0,2},{1,3},o.tile));
              Gemm(s,Op::kNoTranspose,op.matrix,x.matrix,projected.matrix,o,stats,record,lane_cost::Family::op);
              ++stats.grouped_operator_gemms;++stats.operator_gemms;
              stats.operator_seconds+=MPI_Wtime()-start_group;
            }
            const double bra_start=MPI_Wtime();
            const double bra_route_start=stats.route_seconds;
            if(grouped_column) {
              projected=Route(s,projected,SafeLayout(s,{bb.physical_size,bl,dr,width},{0,1},{2,3},o.tile),o,stats,prepared);
            } else if(identity_column) {
              // Re-label (bra-left, 1, physical, panel) as
              // (physical, bra-left, 1, panel), preserving the matrix.
              x.layout=SafeLayout(s,{kb.physical_size,bl,1,width},{1,2},{0,3},o.tile);
              projected=Route(s,x,SafeLayout(s,{bb.physical_size,bl,1,width},{0,1},{2,3},o.tile),o,stats,prepared);
            } else {
            auto backward=Matrix(s,bb.physical_size,physical,o.tile,[&](S idx,S word){
              return std::conj(basis.amplitude(basis.charge_offset(bb.physical_charge)+idx,word));
            });
            projected=Allocate(s,SafeLayout(s,{bb.physical_size,bl,dr,width},{0},{1,2,3},o.tile));
            Gemm(s,Op::kNoTranspose,backward.matrix,y.matrix,projected.matrix,o,stats,nullptr,lane_cost::Family::op);++stats.operator_gemms;
            backward={};
            projected=Route(s,projected,SafeLayout(s,{bb.physical_size,bl,dr,width},{0,1},{2,3},o.tile),o,stats,prepared);
            }
            const auto& original_bra=column.blocks[BlockIndex(layout,qb,bb.physical_charge)];
            T retiled_bra;
            if(original_bra.matrix.tile!=o.tile)
              retiled_bra=Route(s,original_bra,SafeLayout(s,{bl,bb.physical_size,bb.right_size},{1,0},{2},o.tile),o,stats,prepared);
            else ++stats.bra_layout_borrows;
            const auto& bra=retiled_bra.matrix.lease?retiled_bra:original_bra;
            auto contribution=Allocate(s,SafeLayout(s,{bb.right_size,dr,width},{0},{1,2},o.tile));
            Gemm(s,Op::kConjugateTranspose,bra.matrix,projected.matrix,contribution.matrix,o,stats,record,lane_cost::Family::bra);++stats.bra_gemms;
            projected={};
            contribution=Route(s,contribution,SafeLayout(s,{bb.right_size,dr,width},{0,1},{2},o.tile),o,stats,prepared);
            const double panel_route_start=MPI_Wtime();
            auto& target=next[bb.right_charge*order+kb.right_charge].matrix;
            const std::array<S,2> shape{n::Mul(bb.right_size,dr),width};
            if(o.production_model)o.production_model->Movement(shape[0],shape[1],false);
            if(!o.enable_prepared_routes||!prepared.Panel(contribution.matrix,target,{0,0},{0,start-first},shape))
              RoutePanel(s,contribution.matrix,target,{0,0},{0,start-first},shape,o.frame_elements,o.workspace_limit_bytes,true,&stats.routes);
            stats.route_seconds+=MPI_Wtime()-panel_route_start;
            stats.bra_seconds+=std::max(0.,MPI_Wtime()-bra_start-(stats.route_seconds-bra_route_start));
          }
        }
        if(measured)measured->push_back({kb.right_charge,first,stop-first,stats.multiply_adds-previous_work});
      }
    }
    n::Require(o.profile_column!=col+1,"MPO profile panel exceeds column panel count");
  if(!slice){++stats.columns;stats.logical_columns=n::Add(stats.logical_columns,site.width());if(product)++stats.double_sites;}
  if(o.production_model){
    o.production_model->FinishKernel(MPI_Wtime()-model_start,stats.routes.redistribution_wire_sent_bytes-kernel_wire,
        stats.operator_input.route.redistribution_wire_sent_bytes-file_wire,stats.operator_input.head_sent_bytes-head_wire,
        stats.routes.redistribution_communication_seconds+stats.operator_input.route.redistribution_communication_seconds+
        stats.operator_input.head_scatter_seconds+stats.compiled_factor_reduce_seconds-network_start,
        stats.multiply_adds-kernel_macs,stats.gemm.calls-kernel_calls,
        stats.operator_source_loads-initial_loads,stats.operator_cache_hits-initial_hits);
    if(!owned)o.production_model->FinishOuter(0,0,0);
  }
  if(slice||!owned)Observe(s,observer,slice?"column_slice_complete":"column_complete",col,0,stats,map?&next:nullptr);
  return false;
}
// Mirror the three grouped GEMM families and the logical route operand sizes
// at the slice boundary. No tensor values, local rank layouts or timers needed.
#if !defined(SAM_MPO_LIVE_PRODUCT)
std::vector<lane_cost::Shape> GroupedShapes(const symmetry::ZnTensorLayout& layout,
    const MpoQuery& query,const ColumnLaneOptions& lane,const lane_partition::Intervals& input) {
  const S order=layout.order(),bl=layout.left().multiplicity(lane.left_bra);
  const S kl=layout.left().multiplicity(lane.left_ket);
  const ColumnSpins spins{query,lane.column*order};const S dl=spins[0].left_dim,dr=spins[order-1].right_dim;
  std::vector<lane_cost::Shape> shapes(input.size());
  for(const auto& kb:layout.blocks()) {
    if(kb.left_charge!=lane.left_ket)continue;
    const auto* part=lane_partition::Find(input,kb.right_charge);
    if(!part)continue;
    auto& shape=shapes.at(static_cast<S>(part-input.data()));
    const S kp=kb.physical_size;
    shape.gemms.push_back({n::Mul(bl,dl),1,kl,kp});
    shape.fixed_route_elements=n::Mul(n::Mul(kl,kp),kb.right_size);
    shape.route_elements_per_width=n::Mul(n::Mul(bl,dl),kp);
    for(const auto& bb:layout.blocks()) {
      if(bb.left_charge!=lane.left_bra)continue;
      const S bp=bb.physical_size,br=bb.right_size;
      shape.gemms.push_back({n::Mul(bp,dr),bl,n::Mul(kp,dl),1,lane_cost::Family::op});
      shape.gemms.push_back({br,dr,n::Mul(bp,bl),1,lane_cost::Family::bra});
      shape.fixed_route_elements=n::Add(shape.fixed_route_elements,n::Mul(n::Mul(bl,bp),br));
      const S projected=n::Mul(n::Mul(bp,bl),dr),contribution=n::Mul(br,dr);
      shape.route_elements_per_width=n::Add(shape.route_elements_per_width,
          n::Add(projected,n::Mul(2,contribution)));
    }
  }
  return shapes;
}
void SetPrediction(ColumnLaneArm& arm,const lane_cost::Features& f,const lane_cost::Model& model) {
  n::Require(arm.statistics.gemm.calls==f.gemm_calls&&arm.statistics.multiply_adds==f.multiply_adds&&
      arm.group_tasks==f.pieces,"MPO lane predicted panel shape differs from executed GEMMs");
  arm.predicted_seconds=lane_cost::Seconds(model,f);arm.predicted_gemm_calls=f.gemm_calls;
  arm.predicted_route_elements=f.route_elements;arm.predicted_pieces=f.pieces;
  arm.predicted_critical_local_macs=f.critical_local_macs;
}
#endif
bool FitsHeadroom(const p::ScalapackNativeGemm& s,S resident,S workspace,S combined) {
  const auto room=s.ledger()->available_headroom();
  return resident<=room.available_resident_bytes&&workspace<=room.available_workspace_bytes&&
      (!room.available_total_bytes||combined<=*room.available_total_bytes);
}

bool ColumnFits(const lanes::Groups& groups,const std::vector<const T*>& inputs,
    const symmetry::ZnTensorLayout& layout,const symmetry::ZnColumnBasis& basis,
    ColumnSpins spins,const Options& o,const lane_partition::Intervals& owned,Statistics& stats,S width,
    grouped_mps::Panels panels,bool mapped) {
  const auto& child=groups.local();const auto& parent=groups.world;const auto& right=layout.right();
  const S dr=spins[width*basis.rows()-1].right_dim;
  S copies=0,partial=0;
  for(auto* t:inputs)
    copies=n::Add(copies,n::Mul(sizeof(N),child.LocalLayout(t->matrix.shape,t->matrix.tile).storage_elements));
  for(S bra:right.multiplicities())if(bra)for(auto part:owned)
    partial=n::Add(partial,n::Mul(sizeof(N),child.LocalLayout({n::Mul(bra,dr),part.width},o.tile).storage_elements));
  const auto storage=[&](S r,S c,S tile){return owned.empty()?0:child.LocalLayout({r,c},tile).storage_elements;};
  // Every parent rank can classify global singleton shape failure, even if
  // this particular child owns no rows. Idle children reserve no kernel bytes.
  const S estimate=(!owned.empty()||(mapped&&width==1))?
      batch_prefix::SiteTemporary(storage,layout,basis,spins,o.tile,width,panels,true,mapped?&o:nullptr):0;
  const S tmp=estimate==admission::saturated?estimate:owned.empty()?0:batch_prefix::StreamingColumnBytes(estimate,spins);
  if(width==2&&panels.right==1&&panels.j==1&&panels.v==1&&panels.w==1&&tmp==admission::saturated)
    throw std::overflow_error("MPO minimum child grouped matrix exceeds LP64 or addressable storage");
  const S published=batch_prefix::EnvironmentPayload(parent,right,dr,o.tile);
  const S scratch=admission::BoundSum({o.workspace_limit_bytes,parent.safety_reserve_bytes()});
  const auto peak=admission::NestedPhases(copies,partial,tmp,published,lanes::TransferMetadataBytes(inputs.size()),
      lanes::TransferMetadataBytes(n::Mul(basis.rows(),basis.rows())),scratch,
      !owned.empty()&&panels.pauli_grouped?batch_prefix::GroupedAllowance(o):0,
      owned.empty()||!panels.prepared?0:batch_prefix::PreparedAllowance(o));
  const auto room=parent.ledger()->available_headroom();
  stats.active_streaming_total_bound=admission::BoundSum({peak.total,parent.ledger()->resident_bytes(),parent.ledger()->workspace_bytes()});
  return peak.Fits(room.available_resident_bytes,room.available_workspace_bytes,room.available_total_bytes);
}

#include "native_production_column.inc"

void PrepareTeamProfile(Statistics& stats,const p::ScalapackNativeGemm& s,S columns) {
  if(!stats.column_teams) {
    auto pool=ColumnTeamSelections::Pool::Create(s.ledger(),1,columns,1);
    stats.column_teams=std::make_shared<ColumnTeamProfile>(pool);
  }
  stats.column_teams->selections.Prepare();
}

// A source rejection has finished its child vote. Siblings can finish their
// own kernel and rendezvous here before any rank enters parent publication.
template<class F> void RunChildKernel(const lanes::Groups& groups,const MpoQuery& query,F work){
  const auto parent=groups.world.borrowed_communicator();
  try{
    std::exception_ptr rejection;
    try{work();}
    catch(const PhysicalSourceRejected& error){
      n::Require(query.physical_source&&error.CoordinatedOn(groups.local().borrowed_communicator()),
          "MPO rejection did not agree on the executing child session");
      rejection=std::current_exception();
    }
    if(query.physical_source)PhysicalSourceRejected::Agree(parent,rejection);
  }catch(const PhysicalSourceRejected&){throw;}
  catch(...){MPI_Abort(parent,3);throw;}
}
bool TryNestedColumn(const p::ScalapackNativeGemm& s,const p::NativeZnTensor& column,
    const symmetry::ZnColumnBasis& basis,const MpoQuery& query,S col,const Options& o,
    const Environments& env,Environments& next,Statistics& stats,const ProgressObserver& observer,
    const complete_column::Topology& selection,bool optional,const MpsSiteMap* map) {
  const auto comm=s.borrowed_communicator();
  const S order=basis.rows();const auto& layout=*column.layout;const auto& right=layout.right();
  const auto& widths=right.multiplicities();const auto site=SiteAt(map,col,order);
  const ColumnSpins spins{query,site.first_spin};const S dr=spins[site.width()*order-1].right_dim;
  const S child_size=s.logical_size()/selection.count;
  const double outer_before=stats.team_create_seconds+stats.team_stage_seconds+stats.team_publish_seconds;
  const auto stage_wire=stats.column_replication.redistribution_wire_sent_bytes;
  const auto publish_wire=stats.column_publication.redistribution_wire_sent_bytes;
  const auto publish_before=stats.team_publish_seconds;
  const auto preferred=batch_prefix::PreferredSitePanels(o,col,layout,basis,spins,site.width(),child_size,map!=nullptr);
  auto child_grid=selection.grid;
  shape_grid::Cost selected_grid_cost;double grid_planning_seconds=0;

  lane_partition::Intervals owned;
  std::optional<local::MemoryReservation> descriptors;
  std::vector<const T*> inputs;
  std::vector<S> env_slots;
  if(!lanes::PlannerSetup(comm,optional,[&]{
    // Bound descriptors for child input/output, slot maps and the retained interval list.
    const S slots=n::Add(column.blocks.size(),env.size());
    const S descriptor_bytes=batch_prefix::DescriptorBytes(column.blocks.size(),env.size());
    if(!lanes::ReservePlannerWorkspace(s.ledger(),descriptors,descriptor_bytes,optional))return false;
    const S plan_bytes=n::Add(batch_prefix::PlanningBytes(order,selection.count),
        !o.column_grid[0]&&query.physical_source?route_cost::Sampler::WorkspaceBytes:0);
    std::optional<local::MemoryReservation> planning;
    if(!lanes::ReservePlannerWorkspace(s.ledger(),planning,plan_bytes,optional))return false;
    const bool identity=site.width()==1&&singleton::IdentityColumn(spins,order,o.enable_identity_shortcuts);
    const auto source=batch_prefix::CompleteIntervals(layout,spins,identity,site.width(),basis,preferred);
    auto parts=complete_column::Partition(source,widths,selection.count,o.tile);
    inputs.reserve(slots);env_slots.reserve(env.size());
    for(const auto& t:column.blocks)inputs.push_back(&t);
    for(S i=0;i<env.size();++i)if(env[i].matrix.shape[0]) {
      env_slots.push_back(i);inputs.push_back(&env[i]);
    }
    if(!o.column_grid[0]&&query.physical_source&&!identity){
      const double planning_start=MPI_Wtime();
      try{
        auto evaluate=[&](auto grid){
          shape_grid::Cost maximum;
          double sum_route=0,sum_wire=0;
          route_cost::Sampler routing(grid,o.tile);
          for(const auto& part:parts)if(!part.empty()){
            const auto work=pc::Describe(layout,basis,spins,site.width(),preferred,&part,GemmElements(o),
                {grid[0],grid[1],o.tile},[](S,S){return S{0};},&routing);
            maximum.Maximum(work.geometric);
            sum_route+=work.geometric.route;sum_wire+=work.geometric.wire;
          }
          maximum.wire=sum_wire*sizeof(N);
          // Prepared replays exchange values; streaming routes carry indices
          // with each value. Initial prepared-index traffic is not included.
          maximum.route=sum_route*(o.enable_prepared_routes?sizeof(N):sizeof(n::Entry));
          // Parent BLACS slots may be permuted; child maps are identity.
          const auto& pg=s.grid();const auto& order_map=s.rank_order();
          for(const auto* t:inputs){
            double same=0;const auto shape=t->matrix.shape;const S tile=t->matrix.tile;
            for(S slot=0;slot<order_map.size();++slot){
              const S child_rank=order_map[slot]%child_size;
              same+=double(pc::SharedAxis(shape[0],0,tile,grid[0],child_rank/grid[1],pg[0],slot/pg[1]))*
                  pc::SharedAxis(shape[1],0,tile,grid[1],child_rank%grid[1],pg[1],slot%pg[1]);
            }
            maximum.stage+=(double(shape[0])*shape[1]*selection.count-same)*sizeof(n::Entry);
          }
          for(S group=0;group<parts.size();++group)for(const auto& part:parts[group])for(S r:widths)if(r){
            const S rows=n::Mul(r,dr);double same=0;
            for(S slot=0;slot<order_map.size();++slot)if(order_map[slot]/child_size==group){
              const S cr=order_map[slot]%child_size;
              same+=double(pc::SharedAxis(rows,0,o.tile,grid[0],cr/grid[1],pg[0],slot/pg[1]))*
                  pc::SharedAxis(part.width,part.first,o.tile,grid[1],cr%grid[1],pg[1],slot%pg[1]);
            }
            maximum.publish+=(double(rows)*part.width-same)*sizeof(n::Entry);
          }
          return maximum;
        };
        child_grid=shape_grid::Choose(child_size,selection.grid,evaluate);
        selected_grid_cost=evaluate(child_grid);
      }catch(const std::overflow_error&){child_grid=selection.grid;}
       catch(const std::length_error&){child_grid=selection.grid;}
      grid_planning_seconds=MPI_Wtime()-planning_start;
    }
    owned=std::move(parts[s.logical_rank()/child_size]);
    const S metadata=p::ScalapackNativeGemm::MetadataResidentBytes(child_size);
    const S work=lanes::GroupWorkspace(child_size);
    // Probe creation while the planner lease is still held.
    return FitsHeadroom(s,metadata,work,n::Add(metadata,work));
  }))return false;
  const double creation=MPI_Wtime();
  lanes::Groups groups(s,selection.count,child_grid);
  ++stats.team_creations;stats.team_create_seconds+=MPI_Wtime()-creation;
  Observe(s,observer,"column_teams_ready",col,0,stats);
  if(query.physical_source&&!lanes::PlannerSetup(comm,true,[&]{
    const auto& child=groups.local();
    return owned.empty()||batch_prefix::SourceFits(spins,site.width()*order,child.logical_rank(),child.logical_size(),
        child.safety_reserve_bytes(),o.workspace_limit_bytes,&stats);
  })){
    n::Require(optional,"MPO required child factor load scratch does not fit");return false;
  }
  const auto panels=batch_prefix::SelectSitePanels(preferred,map!=nullptr,[&](grouped_mps::Panels plan){
    return lanes::PlannerSetup(comm,true,[&]{
      return ColumnFits(groups,inputs,layout,basis,spins,o,owned,stats,site.width(),plan,map!=nullptr);
    });
  });
  if(!panels){
    n::Require(optional,"MPO required child site minimum working set exceeds headroom");
    return false;
  }
  if(map)Observe(s,observer,"site_admitted",col,0,stats);
  if(o.production_model)
    ChooseMeasuredPartition(groups,column,env,inputs,basis,spins,site.width(),o,*panels,owned,stats);
  stats.column_teams->selections.push_back({col,groups.id,groups.count,groups.grid,
      {selected_grid_cost.macs,selected_grid_cost.scan,selected_grid_cost.wire,
       selected_grid_cost.route,selected_grid_cost.stage,selected_grid_cost.publish},grid_planning_seconds});
  Environments partial;
  {
    const double stage=MPI_Wtime();
    auto copied=lanes::Replicate(groups,inputs,o.frame_elements,o.workspace_limit_bytes,stats.column_replication);
    ++stats.replication_calls;
    p::NativeZnTensor child_column;Environments child_env;
    n::Phase(comm,[&]{
      child_column.layout=column.layout;child_column.blocks.resize(column.blocks.size());
      child_env.resize(env.size());
      for(S i=0;i<column.blocks.size();++i)child_column.blocks[i]=std::move(copied[i]);
      for(S i=0;i<env_slots.size();++i)child_env[env_slots[i]]=std::move(copied[column.blocks.size()+i]);
    });
    stats.team_stage_seconds+=MPI_Wtime()-stage;
    const double start=MPI_Wtime();
    const auto before=stats.gemm.calls;
    RunChildKernel(groups,query,[&]{
      if(!owned.empty()) {
        n::Require(!ColumnStep(groups.local(),child_column,basis,query,col,o,child_env,partial,
            stats,observer,nullptr,&owned,nullptr,nullptr,nullptr,map,*panels),"MPO unexpected child profile stop");
      } else {
        partial.resize(env.size());
        ++stats.columns;stats.logical_columns=n::Add(stats.logical_columns,site.width());
        if(site.width()==2)++stats.double_sites;
      }
      if(!groups.local().logical_rank())stats.leader_gemm_calls=n::Add(stats.leader_gemm_calls,stats.gemm.calls-before);
    });
    stats.team_kernel_seconds+=MPI_Wtime()-start;
  } // release the child input leases before allocating parent output
  const double publish=MPI_Wtime();
  next=lanes::Publish(groups,partial,[&](S i){
    const S bra=widths[i/order],ket=widths[i%order];
    return bra&&ket?Layout({bra,dr,ket},{0,1},{2},o.tile):L{};
  },owned,order,0,o.frame_elements,o.workspace_limit_bytes,stats.column_publication);
  ++stats.publication_calls;++stats.nested_columns;
  stats.team_publish_seconds+=MPI_Wtime()-publish;
  if(o.production_model)o.production_model->FinishOuter(
      stats.team_create_seconds+stats.team_stage_seconds+stats.team_publish_seconds-outer_before,
      stats.column_replication.redistribution_wire_sent_bytes-stage_wire,
      stats.column_publication.redistribution_wire_sent_bytes-publish_wire,stats.team_publish_seconds-publish_before);
  Observe(s,observer,"column_complete",col,0,stats,map?&next:nullptr,map?&owned:nullptr);
  return true;
}

// A probe has no side effects. A true request relinquishes only optional
// tree allocations while the current rolling environment remains owned.
using CacheReclaim=std::function<bool(bool)>;
bool CompleteColumn(const p::ScalapackNativeGemm& s,const p::NativeZnTensor& column,
    const symmetry::ZnColumnBasis& basis,const MpoQuery& query,S col,const Options& o,
    const Environments& env,Environments& next,Statistics& stats,const ProgressObserver& observer,const MpsSiteMap* map,
    const CacheReclaim* reclaim=nullptr) {
  const auto site=SiteAt(map,col,basis.rows());const ColumnSpins spins{query,site.first_spin};
  if(o.production_model)o.production_model->Reset();
  const S count=site.width()*basis.rows(),right_bond=spins[count-1].right_dim;
  stats.active_site=site;stats.active_factor_count=count;stats.active_streaming_total_bound=0;stats.grouped_panels_selected={};
  if(map)Observe(s,observer,"site_planning",col,0,stats);
  if(reclaim&&(*reclaim)(false)){
    const auto comm=s.borrowed_communicator();
    int fits=0;
    n::Phase(comm,[&]{
      const S profile=(o.column_groups==1&&!o.column_grid[0])?0:(stats.column_teams?
          stats.column_teams->selections.NextBytes():batch_prefix::ProfileBytes(map?map->sites.size():SpinCount(query)/basis.rows()));
      const auto minimum=batch_prefix::ForecastColumn(s,column,spins,o,col,basis,nullptr,site.width(),map!=nullptr)
          .WithLive(0,profile);
      const auto room=s.ledger()->available_headroom();
      fits=minimum.Fits(room.available_resident_bytes,room.available_workspace_bytes,room.available_total_bytes);
    });
    n::Reduce(comm,MPI_IN_PLACE,&fits,1,MPI_INT,MPI_MIN);
    if(!fits)(*reclaim)(true);
  }
  auto direct=[&]{
    grouped_mps::Panels panels;
    if(map){
      const auto& layout=*column.layout;
      if(query.physical_source){
        int source_ready=0;
        n::Phase(s.borrowed_communicator(),[&]{
          source_ready=batch_prefix::SourceFits(spins,count,s.logical_rank(),s.logical_size(),s.safety_reserve_bytes(),o.workspace_limit_bytes,&stats);
        });
        n::Reduce(s.borrowed_communicator(),MPI_IN_PLACE,&source_ready,1,MPI_INT,MPI_MIN);
        n::Require(source_ready,"MPO required direct factor load scratch does not fit");
      }
      const auto preferred=batch_prefix::PreferredSitePanels(o,col,layout,basis,spins,site.width(),s.logical_size(),true);
      const auto select=[&]{return batch_prefix::SelectSitePanels(preferred,true,[&](grouped_mps::Panels plan){
        int fits=0;
        n::Phase(s.borrowed_communicator(),[&]{
          const auto storage=[&](S r,S c,S tile){return s.LocalLayout({r,c},tile).storage_elements;};
          const S tmp=batch_prefix::SiteTemporary(storage,layout,basis,spins,o.tile,site.width(),plan,true,&o);
          if(site.width()==2&&plan.right==1&&plan.j==1&&plan.v==1&&plan.w==1&&tmp==admission::saturated)
            throw std::overflow_error("MPO minimum grouped matrix exceeds LP64 or addressable storage");
          auto peak=admission::KernelPhase(admission::BoundSum({batch_prefix::StreamingColumnBytes(tmp,spins),
              batch_prefix::EnvironmentPayload(s,layout.right(),right_bond,o.tile)}),
              admission::BoundSum({o.workspace_limit_bytes,s.safety_reserve_bytes()}),
              plan.pauli_grouped?batch_prefix::GroupedAllowance(o):0,plan.prepared?batch_prefix::PreparedAllowance(o):0);
          const auto room=s.ledger()->available_headroom();
          fits=peak.Fits(room.available_resident_bytes,room.available_workspace_bytes,room.available_total_bytes);
          stats.active_streaming_total_bound=admission::BoundSum({peak.total,s.ledger()->resident_bytes(),s.ledger()->workspace_bytes()});
        });
        n::Reduce(s.borrowed_communicator(),MPI_IN_PLACE,&fits,1,MPI_INT,MPI_MIN);
        return fits!=0;
      });};
      auto selected=select();
      if(!selected&&reclaim&&(*reclaim)(true))selected=select();
      n::Require(selected.has_value(),"MPO required direct site minimum working set exceeds headroom");
      panels=*selected;
    }
    if(map)Observe(s,observer,"site_admitted",col,0,stats);
    if(o.production_model)pc::BeginForecast(*o.production_model,pc::Evaluate(*o.production_model,
        ForecastWork(s,column,env,basis,spins,site.width(),o,panels,nullptr,1,0)));
    return ColumnStep(s,column,basis,query,col,o,env,next,stats,observer,nullptr,nullptr,nullptr,nullptr,nullptr,map,panels);
  };
  if(o.column_groups==1&&!o.column_grid[0])return direct();
  const auto comm=s.borrowed_communicator();const auto& widths=column.layout->right().multiplicities();
  complete_column::Topology selection{};
  n::Phase(comm,[&]{
    selection=batch_prefix::ColumnTopology(s,o,widths,right_bond);
    PrepareTeamProfile(stats,s,map?map->sites.size():SpinCount(query)/basis.rows());
  });
  const bool optional=!o.column_groups&&!o.column_grid[0];
  while(selection.count>1) {
    const bool recoverable=reclaim&&(*reclaim)(false);
    if(TryNestedColumn(s,column,basis,query,col,o,env,next,stats,observer,selection,optional||recoverable,map))return false;
    if(recoverable&&(*reclaim)(true))continue;
    n::Require(optional,"MPO explicit complete-column topology rejected");
    S count=selection.count-1;
    while(s.logical_size()%count)--count;
    const S rows=n::Mul(*std::max_element(widths.begin(),widths.end()),right_bond);
    selection=complete_column::Choose(s.logical_size(),s.grid(),count,{0,0},widths,rows,o.tile);
  }
  stats.column_teams->selections.push_back({col,0,1,s.grid()});
  const auto before=stats.gemm.calls;
  const bool stopped=direct();
  n::Phase(comm,[&]{if(!s.logical_rank())stats.leader_gemm_calls=n::Add(stats.leader_gemm_calls,stats.gemm.calls-before);});
  return stopped;
}
Environments InitialEnv(const p::ScalapackNativeGemm& s,const symmetry::ZnChargeSpace& left,S tile) {
  auto env=Env(s,left,1,tile);
  S charge=0;while(!left.multiplicity(charge))++charge;
  n::Phase(s.borrowed_communicator(),[&]{
    if(s.logical_rank()==s.rank_order()[0])env[charge*left.order()+charge].matrix.data[0]={1,0};
  });
  return env;
}
Result FinishQuery(const p::ScalapackNativeGemm& s,const std::vector<p::NativeZnTensor>& state,
    const symmetry::ZnColumnBasis& basis,const MpoQuery& query,const Options& o,S first,
    const Environments* shared,const ProgressObserver& observer,const MpsSiteMap* map,
    const CacheReclaim* reclaim=nullptr,Environments owned={},Result result={},
    const std::function<void(S,const Environments&)>& checkpoint={}) {
  const auto comm=s.borrowed_communicator();
  if(!shared&&owned.empty())owned=InitialEnv(s,state.front().layout->left(),o.tile);
  const Environments* incoming=shared?shared:&owned;
  for(S col=first;col<state.size();++col) {
    Environments next;
    if(CompleteColumn(s,state[col],basis,query,col,o,*incoming,next,result.statistics,observer,map,reclaim)) {
      result.expectation={std::numeric_limits<double>::quiet_NaN(),0};
      result.profile_boundary_reached=true;return result;
    }
    owned=std::move(next);incoming=&owned;
    if(checkpoint)checkpoint(col+1,owned);
  }
  S right_charge=0;while(!state.back().layout->right().multiplicity(right_charge))++right_charge;
  std::array<double,2> value{};
  n::Phase(comm,[&]{if(s.logical_rank()==s.rank_order()[0]) {
    const auto z=(*incoming)[right_charge*basis.rows()+right_charge].matrix.data[0];value={z.real,z.imag};
  }});
  n::Mpi(MPI_Bcast(value.data(),2,MPI_DOUBLE,n::Int(s.rank_order()[0]),comm));
  n::Phase(comm,[&]{n::Require(std::isfinite(value[0])&&std::isfinite(value[1]),"MPO nonfinite result");result.expectation={value[0],value[1]};});
  return result;
}
Result ContractChecked(const p::ScalapackNativeGemm& s,const std::vector<p::NativeZnTensor>& state,
    const MpoQuery& query,const Options& requested,const ProgressObserver& observer,const MpsSiteMap* map) {
  Check(s,state,&query,1,requested,map);
  std::optional<symmetry::ZnColumnBasis> basis;
  n::Phase(s.borrowed_communicator(),[&]{basis.emplace(state.front().layout->order());});
  return FinishQuery(s,state,*basis,query,requested,0,nullptr,observer,map);
}
#include "native_environment_batch.inc"
local::MemoryReservation ValidateMap(const p::ScalapackNativeGemm& s,const p::NativeZnSwapState& state,const MpsSiteMap& map,
                                    bool active=true){
  std::optional<local::MemoryReservation> lease;
  n::Phase(s.borrowed_communicator(),[&]{
    n::Require(!state.tensors.empty()&&state.tensors.front().layout,"MPO missing live source layout");
    const S h=state.tensors.front().layout->order();
    n::Require(h>=3&&h<=10&&state.columns.size()>=3,"MPO unsupported live source geometry");
    const S d=S{1}<<h;
    // Bound the externally supplied map plus validation scratch, and both live
    // Fourier bases during Check. Canonical lookup tables grow as O(h*2^h).
    const S bytes=n::Add(n::Add(n::Mul(map.sites.capacity(),sizeof(MpsSite)+2*sizeof(S)),state.columns.size()),
        n::Add(batch_prefix::RollingMetadataBytes(h,active),n::Add(8192,n::Mul(d,n::Mul(64,n::Add(h,8))))));
    lease.emplace(s.ledger()->ReserveResident(bytes));
    map.Validate(h,state.columns,state.center,state.tensors.size());
  });
  return std::move(*lease);
}
} // namespace
Result Contract(const p::ScalapackNativeGemm& s,const std::vector<p::NativeZnTensor>& state,const MpoQuery& q,
    const Options& o,const ProgressObserver& observer){return ContractChecked(s,state,q,o,observer,nullptr);}
Result Contract(const p::ScalapackNativeGemm& s,const p::NativeZnSwapState& state,const MpsSiteMap& map,
    const MpoQuery& q,const Options& o,const ProgressObserver& observer){
  auto lease=ValidateMap(s,state,map);return ContractChecked(s,state.tensors,q,o,observer,&map);
}
BatchResult ContractBatch(const p::ScalapackNativeGemm& s,const std::vector<p::NativeZnTensor>& state,
    const std::vector<MpoQuery>& qs,const Options& o,S limit,const ProgressObserver& observer){
  return BatchChecked(s,state,qs,o,limit,observer,nullptr);
}
BatchResult ContractBatch(const p::ScalapackNativeGemm& s,const p::NativeZnSwapState& state,const MpsSiteMap& map,
    const std::vector<MpoQuery>& qs,const Options& o,S limit,const ProgressObserver& observer){
  auto lease=ValidateMap(s,state,map,!qs.empty());return BatchChecked(s,state.tensors,qs,o,limit,observer,&map);
}
PrefixVerification VerifySharedPrefix(const p::ScalapackNativeGemm& s,const p::NativeZnSwapState& state,
    const MpsSiteMap& map,const MpoQuery& own,const MpoQuery& peer,const Options& o,S cut,S limit){
  auto lease=ValidateMap(s,state,map);
  Check(s,state.tensors,&own,1,o,&map);Check(s,state.tensors,&peer,1,o,&map);
  n::Phase(s.borrowed_communicator(),[&]{n::Require(cut&&cut<state.tensors.size(),"invalid suffix cut");});
  BatchResult checked;
  const auto matched=MatchedSites(s,own,peer,0,cut,state.tensors.front().layout->order(),&map,o,limit,checked);
  return {matched==cut,std::move(checked.authentication_statistics),checked.authentication_seconds};
}
BatchResult ContractContinuation(const p::ScalapackNativeGemm& s,const p::NativeZnSwapState& state,
    const MpsSiteMap& map,const MpoQuery& query,const Options& o,Continuation& resume,const ProgressObserver& observer){
  auto lease=ValidateMap(s,state,map);
  return BatchChecked(s,state.tensors,{query},o,0,observer,&map,&resume);
}
#if !defined(SAM_MPO_LIVE_PRODUCT)
ColumnLaneComparison CompareColumnLanes(const p::ScalapackNativeGemm& s,
    const std::vector<p::NativeZnTensor>& state,const MpoQuery& query,const Options& requested,
    const ColumnLaneOptions& lane,const ProgressObserver& observer,const ColumnOutputObserver& output_observer,
    const LaneDiagnosticObserver& diagnostic_observer) {
  Check(s,state,&query,1,requested);
  const auto comm=s.borrowed_communicator();const S order=state.front().layout->order();
  const bool samples=lane.repeated||lane.optimized_pair;
  n::U hash=UINT64_C(14695981039346656037);
  n::Phase(comm,[&]{
    n::Require(lane.column<state.size()&&lane.left_bra<order&&lane.left_ket<order&&lane.width&&
        lane.groups&&s.logical_size()%lane.groups==0&&lane.grid[0]&&lane.grid[1]&&
        n::Mul(lane.grid[0],lane.grid[1])==s.logical_size()/lane.groups&&
        std::isfinite(lane.relative_tolerance)&&lane.relative_tolerance>0&&
        (!lane.adaptive||lane.balanced)&&(!samples||lane.adaptive)&&!(lane.optimized_pair&&lane.repeated)&&
        (lane.reference_intervals.empty()||lane.optimized_pair)&&(!lane.grid_cost||lane.optimized_pair)&&(!lane.unified_cost||lane.grid_cost)&&
        !requested.profile_column&&!requested.profile_panel,
        "MPO invalid lane comparison options");
    const auto& layout=*state[lane.column].layout;
    n::Require(layout.left().multiplicity(lane.left_bra)&&layout.left().multiplicity(lane.left_ket),
        "MPO lane incoming charge is empty");
    S tasks=0;
    for(const auto& block:layout.blocks())if(block.left_charge==lane.left_ket&&block.right_size>lane.first)++tasks;
    n::Require(tasks&&(lane.balanced||lane.groups<=tasks),"MPO lane comparison has empty work or too many teams");
    for(S value:{lane.column,lane.left_bra,lane.left_ket,lane.first,lane.width,lane.groups,lane.grid[0],lane.grid[1]})n::Word(hash,value);
    n::Word(hash,lane.balanced);n::Word(hash,lane.adaptive);n::Word(hash,lane.repeated);n::Word(hash,lane.optimized_pair);
    n::Word(hash,lane.grid_cost);n::Word(hash,lane.unified_cost);
    n::Word(hash,lane.reference_intervals.size());
    for(const auto& group:lane.reference_intervals) {
      n::Word(hash,group.size());
      for(const auto& p:group)for(S v:{p.right_charge,p.first,p.width,p.multiply_adds})n::Word(hash,v);
    }
    std::uint64_t bits=0;std::memcpy(&bits,&lane.relative_tolerance,sizeof(bits));n::Word(hash,bits);
  });
  n::Agree(comm,hash);
  std::optional<symmetry::ZnColumnBasis> basis;Options options;
  n::Phase(comm,[&]{basis.emplace(order);options=requested;});
  ColumnLaneComparison result;
  // At most order+groups-1 intervals across the teams. Cover transient
  // vector capacities and the three retained arm descriptors on each rank.
  std::optional<local::MemoryReservation> lane_metadata;
  n::Phase(comm,[&]{
    const S slots=n::Add(order,lane.groups);
    S bytes=n::Add(S{4096},n::Mul(slots,8*sizeof(ColumnLaneInterval)+sizeof(lane_partition::Intervals)));
    if(lane.adaptive)bytes=n::Add(bytes,n::Mul(slots,8*sizeof(ColumnLaneInterval)+
        4*sizeof(lane_partition::Intervals)+sizeof(lane_cost::Model)+8*sizeof(double)));
    if(samples)bytes=n::Add(bytes,n::Add(n::Mul(S{4},sizeof(ColumnLaneTrial)),
        n::Add(n::Mul(slots,8*sizeof(ColumnLaneInterval)),48*sizeof(LaneDiagnostic))));
    if(lane.optimized_pair)bytes=n::Add(bytes,n::Mul(16*lane_thread_limit,sizeof(LaneThread)));
    lane_metadata.emplace(s.ledger()->ReserveWorkspace(bytes));
    result.baseline.intervals.reserve(order);
  });
  n::Mpi(MPI_Barrier(comm));const double prefix_start=MPI_Wtime();
  auto env=Env(s,state.front().layout->left(),1,options.tile);
  S first_charge=0;while(!state.front().layout->left().multiplicity(first_charge))++first_charge;
  n::Phase(comm,[&]{if(s.logical_rank()==s.rank_order()[0])env[first_charge*order+first_charge].matrix.data[0]={1,0};});
  for(S col=0;col<lane.column;++col) {
    Environments next;
    n::Require(!ColumnStep(s,state[col],*basis,query,col,options,env,next,result.prefix_statistics,observer),
        "MPO unexpected lane prefix stop");
    env=std::move(next);
  }
  result.prefix_seconds=MPI_Wtime()-prefix_start;
  const auto& column=state[lane.column];Environments reference;
  Observe(s,observer,"lane_baseline_begin",lane.column,0,result.baseline.statistics);
  n::Mpi(MPI_Barrier(comm));const double baseline_start=MPI_Wtime();
  n::Require(!ColumnStep(s,column,*basis,query,lane.column,options,env,reference,
      result.baseline.statistics,observer,&lane,nullptr,&result.baseline.intervals),"MPO unexpected lane baseline stop");
  result.baseline.elapsed_seconds=result.baseline.kernel_seconds=MPI_Wtime()-baseline_start;
  result.baseline.group_tasks=result.baseline.statistics.panels;
  result.task_count=result.baseline.group_tasks;
  n::Phase(comm,[&]{if(output_observer)output_observer(reference,false);});
  std::sort(result.baseline.intervals.begin(),result.baseline.intervals.end(),
      [](const auto& a,const auto& b){return a.right_charge<b.right_charge;});
  lane_cost::Groups coarse_plan,adaptive_plan;
  const lane_cost::GridGeometry physical_grid{lane.grid[0],lane.grid[1],options.tile};
  const auto* cost_grid=lane.grid_cost?&physical_grid:nullptr;
  std::vector<lane_cost::Shape> shapes;
  S coarse_elements=0;
  const auto prepare_observations=[&] {
    struct Observations {
      explicit Observations(local::MemoryReservation&& charge):memory(std::move(charge)) {}
      local::MemoryReservation memory;
      lane_model::Calibration calibration;
      lane_model::Arm coarse,candidate;
    };
    const S bytes=n::Add(S{4096},2*sizeof(lane_model::Arm)+sizeof(lane_model::Calibration));
    std::optional<local::MemoryReservation> admission;
    if(!lanes::ReservePlannerWorkspace(s.ledger(),admission,bytes,true))return false;
    const auto owned=std::make_shared<Observations>(std::move(*admission));
    owned->calibration.telemetry_bytes=bytes;
    result.unified={owned,&owned->calibration};
    result.coarse.unified={owned,&owned->coarse};
    result.candidate.unified={owned,&owned->candidate};
    return true;
  };
  const auto predict=[&](ColumnLaneArm& arm,const lane_cost::Features& f,const lane_cost::Model& model) {
    SetPrediction(arm,f,model);
    if(!arm.unified)return;
    auto& observed=*arm.unified;
    lane_model::CheckWork(observed,f,arm.statistics.gemm.library_seconds,arm.statistics.gemm.protocol_seconds);
    n::Require(observed.publication.local_entries<=f.donor,"MPO publication exceeded group donor bound");
    if(s.logical_rank()%(s.logical_size()/lane.groups)==0)
      n::Require(observed.publication.local_entries==f.donor,"MPO peak donor differs from child owner zero");
    observed.surface=f.surface;observed.donor=f.donor;observed.group_grid_seconds=arm.predicted_seconds;
    const auto& pooled=result.unified->pooled;
    const double extra=pooled.seconds_per_call*f.gemm_calls+pooled.seconds_per_route_element*f.route_elements+
        pooled.seconds_per_piece*f.pieces;
    observed.pooled_mac_seconds=pooled.seconds_per_mac*f.multiply_adds+extra;
    arm.predicted_seconds=result.unified->law.supported()?lane_cost::Seconds(pooled,f):0.;
  };
  const auto verify_prediction=[&](ColumnLaneArm& arm,S elements) {
    n::Require(elements==coarse_elements,"MPO adaptive GEMM workspace changed between arms");
    predict(arm,lane_cost::GroupFeatures(arm.intervals,result.baseline.intervals,shapes,elements,cost_grid,lane.unified_cost),
        result.models.at(arm.group_id));
    if(arm.unified)n::Require(arm.unified->publication.max_entries==result.unified->candidate_donor,
        "MPO planned and observed candidate publication maxima differ");
  };
  enum class Run { warmup,modulo,mac,adaptive };
  auto run_child=[&](Run run,const char* label,ColumnLaneArm& arm,S& executed_elements) {
    const bool warmup=run==Run::warmup,adaptive=run==Run::adaptive,balanced=run!=Run::modulo;
    if(!adaptive)arm.policy=warmup?"distribution_only":(balanced?"mac_balanced":"modulo_charge");
    if(lane.optimized_pair && run==Run::mac && !lane.reference_intervals.empty())
      arm.policy=lane.unified_cost?"grid_shape_reference":(lane.grid_cost?"refined_shape_reference":"measured_shape_reference");
    const char* stage=warmup?"lane_warmup_begin":(adaptive?"lane_adaptive_begin":
        (balanced?"lane_balanced_begin":"lane_candidate_begin"));
    Observe(s,observer,stage,lane.column,0,arm.statistics);
    Environments candidate;
    lane_diagnostics::Recorder recorder(samples,label,arm.diagnostics,diagnostic_observer,lane.optimized_pair);
    n::Mpi(MPI_Barrier(comm));const double candidate_start=MPI_Wtime();
    auto execute_team=[&]{
      recorder.Begin();
      std::optional<lanes::Groups> teams;
      n::Phase(comm,[&]{teams.emplace(s,lane.groups,lane.grid);});
      recorder.End("group_create");
      auto& groups=*teams;arm.group_id=groups.id;
      n::Phase(comm,[&]{
        recorder.Check();
        if(warmup)return;
        if(adaptive) {
          auto& assigned=adaptive_plan.at(groups.id);
          if(lane.repeated)arm.intervals=assigned;
          else arm.intervals=std::move(assigned);
        }
        else if(lane.adaptive) {
          if(!samples)coarse_plan=lane_partition::Plan(result.baseline.intervals,lane.groups,options.tile,true);
          arm.intervals=coarse_plan.at(groups.id);
        } else {
          auto plans=lane_partition::Plan(result.baseline.intervals,lane.groups,options.tile,balanced);
          arm.intervals=std::move(plans.at(groups.id));
        }
      });
      recorder.Begin();
      std::optional<local::MemoryReservation> metadata;
      std::vector<const T*> sources;std::vector<S> block_ids;
      p::NativeZnTensor child_column;Environments child_env;
      n::Phase(comm,[&]{
        metadata.emplace(s.ledger()->ReserveWorkspace(n::Add(S{4096},n::Mul(n::Add(column.blocks.size(),n::Mul(order,order)),sizeof(T)+512))));
        child_column.layout=column.layout;child_column.blocks.resize(column.blocks.size());child_env.resize(n::Mul(order,order));
        sources.push_back(&env[lane.left_bra*order+lane.left_ket]);
        for(S i=0;i<column.layout->blocks().size();++i) {
          const auto& block=column.layout->blocks()[i];
          if(block.left_charge==lane.left_bra||block.left_charge==lane.left_ket) {
            block_ids.push_back(i);sources.push_back(&column.blocks[i]);
          }
        }
      });
      auto& replication=samples?arm.replication_transfers:arm.transfers;
      auto copied=lanes::Replicate(groups,sources,options.frame_elements,options.workspace_limit_bytes,
          replication,&recorder,lane.grid_cost||(lane.optimized_pair&&adaptive));
      n::Phase(comm,[&]{
        recorder.Check();
        child_env[lane.left_bra*order+lane.left_ket]=std::move(copied[0]);
        for(S i=0;i<block_ids.size();++i)child_column.blocks[block_ids[i]]=std::move(copied[i+1]);
      });
      arm.staging_seconds=MPI_Wtime()-candidate_start;
      if(warmup) {arm.transfers=replication;return;}
      Environments partial;const double kernel_start=MPI_Wtime();
      recorder.Begin();
      RunChildKernel(groups,query,[&]{
        n::Require(!ColumnStep(groups.local(),child_column,*basis,query,lane.column,options,child_env,
            partial,arm.statistics,observer,&lane,&arm.intervals,nullptr,lane.adaptive?&executed_elements:nullptr,arm.unified.get()),
            "MPO unexpected child stop");
      });
      arm.kernel_seconds=MPI_Wtime()-kernel_start;
      recorder.End("kernel");
      arm.group_tasks=arm.statistics.panels;
      // Release replicated MPS inputs before allocating parent output storage.
      child_env.clear();child_column.blocks.clear();copied.clear();sources.clear();
      const double publish_start=MPI_Wtime();
      recorder.Begin();
      auto& publication=samples?arm.publication_transfers:arm.transfers;
      candidate=lanes::Publish(groups,partial,[&](S i)->const L&{return reference.at(i).layout;},
          arm.intervals,order,lane.first,options.frame_elements,options.workspace_limit_bytes,
          publication,arm.unified?&arm.unified->publication:nullptr);
      arm.publish_seconds=MPI_Wtime()-publish_start;
      recorder.End("publish");
      std::uint64_t counts[5]{};
      if(groups.local().logical_rank()==0) {
        const auto& stats=arm.statistics;
        counts[0]=stats.panels;counts[1]=stats.multiply_adds;counts[2]=stats.ket_gemms;
        counts[3]=stats.operator_gemms;counts[4]=stats.bra_gemms;
      }
      n::Reduce(comm,MPI_IN_PLACE,counts,5,MPI_UINT64_T,MPI_SUM);
      n::Phase(comm,[&]{
        recorder.Check();
        if(samples) {
          arm.transfers=arm.replication_transfers;
          benchmark::NativeRxProfile sum;
          sum.Accumulate(arm.transfers,publication);
          n::Require(!sum.counter_overflow,"MPO lane transfer counter overflow");
        }
        if(arm.unified&&arm.unified->elements) {
          const auto& families=arm.unified->families;
          const auto& stats=arm.statistics;
          n::Require(families[0].data[10]==lane_model::Exact(stats.ket_gemms)&&
              families[1].data[10]==lane_model::Exact(stats.operator_gemms)&&
              families[2].data[10]==lane_model::Exact(stats.bra_gemms),"MPO logical family counts differ");
        }
        const auto& b=result.baseline.statistics;
        if(lane.adaptive&&!adaptive&&result.models.empty())coarse_elements=executed_elements;
        if(!samples&&!result.models.empty())verify_prediction(arm,executed_elements);
        S expected=0;
        for(const auto& interval:arm.intervals)expected=n::Add(expected,interval.multiply_adds);
        n::Require(expected==arm.statistics.multiply_adds&&arm.group_tasks==arm.intervals.size()&&
            counts[1]==b.multiply_adds,"MPO lane interval work differs from baseline");
        if(!balanced)n::Require(counts[0]==b.panels&&counts[2]==b.ket_gemms&&
            counts[3]==b.operator_gemms&&counts[4]==b.bra_gemms,"MPO coarse lane call count differs");
      });
    };
    execute_team();
    arm.elapsed_seconds=MPI_Wtime()-candidate_start;
    arm.diagnostics_seconds=recorder.seconds();
    return candidate;
  };
  auto compare_child=[&](Run run,const char* label,ColumnLaneArm& arm,S& compared,double& max_abs,double& relative) {
    S executed_elements=0;
    const auto candidate=run_child(run,label,arm,executed_elements);
    n::Phase(comm,[&]{
      // The optional repeat experiment excludes model work from every wall.
      if(samples&&!result.models.empty())verify_prediction(arm,executed_elements);
      if(run==Run::adaptive&&arm.unified)
        n::Require(arm.unified->elements==result.coarse.unified->elements,"MPO unified calibration geometry changed");
      if(output_observer)output_observer(candidate,true);
    });
    long double squared[2]{};double maximum=0;std::uint64_t elements=0;
    n::Phase(comm,[&]{
      for(S i=0;i<reference.size();++i) {
        const auto& a=reference[i].matrix;const auto& b=candidate[i].matrix;
        n::Require(a.shape==b.shape,"MPO lane comparison shape differs");
        if(!a.shape[0])continue;
        const auto local=s.LocalLayout(a.shape,a.tile);
        for(S col=0;col<local.local_columns;++col)for(S row=0;row<local.local_rows;++row) {
          const auto av=a.data[row+col*a.leading_dimension],bv=b.data[row+col*b.leading_dimension];
          n::Require(std::isfinite(av.real)&&std::isfinite(av.imag)&&std::isfinite(bv.real)&&std::isfinite(bv.imag),
              "MPO nonfinite lane comparison output");
          const std::complex<long double> va{av.real,av.imag},vb{bv.real,bv.imag};
          squared[0]+=std::norm(va);squared[1]+=std::norm(va-vb);
          maximum=std::max(maximum,double(std::abs(va-vb)));++elements;
        }
      }
    });
    n::Reduce(comm,MPI_IN_PLACE,squared,2,MPI_LONG_DOUBLE,MPI_SUM);
    n::Reduce(comm,MPI_IN_PLACE,&maximum,1,MPI_DOUBLE,MPI_MAX);
    n::Reduce(comm,MPI_IN_PLACE,&elements,1,MPI_UINT64_T,MPI_SUM);
    max_abs=maximum;result.reference_norm=double(std::sqrt(squared[0]));
    relative=double(std::sqrt(squared[1])/(squared[0]>0?std::sqrt(squared[0]):1.L));
    compared=S(elements);
    n::Phase(comm,[&]{n::Require(elements&&std::isfinite(result.reference_norm)&&
        std::isfinite(relative)&&relative<=lane.relative_tolerance,
        "MPO child column output differs from baseline");});
  };
  if(samples) {
    const double start=MPI_Wtime();
    const bool ready=lanes::PlannerSetup(comm,lane.unified_cost,[&]{
      // The complete reference is mandatory even when optional telemetry is denied.
      try {
      result.trials.reserve(lane.optimized_pair?2:4);
      if(!lane.reference_intervals.empty()) {
        lane_cost::ValidateReference(result.baseline.intervals,lane.reference_intervals,lane.groups);
        coarse_plan=lane.reference_intervals;
      } else {
        S step=options.tile;
        while(lane.optimized_pair && step>1 && lane_cost::BoundedAtoms(result.baseline.intervals,step)<lane.groups)step/=2;
        coarse_plan=lane_partition::Plan(result.baseline.intervals,lane.groups,step,true);
      }
      } catch(const std::bad_alloc&) {throw local::InternalFault("required lane reference allocation failed");}
        catch(const std::length_error&) {throw local::InternalFault("required lane reference size exceeds capacity");}
      return !lane.unified_cost||prepare_observations();
    });
    if(!ready) {
      result.unified.reset();result.coarse.unified.reset();result.candidate.unified.reset();
    }
    result.planning_seconds=MPI_Wtime()-start;
    S unused_elements=0;
    run_child(Run::warmup,"warmup",result.warmup,unused_elements);
  }
  if(lane.balanced)compare_child(lane.adaptive?Run::mac:Run::modulo,"old1",result.coarse,result.coarse_compared_elements,
      result.coarse_max_abs_difference,result.coarse_relative_difference);
  std::optional<local::MemoryReservation> shape_metadata;
  if(lane.adaptive) {
    const double calibration_start=MPI_Wtime();
    const auto& ref=result.coarse;
    const S fields=5+(lane.unified_cost?lane_model::Moments::fields:0);
    const S child_size=s.logical_size()/lane.groups;
    std::vector<double> telemetry;
    std::optional<local::MemoryReservation> telemetry_memory;
    const bool have_telemetry=lanes::PlannerSetup(comm,lane.optimized_pair,[&]{
      if(lane.unified_cost&&!result.unified)return false;
      const std::array<double,5> times{ref.kernel_seconds,ref.statistics.gemm.library_seconds,
          ref.statistics.gemm.protocol_seconds,ref.statistics.route_seconds,coarse_elements?1.:0.};
      for(double value:times)lane_cost::Nonnegative(value);
      const S groups_fields=n::Mul(lane.groups,fields);
      const S count=n::Add(groups_fields,lane.unified_cost?s.logical_size():0);
      (void)n::Int(count);
      if(result.unified) {
        const S bytes=n::Mul(count,sizeof(double));
        result.unified->telemetry_bytes=n::Add(result.unified->telemetry_bytes,bytes);
        if(!lanes::ReservePlannerWorkspace(s.ledger(),telemetry_memory,bytes,true))return false;
      }
      telemetry.resize(count);
      const S at=n::Mul(ref.group_id,fields);
      std::copy(times.begin(),times.end(),telemetry.begin()+at);
      if(result.unified) {
        const auto d=ref.unified->Total().data;
        for(S i=10;i<=13;++i)n::Require(d[i]<double(lane_model::exact_limit)/child_size,"inexact unified reduction");
        std::copy(d.begin(),d.end(),telemetry.begin()+at+5);
        telemetry[groups_fields+s.logical_rank()]=lane_model::Exact(coarse_elements);
      }
      return true;
    });
    // One packed reduction of elapsed times for all teams at the coarse-arm
    // boundary. Each rank reconstructs identical group means and schedule.
    if(have_telemetry)n::Reduce(comm,MPI_IN_PLACE,telemetry.data(),n::Int(telemetry.size()),MPI_DOUBLE,MPI_SUM);
    if(lane.unified_cost)result.unified_telemetry_seconds=MPI_Wtime()-calibration_start;
    const bool have_storage=have_telemetry && lanes::PlannerSetup(comm,lane.optimized_pair,[&]{
      bool grouped=true;
      for(S g=0;g<lane.groups;++g)grouped=grouped && telemetry[g*fields+4]==double(child_size);
      if(!grouped) {
        result.fallback_reason="unsupported_column_path";
        return true;
      }
      if(result.unified) {
        for(S r=0;r<s.logical_size();++r)n::Require(telemetry[lane.groups*fields+r]==lane_model::Exact(coarse_elements),
            "MPO effective grouped GEMM ceiling differs across ranks");
        result.unified->elements=coarse_elements;
      }
      const S terms=n::Add(1,n::Mul(2,order));
      const S bytes=n::Mul(result.task_count,n::Add(sizeof(lane_cost::Shape)+512,
          n::Mul(n::Mul(terms,3),sizeof(lane_cost::Term))));
      if(!lanes::ReservePlannerWorkspace(s.ledger(),shape_metadata,bytes,lane.optimized_pair))return false;
      shapes=GroupedShapes(*column.layout,query,lane,result.baseline.intervals);
      if(result.unified)for(S q=0;q<shapes.size();++q) {
        const S ket=result.baseline.intervals[q].right_charge;
        for(S b=0;b<order;++b) {
          const auto& slot=reference.at(b*order+ket).matrix;
          if(!slot.shape[0])continue;
          n::Require(slot.tile==options.tile,"MPO publication tile differs from planner geometry");
          shapes[q].donor_rows=n::Add(shapes[q].donor_rows,lane_cost::OwnerBound(slot.shape[0],lane.grid[0],slot.tile));
        }
      }
      result.models.reserve(lane.groups);
      lane_cost::Features sum,local_work;
      double pooled_times[4]{},leftover=0;
      for(S g=0;g<lane.groups;++g) {
        const auto work=lane_cost::GroupFeatures(coarse_plan.at(g),result.baseline.intervals,shapes,coarse_elements,cost_grid,lane.unified_cost);
        const auto* t=telemetry.data()+g*fields;
        result.models.push_back(lane_cost::Fit(work,t[0]/child_size,t[1]/child_size,t[2]/child_size,t[3]/child_size));
        if(g==ref.group_id)local_work=work;
        if(!result.unified)continue;
        auto& fit=*result.unified;
        fit.reference_donor=std::max(fit.reference_donor,work.donor);
        sum=lane_cost::Add(sum,work);
        lane_model::Moments group;
        for(S i=0;i<group.fields;++i)group.data[i]=t[5+i]/child_size;
        if(group.data[11]!=lane_model::Exact(work.critical_local_macs)||group.data[12]!=lane_model::Exact(work.surface)||
            group.data[13]!=lane_model::Exact(work.gemm_calls))throw std::invalid_argument("pooled group feature mismatch");
        lane_model::CheckTime(group.data[14],t[1]/child_size);lane_model::CheckTime(group.data[15],t[2]/child_size);
        fit.moments.Add(group);
        for(S i=0;i<4;++i)lane_model::Plus(pooled_times[i],t[i]/child_size);
        const double parts=(t[1]+t[2]+t[3])/child_size,kernel=t[0]/child_size;
        if(parts>kernel)lane_model::CheckTime(parts,kernel);
        lane_model::Plus(leftover,std::max(0.,kernel-parts));
      }
      if(result.unified) {
        auto& fit=*result.unified;
        n::Require(fit.reference_donor==ref.unified->publication.max_entries,"MPO reference publication donor mismatch");
        fit.candidate_donor=fit.reference_donor;
        fit.law=lane_model::Fit(fit.moments,child_size);
        fit.pooled=lane_cost::Fit(sum,pooled_times[0],pooled_times[1],pooled_times[2],pooled_times[3]);
        fit.pooled.seconds_per_mac=pooled_times[1]/sum.multiply_adds;
        fit.pooled.seconds_per_call=pooled_times[2]/sum.gemm_calls;
        fit.pooled.seconds_per_route_element=pooled_times[3]/sum.route_elements;
        fit.pooled.seconds_per_piece=leftover/sum.pieces;
        fit.pooled.unified=true;fit.pooled.coefficients=fit.law.coefficients;
      }
      predict(result.coarse,local_work,result.models.at(ref.group_id));
      return true;
    });
    decltype(telemetry){}.swap(telemetry);
    telemetry_memory.reset();
    if(!have_storage) {
      decltype(shapes){}.swap(shapes);
      decltype(result.models){}.swap(result.models);
      shape_metadata.reset();
      result.coarse.predicted_seconds=0;
      result.coarse.predicted_critical_local_macs=0;
      result.coarse.predicted_gemm_calls=result.coarse.predicted_route_elements=result.coarse.predicted_pieces=0;
      if(result.unified) {
        result.unified->law={};result.unified->pooled={};result.unified->moments={};
        result.unified->reference_donor=result.unified->candidate_donor=0;
        result.coarse.unified->surface=result.coarse.unified->donor=0;
        result.coarse.unified->group_grid_seconds=result.coarse.unified->pooled_mac_seconds=0;
      }
      result.fallback_reason="planner_workspace";
    }
    result.calibration_seconds=MPI_Wtime()-calibration_start;
    const double plan_start=MPI_Wtime();
    S step=options.tile;
    std::optional<local::MemoryReservation> scratch;
    const bool planned=lanes::PlannerSetup(comm,lane.optimized_pair,[&]{
      if(result.models.empty()) {
        if(lane.repeated)adaptive_plan=coarse_plan; // OLD2 still needs it.
        return true;
      }
      if(result.unified&&!result.unified->law.supported()) {
        adaptive_plan=coarse_plan;result.fallback_reason="insufficient_shape_support";
        result.candidate.policy="reference_fallback";return true;
      }
      if(lane.optimized_pair) {
        S terms=0;
        for(const auto& shape:shapes)terms=std::max(terms,shape.gemms.size());
        step=lane_cost::RefinedStep(result.baseline.intervals,options.tile,lane.groups,n::Mul(terms,result.unified?8:1));
      }
      const S atoms=lane_cost::BoundedAtoms(result.baseline.intervals,step);
      const S bytes=lane_cost::PlannerBytes(atoms,lane.groups,lane.unified_cost);
      if(result.unified)result.unified->planner_bytes=bytes;
      if(bytes&&!lanes::ReservePlannerWorkspace(s.ledger(),scratch,bytes,lane.optimized_pair))return false;
      auto plan=lane_cost::Plan(result.baseline.intervals,shapes,coarse_plan,result.models,step,coarse_elements,
                                lane.optimized_pair,cost_grid,result.unified?&result.unified->pooled:nullptr);
      adaptive_plan=std::move(plan.groups);
      if(result.unified) {
        S donor=0;
        for(const auto& group:adaptive_plan)
          donor=std::max(donor,lane_cost::GroupFeatures(group,result.baseline.intervals,shapes,coarse_elements,cost_grid,true).donor);
        n::Require(donor<=result.unified->reference_donor,"MPO unified donor cap violated");
        result.unified->candidate_donor=donor;
      }
      result.candidate.policy=lane.optimized_pair?(plan.fallback?"reference_fallback":(lane.unified_cost?"unified_shape":(lane.grid_cost?"grid_shape":"refined_shape"))):
          (plan.fallback?"mac_balanced_fallback":"measured_shape");
      if(plan.fallback)result.fallback_reason=plan.reason;
      return true;
    });
    if(result.models.empty()||!planned) {
      // The paired run has consumed OLD1. Reuse its validated storage even
      // if another rank already built a complete tentative candidate.
      if(!lane.repeated)adaptive_plan=std::move(coarse_plan);
      result.candidate.policy=lane.optimized_pair?"reference_fallback":"mac_balanced_fallback";
      if(!planned) {
        result.fallback_reason="planner_workspace";
        if(result.unified)result.unified->candidate_donor=result.unified->reference_donor;
      }
    }
    n::U plan_hash=UINT64_C(14695981039346656037);
    for(const auto& group:adaptive_plan) {
      n::Word(plan_hash,group.size());
      for(const auto& part:group) {
        n::Word(plan_hash,part.right_charge);n::Word(plan_hash,part.first);
        n::Word(plan_hash,part.width);n::Word(plan_hash,part.multiply_adds);
      }
    }
    n::Agree(comm,plan_hash);
    result.planning_seconds+=MPI_Wtime()-plan_start;
  }
  compare_child(lane.adaptive?Run::adaptive:(lane.balanced?Run::mac:Run::modulo),
      "new1",result.candidate,result.compared_elements,result.max_abs_difference,
      result.relative_difference);
  if(samples) {
    n::Phase(comm,[&]{
      result.trials.push_back({"old1",result.coarse,result.coarse_compared_elements,
          result.coarse_max_abs_difference,result.coarse_relative_difference});
      result.trials.push_back({"new1",result.candidate,result.compared_elements,
          result.max_abs_difference,result.relative_difference});
      if(lane.optimized_pair)return;
      result.trials.emplace_back();result.trials[2].label="new2";
      result.trials[2].arm.policy=result.candidate.policy;
      result.trials.emplace_back();result.trials[3].label="old2";
    });
    for(S i=2;i<result.trials.size();++i) {
      auto& t=result.trials[i];
      compare_child(i==2?Run::adaptive:Run::mac,t.label,t.arm,t.compared_elements,t.max_abs_difference,t.relative_difference);
    }
  } else result.candidate.elapsed_seconds+=result.calibration_seconds+result.planning_seconds;
  Observe(s,observer,"lane_compare_complete",lane.column,0,result.candidate.statistics);
  return result;
}
#endif
} // namespace sam::mpo_measurement
