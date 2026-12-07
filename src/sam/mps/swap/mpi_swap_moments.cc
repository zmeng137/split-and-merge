#include "mps/swap/mpi_swap_moments.h"
#include "profiling/native_operation_profile.h"
#include <cmath>
#include <cstring>
#include <set>
#include "mps/swap/swap_moment_traversal.h"
// Only the forced-include test probe overrides this expression to retain
// generic-panel regression fixtures. Production always uses the metadata proof.
#ifndef SAM_SWAP_MOMENT_TEST_BLOCK_PRODUCT
#define SAM_SWAP_MOMENT_TEST_BLOCK_PRODUCT(condition) (condition)
#endif
#ifndef SAM_SWAP_MOMENT_TEST_POINT
#define SAM_SWAP_MOMENT_TEST_POINT(name) ((void)0)
#endif
#ifndef SAM_SWAP_MOMENT_TEST_SCOPE
#define SAM_SWAP_MOMENT_TEST_SCOPE(local,environment) ((void)0)
#endif
namespace sam::platform {
using namespace native_runtime;
namespace {
// Immutable for one block. Runtime WORLD and prepared group lifetimes stay
// unchanged; only scratch and panel coordination may use the selected group.
struct MomentExecutionScope {
  MpiNativeTensorRuntime& runtime;
  const Group* const owner_group;
  const MPI_Comm communicator;
  MomentExecutionScope(MpiNativeTensorRuntime& rt):runtime(rt),owner_group(nullptr),communicator(rt.communicator()){}
  MomentExecutionScope(MpiNativeTensorRuntime& rt,const Group& group):runtime(rt),owner_group(&group),communicator(group.comm){}
  Block Allocate(const Block& source,const std::shared_ptr<Group>& group,const NativeTensorLayout& layout,NativeTensorStatistics& stats)const{
    if(!owner_group)return runtime.Allocate(source,group,layout,&stats);
    Block b;
    Phase(communicator,[&]{const Measure measured(&stats.redistribution_setup_seconds);
      SAM_SWAP_MOMENT_TEST_POINT("scratch");
      Require(group.get()==owner_group&&group->gemm.has_value(),"moment owner scratch group invalid");
      b.id=source.id;b.sites=source.sites;b.group=group;b.tensor.layout=layout;b.private_storage=true;NativeTensorMatrixShape(layout);
    },&stats);
    b.tensor=AllocateScalapackNativeTensor(*group->gemm,layout,communicator);return b;
  }
};
NativeTensorLayout Matrix(S channels,S bond,S tile,bool stacked){
  return {{channels,bond,bond},stacked?std::vector<S>{0,1}:std::vector<S>{1},stacked?std::vector<S>{2}:std::vector<S>{0,2},tile};
}
ScalapackLocalMatrixLayout Local(const Block& b){return b.group->gemm?b.group->gemm->LocalLayout(b.tensor.matrix.global_shape,b.tensor.matrix.tile):ScalapackLocalMatrixLayout{};}
// Singleton ownership is a global topology proof, independent of payload.
// Spectators still enter the same failure-coordinating WORLD phase. Other
// layouts reuse the runtime's cached owner-union bounded Route protocol.
template<class Read,class Target,class Write> void MomentRoute(const MomentExecutionScope& scope,const Group& from,const Group& to,S count,S frame,Read read,Target target,Write write,NativeTensorStatistics& stats){
  auto& rt=scope.runtime;
  if(from.owners.size()!=1||from.owners!=to.owners){
    if(!scope.owner_group){rt.RouteOwnerPayload(from,to,count,frame,read,target,write,&stats);return;}
    Route(scope.communicator,rt.ledger(),count,frame,read,[&](S index){
      SAM_SWAP_MOMENT_TEST_POINT("route-map");auto d=target(index);
      const auto at=std::lower_bound(to.owners.begin(),to.owners.end(),d.first);
      Require(at!=to.owners.end()&&*at==d.first,"moment destination outside owner group");
      d.first=S(at-to.owners.begin());return d;
    },[&](S index,N value){SAM_SWAP_MOMENT_TEST_POINT("route-write");write(index,value);},&stats);return;
  }
  const Measure total(&stats.redistribution_seconds);const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeRedistribution,false);stats.route_detail_available=true;
  Phase(scope.communicator,[&]{const Measure mapping(&stats.redistribution_mapping_seconds);Require(frame>0,"native route frame must be positive");Require(!count||rt.rank()==from.owners.front(),"moment singleton source owner invalid");
    for(S at=0;at<count;++at){const auto e=read(at);const auto d=target(e.index);Require(d.first==rt.rank(),"moment singleton target owner invalid");Require(std::isfinite(e.value.real)&&std::isfinite(e.value.imag),"swap moment route nonfinite");write(d.second,e.value);}
  },&stats);++stats.redistribution_passes;stats.local_repacked_values+=count;stats.redistribution_coordinate_decodes+=count;
}
// At most three channel ranges, derived from block-cyclic row metadata. No
// tensor-sized index list or scan is required to enumerate valid contributions.
struct ChannelEntries {
  struct Range{S first=0,rows=0,power=0,powers=0,end=0;};std::array<Range,3> ranges{};S count=0;
  ChannelEntries(const Block& b,const ScalapackLocalMatrixLayout& loc,S input,S output){
    if(!loc.local_elements)return;
    const S tile=b.tensor.matrix.tile,grid=b.group->grid[0],process=loc.process_row,bond=b.tensor.layout.extents[1];
    const auto prefix=[&](S limit){return moment_geometry::Prefix(limit,tile,grid,process);};
    for(S c=input;c<3;++c){auto& r=ranges[c];r.first=prefix(Mul(c-input,bond));r.rows=prefix(Mul(c-input+1,bond))-r.first;r.power=output>c?output-c:0;r.powers=3-c-r.power;count=Add(count,Mul(Mul(r.rows,loc.local_columns),r.powers));r.end=count;}
  }
  std::pair<S,S> operator()(S at,const ScalapackLocalMatrixLayout& loc)const{
    S begin=0;for(const auto& r:ranges){if(at<r.end){const S n=(at-begin)/r.powers;return {Mul(n/r.rows,loc.local_rows)+r.first+n%r.rows,r.power+(at-begin)%r.powers};}begin=r.end;}
    throw local::InternalFault("moment compact channel index invalid");
  }
};
template<class Mapper> void Map(MpiNativeTensorRuntime& rt,const Block& from,Block& to,S fanout,Mapper mapper,const SwapMomentOptions& o,SwapMomentResult& result,bool channels=false,S input=0,S output=0){
  const auto world=rt.communicator();std::optional<local::MemoryReservation> memory;std::optional<Destination> dest;ScalapackLocalMatrixLayout loc{};
  S cached=std::numeric_limits<S>::max();Entry value{};std::optional<ChannelEntries> compact;S count=0;
  Phase(world,[&]{memory.emplace(rt.ledger()->ReserveWorkspace(Mul(to.group->owners.size(),sizeof(S))));dest.emplace(*to.group,to.tensor.layout);loc=Local(from);if(channels){compact.emplace(from,loc,input,output);count=compact->count;}else count=Mul(loc.local_elements,fanout);});
  MomentRoute(rt,*from.group,*to.group,count,o.frame_elements,[&](S at){const auto item=compact?(*compact)(at,loc):std::pair<S,S>{at/fanout,at%fanout};if(item.first!=cached){value=ReadNative(from,loc,item.first);cached=item.first;}return mapper(value,item.second);},[&](S at){return (*dest)(at);},[&](S at,N z){Require(at<to.tensor.matrix.storage_elements,"swap moment route target out of bounds");auto& y=to.tensor.matrix.data[at];y.real+=z.real;y.imag+=z.imag;Require(std::isfinite(y.real)&&std::isfinite(y.imag),"swap moment route nonfinite");},result.statistics);
}
// A bounded sufficient proof, never a payload scan: each witness is an actual
// contribution whose source/target process coordinates differ. Unknown layouts
// keep separate routes, so a local-only stream cannot extend a remote loop.
bool WeightedStreamsHaveRemoteEntries(std::array<S,2> grid,S tile,S p,S in,S out,S input,S output){
  Require(grid[0]&&grid[1]&&tile&&p&&in&&out&&input<=1&&output<=1,"swap moment weighted geometry invalid");
  const auto points=[&](S n){return std::array<S,3>{0,std::min(tile,n-1),n-1};};
  const auto remote=[&](S sr,S sc,S tr,S tc){return sr/tile%grid[0]!=tr/tile%grid[0]||sc/tile%grid[1]!=tc/tile%grid[1];};
  bool transported=false,identity=false;
  for(S k:points(p))for(S i:points(in))for(S r:points(out)){
    const S source_column=Add(Mul(k,out),r),target_row=Add(Mul(k,in),i);
    for(S power=output;power<3;++power)
      identity=identity||remote(i,source_column,target_row,Add(Mul(power-output,out),r));
    for(S c=input;c<3;++c)for(S power=0;c+power<3;++power)if(c+power>=output)
      transported=transported||remote(Add(Mul(c-input,in),i),source_column,target_row,Add(Mul(c+power-output,out),r));
    if(transported&&identity)return true;
  }
  return false;
}
// Share destination preparation. Concatenate only when BOTH streams are proven
// remote; otherwise preserve their independent local fast paths. In the remote
// case ceil(max(A+B)/F) <= ceil(max(A)/F)+ceil(max(B)/F), so frames cannot grow.
void WeightedChannels(const MomentExecutionScope& scope,const Block& horizontal,const Block* temporary,Block& to,const std::vector<double>& weights,bool identity,S input,S output,const SwapMomentOptions& o,SwapMomentResult& result){
  auto& rt=scope.runtime;
  std::optional<local::MemoryReservation> memory;std::optional<Destination> dest;
  ScalapackLocalMatrixLayout hloc{},tloc{};std::optional<ChannelEntries> compact;
  const S p=horizontal.tensor.layout.extents[0],in=horizontal.tensor.layout.extents[1],out=horizontal.tensor.layout.extents[2];
  S transported=0,identity_entries=0,count=0;bool fuse=false;std::array<S,2> cached{std::numeric_limits<S>::max(),std::numeric_limits<S>::max()};std::array<Entry,2> values{};
  Phase(scope.communicator,[&]{
    Require(horizontal.group==to.group&&(!temporary||temporary->group==to.group),"swap moment weighted groups differ");
    Require(input<=1&&output<=1&&weights.size()==p&&(temporary||identity),"swap moment weighted channels invalid");
    memory.emplace(rt.ledger()->ReserveWorkspace(Mul(to.group->owners.size(),sizeof(S))));dest.emplace(*to.group,to.tensor.layout);
    if(temporary){tloc=Local(*temporary);compact.emplace(*temporary,tloc,input,output);transported=compact->count;}
    if(identity){hloc=Local(horizontal);identity_entries=Mul(hloc.local_elements,3-output);}
    fuse=temporary&&identity&&WeightedStreamsHaveRemoteEntries(to.group->grid,to.group->tile,p,in,out,input,output);
    count=fuse?Add(transported,identity_entries):temporary?transported:identity_entries;
  });
  const auto route=[&](S entries,bool identity_only){MomentRoute(scope,*to.group,*to.group,entries,o.frame_elements,[&](S at){
    const bool from_temporary=!identity_only&&at<transported;const S stream=from_temporary?0:1;
    const S position=identity_only||from_temporary?at:at-transported;
    const auto item=from_temporary?(*compact)(position,tloc):std::pair<S,S>{position/(3-output),position%(3-output)+output};
    if(item.first!=cached[stream]){values[stream]=ReadNative(from_temporary?*temporary:horizontal,from_temporary?tloc:hloc,item.first);cached[stream]=item.first;}
    auto e=values[stream];const S r=e.index%out,k=from_temporary?e.index/out%p:e.index/(out*in),i=from_temporary?e.index/(out*p)%in:e.index/out%in;
    const S c=from_temporary?e.index/(out*p*in)+input:0,power=item.second,target=c+power;
    double factor=power?weights[k]:1;if(power==2)factor*=factor;if(c==1&&power==1)factor*=2;
    e.value.real*=factor;e.value.imag*=factor;e.index=((k*in+i)*(3-output)+target-output)*out+r;return e;
  },[&](S at){return (*dest)(at);},[&](S at,N z){
    Require(at<to.tensor.matrix.storage_elements,"swap moment route target out of bounds");auto& y=to.tensor.matrix.data[at];y.real+=z.real;y.imag+=z.imag;Require(std::isfinite(y.real)&&std::isfinite(y.imag),"swap moment route nonfinite");
  },result.statistics);};
  route(count,!temporary);
  if(temporary&&identity&&!fuse)route(identity_entries,true);
  if(identity)++result.canonical_identity_panels;
}
Block Relayout(MpiNativeTensorRuntime& rt,const Block& b,const NativeTensorLayout& layout,const std::shared_ptr<Group>& group,const SwapMomentOptions& o,SwapMomentResult& result){
  if(b.group==group&&NativeTensorMatrixLayoutEquivalent(b.tensor.layout,layout)){
    Block alias;Phase(rt.communicator(),[&]{NativeTensorMatrixShape(layout);alias=b;alias.tensor.layout=layout;});++result.statistics.reused_buffers;return alias;
  }
  auto out=rt.Allocate(b,group,layout,&result.statistics);Map(rt,b,out,1,[](Entry e,S){return e;},o,result);return out;
}
void Panels(const MomentExecutionScope& scope,const Block& source,MomentPanelTraversal& traversal,const std::shared_ptr<Group>& group,S first,S p,bool reverse,const SwapMomentOptions& o,SwapMomentResult& result,Block& horizontal,Block& vertical){
  auto& rt=scope.runtime;
  const S left=source.tensor.layout.extents.front(),right=source.tensor.layout.extents.back();
  const S in=reverse?right:left,out=reverse?left:right;
  NativeTensorLayout l,v;bool alias=false;Phase(scope.communicator,[&]{l={{p,in,out},{1},{0,2},group->tile};v=l;v.row_axes={0,1};v.column_axes={2};alias=NativeTensorMatrixLayoutEquivalent(l,v);});
  if(!horizontal.group)horizontal=scope.Allocate(source,group,l,result.statistics);else ++result.statistics.reused_buffers;
  if(alias){Phase(scope.communicator,[&]{vertical=horizontal;vertical.tensor.layout=v;});++result.statistics.reused_buffers;}
  else if(!vertical.group)vertical=scope.Allocate(source,group,v,result.statistics);else ++result.statistics.reused_buffers;
  std::optional<local::MemoryReservation> memory;std::optional<Destination> dst,vdst;const std::vector<Entry>* selected=nullptr;const S targets=alias?1:2;S count=0;
  Phase(scope.communicator,[&]{SAM_SWAP_MOMENT_TEST_POINT("destination");memory.emplace(rt.ledger()->ReserveWorkspace(Mul(Mul(targets,group->owners.size()),sizeof(S))));dst.emplace(*group,l);if(!alias)vdst.emplace(*group,v);
    SAM_SWAP_MOMENT_TEST_POINT("traversal");selected=&traversal.Select(first,p,reverse,result.source_index_candidates,result.source_values_read);count=Mul(selected->size(),targets);Mul(Mul(Mul(p,in),out),targets);Mul(std::max(horizontal.tensor.matrix.storage_elements,vertical.tensor.matrix.storage_elements),targets);});
  MomentRoute(scope,*source.group,*group,count,o.frame_elements,[&](S at){auto e=(*selected)[at/targets];e.index=Add(Mul(e.index,targets),at%targets);return e;},[&](S i){const S which=i%targets;auto d=which?(*vdst)(i/targets):(*dst)(i/targets);d.second=Add(Mul(d.second,targets),which);return d;},[&](S i,N z){auto& target=i%targets?vertical:horizontal;const S at=i/targets;Require(at<target.tensor.matrix.storage_elements,"swap moment panel target out of bounds");target.tensor.matrix.data[at]=z;},result.statistics);
  ++result.source_panels_prepared;result.source_panel_channel_reuses+=2;
}
double Weight(S bits,S sites){S ones=0;while(bits){ones+=bits&1;bits>>=1;}return double(sites)-2*double(ones);}
// With unit inter-block bonds the state is exactly a product of block states,
// even when each block is internally entangled. Read only the resident shards;
// one scalar reduction supplies each block's (norm, sum-Z, sum-Z-squared).
void BondOneProduct(MpiNativeTensorRuntime& rt,const std::vector<Block>& blocks,S sites,S metadata_bytes,const SwapMomentOptions& options,SwapMomentResult& result){
  const auto world=rt.communicator();std::vector<std::array<long double,3>> moments;
  std::optional<local::MemoryReservation> memory;int scalar_count=0;
  Phase(world,[&]{
    scalar_count=Int(Mul(blocks.size(),3));const S bytes=Mul(blocks.size(),sizeof(moments[0]));
    result.admitted_local_bytes=Add(metadata_bytes,bytes);
    Require(result.admitted_local_bytes<=options.max_workspace_bytes,"swap moment workspace admission failed");
    memory.emplace(rt.ledger()->ReserveWorkspace(bytes));moments.resize(blocks.size());
    Require(moments.capacity()<=blocks.size(),"moment product capacity exceeds admission");
  });
  result.statistics.tensor_path_statistics_available=true;result.statistics.route_detail_available=true;
  result.estimated_left_work=0;result.estimated_right_work=0;
  Phase(world,[&]{for(S index=0;index<blocks.size();++index){
    const auto& source=blocks[index];const auto& group=source.group;const auto loc=Local(source);
    SwapMomentBlockDiagnostic diagnostic;diagnostic.block=index;diagnostic.input_bond=1;diagnostic.output_bond=1;
    diagnostic.physical=local::CheckedPowerOfTwo(source.sites.size());diagnostic.source_group=group->fingerprint;diagnostic.selected_group=group->fingerprint;
    diagnostic.grid=group->grid;diagnostic.tile=group->tile;diagnostic.owner_ranks=group->owners.size();diagnostic.owner_first=group->owners.front();diagnostic.admitted_bytes=result.admitted_local_bytes;diagnostic.reason="exact-bond-one-product";
    NativeTensorStatistics block_stats;block_stats.tensor_path_statistics_available=true;block_stats.route_detail_available=true;
    std::optional<benchmark::NativeOperationScope> boundary;
    if(options.profile_boundaries){auto metadata=benchmark::CurrentNativeOperation().metadata;
      metadata.kind="swap_moment_product_block";metadata.block=index;metadata.source_block=index;
      metadata.input_shape=source.tensor.matrix.global_shape;metadata.output_shape={1,3};metadata.owner_ranks=group->owners.size();metadata.owner_first_rank=group->owners.front();metadata.owner_nodes=group->nodes;metadata.threads=group->threads;metadata.grid=group->grid;metadata.tile=group->tile;
      metadata.selection_reason=diagnostic.reason;metadata.source_group=group->fingerprint;metadata.environment_group=0;metadata.physical_count=diagnostic.physical;metadata.physical_panel=0;metadata.opening_output_tile_owners=0;metadata.closing_output_tile_owners=0;metadata.geometry_heuristic=0;
      boundary.emplace(metadata,&block_stats,true);
    }
    // The existing packing-path field includes resident source extraction.
    // Here it measures just the local scan, with no packing or tensor routes;
    // the scalar collective is timed separately below.
    {Measure scan(&diagnostic.packing_seconds);auto& sums=moments[index];for(S at=0;at<loc.local_elements;++at){
      const auto entry=ReadNative(source,loc,at);const auto z=entry.value;
      Require(std::isfinite(z.real)&&std::isfinite(z.imag),"swap moment product source nonfinite");
      // Canonical decodes arbitrary row/column axis order. Unit boundary axes
      // leave precisely the physical bits; popcount is independent of labels.
      const long double real=z.real,imag=z.imag,probability=real*real+imag*imag,weight=Weight(entry.index,source.sites.size());
      sums[0]+=probability;sums[1]+=probability*weight;sums[2]+=probability*weight*weight;
    }}
    result.packing_seconds+=diagnostic.packing_seconds;
    result.source_values_read=Add(result.source_values_read,loc.local_elements);result.source_index_candidates=Add(result.source_index_candidates,loc.local_elements);
    result.blocks.push_back(diagnostic);++result.resident_group_blocks;
  }});
  static_assert(sizeof(moments[0])==3*sizeof(long double));
  {Measure measured(&result.reduction_seconds);Reduce(world,MPI_IN_PLACE,moments.data(),scalar_count,MPI_LONG_DOUBLE,MPI_SUM);}
  Phase(world,[&]{long double norm=1,first=0,second=0;
    for(const auto& sums:moments){for(long double x:sums)Require(std::isfinite(x),"swap moment product scalar nonfinite");Require(sums[0]>0,"swap moment product block norm invalid");
      const long double mu=sums[1]/sums[0],mu2=sums[2]/sums[0];
      second+=mu2+2*first*mu;first+=mu;norm*=sums[0];
    }
    result.norm2=double(norm);result.mz=double(first/sites);result.mz2=double(second/sites/sites);
    Require(std::isfinite(result.norm2)&&result.norm2>0,"swap moment product norm invalid");
    Require(std::isfinite(result.mz)&&std::isfinite(result.mz2),"swap normalized moments nonfinite");
  });
}
void Gemm(const MomentExecutionScope& scope,const Block& left,const Block& right,Block& out,bool adjoint,bool accumulate,SwapMomentResult& result){
  NativeGemmMatrixView a,b,c;
  Phase(scope.communicator,[&]{
    SAM_SWAP_MOMENT_TEST_POINT("gemm-prepare");
    a=left.tensor.matrix;b=right.tensor.matrix;c=out.tensor.matrix;
    SAM_SWAP_MOMENT_TEST_POINT("activation-prepare");
  });
  Phase(scope.communicator,[&]{if(!out.group->gemm)return;
    auto authority=[&]{Measure measured(&result.activation_seconds);const benchmark::ScopedFactorStage stage(benchmark::FactorStage::kNativeActivation);return out.group->policy?out.group->policy->Activate():nullptr;}();
    out.group->gemm->MultiplyRegularPanels(adjoint?NativeGemmOperation::kConjugateTranspose:NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,{1,0},a,b,{accumulate?1.0:0.0,0},c,{},&result.statistics.gemm_details);
  });++result.gemm_calls;
}
}
SwapMomentWorkspaceBound BoundSwapMomentWorkspace(const NativeResidentBlockPlacement& placement,S rank,S world,S in,S out,S p,S frame,S blocks,S sites,S prepared){
  Require(world&&rank<world&&in&&out&&p&&frame&&placement.tile,"swap moment bound dimensions invalid");
  Require(!placement.owners.empty()&&std::is_sorted(placement.owners.begin(),placement.owners.end())&&std::adjacent_find(placement.owners.begin(),placement.owners.end())==placement.owners.end()&&placement.owners.back()<world,"swap moment bound owners invalid");
  Require(Mul(placement.grid[0],placement.grid[1])==placement.owners.size(),"swap moment bound grid invalid");
  std::vector<S> order(placement.owners.size());std::iota(order.begin(),order.end(),0);
  const auto owner=std::lower_bound(placement.owners.begin(),placement.owners.end(),rank);
  const bool member=owner!=placement.owners.end()&&*owner==rank;
  const auto bytes=[&](S rows,S cols){return member?Mul(BuildScalapackLocalMatrixLayout({rows,cols},placement.grid,{placement.tile,placement.tile},order,S(owner-placement.owners.begin())).storage_elements,sizeof(N)):0;};
  SwapMomentWorkspaceBound b;
  // Two current-group environment allocations cover redistribution overlap.
  // A different source group's old environment remains charged to the input
  // ledger and is explicitly added to the runtime cap before admission.
  b.resident_bytes=Add(Add(bytes(in,Mul(3,in)),bytes(Mul(3,in),in)),bytes(out,Mul(3,out)));
  b.resident_bytes=Add(b.resident_bytes,Add(bytes(in,Mul(p,out)),bytes(Mul(p,in),out)));
  b.resident_bytes=Add(b.resident_bytes,Add(bytes(Mul(3,in),Mul(p,out)),bytes(Mul(p,in),Mul(3,out))));
  // Also admits the startup placement list (released before contraction),
  // including its owner vectors and capacity; the handle list survives it.
  const S metadata=Add(65536,Add(Add(Mul(prepared,Add(512,Mul(world,sizeof(S)))),768),Add(Mul(world,256),Add(Mul(blocks,1024),Mul(sites,256)))));
  // Cached panel entries and the two bond-coordinate lists conservatively
  // assume all on one rank; row_free*column_free=in*out, hence their
  // sum is bounded by in*out+1. The cache is scoped to this source block.
  const S indices=Add(Mul(Mul(Mul(p,in),out),sizeof(Entry)),Mul(Add(Mul(in,out),1),3*sizeof(S)));
  const S route=Add(Mul(Mul(frame,world),2*sizeof(Entry)),Mul(frame,sizeof(Entry)+sizeof(S)));
  // The shared H/V stream owns two destination leading-dimension tables.
  b.workspace_bytes=Add(Add(metadata,Mul(Mul(2,placement.owners.size()),sizeof(S))),Add(Add(indices,Mul(p,sizeof(double))),route));b.total_bytes=Add(b.resident_bytes,b.workspace_bytes);return b;
}
SwapMomentResult MeasureSwapMoments(MpiNativeTensorRuntime& rt,const std::vector<Block>& blocks,S center,const SwapMomentOptions& options){
  SwapMomentResult result;MeasureSwapMoments(rt,blocks,center,options,result);return result;
}
void MeasureSwapMoments(MpiNativeTensorRuntime& rt,const std::vector<Block>& blocks,S center,const SwapMomentOptions& options,SwapMomentResult& result){
  result={};const auto world=rt.communicator();S sites=0;U hash=UINT64_C(14695981039346656037);std::optional<local::MemoryReservation> host;bool unit_bonds=true;
  std::vector<std::shared_ptr<Group>> candidates;std::vector<int> fits;std::vector<S> bounds;
  Phase(world,[&]{Require(!blocks.empty()&&center<blocks.size(),"swap moments canonical center invalid");Require(options.max_physical_panel&&options.frame_elements&&options.max_workspace_bytes,"swap moment limits missing");Require(std::isfinite(options.imaginary_relative_tolerance)&&options.imaginary_relative_tolerance>0,"swap moment tolerance invalid");
    Require(options.direction==SwapMomentDirection::kAutomatic||options.direction==SwapMomentDirection::kLeftToRight||options.direction==SwapMomentDirection::kRightToLeft,"swap moment direction invalid");
    Word(hash,blocks.size());Word(hash,center);Word(hash,S(options.direction));Word(hash,options.max_physical_panel);Word(hash,options.frame_elements);Word(hash,options.max_workspace_bytes);U tolerance=0;std::memcpy(&tolerance,&options.imaginary_relative_tolerance,sizeof(tolerance));Word(hash,tolerance);Word(hash,options.compute_group?options.compute_group->fingerprint:0);Word(hash,options.prefer_source_groups);
    Word(hash,options.prepared_groups.size());for(const auto& g:options.prepared_groups){Require(rt.OwnsGroup(g),"moment candidate not prepared by this runtime");Word(hash,g->fingerprint);}
    if(options.compute_group)Require(rt.OwnsGroup(options.compute_group),"moment fallback group not prepared by this runtime");
    const S capacity=Add(options.prepared_groups.size(),3);Int(capacity);
    S metadata_sites=0;for(const auto& b:blocks)metadata_sites=Add(metadata_sites,b.sites.size());host.emplace(rt.ledger()->ReserveWorkspace(Add(8192,Add(Mul(capacity,256),Add(Mul(blocks.size(),256),Mul(metadata_sites,256))))));
    static_assert(sizeof(SwapMomentBlockDiagnostic)<=768);
    result.diagnostic_memory=std::make_shared<local::MemoryReservation>(rt.ledger()->ReserveWorkspace(Mul(blocks.size(),sizeof(SwapMomentBlockDiagnostic))));result.blocks.reserve(blocks.size());
    candidates.reserve(capacity);fits.reserve(capacity);bounds.reserve(capacity);Require(candidates.capacity()<=capacity&&fits.capacity()<=capacity&&bounds.capacity()<=capacity&&result.blocks.capacity()<=blocks.size(),"moment metadata capacity exceeds admission");
    std::set<S> labels;
    for(S i=0;i<blocks.size();++i){const auto& b=blocks[i];Require(rt.OwnsGroup(b.group)&&!b.group->owners.empty()&&!b.sites.empty(),"swap moment block absent");const auto& l=b.tensor.layout;NativeTensorMatrixShape(l);Require(l.extents.size()==b.sites.size()+2,"swap moment physical axes mismatch");for(S a=1;a+1<l.extents.size();++a)Require(l.extents[a]==2,"swap moment physical dimension not two");Require((i||l.extents.front()==1)&&(i+1<blocks.size()||l.extents.back()==1),"swap moments require open boundaries");if(i)Require(blocks[i-1].tensor.layout.extents.back()==l.extents.front(),"swap moment bond mismatch");for(S s:b.sites)Require(labels.insert(s).second,"swap moment duplicate logical site");sites=Add(sites,b.sites.size());Word(hash,LayoutHash(l));Word(hash,b.group->fingerprint);for(S s:b.sites)Word(hash,s);
      unit_bonds=unit_bonds&&l.extents.front()==1&&l.extents.back()==1;
      const long double p=local::CheckedPowerOfTwo(b.sites.size()),left=l.extents.front(),right=l.extents.back();result.estimated_left_work+=p*(3*left*left*right+3*left*right*right);result.estimated_right_work+=p*(3*right*right*left+3*right*left*left);
      // Identity input/output channels eliminate work on the canonical prefix.
      if(i<=center)result.estimated_left_work-=p*left*left*right;
      if(i<center)result.estimated_left_work-=p*left*right*right;
      if(i>=center)result.estimated_right_work-=p*right*right*left;
      if(i>center)result.estimated_right_work-=p*right*left*left;
      if(i==0)result.estimated_left_work-=2*p*left*left*right;
      if(i+1==blocks.size())result.estimated_right_work-=2*p*right*right*left;
    }
    result.direction=options.direction;if(result.direction==SwapMomentDirection::kAutomatic)result.direction=result.estimated_left_work<=result.estimated_right_work?SwapMomentDirection::kLeftToRight:SwapMomentDirection::kRightToLeft;
  });Agree(world,hash);
  if(SAM_SWAP_MOMENT_TEST_BLOCK_PRODUCT(unit_bonds)){BondOneProduct(rt,blocks,sites,Add(host->bytes(),result.diagnostic_memory->bytes()),options,result);return;}
  double norm=0;Phase(world,[&]{const auto& b=blocks[center];const auto loc=Local(b);for(S at=0;at<loc.local_elements;++at){const auto z=ReadNative(b,loc,at).value;Require(std::isfinite(z.real)&&std::isfinite(z.imag),"swap moment center nonfinite");norm+=z.real*z.real+z.imag*z.imag;}});
  {Measure measured(&result.reduction_seconds);Reduce(world,MPI_IN_PLACE,&norm,1,MPI_DOUBLE,MPI_SUM);}Require(std::isfinite(norm)&&norm>0,"swap moment center norm invalid");result.norm2=norm;
  const bool reverse=result.direction==SwapMomentDirection::kRightToLeft;Block environment;S environment_start=0;

  for(S step=0;step<blocks.size();++step){const S index=reverse?blocks.size()-1-step:step;const auto& source=blocks[index];auto group=options.compute_group?options.compute_group:source.group;
    const S in=reverse?source.tensor.layout.extents.back():source.tensor.layout.extents.front(),out=reverse?source.tensor.layout.extents.front():source.tensor.layout.extents.back(),physical=local::CheckedPowerOfTwo(source.sites.size());
    const bool identity=reverse?index>=center:index<=center;const S output_start=(reverse?index>center:index<center)?1:0;const S input_start=identity?1:0;
    S panel=std::min(physical,options.max_physical_panel),bound=0,selected=0,selection_environment_bytes=0,selection_saved_bytes=0;SwapMomentBlockDiagnostic diagnostic;
    const auto same_owner=[](const auto& a,const auto& b){return a&&b&&a->owners==b->owners;};
    Phase(world,[&]{candidates.clear();const auto add=[&](const auto& g){if(g&&std::find(candidates.begin(),candidates.end(),g)==candidates.end())candidates.push_back(g);};
      if(environment.group&&environment.group->gemm){
        selection_environment_bytes=Mul(environment.group->gemm->LocalLayout({in,Mul(3,in)},environment.tensor.matrix.tile).storage_elements,sizeof(N));
        const S actual=Mul(environment.tensor.matrix.storage_elements,sizeof(N));
        Require(selection_environment_bytes>=actual,"moment compact environment exceeds selection footprint");selection_saved_bytes=selection_environment_bytes-actual;
      }
      if(options.prefer_source_groups){add(source.group);add(environment.group);for(const auto& g:options.prepared_groups)if(same_owner(g,source.group)||same_owner(g,environment.group))add(g);}add(group);
      std::sort(candidates.begin(),candidates.end(),[](const auto& a,const auto& b){return std::tie(a->owners,a->grid,a->tile,a->threads)<std::tie(b->owners,b->grid,b->tile,b->threads);});
      fits.resize(candidates.size());bounds.resize(candidates.size());});
    for(;;){Phase(world,[&]{for(S c=0;c<candidates.size();++c){const auto& g=candidates[c];NativeResidentBlockPlacement placement;placement.owners=g->owners;placement.grid=g->grid;placement.tile=g->tile;
        const auto estimate=BoundSwapMomentWorkspace(placement,rt.rank(),rt.size(),in,out,panel,options.frame_elements,blocks.size(),sites,options.prepared_groups.size());bounds[c]=estimate.total_bytes;if(environment.group&&environment.group!=g)bounds[c]=Add(bounds[c],selection_environment_bytes);const auto h=rt.ledger()->available_headroom();fits[c]=bounds[c]<=options.max_workspace_bytes&&moment_geometry::FitsSelectionHeadroom(h,estimate.resident_bytes,estimate.workspace_bytes,estimate.total_bytes,selection_saved_bytes);
      }});
      Reduce(world,MPI_IN_PLACE,fits.data(),Int(fits.size()),MPI_INT,MPI_MIN);
      bool found=false;long double best=0;S best_movement=0;int best_class=2;
      Phase(world,[&]{for(S c=0;c<candidates.size();++c)if(fits[c]){const auto& g=candidates[c];const int category=options.prefer_source_groups&&!(same_owner(g,source.group)||same_owner(g,environment.group))?1:0;
          const auto load=moment_geometry::LoadBlock(g->grid,g->tile,in,out,physical,panel,step==0,input_start,output_start);
          S movement=g==source.group?0:Mul(Mul(in,physical),out);if(environment.group&&environment.group!=g)movement=Add(movement,Mul(3,Mul(in,in)));
          if(step+1<blocks.size()){const auto& next_source=blocks[reverse?index-1:index+1];if(!same_owner(g,next_source.group)){const auto& e=next_source.tensor.layout.extents;movement=Add(movement,std::min(Mul(3,Mul(out,out)),Mul(Mul(e.front(),local::CheckedPowerOfTwo(next_source.sites.size())),e.back())));}}
          if(!found||category<best_class||(category==best_class&&(load.heuristic<best||(load.heuristic==best&&movement<best_movement)))){found=true;selected=c;best=load.heuristic;best_movement=movement;best_class=category;diagnostic.load=load;}
        }});
      if(found)break;
      Require(panel>1,"swap moment workspace admission failed");panel=std::max(S(1),panel/2);
    }
    group=candidates[selected];bound=bounds[selected];
    // Report actual compact geometry; selection above deliberately retains
    // the old heuristic and admission footprint for a controlled change.
    diagnostic.load=moment_geometry::LoadBlock(group->grid,group->tile,in,out,physical,panel,step==0,input_start,output_start,true);
    const bool resident=same_owner(group,source.group)||same_owner(group,environment.group);
    if(options.prefer_source_groups?resident:group==source.group)++result.resident_group_blocks;else ++result.fallback_group_blocks;
    diagnostic.block=index;diagnostic.input_bond=in;diagnostic.output_bond=out;diagnostic.physical=physical;diagnostic.panel=panel;diagnostic.tail=physical%panel;diagnostic.source_group=source.group->fingerprint;diagnostic.environment_group=environment.group?environment.group->fingerprint:0;diagnostic.selected_group=group->fingerprint;diagnostic.grid=group->grid;diagnostic.tile=group->tile;diagnostic.owner_ranks=group->owners.size();diagnostic.owner_first=group->owners.front();diagnostic.admitted_bytes=bound;
    diagnostic.reason=!options.prefer_source_groups?"legacy":!resident?"resident-headroom-fallback":group==environment.group?"environment-reuse":same_owner(group,environment.group)&&!same_owner(group,source.group)?"environment-owner-shape":group==source.group?"source-reuse":"source-owner-shape";
    const auto before_stats=result.statistics;const auto before_packing=result.packing_seconds,before_activation=result.activation_seconds;
    NativeTensorStatistics block_stats;std::optional<benchmark::NativeOperationScope> block_boundary;
    if(options.profile_boundaries){auto metadata=benchmark::CurrentNativeOperation().metadata;
      metadata.kind=reverse?"swap_moment_rtl_block":"swap_moment_ltr_block";metadata.block=index;metadata.source_block=index;
      metadata.input_shape={in,Mul(panel,out)};metadata.output_shape={out,Mul(3-output_start,out)};metadata.owner_ranks=group->owners.size();metadata.owner_first_rank=group->owners.front();metadata.owner_nodes=group->nodes;metadata.threads=group->threads;metadata.grid=group->grid;metadata.tile=group->tile;metadata.selection_reason=diagnostic.reason;metadata.source_group=diagnostic.source_group;metadata.environment_group=diagnostic.environment_group;metadata.physical_count=physical;metadata.physical_panel=panel;metadata.opening_output_tile_owners=diagnostic.load.opening.output_owners;metadata.closing_output_tile_owners=diagnostic.load.closing.output_owners;metadata.geometry_heuristic=double(diagnostic.load.heuristic);
      block_boundary.emplace(metadata,&block_stats,true);
    }
    result.admitted_local_bytes=std::max(result.admitted_local_bytes,bound);
    std::optional<MomentPanelTraversal> traversal;Phase(world,[&]{traversal.emplace(source,panel,rt.ledger());});
    // Retain precisely the logical channels [environment_start,3). On the
    // canonical prefix the identity channel is supplied analytically by
    // WeightedChannels, so its unused storage need not displace current GEMMs.
    if(step){Measure packing(&result.packing_seconds);NativeTensorLayout next;Phase(world,[&]{
      Require(environment_start==input_start&&environment.tensor.layout.extents==std::vector<S>{3-input_start,in,in},"moment incoming channel range invalid");
      next=Matrix(3-input_start,in,group->tile,true);
    });environment=Relayout(rt,environment,next,group,options,result);}
    NativeTensorLayout next;Phase(world,[&]{next=Matrix(3-output_start,out,group->tile,false);});auto output=rt.Allocate(source,group,next,&result.statistics);
    const bool owner_local=same_owner(source.group,group);S spectator_passes=0,spectator_reuses=0;
    Phase(world,[&]{
      SAM_SWAP_MOMENT_TEST_POINT("preflight");
      if(!owner_local)return;
      Require(rt.OwnsGroup(source.group)&&rt.OwnsGroup(group),"moment owner group not prepared");
      const bool member=std::binary_search(group->owners.begin(),group->owners.end(),rt.rank());
      Require(member==bool(group->gemm)&&member==bool(source.group->gemm),"moment owner backend binding absent");
      Require(member?(group->comm!=MPI_COMM_NULL&&source.group->comm!=MPI_COMM_NULL):!source.tensor.matrix.data,"moment spectator payload or communicator invalid");
      for(S i=0;i<group->owners.size();++i)Require(group->order[i]==i&&source.group->order[i]==i,"moment owner order invalid");
      Require(output.group==group&&SameLayout(output.tensor.layout,next),"moment output layout invalid");
      if(step)Require(environment.group==group&&SameLayout(environment.tensor.layout,Matrix(3-input_start,in,group->tile,true)),"moment environment not relocated");
      if(member){Require(output.tensor.matrix.grid_identity==group->gemm->grid_identity(),"moment output grid identity invalid");
        Require(source.tensor.matrix.grid_identity==source.group->gemm->grid_identity(),"moment source grid identity invalid");
        if(step)Require(environment.tensor.matrix.grid_identity==group->gemm->grid_identity(),"moment environment grid identity invalid");}
      // At most two shapes. Derive logical counters without executing fake
      // spectator panels or extending the full/tail scratch lifetime.
      const auto summarize=[&](S p,S n){if(!n)return;
        const bool fused=step&&identity&&WeightedStreamsHaveRemoteEntries(group->grid,group->tile,p,in,out,input_start,output_start);
        spectator_passes=Add(spectator_passes,Mul(n,2+S(step&&identity&&!fused)));
        spectator_reuses=Add(spectator_reuses,Add(Mul(3+S(step!=0),n-1),S(p==1)));
      };
      summarize(panel,physical/panel);summarize(physical%panel,S(physical%panel!=0));
    });
    const MomentExecutionScope scope=owner_local?MomentExecutionScope(rt,*group):MomentExecutionScope(rt);
    const auto execute_panels=[&]{
    SAM_SWAP_MOMENT_TEST_SCOPE(owner_local,environment);
    // Scratch belongs only to this block and one panel shape. Equal-size
    // panels overwrite H/V and beta=0 temporary; weighted alone accumulates.
    Block horizontal,vertical,temporary,weighted;S scratch_physical=0;
    for(S first=0;first<physical;first+=panel){const S p=std::min(panel,physical-first);
      std::optional<benchmark::NativeOperationScope> boundary;
      if(options.profile_boundaries){auto metadata=benchmark::CurrentNativeOperation().metadata;
        metadata.kind=reverse?"swap_moment_rtl_panel":"swap_moment_ltr_panel";
        metadata.block=index;metadata.source_block=first;metadata.input_shape={in,Mul(p,out)};metadata.output_shape={out,Mul(3-output_start,out)};
        metadata.owner_ranks=group->owners.size();metadata.owner_first_rank=group->owners.front();metadata.owner_nodes=group->nodes;metadata.threads=group->threads;metadata.grid=group->grid;metadata.tile=group->tile;
        metadata.input_layout_hash=LayoutHash(source.tensor.layout);metadata.output_layout_hash=group->fingerprint;
        metadata.memory_context=rt.ledger().get();metadata.read_memory=[](const void* pointer,benchmark::NativeOperationMemory* memory){const auto& ledger=*static_cast<const local::MemoryLedger*>(pointer);memory->resident_bytes=ledger.resident_bytes();memory->workspace_bytes=ledger.workspace_bytes();memory->peak_total_bytes=ledger.peak_total_bytes();};
        boundary.emplace(metadata,&result.statistics);}
      std::vector<double> weights;std::optional<local::MemoryReservation> weight_memory;Phase(scope.communicator,[&]{
        // Release the full-panel leases before allocating a smaller tail, so
        // reuse cannot increase the existing simultaneous resident bound.
        if(p!=scratch_physical){horizontal={};vertical={};temporary={};weighted={};scratch_physical=p;}
        SAM_SWAP_MOMENT_TEST_POINT("weights");weight_memory.emplace(rt.ledger()->ReserveWorkspace(Mul(p,sizeof(double))));weights.resize(p);for(S k=0;k<p;++k)weights[k]=Weight(first+k,source.sites.size());});
      {Measure packing(&result.packing_seconds);Panels(scope,source,*traversal,group,first,p,reverse,options,result,horizontal,vertical);}
      if(step){NativeTensorLayout t;Phase(scope.communicator,[&]{t={{3-input_start,in,p,out},{0,1},{2,3},group->tile};});if(!temporary.group)temporary=scope.Allocate(source,group,t,result.statistics);else ++result.statistics.reused_buffers;Gemm(scope,environment,horizontal,temporary,false,false,result);}
      NativeTensorLayout w;Phase(scope.communicator,[&]{w={{p,in,3-output_start,out},{0,1},{2,3},group->tile};
        if(weighted.group){for(S at=0;at<weighted.tensor.matrix.storage_elements;++at)weighted.tensor.matrix.data[at]={};++result.statistics.reused_buffers;}
      });if(!weighted.group)weighted=scope.Allocate(source,group,w,result.statistics);
      {Measure packing(&result.packing_seconds);
        WeightedChannels(scope,horizontal,step?&temporary:nullptr,weighted,weights,identity,input_start,output_start,options,result);
      }
      Gemm(scope,vertical,weighted,output,true,first!=0,result);++result.panels;
    }
    horizontal={};vertical={};temporary={};weighted={};
    };
    if(owner_local){
      Phase(world,[&]{if(group->gemm)execute_panels();});
      // Logical work remains identical on spectators. Payload/timing counters
      // and panel execution records now describe only actual owner execution.
      if(!group->gemm){const S panels=physical/panel+S(physical%panel!=0);
        result.panels+=panels;result.gemm_calls+=panels*(step?2:1);
        result.source_panels_prepared+=panels;result.source_panel_channel_reuses+=2*panels;
        if(identity)result.canonical_identity_panels+=panels;
        result.statistics.redistribution_passes+=spectator_passes;result.statistics.reused_buffers+=spectator_reuses;
      }
    }else execute_panels();
    environment=std::move(output);environment_start=output_start;
    diagnostic.packing_seconds=result.packing_seconds-before_packing;diagnostic.gemm_seconds=result.statistics.gemm_details.library_seconds-before_stats.gemm_details.library_seconds;diagnostic.activation_seconds=result.activation_seconds-before_activation;diagnostic.route_seconds=result.statistics.redistribution_seconds-before_stats.redistribution_seconds;diagnostic.route_frames=result.statistics.redistribution_frames-before_stats.redistribution_frames;diagnostic.wire_sent_bytes=result.statistics.redistribution_wire_sent_bytes-before_stats.redistribution_wire_sent_bytes;diagnostic.wire_received_bytes=result.statistics.redistribution_wire_received_bytes-before_stats.redistribution_wire_received_bytes;
    diagnostic.route_mapping_seconds=result.statistics.redistribution_mapping_seconds-before_stats.redistribution_mapping_seconds;diagnostic.route_packing_seconds=result.statistics.redistribution_packing_seconds-before_stats.redistribution_packing_seconds;diagnostic.route_communication_seconds=result.statistics.redistribution_communication_seconds-before_stats.redistribution_communication_seconds;diagnostic.route_agreement_seconds=result.statistics.redistribution_agreement_seconds-before_stats.redistribution_agreement_seconds;diagnostic.route_agreement_calls=result.statistics.redistribution_agreement_calls-before_stats.redistribution_agreement_calls;diagnostic.owner_exchange_detail_available=result.statistics.owner_exchange_detail_available;diagnostic.route_counts_exchange_seconds=result.statistics.redistribution_counts_exchange_seconds-before_stats.redistribution_counts_exchange_seconds;diagnostic.route_payload_exchange_seconds=result.statistics.redistribution_payload_exchange_seconds-before_stats.redistribution_payload_exchange_seconds;diagnostic.route_counts_exchange_calls=result.statistics.redistribution_counts_exchange_calls-before_stats.redistribution_counts_exchange_calls;diagnostic.route_payload_exchange_calls=result.statistics.redistribution_payload_exchange_calls-before_stats.redistribution_payload_exchange_calls;result.blocks.push_back(diagnostic);
    const auto& after=result.statistics;
    // This completed record is rank-local and block-local, even for owners that
    // exclude rank0. The existing per-rank live sink persists it without MPI.
#define MOMENT_DELTA(field) block_stats.field=after.field-before_stats.field
    MOMENT_DELTA(redistribution_seconds);MOMENT_DELTA(redistribution_passes);MOMENT_DELTA(reused_buffers);MOMENT_DELTA(local_repacked_values);MOMENT_DELTA(remote_sent_values);MOMENT_DELTA(remote_received_values);MOMENT_DELTA(redistribution_mapping_seconds);MOMENT_DELTA(redistribution_packing_seconds);MOMENT_DELTA(redistribution_communication_seconds);MOMENT_DELTA(redistribution_setup_seconds);MOMENT_DELTA(redistribution_send_pack_seconds);MOMENT_DELTA(redistribution_receive_apply_seconds);MOMENT_DELTA(redistribution_agreement_seconds);MOMENT_DELTA(redistribution_agreement_calls);MOMENT_DELTA(redistribution_frames);MOMENT_DELTA(redistribution_counts_exchange_seconds);MOMENT_DELTA(redistribution_payload_exchange_seconds);MOMENT_DELTA(redistribution_counts_exchange_calls);MOMENT_DELTA(redistribution_payload_exchange_calls);MOMENT_DELTA(redistribution_wire_sent_bytes);MOMENT_DELTA(redistribution_wire_received_bytes);MOMENT_DELTA(redistribution_coordinate_decodes);
    MOMENT_DELTA(gemm_details.calls);MOMENT_DELTA(gemm_details.batches);MOMENT_DELTA(gemm_details.preparations);MOMENT_DELTA(gemm_details.protocol_collectives);MOMENT_DELTA(gemm_details.finite_collectives);MOMENT_DELTA(gemm_details.preparation_seconds);MOMENT_DELTA(gemm_details.protocol_seconds);MOMENT_DELTA(gemm_details.finite_seconds);MOMENT_DELTA(gemm_details.library_seconds);
#undef MOMENT_DELTA
    const auto& first_load=step?diagnostic.load.opening:diagnostic.load.closing;block_stats.gemm_details.first_m=first_load.mnk[0];block_stats.gemm_details.first_n=first_load.mnk[1];block_stats.gemm_details.first_k=first_load.mnk[2];block_stats.gemm_details.last_m=after.gemm_details.last_m;block_stats.gemm_details.last_n=after.gemm_details.last_n;block_stats.gemm_details.last_k=after.gemm_details.last_k;block_stats.route_detail_available=true;block_stats.tensor_path_statistics_available=true;block_stats.owner_exchange_detail_available=after.owner_exchange_detail_available;
  }
  std::array<double,4> total{};Phase(world,[&]{Require(environment_start==0&&environment.tensor.layout.extents==std::vector<S>{3,1,1},"moment final channel range invalid");Destination d(*environment.group,environment.tensor.layout);for(S c=1;c<3;++c){auto at=d(c);if(at.first==rt.rank()){auto z=environment.tensor.matrix.data[at.second];total[2*(c-1)]=z.real;total[2*(c-1)+1]=z.imag;}}});
  {Measure measured(&result.reduction_seconds);Reduce(world,MPI_IN_PLACE,total.data(),4,MPI_DOUBLE,MPI_SUM);}
  Phase(world,[&]{for(double x:total)Require(std::isfinite(x),"swap moments nonfinite final scalar");for(S c=0;c<2;++c)result.imaginary_relative_residual=std::max(result.imaginary_relative_residual,std::abs(total[2*c+1])/norm/std::pow(double(sites),double(c+1)));Require(result.imaginary_relative_residual<=options.imaginary_relative_tolerance,"swap moment imaginary residual excessive");result.mz=total[0]/norm/double(sites);result.mz2=total[2]/norm/double(sites)/double(sites);Require(std::isfinite(result.mz)&&std::isfinite(result.mz2),"swap normalized moments nonfinite");});
  result.gemm_seconds=result.statistics.gemm_details.library_seconds;result.statistics.gemm_calls=result.statistics.gemm_details.calls;result.statistics.gemm_seconds=result.gemm_seconds;result.statistics.tensor_path_statistics_available=true;
}
}
