#include "mps/swap/mpi_swap_mps_runtime.h"
#include "mps/native/native_owner_waves.h"
#include "mps/native/native_gate_layout_policy.h"
#include "mps/native/native_center_scale.h"
#include <cmath>
#include <cstring>
#include <set>
namespace sam::platform {
using namespace native_runtime;
namespace {
NativeTensorLayout Layout(S bits,S left,S right,S tile,bool row_physical=false){
  NativeTensorLayout l;l.extents={left};l.extents.insert(l.extents.end(),bits,2);l.extents.push_back(right);l.tile=tile;l.row_axes={0};
  for(S a=1;a<=bits;++a)(row_physical?l.row_axes:l.column_axes).push_back(a);
  l.column_axes.push_back(bits+1);NativeTensorMatrixShape(l);return l;
}
S Axis(const std::vector<S>& sites,S site){auto it=std::find(sites.begin(),sites.end(),site);Require(it!=sites.end(),"swap gate site missing");return sites.size()-S(it-sites.begin());}
U DoubleBits(double x){U bits=0;std::memcpy(&bits,&x,sizeof(bits));return bits;}
template<class Profile,class F>void CaptureSplit(Profile* profile,F capture)noexcept{
  if(!profile)return;
  const auto begin=benchmark::FactorStageClock();
  try{capture(*profile);}catch(...){profile->capture_failed=true;}
  profile->capture_ns+=benchmark::FactorStageClock()-begin;
}
void SplitDescriptor(benchmark::NativeSplitDescriptor& value,const Block& block){
  value.owners=&block.group->owners;value.grid=block.group->grid;
  value.shape=NativeTensorMatrixShape(block.tensor.layout);value.tile=block.tensor.layout.tile;
  value.layout_hash=LayoutHash(block.tensor.layout);value.participant=bool(block.group->gemm);
  if(block.group->gemm){const auto local=block.group->gemm->LocalLayout(block.tensor.matrix.global_shape,block.tensor.matrix.tile);
    value.local_rows=local.local_rows;value.local_columns=local.local_columns;
    value.leading_dimension=block.tensor.matrix.leading_dimension;value.storage_elements=block.tensor.matrix.storage_elements;}
  value.available=true;
}
struct SplitFinalCapture {
  benchmark::NativeSplitProfile* value;
  ~SplitFinalCapture()noexcept{CaptureSplit(value,[](auto& p){p.factor_end=benchmark::factor_stage_counters;});}
};
void ScaleCenter(Block& b,const std::vector<double>& spectrum,bool rows,long double logarithm){
  const auto loc=b.group->gemm->LocalLayout(b.tensor.matrix.global_shape,b.tensor.matrix.tile);auto& v=b.tensor.matrix;
  detail::ScaleNativeCenterLocal(v.data,v.storage_elements,loc.local_rows,loc.local_columns,
      v.leading_dimension,v.tile,b.group->grid,{loc.process_row,loc.process_column},spectrum,rows,logarithm);
}
}
MpiSwapMpsRuntime::MpiSwapMpsRuntime(MPI_Comm world,const std::shared_ptr<local::MemoryLedger>& ledger,SwapNativeExecutionOptions options,std::shared_ptr<NativeContainedGroupPolicy> policy,distributed::CollectiveTransport* transport)
 :MpiNativeTensorRuntime(ledger,options.limits,std::move(policy)),options_(std::move(options)),transport_(transport){
  Duplicate(world);Phase(world_,[&]{Require(options_.chi_max&&options_.workspace_limit_bytes&&options_.packed_frame_elements,"swap rank/workspace invalid");Require(std::isfinite(options_.truncation_tolerance)&&options_.truncation_tolerance>=0&&options_.truncation_tolerance<1,"swap tolerance invalid");Require(!policy_||transport_,"swap qualified policy needs transport");});
  U h=options_.chi_max;Word(h,DoubleBits(options_.truncation_tolerance));Word(h,options_.workspace_limit_bytes);Word(h,options_.packed_frame_elements);Agree(world_,h);
}
std::vector<S> MpiSwapMpsRuntime::Sites(const std::vector<S>& columns)const{std::vector<S> sites;for(S c:columns)for(S r=0;r<rows_;++r)sites.push_back(Add(Mul(c-1,rows_),r));return sites;}
std::shared_ptr<MpiSwapMpsRuntime::Group> MpiSwapMpsRuntime::Select(const char* kind,S index,const std::vector<Block>& inputs,const std::vector<std::vector<S>>& sites,const std::vector<NativeTensorLayout>& layouts){
  NativeResidentBlockPlacement p;Phase(world_,[&]{SwapNativePlacementRequest request;request.operation=kind;request.index=index;request.output_sites=sites;request.output_layouts=layouts;for(const auto& b:inputs){request.input_sites.push_back(b.sites);request.input_layouts.push_back(b.tensor.layout);}p=options_.placement?options_.placement(request):options_.default_placement;});return GetGroup(p,transport_,true);
}
std::pair<std::shared_ptr<MpiSwapMpsRuntime::Group>,NativeTensorLayout> MpiSwapMpsRuntime::PrepareStore(const Block& b,const char* kind,S index){
  NativeTensorLayout layout;Phase(world_,[&]{layout=b.tensor.layout;if(options_.next_layout){SwapNativePlacementRequest r;r.operation=kind;r.index=index;r.input_sites={b.sites};r.output_sites={b.sites};r.input_layouts={layout};r.output_layouts={layout};layout=options_.next_layout(r,0);Require(layout.extents==b.tensor.layout.extents,"swap NEXT changed tensor extents");NativeTensorMatrixShape(layout);}});
  const auto group=Select(kind,index,{b},{b.sites},{layout});layout.tile=group->tile;return {group,std::move(layout)};
}
MpiSwapMpsRuntime::Block MpiSwapMpsRuntime::Store(Block b,const char* kind,S index){
  const auto final=PrepareStore(b,kind,index);return Transfer(b,final.first,final.second);
}
void MpiSwapMpsRuntime::Publish(std::vector<Block> blocks,const std::vector<std::vector<S>>& input_columns,S center){
  std::vector<std::vector<S>> columns;Phase(world_,[&]{columns=input_columns;});
  U hash=UINT64_C(14695981039346656037);Phase(world_,[&]{Require(!blocks.empty()&&blocks.size()==columns.size()&&center<blocks.size(),"swap publication size invalid");Require(blocks.front().tensor.layout.extents.front()==1&&blocks.back().tensor.layout.extents.back()==1,"swap open boundary differs from one");std::set<S> all;
    Word(hash,center);for(S i=0;i<blocks.size();++i){auto& b=blocks[i];Require(b.sites==Sites(columns[i]),"swap column/site map differs");Require(b.tensor.layout.extents.size()==b.sites.size()+2,"swap tensor rank differs");if(i)Require(blocks[i-1].tensor.layout.extents.back()==b.tensor.layout.extents.front(),"swap adjacent bond mismatch");NativeTensorMatrixShape(b.tensor.layout);for(auto c:columns[i])Require(c>0&&c<=columns_count_&&all.insert(c).second,"swap columns repeated or invalid");for(auto site:b.sites)Word(hash,site);Word(hash,LayoutHash(b.tensor.layout));b.id=i;b.private_storage=false;}Require(all.size()==columns_count_,"swap columns incomplete");});Agree(world_,hash);blocks_=std::move(blocks);columns_=std::move(columns);center_=center;
}
void MpiSwapMpsRuntime::Initialize(S rows,S columns,const std::vector<S>& widths,double theta){
  std::vector<std::vector<S>> partition;Phase(world_,[&]{S c=0;for(S w:widths){Require(w&&w<=columns-c,"swap width invalid");partition.emplace_back();for(S j=0;j<w;++j)partition.back().push_back(++c);}Require(c==columns,"swap widths do not cover columns");});Initialize(rows,columns,partition,theta);
}
void MpiSwapMpsRuntime::Initialize(S rows,S columns,const std::vector<std::vector<S>>& partition,double theta){
  Phase(world_,[&]{Require(blocks_.empty(),"swap state already initialized");Require(rows&&columns&&std::isfinite(theta)&&!partition.empty(),"swap initialization invalid");Mul(rows,columns);std::set<S> all;for(const auto& cols:partition){Require(!cols.empty()&&Mul(cols.size(),rows)<=62,"swap physical block too wide");for(auto c:cols)Require(c>0&&c<=columns&&all.insert(c).second,"swap partition invalid");}Require(all.size()==columns,"swap partition incomplete");});
  U h=rows;Word(h,columns);Word(h,DoubleBits(theta));for(const auto& cols:partition){Word(h,cols.size());for(auto c:cols)Word(h,c);}Agree(world_,h);rows_=rows;columns_count_=columns;
  std::vector<Block> pending;Phase(world_,[&]{pending.reserve(partition.size());});
  for(S i=0;i<partition.size();++i){Block seed;NativeTensorLayout layout;Phase(world_,[&]{seed.id=i;seed.sites=Sites(partition[i]);layout=Layout(seed.sites.size(),1,1,std::max<S>(1,options_.default_placement.tile));});auto group=Select("initialize",i,{}, {seed.sites},{layout});layout.tile=group->tile;auto b=Allocate(seed,group,layout);
    Phase(world_,[&]{if(group->gemm){const auto loc=group->gemm->LocalLayout(b.tensor.matrix.global_shape,layout.tile);for(S at=0;at<loc.local_elements;++at){S bits=ReadNative(b,loc,at).index;double value=1;for(S bit=0;bit<seed.sites.size();++bit){value*=bits&1?std::sin(theta/2):std::cos(theta/2);bits>>=1;}Require(std::isfinite(value),"swap product state nonfinite");b.tensor.matrix.data[at/loc.local_rows*b.tensor.matrix.leading_dimension+at%loc.local_rows]={value,0};}}});pending.push_back(Store(std::move(b),"initialize_output",i));
  }Publish(std::move(pending),partition,0);statistics_={};
}
void MpiSwapMpsRuntime::MoveOne(bool right){
  const S i=center_,j=right?i+1:i-1;const auto& src=blocks_[i];const auto& neighbor=blocks_[j];
  NativeTensorLayout a_layout,b_layout,q_layout,out_layout;S rank=0;
  Phase(world_,[&]{a_layout=Layout(src.sites.size(),src.tensor.layout.extents.front(),src.tensor.layout.extents.back(),src.group->tile,right);b_layout=Layout(neighbor.sites.size(),neighbor.tensor.layout.extents.front(),neighbor.tensor.layout.extents.back(),src.group->tile,!right);const auto shape=NativeTensorMatrixShape(a_layout);rank=std::min(shape[0],shape[1]);q_layout=a_layout;q_layout.extents[right?q_layout.extents.size()-1:0]=rank;out_layout=b_layout;out_layout.extents[right?0:out_layout.extents.size()-1]=rank;});
  auto group=Select(right?"center_qr":"center_lq",i,{src,neighbor},{src.sites,neighbor.sites},{q_layout,out_layout});for(auto* l:{&a_layout,&b_layout,&q_layout,&out_layout})l->tile=group->tile;
  auto a=PrivateInput(src,group,a_layout);auto b=Transfer(neighbor,group,b_layout);Block q;Phase(world_,[&]{q=a;});auto output=Allocate(b,group,out_layout);NativeTensorStatistics stats;auto metadata=Operation(right?"center_qr":"center_lq",a,i,q_layout);benchmark::NativeOperationScope profile(metadata,&stats);
  Phase(world_,[&]{if(group->gemm){auto authority=group->policy?group->policy->Activate():nullptr;auto factors=FactorizeScalapackNativeOrthogonalConsuming(*group->gemm,a.tensor.matrix,right?NativeOrthogonalization::kQr:NativeOrthogonalization::kLq,options_.workspace_limit_bytes);q.tensor={factors.q,q_layout};const auto& left=right?factors.triangular:b.tensor.matrix;const auto& r=right?b.tensor.matrix:factors.triangular;group->gemm->MultiplyRegularPanels(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,{1,0},left,r,{0,0},output.tensor.matrix,NativeGemmPanelSequence{},&stats.gemm_details);++stats.gemm_calls;}});
  q.tensor.layout=q_layout;q=Store(std::move(q),"center_output",i);output=Store(std::move(output),"center_output",j);std::vector<Block> pending;Phase(world_,[&]{pending=blocks_;pending[i]=std::move(q);pending[j]=std::move(output);});Publish(std::move(pending),columns_,j);++statistics_.center_moves;
}
void MpiSwapMpsRuntime::MoveCenter(S target){
  Phase(world_,[&]{Require(target<blocks_.size(),"swap center target invalid");});Agree(world_,target);
  std::vector<Block> saved;Phase(world_,[&]{saved=blocks_;});const auto old=center_;const auto stats=statistics_;try{while(center_<target)MoveOne(true);while(center_>target)MoveOne(false);}catch(...){blocks_=std::move(saved);center_=old;statistics_=stats;throw;}
}
void MpiSwapMpsRuntime::Merge(S index){
  Phase(world_,[&]{Require(index<blocks_.size()&&index+1<blocks_.size(),"swap merge index invalid");});Agree(world_,index);
  const auto& l=blocks_[index];const auto& r=blocks_[index+1];Block seed,store_seed,a,b;NativeTensorLayout layout;std::vector<S> cols;
  std::shared_ptr<Group> group;std::pair<std::shared_ptr<Group>,NativeTensorLayout> final;
  std::optional<NativeMpsMergePreparation> prepared;NativeTensorStatistics stats;
  benchmark::NativeMergeProfile detail;auto* diagnostic=benchmark::factor_stage_observer.publish?&detail:nullptr;
  auto metadata=Operation("merge",l,operation_progress_.value_or(index),l.tensor.layout);
  benchmark::NativeOperationScope profile(metadata,&stats,true,nullptr,diagnostic);
  const auto interval=[&](S i){return diagnostic?&diagnostic->intervals[i]:nullptr;};
  CaptureSplit(diagnostic,[&](auto& p){SplitDescriptor(p.descriptors[0],l);SplitDescriptor(p.descriptors[1],r);});
  {benchmark::NativeSplitIntervalScope timing(interval(0));
    Phase(world_,[&]{seed.id=l.id;seed.sites=l.sites;seed.sites.insert(seed.sites.end(),r.sites.begin(),r.sites.end());Require(seed.sites.size()<=62,"swap merged physical width exceeds tensor limit");cols=columns_[index];cols.insert(cols.end(),columns_[index+1].begin(),columns_[index+1].end());layout=Layout(seed.sites.size(),l.tensor.layout.extents.front(),r.tensor.layout.extents.back(),l.group->tile);});
    Phase(world_,[&]{if(options_.next_layout){SwapNativePlacementRequest request;request.operation="merge_output";request.index=index;request.input_sites={l.sites,r.sites};request.output_sites={seed.sites};request.input_layouts={l.tensor.layout,r.tensor.layout};request.output_layouts={layout};const auto next=options_.next_layout(request,0);Require(next.extents==layout.extents,"swap merge NEXT changed tensor extents");NativeTensorMatrixShape(next);layout=next;}});
    group=Select("merge",index,{l,r},{seed.sites},{layout});
    Phase(world_,[&]{layout.tile=group->tile;auto ll=l.tensor.layout,rr=r.tensor.layout;ll.tile=rr.tile=group->tile;
      prepared=PrepareScalapackNativeMpsMerge(ll,rr,layout,NativeTensorMergeOutput::kKernel);
      seed.group=group;seed.tensor.layout=prepared->output();seed.private_storage=true;
      store_seed=seed;store_seed.tensor.layout=layout;
    });
    // Resolve Store with the same selected NEXT metadata as before, once.
    // Its final owner/grid/tile is independent of the natural GEMM descriptor.
    final=PrepareStore(store_seed,"merge_output",index);
    a=PrivateInput(l,group,prepared->left());
    CaptureSplit(diagnostic,[&](auto& p){SplitDescriptor(p.descriptors[2],a);p.routes[0]=benchmark::native_operation_last.statistics;});
    b=Transfer(r,group,prepared->right());
    CaptureSplit(diagnostic,[&](auto& p){SplitDescriptor(p.descriptors[3],b);p.routes[1]=benchmark::native_operation_last.statistics;});
    profile.metadata()=Operation("merge",a,operation_progress_.value_or(index),prepared->output());
  }
  {benchmark::NativeSplitIntervalScope timing(interval(1));
    Phase(world_,[&]{if(group->gemm){auto authority=group->policy?group->policy->Activate():nullptr;std::vector<double> ones;Phase(group->comm,[&]{ones.assign(l.tensor.layout.extents.back(),1);});seed.tensor=MergeScalapackNativeMpsConsuming(*group->gemm,std::move(a.tensor),ones,std::move(b.tensor),*prepared,group->comm,limits_.frame_elements,&stats,{limits_.admitted_route_workspace_bytes});}});
  }
  CaptureSplit(diagnostic,[&](auto& p){SplitDescriptor(p.descriptors[4],seed);});
  {benchmark::NativeSplitIntervalScope timing(interval(2));
    seed=Transfer(seed,final.first,final.second);
    CaptureSplit(diagnostic,[&](auto& p){SplitDescriptor(p.descriptors[5],seed);p.routes[2]=benchmark::native_operation_last.statistics;});
    std::vector<Block> pending;std::vector<std::vector<S>> columns;Phase(world_,[&]{pending=blocks_;columns=columns_;pending[index]=std::move(seed);pending.erase(pending.begin()+index+1);columns[index]=std::move(cols);columns.erase(columns.begin()+index+1);});Publish(std::move(pending),std::move(columns),center_>index?center_-1:center_);++statistics_.merges;
  }
}
void MpiSwapMpsRuntime::Permute(S index,const std::vector<S>& columns){
  std::vector<S> sites;Block relabeled;NativeTensorLayout next;U hash=index;Phase(world_,[&]{Require(index<blocks_.size(),"swap permutation index invalid");auto old=columns_[index],requested=columns;std::sort(old.begin(),old.end());std::sort(requested.begin(),requested.end());Require(old==requested,"swap permutation columns differ");sites=Sites(columns);for(auto c:columns)Word(hash,c);relabeled=blocks_[index];next=relabeled.tensor.layout;const auto oldsites=relabeled.sites;for(auto* axes:{&relabeled.tensor.layout.row_axes,&relabeled.tensor.layout.column_axes})for(auto& axis:*axes)if(axis&&axis<=sites.size())axis=Axis(sites,oldsites[oldsites.size()-axis]);relabeled.sites=sites;});Agree(world_,hash);
  NativeTensorStatistics stats;auto metadata=Operation("permute",relabeled,index,next);benchmark::NativeOperationScope profile(metadata,&stats);auto output=Store(std::move(relabeled),"permute_output",index);std::vector<Block> pending;std::vector<std::vector<S>> cols;Phase(world_,[&]{pending=blocks_;cols=columns_;pending[index]=std::move(output);cols[index]=columns;});Publish(std::move(pending),std::move(cols),center_);++statistics_.permutations;
}
void MpiSwapMpsRuntime::Split(S index,const std::vector<S>& left,const std::vector<S>& right,SwapCenterSide side){
  U hash=index;Phase(world_,[&]{Require(index<blocks_.size()&&!left.empty()&&!right.empty(),"swap split index/cut invalid");Require(side==SwapCenterSide::kLeft||side==SwapCenterSide::kRight,"swap center side invalid");auto cols=left;cols.insert(cols.end(),right.begin(),right.end());Require(cols==columns_[index],"swap split column order differs");for(auto c:cols)Word(hash,c);Word(hash,left.size());Word(hash,static_cast<S>(side));});Agree(world_,hash);
  std::vector<Block> saved;std::vector<std::vector<S>> saved_columns;Phase(world_,[&]{saved=blocks_;saved_columns=columns_;});const auto saved_center=center_;const auto saved_stats=statistics_;
  try{
    MoveCenter(index);const auto& source=blocks_[index];
    NativeTensorLayout layout;std::vector<S> ls,rs;std::shared_ptr<Group> group;
    NativeCoreSvdLayout core;NativeTensorStatistics stats;NativeMpsSplitResult result;Block input,a,b;
    benchmark::NativeSplitProfile detail;
    auto* diagnostic=benchmark::factor_stage_observer.publish?&detail:nullptr;
    auto metadata=Operation("split",source,operation_progress_.value_or(index),source.tensor.layout);
    benchmark::NativeOperationScope profile(metadata,&stats,true,diagnostic);
    SplitFinalCapture final_capture{diagnostic};
    const auto interval=[&](S i){return diagnostic?&diagnostic->intervals[i]:nullptr;};
    CaptureSplit(diagnostic,[&](auto& p){p.factor_begin=benchmark::factor_stage_counters;SplitDescriptor(p.descriptors[0],source);});
    {benchmark::NativeSplitIntervalScope timing(interval(0));
      Phase(world_,[&]{ls=Sites(left);rs=Sites(right);layout=PlanScalapackNativeMpsSplitLayout(source.tensor.layout,ls.size(),source.group->tile);});
      group=Select("split",index,{source},{ls,rs},{layout});layout.tile=group->tile;
      Phase(world_,[&]{SwapNativePlacementRequest request;request.operation="split";request.index=index;request.input_sites={source.sites};request.output_sites={ls,rs};request.input_layouts={layout};request.output_layouts={layout};core=options_.core_layout?options_.core_layout(request):options_.core;});
    }
    CaptureSplit(diagnostic,[&](auto& p){p.parent_owners=&group->owners;p.core_parent_ranks=&core.parent_ranks;
      p.core_ranks=core.ranks?core.ranks:group->owners.size();p.core_grid=core.ranks?core.grid:group->grid;p.core_tile=core.ranks?core.tile:group->tile;});
    {benchmark::NativeSplitIntervalScope timing(interval(1));input=PrivateInput(source,group,layout);}
    CaptureSplit(diagnostic,[&](auto& p){SplitDescriptor(p.descriptors[1],input);p.routes[0]=benchmark::native_operation_last.statistics;});
    profile.metadata()=Operation("split",input,operation_progress_.value_or(index),layout);
    {benchmark::NativeSplitIntervalScope timing(interval(2));
      Phase(world_,[&]{if(group->gemm){auto authority=group->policy?group->policy->Activate():nullptr;result=SplitScalapackNativeMpsConsuming(*group->gemm,input.tensor,ls.size(),nullptr,options_.chi_max,options_.truncation_tolerance,group->comm,limits_.frame_elements,&stats,options_.workspace_limit_bytes,&core,options_.wide_svd_route,{limits_.admitted_route_workspace_bytes});}});
    }
    std::array<U,2> ranks{result.full_rank,result.retained_rank};std::array<long double,3> evidence{result.log_kept_norm,result.log_native_applied_scale,result.discarded_weight};
    {benchmark::NativeSplitIntervalScope timing(interval(3));
      Mpi(MPI_Bcast(ranks.data(),2,MPI_UINT64_T,Int(group->owners.front()),world_));Mpi(MPI_Bcast(evidence.data(),3,MPI_LONG_DOUBLE,Int(group->owners.front()),world_));
      Phase(world_,[&]{auto layouts=PlanScalapackNativeMpsSplitFactorLayouts(layout,ls.size(),S(ranks[1]),group->tile);a.id=index;b.id=index+1;a.sites=ls;b.sites=rs;a.group=b.group=group;a.private_storage=b.private_storage=true;if(group->gemm){a.tensor=std::move(result.left);b.tensor=std::move(result.right);}else{a.tensor.layout=layouts[0];b.tensor.layout=layouts[1];}if(group->gemm)ScaleCenter(side==SwapCenterSide::kLeft?a:b,result.lambda,side==SwapCenterSide::kRight,evidence[0]+evidence[1]);});
    }
    CaptureSplit(diagnostic,[&](auto& p){SplitDescriptor(p.descriptors[2],a);SplitDescriptor(p.descriptors[4],b);
      profile.metadata().full_rank=S(ranks[0]);profile.metadata().retained_rank=S(ranks[1]);});
    {benchmark::NativeSplitIntervalScope timing(interval(4));a=Store(std::move(a),"split_output",index);}
    CaptureSplit(diagnostic,[&](auto& p){SplitDescriptor(p.descriptors[3],a);p.routes[1]=benchmark::native_operation_last.statistics;});
    {benchmark::NativeSplitIntervalScope timing(interval(5));b=Store(std::move(b),"split_output",index+1);}
    CaptureSplit(diagnostic,[&](auto& p){SplitDescriptor(p.descriptors[5],b);p.routes[2]=benchmark::native_operation_last.statistics;});
    {benchmark::NativeSplitIntervalScope timing(interval(6));
      std::vector<Block> pending;std::vector<std::vector<S>> cols;Phase(world_,[&]{pending=blocks_;cols=columns_;pending[index]=std::move(a);pending.insert(pending.begin()+index+1,std::move(b));cols[index]=left;cols.insert(cols.begin()+index+1,right);});Publish(std::move(pending),std::move(cols),index+(side==SwapCenterSide::kRight));++statistics_.splits;statistics_.last_full_rank=S(ranks[0]);statistics_.last_retained_rank=S(ranks[1]);statistics_.last_discarded_weight=static_cast<double>(evidence[2]);statistics_.discarded_weight_sum+=static_cast<double>(evidence[2]);statistics_.log_amplitude_scale+=evidence[0];
    }
  }catch(...){blocks_=std::move(saved);columns_=std::move(saved_columns);center_=saved_center;statistics_=saved_stats;throw;}
}
void MpiSwapMpsRuntime::Gates(const std::vector<std::pair<std::vector<S>,std::vector<sam::Complex>>>& gates,bool profile_rx){
  struct Work {S ordinal;std::vector<S> axes;benchmark::NativeOperationMetadata metadata;};
  struct Chain {S block;std::vector<Work> work;std::array<NativePackedGateContext,2> packed;NativeTensorLayout layout;
    bool all_diagonal=true;std::vector<NativeTensorPhysicalGateView> diagonal;};
  std::vector<Block> pending;std::vector<Chain> chains;std::vector<std::vector<S>> waves;
  S searches=0,hits=0,conversions=0,diagonal_chains=0,diagonal_gates=0;
  U hash=UINT64_C(14695981039346656037);
  std::optional<benchmark::NativeRxProfile> rx;
  std::optional<benchmark::NativeOperationScope> rx_scope;
  if(profile_rx&&benchmark::factor_stage_observer.publish){
    rx.emplace();benchmark::NativeOperationMetadata metadata;metadata.kind="rx";
    metadata.layer=operation_progress_.value_or(current_layer_+1);metadata.ordinal=operation_progress_.value_or(0);
    metadata.participants=size_;metadata.selection_reason="rank_local_rx_call";
    metadata.planned_peak_bytes=limits_.planned_peak_bytes;metadata.memory_context=ledger_.get();
    metadata.read_memory=[](const void* context,benchmark::NativeOperationMemory* memory){const auto& ledger=*static_cast<const local::MemoryLedger*>(context);
      memory->resident_bytes=ledger.resident_bytes();memory->workspace_bytes=ledger.workspace_bytes();memory->peak_total_bytes=ledger.peak_total_bytes();};
    rx_scope.emplace(metadata,&rx->gates,true,nullptr,nullptr,&*rx);
  }
  auto* diagnostic=rx?&*rx:nullptr;
  const auto interval=[&](S i){return diagnostic?&diagnostic->intervals[i]:nullptr;};
  {benchmark::NativeSplitIntervalScope timing(interval(0));
  Phase(world_,[&]{
    Require(!blocks_.empty(),"swap gates before initialize");pending=blocks_;Word(hash,gates.size());
    std::map<S,S> chain_for_block;
    for(S j=0;j<gates.size();++j){const auto& gate=gates[j];
      Require(gate.first.size()==1||gate.first.size()==2,"swap physical gate arity invalid");
      S owner=blocks_.size();for(S i=0;i<blocks_.size();++i)if(std::find(blocks_[i].sites.begin(),blocks_[i].sites.end(),gate.first[0])!=blocks_[i].sites.end())owner=i;
      Require(owner<blocks_.size(),"swap gate site invalid");const auto& block=blocks_[owner];Work work{j,{},Operation("gate",block,j,block.tensor.layout)};
      Word(hash,gate.first.size());for(auto site:gate.first){work.axes.push_back(Axis(block.sites,site));Word(hash,site);}
      Word(hash,gate.second.size());for(auto z:gate.second){Word(hash,DoubleBits(z.real()));Word(hash,DoubleBits(z.imag()));}
      const bool diagonal=NativeTensorPhysicalGateIsDiagonal(gate.second,gate.first.size());
      const auto inserted=chain_for_block.emplace(owner,chains.size());if(inserted.second)chains.push_back({owner,{},{},{},true,{}});
      auto& chain=chains[inserted.first->second];chain.all_diagonal=chain.all_diagonal&&diagonal;chain.work.push_back(std::move(work));
    }
    std::vector<std::vector<S>> owners;for(const auto& chain:chains)owners.push_back(blocks_[chain.block].group->owners);
    waves=PlanNativeOwnerWaves(owners);
    for(auto& chain:chains){const auto& block=blocks_[chain.block];const auto& source=block.tensor.layout;
    if(chain.all_diagonal){chain.layout=source;chain.diagonal.reserve(chain.work.size());
      for(const auto& work:chain.work)chain.diagonal.push_back({work.axes,gates[work.ordinal].second});
      ++diagonal_chains;diagonal_gates+=chain.work.size();continue;}
    std::vector<U> key;const auto append=[&](const auto& values){key.push_back(values.size());key.insert(key.end(),values.begin(),values.end());};
    append(source.extents);append(source.row_axes);append(source.column_axes);key.push_back(source.tile);append(block.group->grid);
    key.insert(key.end(),{options_.packed_frame_elements,limits_.frame_elements,block.group->threads,chain.work.size()});
    std::vector<std::vector<S>> axes;for(const auto& work:chain.work){append(work.axes);axes.push_back(work.axes);}
    const auto found=gate_layout_cache_.find(key);
    if(found!=gate_layout_cache_.end()){chain.layout=found->second.layout;++hits;continue;}
    // Account both conversions across this complete ordered chain. Gates
    // keep the same owner ranks/grid/threads and original publication layout.
    const auto shape=NativeTensorMatrixShape(source);const auto values=Mul(shape[0],shape[1]);
    const auto maximum=[&](S n,S p){const S base=n/source.tile/p*source.tile;return base+std::min(source.tile,n-base*p);};
    const auto max_local=Mul(maximum(shape[0],block.group->grid[0]),maximum(shape[1],block.group->grid[1]));
    NativeTensorGateWindowPlacement destination=[&](const NativeTensorLayout& candidate){return NativeTensorGateWindowDestination{block.group->grid,NativeTensorMatrixLayoutEquivalent(source,candidate)?0:Mul(values,2),max_local};};
    {const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeLayoutPlan);
      chain.layout=PlanScalapackNativeGateWindowLayout(source,axes,nullptr,nullptr,nullptr,block.group->grid,options_.packed_frame_elements,limits_.frame_elements,&destination,true).layout;}
    ++searches;
    // Count owned vector capacities, both key copies, and conservative map
    // node overhead. Oversized entries retain the bounded uncached decision.
    auto order_key=key;auto cached=chain.layout;
    const auto entry_bytes=Add(512,Mul(Add(Add(key.capacity(),order_key.capacity()),Add(cached.extents.capacity(),Add(cached.row_axes.capacity(),cached.column_axes.capacity()))),sizeof(U)));
    const auto order_bytes=Mul(kNativeGateLayoutCacheEntries,sizeof(std::vector<U>));
    if(entry_bytes>kNativeGateLayoutCacheBytes-order_bytes)continue;
    if(!gate_layout_cache_memory_){std::vector<std::vector<U>> order;order.reserve(kNativeGateLayoutCacheEntries);
      Require(order.capacity()==kNativeGateLayoutCacheEntries,"native gate cache FIFO exceeds metadata admission");
      try{auto memory=ledger_->ReserveResident(kNativeGateLayoutCacheBytes);gate_layout_order_=std::move(order);gate_layout_cache_memory_.emplace(std::move(memory));gate_layout_cache_bytes_=order_bytes;}
      catch(const local::ResourceLimit&){continue;}}
    while(gate_layout_cache_.size()>=kNativeGateLayoutCacheEntries||entry_bytes>kNativeGateLayoutCacheBytes-gate_layout_cache_bytes_){
      const auto oldest=gate_layout_cache_.find(gate_layout_order_.front());gate_layout_cache_bytes_-=oldest->second.bytes;
      gate_layout_cache_.erase(oldest);gate_layout_order_.erase(gate_layout_order_.begin());}
    gate_layout_cache_.emplace(std::move(key),GateLayoutEntry{std::move(cached),entry_bytes});gate_layout_order_.push_back(std::move(order_key));gate_layout_cache_bytes_+=entry_bytes;
    }
    // Metadata uses this existing preparation/failure boundary. Project the
    // selected descriptor before routing, without an additional WORLD round.
    for(auto& chain:chains)if(!NativeTensorMatrixLayoutEquivalent(blocks_[chain.block].tensor.layout,chain.layout)){
      auto projected=blocks_[chain.block];projected.tensor.layout=chain.layout;++conversions;
      for(auto& work:chain.work)work.metadata=Operation("gate",projected,work.ordinal,chain.layout);
    }
  });Agree(world_,hash);
  // GetGroup prepares on WORLD, including policy proof and the cache charge.
  // Prepare all compact groups before any independent owner enters its chain.
  for(auto& chain:chains)if(!chain.all_diagonal)for(S arity=1;arity<=2;++arity){
    if(std::none_of(chain.work.begin(),chain.work.end(),[&](const Work& w){return w.axes.size()==arity;}))continue;
    NativeResidentBlockPlacement placement;
    Phase(world_,[&]{const auto& source=*blocks_[chain.block].group;placement.owners=source.owners;placement.grid={1,source.owners.size()};placement.tile=S{1}<<arity;placement.threads=source.threads;placement.nodes=source.nodes;});
    const auto group=GetGroup(placement,transport_,true);
    Phase(world_,[&]{auto& context=chain.packed[arity-1];context.session=group->gemm?&*group->gemm:nullptr;context.frame_elements=options_.packed_frame_elements;context.threads=std::max<S>(1,group->threads);
      if(group->policy)context.activate=[group]{return std::shared_ptr<void>(group->policy->Activate());};});
  }
  CaptureSplit(diagnostic,[&](auto& p){p.chains=chains.size();p.layout_searches=searches;p.layout_cache_hits=hits;p.layout_conversions=conversions;});
  }
  // WORLD prepares routes before independent owner chains begin. There is
  // one input and one final route per changed chain, never per gate.
  {benchmark::NativeSplitIntervalScope timing(interval(1));
  for(auto& chain:chains)if(!NativeTensorMatrixLayoutEquivalent(blocks_[chain.block].tensor.layout,chain.layout)){
    pending[chain.block]=Transfer(blocks_[chain.block],blocks_[chain.block].group,chain.layout);
    CaptureSplit(diagnostic,[&](auto& p){p.Add(p.route_samples[0],1);p.Accumulate(p.routes[0],benchmark::native_operation_last.statistics);});
  }
  }
  {benchmark::NativeSplitIntervalScope timing(interval(2));
  for(const auto& wave:waves){
    // One WORLD failure boundary per owner wave. Within each block, gate
    // order is preserved and all error/authority agreement uses its owner.
    Phase(world_,[&]{for(auto index:wave){const auto& chain=chains[index];auto& block=pending[chain.block];if(!block.group->gemm)continue;
      CaptureSplit(diagnostic,[&](auto& p){p.Add(p.local_chains,1);});
      std::unique_ptr<NativeContainedGroupActivation> authority;
      Phase(block.group->comm,[&]{if(block.group->policy)authority=block.group->policy->Activate();});
      if(chain.all_diagonal){NativeTensorStatistics stats;auto metadata=chain.work.front().metadata;
        metadata.selection_reason="exact_diagonal_chain";
        benchmark::NativeOperationScope profile(metadata,&stats);
        Phase(block.group->comm,[&]{block.tensor=ApplyScalapackNativeTensorDiagonalChain(*block.group->gemm,block.tensor,chain.diagonal,
            block.tensor.layout,block.group->comm,limits_.frame_elements,&stats,{std::max<S>(1,block.group->threads),16384});});
        continue;}
      for(const auto& work:chain.work){NativeTensorStatistics stats;benchmark::NativeOperationScope profile(work.metadata,&stats);
        CaptureSplit(diagnostic,[&](auto& p){p.Add(p.local_gate_attempts,1);});
        Phase(block.group->comm,[&]{block.tensor=ApplyScalapackNativeTensorGate(*block.group->gemm,block.tensor,work.axes,gates[work.ordinal].second,block.tensor.layout,block.group->comm,limits_.frame_elements,&stats,&chain.packed[work.axes.size()-1]);});
        CaptureSplit(diagnostic,[&](auto& p){p.Add(p.completed_gate_samples,1);p.Add(p.route_instrumented_gate_samples,stats.route_detail_available?1:0);
          p.Add(p.tensor_path_gate_samples,stats.tensor_path_statistics_available?1:0);p.Accumulate(p.gates,stats);});
      }
    }});
  }
  }
  {benchmark::NativeSplitIntervalScope timing(interval(3));
  for(const auto& chain:chains)if(!NativeTensorMatrixLayoutEquivalent(blocks_[chain.block].tensor.layout,chain.layout)){
    pending[chain.block]=Transfer(pending[chain.block],blocks_[chain.block].group,blocks_[chain.block].tensor.layout);
    CaptureSplit(diagnostic,[&](auto& p){p.Add(p.route_samples[1],1);p.Accumulate(p.routes[1],benchmark::native_operation_last.statistics);});
  }
  }
  {benchmark::NativeSplitIntervalScope timing(interval(4));
  Publish(std::move(pending),columns_,center_);statistics_.gates+=gates.size();
  statistics_.gate_layout_searches+=searches;statistics_.gate_layout_cache_hits+=hits;statistics_.gate_layout_conversions+=conversions;
  statistics_.diagonal_chains+=diagonal_chains;statistics_.diagonal_gates+=diagonal_gates;
  }
}
void MpiSwapMpsRuntime::ApplyRX(double angle){
  std::vector<std::pair<std::vector<S>,std::vector<sam::Complex>>> gates;bool profile_rx=false;Phase(world_,[&]{Require(std::isfinite(angle),"swap RX angle nonfinite");const double c=std::cos(angle/2),s=std::sin(angle/2);profile_rx=s!=0;for(const auto& b:blocks_)for(auto site:b.sites)gates.push_back({{site},{{c,0},{0,-s},{0,-s},{c,0}}});});Gates(gates,profile_rx);
}
void MpiSwapMpsRuntime::ApplyZZ(const std::vector<std::pair<S,S>>& edges,double angle){
  std::vector<std::pair<std::vector<S>,std::vector<sam::Complex>>> gates;Phase(world_,[&]{Require(std::isfinite(angle),"swap ZZ angle nonfinite");const sam::Complex same=std::exp(sam::Complex(0,-angle)),different=std::conj(same);for(const auto& e:edges){Require(e.first!=e.second,"swap ZZ repeated site");std::vector<sam::Complex> matrix(16);matrix[0]=matrix[15]=same;matrix[5]=matrix[10]=different;gates.push_back({{e.first,e.second},std::move(matrix)});}});Gates(gates);
}
}
