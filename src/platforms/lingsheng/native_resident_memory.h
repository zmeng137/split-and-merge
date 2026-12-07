#ifndef SAM_LINGSHENG_NATIVE_RESIDENT_MEMORY_H_
#define SAM_LINGSHENG_NATIVE_RESIDENT_MEMORY_H_
#include "platforms/lingsheng/resource_plan.h"
#include "core/checked_arithmetic.h"
#include "core/local_errors.h"
#include "mps/native/native_gate_layout_policy.h"
#include "mps/native/native_mps_layout_bounds.h"
#include "parallel/scalapack_svd_route.h"
#include "profiling/profile_memory.h"
#include <algorithm>
#include <set>
#include <map>
#include <tuple>
#include <unordered_map>

namespace sam::lingsheng::detail {
using NativeCount = std::uint64_t;
// Immutable geometry only: no phases, leases, allocation policy or numerical
// state enter these caches. The scope owns all entries for one planning call.
#define SAM_NATIVE_GEOMETRY_CACHE 1
struct NativeGeometryHash {
  template<class... Values> std::size_t operator()(const std::tuple<Values...>& key) const noexcept {
    std::size_t hash=0;
    std::apply([&](auto... values){
      ((hash^=std::hash<decltype(values)>{}(values)+std::size_t{0x9e3779b9}+(hash<<6)+(hash>>2)),...);
    },key);
    return hash;
  }
};
struct NativeGeometryCache {
  using GateKey=std::tuple<NativeCount,NativeCount,unsigned,unsigned,NativeCount,
      NativeCount,NativeCount,NativeCount,bool>;
  using BlockKey=std::tuple<NativeCount,NativeCount,NativeCount,NativeCount,
      NativeCount,NativeCount,bool>;
  using MergeKey=std::tuple<NativeCount,NativeCount,NativeCount,NativeCount,NativeCount,NativeCount>;
  using SmallCoreKey=std::tuple<NativeCount,NativeCount,NativeCount,NativeCount,
      NativeCount,NativeCount,NativeCount,NativeCount,NativeCount>;
  std::unordered_map<GateKey,platform::NativeGateShape,NativeGeometryHash> gates;
  // Rank is the vector index, not an omitted dependency. Zero is an unfilled
  // slot; every admitted native block allocation has a positive byte floor.
  std::unordered_map<BlockKey,std::vector<NativeCount>,NativeGeometryHash> blocks;
  std::unordered_map<BlockKey,std::vector<NativeCount>,NativeGeometryHash> selected_storage;
  std::unordered_map<MergeKey,NativeCount,NativeGeometryHash> merges;
  std::unordered_map<SmallCoreKey,std::pair<NativeCount,NativeCount>,NativeGeometryHash> small_cores;
  const ResourcePlanRequest* request=nullptr;
  std::map<NativeCount,const MatrixTask*> tasks;
  std::map<NativeCount,const ResidentTaskBinding*> bindings;
  std::map<NativeCount,std::vector<MatrixShape>> stored_shapes;
  using PhaseOwners=std::unordered_map<NativeCount,std::vector<const NativeLifetimeTensor*>>;
  std::unordered_map<const NativeLifetimePhase*,PhaseOwners> phase_tensors;
  void Index(const ResourcePlanRequest& value,bool refresh=false) {
    if(request==&value&&!refresh)return;
    request=&value;tasks.clear();bindings.clear();stored_shapes.clear();phase_tensors.clear();
    for(const auto& stage:value.stages)for(const auto& task:stage.tasks)tasks[task.id]=&task;
    for(const auto& binding:value.resident.task_bindings)bindings.emplace(binding.task_id,&binding);
    for(const auto& phase:value.native_resident_memory.phases) {
      std::map<NativeCount,std::set<NativeCount>> leases;
      auto& owners=phase_tensors[&phase];
      for(const auto& tensor:phase.tensors) {
        if(leases[tensor.owner_id].insert(tensor.lease_id).second)owners[tensor.owner_id].push_back(&tensor);
        if(!tensor.canonical&&tensor.tensor.id)for(const auto& shape:tensor.stored_shapes) {
        auto& shapes=stored_shapes[tensor.tensor.id];
        if(std::none_of(shapes.begin(),shapes.end(),[&](const auto& s){
          return std::tie(s.m,s.n,s.k)==std::tie(shape.m,shape.n,shape.k);}))shapes.push_back(shape);
        }
      }
    }
  }
};
inline thread_local NativeGeometryCache* native_geometry_cache=nullptr;
struct NativeGeometryCacheScope {
  NativeGeometryCache* previous;
  explicit NativeGeometryCacheScope(NativeGeometryCache& cache):previous(native_geometry_cache) {
    native_geometry_cache=&cache;
  }
  ~NativeGeometryCacheScope(){native_geometry_cache=previous;}
  NativeGeometryCacheScope(const NativeGeometryCacheScope&)=delete;
  NativeGeometryCacheScope& operator=(const NativeGeometryCacheScope&)=delete;
};
// Views are indexed by the actual immutable phase and owner, preserving first
// occurrence and alias multiplicity rules. No phase result is memoized.
template<class Visitor> inline void ForEachNativePhaseTensor(const NativeLifetimePhase& phase,
    NativeCount owner,Visitor visit) {
  if(native_geometry_cache) {
    const auto found=native_geometry_cache->phase_tensors.find(&phase);
    if(found!=native_geometry_cache->phase_tensors.end()) {
      const auto owned=found->second.find(owner);
      if(owned!=found->second.end())for(const auto* tensor:owned->second)visit(*tensor);
      return;
    }
  }
  std::set<NativeCount> seen;
  for(const auto& tensor:phase.tensors)if(tensor.owner_id==owner&&seen.insert(tensor.lease_id).second)visit(tensor);
}
inline platform::NativeGateShape NativeGateShape(NativeCount left,NativeCount right,
    unsigned bits,unsigned active,NativeCount tile,NativeCount rows,NativeCount cols,
    NativeCount column_limit,bool storage_only) {
  const NativeGeometryCache::GateKey key{left,right,bits,active,tile,rows,cols,column_limit,storage_only};
  if(native_geometry_cache) {
    const auto found=native_geometry_cache->gates.find(key);
    if(found!=native_geometry_cache->gates.end())return found->second;
  }
  auto value=platform::PlanNativeBinaryGateShape(left,right,bits,active,tile,{rows,cols},column_limit,storage_only);
  if(native_geometry_cache)native_geometry_cache->gates.emplace(key,value);
  return value;
}
inline NativeCount NativeMul(std::initializer_list<NativeCount> x) {
  return resource::CheckedMultiplyU64(x);
}
inline NativeCount NativeAdd(std::initializer_list<NativeCount> x) {
  return resource::CheckedAddU64(x);
}
inline NativeCount NativeAxis(NativeCount n,NativeCount t,NativeCount p,NativeCount slot) {
  if(!n||!t||!p||slot>=p) throw local::LocalInputError("invalid native memory axis");
  const auto blocks=n/t;
  return NativeAdd({NativeMul({blocks/p,t}),slot<blocks%p?t:0,
                    slot==blocks%p?n%t:0});
}
// Exact local padded allocation, with the factorization's one-element floor.
inline NativeCount NativeMatrix(NativeCount m,NativeCount n,NativeCount tile,
    NativeCount rows,NativeCount cols,NativeCount rank) {
  if(!m||!n||m>2147483647||n>2147483647||rank>=NativeMul({rows,cols}))
    throw local::LocalInputError("native frozen matrix exceeds LP64");
  return NativeMul({16,std::max<NativeCount>(1,NativeMul({
      std::max<NativeCount>(1,NativeAxis(m,tile,rows,rank/cols)),
      NativeAxis(n,tile,cols,rank%cols)}))});
}
inline NativeCount NativeBlock(const MpsBlockBound& b,NativeCount tile,
    NativeCount rows,NativeCount cols,NativeCount rank,bool storage_only_legacy=false) {
  const NativeGeometryCache::BlockKey key{b.left,b.right,b.physical,tile,rows,cols,storage_only_legacy};
  if(native_geometry_cache) {
    const auto found=native_geometry_cache->blocks.find(key);
    if(found!=native_geometry_cache->blocks.end()) {
      if(rank>=found->second.size())throw local::LocalInputError("native frozen matrix exceeds LP64");
      if(found->second[rank])return found->second[rank];
    }
  }
  if(!b.physical||(b.physical&(b.physical-1)))
    throw local::LocalInputError("native frozen physical extent is not binary");
  NativeCount result=0;
  const auto include=[&](NativeCount m,NativeCount n){
    if(m<=2147483647&&n<=2147483647)
      result=std::max(result,NativeMatrix(m,n,tile,rows,cols,rank));
  };
  // Reachable stored tensors are child/merge factors, or the frozen gate
  // layout selected by the same policy as runtime. Do not reserve arbitrary
  // row/column interpretations that the runtime never requests.
  if(storage_only_legacy) {
    include(NativeMul({b.left,b.physical}),b.right);
    include(b.left,NativeMul({b.physical,b.right}));
  } else {
    platform::ForEachNativeMpsMatrixBound(b.left,b.physical,b.right,include);
  }
  unsigned bits=0;for(auto n=b.physical;n>1;n/=2)++bits;
  for(unsigned active=1;active<=std::min(2U,bits);++active){
    const auto shape=NativeGateShape(b.left,b.right,bits,active,tile,rows,cols,2147483647,storage_only_legacy);
    include(shape.rows,shape.columns);
    if(!storage_only_legacy) {
      // Any partition legal at the upper bonds remains legal at smaller
      // bonds. Its maximum local allocation cannot increase. Therefore the
      // selected smaller-bond shape is bounded by upper minimum + 1/64 on
      // every rank, even if its best shape moves data to different ranks.
      const auto minimum=NativeGateShape(b.left,b.right,bits,active,tile,rows,cols,2147483647,true).maximum_local_elements;
      result=std::max(result,NativeMul({16,NativeAdd({minimum,minimum/64})}));
    }
  }
  // Full solver factors and temporary direct-merge factor layouts are
  // additional operator objects; they do not persist as formal tensors.
  if(!result)throw local::ResourceLimit("no LP64 native frozen block layout");
  if(native_geometry_cache) {
    auto& ranks=native_geometry_cache->blocks.try_emplace(key,NativeMul({rows,cols}),0).first->second;
    ranks[rank]=result;
  }
  return result;
}
// Direct merge may repartition either compact factor's physical axes and both
// bonds. Axis order does not affect NUMROC; enumerate just the binary count and
// four bond assignments. Saturating at LP64 covers smaller reachable bonds.
inline NativeCount NativeMergeFactorBytes(const MpsBlockBound& b,NativeCount tile,
    NativeCount rows,NativeCount cols) {
  const NativeGeometryCache::MergeKey key{b.left,b.right,b.physical,tile,rows,cols};
  if(native_geometry_cache) {
    const auto found=native_geometry_cache->merges.find(key);
    if(found!=native_geometry_cache->merges.end())return found->second;
  }
  if(!b.left||!b.right||!b.physical||(b.physical&(b.physical-1)))
    throw local::LocalInputError("invalid native merge factor bound");
  NativeCount result=0;
  for(NativeCount physical_rows=1;;physical_rows*=2) {
    const auto physical_cols=b.physical/physical_rows;
    if(physical_rows<=2147483647&&physical_cols<=2147483647)for(unsigned mask=0;mask<4;++mask) {
      const auto axis=[&](NativeCount physical,bool row) {
        const auto cap=NativeCount{2147483647}/physical;NativeCount bonds=1;
        for(unsigned index=0;index<2;++index)if(bool(mask&(1U<<index))==row) {
          const auto extent=index?b.right:b.left;
          bonds=bonds>cap/extent?cap:NativeMul({bonds,extent});
        }
        return NativeMul({physical,bonds});
      };
      // Rank zero has the largest local size in each process-grid dimension.
      result=std::max(result,NativeMatrix(axis(physical_rows,true),axis(physical_cols,false),tile,rows,cols,0));
    }
    if(physical_rows==b.physical)break;
  }
  if(!result)throw local::ResourceLimit("native merge factor has no legal LP64 layout");
  if(native_geometry_cache)native_geometry_cache->merges.emplace(key,result);
  return result;
}
// Opt-in finite tile domain. Every object is maximized separately before
// simultaneous leases are summed; a uniform-tile phase maximum is unsafe
// when retained inputs and NEXT outputs use different admitted tiles.
inline NativeCount NativeTileMatrix(NativeCount m,NativeCount n,NativeCount tile,
    NativeCount rows,NativeCount cols,NativeCount rank,
    const std::vector<NativeCount>* allowed=nullptr) {
  auto bytes=NativeMatrix(m,n,tile,rows,cols,rank);
  if(allowed)for(auto candidate:*allowed)
    bytes=std::max(bytes,NativeMatrix(m,n,candidate,rows,cols,rank));
  return bytes;
}
inline NativeCount NativeTileBlock(const MpsBlockBound& b,NativeCount tile,
    NativeCount rows,NativeCount cols,NativeCount rank,
    const std::vector<NativeCount>* allowed=nullptr) {
  auto bytes=NativeBlock(b,tile,rows,cols,rank);
  if(allowed)for(auto candidate:*allowed)
    bytes=std::max(bytes,NativeBlock(b,candidate,rows,cols,rank));
  return bytes;
}
inline NativeCount NativeTileMergeFactor(const MpsBlockBound& b,NativeCount tile,
    NativeCount rows,NativeCount cols,const std::vector<NativeCount>* allowed=nullptr) {
  auto bytes=NativeMergeFactorBytes(b,tile,rows,cols);
  if(allowed)for(auto candidate:*allowed)
    bytes=std::max(bytes,NativeMergeFactorBytes(b,candidate,rows,cols));
  return bytes;
}
struct NativeMemoryEnvelope {
  NativeCount block_union=0,full_factor_union=0,largest_matrix=0,spectra=0;
  void Block(const MpsBlockBound& b,NativeCount tile,NativeCount rows,NativeCount cols,NativeCount rank) {
    const auto bytes=NativeBlock(b,tile,rows,cols,rank,true);
    const auto peers=NativeMul({rows,cols});
    const auto chunk=b.physical/peers+(b.physical%peers!=0);
    const auto begin=NativeMul({rank,chunk});
    const auto canonical=begin<b.physical?
        NativeMul({16,b.left,b.right,std::min(chunk,b.physical-begin)}):0;
    block_union=NativeAdd({block_union,std::max(bytes,canonical)});
    largest_matrix=std::max(largest_matrix,bytes);
    spectra=NativeAdd({spectra,NativeMul({16,b.right})});
  }
  void Operation(const MatrixTask& task,NativeCount tile,NativeCount rows,NativeCount cols,NativeCount rank) {
    for(const auto& s:MatrixTaskShapes(task)) {
      const auto k=task.operation==MatrixOperation::kSvd?std::min(s.m,s.n):s.k;
      const auto a=NativeMatrix(s.m,s.n,tile,rows,cols,rank);
      const auto u=NativeMatrix(s.m,k,tile,rows,cols,rank);
      const auto v=NativeMatrix(k,s.n,tile,rows,cols,rank);
      largest_matrix=std::max({largest_matrix,a,u,v,
          NativeMatrix(s.n,s.m,tile,rows,cols,rank),
          NativeMatrix(k,s.m,tile,rows,cols,rank),
          NativeMatrix(s.n,k,tile,rows,cols,rank)});
      if(task.operation==MatrixOperation::kSvd) {
        largest_matrix=std::max(largest_matrix,NativeMatrix(k,k,tile,rows,cols,rank));
        // Full economy factors keep their allocations after chi truncation.
        full_factor_union=NativeAdd({full_factor_union,u,v});
        spectra=NativeAdd({spectra,NativeMul({32,k})});
      }
    }
  }
  NativeCount Peak(const ResourcePlanRequest& request,NativeCount world_peers,
      NativeCount tile,NativeCount rows,NativeCount cols,NativeCount rank) const {
    const auto frame=request.native_resident_memory.frame_elements;
    if(!world_peers||NativeMul({24,frame,world_peers})>2147483647)
      throw local::ResourceLimit("native world frame exceeds LP64 displacement range");
    const auto route=NativeMul({24,frame,NativeAdd({world_peers,1})});
    auto count=NativeAdd({request.old_blocks.size(),request.candidate_blocks.size(),request.stages.size(),1});
    for(const auto& stage:request.stages)for(const auto& task:stage.tasks)
      count=NativeAdd({count,1,task.subsequent_shapes.size()});
    // Includes per-peer route/layout arrays, cached group metadata and the
    // bounded formal manifest (4096 pieces); external library guard is separate.
    const auto metadata=NativeAdd({NativeMul({4096,4096}),NativeMul({count,4096}),
        NativeMul({world_peers,NativeAdd({256,NativeMul({count,64})})})});
    const auto panel=NativeMatrix(NativeMul({4,tile}),NativeMul({4,tile}),tile,rows,cols,rank);
    const auto profile=request.budget.performance_profile_enabled
        ? benchmark::ProfileMemoryEnvelope(world_peers,
            request.budget.performance_profile_interval_capacity
                ? request.budget.performance_profile_interval_capacity
                : benchmark::kMaxExclusiveIntervalCapacity).UpperBoundBytes() : 0;
    // Two complete generation unions, plus six live active matrices. This
    // covers clone/reorder, QR/LQ Q+core, full SVD and Q back-transform;
    // retained source fragments and all candidate outputs are in the unions.
    return NativeAdd({NativeMul({2,NativeAdd({block_union,full_factor_union})}),
        NativeMul({6,largest_matrix}),spectra,panel,route,metadata,4096,
        request.budget.workspace_guard_bytes,profile});
  }
};

// Bounds of every route reachable when the actual paired axes shrink. A
// smaller matrix can change QR/LQ/direct route, so evaluating only the largest
// shape's selected route would under-admit its direct factor storage.
struct NativeSvdRouteBound { NativeCount m=0,n=0;bool orthogonal=false; };
inline std::vector<NativeSvdRouteBound> NativeSvdRouteBounds(const MatrixShape& s,
    const TensorStepBounds* step) {
  NativeCount mu=1,nu=1;
  if(step&&step->outputs.size()==2) {
    mu=step->outputs[0].physical;nu=step->outputs[1].physical;
  }
  if(!mu||!nu)throw local::LocalInputError("zero native SVD physical axis");
  std::vector<NativeSvdRouteBound> result;
  const auto upper_m=s.m/mu*mu,upper_n=s.n/nu*nu;
  auto m=upper_m,n=upper_n;
  // Tighten only an impossible direct axis. Every feasible direct pair remains
  // below this envelope, including nearly square WIDE inputs. The resulting
  // pair maximizes both dimensions and hence direct factors and core area.
  while(m&&n) {
    const auto route=platform::SelectScalapackSvdRoute(m,n);
    if(route==platform::ScalapackSvdRoute::kDirect){result.push_back({m,n,false});break;}
    if(route==platform::ScalapackSvdRoute::kTallQr)
      m=platform::SvdDirectLongAxisBound(n)/mu*mu;
    else n=platform::SvdDirectLongAxisBound(m)/nu*nu;
  }
  m=std::min(upper_m,platform::SvdOrthogonalShortAxisBound(upper_n))/mu*mu;
  if(m&&upper_n)result.push_back({m,upper_n,true});
  n=std::min(upper_n,platform::SvdOrthogonalShortAxisBound(upper_m))/nu*nu;
  if(n&&upper_m)result.push_back({upper_m,n,true});
  if(result.empty())throw local::LocalInputError("native SVD has no reachable route");
  return result;
}
inline std::vector<MatrixShape> NativeSvdCoreBounds(const MatrixTask& task,const TaskTensorBounds& memory) {
  std::vector<MatrixShape> result;
  const auto shapes=MatrixTaskShapes(task);
  for(std::size_t i=0;i<shapes.size();++i) {
    for(const auto& route:NativeSvdRouteBounds(shapes[i],i<memory.steps.size()?&memory.steps[i]:nullptr)) {
      const auto k=std::min(route.m,route.n);
      result.push_back({route.orthogonal?k:route.m,route.orthogonal?k:route.n,0});
    }
  }
  return result;
}

inline NativeCount NativeCanonical(const MpsBlockBound& b,NativeCount peers,NativeCount rank) {
  const auto chunk=b.physical/peers+(b.physical%peers!=0);
  const auto begin=NativeMul({rank,chunk});
  return begin<b.physical?NativeMul({16,b.left,b.right,std::min(chunk,b.physical-begin)}):0;
}
inline NativeCount NativeStoredTensorBytes(const NativeLifetimeTensor& value,NativeCount tile,
    NativeCount rows,NativeCount cols,NativeCount rank,
    const std::vector<NativeCount>* allowed=nullptr) {
  auto bytes=NativeTileBlock(value.tensor,tile,rows,cols,rank,allowed);
  for(const auto& shape:value.stored_shapes)
    bytes=std::max(bytes,NativeTileMatrix(shape.m,shape.n,tile,rows,cols,rank,allowed));
  return bytes;
}

#define SAM_SELECTED_STORAGE_BOUND 1
// Owner-or-row-v1, uniformly safe over independently shrinking axes. If row
// occupancy exceeds owner occupancy, ceil(m/t)<rows, hence m<=(rows-1)*t.
// Equal occupancy chooses row only for a strictly smaller global local peak.
// NEXT affinity may instead keep the owner grid at full occupancy; original
// below is always retained, so the same envelope also covers that policy.
// Keep the old per-rank Cartesian bound as a second independently safe cap.
// This applies to published storage, never arbitrary merge/solver factors.
inline NativeCount NativeSelectedStorageMatrix(NativeCount m,NativeCount n,
    NativeCount tile,NativeCount rows,NativeCount cols,NativeCount rank) {
  const auto peers=NativeMul({rows,cols});
  const auto original=NativeMatrix(m,n,tile,rows,cols,rank);
  if(rows==1)return original;
  const auto clipped=rows-1>m/tile?m:std::min(m,NativeMul({rows-1,tile}));
  const auto uniform=std::max(NativeMatrix(m,n,tile,rows,cols,0),
      NativeMatrix(clipped,n,tile,1,peers,0));
  return std::min(std::max(original,NativeMatrix(m,n,tile,1,peers,rank)),uniform);
}
inline NativeCount NativeSelectedStorageBlock(const MpsBlockBound& b,NativeCount tile,
    NativeCount rows,NativeCount cols,NativeCount rank) {
  const NativeGeometryCache::BlockKey key{b.left,b.right,b.physical,tile,rows,cols,false};
  if(native_geometry_cache) {
    const auto found=native_geometry_cache->selected_storage.find(key);
    if(found!=native_geometry_cache->selected_storage.end()) {
      if(rank>=found->second.size())throw local::LocalInputError("invalid selected storage rank");
      if(found->second[rank])return found->second[rank];
    }
  }
  NativeCount bytes=0;
  platform::ForEachNativeMpsMatrixBound(b.left,b.physical,b.right,[&](auto m,auto n){
    bytes=std::max(bytes,NativeSelectedStorageMatrix(m,n,tile,rows,cols,rank));
  });
  if(!bytes)throw local::ResourceLimit("no LP64 selected storage layout");
  if(native_geometry_cache) {
    auto& ranks=native_geometry_cache->selected_storage.try_emplace(key,NativeMul({rows,cols}),0).first->second;
    ranks.at(rank)=bytes;
  }
  return bytes;
}
inline NativeCount NativeSelectedStoredTensorBytes(const NativeLifetimeTensor& value,
    NativeCount tile,NativeCount rows,NativeCount cols,NativeCount rank,
    const std::vector<NativeCount>* allowed=nullptr) {
  if(value.stored_tile) {
    if(value.stored_shapes.empty())throw local::LocalInputError("frozen storage has no matrix shape");
    NativeCount bytes=0;
    for(const auto& shape:value.stored_shapes)bytes=std::max(bytes,
        NativeSelectedStorageMatrix(shape.m,shape.n,value.stored_tile,rows,cols,rank));
    return bytes;
  }
  const auto bound=[&](NativeCount t){
    auto bytes=NativeSelectedStorageBlock(value.tensor,t,rows,cols,rank);
    for(const auto& shape:value.stored_shapes)
      bytes=std::max(bytes,NativeSelectedStorageMatrix(shape.m,shape.n,t,rows,cols,rank));
    return bytes;
  };
  auto bytes=bound(tile);
  if(allowed)for(auto candidate:*allowed)bytes=std::max(bytes,bound(candidate));
  return bytes;
}

inline NativeCount NativePhaseTensorBytes(const NativeLifetimePhase& phase,NativeCount owner,
    NativeCount tile,NativeCount rows,NativeCount cols,NativeCount rank,
    const std::vector<MpsSlicePlacement>* slices=nullptr,
    const std::vector<NativeCount>* allowed=nullptr,bool selected_storage=false) {
  NativeCount bytes=0;
  ForEachNativePhaseTensor(phase,owner,[&](const auto& value) {
    auto allocation=value.canonical?NativeCanonical(value.tensor,NativeMul({rows,cols}),rank):
        selected_storage?NativeSelectedStoredTensorBytes(value,tile,rows,cols,rank,allowed):
        NativeStoredTensorBytes(value,tile,rows,cols,rank,allowed);
    if(value.canonical&&slices) {
      NativeCount imported=0;
      for(const auto& slice:*slices)if(!slice.candidate&&slice.block_id==value.tensor.id&&slice.rank==rank)
        imported=NativeAdd({imported,NativeMul({16,value.tensor.left,slice.physical_count,value.tensor.right})});
      // Resume/bootstrap use frozen source slices; final export uses equal
      // physical slabs. They are exclusive placements of this canonical lease.
      allocation=std::max(allocation,imported);
    }
    bytes=NativeAdd({bytes,allocation});
  });
  return bytes;
}

// Additional live operator objects, exclusive of the named phase tensors and
// library workspace. Sequential steps and algorithm routes use a maximum.
struct NativeOperationPeak {
  NativeCount tensors=0,workspace=0;
  NativeCount Total() const {return NativeAdd({tensors,workspace});}
  void Include(NativeCount live,NativeCount work) {
    if(NativeAdd({live,work})>Total()){tensors=live;workspace=work;}
  }
};
// The existing provider reduces a core smaller than its frozen communicator
// onto an actual-size near-square subgroup. The frozen child input remains
// alive until that nested solve returns. Bound every reachable actual extent,
// on its actual prefix members, including the retained-factor return overlap.
inline NativeOperationPeak NativeSmallCoreBytes(NativeCount m,NativeCount n,
    NativeCount keep,const NativeCoreSvdPlan& core,NativeCount rank,
    NativeCount workspace) {
  // The subgroup loop uses the rank count and local rank, not world-rank
  // identities, thread roles or owner leases. Every geometric input is keyed.
  const NativeGeometryCache::SmallCoreKey key{m,n,keep,core.ranks.size(),
      core.tile,core.process_rows,core.process_cols,rank,workspace};
  if(native_geometry_cache) {
    const auto found=native_geometry_cache->small_cores.find(key);
    if(found!=native_geometry_cache->small_cores.end())return {found->second.first,found->second.second};
  }
  NativeOperationPeak peak;const auto limit=std::min(std::max(m,n),NativeCount(core.ranks.size()-1));
  for(NativeCount count=1;count<=limit;++count){
    NativeCount rows=1;for(NativeCount candidate=1;candidate<=count/candidate;++candidate)if(count%candidate==0)rows=candidate;
    const auto cols=count/rows,mm=std::min(m,count),nn=std::min(n,count),k=std::min(mm,nn),retained=std::min(keep,k);
    const auto outer=[&](NativeCount a,NativeCount b){return NativeMatrix(a,b,core.tile,core.process_rows,core.process_cols,rank);};
    const auto inner=[&](NativeCount a,NativeCount b){return rank<count?NativeMatrix(a,b,1,rows,cols,rank):NativeCount{0};};
    const auto a=outer(mm,nn),ia=inner(mm,nn),u=inner(mm,k),v=inner(k,nn),cu=inner(mm,retained),cv=inner(retained,nn),spectrum=NativeMul({8,k});
    peak.Include(NativeAdd({a,ia}),0);
    peak.Include(NativeAdd({a,ia,u,v,spectrum}),rank<count?workspace:0);
    if(retained<k)peak.Include(NativeAdd({a,ia,spectrum,
        std::max(NativeAdd({u,v,cu}),NativeAdd({cu,v,cv}))}),0);
    const auto pu=outer(mm,retained),pv=outer(retained,nn);
    peak.Include(NativeAdd({a,spectrum,std::max(NativeAdd({cu,cv,pu}),NativeAdd({cv,pu,pv}))}),0);
  }
  if(native_geometry_cache)native_geometry_cache->small_cores.emplace(key,std::make_pair(peak.tensors,peak.workspace));
  return peak;
}
inline NativeOperationPeak NativeOperationBytes(const ResourcePlanRequest& request,const MatrixTask& task,
    const TaskTensorBounds& memory,const PlannedTask& placement,NativeCount rank,
    const std::vector<NativeCount>* allowed=nullptr,NativeCount split_publication=0,NativeCount merge_publication=0) {
  const auto tile=std::min<NativeCount>(64,request.budget.max_tile);
  const auto rows=placement.process_rows,cols=placement.process_cols;
  const auto mat=[&](NativeCount m,NativeCount n){return NativeTileMatrix(m,n,tile,rows,cols,rank,allowed);};
  const auto block=[&](const MpsBlockBound& b){return NativeTileBlock(b,tile,rows,cols,rank,allowed);};
  NativeOperationPeak result;
  const auto workspace=NativeAdd({request.budget.workspace_guard_bytes,task.workspace_guard_bytes});
  const auto shapes=MatrixTaskShapes(task);
  for(std::size_t step=0;step<shapes.size();++step) {
    const auto& s=shapes[step];
    NativeCount earlier=0,previous_input=0;
    if(step<memory.steps.size()) {
      const auto& previous=memory.steps[step].earlier;
      // The final previous entry of a later split is the current right
      // fragment. It is the private input/Q lease accounted below, not a
      // second resident object.
      const auto count=previous.size()-(task.operation==MatrixOperation::kSvd&&step&&!previous.empty()?1:0);
      if(task.operation==MatrixOperation::kSvd&&step&&!previous.empty())
        previous_input=block(previous.back());
      for(std::size_t i=0;i<count;++i)earlier=NativeAdd({earlier,block(previous[i])});
    }
    if(task.operation==MatrixOperation::kGemm) {
      if(request.resident.operation_pool&&memory.inputs.size()==2&&memory.final_fragments.size()==1) {
        const auto inputs=NativeAdd({NativeTileMergeFactor(memory.inputs[0],tile,rows,cols,allowed),
            NativeTileMergeFactor(memory.inputs[1],tile,rows,cols,allowed)});
        const auto natural=std::max(mat(s.m,s.n),mat(s.n,s.m));
        // A cost-admitted direct contraction can emit the selected NEXT axes
        // on its numerical grid; natural fallback keeps its current GEMM C.
        // Either result routes once to the actual publication descriptor.
        const auto& output=memory.final_fragments.front();NativeCount direct_output=0;bool frozen=false;
        const auto include=[&](const auto& shape){frozen=true;direct_output=std::max(direct_output,mat(shape.m,shape.n));};
        if(native_geometry_cache&&native_geometry_cache->request==&request) {
          const auto found=native_geometry_cache->stored_shapes.find(output.id);
          if(found!=native_geometry_cache->stored_shapes.end())for(const auto& shape:found->second)include(shape);
        } else for(const auto& phase:request.native_resident_memory.phases)for(const auto& value:phase.tensors)
          if(!value.canonical&&value.tensor.id==output.id)for(const auto& shape:value.stored_shapes)include(shape);
        if(!frozen)direct_output=block(output);
        // Prepared factors coexist with kernel C, then are released before
        // C and the final publication coexist. A rank empty in the old skinny
        // compute NEXT still owns its natural C during this final route.
        // Publication-only ranks retain the phase lease already charged below.
        const auto complete=std::max({NativeAdd({inputs,natural}),NativeAdd({inputs,direct_output}),
            NativeAdd({natural,merge_publication}),NativeAdd({direct_output,merge_publication}),merge_publication});
        result.Include(NativeAdd({earlier,complete-merge_publication}),workspace);
        continue;
      }
      // Private left, transferred right, GEMM output, and requested NEXT
      // destination coexist. Source fragments are phase leases, not copies.
      auto output=std::max(mat(s.m,s.n),mat(s.n,s.m));
      if(step<memory.steps.size()) {
        NativeCount next_outputs=0;
        for(const auto& tensor:memory.steps[step].outputs) {
          auto bytes=block(tensor);
          // NEXT may place values on ranks empty in the natural GEMM C.
          // Charge its stored layout here, even if no gate phase ever runs.
          if(tensor.id&&native_geometry_cache&&native_geometry_cache->request==&request) {
            const auto found=native_geometry_cache->stored_shapes.find(tensor.id);
            if(found!=native_geometry_cache->stored_shapes.end())for(const auto& shape:found->second)
              bytes=std::max(bytes,mat(shape.m,shape.n));
          } else if(tensor.id)for(const auto& phase:request.native_resident_memory.phases)
            for(const auto& value:phase.tensors)if(!value.canonical&&value.tensor.id==tensor.id)
              for(const auto& shape:value.stored_shapes)bytes=std::max(bytes,mat(shape.m,shape.n));
          next_outputs=NativeAdd({next_outputs,bytes});
        }
        output=std::max(output,next_outputs);
      }
      auto live=NativeAdd({mat(s.m,s.k),mat(s.k,s.n),output,output});
      if(step+1<memory.inputs.size()) {
        const auto& left=step&&step<memory.steps.size()&&!memory.steps[step].earlier.empty()?
            memory.steps[step].earlier.back():memory.inputs.front();
        const auto& right=memory.inputs[step+1];
        // Direct NEXT keeps the caller's inputs while both factor reshapes
        // and the final output coexist. The fallback has output + NEXT.
        live=std::max(live,NativeAdd({mat(s.m,s.k),mat(s.k,s.n),
            NativeTileMergeFactor(left,tile,rows,cols,allowed),NativeTileMergeFactor(right,tile,rows,cols,allowed),output}));
      }

      result.Include(NativeAdd({earlier,live}),workspace);
      continue;
    }
    const auto& core=placement.core_svd;
    if(core.ranks.empty())throw local::LocalInputError("native SVD has no frozen core placement");
    const auto found=std::lower_bound(core.ranks.begin(),core.ranks.end(),placement.ranks.at(rank));
    const bool member=found!=core.ranks.end()&&*found==placement.ranks.at(rank);
    const auto child_rank=static_cast<NativeCount>(found-core.ranks.begin());
    const auto cm=[&](NativeCount m,NativeCount n){return member?
        NativeMatrix(m,n,core.tile,core.process_rows,core.process_cols,child_rank):NativeCount{0};};
    const bool shared=core.ranks==placement.ranks&&core.process_rows==rows&&
        core.process_cols==cols&&core.tile==tile&&(!allowed||std::all_of(allowed->begin(),allowed->end(),[&](auto candidate){return candidate==tile;}));
    const auto evaluate=[&](NativeCount m,NativeCount n,bool orthogonal,bool adjoint=false) {
      // The optional wrapper retains caller A while QR consumes a separate B.
      // B uses the transposed grid and transposed rank map: ownership stays
      // local, including uneven/empty shards. Account its padded descriptor.
      const auto caller_a=adjoint?mat(m,n):NativeCount{0};
      if(adjoint)std::swap(m,n);
      const auto factor_rows=adjoint?cols:rows,factor_cols=adjoint?rows:cols;
      const auto factor_rank=adjoint?NativeAdd({NativeMul({rank%cols,rows}),rank/cols}):rank;
      const auto factor_mat=[&](NativeCount mm,NativeCount nn){
        return NativeTileMatrix(mm,nn,tile,factor_rows,factor_cols,factor_rank,allowed);};
      // Two bounded rank maps plus session/wrapper metadata. MPI/BLACS opaque
      // state remains covered by the existing platform safety guard.
      const auto mirror_metadata=adjoint?NativeAdd({4096,NativeMul({16,placement.ranks.size()})}):0;
      const bool factor_shared=shared&&!adjoint;
      const auto k=std::min(m,n),keep=std::min(k,request.retained_chi_max?request.retained_chi_max:k);
      const auto q=factor_mat(m,n),parent_core=orthogonal?factor_mat(k,k):q;
      if(split_publication) {
        // Split() retains its caller-owned private A after the inner helper
        // clears its alias. The full spectrum lease also survives both Stores.
        // NativeGemmMatrixView's destructor suppresses implicit move: the
        // result.left/right handles retain both natural factors across Stores
        // and Publish, even after std::move into the output Blocks.
        // Possible NEXT destinations are separate phase leases, charged once.
        const auto live=NativeAdd({q,mat(m,keep),mat(keep,n),NativeMul({8,k})});
        return NativeOperationPeak{live,0};
      }
      // QR distributes TAU over columns; LQ distributes it over rows. These
      // reflectors survive the core solver, compact routes and apply Q.
      // mat above validates the grid/rank before the coordinate divisions.
      const auto reflector=[&](NativeCount candidate){return NativeMul({16,NativeAdd({candidate,m<n?
          NativeAxis(m,candidate,factor_rows,factor_rank/factor_cols):NativeAxis(n,candidate,factor_cols,factor_rank%factor_cols)})});};
      auto tau=orthogonal?reflector(tile):0;
      if(orthogonal&&allowed)for(auto candidate:*allowed)tau=std::max(tau,reflector(candidate));
      const auto child_a=orthogonal?cm(k,k):cm(m,n);
      const auto child_u=orthogonal?cm(k,k):cm(m,k);
      const auto child_v=orthogonal?cm(k,k):cm(k,n);
      const auto compact_u=orthogonal?cm(k,keep):cm(m,keep);
      const auto compact_v=orthogonal?cm(keep,k):cm(keep,n);
      const auto full=NativeAdd({child_u,child_v});
      // Q shares the private input lease. Parent input remains live while a
      // subset direct solver consumes its own copy. Workspaces are added once
      // by the phase evaluator; factor compaction begins after they release.
      const auto import=NativeAdd({q,orthogonal?parent_core:0,factor_shared?0:child_a});
      const auto svd=NativeAdd({q,orthogonal&&factor_shared?parent_core:0,
          factor_shared?0:child_a,full,NativeMul({8,k})});
      const auto compact=keep==k?svd:NativeAdd({q,orthogonal&&factor_shared?parent_core:0,factor_shared?0:child_a,
          std::max(NativeAdd({child_u,child_v,compact_u}),
                   NativeAdd({compact_u,child_v,compact_v})),NativeMul({8,k})});
      const auto pu=orthogonal?factor_mat(k,keep):factor_mat(m,keep);
      const auto pv=orthogonal?factor_mat(keep,k):factor_mat(keep,n);
      const auto returned=factor_shared?NativeAdd({q,pu,pv,NativeMul({8,k})}):NativeAdd({q,
          std::max(NativeAdd({compact_u,compact_v,pu}),NativeAdd({compact_v,pu,pv})),NativeMul({8,k})});
      const auto back=NativeAdd({q,pu,pv,orthogonal?std::max(factor_mat(m,keep),factor_mat(keep,n)):0,NativeMul({8,k})});
      // After tolerance selects fewer than chi vectors, one final factor can
      // be compacted again while the other retained factor remains alive.
      const auto final_u=factor_mat(m,keep),final_v=factor_mat(keep,n);
      const auto decision=NativeAdd({q,final_u,final_v,std::max(final_u,final_v),NativeMul({32,k}),16});
      NativeOperationPeak value;
      const auto include=[&](NativeCount tensors,NativeCount scratch){value.Include(NativeAdd({caller_a,tensors,mirror_metadata}),scratch);};
      // Routing has its own bounded phase allocation. Factor/apply Q WORK
      // shares its cap with TAU, while core SVD WORK overlaps retained TAU.
      // Core WORK is released before compaction; TAU is released after apply Q.
      // The source formal lease is already in the phase. For later cuts the
      // previous right fragment can overlap its new split view only until the
      // caller replaces it, before entering QR/LQ or SVD.
      value.Include(NativeAdd({adjoint?caller_a:q,previous_input}),0);
      // Keep the existing conservative guard although mirrored transpose
      // needs no provider scratch and no matrix communication buffer.
      if(adjoint)include(q,workspace);
      include(import,tau);
      if(orthogonal)include(NativeAdd({q,parent_core,NativeMul({32,k})}),workspace);
      include(svd,NativeAdd({member?workspace:0,tau}));
      if(request.svd_factor_policy=="rectangular-area-v1"&&member&&core.ranks.size()>1){
        const auto nested=NativeSmallCoreBytes(orthogonal?k:m,orthogonal?k:n,keep,core,child_rank,workspace);
        // Direct shared input aliases the frozen child input; QR/LQ Q and a
        // separately routed parent input remain independent live allocations.
        include(NativeAdd({orthogonal||!factor_shared?q:0,nested.tensors}),NativeAdd({nested.workspace,tau}));
      }
      include(compact,tau);
      include(returned,tau);
      include(back,orthogonal?workspace:0);
      if(adjoint){
        // B, TAU and apply-Q WORK are released before restoring either factor.
        // final_u/final_v are Ub/Vhb; restore the small U first, then large Vh.
        const auto u=mat(n,keep),v=mat(keep,m),spectrum=NativeMul({8,k});
        include(NativeAdd({final_u,final_v,u,spectrum}),workspace);
        include(NativeAdd({final_u,u,v,spectrum}),workspace);
        include(NativeAdd({u,v,std::max(u,v),NativeMul({32,k}),16}),0);
      }else value.Include(decision,0);
      return value;
    };
    NativeOperationPeak peak;
    const auto* split=step<memory.steps.size()?&memory.steps[step]:nullptr;
    for(const auto& route:NativeSvdRouteBounds(s,split)){
      const auto value=evaluate(route.m,route.n,route.orthogonal);peak.Include(value.tensors,value.workspace);
      if(!split_publication&&request.svd_wide_route=="adjoint-qr-v1"&&route.orthogonal&&route.m<route.n){
        // Shrinking axes may reach >=8:1 even when the maximal pair does not.
        const auto unit=split&&split->outputs.size()==2?split->outputs[0].physical:NativeCount{1};
        const auto short_axis=std::min(route.m,route.n/platform::kWideAdjointQrMinimumAspect)/unit*unit;
        if(short_axis){const auto candidate=evaluate(short_axis,route.n,true,true);peak.Include(candidate.tensors,candidate.workspace);}
      }
    }
    result.Include(NativeAdd({earlier,peak.tensors}),peak.workspace);
  }
  return result;
}

inline NativeCount NativePackedGateBytes(NativeCount frame,NativeCount peers,NativeCount rank) {
  if(!frame||!peers||peers>2147483647||rank>=peers)
    throw local::LocalInputError("invalid native packed gate frame or owner group");
  NativeCount peak=0;
  for(const NativeCount dimension:{2,4}) {
    const auto column_limit=(NativeCount{2147483647}/peers/dimension)*dimension;
    if(!column_limit)throw local::ResourceLimit("native packed gate padding exceeds LP64");
    const auto columns=std::min(column_limit,std::max(dimension,NativeMul({frame/NativeMul({dimension,dimension}),dimension})));
    const auto global_columns=NativeMul({peers,columns});
    const auto packed=NativeMatrix(dimension,global_columns,dimension,1,peers,rank);
    const auto gate=NativeMatrix(dimension,dimension,dimension,1,peers,rank);
    peak=std::max(peak,NativeAdd({packed,packed,gate}));
  }
  return peak;
}
inline NativeOperationPeak NativeExchangedGateBytes(NativeCount frame,
    NativeCount maximum_values,NativeCount rows,NativeCount cols,NativeCount rank) {
  const auto peers=NativeMul({rows,cols});
  if(!frame||!maximum_values||!rows||!cols||peers>2147483647||rank>=peers)
    throw local::LocalInputError("invalid native exchanged gate frame or owner group");
  NativeOperationPeak result;
  for(const NativeCount d:{2,4}) {
    const auto columns=std::min(std::max<NativeCount>(1,maximum_values/d),
        std::max<NativeCount>(1,std::min(frame/d,NativeCount{2147483647}/24/d)));
    const auto values=NativeMul({columns,d});
    const auto panel=NativeMatrix(d,columns,d,rows,cols,rank);
    const auto gate=NativeMatrix(d,d,d,rows,cols,rank);
    // Three 24-byte route Entry vectors, two 8-byte parallel offset vectors,
    // and five per-peer int arrays coexist with the two numerical panels.
    // Each Entry goes to one destination; no peers multiplier for payload.
    result.tensors=std::max(result.tensors,NativeAdd({panel,panel,gate}));
    result.workspace=std::max(result.workspace,NativeAdd({NativeMul({values,88}),NativeMul({peers,20})}));
  }
  return result;
}
inline NativeOperationPeak NativePartnerGateBytes(NativeCount frame,NativeCount maximum_values,
    NativeCount peers,NativeCount rank) {
  if(!frame||!maximum_values||!peers||peers>2147483647||rank>=peers)
    throw local::LocalInputError("invalid native partner gate frame or owner group");
  NativeOperationPeak result;
  for(const NativeCount d:{2,4}) {
    const auto limit=(std::min(NativeCount{2147483647}/peers,
        NativeCount{2147483647}/24/d)/d)*d;
    if(!limit)throw local::ResourceLimit("native partner gate padding exceeds LP64");
    // The maximum local orbit count cannot exceed the global value count.
    // Round it up as runtime does; small tensors therefore do not reserve
    // an unused full frame. This bound requires no equal-shard assumption.
    const auto orbit_columns=NativeMul({maximum_values/d+(maximum_values%d!=0),d});
    const auto columns=std::min({limit,orbit_columns,std::max(d,NativeMul({frame/NativeMul({d,d}),d}))});
    const auto values=NativeMul({columns,d});
    result.Include(NativeAdd({NativeMul({values,32}),NativeMul({d,d,16})}),
        NativeAdd({NativeMul({values,88}),NativeMul({peers,20})}));
  }
  return result;
}
inline NativeRankMemoryPeak EvaluateNativeLifetime(const ResourcePlanRequest& request,
    NativeCount owner,const std::map<NativeCount,PlannedTask>& tasks,NativeCount world_peers,
    NativeCount rows,NativeCount cols,NativeCount rank,
    const std::vector<MpsSlicePlacement>* slices=nullptr,
    const std::vector<NativeCount>* allowed=nullptr,
    std::vector<NativeRankMemoryPeak>* phases=nullptr,
    NativeRankMemoryPeak* common=nullptr) {
  NativeGeometryCache local_cache;
  NativeGeometryCacheScope cache_scope(native_geometry_cache?*native_geometry_cache:local_cache);
  native_geometry_cache->Index(request);
  const auto tile=std::min<NativeCount>(64,request.budget.max_tile);
  const auto frame=request.native_resident_memory.frame_elements;
  // NEXT affinity restricts selection but keeps the conservative envelope over both grids.
  const bool selected_storage=request.native_resident_memory.storage_grid_policy=="owner-or-row-v1"||request.native_resident_memory.storage_grid_policy=="owner-or-row-next-v1";
  if(!world_peers||NativeMul({32,frame,world_peers})>2147483647)
    throw local::ResourceLimit("native world frame exceeds LP64 displacement range");
  // Covers the wider core-SVD row/column/value frame as well as ordinary
  // tensor frames. Different groups' buffers live on disjoint owner ranks.
  const auto tensor_route=NativeAdd({NativeMul({24,frame,NativeAdd({world_peers,1})}),
      NativeMul({32,frame}),NativeMul({28,world_peers})});
  const auto core_route=NativeAdd({NativeMul({32,std::min<NativeCount>(4096,request.budget.workspace_guard_bytes/NativeMul({32,NativeAdd({world_peers,1})})),NativeAdd({world_peers,1})}),NativeMul({20,world_peers})});
  const auto route=std::max(tensor_route,core_route);
  NativeCount count=NativeAdd({request.old_blocks.size(),request.candidate_blocks.size(),request.stages.size(),1});
  for(const auto& stage:request.stages)for(const auto& task:stage.tasks)
    count=NativeAdd({count,1,task.subsequent_shapes.size()});
  // A communication-only cache entry is a union of two resident owner sets.
  // Unordered resident pairs (including self-pairs) bound evolution entries.
  // Moment fallback may additionally retain the WORLD union, shared by all
  // resident/WORLD pairs; an owner already covering WORLD needs no extra key.
  const NativeCount owner_sets=request.resident.owner_ids.size();
  const auto owner_pairs=NativeMul({owner_sets,NativeAdd({owner_sets,1})})/2;
  const NativeCount moment_world=request.native_resident_memory.world_ranks&&world_peers>NativeMul({rows,cols})?1:0;
  const auto route_cache=NativeAdd({NativeMul({NativeAdd({owner_pairs,moment_world}),
      NativeAdd({256,NativeMul({world_peers,12})})}),NativeMul({world_peers,24})});
  // Gate decisions remain cached after their gate phase completes. The same
  // capped runtime cache is charged on every phase/rank, including spectators.
  const NativeCount gate_cache=std::any_of(request.native_resident_memory.phases.begin(),request.native_resident_memory.phases.end(),
      [](const auto& phase){return !phase.gate_owner_ids.empty();})?platform::kNativeGateLayoutCacheBytes:0;
  const auto metadata=NativeAdd({NativeMul({4096,4096}),NativeMul({count,4096}),
      NativeMul({world_peers,NativeAdd({256,NativeMul({count,64})})}),4096,route_cache,gate_cache});
  const auto profile=request.budget.performance_profile_enabled
      ? benchmark::ProfileMemoryEnvelope(world_peers,
          request.budget.performance_profile_interval_capacity
              ? request.budget.performance_profile_interval_capacity
              : benchmark::kMaxExclusiveIntervalCapacity).UpperBoundBytes() : 0;
  const auto overhead=NativeAdd({request.budget.runtime_guard_bytes,
      request.budget.communication_guard_bytes,profile});
  NativeRankMemoryPeak peak;
  for(const auto& phase:request.native_resident_memory.phases) {
    if(slices) {
      NativeCount pieces=0;
      ForEachNativePhaseTensor(phase,owner,[&](const auto& tensor) {if(tensor.canonical) {
        const auto imported=static_cast<NativeCount>(std::count_if(slices->begin(),slices->end(),
            [&](const auto& slice){return !slice.candidate&&slice.block_id==tensor.tensor.id;}));
        pieces=NativeAdd({pieces,std::max(imported,std::min(tensor.tensor.physical,NativeMul({rows,cols})))});
      }});
      if(pieces>4096/request.resident.owner_ids.size())
        throw local::ResourceLimit("native phase canonical manifest piece budget exceeded");
    }
    NativeRankMemoryPeak value;value.rank=rank;value.phase_id=phase.id;
    value.formal_tensor_bytes=NativePhaseTensorBytes(phase,owner,tile,rows,cols,rank,slices,allowed,selected_storage);
    value.route_bytes=route;value.metadata_bytes=metadata;
    // World import/export and owner kernels are exclusive, each with its
    // configured, unreduced workspace cap.
    value.workspace_bytes=request.resident.operation_pool?0:request.budget.workspace_guard_bytes;
    if(common) {*common=value;common->formal_tensor_bytes=0;common->phase_id=0;
      common->peak_bytes=NativeAdd({overhead,route,metadata,value.workspace_bytes});}
    if(request.resident.operation_pool&&phase.label=="swap-synchronous-moments-retained-state")value.workspace_bytes=request.native_resident_memory.moment_workspace_bytes;
    if(request.resident.operation_reuse&&!selected_storage) {
      // NEXT may independently publish every lease on the owner or row grid.
      // Maximize each lease before summing, including mixed generations.
      ForEachNativePhaseTensor(phase,owner,[&](const auto& tensor) {if(!tensor.canonical) {
        const auto original=NativeStoredTensorBytes(tensor,tile,rows,cols,rank,allowed);
        const auto row=NativeStoredTensorBytes(tensor,tile,1,NativeMul({rows,cols}),rank,allowed);
        if(row>original)value.formal_tensor_bytes=NativeAdd({value.formal_tensor_bytes,row-original});
      }});
    }
    if(request.resident.operation_pool&&phase.label=="swap-initialize") {
      // Initialize creates one natural product tensor before Store applies
      // frozen NEXT. Earlier products are formal phase leases; only the
      // current natural tensor can overlap its NEXT allocation.
      NativeCount natural=0;
      ForEachNativePhaseTensor(phase,owner,[&](const auto& tensor){
        natural=std::max(natural,NativeMatrix(1,tensor.tensor.physical,
            tensor.stored_tile?tensor.stored_tile:tile,1,NativeMul({rows,cols}),rank));
      });
      value.operation_bytes=NativeAdd({value.operation_bytes,natural});
    }
    for(auto id:phase.task_ids) {
      const auto found=tasks.find(id);if(found==tasks.end())continue;
      const auto binding=native_geometry_cache->bindings.find(id);
      const auto input=native_geometry_cache->tasks.find(id);
      if(input==native_geometry_cache->tasks.end()||binding==native_geometry_cache->bindings.end())
        throw local::LocalInputError("native phase references missing task");
      NativeCount merge_publication=0;
      const auto& bound=binding->second->memory;
      if(request.resident.operation_pool&&input->second->operation==MatrixOperation::kGemm&&bound.inputs.size()==2&&bound.final_fragments.size()==1)
        ForEachNativePhaseTensor(phase,owner,[&](const auto& tensor){if(tensor.tensor.id==bound.final_fragments.front().id)
          merge_publication=NativeAdd({merge_publication,NativeSelectedStoredTensorBytes(tensor,tile,rows,cols,rank,allowed)});});
      const auto operation=NativeOperationBytes(request,*input->second,bound,found->second,rank,allowed,phase.split_publication,merge_publication);
      value.operation_bytes=NativeAdd({value.operation_bytes,operation.tensors});
      value.workspace_bytes=std::max(value.workspace_bytes,operation.workspace);
    }
    if(std::find(phase.gate_owner_ids.begin(),phase.gate_owner_ids.end(),owner)!=phase.gate_owner_ids.end()) {
      NativeCount largest=0,maximum_values=0;
      for(const auto& tensor:phase.tensors)if(tensor.owner_id==owner&&!tensor.canonical) {
        // Adaptive chain layouts cap their worst local allocation by the
        // maximum local extent of the original descriptor. Logical rank zero
        // maximizes every block-cyclic extent over the admitted owner/row
        // grids. Formal source/candidate leases above remain exact per-rank.
        largest=std::max(largest,selected_storage?
            NativeSelectedStoredTensorBytes(tensor,tile,rows,cols,0,allowed):
            NativeStoredTensorBytes(tensor,tile,rows,cols,0,allowed));
        if(request.resident.operation_reuse&&!selected_storage)largest=std::max(largest,
            NativeStoredTensorBytes(tensor,tile,1,NativeMul({rows,cols}),0,allowed));
        maximum_values=std::max(maximum_values,NativeMul({tensor.tensor.left,tensor.tensor.physical,tensor.tensor.right}));
      }
      // Runtime passes the existing tensor directly into the gate. Internal
      // active input/output or output/NEXT copies overlap at most two scratch
      // tensors in addition to the retained formal and candidate generation.
      auto panel=NativeMatrix(NativeMul({4,tile}),NativeMul({4,tile}),tile,rows,cols,rank);
      if(allowed)for(auto candidate:*allowed)panel=std::max(panel,
          NativeMatrix(NativeMul({4,candidate}),NativeMul({4,candidate}),candidate,rows,cols,rank));
      value.operation_bytes=NativeAdd({value.operation_bytes,largest,largest,panel});
      if(maximum_values) {
        const auto packed_frame=request.native_resident_memory.packed_frame_elements;
        const auto local_panel=packed_frame?NativePackedGateBytes(packed_frame,NativeMul({rows,cols}),rank):0;
        const auto exchanged=NativeExchangedGateBytes(packed_frame?packed_frame:frame,
            maximum_values,packed_frame?1:rows,packed_frame?NativeMul({rows,cols}):cols,rank);
        auto gate_panels=local_panel,gate_route=value.route_bytes;
        // Local, general exchange and actual-owner partner exchange are
        // exclusive. Compare complete simultaneous lifetimes for each path.
        const auto include_gate=[&](const NativeOperationPeak& gate) {
          const auto route_bytes=std::max(value.route_bytes,gate.workspace);
          if(NativeAdd({gate.tensors,route_bytes})>NativeAdd({gate_panels,gate_route})) {
            gate_panels=gate.tensors;gate_route=route_bytes;
          }
        };
        include_gate(exchanged);
        if(packed_frame)include_gate(NativePartnerGateBytes(packed_frame,maximum_values,NativeMul({rows,cols}),rank));
        value.operation_bytes=NativeAdd({value.operation_bytes,gate_panels});
        value.route_bytes=gate_route;
      }
    }
    value.peak_bytes=NativeAdd({overhead,value.formal_tensor_bytes,value.operation_bytes,
        value.route_bytes,value.metadata_bytes,value.workspace_bytes});
    if(phases&&(request.resident.operation_pool||value.formal_tensor_bytes||value.operation_bytes))phases->push_back(value);
    if(value.peak_bytes>peak.peak_bytes)peak=value;
  }
  return peak;
}
inline void ValidateNativeMemoryPolicy(const ResourcePlanRequest& request) {
  const auto& p=request.native_resident_memory;
  const bool storage_policy=p.storage_grid_policy=="owner-or-row-v1"||(request.resident.operation_pool&&p.storage_grid_policy=="owner-or-row-next-v1");
  if(!p.memory_admission_policy.empty()&&(p.memory_admission_policy!="node-total-v1"||p.version!=2||!storage_policy))
    throw local::LocalInputError("invalid native memory admission policy");
  if(!p.storage_grid_policy.empty()&&(p.version!=2||!storage_policy))
    throw local::LocalInputError("invalid native storage grid policy");
  if(!p.admission_tiles.empty()) {
    if(p.version!=2||!storage_policy)
      throw local::LocalInputError("native admission tiles require explicit v2 storage policy");
    NativeCount previous=0;
    for(auto tile:p.admission_tiles) {
      if(tile<=previous||tile>request.budget.max_tile)
        throw local::LocalInputError("native admission tiles must be positive, sorted, unique and within tile cap");
      previous=tile;
    }
  }
  if(!p.version)return;
  if((p.version!=1&&p.version!=2)||!p.frame_elements||!request.budget.workspace_guard_bytes)
    throw local::LocalInputError("native memory policy requires version, frame and workspace cap");
  if(p.version==1&&(!p.phases.empty()||p.packed_frame_elements))throw local::LocalInputError("legacy native policy contains v2 lifetimes or packed frames");
  if(p.version==2) {
    if(!request.resident.version||p.phases.empty()||(!p.packed_frame_elements&&!request.resident.shared_world))
      throw local::LocalInputError("native lifetime policy requires resident owners, explicit phases and packed gates or a shared-world general gate route");
    std::set<NativeCount> ids,owners(request.resident.owner_ids.begin(),request.resident.owner_ids.end());
    std::map<NativeCount,NativeCount> task_owners;
    for(const auto& binding:request.resident.task_bindings)task_owners.emplace(binding.task_id,binding.owner_id);
    for(const auto& phase:p.phases) {
      if(!phase.id||phase.label.empty()||!ids.insert(phase.id).second)throw local::LocalInputError("invalid native phase identity");
      if(phase.split_publication) {
        if(request.svd_factor_policy!="rectangular-area-v1"||phase.split_publication>3||
            phase.task_ids.size()!=1||!phase.gate_owner_ids.empty())
          throw local::LocalInputError("invalid split publication lifetime");
        const auto binding=std::find_if(request.resident.task_bindings.begin(),request.resident.task_bindings.end(),
            [&](const auto& b){return b.task_id==phase.task_ids.front();});
        if(binding==request.resident.task_bindings.end()||binding->memory.inputs.size()!=1||
            binding->memory.steps.size()!=1||binding->memory.steps.front().outputs.size()!=2)
          throw local::LocalInputError("split publication requires one bipartition task");
        bool svd=false;for(const auto& stage:request.stages)for(const auto& task:stage.tasks)
          if(task.id==phase.task_ids.front())svd=task.operation==MatrixOperation::kSvd;
        if(!svd)throw local::LocalInputError("split publication requires SVD");
      }
      std::map<NativeCount,NativeLifetimeTensor> leases;
      for(const auto& v:phase.tensors) {
        if(!v.lease_id||!owners.count(v.owner_id)||!v.tensor.left||!v.tensor.physical||!v.tensor.right||
            (v.tensor.physical&(v.tensor.physical-1)))
          throw local::LocalInputError("invalid native phase tensor");
        for(const auto& shape:v.stored_shapes)if(v.canonical||!shape.m||!shape.n||shape.k||shape.m>2147483647||shape.n>2147483647||
            NativeMul({shape.m,shape.n})!=NativeMul({v.tensor.left,v.tensor.physical,v.tensor.right}))
          throw local::LocalInputError("invalid native stored NEXT shape");
        auto inserted=leases.emplace(v.lease_id,v);
        const auto& old=inserted.first->second;
        if(!inserted.second&&std::tie(old.owner_id,old.canonical,old.tensor.left,old.tensor.physical,old.tensor.right)!=
            std::tie(v.owner_id,v.canonical,v.tensor.left,v.tensor.physical,v.tensor.right))
          throw local::LocalInputError("native shared lease has inconsistent geometry");
        if(!inserted.second&&(old.stored_shapes.size()!=v.stored_shapes.size()||
            !std::equal(old.stored_shapes.begin(),old.stored_shapes.end(),v.stored_shapes.begin(),
                [](const auto& a,const auto& b){return std::tie(a.m,a.n,a.k)==std::tie(b.m,b.n,b.k);})))
          throw local::LocalInputError("native shared lease has inconsistent stored layouts");
      }
      std::set<NativeCount> task_ids(phase.task_ids.begin(),phase.task_ids.end());
      if(task_ids.size()!=phase.task_ids.size())throw local::LocalInputError("duplicate native phase task");
      std::set<NativeCount> active;
      for(auto id:phase.task_ids) {
        const auto found=task_owners.find(id);
        if(found==task_owners.end()||(!active.insert(found->second).second&&!request.resident.shared_world))
          throw local::LocalInputError("native phase task owner is missing or concurrently reused");
      }
      for(auto owner:phase.gate_owner_ids)if(!owners.count(owner)||!active.insert(owner).second)
        throw local::LocalInputError("native gate owner is missing or concurrently reused");
    }
  }
}
} // namespace sam::lingsheng::detail
#endif
