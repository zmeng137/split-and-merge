#include "symmetry/distributed/scalapack_zn_columns.h"
#include "runtime/local_threaded_scan.h"
#include "mps/native/mpi_native_tensor_runtime.h"
#include "runtime/mpi_uint64_sequence_agreement.h"
#include "symmetry/distributed/zn_column_recut.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>

namespace sam::platform {
namespace {
using S=std::size_t;
using N=ScalapackComplex128;
using native_runtime::Add;
using native_runtime::Mul;
using native_runtime::Phase;
using native_runtime::Require;
using symmetry::ZnChargeSpace;
using symmetry::ZnColumnProduct;
using symmetry::ZnColumnProductCut;
using symmetry::ZnTensorLayout;
using symmetry::ZnTwoColumnLayout;
constexpr S max_order=symmetry::ZnColumnBasis::kMaxRows;
constexpr S max_blocks=max_order*max_order;
template<class F>
void Agree(MPI_Comm comm,S words,F word,const char* message){
  bool same=false;
  native_runtime::Mpi(detail::AllreduceUint64SequenceAgreement(comm,words,word,&same));
  Require(same,message);
}

struct MatrixIndex {
  std::array<S,max_blocks+1> local{},global{};
  std::array<ScalapackLocalMatrixLayout,max_blocks> layouts{};
  S count{};
  S block(const std::array<S,max_blocks+1>& prefix,S at) const {
    Require(at<prefix[count],"Zn grouped route index outside matrix set");
    return std::upper_bound(prefix.begin(),prefix.begin()+count+1,at)-prefix.begin()-1;
  }
};
using Blocks=std::vector<NativeDistributedTensor>;

MatrixIndex Index(const ScalapackNativeGemm& session,const Blocks& blocks){
  MatrixIndex index;
  index.count=blocks.size();
  Require(index.count<=max_blocks,"too many Zn grouped matrices");
  for(S b=0;b<blocks.size();++b){
    const auto& v=blocks[b].matrix;
    const S elements=Mul(v.shape[0],v.shape[1]);
    if(elements){
      Require(v.grid_identity==session.grid_identity() && v.origin==std::array<S,2>{0,0} &&
              v.shape==v.global_shape && v.tile && v.lifetime && v.lease &&
              v.lease->BelongsTo(session.ledger()),"invalid Zn grouped matrix view");
      native_runtime::Int(v.shape[0]);native_runtime::Int(v.shape[1]);native_runtime::Int(v.tile);
      const auto l=session.LocalLayout(v.shape,v.tile);index.layouts[b]=l;
      Require(v.leading_dimension>=l.leading_dimension &&
              v.storage_elements>=Mul(v.leading_dimension,l.local_columns)&&
              (!v.storage_elements||v.data)&&
              Mul(v.storage_elements,sizeof(N))<=v.lease->bytes()&&
              (!v.data||reinterpret_cast<std::uintptr_t>(v.data)%alignof(N)==0),
              "invalid Zn grouped local matrix storage");
    } else Require(v.shape==std::array<S,2>{0,0}&&v.global_shape==v.shape&&v.origin==v.shape&&
                   !v.data&&!v.storage_elements&&!v.leading_dimension&&!v.tile&&!v.lifetime&&!v.lease&&
                   !v.grid_identity,"invalid empty Zn grouped matrix");
    index.local[b+1]=Add(index.local[b],index.layouts[b].local_elements);
    index.global[b+1]=Add(index.global[b],elements);
  }
  return index;
}

// The streaming sinks initialize once, append disjoint source sectors, then
// validate once. NaN sentinels survive between sectors and detect duplicates.
void InitializeRouteTarget(const ScalapackNativeGemm& session,Blocks& dest,
                           NativeZnColumnStatistics* stats){
  const native_runtime::Measure measured(stats?&stats->route_prepare_seconds:nullptr);
  Phase(session.borrowed_communicator(),[&]{
    const auto to=Index(session,dest);
    for(S b=0;b<to.count;++b){
      const auto& l=to.layouts[b];auto& v=dest[b].matrix;
      const N missing{std::numeric_limits<double>::quiet_NaN(),0};
      detail::ForLocalRanges(l.local_elements,detail::kLocalScanGrain,
          [&](S begin,S end,S) noexcept {
        while(begin<end){
          const S row=begin%l.local_rows,col=begin/l.local_rows;
          const S length=std::min(l.local_rows-row,end-begin);
          std::fill_n(v.data+v.leading_dimension*col+row,length,missing);
          begin+=length;
        }
      });
    }
  });
}
void FinishRouteTarget(const ScalapackNativeGemm& session,const Blocks& dest,
                       NativeZnColumnStatistics* stats){
  const native_runtime::Measure measured(stats?&stats->route_validation_seconds:nullptr);
  Phase(session.borrowed_communicator(),[&]{
    const auto to=Index(session,dest);
    for(S b=0;b<to.count;++b){
      const auto& l=to.layouts[b];const auto& v=dest[b].matrix;
      Require(detail::LocalComplexAllFinite(v.data,l.local_rows,l.local_columns,v.leading_dimension),
              "incomplete Zn grouped destination");
    }
  });
}
// Remap full complex entries between fresh distributed block-cyclic matrices.
// Only bounded MPI frames are staged. Destination addresses are global packed
// indices; each writer independently checks ownership, uniqueness and coverage.
template<class Map>
void Route(const ScalapackNativeGemm& session,const Blocks& source,Blocks& dest,
           const NativeZnTensorOptions& opts,Map map,NativeZnColumnStatistics* stats,bool complete=true){
  const auto comm=session.borrowed_communicator();
  const auto grid=session.grid();
  const S budget=opts.route_policy.admitted_workspace_bytes;
  MatrixIndex from,to;
  NativeTensorRoutePlan batch;
  {const native_runtime::Measure measured(stats?&stats->route_prepare_seconds:nullptr);
  Phase(comm,[&]{
    from=Index(session,source);to=Index(session,dest);
    Require(complete?from.global[from.count]==to.global[to.count]:
                     from.global[from.count]<=to.global[to.count],"Zn regrouping changed the element count");
    if(budget){
      S maximum=0;
      for(const auto& block:source){
        const auto& v=block.matrix;
        if(!v.tile)continue;
        maximum=Add(maximum,Mul(NativeTensorMaximumLocalExtent(v.shape[0],v.tile,grid[0]),
                                NativeTensorMaximumLocalExtent(v.shape[1],v.tile,grid[1])));
      }
      Require(from.local[from.count]<=maximum,"Zn grouped source exceeds common route bound");
      batch=PlanNativeTensorBatchRoute(opts.frame_elements,maximum,session.logical_size(),
                                       Mul(session.logical_size(),7*sizeof(int)),budget);
    }
  });
  // Prepare already agrees the budget (including zero) before any allocation.
  // When enabled, agree the complete batch decision before moving payload.
  if(budget){
    const std::array<std::uint64_t,4> words{batch.frame,batch.receive_capacity,batch.workspace_bytes,batch.optimized};
    Agree(comm,words.size(),[&](S i){return words[i];},"Zn grouped route batch plan differs across ranks");
  }}
  if(complete)InitializeRouteTarget(session,dest,stats);
  const auto owner=[&](S row,S col,S tile){
    return session.rank_order()[(row/tile%grid[0])*grid[1]+col/tile%grid[1]];
  };
  native_runtime::Route(comm,session.ledger(),from.local[from.count],opts.frame_elements,
    [&](S at){
      const S b=from.block(from.local,at), offset=at-from.local[b];
      const auto& l=from.layouts[b];const auto& v=source[b].matrix;
      const S i=offset%l.local_rows,j=offset/l.local_rows,t=v.tile;
      const S row=(i/t*grid[0]+l.process_row)*t+i%t,col=(j/t*grid[1]+l.process_column)*t+j%t;
      const auto value=v.data[i+v.leading_dimension*j];
      Require(std::isfinite(value.real)&&std::isfinite(value.imag),"nonfinite Zn grouped source");
      return native_runtime::Entry{map(b,row,col),value};
    },[&](S encoded){
      const S b=to.block(to.global,encoded),at=encoded-to.global[b];
      const auto& v=dest[b].matrix;
      return std::pair<S,S>{owner(at%v.shape[0],at/v.shape[0],v.tile),encoded};
    },[&](S encoded,N z){
      const S b=to.block(to.global,encoded),at=encoded-to.global[b];
      auto& v=dest[b].matrix;const S t=v.tile,r=at%v.shape[0],c=at/v.shape[0];
      Require(owner(r,c,t)==session.logical_rank(),"Zn grouped route reached wrong owner");
      const S i=r/t/grid[0]*t+r%t,j=c/t/grid[1]*t+c%t;
      const auto& l=to.layouts[b];
      Require(i<l.local_rows&&j<l.local_columns,"Zn grouped route address outside local shard");
      auto& out=v.data[i+j*v.leading_dimension];
      Require(std::isnan(out.real),"duplicate Zn grouped destination");
      out=z;
    },stats?&stats->route:nullptr,true,0,native_runtime::EmptyRoutePreparation{},batch,
    native_runtime::RouteMapping::kIndependent);
  if(complete)FinishRouteTarget(session,dest,stats);
}

// Index layout.block(q,k) once instead of scanning the block list per amplitude.
struct SiteAddress {
  std::array<const symmetry::ZnTensorBlock*,max_blocks> by_charge{};
  S order;
  explicit SiteAddress(const ZnTensorLayout& l):order(l.order()){
    Require(order<=max_order,"Zn grouped order outside basis limit");
    for(const auto& b:l.blocks())by_charge[b.left_charge*order+b.physical_charge]=&b;
  }
  S locate(S q,S l,symmetry::ZnColumnIndex p,S r) const {
    const auto* b=by_charge[q*order+p.charge];
    Require(b && l<b->left_size && p.index<b->physical_size && r<b->right_size,
            "invalid Zn grouped physical address");
    return b->offset+l+b->left_size*(p.index+b->physical_size*r);
  }
};

using Lease=std::optional<local::MemoryReservation>;
void Prepare(const ScalapackNativeGemm& s,const ZnChargeSpace& one,const NativeZnTensorOptions& o,
             S kind,S width,S cut,S permutation,Lease& lease,S source_cut=0){
  const auto comm=s.borrowed_communicator();
  const std::array<std::uint64_t,9> head{kind,width,cut,permutation,one.order(),o.tile,o.frame_elements,
                                       o.route_policy.admitted_workspace_bytes,source_cut};
  Agree(comm,head.size(),[&](S i){return head[i];},"Zn grouped operation differs across ranks");
  Phase(comm,[&]{
    Require(one.order()<=max_order && width>=1 && width<=3 && o.tile && o.frame_elements,
            "invalid Zn grouped dimensions or route options");
    native_runtime::Int(Mul(Mul(o.frame_elements,s.logical_size()),sizeof(native_runtime::Entry)));
    // Stack coordinate tables, bounded layout temporaries and per-order
    // segment vectors. Transfer frames and owned output are charged separately.
    const S coordinate_bytes=source_cut?sizeof(detail::ZnColumnRecut):2*sizeof(ZnColumnProductCut);
    lease.emplace(s.ledger()->ReserveWorkspace(4*sizeof(MatrixIndex)+coordinate_bytes+
      2*sizeof(SiteAddress)+max_blocks*(4*sizeof(symmetry::ZnTensorBlock)+
      4*sizeof(symmetry::ZnRowFusion)+4*sizeof(symmetry::ZnColumnFusion))+16384));
  });
  Agree(comm,one.order(),[&](S q){return one.multiplicity(q);},"Zn physical column space differs across ranks");
}
void CheckSite(const NativeZnTensor& site,const ZnChargeSpace& expect){
  Require(site.layout && site.layout->physical()==expect &&
          site.blocks.size()==site.layout->blocks().size(),"Zn site disagrees with grouped column layout");
  for(S i=0;i<site.blocks.size();++i) {
    const auto& b=site.layout->blocks()[i];
    const auto& t=site.blocks[i];
    const auto& l=t.layout;
    Require(t.matrix.shape==std::array<S,2>{Mul(b.left_size,b.physical_size),b.right_size} &&
        l.extents.size()==3 && l.extents[0]==b.left_size && l.extents[1]==b.physical_size &&
        l.extents[2]==b.right_size && l.row_axes.size()==2 && l.row_axes[0]==1 && l.row_axes[1]==0 &&
        l.column_axes.size()==1 && l.column_axes[0]==2 && l.tile==t.matrix.tile,
        "Zn grouped block shape or ordering mismatch");
  }
}
void CheckRecutSource(const ScalapackNativeGemm& s,const NativeZnTwoColumn& pair,
                      const ZnColumnProductCut& source){
  Require(pair.layout&&pair.layout->first_physical()==source.left.space()&&
          pair.layout->second_physical()==source.right.space()&&
          pair.sectors.size()==pair.layout->order(),"Zn recut source physical spaces or sector count differ");
  Require(pair.metadata_lease&&pair.metadata_lease->BelongsTo(s.ledger())&&
          pair.metadata_lease->bytes()>=Add(sizeof(ZnTwoColumnLayout),Mul(pair.sectors.size(),sizeof(NativeDistributedTensor))),
          "Zn recut source metadata lease invalid");
  for(S q=0;q<pair.sectors.size();++q){
    const auto& sector=pair.layout->sector(q);
    const auto& t=pair.sectors[q];const auto& v=t.matrix;const auto& l=t.layout;
    if(sector.elements){
      Require(v.shape==std::array<S,2>{sector.rows,sector.columns}&&
          l.extents.size()==2&&l.extents[0]==sector.rows&&l.extents[1]==sector.columns&&
          l.row_axes.size()==1&&l.row_axes[0]==0&&l.column_axes.size()==1&&l.column_axes[0]==1&&
          l.tile==v.tile,"Zn recut sector shape or ordering differs");
    }else Require(v.shape==std::array<S,2>{0,0}&&l.extents.empty()&&l.row_axes.empty()&&
                   l.column_axes.empty()&&!l.tile,"Zn recut empty sector is not default initialized");
  }
}
S PermutationKey(const std::vector<S>& perm){
  S key=0;
  for(S i=0;i<std::min<S>(3,perm.size());++i)key=4*key+std::min<S>(perm[i],3)+1;
  return key;
}
NativeZnTwoColumn CutColumns(const ScalapackNativeGemm& s,const ZnChargeSpace& one,
    const NativeZnTensor& site,S width,S lw,const std::vector<S>* perm,NativeZnTensorOptions opts,
    NativeZnColumnStatistics* stats){
  const auto comm=s.borrowed_communicator();Lease lease;
  Prepare(s,one,opts,perm?4:2,width,lw,perm?PermutationKey(*perm):0,lease);
  std::optional<ZnColumnProductCut> cut;std::optional<ZnTwoColumnLayout> layout;
  std::array<S,3> order{};
  Phase(comm,[&]{
    Require(lw>0 && lw<width,"Zn split must have nonempty ordered sides");
    order=detail::ValidateZnColumnPermutation(width,perm);
    cut.emplace(one,lw,width-lw);CheckSite(site,cut->whole.space());
    layout.emplace(site.layout->left(),cut->left.space(),cut->right.space(),site.layout->right());
  });
  auto out=[&]{const native_runtime::Measure measured(stats?&stats->allocation_seconds:nullptr);
    return AllocateScalapackZnTwoColumn(s,*layout,opts.tile);}();
  Route(s,site.blocks,out.sectors,opts,[&](S b,S row,S right){
    const auto& block=site.layout->blocks()[b];
    const auto [a,z]=cut->split_permuted({block.physical_charge,row/block.left_size},order);
    return layout->locate({block.left_charge,row%block.left_size,a.charge,a.index,z.charge,z.index,
                           block.right_charge,right}).offset;
  },stats);
  return out;
}
} // namespace

NativeZnTensor MergeScalapackZnColumns(const ScalapackNativeGemm& s,const ZnChargeSpace& one,
    const NativeZnTensor& left,S lw,const NativeZnTensor& right,S rw,NativeZnTensorOptions opts,
    NativeZnColumnStatistics* stats,bool stream){
  const auto comm=s.borrowed_communicator();Lease lease;
  Prepare(s,one,opts,1,lw+rw,lw,stream?1:0,lease);
  std::optional<ZnColumnProductCut> cut;std::optional<ZnTensorLayout> layout;
  Phase(comm,[&]{
    Require(lw>0 && rw>0 && lw<=2 && rw<=2 && lw+rw<=3,"unsupported Zn merge width");
    cut.emplace(one,lw,rw);CheckSite(left,cut->left.space());CheckSite(right,cut->right.space());
    layout.emplace(left.layout->left(),cut->whole.space(),right.layout->right());
  });
  NativeZnMergeRoute used_route=NativeZnMergeRoute::kNone;
  NativeZnTwoColumn pair;
  if(!stream){const native_runtime::Measure measured(stats?&stats->merge_seconds:nullptr);
    pair=MergeScalapackZnTensors(s,left,right,opts,used_route);}
  auto out=[&]{const native_runtime::Measure measured(stats?&stats->allocation_seconds:nullptr);
    return AllocateScalapackZnTensor(s,*layout,opts.tile);}();
  const SiteAddress address(*layout);
  const auto map=[&](const ZnTwoColumnLayout& natural,S q,S row,S col){
    const auto x=natural.expand(q,row,col);
    const auto p=cut->join({x.first_charge,x.first_index},{x.second_charge,x.second_index});
    return address.locate(x.left_charge,x.left_index,p,x.right_index);
  };
  if(stream){
    InitializeRouteTarget(s,out.blocks,stats);
    double sink_seconds=0;const double started=MPI_Wtime();
    NativeZnMergedSectorConsumer consume;
    Phase(comm,[&]{consume=[&](const ZnTwoColumnLayout& natural,S q,const NativeDistributedTensor& sector){
        const native_runtime::Measure measured(&sink_seconds);
        Blocks source;
        Phase(comm,[&]{source.push_back(sector);});
        Route(s,source,out.blocks,opts,[&](S,S row,S col){return map(natural,q,row,col);},stats,false);
      };});
    ForEachMergedScalapackZnSector(s,left,right,opts,consume,used_route);
    if(stats){stats->merge_seconds+=MPI_Wtime()-started-sink_seconds;stats->sector_streamed_merge=true;}
    FinishRouteTarget(s,out.blocks,stats);
  }else Route(s,pair.sectors,out.blocks,opts,[&](S q,S row,S col){return map(*pair.layout,q,row,col);},stats);
  if(stats)stats->merge_route=used_route;
  return out;
}

NativeZnTwoColumn MergeRecutScalapackZnColumns(const ScalapackNativeGemm& s,const ZnChargeSpace& one,
    const NativeZnTensor& left,S lw,const NativeZnTensor& right,S rw,S target_left,
    const std::vector<S>& perm,NativeZnTensorOptions opts,NativeZnColumnStatistics* stats){
  const auto comm=s.borrowed_communicator();Lease lease;
  Prepare(s,one,opts,6,lw+rw,target_left,PermutationKey(perm),lease,lw);
  std::optional<detail::ZnColumnRecut> recut;
  std::optional<ZnTwoColumnLayout> target;
  Phase(comm,[&]{
    Require(lw>0&&rw>0&&lw<=2&&rw<=2&&lw+rw<=3,"unsupported Zn merge recut width");
    recut.emplace(one,lw+rw,lw,target_left,perm);
    CheckSite(left,recut->source().left.space());CheckSite(right,recut->source().right.space());
    target.emplace(left.layout->left(),recut->target().left.space(),recut->target().right.space(),right.layout->right());
  });
  auto out=[&]{const native_runtime::Measure measured(stats?&stats->allocation_seconds:nullptr);
    return AllocateScalapackZnTwoColumn(s,*target,opts.tile);}();
  InitializeRouteTarget(s,out.sectors,stats);
  NativeZnMergeRoute used_route=NativeZnMergeRoute::kNone;
  double sink_seconds=0;const double started=MPI_Wtime();
  NativeZnMergedSectorConsumer consume;
  Phase(comm,[&]{consume=[&](const ZnTwoColumnLayout& natural,S q,const NativeDistributedTensor& sector){
      const native_runtime::Measure measured(&sink_seconds);
      Blocks source;
      Phase(comm,[&]{source.push_back(sector);});
      Route(s,source,out.sectors,opts,[&](S,S row,S col){
        return target->locate(recut->Apply(natural.expand(q,row,col))).offset;
      },stats,false);
    };});
  ForEachMergedScalapackZnSector(s,left,right,opts,consume,used_route);
  if(stats){stats->merge_seconds+=MPI_Wtime()-started-sink_seconds;
    stats->merge_route=used_route;stats->sector_streamed_merge=true;}
  FinishRouteTarget(s,out.sectors,stats);
  return out;
}

NativeZnTwoColumn CutScalapackZnColumns(const ScalapackNativeGemm& s,const ZnChargeSpace& one,
    const NativeZnTensor& site,S width,S lw,NativeZnTensorOptions opts,NativeZnColumnStatistics* stats){
  return CutColumns(s,one,site,width,lw,nullptr,opts,stats);
}

NativeZnTwoColumn CutPermutedScalapackZnColumns(const ScalapackNativeGemm& s,const ZnChargeSpace& one,
    const NativeZnTensor& site,S width,S lw,const std::vector<S>& perm,NativeZnTensorOptions opts,
    NativeZnColumnStatistics* stats){
  return CutColumns(s,one,site,width,lw,&perm,opts,stats);
}

NativeZnTwoColumn RecutScalapackZnColumns(const ScalapackNativeGemm& s,const ZnChargeSpace& one,
    const NativeZnTwoColumn& pair,S width,S source_left,S target_left,const std::vector<S>& perm,
    NativeZnTensorOptions opts,NativeZnColumnStatistics* stats){
  const auto comm=s.borrowed_communicator();Lease lease;
  Prepare(s,one,opts,5,width,target_left,PermutationKey(perm),lease,source_left);
  std::optional<detail::ZnColumnRecut> recut;
  std::optional<ZnTwoColumnLayout> target;
  Phase(comm,[&]{
    recut.emplace(one,width,source_left,target_left,perm);
    CheckRecutSource(s,pair,recut->source());
    target.emplace(pair.layout->left(),recut->target().left.space(),recut->target().right.space(),pair.layout->right());
  });
  // The checked physical spaces are determined by the agreed input above;
  // the outer multiplicities and source matrix tiles are still caller data.
  Agree(comm,3*one.order(),[&](S i){
    const S q=i/3;
    switch(i%3){
      case 0:return pair.layout->left().multiplicity(q);
      case 1:return pair.layout->right().multiplicity(q);
      default:return pair.sectors[q].matrix.tile;
    }
  },"Zn recut source outer spaces or tiles differ across ranks");
  auto out=[&]{const native_runtime::Measure measured(stats?&stats->allocation_seconds:nullptr);
    return AllocateScalapackZnTwoColumn(s,*target,opts.tile);}();
  Route(s,pair.sectors,out.sectors,opts,[&](S q,S row,S col){
    return target->locate(recut->Apply(pair.layout->expand(q,row,col))).offset;
  },stats);
  return out;
}

NativeZnTensor PermuteScalapackZnColumns(const ScalapackNativeGemm& s,const ZnChargeSpace& one,
    const NativeZnTensor& site,const std::vector<S>& perm,NativeZnTensorOptions opts,
    NativeZnColumnStatistics* stats){
  const auto comm=s.borrowed_communicator();Lease lease;
  Prepare(s,one,opts,3,perm.size(),0,PermutationKey(perm),lease);
  Phase(comm,[&]{(void)detail::ValidateZnColumnPermutation(perm.size(),&perm);});
  std::optional<ZnColumnProduct> product;
  Phase(comm,[&]{product.emplace(one,perm.size());CheckSite(site,product->space());});
  auto out=[&]{const native_runtime::Measure measured(stats?&stats->allocation_seconds:nullptr);
    return AllocateScalapackZnTensor(s,*site.layout,opts.tile);}();
  const SiteAddress address(*site.layout);
  Route(s,site.blocks,out.blocks,opts,[&](S b,S row,S right){
    const auto& block=site.layout->blocks()[b];
    const auto source=product->decode(block.physical_charge,row/block.left_size);
    ZnColumnProduct::Coordinates target{};
    for(S i=0;i<perm.size();++i)target[i]=source[perm[i]];
    return address.locate(block.left_charge,row%block.left_size,product->encode(target),right);
  },stats);
  return out;
}
} // namespace sam::platform
