#include "platforms/lingsheng/tensor_placement.h"
#include "platforms/lingsheng/resident_storage_tile.h"
#include "core/local_errors.h"
#include <algorithm>
#include <limits>
#include <numeric>

namespace sam::lingsheng {
namespace {
using namespace distributed;
void Require(bool ok,const char* message) {
  if(!ok) throw local::LocalInputError(message);
}
void ValidatePacking(const PersistentTensorLayoutV1& source,std::size_t source_rank,
                     const PersistentTensorLayoutV1& target,std::size_t target_rank,
                     const std::vector<std::size_t>& source_owners={},
                     const std::vector<std::size_t>& target_owners={}) {
  Require((source_owners.empty() || source_rank<source_owners.size()) &&
          (target_owners.empty() || target_rank<target_owners.size()),
          "tensor rebind rank is outside communicator mapping");
  Require((source_owners.empty() ? source_rank : source_owners[source_rank])==
          (target_owners.empty() ? target_rank : target_owners[target_rank]) &&
          SamePersistentTensorPacking(source,target,source_owners,target_owners),
          "tensor rebind changed global ownership or canonical packing");
}
std::vector<std::uint64_t> Encode(const PersistentTensorLayoutV1& layout) {
  const auto& id=layout.identity();
  std::vector<std::uint64_t> w={id.tensor_id(),id.partition_fingerprint(),id.block_id(),
      id.generation(),static_cast<std::uint64_t>(id.object_kind())};
  for(auto x:layout.global_shape().extents()) w.push_back(x);
  for(auto x:layout.tile_shape()) w.push_back(x);
  for(auto x:layout.process_grid()) w.push_back(x);
  w.push_back(id.ordered_physical_sites().size());
  for(auto x:id.ordered_physical_sites()) w.push_back(x);
  for(auto x:id.local_site_to_physical_bit()) w.push_back(x);
  w.push_back(layout.rank_order().size());
  for(auto x:layout.rank_order()) w.push_back(x);
  return w;
}
PersistentTensorLayoutV1 Decode(const std::vector<std::uint64_t>& w,
                               const ExecutionGroup& group,const std::string& id) {
  Require(w.size()>=16,"truncated exported tensor metadata");
  const auto sites_count=w.at(14);
  Require(sites_count<64 && w.size()>=16+2*sites_count,"invalid exported tensor sites");
  std::vector<std::size_t> sites(w.begin()+15,w.begin()+15+sites_count);
  std::vector<std::size_t> bits(w.begin()+15+sites_count,w.begin()+15+2*sites_count);
  const auto rank_count=w.at(15+2*sites_count);
  Require(w.size()==16+2*sites_count+rank_count,"invalid exported rank mapping");
  std::vector<std::size_t> ranks;
  for(std::size_t i=0;i<rank_count;++i) ranks.push_back(group.task.ranks.at(w.at(16+2*sites_count+i)));
  const auto identity=BuildPersistentMpsTensorIdentity({w[0],w[1],w[2],w[3],
      static_cast<PersistentMpsObjectKind>(w[4]),sites,bits});
  return BuildCanonicalPersistentTensorLayoutV1(identity,
      BuildTensorShape({w[5],w[6],w[7]},DistributedScalarType::kComplex128),
      {w[8],w[9],w[10]},{w[11],w[12],w[13]},id,ranks);
}
}  // namespace

void BroadcastWords(std::vector<std::uint64_t>* words,std::size_t root,MPI_Comm comm,
                    distributed::CollectiveTransport& world,std::uint64_t event) {
  std::uint64_t count=words->size();
  AgreeGroupPhase(world,event,40,[&] {
    Require(root<world.logical_size(),"export root is not in MPI world");
    Require(count<=static_cast<std::size_t>(std::numeric_limits<int>::max()),"metadata exceeds MPI count range");
  });
  if(MPI_Bcast(&count,1,MPI_UINT64_T,static_cast<int>(root),comm)!=MPI_SUCCESS)
    throw local::InternalFault("export metadata size broadcast failed");
  AgreeGroupPhase(world,event,41,[&] {
    Require(count<=static_cast<std::size_t>(std::numeric_limits<int>::max()),"metadata exceeds MPI count range");
    words->resize(count);
  });
  if(MPI_Bcast(words->data(),static_cast<int>(count),MPI_UINT64_T,
               static_cast<int>(root),comm)!=MPI_SUCCESS)
    throw local::InternalFault("export metadata broadcast failed");
}

distributed::PersistentTensorLayoutV1 GroupInputLayout(
    const distributed::PersistentTensorLayoutV1& source,const PlannedTask& task,
    const std::string& id) {
  Require(!task.ranks.empty(),"empty tensor staging group");
  const auto shape=source.global_shape().extents();
  const auto tile=1+(shape[1]-1)/task.ranks.size();
  // Kernel membership is fixed by the task, not by this operand's physical
  // extent. Empty owners remain members, so differently sized operands share
  // one tensor process grid and rebind to the same complete communicator.
  std::vector<std::size_t> ranks(task.ranks.begin(),task.ranks.end());
  return BuildCanonicalPersistentTensorLayoutV1(source.identity(),source.global_shape(),
      {shape[0],tile,shape[2]},{1,ranks.size(),1},id,ranks);
}

distributed::PersistentDistributedTensorView RebindTensorViewToGroup(
    const distributed::PersistentDistributedTensorView& tensor,const ExecutionGroup& group) {
  Require(group.transport!=nullptr,"nonmember cannot bind a subgroup tensor");
  std::shared_ptr<const PersistentTensorLayoutV1> expanded;
  const auto* packing=&tensor.layout();
  const bool complete=packing->rank_order().size()==group.task.ranks.size() &&
      std::all_of(packing->rank_order().begin(),packing->rank_order().end(),[&](const auto rank) {
        return std::find(group.task.ranks.begin(),group.task.ranks.end(),rank)!=group.task.ranks.end();
      });
  if(!complete) {
    const auto full=GroupInputLayout(*packing,group.task,packing->process_group_id());
    Require(SamePersistentTensorPacking(*packing,full),
            "subgroup expansion would change actual tensor packing");
    expanded=std::make_shared<const PersistentTensorLayoutV1>(full);
    packing=expanded.get();
  }
  std::vector<std::size_t> order;
  for(auto world_rank:packing->rank_order()) {
    const auto at=std::find(group.task.ranks.begin(),group.task.ranks.end(),world_rank);
    Require(at!=group.task.ranks.end(),"input tensor was not redistributed into the group");
    order.push_back(static_cast<std::size_t>(at-group.task.ranks.begin()));
  }
  const auto layout=BuildCanonicalPersistentTensorLayoutV1(packing->identity(),
      packing->global_shape(),packing->tile_shape(),packing->process_grid(),
      group.placement->process_group_id(),order);
  const std::vector<std::size_t> world_ranks(group.task.ranks.begin(),group.task.ranks.end());
  ValidatePacking(tensor.layout(),tensor.logical_rank(),layout,
                  group.transport->logical_rank(),{},world_ranks);
  return RebindPersistentTensorReadView(tensor,layout,group.transport->logical_rank());
}

distributed::PersistentDistributedTensor RebindTensorToGroup(
    distributed::PersistentDistributedTensor tensor,const ExecutionGroup& group) {
  const auto view=RebindTensorViewToGroup(BuildPersistentDistributedTensorView(tensor),group);
  return BuildPersistentDistributedTensor(view.layout(),view.logical_rank(),std::move(tensor.local_payload()));
}

distributed::PersistentRegroupFragment RebindFragmentToGroup(
    distributed::PersistentRegroupFragment fragment,const ExecutionGroup& group,
    const std::shared_ptr<local::MemoryLedger>& ledger) {
  if(fragment.matrix) {
    Require(group.transport!=nullptr && ledger!=nullptr,"matrix subgroup binding requires member and ledger");
    const auto& old=fragment.matrix->source_layout();
    auto translate=[&](const std::vector<std::size_t>& owners) {
      std::vector<std::size_t> mapped;
      for(const auto rank:owners) {
        const auto at=std::find(group.task.ranks.begin(),group.task.ranks.end(),rank);
        Require(at!=group.task.ranks.end(),"matrix owner is outside destination subgroup");
        mapped.push_back(static_cast<std::size_t>(at-group.task.ranks.begin()));
      }
      return mapped;
    };
    const auto semantic=BuildCanonicalPersistentTensorLayoutV1(old.identity(),old.global_shape(),
        old.tile_shape(),old.process_grid(),group.placement->process_group_id(),translate(old.rank_order()));
    const auto& v=fragment.matrix->matrix_view();
    const auto view=BuildMatrixViewPlanV1(semantic,
        {semantic.fingerprint(),semantic.identity().generation(),semantic.identity().fingerprint(),
         v.row_components(),v.column_components(),v.process_grid(),v.matrix_tile_shape(),translate(v.rank_order())});
    const auto plan=PlanPersistentTensorToMatrix(semantic,view,
        {group.transport->process_group_fingerprint(),UINT64_C(0x4d41545247525031),100,group.transport->logical_rank()},
        {group.transport->logical_size(),4096,std::numeric_limits<std::size_t>::max(),
         local::CheckedAdd({semantic.global_shape().element_count(),group.transport->logical_size(),1}),ledger},
        group.transport.get());
    Require(plan.ready(),"subgroup matrix metadata plan is not ready");
    const std::vector<std::size_t> world_ranks(group.task.ranks.begin(),group.task.ranks.end());
    return PersistentRegroupFragment::OwnMatrix(RebindPersistentDistributedMatrixOwners(
        std::move(*fragment.matrix),plan,{},world_ranks));
  }
  if(fragment.owned) return PersistentRegroupFragment::Own(
      RebindTensorToGroup(std::move(*fragment.owned),group));
  return PersistentRegroupFragment::Borrow(RebindTensorViewToGroup(fragment.View(),group));
}

distributed::PersistentDistributedTensor ExportGroupTensor(
    std::optional<distributed::PersistentDistributedTensor>& tensor,const ExecutionGroup& group,
    const std::string& id,MPI_Comm comm,distributed::CollectiveTransport& world,
    const std::shared_ptr<local::MemoryLedger>& ledger,std::uint64_t event) {
  std::vector<std::uint64_t> words;
  AgreeGroupPhase(world,event,42,[&] {
    if(group.transport) {
      Require(tensor.has_value(),"group omitted its exported tensor");
      words=Encode(tensor->layout());
    }
  });
  BroadcastWords(&words,group.task.ranks.front(),comm,world,event);
  std::optional<PersistentDistributedTensor> result;
  AgreeGroupPhase(world,event,43,[&] {
    const auto layout=Decode(words,group,id);
    if(group.transport) {
      const std::vector<std::size_t> world_ranks(group.task.ranks.begin(),group.task.ranks.end());
      ValidatePacking(tensor->layout(),group.transport->logical_rank(),layout,
                      world.logical_rank(),world_ranks,{});
      result.emplace(BuildPersistentDistributedTensor(layout,world.logical_rank(),std::move(tensor->local_payload())));
      tensor.reset();
    } else {
      result.emplace(BuildPersistentDistributedTensor(layout,world.logical_rank(),LeasedBuffer<sam::Complex>(ledger,0)));
    }
  });
  return std::move(*result);
}

GroupMergeMatrixInput BuildGroupMergeMatrixInput(
    const PersistentTensorLayoutV1& source,const PlannedTask& task,
    const std::string& id,bool left) {
  const auto target=GroupInputLayout(source,task,id);
  const auto bits=target.identity().ordered_physical_sites().size();
  std::vector<MatrixIndexComponent> rows{{MatrixIndexComponentKind::kLeftBond,0,0}};
  std::vector<MatrixIndexComponent> columns;
  if(left) rows.push_back({MatrixIndexComponentKind::kPhysicalBitRange,0,bits});
  else columns.push_back({MatrixIndexComponentKind::kPhysicalBitRange,0,bits});
  columns.push_back({MatrixIndexComponentKind::kRightBond,0,0});
  const auto view=BuildMatrixViewPlanV1(target,
      {target.fingerprint(),target.identity().generation(),target.identity().fingerprint(),
       std::move(rows),std::move(columns),{task.process_rows,task.process_cols},
       RuntimeMatrixTiles(task),std::vector<std::size_t>(task.ranks.begin(),task.ranks.end())});
  return {std::make_shared<const PersistentTensorLayoutV1>(target),
          std::make_shared<const MatrixViewPlanV1>(view)};
}

PersistentRegroupFragment ExportGroupFragment(
    std::optional<PersistentRegroupFragment>& fragment,const ExecutionGroup& group,
    const std::string& id,MPI_Comm comm,CollectiveTransport& world,
    const std::shared_ptr<local::MemoryLedger>& ledger,std::uint64_t event) {
  std::array<std::uint64_t,1> kind{};
  AgreeGroupPhase(world,event,44,[&] {
    if(group.transport) {
      Require(fragment.has_value(),"group omitted fragment");
      (void)fragment->Layout();
      kind[0]=fragment->matrix.has_value();
    }
  });
  BroadcastWords(&kind,group.task.ranks.front(),comm,world,event);
  if(kind[0]==0) {
    std::optional<PersistentDistributedTensor> tensor;
    AgreeGroupPhase(world,event,45,[&] {
      if(group.transport) {
        Require(fragment->owned.has_value(),"export requires an owned tensor");
        tensor.emplace(std::move(*fragment->owned));
      }
    });
    auto result=ExportGroupTensor(tensor,group,id,comm,world,ledger,event);
    fragment.reset();
    return PersistentRegroupFragment::Own(std::move(result));
  }
  std::vector<std::uint64_t> words;
  std::optional<local::MemoryReservation> metadata;
  AgreeGroupPhase(world,event,46,[&] {
    Require(kind[0]==1,"unknown fragment storage kind");
    // Bounded by authenticated group size and at most 63 physical sites.
    metadata.emplace(ledger->ReserveWorkspace(local::CheckedMultiply(
        {sizeof(std::uint64_t),local::CheckedAdd({std::size_t{1024},4*group.task.ranks.size()})})));
    if(group.transport) {
      Require(fragment->matrix.has_value(),"group fragment storage kinds diverged");
      const auto& matrix=*fragment->matrix;
      const auto encoded=Encode(matrix.source_layout());
      words.push_back(encoded.size());words.insert(words.end(),encoded.begin(),encoded.end());
      const auto& v=matrix.matrix_view();
      for(auto n:v.process_grid()) words.push_back(n);
      for(auto n:v.matrix_tile_shape()) words.push_back(n);
      words.push_back(v.rank_order().size());
      for(auto n:v.rank_order()) words.push_back(n);
      auto components=[&](const auto& axis) {
        words.push_back(axis.size());
        for(const auto& c:axis) {
          words.push_back(static_cast<std::uint64_t>(c.kind));
          words.push_back(c.physical_bit_begin);words.push_back(c.physical_bit_count);
        }
      };
      components(v.row_components());components(v.column_components());
    }
  });
  BroadcastWords(&words,group.task.ranks.front(),comm,world,event);
  std::optional<PersistentRegroupFragment> output;
  AgreeGroupPhase(world,event,47,[&] {
    Require(!words.empty() && words[0]<words.size(),"truncated matrix fragment metadata");
    std::vector<std::uint64_t> encoded(words.begin()+1,words.begin()+1+words[0]);
    const auto semantic=Decode(encoded,group,id);
    std::size_t at=1+words[0];
    const std::array<std::size_t,2> grid{words.at(at),words.at(at+1)};at+=2;
    const std::array<std::size_t,2> tile{words.at(at),words.at(at+1)};at+=2;
    const auto count=words.at(at++);
    Require(count<=group.task.ranks.size(),"exported matrix owner count exceeds group");
    std::vector<std::size_t> ranks;
    for(std::size_t i=0;i<count;++i) ranks.push_back(group.task.ranks.at(words.at(at++)));
    auto components=[&] {
      const auto n=words.at(at++);
      Require(n<=65,"exported matrix axis is too large");
      std::vector<MatrixIndexComponent> axis;
      for(std::size_t i=0;i<n;++i) {
        const auto kind_word=words.at(at++);
        const auto begin=words.at(at++),length=words.at(at++);
        axis.push_back({static_cast<MatrixIndexComponentKind>(kind_word),begin,length});
      }
      return axis;
    };
    const auto rows=components(),columns=components();
    Require(at==words.size(),"matrix metadata has trailing fields");
    const auto view=BuildMatrixViewPlanV1(semantic,
        {semantic.fingerprint(),semantic.identity().generation(),semantic.identity().fingerprint(),
         rows,columns,grid,tile,ranks});
    const auto plan=PlanPersistentTensorToMatrix(semantic,view,
        {world.process_group_fingerprint(),UINT64_C(0x4d41545245585000)+event,100,world.logical_rank()},
        {world.logical_size(),4096,std::numeric_limits<std::size_t>::max(),
         local::CheckedAdd({semantic.global_shape().element_count(),world.logical_size(),1}),ledger},&world);
    Require(plan.ready(),"exported matrix metadata plan is not ready");
    if(group.transport) {
      const std::vector<std::size_t> world_ranks(group.task.ranks.begin(),group.task.ranks.end());
      output.emplace(PersistentRegroupFragment::OwnMatrix(RebindPersistentDistributedMatrixOwners(
          std::move(*fragment->matrix),plan,world_ranks,{})));
    } else {
      Require(plan.matrix_layout().local_shape(world.logical_rank()).element_count==0,
              "exported matrix unexpectedly assigns data to a spectator");
      output.emplace(PersistentRegroupFragment::OwnMatrix(BuildPersistentDistributedMatrixFromProviderResult(
          plan,LeasedBuffer<sam::Complex>(ledger,0),ledger)));
    }
  });
  fragment.reset();
  return std::move(*output);
}

distributed::PersistentTensorLayoutV1 PlannedStorageLayout(
    const distributed::PersistentTensorLayoutV1& source,const ResourcePlan& plan,
    std::uint64_t storage,const std::string& id) {
  const auto bound=std::find_if(plan.request.candidate_blocks.begin(),plan.request.candidate_blocks.end(),
      [storage](const auto& b){return b.id==storage;});
  Require(bound!=plan.request.candidate_blocks.end(),"missing target storage bound");
  const auto shape=source.global_shape().extents();
  Require(shape[0]<=bound->left && shape[1]==bound->physical && shape[2]<=bound->right,
          "actual target tensor exceeds frozen storage shape");
  std::vector<std::size_t> ranks;
  if(plan.request.resident.version==1) {
    const auto& bindings=plan.request.resident.storage_bindings;
    const auto binding=std::find_if(bindings.begin(),bindings.end(),
        [storage](const auto& entry){return entry.block_id==storage;});
    Require(binding!=bindings.end(),"resident target has no storage owner");
    const auto owner=std::find_if(plan.resident_owners.begin(),plan.resident_owners.end(),
        [&](const auto& entry){return entry.id==binding->owner_id;});
    Require(owner!=plan.resident_owners.end() && !owner->ranks.empty(),
            "resident target has no complete owner group");
    ranks.assign(owner->ranks.begin(),owner->ranks.end());
    // Decode the frozen selected pattern: fine cyclic or balanced contiguous.
    std::vector<const MpsSlicePlacement*> slices;
    for(const auto& slice:plan.mps_slices)
      if(slice.candidate && slice.block_id==storage) slices.push_back(&slice);
    Require(!slices.empty(),"resident target storage slices are incomplete");
    const auto tile=slices.front()->physical_count;
    ResidentOutputGeometry geometry{1,ranks.size(),ResidentStorageTile(*binding,shape[1],ranks.size())};
    if(plan.request.resident.balanced_outputs) {
      const auto fine=BalancedResidentOutput(*binding,shape[1],ranks.size());
      bool fine_matches=fine && fine->physical_tile==tile;
      if(fine_matches) for(std::size_t i=0;i<slices.size();++i)
        fine_matches=fine_matches && slices[i]->rank==ranks[fine->Owner(i)];
      if(fine_matches) geometry=*fine;
      else {
        auto ordinary=*binding; ordinary.physical_alignment=1;
        geometry={1,ranks.size(),ResidentStorageTile(ordinary,shape[1],ranks.size())};
      }
    }
    Require(tile==geometry.physical_tile,"resident selected physical tile is invalid");
    std::vector<std::size_t> order(ranks.size());
    for(std::size_t i=0;i<ranks.size();++i) order[i]=ranks[geometry.Owner(i)];
    std::size_t offset=0,index=0;
    for(const auto* slice:slices) {
      Require(offset<shape[1] && slice->rank==order[index%order.size()] &&
              slice->physical_begin==offset &&
              slice->physical_count==std::min(tile,shape[1]-offset),
              "resident storage slices differ from complete owner packing");
      offset+=slice->physical_count; ++index;
    }
    Require(offset==shape[1],"resident target storage slices are incomplete");
    ranks=std::move(order);
    return BuildCanonicalPersistentTensorLayoutV1(source.identity(),source.global_shape(),
        {shape[0],tile,shape[2]},{1,ranks.size(),1},id,ranks);
  }
  std::size_t tile=0,offset=0;
  for(const auto& slice:plan.mps_slices) {
    if(!slice.candidate || slice.block_id!=storage) continue;
    if(!tile) tile=slice.physical_count;
    Require(slice.physical_begin==offset && slice.physical_count<=tile,
            "noncanonical planned physical slices");
    offset+=slice.physical_count;
    ranks.push_back(slice.rank);
  }
  Require(offset==shape[1] && tile>0,"incomplete target storage slices");
  return BuildCanonicalPersistentTensorLayoutV1(source.identity(),source.global_shape(),
      {shape[0],tile,shape[2]},{1,ranks.size(),1},id,ranks);
}
}  // namespace sam::lingsheng
