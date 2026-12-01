// Included inside sam::platform by mpi_native_resident_flow.cc. Keep the
// sequential update algorithm separate from the original owner-wave path.
S MpiNativeResidentFlow::Center(const DistributedBlockMps& state)const{
  if(state.native_storage()){
    const auto storage=std::dynamic_pointer_cast<const Storage>(state.native_storage());
    Require(storage&&storage->center&&*storage->center<storage->values.size(),
            "incremental QR requires mixed-canonical center evidence");
    return *storage->center;
  }
  // Fresh product bootstrap is canonical on both sides of any block. Imported
  // general checkpoints must first establish a canonical center explicitly.
  for(const auto& b:state.bonds())
    Require(b.singular_values().size()==1&&b.singular_values()[0]==1,
            "incremental QR bootstrap requires a product state");
  return 0;
}

void MpiNativeResidentFlow::MoveCenter(std::vector<Block>& blocks,S& center,S target,S terminal_cut){
  Require(target<blocks.size()&&center<blocks.size(),"incremental center outside chain");
  while(center!=target){
    const bool rightward=center<target;const S at=center,next=rightward?center+1:center-1;
    const double started=MPI_Wtime();double qr_seconds=0,gemm_seconds=0;
    std::array<double,9> phase_times{};double mark=started;
    const auto tick=[&](S slot){const double now=MPI_Wtime();phase_times[slot]=now-mark;mark=now;};
    NativeTensorLayout layout=blocks[at].tensor.layout;
    layout.row_axes.clear();layout.column_axes.clear();
    if(rightward){for(S a=0;a+1<layout.extents.size();++a)layout.row_axes.push_back(a);layout.column_axes={layout.extents.size()-1};}
    else{layout.row_axes={0};for(S a=1;a<layout.extents.size();++a)layout.column_axes.push_back(a);}
    auto current=PrivateInput(blocks[at],blocks[at].group,layout);
    tick(0);
    const S incoming=rightward?layout.extents.back():layout.extents.front();
    const auto shape=NativeTensorMatrixShape(layout);const S keep=std::min(shape[0],shape[1]);
    NativeOrthogonalFactors factors;
    Phase(world_,[&]{if(current.group->gemm){
      auto authority=current.group->policy?current.group->policy->Activate():nullptr;
      NativeTensorStatistics stats;auto metadata=Operation(rightward?"center_qr":"center_lq",current,at,layout);
      metadata.center_move=true;metadata.center_from=at;metadata.center_to=next;
      benchmark::NativeOperationScope measured(metadata,&stats);
      const Measure elapsed(&qr_seconds);
      factors=FactorizeScalapackNativeOrthogonalConsuming(*current.group->gemm,current.tensor.matrix,
          rightward?NativeOrthogonalization::kQr:NativeOrthogonalization::kLq,options_.workspace_limit_bytes,
          options_.center_lq_route);
    }});
    tick(1);
    Block connector;
    Phase(world_,[&]{connector.id=current.id;connector.group=current.group;connector.private_storage=true;
      connector.tensor.layout={{rightward?keep:incoming,rightward?incoming:keep},{0},{1},layout.tile};
      connector.tensor.matrix=std::move(factors.triangular);
      if(rightward)current.tensor.layout.extents.back()=keep;else current.tensor.layout.extents.front()=keep;
      if(current.group->gemm)current.tensor.matrix=std::move(factors.q);
      blocks[at]=std::move(current);
    });
    tick(2);
    auto neighbor_layout=blocks[next].tensor.layout;neighbor_layout.row_axes.clear();neighbor_layout.column_axes.clear();
    if(rightward){neighbor_layout.row_axes={0};for(S a=1;a<neighbor_layout.extents.size();++a)neighbor_layout.column_axes.push_back(a);}
    else{for(S a=0;a+1<neighbor_layout.extents.size();++a)neighbor_layout.row_axes.push_back(a);neighbor_layout.column_axes={neighbor_layout.extents.size()-1};}
    bool direct_panels=false;
    if(options_.center_right_bond_panels&&!rightward&&next==target){
      auto desired=PlanScalapackNativeMpsSplitLayout(blocks[next].tensor.layout,terminal_cut,blocks[next].group->tile);
      desired.extents.back()=keep;
      const auto panel=PlanScalapackNativeRightBondPanels(blocks[next].tensor.layout,desired);
      if(panel&&panel->panels>1){neighbor_layout=blocks[next].tensor.layout;direct_panels=true;}
    }
    auto neighbor=Transfer(blocks[next],blocks[next].group,neighbor_layout);
    tick(3);
    auto connector_layout=connector.tensor.layout;connector_layout.tile=neighbor_layout.tile;
    auto routed=Transfer(connector,neighbor.group,connector_layout);
    tick(4);
    auto output_layout=neighbor_layout;if(rightward)output_layout.extents.front()=keep;else output_layout.extents.back()=keep;
    auto output=Allocate(neighbor,neighbor.group,output_layout);
    tick(5);
    Phase(world_,[&]{if(neighbor.group->gemm){
      auto authority=neighbor.group->policy?neighbor.group->policy->Activate():nullptr;
      NativeTensorStatistics stats;benchmark::NativeOperationScope measured(Operation(direct_panels?"center_contract_panels":"center_contract",neighbor,at,output_layout),&stats);
      const Measure elapsed(&gemm_seconds);
      if(direct_panels)ContractScalapackNativeRightBondPanels(*neighbor.group->gemm,
          neighbor.tensor,routed.tensor,output.tensor,neighbor.group->comm,&stats.gemm_details);
      else neighbor.group->gemm->MultiplyBoundedNoTranspose(
          rightward?routed.tensor.matrix:neighbor.tensor.matrix,
          rightward?neighbor.tensor.matrix:routed.tensor.matrix,output.tensor.matrix);
    }});
    tick(6);
    blocks[next]=std::move(output);center=next;tick(7);
    std::array<double,3> times{qr_seconds,gemm_seconds,MPI_Wtime()-started};
    Mpi(MPI_Allreduce(MPI_IN_PLACE,times.data(),3,MPI_DOUBLE,MPI_MAX,world_));
    if(!rank_)std::fprintf(stdout,"{\"schema\":\"sam.incremental-center-timing.v1\",\"layer\":%zu,\"from\":%zu,\"to\":%zu,\"qr_seconds\":%.12g,\"gemm_seconds\":%.12g,\"total_seconds\":%.12g}\n",current_layer_,at,next,times[0],times[1],times[2]);
    double local_total=0;for(S i=0;i<8;++i)local_total+=phase_times[i];phase_times[8]=local_total;
    struct {double seconds;int rank;} critical{local_total,static_cast<int>(rank_)};
    Mpi(MPI_Allreduce(MPI_IN_PLACE,&critical,1,MPI_DOUBLE_INT,MPI_MAXLOC,world_));
    Mpi(MPI_Bcast(phase_times.data(),9,MPI_DOUBLE,critical.rank,world_));
    if(!rank_)std::fprintf(stdout,"{\"schema\":\"sam.incremental-center-detail.v1\",\"layer\":%zu,\"from\":%zu,\"to\":%zu,\"direct_panels\":%s,\"critical_rank\":%d,\"input_prepare_seconds\":%.12g,\"orthogonal_phase_seconds\":%.12g,\"publish_seconds\":%.12g,\"neighbor_prepare_seconds\":%.12g,\"connector_route_seconds\":%.12g,\"output_allocate_seconds\":%.12g,\"contract_phase_seconds\":%.12g,\"finish_seconds\":%.12g,\"total_seconds\":%.12g}\n",
        current_layer_,at,next,direct_panels?"true":"false",critical.rank,phase_times[0],phase_times[1],phase_times[2],phase_times[3],phase_times[4],phase_times[5],phase_times[6],phase_times[7],phase_times[8]);
  }
}

CollectiveReplicatedRegroupReceipt MpiNativeResidentFlow::RegroupIncremental(
    DistributedBlockMps* state,const MaterializedColumnPartition& target,
    const CollectiveReplicatedRegroupOptions& options,CollectiveTransport& transport,
    const std::shared_ptr<local::MemoryLedger>& ledger){
  const double started=MPI_Wtime();current_layer_=options.layer_ordinal;
  Phase(world_,[&]{Require(state&&ledger==ledger_&&options.fixed_rank&&options.chi_max.value_or(0)>0,
      "distributed incremental QR requires strict bond-dimension retention");});
  const auto source_partition=PartitionInput(*state);const auto target_blocks=PartitionBlocks(target);
  const auto source_widths=Widths(source_partition.ordered_blocks),target_widths=Widths(target_blocks);
  const auto topology=local::BuildRegroupingPlan(source_widths,target_widths);
  S center=Center(*state);auto blocks=ReadBlocks(*state,transport);
  std::vector<NativeCoreSvdLayout> cores(blocks.size());
  for(S i=0;i<blocks.size();++i){
    for(const auto& p:options_.split_placements)if(p.source_partition==source_widths&&p.target_partition==target_widths&&p.source_block_index==i){
      cores[i]=p.core;NativeResidentBlockPlacement placement;
      placement.grid=p.core.grid;placement.tile=p.core.tile;placement.threads=p.core_threads;placement.nodes=p.core_nodes;
      Require(p.core.ranks<=blocks[i].group->owners.size(),"incremental core exceeds source owner group");
      if(p.core.parent_ranks.empty())placement.owners.assign(blocks[i].group->owners.begin(),blocks[i].group->owners.begin()+p.core.ranks);
      else for(auto r:p.core.parent_ranks)placement.owners.push_back(blocks[i].group->owners.at(r));
      const auto group=GetGroup(placement,transport);
      if(group->policy)cores[i].activate=[group]()->std::shared_ptr<void>{return std::shared_ptr<NativeContainedGroupActivation>(group->policy->Activate());};
    }
    Require(topology.source_splits()[i].refinement_segments.size()==1||options_.split_placements.empty()||cores[i].ranks,
            "incremental split has no frozen core placement");
  }
  U execution=UINT64_C(0x494e4352454d5152);Word(execution,state->state_generation());Word(execution,current_layer_);
  std::vector<RegroupSvdEvidence> evidence;
  // All cuts are visited in chain order. Each next split sees the environment
  // changed by every preceding truncation, including across owner groups.
  S index=0;
  for(S source=0;source<source_widths.size();++source){
    const auto& segments=topology.source_splits()[source].refinement_segments;
    for(S part=0;part+1<segments.size();++part,++index){
      MoveCenter(blocks,center,index,segments[part]);
      const S cut=segments[part];auto& block=blocks[index];
      const auto layout=PlanScalapackNativeMpsSplitLayout(block.tensor.layout,cut,block.group->tile);
      block=PrivateInput(block,block.group,layout);
      std::optional<NativeMpsSplitResult> split;
      Phase(world_,[&]{if(block.group->gemm){
        auto authority=block.group->policy?block.group->policy->Activate():nullptr;
        NativeTensorStatistics stats;auto metadata=Operation("incremental_split",block,evidence.size(),layout);
        metadata.core_ranks=cores[source].ranks?cores[source].ranks:block.group->owners.size();
        metadata.core_grid=cores[source].ranks?cores[source].grid:block.group->grid;
        metadata.core_tile=cores[source].ranks?cores[source].tile:block.group->tile;
        metadata.core_threads=block.group->threads;metadata.core_nodes=block.group->nodes;
        for(const auto& p:options_.split_placements)if(p.source_partition==source_widths&&p.target_partition==target_widths&&p.source_block_index==source){metadata.core_threads=p.core_threads;metadata.core_nodes=p.core_nodes;}
        benchmark::NativeOperationScope measured(metadata,&stats);
        split.emplace(SplitScalapackNativeMpsConsuming(*block.group->gemm,block.tensor,cut,nullptr,
            *options.chi_max,0,block.group->comm,options_.frame_elements,&stats,options_.workspace_limit_bytes,
            cores[source].ranks?&cores[source]:nullptr,options_.wide_svd_route,{},true));
        if(stats.used_wide_adjoint_qr)std::fprintf(stdout,"[sam.incremental_adjoint] layer=%zu ordinal=%zu shape=%zux%zu\n",current_layer_+1,evidence.size(),stats.actual_factor_m,stats.actual_factor_n);
        // Absorb S into the right center; exterior bonds remain unit connectors.
        // Normalize even when all vectors are retained, matching the local oracle.
        const double scale=split->retained_rank==split->full_rank?std::exp(-static_cast<double>(split->log_kept_norm)):1;
        const auto loc=block.group->gemm->LocalLayout(split->right.matrix.global_shape,layout.tile);
        for(S j=0;j<loc.local_columns;++j)for(S i=0;i<loc.local_rows;++i){
          const S row=(i/layout.tile*block.group->grid[0]+loc.process_row)*layout.tile+i%layout.tile;
          auto& z=split->right.matrix.data[j*split->right.matrix.leading_dimension+i];
          const double weight=split->lambda.at(row)*scale;z.real*=weight;z.imag*=weight;
          Require(std::isfinite(z.real)&&std::isfinite(z.imag),"incremental center scaling nonfinite");
        }
        measured.metadata().full_rank=split->full_rank;measured.metadata().retained_rank=split->retained_rank;
        route_bytes_+=stats.remote_sent_values*sizeof(N);
        if(const char* trace=std::getenv("SAM_BENCH_SPLIT_TIMINGS");trace&&std::strcmp(trace,"1")==0)
          std::fprintf(stdout,"{\"schema\":\"sam.native-split-timing.v1\",\"rank\":%zu,\"layer\":%zu,\"ordinal\":%zu,\"core_shape\":[%zu,%zu],\"core_ranks\":%zu,\"qr_seconds\":%.12g,\"svd_seconds\":%.12g,\"backtransform_seconds\":%.12g,\"core_route_seconds\":%.12g,\"tensor_route_seconds\":%.12g}\n",rank_,current_layer_,evidence.size(),stats.actual_core_m,stats.actual_core_n,stats.actual_core_ranks,stats.core_qr_lq_nanoseconds*1e-9,stats.core_svd_nanoseconds*1e-9,stats.core_backtransform_nanoseconds*1e-9,stats.core_route_nanoseconds*1e-9,stats.redistribution_seconds);
      }});
      const int root=Int(block.group->owners.front());std::array<U,4> info{};double discarded=0;
      if(rank_==S(root)){info={split->full_rank,split->retained_rank,U(split->tolerance_satisfied),U(split->hit_rank_cap)};discarded=split->discarded_weight;}
      Mpi(MPI_Bcast(info.data(),4,MPI_UINT64_T,root,world_));Mpi(MPI_Bcast(&discarded,1,MPI_DOUBLE,root,world_));
      Phase(world_,[&]{
        Block left,right;left.id=block.id;right.id=block.id;left.group=right.group=block.group;left.private_storage=right.private_storage=true;
        left.sites.assign(block.sites.begin(),block.sites.begin()+cut);right.sites.assign(block.sites.begin()+cut,block.sites.end());
        if(split){left.tensor=std::move(split->left);right.tensor=std::move(split->right);}
        else{auto layouts=PlanScalapackNativeMpsSplitFactorLayouts(layout,cut,S(info[1]),layout.tile);left.tensor.layout=std::move(layouts[0]);right.tensor.layout=std::move(layouts[1]);}
        block=std::move(left);blocks.insert(blocks.begin()+index+1,std::move(right));center=index+1;
        RegroupSvdEvidence record{evidence.size(),S(info[0]),S(info[1]),discarded,bool(info[2]),bool(info[3]),0,0,0,0,false};
        U h=UINT64_C(14695981039346656037),bits=0;std::memcpy(&bits,&discarded,sizeof(bits));
        for(auto word:{U(record.event_index),info[0],info[1],bits,info[2],info[3]})Word(h,word);
        record.fingerprint=h?h:1;Word(execution,record.fingerprint);evidence.push_back(record);
      });
    }
    ++index;
  }
  std::vector<Block> outputs;S target_center=0;
  for(S t=0;t<topology.target_merges().size();++t){
    const auto& merge=topology.target_merges()[t];const S begin=merge.refinement_begin,end=begin+merge.refinement_count;
    if(begin<=center&&center<end)target_center=t;
    Block target_block;target_block.id=target_blocks[t].block_id;target_block.sites=target_blocks[t].physical_site_ids;
    target_block.tensor.layout.extents={blocks[begin].tensor.layout.extents.front()};
    target_block.tensor.layout.extents.insert(target_block.tensor.layout.extents.end(),target_block.sites.size(),2);
    target_block.tensor.layout.extents.push_back(blocks[end-1].tensor.layout.extents.back());
    const auto placement=Placement(target_blocks,target_block.id,target_block.tensor.layout);
    target_block.group=GetGroup(placement,transport);target_block.tensor.layout.tile=placement.tile;
    target_block.tensor.layout.row_axes={0};for(S a=1;a<target_block.tensor.layout.extents.size();++a)target_block.tensor.layout.column_axes.push_back(a);
    const auto final_layout=NextLayout(target_block,current_layer_,target_blocks);
    auto left_layout=blocks[begin].tensor.layout;left_layout.tile=placement.tile;left_layout.row_axes.clear();left_layout.column_axes={left_layout.extents.size()-1};
    for(S a=0;a+1<left_layout.extents.size();++a)left_layout.row_axes.push_back(a);
    auto current=merge.refinement_count==1?Transfer(blocks[begin],target_block.group,final_layout):PrivateInput(blocks[begin],target_block.group,left_layout);blocks[begin].tensor={};
    for(S b=begin+1;b<end;++b){
      auto right_layout=blocks[b].tensor.layout;right_layout.tile=placement.tile;right_layout.row_axes={0};right_layout.column_axes.clear();
      for(S a=1;a<right_layout.extents.size();++a)right_layout.column_axes.push_back(a);
      auto right=Transfer(blocks[b],target_block.group,right_layout);
      auto next=final_layout;
      if(b+1<end){next.extents={current.tensor.layout.extents.front()};next.extents.insert(next.extents.end(),current.sites.size()+right.sites.size(),2);next.extents.push_back(right.tensor.layout.extents.back());next.row_axes.clear();for(S a=0;a+1<next.extents.size();++a)next.row_axes.push_back(a);next.column_axes={next.extents.size()-1};}
      Phase(world_,[&]{if(current.group->gemm){
        auto authority=current.group->policy?current.group->policy->Activate():nullptr;
        LeasedBuffer<double> ones(ledger_,current.tensor.layout.extents.back());std::fill(ones.begin(),ones.end(),1.0);
        NativeTensorStatistics stats;benchmark::NativeOperationScope measured(Operation("incremental_merge",current,t,next),&stats);
        current.tensor=MergeScalapackNativeMpsConsuming(*current.group->gemm,current.tensor,ones.values(),right.tensor,next,current.group->comm,options_.frame_elements,&stats);
      }});
      if(!current.group->gemm)current.tensor.layout=next;
      current.sites.insert(current.sites.end(),right.sites.begin(),right.sites.end());blocks[b].tensor={};
    }
    current.id=target_block.id;current.sites=target_block.sites;outputs.push_back(std::move(current));
  }
  auto storage=Seal(std::move(outputs),execution,target_center);
  std::vector<LeasedDistributedSchmidtBondInput> bonds;std::optional<DistributedNativeStateTransaction> transaction;
  auto successor=source_partition;
  Phase(world_,[&]{
    for(S b=0;b+1<storage->values.size();++b){LeasedBuffer<double> ones(ledger_,storage->values[b].tensor.layout.extents.back());std::fill(ones.begin(),ones.end(),1.0);bonds.push_back({storage->values[b].id,storage->values[b+1].id,std::move(ones)});}
    Require(successor.partition_generation!=UINT64_MAX,"incremental partition generation overflow");++successor.partition_generation;successor.ordered_blocks=target_blocks;
    successor.partition_fingerprint=ComputeDistributedBootstrapPartitionFingerprint(successor.source_circuit_fingerprint,successor.partition_generation,target_blocks);
    transaction.emplace(BuildDistributedNativeStateTransaction(*state,NativeStateTransition::kRegroup,successor,storage,std::move(bonds),execution?execution:1,ledger_));
  });
  CommitDistributedNativeStateTransaction(state,std::move(*transaction),transport,execution?execution:1);
  double seconds=MPI_Wtime()-started;Mpi(MPI_Allreduce(MPI_IN_PLACE,&seconds,1,MPI_DOUBLE,MPI_MAX,world_));
  if(!rank_)std::fprintf(stdout,"[native-incremental-regroup] layer=%zu splits=%zu center=%zu seconds=%.6f\n",current_layer_+1,evidence.size(),target_center,seconds);
  return {"native-incremental-qr-pzgesvd-v1",source_partition.partition_fingerprint,successor.partition_fingerprint,options.memory_bytes_per_rank,std::move(evidence),RegroupPreflightUpperBoundKind::kHardTotalBudgetCeiling};
}
