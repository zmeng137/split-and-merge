measurement::TransferBackendStatistics GroupAccumulatedStatistics(
    measurement::TransferBackendStatistics stats_,const measurement::TransferBackendStatistics& value){
  stats_.suffix_cache_builds+=value.suffix_cache_builds;
  stats_.initial_distribution_builds+=value.initial_distribution_builds;
  stats_.initial_distribution_hits+=value.initial_distribution_hits;
  stats_.suffix_cache_hits+=value.suffix_cache_hits;
  stats_.suffix_cache_evictions+=value.suffix_cache_evictions;
  stats_.suffix_cache_skips+=value.suffix_cache_skips;
  stats_.suffix_cache_dots+=value.suffix_cache_dots;
  stats_.spin_prefix_batches+=value.spin_prefix_batches;
  stats_.spin_prefix_sites+=value.spin_prefix_sites;
  stats_.spin_prefix_source_imports+=value.spin_prefix_source_imports;
  stats_.spin_prefix_source_reuses+=value.spin_prefix_source_reuses;
  stats_.spin_prefix_products+=value.spin_prefix_products;
  stats_.ready_group_waves+=value.ready_group_waves;
  stats_.ready_group_jobs+=value.ready_group_jobs;
  stats_.ready_group_maximum=std::max(stats_.ready_group_maximum,value.ready_group_maximum);
  stats_.ready_group_admission_skips+=value.ready_group_admission_skips;
  stats_.ready_group_source_values+=value.ready_group_source_values;
  stats_.ready_group_source_reuses+=value.ready_group_source_reuses;
  stats_.ready_group_compute_seconds+=value.ready_group_compute_seconds;
  stats_.ready_group_wait_seconds+=value.ready_group_wait_seconds;
  stats_.pzgemm_calls+=value.pzgemm_calls;
  stats_.panels+=value.panels;
  stats_.imported_values+=value.imported_values;
  stats_.remote_sent_bytes+=value.remote_sent_bytes;
  stats_.layout_changes+=value.layout_changes;
  stats_.route_frames+=value.route_frames;
  stats_.redistribution_frames+=value.redistribution_frames;
  stats_.scatter_route_frames+=value.scatter_route_frames;
  stats_.gather_route_frames+=value.gather_route_frames;
  stats_.route_workspace_reuses+=value.route_workspace_reuses;
  stats_.agreement_seconds+=value.agreement_seconds;
  stats_.route_metadata_seconds+=value.route_metadata_seconds;
  stats_.route_pack_local_seconds+=value.route_pack_local_seconds;
  stats_.route_payload_seconds+=value.route_payload_seconds;
  stats_.route_apply_seconds+=value.route_apply_seconds;
  stats_.route_allocation_seconds+=value.route_allocation_seconds;
  stats_.redistribution_mapping_seconds+=value.redistribution_mapping_seconds;
  stats_.redistribution_setup_seconds+=value.redistribution_setup_seconds;
  stats_.redistribution_send_pack_seconds+=value.redistribution_send_pack_seconds;
  stats_.redistribution_receive_apply_seconds+=value.redistribution_receive_apply_seconds;
  stats_.redistribution_agreement_seconds+=value.redistribution_agreement_seconds;
  stats_.redistribution_agreement_calls+=value.redistribution_agreement_calls;
  stats_.agreement_calls+=value.agreement_calls;
  stats_.probability_route_plans+=value.probability_route_plans;
  stats_.probability_route_calls+=value.probability_route_calls;
  stats_.probability_route_bytes+=value.probability_route_bytes;
  stats_.probability_route_pack_seconds+=value.probability_route_pack_seconds;
  stats_.probability_route_seconds+=value.probability_route_seconds;
  stats_.boundary_imports+=value.boundary_imports;
  stats_.boundary_exports+=value.boundary_exports;
  stats_.shared_input_reuses+=value.shared_input_reuses;
  stats_.shared_environment_reuses+=value.shared_environment_reuses;
  stats_.shared_gemm_reuses+=value.shared_gemm_reuses;
  stats_.local_routed_values+=value.local_routed_values;
  stats_.paired_panel_reuses+=value.paired_panel_reuses;
  stats_.selected_prefix_rows+=value.selected_prefix_rows;
  stats_.streamed_weight_panels+=value.streamed_weight_panels;
  stats_.peak_weight_panel_values=std::max(stats_.peak_weight_panel_values,value.peak_weight_panel_values);
  stats_.pack_seconds+=value.pack_seconds;
  stats_.kernel_seconds+=value.kernel_seconds;
  stats_.communication_seconds+=value.communication_seconds;
  stats_.distributed_cdf_panels+=value.distributed_cdf_panels;
  stats_.shared_prefix_rows+=value.shared_prefix_rows;
  stats_.cdf_threads_max=std::max(stats_.cdf_threads_max,value.cdf_threads_max);
  stats_.probability_reduce_calls+=value.probability_reduce_calls;
  stats_.probability_reduce_values+=value.probability_reduce_values;
  stats_.cdf_seconds+=value.cdf_seconds;
  stats_.probability_buffer_seconds+=value.probability_buffer_seconds;
  stats_.probability_reduce_seconds+=value.probability_reduce_seconds;
  stats_.fused_closure_queries+=value.fused_closure_queries;
  stats_.shared_right_gemm_reuses+=value.shared_right_gemm_reuses;
  stats_.local_dot_calls+=value.local_dot_calls;
  stats_.local_dot_batches+=value.local_dot_batches;
  stats_.local_contraction_seconds+=value.local_contraction_seconds;
  stats_.panel_source_reuses+=value.panel_source_reuses;
  stats_.local_panel_views+=value.local_panel_views;
  stats_.peer_panel_exchanges+=value.peer_panel_exchanges;
  stats_.peer_panel_reuses+=value.peer_panel_reuses;
  stats_.peer_panel_bytes+=value.peer_panel_bytes;
  stats_.deferred_local_groups+=value.deferred_local_groups;
  stats_.peer_panel_seconds+=value.peer_panel_seconds;
  stats_.panel_permutation_plans+=value.panel_permutation_plans;
  stats_.peer_panel_pack_seconds+=value.peer_panel_pack_seconds;
  stats_.closed_cache_batches+=value.closed_cache_batches;
  stats_.closed_cache_local_values+=value.closed_cache_local_values;
  stats_.closed_cache_groups+=value.closed_cache_groups;
  stats_.terminal_cache_batches+=value.terminal_cache_batches;
  stats_.terminal_cache_imports+=value.terminal_cache_imports;
  stats_.terminal_cache_hits+=value.terminal_cache_hits;
  stats_.terminal_cache_local_values+=value.terminal_cache_local_values;
  stats_.terminal_cache_groups+=value.terminal_cache_groups;
  stats_.terminal_cache_evictions+=value.terminal_cache_evictions;
  stats_.gemm_preparation_seconds+=value.gemm_preparation_seconds;
  stats_.gemm_protocol_seconds+=value.gemm_protocol_seconds;
  stats_.gemm_finite_seconds+=value.gemm_finite_seconds;
  stats_.gemm_library_seconds+=value.gemm_library_seconds;
  stats_.gemm_protocol_collectives+=value.gemm_protocol_collectives;
  stats_.gemm_finite_collectives+=value.gemm_finite_collectives;
  return stats_;
}
void Backend::AccumulateGroupStatistics(const measurement::TransferBackendStatistics& value){
  stats_=GroupAccumulatedStatistics(stats_,value);
}
void Backend::ContractReadyBatches(const std::vector<measurement::TransferReadyBatch>& jobs,
    measurement::TransferReadyResult& output){
  Phase(comm_,[&]{Need(output.size()==jobs.size(),"measurement ready output size differs");});
  // Scope-long suffixes stay in the parent domain. Independent remaining
  // jobs retain normal subgroup scheduling, including mixed ready frontiers.
  bool reusable_closure=false;
  Phase(comm_,[&]{for(const auto& job:jobs)if(!job.close.empty()&&
      std::find(job.close.begin(),job.close.end(),false)==job.close.end()&&
      (SuffixPlanned(job.block,job.queries)||SuffixPlanned(job.block,job.queries,false)))reusable_closure=true;});
  if(reusable_closure){
    std::vector<measurement::TransferReadyBatch> remaining;std::vector<S> positions;
    measurement::TransferReadyResult values;std::optional<local::MemoryReservation> metadata;
    Phase(comm_,[&]{S bytes=Mul(jobs.size(),sizeof(measurement::TransferReadyBatch)+sizeof(S)+sizeof(std::vector<std::vector<C>>));
      for(const auto& job:jobs)bytes=Add(bytes,Mul(job.queries.size(),4*sizeof(S)));
      metadata.emplace(ledger_->ReserveWorkspace(bytes));remaining.reserve(jobs.size());positions.reserve(jobs.size());
    });
    for(S j=0;j<jobs.size();++j){const auto& job=jobs[j];
      if(!job.close.empty()&&std::find(job.close.begin(),job.close.end(),false)==job.close.end()&&
          (SuffixPlanned(job.block,job.queries)||SuffixPlanned(job.block,job.queries,false))){
        output[j]=ContractBlockImpl(job.block,job.owner,job.queries,job.left,job.batch_begin,job.query_ids,job.close,job.right);
        RecordFixedGraphBatchComplete(job.queries.size());
      }else Phase(comm_,[&]{remaining.push_back(job);positions.push_back(j);});
    }
    if(!remaining.empty()){
      Phase(comm_,[&]{values.resize(remaining.size());});ContractReadyBatches(remaining,values);
      Phase(comm_,[&]{for(S i=0;i<positions.size();++i)output[positions[i]]=std::move(values[i]);});
    }
    return;
  }
  if(jobs.size()>1&&TryContractReadyGroups(jobs,output)){for(const auto& job:jobs)RecordFixedGraphBatchComplete(job.queries.size());return;}
  const auto split_scalar=[&]()->bool{
    if(group_source_||jobs.size()!=1||world_<2||
        state_.partition_identity()->ordered_blocks().size()<2)return false;
    const auto& job=jobs.front();bool eligible=true;S left_extent=0,right_extent=0,physical=0,sites_count=0;
    Phase(comm_,[&]{
      const auto& block=state_.partition_identity()->ordered_blocks().at(job.block);
      sites_count=block.physical_site_ids.size();
      if(state_.native_storage()){const auto& shape=state_.native_storage()->blocks().at(job.block).canonical_shape;
        left_extent=shape[0];physical=shape[1];right_extent=shape[2];}
      else{const auto it=std::find_if(state_.manifest().begin(),state_.manifest().end(),
          [&](const auto& shard){return shard.block_id()==block.block_id;});
        Need(it!=state_.manifest().end(),"measurement scalar group block absent");const auto& shape=it->global_shape().extents();
        left_extent=shape[0];physical=shape[1];right_extent=shape[2];}
      eligible=left_extent==1&&job.queries.size()==job.left.size()&&job.queries.size()==job.query_ids.size()&&
          (job.close.empty()||(job.close.size()==job.queries.size()&&
              std::find(job.close.begin(),job.close.end(),true)==job.close.end()));
    });
    if(!eligible)return false;
    const S bytes=Add(Mul(job.queries.size(),S{128}),Add(Mul(world_,S{512}),Mul(sites_count,4*sizeof(S))));
    int fits=FixedAvailableBytes()>=Add(bytes,safety)?1:0,all=0;
    Mpi(MPI_Allreduce(&fits,&all,1,MPI_INT,MPI_MIN,comm_));
    if(!all){++stats_.ready_group_admission_skips;return false;}
    std::optional<local::MemoryReservation> memory;
    std::vector<S> site_for_query,site_bundles,site_modes;
    bool identity=false;
    Phase(comm_,[&]{memory.emplace(ledger_->ReserveWorkspace(bytes));
      site_for_query.assign(job.queries.size(),sites_count);site_bundles.assign(sites_count,sites_count);site_modes.assign(sites_count,0);
      const auto& sites=state_.partition_identity()->ordered_blocks().at(job.block).physical_site_ids;
      for(S q=0;q<job.queries.size();++q){
        if(!job.queries[q]||!job.left[q]||job.queries[q]->kind!=Query::Kind::kExpectation){eligible=false;break;}
        S count=0;
        for(const auto& action:job.queries[q]->operators){
          if(action.op==measurement::LocalSpinOp::kIdentity)continue;
          const auto found=std::find(sites.begin(),sites.end(),action.site_id);
          if(found==sites.end())continue;
          site_for_query[q]=S(found-sites.begin());++count;
          site_modes[site_for_query[q]]|=action.op==measurement::LocalSpinOp::kSx?1:
              action.op==measurement::LocalSpinOp::kSy?2:4;
        }
        if(count>1){eligible=false;break;}
        if(count)site_bundles[site_for_query[q]]=0;else identity=true;
      }
      for(S mode:site_modes)if(mode&&mode!=7)eligible=false;
    });
    if(!eligible)return false;
    S bundles=0;for(auto& slot:site_bundles)if(slot==0)slot=bundles++;
    int whole_fits=0,whole_admitted=0;
    Phase(comm_,[&]{whole_fits=SpinSourceFits(job.block,physical,right_extent,
        KernelTile({1,world_},right_extent,right_extent,physical),false);});
    Mpi(MPI_Allreduce(&whole_fits,&whole_admitted,1,MPI_INT,MPI_MIN,comm_));
    std::vector<std::pair<long double,S>> plans;
    Phase(comm_,[&]{
      const S maximum=std::min(world_,bundles);plans.reserve(maximum);
      // Known-shape communication/tiling proxy, not a measured runtime model.
      // Count each group's repeated G and the actual site D0/C products, plus
      // its extra raw source copy. Evaluate unequal and empty-tile grids too.
      const S whole_halves=2*(bundles+1);
      const auto whole_grid=SpinGrid(right_extent,physical,world_,whole_halves);
      const long double baseline=whole_admitted?
          SpinGridCost(right_extent,physical,world_,whole_halves,whole_grid):
          (3*static_cast<long double>(bundles)+S(identity))*
              (GridCost(right_extent,right_extent,physical,Grid(right_extent,right_extent,physical))+
               static_cast<long double>(physical)*right_extent*right_extent/world_);
      for(S groups=2;groups<=maximum;++groups){long double cost=0;
        for(S g=0;g<groups;++g){const S n=world_/groups+(g<world_%groups?1:0);
          const S work=bundles/groups+(g<bundles%groups?1:0);
          const S halves=2*(work+1);
          const long double candidate=SpinGridCost(right_extent,physical,n,halves,
              SpinGrid(right_extent,physical,n,halves))+
              static_cast<long double>(physical)*right_extent/n;
          cost=std::max(cost,candidate);
        }
        if(cost<=baseline*.8L)plans.emplace_back(cost,groups);
      }
      std::sort(plans.begin(),plans.end());
    });
    for(const auto& plan:plans){const S groups=plan.second;
      std::vector<measurement::TransferReadyBatch> split;
      std::vector<std::vector<S>> slots;
      measurement::TransferReadyResult values;
      Phase(comm_,[&]{split.resize(groups);slots.resize(groups);values.resize(groups);
        for(S g=0;g<groups;++g){split[g].job_id=job.job_id;split[g].block=job.block;split[g].owner=job.owner;
          split[g].batch_begin=job.batch_begin;split[g].right=job.right;}
        for(S q=0;q<job.queries.size();++q){const S group=site_for_query[q]==sites_count?0:site_bundles[site_for_query[q]]%groups;
          auto& part=split[group];part.queries.push_back(job.queries[q]);part.left.push_back(job.left[q]);
          part.query_ids.push_back(job.query_ids[q]);if(!job.close.empty())part.close.push_back(job.close[q]);slots[group].push_back(q);}
      });
      if(TryContractReadyGroups(split,values)){
        Phase(comm_,[&]{output[0].resize(job.queries.size());
          for(S g=0;g<groups;++g){Need(values[g].size()==slots[g].size(),"measurement split result count differs");
            for(S q=0;q<slots[g].size();++q)output[0][slots[g][q]]=std::move(values[g][q]);}
        });return true;
      }
    }
    return false;
  };
  if(split_scalar()){for(const auto& job:jobs)RecordFixedGraphBatchComplete(job.queries.size());return;}
  measurement::TransferBackend::ContractReadyBatches(jobs,output);
}

// A group borrows complete original block ownership where possible, otherwise
// owns one admitted weighted block cache. Numerical contraction is unchanged.
bool Backend::TryContractReadyGroups(const std::vector<measurement::TransferReadyBatch>& original_jobs,
    measurement::TransferReadyResult& caller_output){
  Phase(comm_,[&]{Need(caller_output.size()==original_jobs.size(),"measurement ready output size differs");});
  if(group_source_||original_jobs.size()<2||original_jobs.size()>world_||
      state_.partition_identity()->ordered_blocks().size()<2)return false;
  S groups=original_jobs.size();
  std::vector<measurement::TransferReadyBatch> jobs;
  std::vector<std::vector<S>> members;
  MeasurementReadyPlan plan;
  std::vector<MeasurementReadyWork> work;
  std::vector<double> costs;
  const auto group_begin=[&](S g){return plan.ranks[g].front();};
  const auto group_size=[&](S g){return plan.ranks[g].size();};
  S own=0,own_rank=0,own_size=0;
  struct GroupLifetime {
    MPI_Comm comm=MPI_COMM_NULL;
    std::unique_ptr<Backend> backend;
    ~GroupLifetime(){backend.reset();if(comm!=MPI_COMM_NULL)MPI_Comm_free(&comm);}
  } runtime;
  std::vector<Shape> shapes;
  measurement::TransferReadyResult output;
  std::optional<local::MemoryReservation> metadata_memory,boundary_memory;
  Tensor source;
  std::vector<std::vector<C>> local_left,local_output;
  std::vector<const std::vector<C>*> left_refs;
  std::vector<C> local_right;
  MeasurementGroupSource source_view;
  S source_values=0,source_tile=1,boundary_bytes=0,minimum=0;
  int admitted=1,all_admitted=0;
  S control_bytes=0;
  Phase(comm_,[&]{S largest=0;for(const auto& job:original_jobs)largest=std::max(largest,job.queries.size());
    S queries=0;for(const auto& job:original_jobs)queries=Add(queries,job.queries.size());
    control_bytes=Add(Add(Add(Mul(groups,Add(Mul(world_,S{64}),S{512})),Mul(world_,S{512})),
        Mul(largest,S{256})),Mul(queries,2*sizeof(std::vector<C>)+S{128}));
    // Charge tentative copies, candidate plans, scatter maps and query-vector
    // growth before allocating any of the optional coalescing metadata.
    control_bytes=Add(control_bytes,Mul(groups,4*sizeof(measurement::TransferReadyBatch)+S{512}));
    admitted=FixedAvailableBytes()>=Add(control_bytes,safety)?1:0;
  });
  Mpi(MPI_Allreduce(&admitted,&all_admitted,1,MPI_INT,MPI_MIN,comm_));
  if(!all_admitted){++stats_.ready_group_admission_skips;return false;}
  Phase(comm_,[&]{metadata_memory.emplace(ledger_->ReserveWorkspace(control_bytes));jobs=original_jobs;});
  // This is an optional numerical cache. Decline collectively before changing
  // communicators or publishing output when its checked floor does not fit.
  Phase(comm_,[&]{
    shapes.reserve(jobs.size());work.resize(groups);costs.resize(Mul(groups,S{7}));
    for(const auto& job:jobs){
      Need(job.owner<world_&&!job.queries.empty()&&job.queries.size()==job.left.size()&&
          job.queries.size()==job.query_ids.size()&&
          (job.close.empty()||job.close.size()==job.queries.size()),"measurement ready job shape differs");
      const auto& blocks=state_.partition_identity()->ordered_blocks();
      Need(job.block<blocks.size(),"measurement ready block outside state");
      const S id=blocks[job.block].block_id;Shape s{};
      if(state_.native_storage()){const auto& b=state_.native_storage()->blocks().at(job.block);
        s={b.canonical_shape[0],b.canonical_shape[1],b.canonical_shape[2],id};
      }else{const auto it=std::find_if(state_.manifest().begin(),state_.manifest().end(),
          [&](const auto& shard){return shard.block_id()==id;});
        Need(it!=state_.manifest().end(),"measurement ready source block missing");
        const auto& e=it->global_shape().extents();Need(e.size()==3,"measurement ready source axes differ");s={e[0],e[1],e[2],id};}
      Need(s.l&&s.d&&s.r,"measurement ready source shape is empty");shapes.push_back(s);
      for(S q=0;q<job.queries.size();++q){
        Need(job.queries[q]&&job.left[q],"measurement ready input is null");
        const S width=job.queries[q]->kind==Query::Kind::kExpectation?Mul(s.l,s.l):s.l;
        Need(rank_!=job.owner||job.left[q]->size()==width,"measurement ready input width differs");
      }
    }
    // Preserve the existing scope-long terminal cache. A per-wave subgroup
    // cache would reread that terminal block for every graph batch.
    for(const auto& s:shapes)if(s.r==1)admitted=0;
  });
  if(!admitted){++stats_.ready_group_admission_skips;return false;}
  Phase(comm_,[&]{
    for(S g=0;g<groups;++g){const auto& job=jobs[g];const auto s=shapes[g];
      auto& owners=work[g].source_ranks;
      if(state_.native_storage())owners=state_.native_storage()->blocks()[job.block].world_rank_by_grid_slot;
      else for(const auto& shard:state_.manifest())if(shard.block_id()==s.id&&
          std::find(owners.begin(),owners.end(),shard.owner_rank())==owners.end())owners.push_back(shard.owner_rank());
      std::sort(owners.begin(),owners.end());owners.erase(std::unique(owners.begin(),owners.end()),owners.end());
      if(rank_!=job.owner)continue;
      S compatible=g;
      for(S p=0;p<g;++p)if(jobs[p].block==job.block&&jobs[p].owner==job.owner&&jobs[p].right==job.right){
        compatible=p;break;
      }
      costs[groups+g]=static_cast<double>(compatible+1);
      // Estimate products, not merely query count: one L*A per shared parent,
      // one A^H*(L*A) per distinct propagated action; scalar closures use dots
      // and, when present, one shared right multiply. Coefficients cost no GEMM.
      std::vector<PhysicalAction> actions(job.queries.size());
      for(S q=0;q<actions.size();++q)if(job.queries[q]->kind==Query::Kind::kExpectation)
        actions[q]=Compile(job.block,job.queries[q]->operators);
      long double estimate=static_cast<long double>(s.d)*s.l*s.r;
      S parents=0,propagated=0,right_products=0,dots=0;
      bool expectations=true,all_closed=true;
      for(S q=0;q<actions.size();++q){
        if(job.queries[q]->kind!=Query::Kind::kExpectation){expectations=false;estimate+=static_cast<long double>(s.l)*s.r;continue;}
        const bool closed=!job.close.empty()&&job.close[q];
        all_closed&=closed;
        bool parent=false,output_seen=false,right_seen=false;
        for(S p=0;p<q;++p)if(job.queries[p]->kind==Query::Kind::kExpectation&&
            (s.l==1||job.left[p]==job.left[q])){
          parent=true;const bool other_closed=!job.close.empty()&&job.close[p];
          right_seen|=other_closed;
          output_seen|=closed==other_closed&&actions[p].flip==actions[q].flip&&actions[p].sign==actions[q].sign;
        }
        if(s.l>1&&!parent){estimate+=static_cast<long double>(s.d)*s.l*s.r*s.l;++parents;}
        if(closed){
          if(job.right&&!right_seen){estimate+=static_cast<long double>(s.d)*s.l*s.r*s.r;++right_products;}
          if(!output_seen){estimate+=static_cast<long double>(s.d)*s.l*s.r;++dots;}
        }else if(!output_seen){estimate+=static_cast<long double>(s.d)*s.l*s.r*s.r;++propagated;}
      }
      costs[g]=static_cast<double>(estimate);
      costs[2*groups+g]=static_cast<double>(parents);
      costs[3*groups+g]=static_cast<double>(propagated);
      costs[4*groups+g]=static_cast<double>(right_products);
      costs[5*groups+g]=static_cast<double>(dots);
      costs[6*groups+g]=expectations&&s.l>1&&!(all_closed&&parents==1)?1:0;
      Need(std::isfinite(costs[g])&&costs[g]>0,"measurement ready work estimate is invalid");
    }
  });
  // Alias identity is authoritative only on the parent owner. This one small
  // reduction is outside all numerical panel loops.
  Mpi(MPI_Allreduce(MPI_IN_PLACE,costs.data(),Int(costs.size()),MPI_DOUBLE,MPI_SUM,comm_));
  std::vector<MeasurementReadyWork> original_work;
  std::vector<Shape> original_shapes;
  Phase(comm_,[&]{
    std::vector<S> compatible(groups),values(groups);
    std::vector<MeasurementReadyGeometry> geometry(groups);
    for(S g=0;g<groups;++g){work[g].work=costs[g];
      Need(costs[groups+g]>=1&&costs[groups+g]<=double(groups),"measurement ready compatibility key differs");
      // The guard leaves scalar-prefix, amplitude and shared-closure/cache
      // paths intact, including their original rank assignments.
      compatible[g]=S(costs[groups+g])-1;
      values[g]=Mul(Mul(shapes[g].l,shapes[g].d),shapes[g].r);
      geometry[g]={shapes[g].l,shapes[g].d,shapes[g].r,jobs[g].queries.size(),
          S(costs[2*groups+g]),S(costs[3*groups+g]),S(costs[4*groups+g]),
          S(costs[5*groups+g]),costs[6*groups+g]!=0};
    }
    original_work=work;original_shapes=shapes;
    const auto grid_cost=[&](std::array<S,3> matrix,S ranks,std::array<S,3> selection){
      std::array<S,2> best{1,ranks};
      long double minimum=GridCost(selection[0],selection[1],selection[2],best);
      // Match Grid's strict tie break without changing that shared function.
      for(S rows=2;rows<=ranks;++rows)if(ranks%rows==0){
        const std::array<S,2> grid{rows,ranks/rows};
        const auto cost=GridCost(selection[0],selection[1],selection[2],grid);
        if(cost<minimum){minimum=cost;best=grid;}
      }
      return GridCost(matrix[0],matrix[1],matrix[2],best);
    };
    members=CoalesceMeasurementReadyJobs(work,compatible,values,world_,
        [&](const auto& before,const auto& before_plan,const auto& after,const auto& after_plan){
          return PreservesMeasurementReadyGeometry(geometry,before,before_plan,after,after_plan,grid_cost);
        });
  });
  const auto assemble=[&]{
    groups=members.size();jobs.clear();work.clear();shapes.clear();costs.resize(groups);
    for(S g=0;g<groups;++g){const S first=members[g].front();
      auto combined=original_jobs[first];auto combined_work=original_work[first];
      if(members[g].size()>1){
        combined.close.resize(combined.queries.size(),false);
        for(S k=1;k<members[g].size();++k){const S index=members[g][k];const auto& next=original_jobs[index];
          combined.queries.insert(combined.queries.end(),next.queries.begin(),next.queries.end());
          combined.left.insert(combined.left.end(),next.left.begin(),next.left.end());
          combined.query_ids.insert(combined.query_ids.end(),next.query_ids.begin(),next.query_ids.end());
          for(S q=0;q<next.queries.size();++q)combined.close.push_back(!next.close.empty()&&next.close[q]);
          combined_work.work+=original_work[index].work;
        }
      }
      jobs.push_back(std::move(combined));work.push_back(std::move(combined_work));
      shapes.push_back(original_shapes[first]);costs[g]=work.back().work;
    }
  };
  Phase(comm_,assemble);
  for(;;){
  Phase(comm_,[&]{
    plan=PlanMeasurementReadyGroups(work,world_);
    own=plan.group_by_rank[rank_];own_rank=plan.local_by_rank[rank_];own_size=group_size(own);
    const auto& job=jobs[own];const auto s=shapes[own];const S q=job.queries.size();
    if(s.d>S(INT_MAX)||s.l>S(INT_MAX)/s.r){admitted=0;return;}
    const S columns=Mul(s.l,s.r);
    source_tile=KernelTile({1,own_size},columns,columns,s.d);
    source_values=plan.borrow_source[own]?0:Mul(s.d,LocalCount(columns,source_tile,own_rank,own_size));
    // Leader copies preserve parent aliases. The upper bound charges even
    // duplicate parents, plus right boundary and vector/table metadata.
    boundary_bytes=Add(Mul(q,Add(3*sizeof(std::vector<C>),3*sizeof(S))),
        own_rank==0?Mul(sizeof(C),Add(Mul(q,Mul(s.l,s.l)),job.right?Mul(s.r,s.r):0)):0);
    const S cache=Mul(sizeof(C),source_values);
    const S tables=Mul(q,Add(QueryCache(s.l,s.r),4*sizeof(Tensor)+8*sizeof(S)+4*sizeof(C)));
    const S numerical=Add(Add(Base(s.l,s.r),tables),
        Add(Mul(1024,Mul(s.l,s.r)),Mul(256,Mul(q,Add(s.l,s.r)))));
    const S cursor=plan.borrow_source[own]&&state_.native_storage()?
        NativeMeasurementPanelPlan::MetadataBytes(state_.native_storage()->blocks()[job.block]):0;
    minimum=Add(Add(cache,boundary_bytes),Add(Add(numerical,cursor),safety*4));
    const auto h=Headroom();S bytes=std::min(h.available_workspace_bytes,h.available_resident_bytes);
    if(h.available_total_bytes)bytes=std::min(bytes,*h.available_total_bytes);
    admitted=bytes>=minimum?1:0;
  });
  Mpi(MPI_Allreduce(&admitted,&all_admitted,1,MPI_INT,MPI_MIN,comm_));
  if(all_admitted)break;
  ++stats_.ready_group_admission_skips;
  if(groups==original_jobs.size())return false;
  // A paired boundary/query workspace can be larger than the original one.
  // Retry the original weighted schedule before falling back to parent work.
  Phase(comm_,[&]{members.resize(original_jobs.size());
    for(S g=0;g<members.size();++g)members[g]={g};
    assemble();
  });
  }
  ++ready_wave_id_;
  Phase(comm_,[&]{
    boundary_memory.emplace(ledger_->ReserveWorkspace(boundary_bytes));
    local_left.resize(jobs[own].queries.size());left_refs.resize(local_left.size());
    for(S q=0;q<left_refs.size();++q)left_refs[q]=&local_left[q];
  });
  Mpi(MPI_Comm_split(comm_,Int(own),Int(own_rank),&runtime.comm));
  Phase(comm_,[&]{Mpi(MPI_Comm_set_errhandler(runtime.comm,MPI_ERRORS_RETURN));
    runtime.backend=std::make_unique<Backend>(runtime.comm,state_,ledger_,threads_,measurement::TransferProgressSink{});
    runtime.backend->group_source_=&source_view;
  });
  Phase(comm_,[&]{auto& worker=*runtime.backend;worker.Initialize(true);
    if(plan.borrow_source[own]){
      source_view={jobs[own].block,shapes[own].l,own_rank,own_size,0,nullptr,false,true};
      return;
    }
    auto& session=worker.Session({1,own_size});const auto s=shapes[own];
    NativeTensorLayout layout;worker.Phase(runtime.comm,[&]{layout={{s.l,s.d,s.r},{1},{0,2},source_tile};});
    source=worker.Allocate(session,layout);
    source_view={jobs[own].block,s.l,own_rank,own_size,LocalCount(Mul(s.l,s.r),source_tile,own_rank,own_size),&source,true};
  });
  // Source ownership remains world ownership. Every source route is drained
  // before any group enters its independent numerical phase.
  for(S g=0;g<groups;++g){
    const auto& job=jobs[g];const auto s=shapes[g];const S total=Mul(Mul(s.l,s.d),s.r);
    const S first=group_begin(g),n=group_size(g),columns=Mul(s.l,s.r),tile=KernelTile({1,n},columns,columns,s.d);S local_count=0;
    // Source distribution executes in the parent communicator. Preserve that
    // communicator's rank/size; join its destination's compute records by
    // (ready_wave_id, ready_job_id), rather than claiming subgroup execution.
    measurement::TransferProgress source_context;
    source_context.group_rank=rank_;source_context.ready_wave_id=ready_wave_id_;
    source_context.ready_job_id=job.job_id;source_context.group_queries=job.queries.size();
    source_context.group_estimated_work=costs[g];source_context.group_source_reused=plan.borrow_source[g];
    (void)Begin(job.block,job.owner,"ready_source",0,job.batch_begin,
        job.query_ids.empty()?0:job.query_ids.front(),&source_context);
    if(!plan.borrow_source[g]){
    Phase(comm_,[&]{
      local_count=state_.native_storage()?state_.native_storage()->local_value_count(job.block):
          VisitSource(job.block,0,s.d,0,false,[](S,S,C){});
    });
    Route(local_count,[&](S begin,S count,Entry* entries){
      const auto consume=[&](S at,S index,C value){
        const S j=index%s.r,p=index/s.r%s.d,i=index/(s.r*s.d),global_column=i*s.r+j,destination=global_column/tile%n;
        const S column=global_column/(tile*n)*tile+global_column%tile,offset=column*s.d+p;
        value*=Weight(job.block,j);
        entries[at]={offset,plan.ranks[g][destination],Native(value)};};
      if(state_.native_storage()){
        std::array<distributed::DistributedNativeCanonicalValue,256> values{};
        for(S at=0;at<count;){const S take=std::min<S>(values.size(),count-at);
          state_.native_storage()->ReadLocalCanonicalValues(job.block,begin+at,take,values.data());
          for(S k=0;k<take;++k){Need(values[k].canonical_index<total,"measurement group source index outside block");
            consume(at+k,values[k].canonical_index,values[k].value);}
          at+=take;
        }
      }else{
        const S read=VisitSource(job.block,0,s.d,0,true,consume,begin,count);
        Need(read==count,"measurement group source count changed");
      }
    },[&](S index,C value){Need(own==g&&index<source.matrix.storage_elements,"measurement group source destination differs");source.matrix.data[index]=Native(value);});
    stats_.ready_group_source_values+=local_count;
    }else if(own==g){++stats_.ready_group_source_reuses;}
    std::vector<S> parents;
    Phase(comm_,[&]{parents.resize(job.queries.size());
      for(S q=0;q<parents.size();++q){parents[q]=q;
        if(rank_==job.owner)for(S p=0;p<q;++p)if(job.left[p]==job.left[q]){parents[q]=parents[p];break;}}
    });
    Mpi(MPI_Bcast(parents.data(),Int(Mul(parents.size(),sizeof(S))),MPI_BYTE,Int(job.owner),comm_));
    for(S q=0;q<parents.size();++q){
      if(parents[q]!=q){Phase(comm_,[&]{if(own==g)left_refs[q]=left_refs[parents[q]];});continue;}
      const S width=job.queries[q]->kind==Query::Kind::kExpectation?Mul(s.l,s.l):s.l;
      Phase(comm_,[&]{if(rank_==first)local_left[q].resize(width);});
      Route(rank_==job.owner?width:0,[&](S begin,S count,Entry* entries){
        for(S at=0;at<count;++at)entries[at]={begin+at,first,Native(job.left[q]->at(begin+at))};
      },[&](S index,C value){Need(rank_==first&&index<local_left[q].size(),"measurement group left route differs");local_left[q][index]=value;},false,first);
    }
    if(job.right){const S width=Mul(s.r,s.r);
      Phase(comm_,[&]{Need(rank_!=job.owner||job.right->size()==width,"measurement group right shape differs");
        if(rank_==first)local_right.resize(width);});
      Route(rank_==job.owner?width:0,[&](S begin,S count,Entry* entries){
        for(S at=0;at<count;++at)entries[at]={begin+at,first,Native(job.right->at(begin+at))};
      },[&](S index,C value){Need(rank_==first&&index<local_right.size(),"measurement group right route differs");local_right[index]=value;},false,first);
    }
    Emit("end");
  }
  measurement::TransferProgressSink group_progress;
  const auto parent_statistics=stats_;
  Phase(comm_,[&]{
    if(progress_){
      group_progress=[&](const measurement::TransferProgress& input){
        auto event=input;event.group_id=own;event.group_count=groups;event.group_rank=own_rank;
        event.group_size=own_size;event.ready_job_id=jobs[own].job_id;
        event.ready_wave_id=ready_wave_id_;event.group_queries=jobs[own].queries.size();
        event.group_estimated_work=costs[own];event.group_source_reused=plan.borrow_source[own];
        event.fixed_nodes_completed=fixed_nodes_done_;event.fixed_nodes_total=fixed_nodes_total_;
        event.totals=GroupAccumulatedStatistics(parent_statistics,input.totals);progress_(event);
      };
    }
    runtime.backend->progress_=std::move(group_progress);
  });
  // All members of each group agree inside Initialize/ContractBlock. This
  // enclosing world phase waits only after whole independent jobs finish.
  const double compute_begin=MPI_Wtime();double compute_end=compute_begin;
  Phase(comm_,[&]{
    auto& worker=*runtime.backend;
    worker.BeginFixedCacheScope(FixedAvailableBytes());
    worker.SetFixedContext(fixed_completed_,fixed_requested_);
    const auto& job=jobs[own];
    local_output=worker.ContractBlockImpl(job.block,0,job.queries,left_refs,
        job.batch_begin,job.query_ids,job.close,job.right?&local_right:nullptr);
    worker.EndFixedCacheScope();
    worker.Emit("group_compute_done");worker.Phase(runtime.comm,[]{});
    compute_end=MPI_Wtime();
  });
  stats_.ready_group_compute_seconds+=compute_end-compute_begin;
  stats_.ready_group_wait_seconds+=MPI_Wtime()-compute_end;
  runtime.backend->Emit("group_agreement_done");
  if(auto error=std::exchange(runtime.backend->progress_error_,{}))progress_error_=error;
  ++stats_.ready_group_waves;stats_.ready_group_jobs+=original_jobs.size();
  stats_.ready_group_maximum=std::max<std::uint64_t>(stats_.ready_group_maximum,groups);
  observed_=std::max(observed_,runtime.backend->observed_packing_threads());
  AccumulateGroupStatistics(runtime.backend->statistics());
  // Validate every group's result before any owner receives usable output.
  Phase(comm_,[&]{const auto& job=jobs[own];const auto s=shapes[own];
    output.resize(groups);
    Need(local_output.size()==job.queries.size(),"measurement group result count differs");
    for(S q=0;q<job.queries.size();++q){const S width=!job.close.empty()&&job.close[q]?1:
        job.queries[q]->kind==Query::Kind::kExpectation?Mul(s.r,s.r):s.r;
      Need(local_output[q].size()==(own_rank==0?width:0),"measurement group result width differs");}
    for(S g=0;g<groups;++g){output[g].resize(jobs[g].queries.size());if(rank_==jobs[g].owner)
      for(S q=0;q<jobs[g].queries.size();++q)output[g][q].resize(!jobs[g].close.empty()&&jobs[g].close[q]?1:
          jobs[g].queries[q]->kind==Query::Kind::kExpectation?Mul(shapes[g].r,shapes[g].r):shapes[g].r);}
  });
  runtime.backend->Emit("group_return_begin");
  if(auto error=std::exchange(runtime.backend->progress_error_,{}))progress_error_=error;
  for(S g=0;g<groups;++g)for(S q=0;q<jobs[g].queries.size();++q){
    const auto& job=jobs[g];const S width=!job.close.empty()&&job.close[q]?1:
        job.queries[q]->kind==Query::Kind::kExpectation?Mul(shapes[g].r,shapes[g].r):shapes[g].r;
    Route(rank_==group_begin(g)?width:0,[&](S begin,S count,Entry* entries){
      for(S at=0;at<count;++at)entries[at]={begin+at,job.owner,Native(local_output[q].at(begin+at))};
    },[&](S index,C value){Need(rank_==job.owner&&index<output[g][q].size(),"measurement group result destination differs");output[g][q][index]=value;},false,job.owner);
  }
  runtime.backend->Emit("group_return_done");
  if(auto error=std::exchange(runtime.backend->progress_error_,{}))progress_error_=error;
  // An output/I/O failure must be agreed before destroying the worker or
  // publishing results. This is one completion boundary, never a panel check.
  measurement::TransferReadyResult restored;
  Phase(comm_,[&]{restored.resize(original_jobs.size());
    for(S g=0;g<groups;++g){S at=0;
      for(S index:members[g]){restored[index].resize(original_jobs[index].queries.size());
        for(auto& value:restored[index])value=std::move(output[g].at(at++));
      }
      Need(at==output[g].size(),"measurement coalesced result scatter differs");
    }
  });
  caller_output=std::move(restored);
  // runtime destroys its worker/views before collectively releasing group comm.
  return true;
}
