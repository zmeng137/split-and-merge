namespace panel=zn_moment_panel;
constexpr S max_charges=symmetry::ZnColumnBasis::kMaxRows;
constexpr S max_blocks=max_charges*max_charges;
using Entry=native_runtime::Entry;

struct StreamTraversal {
  std::array<S,max_blocks+1> block_start{};
  std::array<S,max_charges> left{},right{};
  S terms=0,environment=0,output=0,stride=0,second=0,temporary=0,stripe=0;
  S max_slice_source=0,all_source=0;

  template<class F>void Segments(S first,S count,S blocks,F visit)const{
    const auto next=std::upper_bound(block_start.begin(),block_start.begin()+blocks+1,first);
    S b=static_cast<S>(next-block_start.begin()-1);
    const S end=first+count;
    for(S at=first;at<end;++b){
      const S last=std::min(end,block_start[b+1]);
      visit(b,at-block_start[b],last-at,at-first);
      at=last;
    }
  }
};

S SourceUpper(const ScalapackNativeGemm& s,const NativeGemmMatrixView& v,S rows){
  const auto grid=s.grid();
  return Mul(panel::OwnedWindowBound(rows,v.tile,grid[0]),
      panel::OwnedWindowBound(v.shape[1],v.tile,grid[1]));
}

StreamTraversal Traverse(const ScalapackNativeGemm& s,const symmetry::ZnTensorLayout& layout,
                         const std::vector<NativeGemmMatrixView>& tensors,bool canonical){
  StreamTraversal traversal;
  for(S b=0;b<tensors.size();++b){
    const auto& t=layout.blocks()[b];
    traversal.terms=Add(traversal.terms,t.physical_size);
    traversal.block_start[b+1]=traversal.terms;
    traversal.stride=std::max(traversal.stride,Mul(t.left_size,t.right_size));
    if(!canonical)traversal.second=std::max(traversal.second,Mul(t.right_size,t.right_size));
    traversal.max_slice_source=std::max(traversal.max_slice_source,SourceUpper(s,tensors[b],t.left_size));
    traversal.all_source=Add(traversal.all_source,SourceUpper(s,tensors[b],tensors[b].shape[0]));
  }
  if(canonical)traversal.second=traversal.stride;
  for(S q=0;q<layout.order();++q){
    const S l=layout.left().multiplicity(q),r=layout.right().multiplicity(q);
    traversal.left[q]=traversal.environment;
    traversal.right[q]=traversal.output;
    traversal.environment=Add(traversal.environment,Mul(3,Mul(l,l)));
    traversal.output=Add(traversal.output,Mul(3,Mul(r,r)));
  }
  traversal.temporary=traversal.stride;
  return traversal;
}

struct SourceSegment {
  S block,physical_first,term_first,row_first,rows,begin,end;
  ScalapackLocalMatrixLayout local;
};

struct StreamPlan {
  S batch_terms=0,slots=0,panel=0,frame=0;
  S elements=0,private_bytes=0,total_bytes=0;
};

S RouteBytes(S ranks,S frame,S receive){
  // RouteFreshBatches holds cached Entries, their owners, and one send and
  // receive window. Its seven peer arrays contain int counts/displacements.
  return Add(Mul(ranks,7*sizeof(int)),
      Add(Mul(frame,2*sizeof(Entry)+sizeof(S)),Mul(receive,sizeof(Entry))));
}

StreamPlan PlanStream(const StreamTraversal& t,S ranks,S workers,S safety,S cap,S max_terms,bool reuse){
  const S reduce_limit=static_cast<S>(std::numeric_limits<int>::max()/2);
  if(t.environment>reduce_limit||t.output>reduce_limit)return {};
  const S fixed=Add(Add(reuse?0:t.environment,t.output),Add(t.temporary,Add(t.second,t.stripe)));
  const S metadata=Add(sizeof(StreamTraversal)+sizeof(StreamPlan)+sizeof(std::array<SourceSegment,max_blocks>)+
      sizeof(std::array<panel::WorkSegment,max_blocks>)+sizeof(std::array<S,max_charges>),Mul(workers,sizeof(panel::Worker)+sizeof(long double)));
  const S overhead=Add(metadata,safety);
  if(overhead>=cap||fixed>(cap-overhead)/sizeof(Complex))return {};
  const S fixed_bytes=Add(overhead,Mul(fixed,sizeof(Complex)));
  const S mpi_entries=static_cast<S>(std::numeric_limits<int>::max())/sizeof(Entry);
  S width=max_terms?std::min(t.terms,max_terms):t.terms;
  if(ranks==1)width=std::min<S>(width,1);
  for(;width;width/=2){
    const S slots=(width-1)/workers+1;
    if(slots>(cap-fixed_bytes)/sizeof(Complex)/t.stride)continue;
    const S packed=slots*t.stride;
    if(packed>std::numeric_limits<S>::max()/ranks)continue;
    const S receive=std::max(packed,Add(ranks,1));
    const S frame=width>t.all_source/t.max_slice_source?t.all_source:width*t.max_slice_source;
    if(frame>mpi_entries||receive>mpi_entries)continue;
    S private_bytes=Add(fixed_bytes,Mul(packed,sizeof(Complex)));
    if(width>(cap-private_bytes)/sizeof(panel::Placement))continue;
    private_bytes+=width*sizeof(panel::Placement);
    if(slots>(cap-private_bytes)/sizeof(panel::LocalTerm))continue;
    private_bytes+=slots*sizeof(panel::LocalTerm);
    const S route=RouteBytes(ranks,frame,receive);
    if(route<=cap-private_bytes)
      return {width,slots,packed,frame,Add(fixed,packed),private_bytes,Add(private_bytes,route)};
  }
  return {};
}

#include "symmetry/distributed/scalapack_zn_moment_workspace.inc"
#include "symmetry/distributed/scalapack_zn_moment_team.inc"

void FlushEnvironment(const ScalapackNativeGemm& s,const NativeZnMomentEnvironment& left,
    MomentWorkspace& work,NativeZnMomentStatistics& stats){
  if(work.valid&&!work.materialized){
    const auto available=s.ledger()->available_headroom();
    U budget=available.available_workspace_bytes;
    if(available.available_total_bytes)budget=std::min<U>(budget,*available.available_total_bytes);
    Mpi(MPI_Allreduce(MPI_IN_PLACE,&budget,1,MPI_UINT64_T,MPI_MIN,s.borrowed_communicator()));
    MaterializeEnvironment(s,left,work,static_cast<S>(budget),stats);
  }
  work.Clear();
}

bool AdvanceStreamed(const ScalapackNativeGemm& s,const symmetry::ZnTensorLayout& layout,
    const std::vector<NativeGemmMatrixView>& tensors,const std::vector<std::vector<double>>& weights,
    const NativeZnMomentEnvironment& left,const NativeZnMomentOptions& options,
    NativeZnMomentEnvironment& out,MomentWorkspace& work,bool retain_cache,MomentProgress& progress){
  auto& stats=out.statistics;
  if(!options.streamed_limit_bytes){stats.streamed_decline_reason="disabled";return false;}
  if(layout.order()>max_charges){stats.streamed_decline_reason="charge_metadata_bound";return false;}
  if(tensors.empty()){
    work.Clear();stats.path=NativeZnMomentPath::kStreamed;stats.streamed_decline_reason="none";
    Phase(s.borrowed_communicator(),[&]{stats.total_seconds=MPI_Wtime()-progress.started;progress.Emit("end",0,true);});
    return true;
  }
  const auto comm=s.borrowed_communicator();
  const S ranks=s.logical_size(),rank=s.logical_rank();
  const bool canonical=stats.canonical_prefix_requested;
  StreamTraversal traversal;
  Phase(comm,[&]{traversal=Traverse(s,layout,tensors,canonical);});
  const S compute_cap=std::min(ranks,options.max_workers?options.max_workers:ranks);
  S groups=std::min(compute_cap,traversal.terms),lanes=1;
  S right_min=std::numeric_limits<S>::max();
  for(const auto& b:layout.blocks())right_min=std::min(right_min,b.right_size);
  if(options.max_team_ranks>1&&traversal.terms<compute_cap&&right_min>1&&work.Discover(s,stats)){
    const auto chosen=zn_moment_team::Choose(work.nodes.get(),work.sorted.get(),ranks,traversal.terms,
        right_min,compute_cap,options.max_team_ranks,work.proposed.get());
    groups=chosen.groups;lanes=chosen.lanes;
  }
  bool reuse=false;
  U cap=0;
  StreamPlan plan;
  const auto prepare=[&]{
    traversal=Traverse(s,layout,tensors,canonical);
    if(lanes>1){
      traversal.temporary=traversal.second=0;
      for(const auto& b:layout.blocks()){
        const S width=(b.right_size-1)/lanes+1;
        traversal.temporary=std::max(traversal.temporary,Mul(b.left_size,width));
        traversal.second=std::max(traversal.second,Mul(canonical?b.left_size:b.right_size,width));
      }
      for(S q=0;q<layout.order();++q){const S r=layout.right().multiplicity(q);
        if(r)traversal.stripe=Add(traversal.stripe,Mul(3,Mul(r,(r-1)/lanes+1)));}
    }
    reuse=retain_cache&&options.reuse_environment&&work.SameMap(Mul(groups,lanes),lanes)&&work.Matches(left);
  };
  Phase(comm,prepare);
  if(work.valid&&(!retain_cache||!options.reuse_environment||!work.Matches(left)))FlushEnvironment(s,left,work,stats);
  const auto admit=[&]{
    Phase(comm,[&]{
      const auto h=s.ledger()->available_headroom();cap=std::min(options.streamed_limit_bytes,h.available_workspace_bytes);
      if(h.available_total_bytes)cap=std::min<U>(cap,*h.available_total_bytes);
    });
    Mpi(MPI_Allreduce(MPI_IN_PLACE,&cap,1,MPI_UINT64_T,MPI_MIN,comm));
    Phase(comm,[&]{plan=PlanStream(traversal,ranks,groups,s.safety_reserve_bytes(),static_cast<S>(cap),options.max_batch_terms,reuse);});
  };
  admit();
  if(!plan.batch_terms&&lanes>1){lanes=1;groups=std::min(compute_cap,traversal.terms);Phase(comm,prepare);admit();}
  if(!plan.batch_terms&&work.valid){FlushEnvironment(s,left,work,stats);Phase(comm,prepare);admit();}
  stats.budget_cap_bytes=static_cast<S>(cap);
  stats.fixed_workspace_bytes=Mul(Add(Add(reuse?0:traversal.environment,traversal.output),
      Add(traversal.temporary,Add(traversal.second,traversal.stripe))),sizeof(Complex));
  if(!plan.batch_terms){stats.streamed_decline_reason="insufficient_budget_or_mpi_count";return false;}
  const S workers=Mul(groups,lanes);
  S candidate_index=workers;
  for(S i=0;i<workers;++i)if(work.ProposedRank(i,workers,lanes,ranks)==rank)candidate_index=i;
  const bool candidate_active=candidate_index<workers;
  const S cached_bytes=Mul(work.cache.elements,sizeof(Complex));
  const S data_bytes=Mul(plan.elements,sizeof(Complex));
  Require(plan.private_bytes>=data_bytes,"Zn stream metadata budget underflow");
  const S metadata_bytes=plan.private_bytes-data_bytes;
  std::optional<local::MemoryReservation> metadata;
  MomentBuffer input_buffer,output_buffer,scratch,stripe_buffer,old_cache;
  std::unique_ptr<panel::Placement[]> assignments;
  std::unique_ptr<panel::Worker[]> heap;
  std::unique_ptr<panel::LocalTerm[]> local_terms;
  std::unique_ptr<long double[]> total_work;
  int ready=0,all_ready=0;
  Phase(comm,[&]{
    try{
      metadata.emplace(s.ledger()->ReserveWorkspace(metadata_bytes));
      assignments=std::make_unique<panel::Placement[]>(plan.batch_terms);
      heap=std::make_unique<panel::Worker[]>(groups);
      local_terms=std::make_unique<panel::LocalTerm[]>(plan.slots);
      total_work=std::make_unique<long double[]>(groups);
      if(candidate_active){
        if(!reuse)input_buffer.Allocate(s,traversal.environment);
        output_buffer.Allocate(s,traversal.output);
        scratch.Allocate(s,Add(plan.panel,Add(traversal.temporary,traversal.second)));
        if(lanes>1)stripe_buffer.Allocate(s,traversal.stripe);
      }
      ready=1;
    }catch(const local::ResourceLimit&){}catch(const std::bad_alloc&){}
  });
  Mpi(MPI_Allreduce(&ready,&all_ready,1,MPI_INT,MPI_MIN,comm));
  if(!all_ready){stats.streamed_decline_reason="allocation_rejected";return false;}
  const S old_workers=work.workers,old_index=work.index;
  const bool handoff=!reuse&&work.valid;
  if(handoff){old_cache.Take(work.cache);work.valid=false;}
  work.Select(s,workers,lanes,stats);
  stats.worker_ranks=workers;stats.worker_groups=groups;stats.team_width=lanes;
  stats.active_worker=candidate_active;stats.environment_reused=reuse;
  stats.cached_environment_bytes=cached_bytes;
  stats.path=NativeZnMomentPath::kStreamed;stats.streamed_decline_reason="none";
  stats.canonical_prefix_used=canonical;
  stats.parallel_route_mapping=options.parallel_route_mapping;
  const auto mapping=options.parallel_route_mapping?
      native_runtime::RouteMapping::kIndependent:native_runtime::RouteMapping::kOrdered;
  const auto kernel=canonical?AccumulateCanonicalPhysicalMomentColumns:AccumulatePhysicalMomentColumns;
  const S calls_per_term=canonical?4:6;
  const auto estimated_work=[canonical](S l,S r){
    return (canonical?2.L:3.L)*l*r*(static_cast<long double>(l)+r);
  };
  stats.admitted_workspace_bytes=Add(Add(work.active()?plan.private_bytes:metadata_bytes,plan.total_bytes-plan.private_bytes),
      work.topology_lease?work.topology_lease->bytes():0);
  Complex* const input=reuse?work.cache.values.get():input_buffer.values.get();
  Complex* const accum=lanes>1?stripe_buffer.values.get():output_buffer.values.get();
  std::array<S,max_charges> stripe_offsets{};
  S stripe_elements=0;const S lane=work.index%lanes;
  for(S q=0;q<layout.order();++q){
    stripe_offsets[q]=stripe_elements;const S r=layout.right().multiplicity(q);
    const S width=zn_moment_team::Column(lane+1,r,lanes)-zn_moment_team::Column(lane,r,lanes);
    stripe_elements=Add(stripe_elements,Mul(3,Mul(r,width)));
  }
  Complex* const packed=scratch.values.get();
  Complex* const temporary=work.active()?packed+plan.panel:nullptr;
  Complex* const second=work.active()?temporary+traversal.temporary:nullptr;
  const S route_budget=static_cast<S>(cap)-plan.private_bytes;
  if(handoff)HandoffEnvironment(s,old_cache,old_workers,old_index,traversal.environment,work,input,route_budget,stats);
  else if(!reuse)ImportEnvironment(s,left,traversal,work,input,route_budget,stats);

  U local_calls=0;
  long double local_work=0;
  NativeTensorStatistics route_stats;
  std::array<SourceSegment,max_blocks> segments{};
  std::array<panel::WorkSegment,max_blocks> work_segments{};
  const auto grid=s.grid();
  for(S first=0;first<traversal.terms;){
    const S count=std::min(plan.batch_terms,traversal.terms-first);
    const S slots=(count-1)/groups+1;
    S segment_count=0,work_count=0,source_count=0,frame=0;
    panel::BatchWork assignment;
    Phase(comm,[&]{
      if(first==0)progress.Emit("planned",0,true);
      progress.Emit("route",first,first==0);
      {
        const native_runtime::Measure timer(&stats.pack_seconds);
        traversal.Segments(first,count,tensors.size(),[&](S b,S p,S n,S term){
          const auto& v=tensors[b];const auto& block=layout.blocks()[b];const S l=block.left_size;
          work_segments[work_count++]={term,n,b,p,estimated_work(l,block.right_size)};
          const S first_row=Mul(l,p),rows=Mul(l,n);const auto loc=s.LocalLayout(v.shape,v.tile);
          const S row_first=panel::OwnedPrefix(first_row,v.tile,grid[0],loc.process_row);
          const S row_end=panel::OwnedPrefix(Add(first_row,rows),v.tile,grid[0],loc.process_row);
          const S row_count=row_end-row_first,values=Mul(row_count,loc.local_columns);
          frame=Add(frame,SourceUpper(s,v,rows));
          if(values){const S end=Add(source_count,values);
            segments[segment_count++]={b,p,term,row_first,row_count,source_count,end,loc};source_count=end;}
        });
        Require(frame&&frame<=plan.frame&&source_count<=frame,"Zn moment source batch exceeds plan");
      }
      const native_runtime::Measure timer(&stats.scheduling_seconds);
      assignment=panel::AssignBatch(work_segments.data(),work_count,first,groups,slots,work.active()?work.index/lanes:groups,
          assignments.get(),heap.get(),total_work.get(),local_terms.get());
    });
    stats.worst_batch_max_over_mean=std::max(stats.worst_batch_max_over_mean,
        static_cast<double>(assignment.maximum*groups/assignment.total));
    const S receive=std::max(Mul(slots,traversal.stride),Add(ranks,1));
    const NativeTensorRoutePlan fresh{frame,receive,RouteBytes(ranks,frame,receive),true};
    // Mapping reads immutable source and batch metadata. Only the caller
    // writes the separate packed destination or enters MPI.
    native_runtime::Route(comm,s.ledger(),source_count,frame,[&](S at){
      const auto end=segments.begin()+segment_count;
      const auto found=std::upper_bound(segments.begin(),end,at,[](S i,const SourceSegment& x){return i<x.end;});
      Require(found!=end,"Zn moment route source absent");const auto& source=*found;
      const auto& v=tensors[source.block];const auto& block=layout.blocks()[source.block];
      const S index=at-source.begin,i=source.row_first+index%source.rows,j=index/source.rows;
      const S row=panel::Global(i,v.tile,grid[0],source.local.process_row);
      const S col=panel::Global(j,v.tile,grid[1],source.local.process_column);
      const S term=source.term_first+row/block.left_size-source.physical_first;
      Require(term<count,"Zn moment physical term exceeds batch");const auto target=assignments[term];
      const S offset=Add(Mul(target.slot,traversal.stride),Add(row%block.left_size,Mul(col,block.left_size)));
      Require(target.worker<groups&&target.slot<slots&&offset<plan.panel,"Zn moment destination exceeds panel");
      const auto value=v.data[i+j*v.leading_dimension];
      if(!std::isfinite(value.real)||!std::isfinite(value.imag))throw local::NumericalFailure("Zn streamed moment nonfinite input");
      return Entry{Add(Mul(offset,ranks),work.Rank(Mul(target.worker,lanes))),value};
    },[&](S key){return std::pair<S,S>{key%ranks,key/ranks};},[&](S offset,N value){
      Require(work.active()&&offset<plan.panel,"Zn moment received panel exceeds worker storage");
      packed[offset]={value.real,value.imag};
    },&route_stats,true,0,native_runtime::EmptyRoutePreparation{},fresh,mapping);
    stats.world_panel_deliveries+=count;
    if(lanes>1){
      const native_runtime::Measure timer(&stats.local_distribution_seconds);
      Phase(comm,[&]{if(work.active()){
        const S used=Mul(assignment.local_terms,traversal.stride);
        DistributeTeamPanel(work.local_team,packed,used);
        ++stats.local_distribution_calls;
        stats.local_distribution_bytes+=Mul(used,sizeof(Complex));
      }});
    }
    Phase(comm,[&]{
      progress.Emit("local_gemm",first,first==0);
      const native_runtime::Measure timer(&stats.local_gemm_seconds);
      for(S slot=0;slot<assignment.local_terms;++slot){
        const auto term=local_terms[slot];const auto& block=layout.blocks()[term.block];
        const S column_first=zn_moment_team::Column(lane,block.right_size,lanes);
        const S column_last=zn_moment_team::Column(lane+1,block.right_size,lanes);
        kernel(block,block.left_size,column_first,column_last,weights[block.physical_charge][term.physical],
            packed+slot*traversal.stride,input+traversal.left[block.left_charge],
            accum+(lanes>1?stripe_offsets[block.right_charge]:traversal.right[block.right_charge]),temporary,second);
        local_work+=estimated_work(block.left_size,block.right_size)*(column_last-column_first)/block.right_size;local_calls+=calls_per_term;
      }
    });
    ++stats.batches;stats.last_batch_terms=count;first+=count;
  }
  stats.route_counts_calls=route_stats.redistribution_counts_exchange_calls;
  stats.route_payload_calls=route_stats.redistribution_payload_exchange_calls;
  stats.route_agreement_calls=route_stats.redistribution_agreement_calls;
  stats.route_wire_sent_bytes=route_stats.redistribution_wire_sent_bytes;
  stats.route_wire_received_bytes=route_stats.redistribution_wire_received_bytes;
  stats.route_seconds=route_stats.redistribution_seconds;
  stats.route_pack_seconds=route_stats.redistribution_packing_seconds+route_stats.redistribution_mapping_seconds;
  stats.route_communication_seconds=route_stats.redistribution_communication_seconds;
  stats.route_mapping_seconds=route_stats.redistribution_mapping_seconds;
  stats.route_send_pack_seconds=route_stats.redistribution_send_pack_seconds;
  stats.route_receive_apply_seconds=route_stats.redistribution_receive_apply_seconds;
  stats.member_gemm_work=static_cast<double>(local_work);
  // Conservative per-lane shape estimate for nondivisible charge widths;
  // profiler bookkeeping must not introduce another world collective.
  long double max_fraction=0;
  for(const auto& b:layout.blocks())max_fraction=std::max(max_fraction,
      static_cast<long double>((b.right_size-1)/lanes+1)/b.right_size);
  stats.estimated_max_work=static_cast<double>(*std::max_element(total_work.get(),total_work.get()+groups)*max_fraction);
  stats.estimated_mean_work=static_cast<double>(std::accumulate(total_work.get(),total_work.get()+groups,0.L)/workers);
  {
    const native_runtime::Measure timer(&stats.reduction_seconds);
    {
      const native_runtime::Measure stripe_timer(&stats.stripe_reduction_seconds);
      Phase(comm,[&]{if(work.active())SumComplex(lanes>1?work.stripe_team:work.team,accum,lanes>1?stripe_elements:traversal.output);});
    }
    if(lanes>1){
      const native_runtime::Measure assembly_timer(&stats.cache_assembly_seconds);
      Phase(comm,[&]{if(work.active())Mpi(AssembleTeamEnvironment(work.local_team,lane,lanes,out.bond_dimensions,
          stripe_offsets,traversal.right,accum,output_buffer.values.get(),work.counts.get(),work.displacements.get()));});
      if(work.active())stats.cache_assembly_bytes=Mul(traversal.output,sizeof(Complex));
    }
    Phase(comm,[&]{
      if(work.active()&&canonical)InstallCanonicalNorm(output_buffer.values.get(),out.bond_dimensions,traversal.right);
      progress.Emit("reduce",traversal.terms,true);
    });
    const std::array<U,2> local_counts{local_calls,local_calls?1U:0U};
    std::array<U,2> global_counts{};
    Mpi(MPI_Allreduce(local_counts.data(),global_counts.data(),2,MPI_UINT64_T,MPI_SUM,comm));
    out.gemm_calls=global_counts[0];stats.actual_compute_ranks=static_cast<S>(global_counts[1]);
  }
  ++stats.result_reductions;
  if(work.active()){
    stats.stripe_reduction_bytes=Mul(lanes>1?stripe_elements:traversal.output,sizeof(Complex));
    stats.reduction_payload_bytes+=stats.stripe_reduction_bytes;
  }
  stats.local_gemm_calls=out.gemm_calls;stats.member_gemm_calls=local_calls;
  work.cache.Take(output_buffer);work.valid=true;work.materialized=false;
  work.elements=traversal.output;work.charges=out.bond_dimensions.size();work.offsets=traversal.right;
  std::copy(out.bond_dimensions.begin(),out.bond_dimensions.end(),work.dimensions.begin());
  if(!retain_cache||!options.reuse_environment)MaterializeEnvironment(s,out,work,route_budget,stats);
  Phase(comm,[&]{
    Require(out.gemm_calls==Mul(Mul(calls_per_term,traversal.terms),lanes),"Zn streamed moment call count differs");
    if(work.active())for(S i=work.index;i<traversal.output;i+=workers)
      if(!std::isfinite(work.cache.values[i].real())||!std::isfinite(work.cache.values[i].imag()))
        throw local::NumericalFailure("Zn streamed moment nonfinite output");
    stats.total_seconds=MPI_Wtime()-progress.started;progress.Emit("end",traversal.terms,true);
  });
  if(!retain_cache||!options.reuse_environment)work.Clear();
  (void)rank;
  return true;
}

