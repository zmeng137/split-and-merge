// Private implementation: included after DistributedTransfer::Impl is defined.
// A bounded forest retains shared prefixes while exposing independent ready
// branches. Capacity one preserves depth-first execution and its memory bound.
bool DistributedTransfer::ContractGraph(
    const std::vector<ContractionQuery>& queries,
    const std::vector<SamplingRankCapacity>& capacities,
    std::size_t memory_limit, std::size_t maximum_batch_size,
    ContractionBatchResult& result) const {
  using S=std::size_t;
  using C=sam::Complex;
  auto& state=*impl_;
  auto& backend=*state.options.numerical_backend;
  struct CacheScope {
    TransferBackend& backend;
    ~CacheScope(){backend.EndFixedCacheScope();}
  } cache_scope{backend};
  state.RunAgreedLocal([&]{backend.BeginFixedCacheScope(memory_limit);});
  auto& evidence=result.execution;
  const S rank=state.transport.logical_rank(),world=state.transport.logical_size();
  std::vector<std::vector<S>> sites;
  S metadata_bytes=0,ready_capacity=1;
  bool admitted=false;
  TransferBackendWorkspace floor;
  distributed::FixedMetadataWords frontier_capacity;
  state.RunAgreedLocal([&]{
    floor=backend.FixedWorkspaceFloor();
    const auto h=state.ledger->available_headroom();
    S available=std::min(h.available_workspace_bytes,h.available_resident_bytes);
    if(h.available_total_bytes)available=std::min(available,*h.available_total_bytes);
    frontier_capacity={std::min(memory_limit,available),backend.ReadyBatchCapacity()};
  });
  const auto frontier_words=state.transport.ExchangeFixedWords(state.Key(),frontier_capacity,2);
  state.RunAgreedLocal([&]{
    if(frontier_words.size()!=local::CheckedMultiply({world,S{2}}))
      throw local::InternalFault("query graph frontier capacity transcript differs");
    S available=memory_limit,requested=world;
    for(S r=0;r<world;++r){available=std::min<S>(available,frontier_words[2*r]);
      requested=std::min<S>(requested,frontier_words[2*r+1]);}
    if(maximum_batch_size)requested=std::min(requested,maximum_batch_size);
    for(const auto& block:state.blocks)sites.push_back(block.site_ids);
    metadata_bytes=local::CheckedAdd({ContractionQueryGraphBytes(queries,sites),
        local::CheckedMultiply({queries.size(),sizeof(C)+sizeof(S)+sizeof(FixedClosureReuse)}),
        local::CheckedMultiply({state.blocks.size(),S{512}})});
    S largest=1;for(const auto& block:state.blocks)
      largest=std::max(largest,std::max(block.chi_left,block.chi_right));
    const S path_bytes=local::CheckedAdd({local::CheckedMultiply({state.blocks.size(),S{1024}}),
        local::CheckedMultiply({S{4},largest,largest,sizeof(C)}),floor.per_shot_bytes,floor.per_result_bytes});
    const S mandatory=local::CheckedAdd({metadata_bytes,floor.fixed_bytes,path_bytes});
    if(!requested||mandatory>available)return;
    if(requested>1&&available>mandatory)
      ready_capacity=std::min(requested,local::CheckedAdd({S{1},(available-mandatory)/path_bytes}));
    metadata_bytes=local::CheckedAdd({metadata_bytes,
        local::CheckedMultiply({state.blocks.size(),ready_capacity-1,S{1024}})});
    admitted=metadata_bytes<memory_limit;
  });
  // Admission is metadata-only and rank-agreed. Keep the bounded legacy path
  // available when the complete sharing graph cannot fit, even with batch=1.
  if(!admitted)return false;
  auto graph_charge=state.ReserveWorkspaceBytes(metadata_bytes);
  ContractionQueryGraph graph;
  state.RunAgreedLocal([&]{graph=BuildContractionQueryGraph(queries,sites);});
  evidence.shared_query_graph=true;evidence.graph_nodes=graph.nodes.size();
  S terminals=0;for(const auto& node:graph.nodes)terminals+=!node.outputs.empty();
  evidence.graph_output_aliases=queries.size()-terminals;
  {
    // The optional backend plan counts repeated local right closures and
    // distinct left-prefix parents without scanning MPS
    // payloads. Do not include a node which still propagates to descendants.
    std::vector<FixedClosureReuse> leaves;
    state.RunAgreedLocal([&]{
      leaves.reserve(queries.size());
      const auto add=[&](S id,S parent){const auto& node=graph.nodes[id];
        if(node.children.empty()&&node.query.kind==ContractionQuery::Kind::kExpectation)
          leaves.push_back({node.block,&node.query,parent});
      };
      for(S id:graph.roots)add(id,std::numeric_limits<S>::max());
      for(S id=0;id<graph.nodes.size();++id)
        for(S child:graph.nodes[id].children)add(child,id);
    });
    backend.PlanFixedClosures(leaves);
  }
  for(S r=0;r<world;++r)evidence.planned_threads_per_rank[r]=capacities[r].worker_capacity;

  struct Frame {
    std::vector<S> order,active;
    std::vector<C> left;
    std::vector<std::vector<C>> output;
    std::optional<local::MemoryReservation> charge;
    S next=0,child=0,bytes=0,live_children=0;
    Frame* parent=nullptr;
  };
  std::vector<std::unique_ptr<Frame>> stack;
  S held=metadata_bytes,completed=0,invocation=0,observed_maximum=1,completed_nodes=0;
  const auto category=[&](S id){const auto& n=graph.nodes[id];
    return n.query.kind==ContractionQuery::Kind::kAmplitude?2:(n.children.empty()?0:1);};
  const auto push=[&](const std::vector<S>& ids,std::vector<C>&& left,Frame* parent){
    state.RunAgreedLocal([&]{
      auto frame=std::make_unique<Frame>();frame->order=ids;frame->left=std::move(left);frame->parent=parent;
      std::stable_sort(frame->order.begin(),frame->order.end(),[&](S a,S b){return category(a)<category(b);});
      stack.push_back(std::move(frame));
      if(parent)++parent->live_children;
    });
  };
  state.RunAgreedLocal([&]{stack.reserve(local::CheckedMultiply({state.blocks.size(),ready_capacity}));});
  std::vector<C> initial;
  state.RunAgreedOnOwner(state.blocks.front().owner_rank,[&]{initial={C(1)};});
  push(graph.roots,std::move(initial),nullptr);
  while(!stack.empty()) {
    // Keep at most ready_capacity leaf paths. A parent's batch reservation
    // outlives every child borrowing one of its moved output boundaries.
    bool changed=true;
    while(changed){
      changed=false;
      S leaves=0;for(const auto& item:stack)leaves+=item->live_children==0;
      for(S at=stack.size();at-->0;){
        auto& frame=*stack[at];
        while(frame.child<frame.active.size()&&
            (frame.live_children==0||leaves<ready_capacity)){
          const S slot=frame.child++,id=frame.active[slot];
          const auto& node=graph.nodes[id];changed=true;
          if(node.children.empty())continue;
          const auto& block=state.blocks[node.block];
          const S destination=state.blocks[node.block+1].owner_rank;
          std::vector<C> next;
          if(block.owner_rank==destination)next=std::move(frame.output[slot]);
          else next=state.MoveVector(block.owner_rank,destination,frame.output[slot],
              node.query.kind==ContractionQuery::Kind::kAmplitude?block.chi_right:
              local::CheckedMultiply({block.chi_right,block.chi_right}));
          if(frame.live_children)++leaves;
          push(node.children,std::move(next),&frame);
        }
        if(frame.child<frame.active.size()||frame.live_children)continue;
        state.RunAgreedLocal([&]{frame.output.clear();frame.active.clear();});
        frame.charge.reset();held-=frame.bytes;frame.bytes=0;frame.child=0;
        if(frame.next==frame.order.size()){
          if(frame.parent)--frame.parent->live_children;
          stack.erase(stack.begin()+at);changed=true;
        }
      }
    }
    if(stack.empty())break;
    std::vector<TransferReadyBatch> jobs;
    std::vector<Frame*> frames;
    const std::vector<C> empty_right;
    S wave_queries=0;
    state.RunAgreedLocal([&]{jobs.reserve(ready_capacity);frames.reserve(ready_capacity);});
    for(S at=stack.size();at-->0&&jobs.size()<ready_capacity;){
    if(maximum_batch_size&&wave_queries==maximum_batch_size)break;
    auto& frame=*stack[at];
    if(frame.live_children||!frame.active.empty()||frame.next==frame.order.size())continue;
    const auto& first=graph.nodes[frame.order[frame.next]];
    const auto& block=state.blocks[first.block];
    const int kind=category(frame.order[frame.next]);
    const bool closed=kind==0,expectation=kind!=2;
    S end=frame.next;while(end<frame.order.size()&&category(frame.order[end])==kind)++end;
    S local_available=0,per_slot=0,backend_fixed=0;
    state.RunAgreedLocal([&]{
      const S boundary=closed?1:expectation?local::CheckedMultiply({block.chi_right,block.chi_right}):block.chi_right;
      // Output, owner handoff copy and bounded packed result dissemination.
      const S word_ranks=state.transport.supports_direct_fixed_word_broadcast()?1:world;
      per_slot=local::CheckedAdd({local::CheckedMultiply({S{4},boundary,sizeof(C)}),
          local::CheckedMultiply({S{2},word_ranks,sizeof(std::uint64_t)}),S{512}});
      backend_fixed=local::CheckedAdd({floor.fixed_bytes,closed?floor.per_shot_bytes:S{0}});
      backend.TrimFixedCache(local::CheckedAdd({backend_fixed,per_slot,floor.per_result_bytes,
          closed?S{0}:floor.per_shot_bytes}));
      const auto h=state.ledger->available_headroom();
      local_available=std::min(h.available_workspace_bytes,h.available_resident_bytes);
      if(h.available_total_bytes)local_available=std::min(local_available,*h.available_total_bytes);
      local_available=std::min(local_available,backend.FixedAvailableBytes());
      local_available=std::min(local_available,memory_limit>held?memory_limit-held:0);
    });
    distributed::FixedMetadataWords capacity;
    state.RunAgreedLocal([&]{capacity={local_available};});
    const auto words=state.transport.ExchangeFixedWords(state.Key(),capacity,1);
    S count=0;
    state.RunAgreedLocal([&]{
      if(words.size()!=world)throw local::InternalFault("query graph capacity transcript differs");
      const S available=static_cast<S>(*std::min_element(words.begin(),words.end()));
      const S cost=local::CheckedAdd({per_slot,floor.per_result_bytes,closed?S{0}:floor.per_shot_bytes});
      count=std::min(end-frame.next,available>backend_fixed?(available-backend_fixed)/cost:0);
      count=std::min(count,static_cast<S>(std::numeric_limits<int>::max()/2));
      // Leave room for useful panels and descendant execution while several
      // matrix outputs are retained. Closed sibling scalars have no such cost.
      if(count&&!closed)count=std::min(count,std::max<S>(1,(available-backend_fixed)/2/cost));
      if(maximum_batch_size)count=std::min(count,maximum_batch_size-wave_queries);
      frame.bytes=local::CheckedMultiply({count,per_slot});
    });
    if(!count)continue;
    frame.charge.emplace(state.ReserveWorkspaceBytes(frame.bytes));held+=frame.bytes;
    evidence.workspace_bytes_per_rank=std::max(evidence.workspace_bytes_per_rank,held);
    TransferReadyBatch job;
    state.RunAgreedLocal([&]{
      job.job_id=invocation++;job.batch_begin=completed;job.block=first.block;job.owner=block.owner_rank;
      frame.active.assign(frame.order.begin()+frame.next,frame.order.begin()+frame.next+count);
      frame.next+=count;
      for(S id:frame.active){
        const auto& node=graph.nodes[id];job.queries.push_back(&node.query);job.left.push_back(&frame.left);
        S representative=id;
        while(graph.nodes[representative].outputs.empty())representative=graph.nodes[representative].children.at(0);
        job.query_ids.push_back(graph.nodes[representative].outputs.front().query_id);
        if(closed)job.close.push_back(true);
      }
      if(closed&&!state.right_canonical&&first.block+1<state.blocks.size())
        job.right=rank==block.owner_rank?&state.RightEnvironment(first.block).values:&empty_right;
      jobs.push_back(std::move(job));frames.push_back(&frame);
    });
    ++evidence.batch_count;evidence.maximum_batch_size=std::max(evidence.maximum_batch_size,count);
    evidence.unique_block_contractions+=count;
    wave_queries+=count;
    }
    TransferReadyResult outputs;
    state.RunAgreedLocal([&]{
      if(jobs.empty())throw local::ResourceLimit("measurement query graph has no room for a ready node");
      outputs.resize(jobs.size());
    });
    backend.SetFixedContext(completed,queries.size());
    backend.SetFixedGraphContext(completed_nodes,graph.nodes.size());
    backend.ContractReadyBatches(jobs,outputs);
    observed_maximum=std::max(observed_maximum,backend.observed_packing_threads());
    state.RunAgreedLocal([&]{
      if(outputs.size()!=jobs.size())throw local::InternalFault("query graph ready result count differs");
      for(S j=0;j<jobs.size();++j)frames[j]->output=std::move(outputs[j]);
      for(const auto& job:jobs)completed_nodes+=job.queries.size();
    });
    for(S job_index=0;job_index<jobs.size();++job_index){
    auto& frame=*frames[job_index];const auto& job=jobs[job_index];
    const auto& block=state.blocks[job.block];const S count=job.queries.size();
    const auto& first=graph.nodes[frame.active.front()];
    const bool closed=!job.close.empty(),expectation=job.queries.front()->kind!=ContractionQuery::Kind::kAmplitude;
    distributed::FixedMetadataWords scalars;
    state.RunAgreedLocal([&]{
      if(frame.output.size()!=count)throw local::InternalFault("query graph result count differs");
      scalars.assign(local::CheckedMultiply({count,S{2}}),0);
      for(S k=0;k<count;++k){
        const auto& node=graph.nodes[frame.active[k]];
        const S width=closed?1:expectation?local::CheckedMultiply({block.chi_right,block.chi_right}):block.chi_right;
        const auto& value=frame.output[k];
        if(value.size()!=(rank==block.owner_rank?width:0))throw local::InternalFault("query graph boundary shape differs");
        if(rank!=block.owner_rank||node.outputs.empty())continue;
        C scalar{};
        if(closed||!expectation)scalar=value.at(0);
        else if(!state.right_canonical&&first.block+1<state.blocks.size()) {
          const auto& env=state.RightEnvironment(first.block).values;
          if(value.size()!=env.size())throw local::InternalFault("query graph closure shape differs");
          std::complex<long double> sum{};
          for(S j=0;j<value.size();++j)sum+=std::complex<long double>(value[j])*std::complex<long double>(env[j]);
          scalar={static_cast<double>(sum.real()),static_cast<double>(sum.imag())};
        }else for(S j=0;j<block.chi_right;++j)scalar+=value[j*block.chi_right+j];
        if(!Finite(scalar))throw local::NumericalFailure("query graph closure is nonfinite");
        scalars[2*k]=DoubleBits(scalar.real());scalars[2*k+1]=DoubleBits(scalar.imag());
      }
    });
    const bool has_outputs=std::any_of(frame.active.begin(),frame.active.end(),
        [&](S id){return !graph.nodes[id].outputs.empty();});
    if(has_outputs && state.transport.supports_direct_fixed_word_broadcast())
      state.transport.BroadcastFixedWords(state.Key(),block.owner_rank,scalars);
    else if(has_outputs) {
      const auto gathered=state.transport.ExchangeFixedWords(state.Key(),scalars,scalars.size());
      state.RunAgreedLocal([&]{
        if(gathered.size()!=local::CheckedMultiply({world,scalars.size()}))throw local::InternalFault("query graph scalar transcript differs");
        std::copy_n(gathered.begin()+block.owner_rank*scalars.size(),scalars.size(),scalars.begin());
      });
    }
    state.RunAgreedLocal([&]{
      for(S k=0;k<count;++k){
        const auto& node=graph.nodes[frame.active[k]];
        const C scalar{BitsDouble(scalars[2*k]),BitsDouble(scalars[2*k+1])};
        for(const auto& out:node.outputs){
          const C value=scalar*out.coefficient;
          if(!Finite(value))throw local::NumericalFailure("query graph scaled result is nonfinite");
          result.values[out.query_id]=value;++completed;
          if(state.options.completed_query)state.options.completed_query(out.query_id,value);
        }
        if(closed)++evidence.graph_scalar_closures;
      }
    });
    }
  }
  state.RunAgreedLocal([&]{
    if(completed!=queries.size()||completed_nodes!=graph.nodes.size())
      throw local::InternalFault("query graph omitted an output or node");
    for(S q=0;q<queries.size();++q)if(queries[q].kind==ContractionQuery::Kind::kExpectation&&queries[q].operators.empty()){
      const double norm=RequireHermitian(result.values[q]).real();if(norm>0)state.sampling_norm=norm;
    }
  });
  backend.SetFixedContext(completed,queries.size());
  backend.SetFixedGraphContext(completed_nodes,graph.nodes.size());
  distributed::FixedMetadataWords observed;
  state.RunAgreedLocal([&]{observed={observed_maximum};});
  const auto gathered=state.transport.ExchangeFixedWords(state.Key(),observed,1);
  state.RunAgreedLocal([&]{
    if(gathered.size()!=world)throw local::InternalFault("query graph thread transcript differs");
    for(S r=0;r<world;++r)evidence.observed_threads_per_rank[r]=gathered[r];
    evidence.distributed_numerical_backend=true;evidence.numerical=backend.statistics();
  });
  return true;
}
