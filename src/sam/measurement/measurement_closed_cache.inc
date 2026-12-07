// Private scalar-left closure path. Each rank owns all physical rows for only
// its block-cyclic virtual columns. Physical flips therefore need no messages.
// An unsuccessful metadata-only admission leaves the bounded panel path intact.
bool Backend::ContractClosedCache(S block,S owner,const std::vector<const Query*>& queries,
    const std::vector<const std::vector<C>*>& left,const std::vector<S>& ids,
    const std::vector<C>* right,std::vector<std::vector<C>>& output){
  const auto s=shape_;
  if(s.l!=1||s.r==1||queries.size()<2)return false;
  const std::array<S,2> grid{1,world_};
  S tile=1;int admitted=0,common=0;
  Phase(comm_,[&]{
    if(s.d>S(INT_MAX)||s.r>S(INT_MAX)||queries.size()>S(INT_MAX))return;
    tile=KernelTile(grid,s.d,s.r,s.r);
    const auto h=Headroom();
    S remaining=std::min(h.available_resident_bytes,h.available_workspace_bytes);
    if(h.available_total_bytes)remaining=std::min(remaining,*h.available_total_bytes);
    // Overflow or insufficient headroom rejects only this optional layout.
    const auto charge=[&](std::initializer_list<S> factors){
      S bytes=1;for(S factor:factors){if(factor&&bytes>remaining/factor)return false;bytes*=factor;}
      remaining-=bytes;return true;
    };
    const S columns=LocalCount(s.r,tile,rank_,world_);
    if(!charge({s.d,columns,sizeof(N),right?S(2):S(1)})||
       !charge({s.d,sizeof(C)})||!charge({80,s.r,s.r})||!charge({640,s.r})||
       !charge({queries.size(),sizeof(PhysicalAction)+3*sizeof(S)+3*sizeof(C)+sizeof(std::vector<C>)})||
       !charge({safety,8})||!charge({world_,512}))return;
    // 80*R^2 covers the owner/right tensor bound plus Panel(1)'s future
    // 64*R^2 floor; 640*R is its one-row unit. Admit that later requirement
    // before importing anything, even when resident and workspace limits differ.
    if(state_.native_storage()&&!charge({NativeMeasurementPanelPlan::MetadataBytes(
        state_.native_storage()->blocks()[block])}))return;
    admitted=1;
  });
  Mpi(MPI_Allreduce(&admitted,&common,1,MPI_INT,MPI_MIN,comm_));
  if(!common)return false;

  auto& session=Session(grid);event_.process_grid=grid;event_.next_grid=grid;
  std::optional<Buffer<PhysicalAction>> actions;
  std::optional<Buffer<S>> order;
  std::optional<Buffer<C>> sums,total,physical;
  S groups=0;
  Phase(comm_,[&]{
    actions.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    order.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    sums.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    if(rank_==owner)total.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    physical.emplace(ledger_,s.d,local::MemoryKind::kWorkspace);
    for(S q=0;q<queries.size();++q){
      (*actions)[q]=Compile(block,queries[q]->operators);(*order)[q]=q;
      Need((*actions)[q].flip<s.d&&(*actions)[q].sign<s.d,"closed cache physical action outside block");
    }
    std::sort(order->begin(),order->end(),[&](S a,S b){
      return (*actions)[a].flip==(*actions)[b].flip?a<b:(*actions)[a].flip<(*actions)[b].flip;
    });
    for(S q=0;q<queries.size();++q)groups+=q==0||(*actions)[(*order)[q]].flip!=(*actions)[(*order)[q-1]].flip;
  });
  ++stats_.closed_cache_batches;event_.panel=0;event_.panel_count=1;Emit("cache_import");
  // Route buffers are transient: do not retain a frame that consumes the
  // future weighted tensor/scratch headroom after source import finishes.
  auto source=Import(session,block,0,s.d,true,tile);
  Tensor weighted;
  Phase(comm_,[&]{if(!right)weighted=source;});
  if(right){
    auto boundary=Boundary(session,*right,owner,s.r,s.r,tile);
    weighted=Allocate(session,source.layout);
    const S panel=Panel(1);
    event_.panel_count=s.d/panel;
    for(S start=0;start<s.d;start+=panel){
      Tensor input,product;
      Phase(comm_,[&]{
        input=source;product=weighted;
        input.matrix.origin[0]=product.matrix.origin[0]=start;
        input.matrix.shape[0]=product.matrix.shape[0]=panel;
      });
      event_.panel=start/panel;++stats_.panels;
      Gemm(session,Op::kNoTranspose,Op::kNoTranspose,input,boundary,product);
    }
  }else ++stats_.panels;
  stats_.closed_cache_local_values+=Mul(source.matrix.storage_elements,right?S(2):S(1));
  stats_.fused_closure_queries+=queries.size();
  const auto loc=session.LocalLayout(source.matrix.global_shape,tile);
  event_.panel_count=groups;event_.panel=0;
  // Retain one physical scratch vector for all operator groups. Only virtual
  // columns owned here contribute; the scalar reduction combines ranks once.
  for(S begin=0;begin<queries.size();){
    S end=begin+1;const S flip=(*actions)[(*order)[begin]].flip;
    while(end<queries.size()&&(*actions)[(*order)[end]].flip==flip)++end;
    event_.query=(*order)[begin];event_.query_id=ids[event_.query];
    const double began=MPI_Wtime();int actual=1;
    LocalPhase([&]{
      if(loc.local_columns){
#if defined(_OPENMP)
        const int desired=source.matrix.storage_elements<16384?1:Int(active_threads_);
#pragma omp parallel num_threads(desired) reduction(max:actual)
        {
          actual=omp_get_num_threads();
#pragma omp for schedule(static)
#endif
          for(S p=0;p<s.d;++p){
            C sum{};for(S j=0;j<loc.local_columns;++j)
              sum+=std::conj(Complex(source.matrix.data[j*source.matrix.leading_dimension+(p^flip)]))*
                  Complex(weighted.matrix.data[j*weighted.matrix.leading_dimension+p]);
            (*physical)[p]=sum;
          }
#if defined(_OPENMP)
        }
#pragma omp parallel for num_threads(desired) schedule(static)
#endif
        for(S at=begin;at<end;++at){
          const S q=(*order)[at];C sum{};
          for(S p=0;p<s.d;++p)sum+=(*physical)[p]*Sign(p,(*actions)[q].sign);
          (*sums)[q]=sum;
        }
      }
      for(S at=begin;at<end;++at)Finite((*sums)[(*order)[at]]);
    });
    stats_.local_contraction_seconds+=MPI_Wtime()-began;observed_=std::max(observed_,S(actual));
    stats_.local_dot_calls+=end-begin;++stats_.local_dot_batches;++stats_.deferred_local_groups;
    ++stats_.closed_cache_groups;++stats_.local_panel_views;
    if(begin)++stats_.panel_source_reuses;
    Emit("local_group");++event_.panel;begin=end;
  }
  // Resolve all deferred local/progress errors before entering the reduction.
  Phase(comm_,[]{});
  const double began=MPI_Wtime();C dummy{};
  Mpi(MPI_Reduce(sums->data(),rank_==owner?total->data():&dummy,Int(queries.size()),
      MPI_CXX_DOUBLE_COMPLEX,MPI_SUM,Int(owner),comm_));
  stats_.communication_seconds+=MPI_Wtime()-began;
  if(rank_!=owner)stats_.remote_sent_bytes+=Mul(queries.size(),sizeof(C));
  Phase(comm_,[&]{
    if(rank_==owner)for(S q=0;q<queries.size();++q){
      const C value=(*total)[q]*(*actions)[q].coefficient*(*left[q])[0];
      Finite(value);output[q][0]=value;
    }
    stats_.boundary_exports+=queries.size();event_.panel=groups-1;Emit("end");
  });
  return true;
}
