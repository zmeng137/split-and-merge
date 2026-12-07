// R=1 mirror of the closed first-block cache. B[p,i]=A[i,p,0] keeps
// physical permutations local and distributes virtual columns over all ranks.
// Only B survives a graph batch; Y=B*E is recomputed for each left environment.
bool Backend::ContractTerminalCache(S block,S owner,const std::vector<const Query*>& queries,
    const std::vector<const std::vector<C>*>& left,const std::vector<S>& ids,
    const std::vector<C>* right,std::vector<std::vector<C>>& output){
  const auto s=shape_;
  if(s.r!=1||s.l==1||queries.size()<2)return false;
  struct Release {
    Backend& backend;
    ~Release(){if(!backend.fixed_cache_scope_)backend.DropTerminalCache();}
  } release{*this};
  const std::array<S,2> grid{1,world_};
  S tile=1;int hit=0,all_hit=0;
  Phase(comm_,[&]{
    tile=KernelTile(grid,s.d,s.l,s.l);
    hit=terminal_cache_&&terminal_cache_->block==block&&
        terminal_cache_->source.layout.extents==std::vector<S>{s.l,s.d,1}&&
        terminal_cache_->source.layout.tile==tile;
  });
  Mpi(MPI_Allreduce(&hit,&all_hit,1,MPI_INT,MPI_MIN,comm_));
  if(!all_hit)DropTerminalCache();
  auto& session=Session(grid);
  // PILAENV's PBLAS block size is independent of the matrix descriptor tile.
  // Use the same LP64 two-argument ABI as PBLAS; no guess for an opaque vendor
  // implementation. If this optional query is unavailable, retain the fallback.
  S library_block=0;
  Phase(comm_,[&]{
    using QueryBlock=int(*)(const int*,const char*);
    const auto query=reinterpret_cast<QueryBlock>(dlsym(RTLD_DEFAULT,"pilaenv_"));
    if(query){const int context=session.borrowed_context();const char precision='Z';
      const int value=query(&context,&precision);if(value>0)library_block=S(value);
    }
  });
  const std::array<std::uint64_t,2> block_bounds{library_block,UINT64_MAX-library_block};
  std::array<std::uint64_t,2> common_block{};
  Mpi(MPI_Allreduce(block_bounds.data(),common_block.data(),2,MPI_UINT64_T,MPI_MIN,comm_));
  Phase(comm_,[&]{
    if(common_block[0]==0)library_block=0;
    else Need(common_block[0]==UINT64_MAX-common_block[1],"PBLAS library block size differs across ranks");
  });
  int admitted=0,common=0;
  Phase(comm_,[&]{
    if(!library_block||s.d>S(INT_MAX)||queries.size()>S(INT_MAX))return;
    const auto h=Headroom();
    S remaining=std::min(h.available_resident_bytes,h.available_workspace_bytes);
    if(h.available_total_bytes)remaining=std::min(remaining,*h.available_total_bytes);
    const auto charge=[&](std::initializer_list<S> factors){
      S bytes=1;for(S f:factors){if(f&&bytes>remaining/f)return false;bytes*=f;}
      remaining-=bytes;return true;
    };
    const S columns=LocalCount(s.l,tile,rank_,world_);
    // Source + product and physical scratch, actual block-cyclic local sizes.
    // Conservative boundary/library floor leaves room for session and routes.
    if(!charge({s.d,columns,sizeof(N),all_hit?S(1):S(2)})||
       !charge({s.d,sizeof(C)})||!charge({80,s.l,s.l})||
       !charge({4,sizeof(N),library_block,Add(tile,LocalCount(s.l,tile,0,world_))})||
       !charge({queries.size(),sizeof(PhysicalAction)+3*sizeof(S)+3*sizeof(C)+sizeof(std::vector<C>)})||
       !charge({safety,8})||!charge({world_,512}))return;
    if(state_.native_storage()&&!charge({NativeMeasurementPanelPlan::MetadataBytes(
        state_.native_storage()->blocks()[block])}))return;
    admitted=1;
  });
  Mpi(MPI_Allreduce(&admitted,&common,1,MPI_INT,MPI_MIN,comm_));
  if(!common){DropTerminalCache();return false;}
  event_.process_grid=grid;event_.next_grid=grid;
  std::optional<Buffer<PhysicalAction>> actions;
  std::optional<Buffer<S>> order;
  std::optional<Buffer<C>> sums,total,physical;
  C right_scalar{1};S groups=0;
  Phase(comm_,[&]{
    actions.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    order.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    sums.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    if(rank_==owner)total.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    physical.emplace(ledger_,s.d,local::MemoryKind::kWorkspace);
    if(right&&rank_==owner){Need(right->size()==1,"terminal cache right shape differs");right_scalar=right->at(0);Finite(right_scalar);}
    for(S q=0;q<queries.size();++q){
      (*actions)[q]=Compile(block,queries[q]->operators);(*order)[q]=q;
      Need((*actions)[q].flip<s.d&&(*actions)[q].sign<s.d,"terminal cache action outside block");
    }
    std::sort(order->begin(),order->end(),[&](S a,S b){return (*actions)[a].flip==(*actions)[b].flip?a<b:(*actions)[a].flip<(*actions)[b].flip;});
    for(S q=0;q<queries.size();++q)groups+=q==0||(*actions)[(*order)[q]].flip!=(*actions)[(*order)[q-1]].flip;
  });
  ++stats_.terminal_cache_batches;event_.panel=0;event_.panel_count=1;
  if(!all_hit){
    Emit("cache_import");
    NativeTensorLayout layout;
    Phase(comm_,[&]{layout={{s.l,s.d,1},{1},{0,2},tile};});
    auto source=Allocate(session,layout);
    ImportInto(session,block,0,s.d,false,source,0,true);
    Phase(comm_,[&]{terminal_cache_.emplace(TerminalCache{block,std::move(source)});});
    ++stats_.terminal_cache_imports;
    stats_.terminal_cache_local_values+=terminal_cache_->source.matrix.storage_elements;
  }else{++stats_.terminal_cache_hits;Emit("cache_hit");}
  const auto& source=terminal_cache_->source;
  auto boundary=Boundary(session,*left[0],owner,s.l,s.l,tile);
  auto weighted=Allocate(session,source.layout);
  // Both full matrices are already admitted. Window GEMM by a common maximum
  // local byte target, not the generic panel floor which charges extra copies.
  // Tile-aligned starts preserve PBLAS submatrix compatibility for odd grids.
  const S max_columns=std::max<S>(1,LocalCount(s.l,tile,0,world_));
  // Reserve a conservative PBLAS panel allowance in the ledger. Library
  // internal allocation is not a measured RSS/cgroup peak. Bound the window
  // by both a byte target and actual common headroom after resident matrices.
  S library_unit=0,library_fixed=0;std::uint64_t local_rows=0,common_rows=0;
  Phase(comm_,[&]{
    library_unit=Mul(4*sizeof(N),library_block);library_fixed=Mul(library_unit,max_columns);
    const auto h=Headroom();
    S free=std::min(h.available_workspace_bytes,h.available_resident_bytes);
    if(h.available_total_bytes)free=std::min(free,*h.available_total_bytes);
    const S reserve=Add(Add(Mul(safety,4),Mul(world_,512)),library_fixed);
    local_rows=free>reserve?(free-reserve)/library_unit:0;
  });
  Mpi(MPI_Allreduce(&local_rows,&common_rows,1,MPI_UINT64_T,MPI_MIN,comm_));
  S window=0;std::optional<local::MemoryReservation> library_memory;
  Phase(comm_,[&]{
    const S target=std::max(tile,(S(64)<<20)/sizeof(N)/2/max_columns/tile*tile);
    window=std::min({s.d,target,S(common_rows)/tile*tile});
    Need(window>0,"terminal cache library window exceeds admitted headroom");
    library_memory.emplace(ledger_->ReserveWorkspace(Add(library_fixed,Mul(window,library_unit))));
  });
  event_.panel_count=s.d/window+(s.d%window!=0);
  for(S start=0;start<s.d;start+=window){
    Tensor input,product;
    Phase(comm_,[&]{input=source;product=weighted;
      input.matrix.origin[0]=product.matrix.origin[0]=start;
      input.matrix.shape[0]=product.matrix.shape[0]=std::min(window,s.d-start);
    });
    event_.panel=start/window;++stats_.panels;
    Gemm(session,Op::kNoTranspose,Op::kNoTranspose,input,boundary,product);
  }
  const auto loc=session.LocalLayout(source.matrix.global_shape,tile);
  event_.panel_count=groups;event_.panel=0;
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
          for(S p=0;p<s.d;++p){C sum{};
            for(S j=0;j<loc.local_columns;++j)sum+=std::conj(Complex(source.matrix.data[j*source.matrix.leading_dimension+(p^flip)]))*Complex(weighted.matrix.data[j*weighted.matrix.leading_dimension+p]);
            (*physical)[p]=sum;
          }
#if defined(_OPENMP)
        }
#pragma omp parallel for num_threads(desired) schedule(static)
#endif
        for(S at=begin;at<end;++at){const S q=(*order)[at];C sum{};
          for(S p=0;p<s.d;++p)sum+=(*physical)[p]*Sign(p,(*actions)[q].sign);
          (*sums)[q]=sum;
        }
      }
      for(S at=begin;at<end;++at)Finite((*sums)[(*order)[at]]);
    });
    stats_.local_contraction_seconds+=MPI_Wtime()-began;observed_=std::max(observed_,S(actual));
    stats_.local_dot_calls+=end-begin;++stats_.local_dot_batches;++stats_.deferred_local_groups;
    ++stats_.terminal_cache_groups;++stats_.local_panel_views;
    if(begin)++stats_.panel_source_reuses;
    Emit("local_group");++event_.panel;begin=end;
  }
  Phase(comm_,[]{});
  const double began=MPI_Wtime();C dummy{};
  Mpi(MPI_Reduce(sums->data(),rank_==owner?total->data():&dummy,Int(queries.size()),MPI_CXX_DOUBLE_COMPLEX,MPI_SUM,Int(owner),comm_));
  stats_.communication_seconds+=MPI_Wtime()-began;
  if(rank_!=owner)stats_.remote_sent_bytes+=Mul(queries.size(),sizeof(C));
  Phase(comm_,[&]{
    if(rank_==owner)for(S q=0;q<queries.size();++q){const C z=(*total)[q]*(*actions)[q].coefficient*right_scalar;Finite(z);output[q][0]=z;}
    stats_.fused_closure_queries+=queries.size();stats_.boundary_exports+=queries.size();
    event_.panel=groups-1;Emit("end");
  });
  return true;
}
