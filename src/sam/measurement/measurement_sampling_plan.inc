// Generic conditional weights have two GEMM layouts and a live reshape.
// Keep this admission separate from the scalar-prefix/terminal degeneracies.
struct SamplingPanelBudget {S count,library_bytes;};
SamplingPanelBudget GenericSamplingPanel(S block,S rows,S owner,bool right,S fallback){
  const auto grids=[&](S panel){return std::array<std::array<S,2>,2>{
      Grid(rows,Mul(panel,shape_.r),shape_.l),Grid(Mul(rows,panel),shape_.r,shape_.r)};};
  const auto blocks=[&](S panel){
    const auto geometry=grids(panel);std::array<std::uint64_t,4> local{},common{};
    for(S i=0;i<2;++i){auto& session=Session(geometry[i]);
      Phase(comm_,[&]{using QueryBlock=int(*)(const int*,const char*);
        const auto query=reinterpret_cast<QueryBlock>(dlsym(RTLD_DEFAULT,"pilaenv_"));
        const int context=session.borrowed_context();const char precision='Z';
        const int value=query?query(&context,&precision):0;const S nb=value>0?S(value):0;
        local[2*i]=nb;local[2*i+1]=UINT64_MAX-nb;
      });
    }
    Mpi(MPI_Allreduce(local.data(),common.data(),4,MPI_UINT64_T,MPI_MIN,comm_));
    std::array<S,2> result{};
    for(S i=0;i<2;++i)if(common[2*i]&&common[2*i]==UINT64_MAX-common[2*i+1])result[i]=S(common[2*i]);
    return result;
  };
  auto nb=blocks(fallback);if(!nb[0]||!nb[1])return {fallback,0};
  const auto bytes_for=[&](S panel){
    const auto grid=grids(panel);
    const std::array<S,2> tile{KernelTile(grid[0],rows,Mul(panel,shape_.r),shape_.l),
        KernelTile(grid[1],Mul(rows,panel),shape_.r,shape_.r)};
    const auto axis=[&](S which,S dimension,S direction){return LocalCount(dimension,tile[which],
        direction?rank_%grid[which][1]:rank_/grid[which][1],grid[which][direction]);};
    bool lp64=true;
    const auto local=[&](S which,S m,S n){const S count=Mul(std::max<S>(1,axis(which,m,0)),axis(which,n,1));
      if(count>S(INT_MAX))lp64=false;
      return count;};
    const S wide=Mul(panel,shape_.r),tall=Mul(panel,rows);
    // Prefix, source, first product, reshaped product, optional weighted result
    // and right boundary. Sum their storage even when lifetimes only overlap
    // partially; include descriptor padding for ranks with no local rows.
    S tensors=Add(Add(local(0,rows,shape_.l),local(0,shape_.l,wide)),
        Add(local(0,rows,wide),local(1,tall,shape_.r)));
    if(right)tensors=Add(tensors,Add(local(1,tall,shape_.r),local(1,shape_.r,shape_.r)));
    S bytes=Add(Mul(tensors,sizeof(N)),Mul(tall,(rank_==owner?2:1)*sizeof(C)));
    const auto library=[&](S which,S m,S n,S k){
      // Netlib PB_CpgemmAB/AC/BC allocate algorithmic-block-width panels
      // along local M, N and both K axes (including packing/output panels).
      // Four complex buffers per edge conservatively cover these lifetimes.
      // This reserves provider workspace; it is not a measurement of MPI RSS.
      const S edges=Add(Add(axis(which,m,0),axis(which,n,1)),
          Add(axis(which,k,0),axis(which,k,1)));
      return Mul(4*sizeof(N),Mul(nb[which],std::max<S>(1,edges)));
    };
    const S allowance=std::max(library(0,rows,wide,shape_.l),right?library(1,tall,shape_.r,shape_.r):S(0));
    if(!lp64||allowance>S(INT_MAX))return std::pair<S,S>{std::numeric_limits<S>::max(),0};
    bytes=Add(bytes,Add(allowance,Add(Mul(safety,12),Mul(world_,1024))));
    if(state_.native_storage())bytes=Add(bytes,NativeMeasurementPanelPlan::MetadataBytes(state_.native_storage()->blocks()[block]));
    return std::pair<S,S>{bytes,allowance};
  };
  const auto available=[&]{const auto h=Headroom();S bytes=std::min(h.available_workspace_bytes,h.available_resident_bytes);
    if(h.available_total_bytes)bytes=std::min(bytes,*h.available_total_bytes);
    return bytes;};
  std::uint64_t feasible=0,shared=0;
  Phase(comm_,[&]{const S bytes=available(),limit=std::min({shape_.d,S(INT_MAX)/shape_.l,S(INT_MAX)/shape_.r,S(INT_MAX)/rows});
    S bit=0;for(S panel=1;panel<=limit;panel*=2,++bit){
      // Uncommitted half is reserved for bounded source fan-in and reshape
      // routing. Complete masks matter because local grid storage is not monotone.
      if(bytes_for(panel).first<=bytes/2)feasible|=UINT64_C(1)<<bit;
      if(panel>limit/2)break;
    }
  });
  Mpi(MPI_Allreduce(&feasible,&shared,1,MPI_UINT64_T,MPI_BAND,comm_));
  S agreed=0;for(S bit=0;bit<sizeof(shared)*CHAR_BIT;++bit)if(shared&(UINT64_C(1)<<bit))agreed=S{1}<<bit;
  if(agreed<=fallback)return {fallback,0};
  // Requery BOTH actual selected BLACS contexts; optional planning falls back
  // on a missing provider, rank disagreement or an inadmissible changed block.
  nb=blocks(agreed);if(!nb[0]||!nb[1])return {fallback,0};
  SamplingPanelBudget result{agreed,0};int fits=0,all=0;
  Phase(comm_,[&]{const auto cost=bytes_for(agreed);fits=cost.first<=available()/2;result.library_bytes=cost.second;});
  Mpi(MPI_Allreduce(&fits,&all,1,MPI_INT,MPI_MIN,comm_));
  if(!all)return {fallback,0};
  event_.panel_count=shape_.d/agreed;return result;
}
// Probability kernels use distributed local shapes, not the replicated
// l*r-per-panel bound needed by the general operator contraction fallback.
std::array<S,2> SamplingRowGrid(S rows,S panel)const{
  const std::array<S,2> cdf{world_,1};
  if(static_cast<long double>(rows)*panel*shape_.l<32768.0L)return cdf;
  const S cdf_tile=KernelTile(cdf,rows,panel,shape_.l);
  const long double receive=static_cast<long double>(LocalCount(rows,cdf_tile,0,world_))*panel;
  const auto cost=[&](std::array<S,2> grid){
    const S tile=KernelTile(grid,rows,panel,shape_.l);
    // Coordinate zero bounds the largest block-cyclic allocation, including
    // tails/empty ranks. Peak local arithmetic penalizes wasted rank capacity.
    const long double send=static_cast<long double>(LocalCount(rows,tile,0,grid[0]))*
        LocalCount(panel,tile,0,grid[1]);
    // The route carries squared norms (double), not complex amplitudes. Use
    // the larger actual send/receive ownership as a conservative payload bound
    // (self traffic is included), in the same complex-element cost units.
    // This is a deterministic cost proxy, never a wall-time prediction.
    const long double route=grid==cdf?0:(static_cast<long double>(sizeof(double))/sizeof(N))*std::max(send,receive);
    return GridCost(rows,panel,shape_.l,grid)+static_cast<long double>(shape_.l)*send+route;
  };
  auto best=cdf;long double value=cost(best);
  for(S pr=1;pr<=world_;++pr)if(world_%pr==0){const std::array<S,2> candidate{pr,world_/pr};
    const auto next=cost(candidate);if(next<value){best=candidate;value=next;}}
  return best;
}
SamplingPanelBudget SamplingPanel(S block,S rows,bool scalar,S fallback){
  const auto old_grid=scalar?Grid(fallback,shape_.r,shape_.r):SamplingRowGrid(rows,fallback);
  auto& session=Session(old_grid);S nb=0;
  Phase(comm_,[&]{
    using QueryBlock=int(*)(const int*,const char*);
    const auto query=reinterpret_cast<QueryBlock>(dlsym(RTLD_DEFAULT,"pilaenv_"));
    if(query){const int context=session.borrowed_context();const char precision='Z';
      const int value=query(&context,&precision);if(value>0)nb=S(value);}
  });
  const std::array<std::uint64_t,2> wire{nb,UINT64_MAX-nb};std::array<std::uint64_t,2> common{};
  Mpi(MPI_Allreduce(wire.data(),common.data(),2,MPI_UINT64_T,MPI_MIN,comm_));
  Phase(comm_,[&]{if(common[0])Need(common[0]==UINT64_MAX-common[1],"sampling PBLAS block size differs");});
  if(!common[0])return {fallback,0};
  nb=S(common[0]);std::uint64_t feasible=0;
  const auto bytes_for=[&](S panel)->std::pair<S,S>{
    const S m=scalar?panel:rows,n=scalar?shape_.r:panel,k=scalar?shape_.r:shape_.l;
    const auto grid=scalar?Grid(m,n,k):SamplingRowGrid(rows,panel);
    const S tile=KernelTile(grid,m,n,k),pr=rank_/grid[1],pc=rank_%grid[1];
    const auto local=[&](S a,S b){return Mul(std::max<S>(1,LocalCount(a,tile,pr,grid[0])),LocalCount(b,tile,pc,grid[1]));};
    // Prefix/source, output and possible scalar transform are all live. Extra
    // copies cover reduction buffers and descriptor/call preparation.
    S tensors=scalar?Add(Mul(3,local(panel,shape_.r)),local(shape_.r,shape_.r)):
        Add(Add(local(rows,shape_.l),local(shape_.l,panel)),local(rows,panel));
    S bytes=Mul(tensors,sizeof(N));
    if(scalar)bytes=Add(bytes,Mul(panel,2*sizeof(C)));
    else{
      const S cdf_tile=KernelTile({world_,1},rows,panel,shape_.l);
      bytes=Add(bytes,Add(MeasurementProbabilityPanel::MetadataBytes(rows,world_),
          Mul(sizeof(double),Add(local(rows,panel),Mul(LocalCount(rows,cdf_tile,rank_,world_),panel)))));
    }
    // Provider's actual algorithmic block and conservative local/global edge
    // allowance. Reserve it in the ledger, separately from matrix allocations.
    const S library=Mul(4*sizeof(N),Mul(nb,Add(Add(m,n),k)));
    bytes=Add(bytes,Add(library,Add(Mul(safety,12),Mul(world_,1024))));
    if(state_.native_storage())bytes=Add(bytes,NativeMeasurementPanelPlan::MetadataBytes(state_.native_storage()->blocks()[block]));
    return {bytes,library};
  };
  Phase(comm_,[&]{
    const auto h=Headroom();S bytes=std::min(h.available_workspace_bytes,h.available_resident_bytes);
    if(h.available_total_bytes)bytes=std::min(bytes,*h.available_total_bytes);
    // Keep half of live headroom for bounded source fan-in/routing and library
    // allocation variation. The source remains in its original MPS network.
    const S limit=std::min({shape_.d,S(INT_MAX)/shape_.l,S(INT_MAX)/shape_.r,S(INT_MAX)/rows});
    S bit=0;
    for(S panel=1;panel<=limit;panel*=2,++bit){
      if(bytes_for(panel).first<=bytes/2)feasible|=UINT64_C(1)<<bit;
      if(panel>limit/2)break;
    }
  });
  std::uint64_t shared=0;
  Mpi(MPI_Allreduce(&feasible,&shared,1,MPI_UINT64_T,MPI_BAND,comm_));
  S agreed=0;for(S bit=0;bit<sizeof(shared)*CHAR_BIT;++bit)
    if(shared&(UINT64_C(1)<<bit))agreed=S{1}<<bit;
  // Optional path never shrinks a previously admitted legacy panel. A small
  // budget or unknown provider retains the existing bounded implementation.
  if(agreed<=fallback)return {fallback,0};
  // Grid/tile changes need not be monotone in memory. Intersect complete
  // feasibility masks, then query the actual selected BLACS context again.
  const auto grid=scalar?Grid(agreed,shape_.r,shape_.r):SamplingRowGrid(rows,agreed);
  auto& selected=Session(grid);std::array<std::uint64_t,3> selected_local{},selected_common{};
  SamplingPanelBudget result{agreed,0};
  Phase(comm_,[&]{
    using QueryBlock=int(*)(const int*,const char*);
    const auto query=reinterpret_cast<QueryBlock>(dlsym(RTLD_DEFAULT,"pilaenv_"));
    const int context=selected.borrowed_context();const char precision='Z';
    const int value=query?query(&context,&precision):0;
    selected_local[1]=UINT64_MAX;
    if(value<=0)return;
    nb=S(value);const auto cost=bytes_for(result.count);
    const auto h=Headroom();S bytes=std::min(h.available_workspace_bytes,h.available_resident_bytes);
    if(h.available_total_bytes)bytes=std::min(bytes,*h.available_total_bytes);
    selected_local={nb,UINT64_MAX-nb,cost.first<=bytes/2?UINT64_C(1):UINT64_C(0)};
    result.library_bytes=cost.second;
  });
  Mpi(MPI_Allreduce(selected_local.data(),selected_common.data(),3,MPI_UINT64_T,MPI_MIN,comm_));
  if(!selected_common[0]||!selected_common[2]||
      selected_common[0]!=UINT64_MAX-selected_common[1])return {fallback,0};
  event_.panel_count=shape_.d/result.count;return result;
}
