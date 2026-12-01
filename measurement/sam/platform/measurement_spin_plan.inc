// Private scalar-prefix planning. Costs compare the same shared arithmetic;
// they are layout proxies, not predictions of remote wall time.
static long double SpinGridCost(S r,S d,S ranks,S halves,std::array<S,2> grid){
  // Include multiply-accumulate work per rank. Communication alone can prefer
  // many small groups even though each repeats the entire common Gram product.
  const long double arithmetic=static_cast<long double>(halves)*(d/2)*r*r/ranks;
  const long double products=static_cast<long double>(halves)*GridCost(r,r,d/2,grid);
  const long double route=grid[0]==1?0:static_cast<long double>(halves)*d*r/(2*ranks);
  return arithmetic+products+route;
}
static std::array<S,2> SpinGrid(S r,S d,S ranks,S halves){
  std::array<S,2> best{1,ranks};long double cost=SpinGridCost(r,d,ranks,halves,best);
  for(S rows=2;rows<=ranks;++rows)if(ranks%rows==0){
    const std::array<S,2> candidate{rows,ranks/rows};
    const auto value=SpinGridCost(r,d,ranks,halves,candidate);
    if(value<cost){best=candidate;cost=value;}
  }
  return best;
}
bool SpinSourceFits(S block,S d,S r,S tile,bool borrowed)const{
  if(d>S(INT_MAX)||r>S(INT_MAX)||d<2||(d&(d-1)))return false;
  const auto h=Headroom();S remaining=std::min(h.available_resident_bytes,h.available_workspace_bytes);
  if(h.available_total_bytes)remaining=std::min(remaining,*h.available_total_bytes);
  const auto charge=[&](std::initializer_list<S> factors){
    S bytes=1;for(S factor:factors){if(factor&&bytes>remaining/factor)return false;bytes*=factor;}
    remaining-=bytes;return true;
  };
  // Source, products, owner reconstruction, minimum input windows, routing and
  // library allowance. Output query storage is admitted by the calling graph.
  if((!borrowed&&!charge({d,LocalCount(r,tile,rank_,world_),sizeof(N)}))||
      !charge({r,r,160})||!charge({r,1024})||!charge({safety,12})||!charge({world_,1024}))return false;
  if((!group_source_||group_source_->original)&&state_.native_storage()&&!charge({NativeMeasurementPanelPlan::MetadataBytes(
      state_.native_storage()->blocks()[block])}))return false;
  return true;
}
struct SpinWindowBudget {S rows,library_bytes;};
SpinWindowBudget SpinWindow(const ScalapackNativeGemm& session,S d,S r,S tile,S source_columns){
  S library_block=0;
  Phase(comm_,[&]{
    using QueryBlock=int(*)(const int*,const char*);
    const auto query=reinterpret_cast<QueryBlock>(dlsym(RTLD_DEFAULT,"pilaenv_"));
    if(query){const int context=session.borrowed_context();const char precision='Z';
      const int value=query(&context,&precision);if(value>0)library_block=S(value);}
  });
  const std::array<std::uint64_t,2> bounds{library_block,UINT64_MAX-library_block};
  std::array<std::uint64_t,2> agreed{};
  Mpi(MPI_Allreduce(bounds.data(),agreed.data(),2,MPI_UINT64_T,MPI_MIN,comm_));
  Phase(comm_,[&]{if(agreed[0])Need(agreed[0]==UINT64_MAX-agreed[1],"spin prefix PBLAS block size differs across ranks");});
  // Preserve the prior conservative panel floor when the provider does not
  // expose its PBLAS block size. Do not infer it from the descriptor tile.
  if(!agreed[0])return {std::min(d/2,Panel(1)),0};
  S library_unit=0,library_fixed=0;
  Phase(comm_,[&]{library_unit=Mul(4*sizeof(N),S(agreed[0]));
    library_fixed=Mul(library_unit,std::max<S>(1,LocalCount(r,tile,0,session.grid()[1])));});
  std::uint64_t local_window=0,common=0;
  Phase(comm_,[&]{
    const auto h=Headroom();S bytes=std::min(h.available_resident_bytes,h.available_workspace_bytes);
    if(h.available_total_bytes)bytes=std::min(bytes,*h.available_total_bytes);
    // Already allocated source/products/reconstruction remain charged in the
    // ledger. Leave room for bounded routing and an external-library allowance;
    // this is not a proof of unreported BLACS/MPI allocations or node RSS.
    const S fixed=Add(Mul(safety,6),Add(Mul(world_,1024),Mul(Mul(r,r),64)));
    if(bytes<=fixed||library_fixed>=bytes-fixed)return;
    bytes-=fixed+library_fixed;
    const S limit=std::min(d/2,S(INT_MAX)/r);
    for(S window=1;window<=limit;window*=2){
      const S input=Mul(session.LocalLayout({window,r},tile).storage_elements,sizeof(N));
      const S source=Mul(Mul(window,source_columns),sizeof(N));
      // Two visible input windows plus space proportional to the larger source
      // or target layout for payload/packing and library work. Products exist.
      const S allowance=Add(Mul(2,std::max(input,source)),Mul(window,library_unit));
      if(input>bytes/2||allowance>bytes-2*input)break;
      local_window=window;
      if(window>limit/2)break;
    }
  });
  Mpi(MPI_Allreduce(&local_window,&common,1,MPI_UINT64_T,MPI_MIN,comm_));
  // The source-cache floor cannot know a provider's library block in advance.
  // Reject this optional route collectively; its caller releases all temporary
  // tensors before the original contraction path is selected.
  if(!common)return {0,0};
  return {S(common),Add(library_fixed,Mul(S(common),library_unit))};
}
