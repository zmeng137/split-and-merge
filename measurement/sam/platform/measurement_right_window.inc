detail::RightWindowBudget RightWindow(S block,ScalapackNativeGemm& session,S tile,S fallback,S source_copies=1,S result_copies=1,S extra_fixed=0){
  if(fallback>=shape_.d)return {fallback,0};
  std::array<std::uint64_t,2> provider{0,UINT64_MAX},agreed{};
  Phase(comm_,[&]{
    using QueryBlock=int(*)(const int*,const char*);
    const auto query=reinterpret_cast<QueryBlock>(dlsym(RTLD_DEFAULT,"pilaenv_"));
    if(query){const int context=session.borrowed_context();const char precision='Z';
      const int value=query(&context,&precision);if(value>0)provider={S(value),UINT64_MAX-S(value)};}
  });
  Mpi(MPI_Allreduce(provider.data(),agreed.data(),2,MPI_UINT64_T,MPI_MIN,comm_));
  if(!agreed[0]||agreed[0]!=UINT64_MAX-agreed[1])return {fallback,0};
  detail::RightWindowBudget local{fallback,0};S available=0,fixed=0;
  const auto storage=[&](S rows,S columns){return session.LocalLayout({rows,columns},tile).storage_elements;};
  Phase(comm_,[&]{
    const auto h=Headroom();available=std::min(h.available_resident_bytes,h.available_workspace_bytes);
    if(h.available_total_bytes)available=std::min(available,*h.available_total_bytes);
    fixed=Add(extra_fixed,Add(Mul(safety,12),Mul(world_,1024)));
    if(state_.native_storage())fixed=Add(fixed,NativeMeasurementPanelPlan::MetadataBytes(state_.native_storage()->blocks()[block]));
    local=detail::PlanRightWindow(shape_.l,shape_.d,fallback,S(agreed[0]),available,fixed,storage,source_copies,result_copies);
  });
  const std::uint64_t candidate=local.count;std::uint64_t common=0;
  Mpi(MPI_Allreduce(&candidate,&common,1,MPI_UINT64_T,MPI_MIN,comm_));
  if(common<=fallback)return {fallback,0};
  // Fixed layout makes all smaller powers of two feasible on every rank.
  // Recompute the allowance for the collectively selected window only.
  detail::RightWindowBudget result{fallback,0};
  Phase(comm_,[&]{result=detail::PlanRightWindow(shape_.l,S(common),fallback,S(agreed[0]),available,fixed,storage,source_copies,result_copies);});
  event_.panel_count=shape_.d/result.count;return result;
}
