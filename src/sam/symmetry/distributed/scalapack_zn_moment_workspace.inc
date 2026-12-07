// Private sweep state. Included in the moments implementation's namespace.
struct MomentProgress {
  const NativeZnMomentProgressObserver& observer;
  NativeZnMomentStatistics& statistics;
  double started=MPI_Wtime(),last=started;
  std::exception_ptr deferred_error{};
  void Emit(const char* stage,S completed,bool force=false){
    if(deferred_error)std::rethrow_exception(deferred_error);
    if(!observer)return;
    const double now=MPI_Wtime();
    if(!force&&now-last<30)return;
    observer({stage,completed,static_cast<S>(statistics.physical_terms),now-started,
        std::strcmp(stage,"begin")==0?nullptr:&statistics});
    last=now;
  }
  void ObserveLocal(const char* stage,S completed)noexcept{
    if(deferred_error)return;
    try{Emit(stage,completed);}catch(...){deferred_error=std::current_exception();}
  }
};

struct MomentBuffer {
  std::optional<local::MemoryReservation> lease;
  std::unique_ptr<Complex[]> values;
  S elements=0;
  void Reset(){values.reset();lease.reset();elements=0;}
  void Allocate(const ScalapackNativeGemm& s,S count){
    Require(!values&&!lease,"Zn moment buffer reused before release");
    lease.emplace(s.ledger()->ReserveWorkspace(Mul(count,sizeof(Complex))));
    values=std::make_unique<Complex[]>(count);elements=count;
  }
  void Take(MomentBuffer& source){
    Reset();lease=std::move(source.lease);values=std::move(source.values);
    elements=source.elements;source.elements=0;source.lease.reset();
  }
};

struct MomentWorkspace {
  MPI_Comm team=MPI_COMM_NULL,local_team=MPI_COMM_NULL,stripe_team=MPI_COMM_NULL;
  S world=0,workers=0,index=0,lanes=1;
  MomentBuffer cache;
  std::optional<local::MemoryReservation> topology_lease;
  std::unique_ptr<S[]> nodes,sorted,map,proposed;
  std::unique_ptr<int[]> counts,displacements;
  std::array<S,max_charges> dimensions{},offsets{};
  S charges=0,elements=0;
  bool valid=false,materialized=true;
  ~MomentWorkspace(){
    int initialized=0,finalized=0;MPI_Initialized(&initialized);
    if(initialized)MPI_Finalized(&finalized);
    if(initialized&&!finalized)for(auto* c:{&team,&local_team,&stripe_team})
      if(*c!=MPI_COMM_NULL)MPI_Comm_free(c);
  }
  bool active()const{return index<workers;}
  S Rank(S worker)const{
    Require(worker<workers,"Zn moment worker exceeds team");
    return lanes>1?map[worker]:Mul(worker,world)/workers;
  }
  S ProposedRank(S worker,S count,S width,S size)const{
    return width>1?proposed[worker]:Mul(worker,size)/count;
  }
  bool SameMap(S count,S width)const{
    if(workers!=count||lanes!=width)return false;
    for(S i=0;i<count;++i)if(Rank(i)!=ProposedRank(i,count,width,world))return false;
    return true;
  }
  void Clear(){cache.Reset();valid=false;materialized=true;elements=charges=0;}
  bool Discover(const ScalapackNativeGemm& s,NativeZnMomentStatistics& stats){
    if(nodes)return true;
    const native_runtime::Measure timer(&stats.team_setup_seconds);
    const auto comm=s.borrowed_communicator();const S size=s.logical_size();
    int ready=0,all_ready=0;
    Phase(comm,[&]{try{
      // Four rank maps, gather counts/displacements and a conservative O(P)
      // MPI group bookkeeping envelope. MPI-internal allocations are opaque.
      topology_lease.emplace(s.ledger()->ReserveWorkspace(Add(Mul(size,4*sizeof(S)+10*sizeof(int)),4*sizeof(MPI_Comm))));
      nodes=std::make_unique<S[]>(size);sorted=std::make_unique<S[]>(size);
      map=std::make_unique<S[]>(size);proposed=std::make_unique<S[]>(size);
      counts=std::make_unique<int[]>(size);displacements=std::make_unique<int[]>(size);ready=1;
    }catch(const local::ResourceLimit&){}catch(const std::bad_alloc&){} });
    Mpi(MPI_Allreduce(&ready,&all_ready,1,MPI_INT,MPI_MIN,comm));
    if(!all_ready){nodes.reset();sorted.reset();map.reset();proposed.reset();counts.reset();displacements.reset();topology_lease.reset();return false;}
    MPI_Comm shared=MPI_COMM_NULL;
    int status=MPI_Comm_split_type(comm,MPI_COMM_TYPE_SHARED,static_cast<int>(s.logical_rank()),MPI_INFO_NULL,&shared);
    Phase(comm,[&]{Mpi(status);});
    U rank=s.logical_rank(),leader=0;
    status=MPI_Allreduce(&rank,&leader,1,MPI_UINT64_T,MPI_MIN,shared);
    const int released=MPI_Comm_free(&shared);
    Phase(comm,[&]{Mpi(status);Mpi(released);});
    static_assert(sizeof(S)==sizeof(U),"native rank map requires 64-bit size type");
    Mpi(MPI_Allgather(&leader,1,MPI_UINT64_T,nodes.get(),1,MPI_UINT64_T,comm));
    for(S i=0;i<size;++i)sorted[i]=i;
    std::sort(sorted.get(),sorted.get()+size,[&](S a,S b){return nodes[a]!=nodes[b]?nodes[a]<nodes[b]:a<b;});
    return true;
  }
  void Select(const ScalapackNativeGemm& s,S count,S width,NativeZnMomentStatistics& stats){
    const native_runtime::Measure timer(&stats.team_setup_seconds);
    if(SameMap(count,width)&&world==s.logical_size())return;
    Require(!valid,"Zn moment team changed with an unconsumed environment");
    const auto comm=s.borrowed_communicator();
    for(auto* c:{&team,&local_team,&stripe_team}){
      const int status=*c==MPI_COMM_NULL?MPI_SUCCESS:MPI_Comm_free(c);
      Phase(comm,[&]{Mpi(status);});
    }
    world=s.logical_size();workers=count;lanes=width;index=workers;
    for(S i=0;i<workers;++i){
      const S rank=ProposedRank(i,count,width,world);if(width>1)map[i]=rank;
      if(rank==s.logical_rank())index=i;
    }
    const auto split=[&](int color,int key,MPI_Comm* result){
      const int status=MPI_Comm_split(comm,active()?color:MPI_UNDEFINED,key,result);
      Phase(comm,[&]{Mpi(status);if(active())Mpi(MPI_Comm_set_errhandler(*result,MPI_ERRORS_RETURN));});
    };
    split(0,active()?static_cast<int>(index):0,&team);
    if(lanes>1){
      split(static_cast<int>(index/lanes),static_cast<int>(index%lanes),&local_team);
      split(static_cast<int>(index%lanes),static_cast<int>(index/lanes),&stripe_team);
    }
    ++stats.team_map_changes;
  }
  bool Matches(const NativeZnMomentEnvironment& env)const{
    if(!valid||charges!=env.bond_dimensions.size())return false;
    for(S q=0;q<charges;++q)if(dimensions[q]!=env.bond_dimensions[q])return false;
    return true;
  }
};

// Same arbitrary rank mapping for forward/import and deferred export. No
// dependency on a power-of-two grid, charge count or a particular chi.
struct MomentCoordinate {S charge,channel,row,column;};
MomentCoordinate DecodeEnvironment(S key,const std::array<S,max_charges>& offsets,
                                  const std::vector<S>& dimensions){
  for(S q=0;q<dimensions.size();++q){
    const S d=dimensions[q],square=Mul(d,d),span=Mul(3,square);
    if(key>=offsets[q]&&key-offsets[q]<span){
      const S relative=key-offsets[q],coordinate=relative%square;
      return {q,relative/square,coordinate%d,coordinate/d};
    }
  }
  throw local::LocalInputError("Zn environment route index exceeds layout");
}

struct EnvironmentSource {
  const NativeGemmMatrixView* view=nullptr;
  ScalapackLocalMatrixLayout local{};
  S begin=0,end=0,offset=0;
};

template<class Read,class Owner,class Write>
void RouteEnvironment(const ScalapackNativeGemm& s,S count,S maximum,S receive_bound,S budget,
    Read read,Owner owner,Write write,NativeZnMomentStatistics& stats){
  const native_runtime::Measure timer(&stats.environment_transfer_seconds);
  const S ranks=s.logical_size();
  const S peers=Mul(ranks,7*sizeof(int)),minimum=Add(ranks,1);
  Require(budget>peers&&budget-peers>=Add(Mul(minimum,sizeof(Entry)),2*sizeof(Entry)+sizeof(S)),
      "Zn environment transport lacks admitted route headroom");
  const S variable=budget-peers;
  const S mpi_entries=static_cast<S>(std::numeric_limits<int>::max())/sizeof(Entry);
  Require(minimum<=mpi_entries,"Zn environment peer count exceeds MPI range");
  const S receive=std::max(minimum,std::min({receive_bound,variable/2/sizeof(Entry),mpi_entries}));
  const S frame=std::max<S>(1,std::min({maximum,mpi_entries,
      (variable-Mul(receive,sizeof(Entry)))/(2*sizeof(Entry)+sizeof(S))}));
  const S legacy_frame=std::max<S>(1,std::min(frame,receive/ranks));
  const NativeTensorRoutePlan plan{frame,receive,RouteBytes(ranks,frame,receive),true};
  Require(plan.workspace_bytes<=budget,"Zn environment route exceeds admitted budget");
  native_runtime::Route(s.borrowed_communicator(),s.ledger(),count,legacy_frame,
      read,owner,write,&stats.environment_route,true,0,native_runtime::EmptyRoutePreparation{},plan);
  ++stats.environment_route_passes;
}

void ImportEnvironment(const ScalapackNativeGemm& s,const NativeZnMomentEnvironment& left,
    const StreamTraversal& traversal,MomentWorkspace& work,Complex* input,S route_budget,
    NativeZnMomentStatistics& stats){
  std::array<EnvironmentSource,3*max_charges> sources{};
  S source_count=0,segments=0,maximum=0;
  for(S q=0;q<left.bond_dimensions.size();++q){
    const S d=left.bond_dimensions[q];if(!d)continue;
    for(S channel=0;channel<3;++channel){
      const auto& view=left.moments[q][channel];const auto loc=s.LocalLayout(view.shape,view.tile);
      const S end=Add(source_count,loc.local_elements);
      maximum=Add(maximum,SourceUpper(s,view,d));
      if(loc.local_elements)sources[segments++]={&view,loc,source_count,end,Add(traversal.left[q],Mul(channel,Mul(d,d)))};
      source_count=end;
    }
  }
  RouteEnvironment(s,source_count,std::max<S>(1,maximum),
      Add((traversal.environment-1)/work.workers,1),route_budget,
      [&](S at){
        const auto found=std::upper_bound(sources.begin(),sources.begin()+segments,at,
            [](S i,const EnvironmentSource& source){return i<source.end;});
        Require(found!=sources.begin()+segments,"Zn environment source index exceeds shards");
        const auto& v=*found->view;const S local=at-found->begin;
        const S i=local%found->local.local_rows,j=local/found->local.local_rows;
        const S row=panel::Global(i,v.tile,s.grid()[0],found->local.process_row);
        const S col=panel::Global(j,v.tile,s.grid()[1],found->local.process_column);
        const auto z=v.data[i+j*v.leading_dimension];
        if(!std::isfinite(z.real)||!std::isfinite(z.imag))throw local::NumericalFailure("Zn imported environment is nonfinite");
        return Entry{Add(found->offset,Add(row,Mul(v.shape[0],col))),z};
      },[&](S key){return std::pair<S,S>{work.Rank(key%work.workers),key};},
      [&](S key,N value){
        Require(work.active()&&key<traversal.environment,"Zn imported environment destination differs");
        input[key]={value.real,value.imag};
      },stats);
  {
    const native_runtime::Measure timer(&stats.reduction_seconds);
    Phase(s.borrowed_communicator(),[&]{if(work.active())SumComplex(work.team,input,traversal.environment);});
  }
  ++stats.environment_reductions;
  if(work.active())stats.reduction_payload_bytes+=Mul(traversal.environment,sizeof(Complex));
}

void MaterializeEnvironment(const ScalapackNativeGemm& s,const NativeZnMomentEnvironment& out,
    MomentWorkspace& work,S route_budget,NativeZnMomentStatistics& stats){
  if(!work.valid||work.materialized)return;
  Require(work.Matches(out),"Zn cached environment shape differs from its private owner");
  const S maximum=(work.elements-1)/work.workers+1;
  const S count=work.active()&&work.index<work.elements?(work.elements-1-work.index)/work.workers+1:0;
  S receive=0;
  for(S q=0;q<out.bond_dimensions.size();++q){const S d=out.bond_dimensions[q];
    if(d)receive=Add(receive,Mul(3,SourceUpper(s,out.moments[q][0],d)));}
  RouteEnvironment(s,count,maximum,receive,route_budget,
      [&](S at){const S key=Add(work.index,Mul(at,work.workers));const auto z=work.cache.values[key];
        return Entry{key,{z.real(),z.imag()}};},
      [&](S key){
        const auto p=DecodeEnvironment(key,work.offsets,out.bond_dimensions);
        const auto& v=out.moments[p.charge][p.channel];
        const S slot=Add(Mul((p.row/v.tile)%s.grid()[0],s.grid()[1]),(p.column/v.tile)%s.grid()[1]);
        return std::pair<S,S>{s.rank_order()[slot],key};
      },[&](S key,N z){
        const auto p=DecodeEnvironment(key,work.offsets,out.bond_dimensions);
        const auto& v=out.moments[p.charge][p.channel];
        const S i=Add(Mul(p.row/v.tile/s.grid()[0],v.tile),p.row%v.tile);
        const S j=Add(Mul(p.column/v.tile/s.grid()[1],v.tile),p.column%v.tile);
        v.data[i+j*v.leading_dimension]=z;
      },stats);
  work.materialized=true;++stats.cache_materializations;
}

// Each old replica contributes only its cyclic ownership share. The new
// members receive unique keys and sum once; no parent-grid intermediate.
void HandoffEnvironment(const ScalapackNativeGemm& s,MomentBuffer& old,S old_workers,S old_index,
    S elements,MomentWorkspace& work,Complex* input,S route_budget,NativeZnMomentStatistics& stats){
  const native_runtime::Measure timer(&stats.cache_handoff_seconds);
  const S maximum=(elements-1)/old_workers+1;
  const S count=old_index<old_workers&&old_index<elements?(elements-1-old_index)/old_workers+1:0;
  RouteEnvironment(s,count,maximum,(elements-1)/work.workers+1,route_budget,
      [&](S at){const S key=Add(old_index,Mul(at,old_workers));const auto z=old.values[key];
        return Entry{key,{z.real(),z.imag()}};},
      [&](S key){return std::pair<S,S>{work.Rank(key%work.workers),key};},
      [&](S key,N z){Require(work.active()&&key<elements,"Zn cache handoff exceeds destination");input[key]={z.real,z.imag};},stats);
  Phase(s.borrowed_communicator(),[&]{if(work.active())SumComplex(work.team,input,elements);});
  ++stats.cache_handoffs;++stats.environment_reductions;
  if(work.active())stats.reduction_payload_bytes+=Mul(elements,sizeof(Complex));
  old.Reset();
}
