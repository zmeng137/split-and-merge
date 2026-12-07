// Included in native_mpo.cc beside CompleteColumn and FinishQuery.
bool BatchAll(MPI_Comm comm,bool local){
  int value=local;
  n::Reduce(comm,MPI_IN_PLACE,&value,1,MPI_INT,MPI_MIN);
  return value!=0;
}
bool AuthenticateFactor(const p::ScalapackNativeGemm& s,const PhysicalOperatorSource& source,
    S i,const Options& o,S limit,BatchResult& batch){
  const auto comm=s.borrowed_communicator();
  if(BatchAll(comm,source.VerifiedContent(i)))return true;
  bool fits=false;
  n::Phase(comm,[&]{
    if(!source.SupportsBatchAuthentication())return;
    const auto& d=source.catalog()[i];
    const S local=s.LocalLayout({2*d.right_dim,2*d.left_dim},o.tile).storage_elements;
    const S bytes=batch_prefix::BoundSum({ColumnFactorCache::MetadataBytes(1),
        batch_prefix::BoundProduct({local,sizeof(N)})});
    const auto room=s.ledger()->available_headroom();
    if(bytes>limit||bytes>room.available_resident_bytes)return;
    const S total=room.available_total_bytes.value_or(SIZE_MAX);
    if(total<bytes)return;
    const S workspace=std::min({o.workspace_limit_bytes,room.available_workspace_bytes,total-bytes});
    fits=!source.LoadRejection(i,s.logical_rank(),s.logical_size(),s.safety_reserve_bytes(),workspace);
  });
  if(!BatchAll(comm,fits))return false;
  const double start=MPI_Wtime();
  {
    PhysicalColumnFactors factor(s,source,i,1,o.tile,o.frame_elements,o.workspace_limit_bytes,0,0,0,
        batch.authentication_statistics);
    T transient;
    (void)factor.Get(0,transient);
  }
  batch.authentication_seconds+=MPI_Wtime()-start;
  return BatchAll(comm,source.VerifiedContent(i));
}
S MatchedSites(const p::ScalapackNativeGemm& s,const MpoQuery& a,const MpoQuery& b,
    S first,S end,S order,const MpsSiteMap* map,const Options& o,S limit,BatchResult& batch){
  const auto comm=s.borrowed_communicator();
  for(S col=first;col<end;++col){
    const auto site=SiteAt(map,col,order);
    const S last=n::Add(site.first_spin,n::Mul(site.width(),order));
    bool same=true;
    for(S i=site.first_spin;i<last;++i)same=same&&batch_prefix::SameFactorDescriptor(a,b,i);
    if(!same)return col;
    // Metadata for complete queries was collectively checked, while handle
    // aliasing and verification history may legitimately differ on each rank.
    if(!a.physical_source)continue;
    if(BatchAll(comm,a.physical_source==b.physical_source))continue;
    for(S i=site.first_spin;i<last;++i){
      if(BatchAll(comm,a.physical_source==b.physical_source||
          (a.physical_source->VerifiedContent(i)&&b.physical_source->VerifiedContent(i))))continue;
      if(!AuthenticateFactor(s,*a.physical_source,i,o,limit,batch)||
         !AuthenticateFactor(s,*b.physical_source,i,o,limit,batch)){
        ++batch.unverified_edges;return col;
      }
    }
  }
  return end;
}
struct RetainedCut {
  std::optional<local::MemoryReservation> descriptors;
  Environments environment;
  S bytes=0,uses=0,prefix_calls=0;
  bool ready=false;
  void Clear(){
    Environments{}.swap(environment);
    descriptors.reset();bytes=0;uses=0;prefix_calls=0;ready=false;
  }
};
S BatchCalls(const p::ScalapackNativeGemm& s,const Statistics& stats,S local_before,S leader_before){
  if(!stats.column_teams)return stats.gemm.calls-local_before;
  const auto calls=stats.leader_gemm_calls-leader_before;
  std::uint64_t limbs[]{calls&UINT64_C(0xffffffff),calls>>32};
  n::Reduce(s.borrowed_communicator(),MPI_IN_PLACE,limbs,2,MPI_UINT64_T,MPI_SUM);
  return n::Add(limbs[0],n::Mul(limbs[1],UINT64_C(1)<<32));
}
BatchResult BatchChecked(const p::ScalapackNativeGemm& s,const std::vector<p::NativeZnTensor>& state,
    const std::vector<MpoQuery>& queries,const Options& o,S limit,const ProgressObserver& observer,const MpsSiteMap* map,
    Continuation* resume=nullptr){
  const double start=MPI_Wtime();
  const auto comm=s.borrowed_communicator();
  const S count=queries.size(),sites=state.size();
  n::Agree(comm,count);
  Check(s,state,queries.data(),count,o,map);
  BatchResult batch;
  const S order=state.front().layout->order();
  const bool profiles=o.column_groups!=1||o.column_grid[0];
  S result_bytes=0,leaf_profiles=0,total_sites=0;
  std::optional<symmetry::ZnColumnBasis> basis;
  std::optional<local::MemoryReservation> rolling;
  std::shared_ptr<ColumnTeamSelections::Pool> profile_pool;
  S site_query=0;bool shared_site=false;
  ProgressObserver site_observer;
  n::Phase(comm,[&]{
    n::Require(!o.profile_column,"MPO batch requires complete queries");
    n::Require(o.batch_metadata_limit_bytes!=SIZE_MAX,"MPO batch metadata needs finite cap");
    total_sites=n::Mul(count,sites);
    const auto required=batch_prefix::RequiredBatchMetadata(count,sites,o);
    result_bytes=required.result;leaf_profiles=required.profiles;
    n::Require(required.Fits(o.batch_metadata_limit_bytes),"MPO batch result metadata exceeds cap");
    if(observer)site_observer=[&](const Progress& original){
      auto event=original;event.site_query=site_query;event.shared_site=shared_site;observer(event);
    };
    if(count)batch.result_storage.emplace(s.ledger()->ReserveResident(result_bytes));
    if(!map&&count)rolling.emplace(s.ledger()->ReserveResident(batch_prefix::RollingMetadataBytes(order,true)));
    batch.results.resize(count);batch.query_seconds.assign(count,-1.);
    n::Require(batch.results.capacity()==count&&batch.query_seconds.capacity()==count,
        "MPO batch result capacity");
    if(profiles&&count){
      profile_pool=ColumnTeamSelections::Pool::Create(s.ledger(),count+1,sites,count);
      batch.shared_statistics.column_teams=std::make_shared<ColumnTeamProfile>(profile_pool);
      for(auto& r:batch.results)r.statistics.column_teams=std::make_shared<ColumnTeamProfile>(profile_pool);
    }
    basis.emplace(order);
  });
  const auto publish=[&](S q){
    n::Phase(comm,[&]{
      if(observer)observer(Progress{"batch_leaf_complete",sites,0,&batch.results[q].statistics,
          nullptr,nullptr,q,batch.results[q].expectation});
    });
  };
  S covered=0;
  auto finish=[&](S q,S first,S calls,const C* scalar,const CacheReclaim* reclaim=nullptr,Environments owned={}){
    n::Require(batch.query_seconds[q]<0.,"MPO batch duplicate completion");
    batch.results[q].prefix_gemm_calls=calls;
    if(scalar){batch.results[q].expectation=*scalar;batch.query_seconds[q]=0.;}
    else{
      const double before=MPI_Wtime();
      site_query=q;shared_site=false;
      batch.results[q]=FinishQuery(s,state,*basis,queries[q],o,first,nullptr,site_observer,map,reclaim,
          std::move(owned),std::move(batch.results[q]),resume?resume->checkpoint:decltype(resume->checkpoint){});
      batch.query_seconds[q]=MPI_Wtime()-before;
    }
    publish(q);++covered;
  };
  if(resume){
    n::Phase(comm,[&]{
      n::Require(count==1&&resume->first<sites,"invalid single-query continuation");
      if(!resume->first){n::Require(resume->input.empty(),"initial continuation owns unexpected environment");return;}
      n::Require(map&&resume->input.size()==order*order,"continuation charge coverage differs");
      const auto site=SiteAt(map,resume->first-1,order);
      const S bond=ColumnSpins{queries[0],site.first_spin}[site.width()*order-1].right_dim;
      const auto& space=state[resume->first-1].layout->right();
      for(S a=0;a<order;++a)for(S b=0;b<order;++b){
        const auto& t=resume->input[a*order+b];const S left=space.multiplicity(a),right=space.multiplicity(b);
        if(!left||!right){n::Require(!t.matrix.shape[0],"nonempty forbidden continuation charge");continue;}
        const auto layout=Layout({left,bond,right},{0,1},{2},o.tile);
        n::Require(n::LayoutHash(layout)==n::LayoutHash(t.layout)&&
          t.matrix.shape==std::array<S,2>{n::Mul(left,bond),right}&&t.matrix.origin==std::array<S,2>{0,0},
          "continuation environment layout differs");
        const auto loc=s.LocalLayout(t.matrix.shape,o.tile);
        n::Require(t.matrix.leading_dimension==loc.leading_dimension&&t.matrix.storage_elements>=loc.storage_elements&&
          t.matrix.lifetime&&t.matrix.lease&&(!loc.storage_elements||t.matrix.data),"invalid continuation allocation");
      }
    });
    batch.fallback_reason=resume->first?"external_verified_prefix":"external_prefix_donor";
    finish(0,resume->first,0,nullptr,nullptr,std::move(resume->input));
  }
  else if(!count)batch.fallback_reason="no_queries";
  else if(count==1)batch.fallback_reason="single_query";
  else if(!BatchAll(comm,limit>0))batch.fallback_reason="cache_disabled";
  else{
    const S nodes=batch_prefix::BoundSum({1,batch_prefix::BoundProduct({2,count})});
    const S tree_bytes=batch_prefix::BoundSum({512,batch_prefix::BoundProduct({count,sizeof(S)}),
        batch_prefix::BoundProduct({nodes,sizeof(environment_tree::Node)+sizeof(RetainedCut)})});
    // Before retaining optional planner memory, protect the minimum independent
    // streaming path, including accumulated result profiles. Ranks may disagree locally.
    auto planner_fits=[&](){
      bool fits=false;
      n::Phase(comm,[&]{
        const S meta=batch_prefix::BoundSum({result_bytes,leaf_profiles,tree_bytes});
        if(meta==SIZE_MAX||meta>o.batch_metadata_limit_bytes)return;
        const auto room=s.ledger()->available_headroom();
        admission::Peak peak;
        for(const auto& q:queries)peak.Include(batch_prefix::QueryPeak(s,state,q,o,0,sites,*basis,nullptr,map));
        peak=peak.WithLive(0,batch_prefix::BoundSum({profile_pool?profile_pool->RemainingBytes():0,tree_bytes}));
        fits=peak.Fits(room.available_resident_bytes,room.available_workspace_bytes,room.available_total_bytes);
      });
      return BatchAll(comm,fits);
    };
    std::optional<local::MemoryReservation> planning;
    std::optional<environment_tree::Tree> tree;
    if(planner_fits()&&lanes::PlannerSetup(comm,true,[&]{
      if(!lanes::ReservePlannerWorkspace(s.ledger(),planning,tree_bytes,true))return false;
      tree.emplace(count,sites);return true;
    })){
      for(S q=0;q<count;++q)tree->Insert(q,[&](S a,S b,S first,S end){
        return MatchedSites(s,queries[a],queries[b],first,end,order,map,o,limit,batch);
      });
      bool shared=false;
      for(S i=1;i<tree->size();++i)if((*tree)[i].leaves>1){shared=true;break;}
      std::vector<RetainedCut> cuts;
      if(!shared)batch.fallback_reason=batch.unverified_edges?"unverified_content":"no_common_prefix";
      else if(lanes::PlannerSetup(comm,true,[&]{
        cuts.resize(tree->size());
        n::Require(cuts.capacity()==tree->size(),"MPO retained cut capacity exceeds admission");
        return true;
      })){
        S live=0;
        auto release_plan=[&](bool release){
          if(!tree||!release)return tree.has_value();
          environment_tree::ReleasePlan(cuts,tree,planning);
          live=0;
          batch.fallback_reason="late_cache_pressure";
          ++batch.cache_budget_rejections;++batch.cache_headroom_rejections;return true;
        };
        const CacheReclaim reclaim=std::ref(release_plan);
        auto use=[&](S parent){
          if(!parent)++batch.cache_misses;
          else if(cuts[parent].uses++){
            ++batch.cache_hits;
            batch.saved_gemm_calls=n::Add(batch.saved_gemm_calls,cuts[parent].prefix_calls);
          }
        };
        auto input=[&](S parent){
          Environments owned;
          if(parent){
            auto& cut=cuts[parent];
            // Views share native allocation ownership. The active descriptors
            // are covered by the rolling lease and survive cache eviction.
            n::Phase(comm,[&]{owned=cut.environment;});
          }
          return owned;
        };
        auto retain=[&](S id,S parent){
          const auto node=(*tree)[id];
          const S first=(*tree)[parent].depth,end=node.depth;
          const auto last=SiteAt(map,end-1,order);
          const auto& q=queries[node.query];
          const S meta=batch_prefix::EnvironmentMetadataBytes(order);
          const bool terminal=end==sites;
          S bytes=0;
          std::array<int,2> denied{};
          n::Phase(comm,[&]{
            if(!terminal){
              const S dr=ColumnSpins{q,last.first_spin}[last.width()*order-1].right_dim;
              bytes=n::Add(meta,batch_prefix::EnvironmentPayload(s,state[end-1].layout->right(),dr,o.tile));
            }
            if(!environment_tree::FitsRetained(live,bytes,limit)){denied[0]=1;return;}
            // The parent is already charged. First suffix consumes the new cut
            // directly. Later sites additionally own their ordinary incoming environment.
            auto peak=batch_prefix::QueryPeak(s,state,q,o,first,end,*basis,nullptr,map).WithLive(terminal?0:meta,0);
            peak.Include(admission::Peak{}.WithLive(bytes,0));
            tree->Leaves(id,[&](S index){
              peak.Include(batch_prefix::QueryPeak(s,state,queries[index],o,end,sites,*basis,nullptr,map)
                  .WithLive(bytes,0));
            });
            // Future suffix profiles only. Previously returned profiles and the
            // shared selections are already in the process ledger.
            const S future=profile_pool?profile_pool->RemainingBytes():0;
            peak=peak.WithLive(0,future);
            const auto room=s.ledger()->available_headroom();
            denied[1]=!peak.Fits(room.available_resident_bytes,room.available_workspace_bytes,room.available_total_bytes);
          });
          n::Reduce(comm,MPI_IN_PLACE,denied.data(),2,MPI_INT,MPI_MAX);
          if(denied[0]||denied[1]){
            ++batch.cache_budget_rejections;
            batch.cache_limit_rejections+=denied[0];batch.cache_headroom_rejections+=denied[1];return false;
          }
          if(!terminal&&!lanes::PlannerSetup(comm,true,[&]{
            try{cuts[id].descriptors.emplace(s.ledger()->ReserveResident(meta));}
            catch(const local::ResourceLimit&){return false;}
            return true;
          })){
            cuts[id].descriptors.reset();++batch.cache_budget_rejections;++batch.cache_headroom_rejections;return false;
          }
          use(parent);
          const S prefix=parent?cuts[parent].prefix_calls:0;
          const double before=MPI_Wtime();
          const auto calls=batch.shared_statistics.gemm.calls,leaders=batch.shared_statistics.leader_gemm_calls;
          Environments owned=input(parent);
          if(!parent)owned=InitialEnv(s,state.front().layout->left(),o.tile);
          site_query=node.query;shared_site=true;
          for(S col=first;col<end;++col){
            Environments next;
            CompleteColumn(s,state[col],*basis,q,col,o,owned,next,batch.shared_statistics,site_observer,map,&reclaim);
            owned=std::move(next);
            if(!tree){
              const S performed=BatchCalls(s,batch.shared_statistics,calls,leaders);
              batch.shared_columns=n::Add(batch.shared_columns,col+1-first);
              batch.shared_seconds+=MPI_Wtime()-before;
              finish(node.query,col+1,n::Add(prefix,performed),nullptr,nullptr,std::move(owned));
              return false;
            }
          }
          const S performed=BatchCalls(s,batch.shared_statistics,calls,leaders);
          if(terminal)batch.results[node.query].expectation=
              FinishQuery(s,state,*basis,q,o,end,&owned,observer,map).expectation;
          n::Phase(comm,[&]{
            auto& cut=cuts[id];
            if(!terminal){
              cut.environment=std::move(owned);
            }
            cut.bytes=cut.descriptors?bytes:0;cut.ready=true;cut.prefix_calls=n::Add(prefix,performed);
            live=n::Add(live,cut.bytes);batch.cache_bytes=std::max(batch.cache_bytes,live);
            batch.shared_columns=n::Add(batch.shared_columns,end-first);
          });
          batch.shared_seconds+=MPI_Wtime()-before;
          return true;
        };
        environment_tree::Cursor cursor;
        while(tree){
          const auto event=tree->Next(cursor);
          if(event.kind==environment_tree::EventKind::done)break;
          const auto ready=[&](S id){return cuts[id].ready;};
          if(event.kind==environment_tree::EventKind::enter){
            (void)retain(event.node,tree->Deepest((*tree)[event.node].parent,ready));
          }else if(event.kind==environment_tree::EventKind::leave){
            live-=cuts[event.node].bytes;cuts[event.node].Clear();
          }else{
            const S parent=tree->Deepest(event.node,ready);
            const auto node=(*tree)[parent];
            const C* scalar=node.depth==sites?&batch.results[node.query].expectation:nullptr;
            if(scalar&&event.query!=node.query)++batch.scalar_replays;
            use(parent);
            finish(event.query,node.depth,parent?cuts[parent].prefix_calls:0,scalar,&reclaim,
                   scalar?Environments{}:input(parent));
          }
        }
        if(tree&&!batch.shared_columns)batch.fallback_reason="cache_budget";
      }else batch.fallback_reason="cache_budget";
    }else batch.fallback_reason="cache_budget";
  }
  if(covered<count){
    // No optional tree metadata or authentication is needed to reuse a proven
    // complete result. The representative retains its actual independent cost.
    for(S q=0;q<count;++q){
      if(batch.query_seconds[q]>=0.)continue;
      S rep=0;
      for(;rep<count;++rep){
        if(batch.query_seconds[rep]<0.)continue;
        if(batch_prefix::DuplicateWithVote(queries[rep],queries[q],[&](bool known){return BatchAll(comm,known);}))break;
      }
      if(rep==count){++batch.cache_misses;finish(q,0,0,nullptr);}
      else{
        ++batch.scalar_replays;
        const S calls=n::Add(batch.results[rep].prefix_gemm_calls,BatchCalls(s,batch.results[rep].statistics,0,0));
        batch.saved_gemm_calls=n::Add(batch.saved_gemm_calls,calls);
        finish(q,0,calls,&batch.results[rep].expectation);
      }
    }
  }
  n::Phase(comm,[&]{
    n::Require(covered==count,"MPO incomplete batch coverage");
    batch.executed_sites=batch.shared_statistics.columns;
    batch.executed_columns=batch.shared_statistics.logical_columns;
    for(const auto& result:batch.results){
      batch.executed_sites=n::Add(batch.executed_sites,result.statistics.columns);
      batch.executed_columns=n::Add(batch.executed_columns,result.statistics.logical_columns);
    }
    const S logical=count?n::Mul(count,SpinCount(queries.front())/order):0;
    n::Require(batch.executed_sites<=total_sites&&batch.executed_columns<=logical,"MPO invalid batch execution count");
    batch.saved_sites=total_sites-batch.executed_sites;batch.saved_columns=logical-batch.executed_columns;
    batch.sealed=true;batch.batch_seconds=MPI_Wtime()-start;
  });
  return batch;
}
