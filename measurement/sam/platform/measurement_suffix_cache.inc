// Fixed-scope operator-bearing right boundaries. The transfer convention is
// bilinear: close(E,F)=sum E[i,k]*F[i,k], with no conjugation of complex E.
void Backend::PlanFixedClosures(const std::vector<measurement::FixedClosureReuse>& leaves){
  DropSuffixCache();suffix_plan_.reset();suffix_plan_count_=0;
  std::vector<std::unique_ptr<SuffixCache>>().swap(suffix_caches_);suffix_domains_memory_.reset();
  if(!fixed_cache_scope_||leaves.empty())return;
  struct Leaf {S block,flip,sign,parent;};
  const S blocks=state_.partition_identity()->ordered_blocks().size();
  S bytes=0;int fits=0,common=0;
  Phase(comm_,[&]{bytes=Add(Mul(leaves.size(),sizeof(Leaf)+sizeof(SuffixPlan)+sizeof(S)),Mul(blocks,sizeof(std::unique_ptr<SuffixCache>)));
    fits=FixedAvailableBytes()>Add(bytes,safety);});
  Mpi(MPI_Allreduce(&fits,&common,1,MPI_INT,MPI_MIN,comm_));
  if(!common){++stats_.suffix_cache_skips;return;}
  std::optional<Buffer<Leaf>> input;std::optional<Buffer<S>> parents;
  Phase(comm_,[&]{
    input.emplace(ledger_,leaves.size(),local::MemoryKind::kWorkspace);
    parents.emplace(ledger_,leaves.size(),local::MemoryKind::kWorkspace);
    suffix_plan_.emplace(ledger_,leaves.size(),local::MemoryKind::kWorkspace);
    suffix_domains_memory_.emplace(ledger_->ReserveWorkspace(Mul(blocks,sizeof(std::unique_ptr<SuffixCache>))));suffix_caches_.resize(blocks);
    for(S i=0;i<leaves.size();++i){const auto& leaf=leaves[i];Need(leaf.block<blocks&&leaf.query&&leaf.query->kind==Query::Kind::kExpectation,"invalid fixed closure reuse leaf");
      const auto a=Compile(leaf.block,leaf.query->operators);(*input)[i]={leaf.block,a.flip,a.sign,leaf.parent};}
    std::sort(input->begin(),input->end(),[](const Leaf& a,const Leaf& b){
      if(a.block!=b.block)return a.block<b.block;
      if(a.flip!=b.flip)return a.flip<b.flip;
      if(a.sign!=b.sign)return a.sign<b.sign;
      return a.parent<b.parent;});
    for(S begin=0;begin<leaves.size();){S end=begin+1;while(end<leaves.size()&&(*input)[end].block==(*input)[begin].block)++end;
      const S block=(*input)[begin].block;S l=0,r=0,d=0;
      if(state_.native_storage()){const auto& shape=state_.native_storage()->blocks().at(block).canonical_shape;l=shape[0];d=shape[1];r=shape[2];}
      else{const S id=state_.partition_identity()->ordered_blocks()[block].block_id;const auto it=std::find_if(state_.manifest().begin(),state_.manifest().end(),[&](const auto& shard){return shard.block_id()==id;});
        Need(it!=state_.manifest().end(),"closure reuse block is missing");const auto& e=it->global_shape().extents();l=e[0];d=e[1];r=e[2];}
      const S first=suffix_plan_count_;S parent_count=0;
      for(S at=begin;at<end;){S stop=at+1,uses=1;while(stop<end&&(*input)[stop].flip==(*input)[at].flip&&(*input)[stop].sign==(*input)[at].sign){uses+=(*input)[stop].parent!=(*input)[stop-1].parent;++stop;}
        if(uses>1){(*suffix_plan_)[suffix_plan_count_++]={block,(*input)[at].flip,(*input)[at].sign,uses};for(S k=at;k<stop;++k)(*parents)[parent_count++]=(*input)[k].parent;}at=stop;}
      std::sort(parents->begin(),parents->begin()+parent_count);parent_count=S(std::unique(parents->begin(),parents->begin()+parent_count)-parents->begin());
      const S keys=suffix_plan_count_-first;
      const long double forward=static_cast<long double>(parent_count)*d*l*r*(l+(r>1?r:0));
      const long double reverse=static_cast<long double>(d)*l*r*(static_cast<long double>(keys)*l+(r>1?r:0));
      // Metadata-only arithmetic proxy with margin; few parents/many operators
      // retain the existing forward kernel. Scalar-left has its own fast path.
      if(l<=1||!keys||reverse>forward*.75L)suffix_plan_count_=first;
      begin=end;
    }
    // The graph can have many leaves but very few retained operator keys.
    // Do not keep the leaves-sized upper bound throughout tight-budget work.
    // Releasing both scratch arrays admits the compact copy within the
    // already admitted peak: sizeof(Leaf)+sizeof(S)==sizeof(SuffixPlan).
    input.reset();parents.reset();
    if(suffix_plan_count_){Buffer<SuffixPlan> compact(ledger_,suffix_plan_count_,local::MemoryKind::kWorkspace);
      std::copy_n(suffix_plan_->begin(),suffix_plan_count_,compact.begin());*suffix_plan_=std::move(compact);
    }else{suffix_plan_.reset();std::vector<std::unique_ptr<SuffixCache>>().swap(suffix_caches_);suffix_domains_memory_.reset();}
  });
  if(!suffix_plan_count_)return;
  // An optional persistent plan must leave the existing one-query numerical
  // minimum available on every rank. This is separate from transient sorting
  // admission above, and uses the same floor as graph batch admission.
  Phase(comm_,[&]{const auto floor=FixedWorkspaceFloor();
    fits=FixedAvailableBytes()>=Add(floor.fixed_bytes,Add(floor.per_shot_bytes,floor.per_result_bytes));});
  Mpi(MPI_Allreduce(&fits,&common,1,MPI_INT,MPI_MIN,comm_));
  if(!common){suffix_plan_.reset();suffix_plan_count_=0;
    std::vector<std::unique_ptr<SuffixCache>>().swap(suffix_caches_);suffix_domains_memory_.reset();++stats_.suffix_cache_skips;}
}

bool Backend::SuffixPlanned(S block,const std::vector<const Query*>& queries,bool require_all)const{
  if(!fixed_cache_scope_||group_source_||!suffix_plan_||!suffix_plan_count_||queries.empty())return false;
  bool any=false;
  for(const auto* query:queries){if(!query||query->kind!=Query::Kind::kExpectation)return false;const auto a=Compile(block,query->operators);bool found=false;
    for(S i=0;i<suffix_plan_count_;++i){const auto& p=(*suffix_plan_)[i];if(p.block==block&&p.flip==a.flip&&p.sign==a.sign){found=require_all||p.ever_built;break;}}
    if(require_all&&!found)return false;
    any|=found;
  }
  return any;
}

bool Backend::ContractSuffixCache(S block,S owner,const std::vector<const Query*>& queries,
    const std::vector<const std::vector<C>*>& left,const std::vector<S>& ids,
    const std::vector<C>* right,std::vector<std::vector<C>>& output){
  const auto s=shape_;bool eligible=false,all_planned=false;
  Phase(comm_,[&]{all_planned=SuffixPlanned(block,queries);eligible=s.l>1&&(all_planned||SuffixPlanned(block,queries,false));});
  if(!eligible)return false;
  Need(block<suffix_caches_.size(),"suffix cache domain outside partition");auto& domain=suffix_caches_[block];
  // Trim is intentionally local and noexcept. A single evicted shard makes
  // the complete distributed cache unusable; all ranks must rebuild together.
  int present=domain?1:0,all_present=0;
  Mpi(MPI_Allreduce(&present,&all_present,1,MPI_INT,MPI_MIN,comm_));
  if(!all_present&&domain){domain.reset();++stats_.suffix_cache_evictions;}
  int changed=0;
  Phase(comm_,[&]{
    if(rank_==owner){if(right){Need(right->size()==Mul(s.r,s.r),"suffix right boundary shape differs");for(C z:*right)Finite(z);}
      changed=!domain||domain->owner!=owner||domain->l!=s.l||domain->r!=s.r||domain->has_right!=bool(right);
      if(!changed&&right)changed=domain->right->size()!=right->size()||!std::equal(right->begin(),right->end(),domain->right->begin());}
  });
  Mpi(MPI_Bcast(&changed,1,MPI_INT,Int(owner),comm_));
  if(changed&&domain){domain.reset();++stats_.suffix_cache_evictions;}
  if(!all_planned){
    // Residual siblings still need the shared forward products. Only an
    // already valid F can remove work here; do not construct missing keys.
    if(!domain)return false;
    const auto warm=[&](S q){const auto a=Compile(block,queries[q]->operators);
      return std::any_of(domain->entries.begin(),domain->entries.end(),[&](const SuffixEntry& e){return e.flip==a.flip&&e.sign==a.sign;});};
    S hits=0,bytes=0;int useful=0,fits=0,common=0;
    Phase(comm_,[&]{
      for(S q=0;q<queries.size();++q)hits+=warm(q);
      if(!hits)return;
      if(rank_==owner){S parents=0;const std::vector<C>* previous=nullptr;
        for(S q=0;q<queries.size();++q)if(warm(q)){
          parents+=left[q]!=previous;previous=left[q];
        }
        // The saved forward dot traverses D*L*R values per hit. Charge both
        // the cached L*L dot and each extra E import, plus scalar reduction.
        // A margin leaves small/cheap mixed batches on the shared kernel.
        const long double saved=static_cast<long double>(hits)*s.d*s.l*s.r;
        const long double extra=(static_cast<long double>(hits)+parents)*s.l*s.l+hits;
        useful=saved>1.5L*extra;
      }
      bytes=Add(Mul(queries.size(),2*sizeof(const Query*)+3*sizeof(S)+2*sizeof(std::vector<C>)+2*sizeof(C)+sizeof(bool)),12*sizeof(std::vector<S>));
    });
    Mpi(MPI_Bcast(&useful,1,MPI_INT,Int(owner),comm_));
    if(!useful)return false;
    // Admit the split tables and a conservative sequential-kernel floor
    // before producing any values; budget refusal keeps the whole batch.
    Phase(comm_,[&]{fits=FixedAvailableBytes()>Add(bytes,Add(Base(s.l,s.r),Mul(safety,8)));});
    Mpi(MPI_Allreduce(&fits,&common,1,MPI_INT,MPI_MIN,comm_));
    if(!common){++stats_.suffix_cache_skips;return false;}
    std::optional<local::MemoryReservation> memory;
    std::array<std::vector<const Query*>,2> selected;
    std::array<std::vector<const std::vector<C>*>,2> boundaries;
    std::array<std::vector<S>,2> selected_ids,positions;
    std::vector<std::vector<C>> cached;std::vector<bool> close;
    const S batch_begin=event_.batch_begin;
    Phase(comm_,[&]{memory.emplace(ledger_->ReserveWorkspace(bytes));
      for(S side=0;side<2;++side){const S count=side?queries.size()-hits:hits;selected[side].reserve(count);boundaries[side].reserve(count);selected_ids[side].reserve(count);positions[side].reserve(count);}
      for(S q=0;q<queries.size();++q){const S side=warm(q)?0:1;selected[side].push_back(queries[q]);boundaries[side].push_back(left[q]);selected_ids[side].push_back(ids[q]);positions[side].push_back(q);}
      cached.resize(hits);if(rank_==owner)for(auto& value:cached)value.resize(1);
      close.assign(selected[1].size(),true);
    });
    if(!ContractSuffixCache(block,owner,selected[0],boundaries[0],selected_ids[0],right,cached))return false;
    // All warm keys were removed, and at least one unplanned key remains.
    // The recursive residual therefore cannot create or hit a suffix.
    auto remaining=ContractBlockImpl(block,owner,selected[1],boundaries[1],batch_begin,selected_ids[1],close,right);
    Phase(comm_,[&]{for(S q=0;q<positions[0].size();++q)output[positions[0][q]]=std::move(cached[q]);
      for(S q=0;q<positions[1].size();++q)output[positions[1][q]]=std::move(remaining[q]);});
    return true;
  }
  std::optional<Buffer<PhysicalAction>> actions;std::optional<Buffer<S>> slots,same_parent;
  std::optional<Buffer<C>> sums,total;
  std::optional<local::MemoryReservation> pending_memory;
  std::vector<SuffixEntry> pending;S capacity=0,missing=0,metadata=0,panel=0;
  int fits=0,all_fits=0;
  Phase(comm_,[&]{
    for(S i=0;i<suffix_plan_count_;++i)capacity+=(*suffix_plan_)[i].block==block;
    // Count distinct missing pairs without allocating an unadmitted table.
    for(S q=0;q<queries.size();++q){const auto a=Compile(block,queries[q]->operators);bool found=false;
      if(domain)for(const auto& e:domain->entries)found|=e.flip==a.flip&&e.sign==a.sign;
      for(S p=0;p<q&&!found;++p){const auto b=Compile(block,queries[p]->operators);found=b.flip==a.flip&&b.sign==a.sign;}
      missing+=!found;
    }
    metadata=Add(Mul(capacity,sizeof(SuffixEntry)),sizeof(SuffixCache));
  });
  const auto admit=[&]{
    const auto h=Headroom();S bytes=std::min(h.available_resident_bytes,h.available_workspace_bytes);if(h.available_total_bytes)bytes=std::min(bytes,*h.available_total_bytes);
    const S tables=Mul(queries.size(),sizeof(PhysicalAction)+2*sizeof(S)+2*sizeof(C)+sizeof(SuffixEntry));
    S fixed=Add(tables,Add(Mul(safety,4),Mul(Mul(s.l,s.l),sizeof(N))));
    if(!domain)fixed=Add(fixed,Add(metadata,rank_==owner&&right?Mul(Mul(s.r,s.r),sizeof(C)):0));
    if(missing){
      fixed=Add(fixed,Add(Base(s.l,s.r),Add(Mul(safety,8),Add(Mul(Mul(s.l,s.l),Mul(missing,64)),Mul(Mul(s.r,s.r),64)))));
      if(state_.native_storage())fixed=Add(fixed,NativeMeasurementPanelPlan::MetadataBytes(state_.native_storage()->blocks()[block]));
      const S unit=Add(Mul(640,Mul(s.l,s.r)),Mul(128,s.r));
      const S lp=std::min(S(INT_MAX)/s.l,S(INT_MAX)/s.r);
      if(bytes<=fixed||!lp){fits=0;return;}
      S maximum=std::min({s.d,lp,(bytes-fixed)/unit});panel=maximum?1:0;while(panel&&panel<=maximum/2)panel*=2;
      fits=panel>0;
    }else fits=bytes>fixed;
  };
  Phase(comm_,admit);Mpi(MPI_Allreduce(&fits,&all_fits,1,MPI_INT,MPI_MIN,comm_));
  // Deterministic, budget-driven eviction of other blocks, not unconditional
  // block switching. Their plan identities remain available for a later use.
  for(S victim=0;!all_fits&&victim<suffix_caches_.size();++victim){if(victim==block)continue;
    if(suffix_caches_[victim]){suffix_caches_[victim].reset();++stats_.suffix_cache_evictions;}
    Phase(comm_,admit);Mpi(MPI_Allreduce(&fits,&all_fits,1,MPI_INT,MPI_MIN,comm_));
  }
  if(!all_fits){if(domain){domain.reset();++stats_.suffix_cache_evictions;}++stats_.suffix_cache_skips;return false;}
  if(missing){std::uint64_t local_panel=panel,common=0;Mpi(MPI_Allreduce(&local_panel,&common,1,MPI_UINT64_T,MPI_MIN,comm_));panel=S(common);}
  const auto grid=domain?domain->grid:Grid(s.l,s.l,Mul(panel,s.r));
  const S tile=domain?domain->tile:KernelTile(grid,s.l,s.l,Mul(panel,s.r));
  auto& session=Session(grid);event_.process_grid=grid;event_.next_grid=grid;
  std::optional<local::MemoryReservation> library_memory;
  if(missing&&s.r==1){
    S extra=0;
    Phase(comm_,[&]{
      extra=Add(Base(s.l,s.r),Mul(queries.size(),sizeof(PhysicalAction)+2*sizeof(S)+2*sizeof(C)+sizeof(SuffixEntry)));
      if(!domain)extra=Add(extra,Add(metadata,rank_==owner&&right?sizeof(C):0));
    });
    // The terminal operator path has four live source views (source, partner,
    // permutation, sign transform), and one distributed result per missing
    // flip/sign key. Use the actual fixed layout and provider block size.
    const auto budget=RightWindow(block,session,tile,panel,4,missing,extra);
    panel=budget.count;
    Phase(comm_,[&]{library_memory.emplace(ledger_->ReserveWorkspace(budget.library_bytes));});
  }
  Phase(comm_,[&]{
    if(!domain){domain=std::make_unique<SuffixCache>();domain->block=block;domain->owner=owner;domain->l=s.l;domain->r=s.r;domain->grid=grid;domain->tile=tile;domain->has_right=right!=nullptr;
      domain->metadata.emplace(ledger_->ReserveWorkspace(metadata));domain->entries.reserve(capacity);
      domain->right.emplace(ledger_,rank_==owner&&right?right->size():0,local::MemoryKind::kWorkspace);if(rank_==owner&&right)std::copy(right->begin(),right->end(),domain->right->begin());}
    actions.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);slots.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    same_parent.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);
    if(rank_==owner)for(S q=0;q<queries.size();++q)(*same_parent)[q]=q&&left[q]==left[q-1];
    sums.emplace(ledger_,queries.size(),local::MemoryKind::kWorkspace);total.emplace(ledger_,rank_==owner?queries.size():0,local::MemoryKind::kWorkspace);
    pending_memory.emplace(ledger_->ReserveWorkspace(Mul(missing,sizeof(SuffixEntry))));pending.reserve(missing);
    for(S q=0;q<queries.size();++q){(*actions)[q]=Compile(block,queries[q]->operators);const auto a=(*actions)[q];bool found=false;
      for(const auto& e:domain->entries)found|=e.flip==a.flip&&e.sign==a.sign;
      if(found){++stats_.suffix_cache_hits;continue;}
      for(const auto& e:pending)found|=e.flip==a.flip&&e.sign==a.sign;
      if(!found)pending.push_back({a.flip,a.sign,{}});
    }
    std::sort(pending.begin(),pending.end(),[](const SuffixEntry& a,const SuffixEntry& b){return a.flip==b.flip?a.sign<b.sign:a.flip<b.flip;});
  });
  if(missing){
    Phase(comm_,[&]{event_.panel_count=s.d/panel;event_.panel=0;Emit("suffix_cache_build");});
    for(auto& e:pending)e.tensor=Matrix(session,s.l,s.l,tile);
    C scalar{1};Tensor boundary;
    if(right&&s.r>1)boundary=Boundary(session,*right,owner,s.r,s.r,tile);
    if(right&&s.r==1){Phase(comm_,[&]{if(rank_==owner)scalar=(*right)[0];});Mpi(MPI_Bcast(&scalar,1,MPI_CXX_DOUBLE_COMPLEX,Int(owner),comm_));}
    auto source=Tensor3(session,{s.l,panel,s.r},s.r>1,tile);
    auto partner=Tensor3(session,{s.l,panel,s.r},false,tile);
    Tensor weighted;if(right&&s.r>1)weighted=Tensor3(session,{s.l,panel,s.r},true,tile);
    event_.panel_count=s.d/panel;
    for(S start=0;start<s.d;start+=panel){event_.panel=start/panel;++stats_.panels;
      ImportInto(session,block,start,panel,s.r>1,source);
      Tensor raw,product;
      if(s.r>1)raw=Reshape(session,source,session,false,tile);else Phase(comm_,[&]{raw=source;});
      Phase(comm_,[&]{product=raw;});
      if(right&&s.r>1){Gemm(session,Op::kNoTranspose,Op::kNoTranspose,source,boundary,weighted);product=Reshape(session,weighted,session,false,tile);}
      S previous_flip=std::numeric_limits<S>::max();std::optional<Tensor> permuted;const Tensor* bra=nullptr;
      for(auto& e:pending){
        if(e.flip!=previous_flip){permuted.reset();
          if(!e.flip)bra=&raw;
          else if(e.flip<panel){permuted=PermutePanel(session,raw,e.flip);bra=&*permuted;}
          else{ImportInto(session,block,start,panel,false,partner,e.flip);bra=&partner;}
          previous_flip=e.flip;
        }else ++stats_.shared_input_reuses;
        std::optional<Tensor> signed_bra;
        if(e.sign)signed_bra=Transform(session,*bra,[&](S,S column){return Sign(start+column/s.r,e.sign);});
        Gemm(session,Op::kNoTranspose,Op::kConjugateTranspose,product,signed_bra?*signed_bra:*bra,e.tensor,start!=0,scalar);
      }
    }
    Phase(comm_,[&]{for(auto& e:pending){domain->entries.push_back(std::move(e));++stats_.suffix_cache_builds;}
      // This replicated history is only a routing hint. Local eviction leaves
      // it intact; actual use still needs the collective/value checks above.
      for(S i=0;i<suffix_plan_count_;++i){auto& p=(*suffix_plan_)[i];if(p.block==block)
        for(const auto& e:domain->entries)if(e.flip==p.flip&&e.sign==p.sign)p.ever_built=true;}
    });
  }
  library_memory.reset();
  Phase(comm_,[&]{for(S q=0;q<queries.size();++q){const auto a=(*actions)[q];S slot=0;while(slot<domain->entries.size()&&(domain->entries[slot].flip!=a.flip||domain->entries[slot].sign!=a.sign))++slot;
      Need(slot<domain->entries.size(),"suffix cache pair missing after construction");(*slots)[q]=slot;}Emit("suffix_cache_dot");});
  Mpi(MPI_Bcast(same_parent->data(),Int(Mul(queries.size(),sizeof(S))),MPI_BYTE,Int(owner),comm_));
  Tensor environment;
  for(S q=0;q<queries.size();++q){event_.query=q;event_.query_id=ids[q];
    if(!(*same_parent)[q]){Phase(comm_,[&]{environment=Tensor{};});environment=Boundary(session,*left[q],owner,s.l,s.l,tile);}
    else ++stats_.shared_environment_reuses;
    const auto& f=domain->entries[(*slots)[q]].tensor;const auto loc=session.LocalLayout({s.l,s.l},tile);
    const double began=MPI_Wtime();LocalPhase([&]{C sum{};for(S j=0;j<loc.local_columns;++j)for(S i=0;i<loc.local_rows;++i){
        sum+=Complex(environment.matrix.data[j*environment.matrix.leading_dimension+i])*Complex(f.matrix.data[j*f.matrix.leading_dimension+i]);}
      Finite(sum);(*sums)[q]=sum;});
    stats_.local_contraction_seconds+=MPI_Wtime()-began;++stats_.suffix_cache_dots;
  }
  Phase(comm_,[]{});
  C dummy{};const double began=MPI_Wtime();Mpi(MPI_Reduce(sums->data(),rank_==owner?total->data():&dummy,Int(queries.size()),MPI_CXX_DOUBLE_COMPLEX,MPI_SUM,Int(owner),comm_));
  stats_.communication_seconds+=MPI_Wtime()-began;if(rank_!=owner)stats_.remote_sent_bytes+=Mul(queries.size(),sizeof(C));
  Phase(comm_,[&]{if(rank_==owner)for(S q=0;q<queries.size();++q){const C value=(*total)[q]*(*actions)[q].coefficient;Finite(value);output[q][0]=value;}
    stats_.fused_closure_queries+=queries.size();stats_.boundary_exports+=queries.size();Emit("end");});
  return true;
}
