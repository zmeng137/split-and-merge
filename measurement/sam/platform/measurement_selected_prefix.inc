  // With one left bond index, each selected product is exactly a scalar
  // multiply. Route each distinct source row once to the output owner and
  // apply all its prefixes there; no source matrix or prefix is replicated.
  template<class Selected,class Consume> bool SelectedScalarProducts(S block,S owner,S batch,
      const std::vector<C>& prefixes,const Buffer<S>& order,Selected selected,Consume consume,
      const std::vector<S>* query_ids,bool end_stage){
    if(shape_.l!=1)return false;
    const bool native=state_.native_storage()&&(!group_source_||group_source_->original);
    S metadata_bytes=0,unit=0;std::uint64_t local_bytes=0,bytes=0;
    Phase(comm_,[&]{
      if(native)metadata_bytes=NativeMeasurementPanelPlan::MetadataBytes(state_.native_storage()->blocks()[block]);
      const auto h=Headroom();local_bytes=h.available_workspace_bytes;
      if(h.available_total_bytes)local_bytes=std::min<std::uint64_t>(local_bytes,*h.available_total_bytes);
      // Conservative fan-in bound, including packing/send/receive storage and
      // one group boundary. Route applies its own actual-sender/LP64 bound.
      unit=Add(sizeof(S),Mul(shape_.r,Add(sizeof(Entry),Mul(Add(world_,1),sizeof(WireEntry)))));
    });
    Mpi(MPI_Allreduce(&local_bytes,&bytes,1,MPI_UINT64_T,MPI_MIN,comm_));
    S capacity=0;
    Phase(comm_,[&]{const S fixed=Add(Mul(4,safety),Add(metadata_bytes,sizeof(S)));
      if(bytes>fixed)capacity=std::min<S>({batch,S((bytes-fixed)/unit),S(INT_MAX)/shape_.r});
    });
    if(!capacity)return false;
    S chunk=1;while(chunk<=capacity/2)chunk*=2;
    S unique=0;for(S q=0;q<batch;++q)unique+=q==0||selected(order[q])!=selected(order[q-1]);
    event_.panel_count=unique/chunk+(unique%chunk!=0);
    std::optional<Buffer<S>> boundaries;
    std::optional<local::MemoryReservation> plan_memory;
    Phase(comm_,[&]{boundaries.emplace(ledger_,Add(chunk,1),local::MemoryKind::kWorkspace);
      if(native)plan_memory.emplace(ledger_->ReserveWorkspace(metadata_bytes));
      if(rank_==owner)for(S q=0;q<batch;++q)Finite(prefixes[q]);
    });
    S panel=0;
    for(S begin=0;begin<batch;){
      S groups=0,end=begin,local_count=0;
      Phase(comm_,[&]{
        while(end<batch&&groups<chunk){(*boundaries)[groups++]=end;const S physical=selected(order[end]);
          do{++end;}while(end<batch&&selected(order[end])==physical);
          if(native){const NativeMeasurementPanelPlan plan(state_.native_storage()->blocks()[block],state_.logical_rank(),physical,1);
            local_count=Add(local_count,plan.local_value_count());
          }else local_count=Add(local_count,VisitSource(block,physical,1,0,false,[](S,S,C){}));
        }
        (*boundaries)[groups]=end;
        event_.panel=panel++;event_.query=order[begin];
        if(query_ids)event_.query_id=(*query_ids)[event_.query];
        event_.process_grid={world_,1};event_.next_grid=event_.process_grid;
        ++stats_.panels;stats_.selected_prefix_rows+=end-begin;++stats_.boundary_exports;Emit("panel");
      });
      S group=0,offset=0,remaining=0;
      std::optional<NativeMeasurementPanelPlan> plan;
      std::optional<NativeMeasurementPanelPlan::Cursor> cursor;
      stats_.imported_values+=local_count;
      Route(local_count,[&](S,S n,Entry* out){S written=0;
        while(written<n){
          while(!remaining){
            Need(group<groups,"selected source cursor exhausted early");
            const S physical=selected(order[(*boundaries)[group]]);offset=0;
            cursor.reset();plan.reset();
            if(native){plan.emplace(state_.native_storage()->blocks()[block],state_.logical_rank(),physical,1);
              remaining=plan->local_value_count();cursor.emplace(plan->MakeCursor());
            }else remaining=VisitSource(block,physical,1,0,false,[](S,S,C){});
            if(!remaining)++group;
          }
          const S take=std::min(remaining,n-written),physical=selected(order[(*boundaries)[group]]);
          const auto emit=[&](S at,S index,C value){const S j=index%shape_.r;
            if(!group_source_||!group_source_->weighted)value*=Weight(block,j);
            out[written+at]={group*shape_.r+j,owner,Native(value)};
          };
          if(cursor){
            std::array<NativeMeasurementPanelEntry,256> indices{};
            std::array<distributed::DistributedNativeCanonicalValue,256> values{};
            for(S at=0;at<take;){const S count=std::min<S>(indices.size(),take-at);
              for(S i=0;i<count;++i)Need(cursor->Next(indices[i]),"selected native cursor ended early");
              for(S first=0;first<count;){S last=first+1;while(last<count&&indices[last].local_ordinal==indices[last-1].local_ordinal+1)++last;
                state_.native_storage()->ReadLocalCanonicalValues(block,indices[first].local_ordinal,last-first,values.data()+first);first=last;
              }
              for(S i=0;i<count;++i)emit(at+i,indices[i].canonical_index,values[i].value);
              at+=count;
            }
          }else Need(VisitSource(block,physical,1,0,true,emit,offset,take)==take,"selected source count changed");
          offset+=take;remaining-=take;written+=take;if(!remaining)++group;
        }
      },[&](S index,C value){
        Need(rank_==owner&&index<groups*shape_.r,"selected output owner or index differs");
        const S row=index/shape_.r,j=index%shape_.r;
        for(S at=(*boundaries)[row];at<(*boundaries)[row+1];++at){const S q=order[at];const C product=prefixes[q]*value;
          Finite(product);consume(q*shape_.r+j,product);
        }
      },end_stage&&end==batch,owner);
      begin=end;
    }
    return true;
  }
