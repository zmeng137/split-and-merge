// Scalar-left Pauli prefixes share the unscaled Hermitian Gram products.
// Source starts column-sharded. A bounded consuming-column view can share one
// expansion across all physical masks; otherwise windows use the general route.
// Complex left scalars/operator coefficients are applied AFTER reconstruction;
// their resulting boundaries need not be Hermitian.
bool Backend::ContractSpinPrefixes(S block,S owner,const std::vector<const Query*>& queries,
    const std::vector<const std::vector<C>*>& left,const std::vector<S>& ids,
    std::vector<std::vector<C>>& output){
  const auto s=shape_;
  if(s.l!=1||s.r==1||queries.size()<2)return false;
  S cross_bits=0,diagonal_bits=0,x_bits=0,y_bits=0;
  bool gram_needed=false,identity=false,eligible=true;
  const auto single=[](S mask){return mask&&!(mask&(mask-1));};
  const auto count_bits=[](S mask){S count=0;for(;mask;mask&=mask-1)++count;return count;};
  Phase(comm_,[&]{
    for(const auto* query:queries){
      if(query->kind!=Query::Kind::kExpectation){eligible=false;break;}
      const auto action=Compile(block,query->operators);
      if(action.flip==0){
        if(action.sign&&!single(action.sign)){eligible=false;break;}
        diagonal_bits|=action.sign;gram_needed=true;identity|=action.sign==0;
      }else{
        if(!single(action.flip)||(action.sign&&action.sign!=action.flip)){eligible=false;break;}
        cross_bits|=action.flip;(action.sign?y_bits:x_bits)|=action.flip;
      }
    }
  });
  if(!eligible||!(cross_bits|diagonal_bits))return false;
  // Compare against the old path's distinct physical actions, not the query
  // count: aliases and scalar parents already share their numerical products.
  const S old_halves=2*(S(identity)+count_bits(x_bits)+count_bits(y_bits)+count_bits(diagonal_bits));
  const S new_halves=2*S(gram_needed)+count_bits(cross_bits)+count_bits(diagonal_bits);
  if(new_halves>=old_halves)return false;
  const std::array<S,2> source_grid{1,world_};
  const auto grid=SpinGrid(s.r,s.d,world_,new_halves);
  const S source_tile=KernelTile(source_grid,s.r,s.r,s.d);
  const S tile=grid==source_grid?source_tile:KernelTile(grid,s.r,s.r,s.d/2);
  bool borrowed_source=false;int admitted=0,common=0;
  Phase(comm_,[&]{
    borrowed_source=group_source_&&group_source_->weighted&&group_source_->block==block&&
        group_source_->tensor&&group_source_->tensor->layout.tile==source_tile&&
        group_source_->tensor->matrix.global_shape==std::array<S,2>{s.d,s.r};
    admitted=queries.size()<=S(INT_MAX)&&SpinSourceFits(block,s.d,s.r,source_tile,borrowed_source);
  });
  Mpi(MPI_Allreduce(&admitted,&common,1,MPI_INT,MPI_MIN,comm_));
  if(!common)return false;
  auto& source_session=Session(source_grid);auto& session=Session(grid);
  event_.process_grid=grid;event_.next_grid=grid;
  Emit("spin_prefix_import");
  Tensor source;
  if(borrowed_source){
    Phase(comm_,[&]{Need(group_source_->tensor->matrix.grid_identity==source_session.grid_identity(),
        "spin prefix group source grid differs");source=*group_source_->tensor;});
    ++stats_.spin_prefix_source_reuses;
  }else{source=Import(source_session,block,0,s.d,true,source_tile);++stats_.spin_prefix_source_imports;}
  std::optional<Buffer<C>> gram,cross,diagonal;
  Phase(comm_,[&]{
    gram.emplace(ledger_,rank_==owner&&gram_needed?Mul(s.r,s.r):0,local::MemoryKind::kWorkspace);
    cross.emplace(ledger_,rank_==owner&&cross_bits?Mul(s.r,s.r):0,local::MemoryKind::kWorkspace);
    diagonal.emplace(ledger_,rank_==owner&&diagonal_bits?Mul(s.r,s.r):0,local::MemoryKind::kWorkspace);
  });
  // Reuse descriptors and buffers for every site; cap physical views using
  // current headroom and LP64 dimensions, independent of N/R/T and chi.
  auto product=Matrix(session,s.r,s.r,tile);
  auto second=Matrix(session,s.r,s.r,tile);
  const auto loc=source_session.LocalLayout(source.matrix.global_shape,source_tile);
  const auto budget=SpinWindow(session,s.d,s.r,tile,loc.local_columns);
  if(!budget.rows){Phase(comm_,[&]{Emit("spin_prefix_fallback");});return false;}
  ++stats_.spin_prefix_batches;
  const S window=budget.rows;
  std::optional<local::MemoryReservation> library_memory;
  Phase(comm_,[&]{library_memory.emplace(ledger_->ReserveWorkspace(budget.library_bytes));});
  auto zero=Matrix(session,window,s.r,tile),one=Matrix(session,window,s.r,tile);
  const bool local_pack=grid==source_grid&&tile==source_tile;
  std::optional<Buffer<N>> consuming_source;
  const auto target_loc=session.LocalLayout(zero.matrix.global_shape,tile);
  const S packed_halves=detail::SpinPackedHalves(gram_needed,cross_bits,diagonal_bits);
  // Compare actual copied values: expansion copies pr*d*r once, whereas the
  // general path routes packed_halves*d*r/2. Never create a complete source on
  // any rank, even when coarse tiles leave only one consuming column populated.
  if(grid[0]>1&&grid[1]>1&&2*grid[0]<packed_halves&&
      LocalCount(s.r,tile,0,grid[1])<s.r){
    S elements=0;int fits=0,all_fit=0;
    Phase(comm_,[&]{
      elements=Mul(s.d,target_loc.local_columns);
      const auto h=Headroom();S available=std::min(h.available_resident_bytes,h.available_workspace_bytes);
      if(h.available_total_bytes)available=std::min(available,*h.available_total_bytes);
      // Source, padded windows/products and provider workspace are already
      // charged. Leave live room for the bounded route plus kernel reserves.
      const S reserve=Add(Mul(safety,6),Mul(world_,1024));
      const S bytes=Mul(elements,sizeof(N));
      fits=available>reserve&&bytes<=available-reserve;
    });
    Mpi(MPI_Allreduce(&fits,&all_fit,1,MPI_INT,MPI_MIN,comm_));
    if(all_fit){
      Phase(comm_,[&]{consuming_source.emplace(ledger_,elements,local::MemoryKind::kWorkspace);
        Emit("spin_prefix_layout");});
      S count=0;Phase(comm_,[&]{count=Mul(Mul(s.d,loc.local_columns),grid[0]);});
      Route(count,[&](S begin,S n,Entry* entries){
        for(S i=0;i<n;++i){const S index=begin+i,pr=index%grid[0],source_index=index/grid[0];
          const S j=source_index/s.d,row=source_index%s.d;
          const S column=(j/source_tile*world_+rank_)*source_tile+j%source_tile;
          Need(column<s.r,"spin prefix expanded source column outside tensor");
          const S pc=column/tile%grid[1],lc=column/(tile*grid[1])*tile+column%tile;
          entries[i]={lc*s.d+row,pr*grid[1]+pc,source.matrix.data[j*source.matrix.leading_dimension+row]};
        }
      },[&](S offset,C value){Need(offset<elements,"spin prefix expanded source outside allocation");
        (*consuming_source)[offset]=Native(value);});
      // Borrowed group sources retain their original identity/lifetime. An
      // owned import has no consumers after the immutable expansion succeeds.
      if(!borrowed_source)source=Tensor{};
    }
  }
  const auto pack=[&](Tensor& target,S start,S mask,bool upper){
    const auto physical=[&](S row){const S compact=start+row;
      return mask?(compact&~(mask-1))*2+(compact&(mask-1))+(upper?mask:0):compact;};
    if(local_pack||consuming_source){
      const double began=MPI_Wtime();int actual=1;
      Phase(comm_,[&]{
        const S columns=consuming_source?target_loc.local_columns:loc.local_columns;
        const S rows=consuming_source?target_loc.local_rows:window;
#if defined(_OPENMP)
        const int desired=Mul(rows,columns)<16384?1:Int(active_threads_);
#pragma omp parallel num_threads(desired) reduction(max:actual)
        {
          actual=omp_get_num_threads();
#pragma omp for collapse(2) schedule(static)
#endif
          for(S j=0;j<columns;++j)for(S row=0;row<rows;++row){
            const S global_row=consuming_source?(row/tile*grid[0]+target_loc.process_row)*tile+row%tile:row;
            target.matrix.data[j*target.matrix.leading_dimension+row]=consuming_source?
                (*consuming_source)[j*s.d+physical(global_row)]:
                source.matrix.data[j*source.matrix.leading_dimension+physical(global_row)];
          }
#if defined(_OPENMP)
        }
#endif
      });
      observed_=std::max(observed_,S(actual));stats_.pack_seconds+=MPI_Wtime()-began;
    }else{
      // Fill the final compute window directly. No additional source-layout
      // staging tensor, new MPS import, or Schmidt reweighting is needed.
      S count=0;Phase(comm_,[&]{count=Mul(window,loc.local_columns);});
      Route(count,[&](S begin,S n,Entry* entries){
        for(S i=0;i<n;++i){const S index=begin+i,j=index/window,row=index%window;
          const S column=(j/source_tile*world_+rank_)*source_tile+j%source_tile;
          Need(column<s.r,"spin prefix source column outside tensor");
          entries[i]=Destination(session,target,row,column,Complex(source.matrix.data[j*source.matrix.leading_dimension+physical(row)]));
        }
      },[&](S offset,C value){Need(offset<target.matrix.storage_elements,"spin prefix window route outside allocation");target.matrix.data[offset]=Native(value);});
    }
  };
  const auto export_product=[&](const Tensor& tensor,Buffer<C>& target){
    Export(session,tensor,owner,[&](S index,C value){target[index]=value;});
  };
  if(gram_needed){
    event_.panel_count=s.d/window;
    Phase(comm_,[&]{Emit("spin_prefix_gram");});
    for(S start=0;start<s.d;start+=window){
      event_.panel=start/window;
      if(local_pack){
        Tensor view;Phase(comm_,[&]{view=source;view.matrix.origin[0]=start;view.matrix.shape[0]=window;});
        Gemm(session,Op::kConjugateTranspose,Op::kNoTranspose,view,view,product,start!=0);
      }else{
        pack(zero,start,0,false);
        Gemm(session,Op::kConjugateTranspose,Op::kNoTranspose,zero,zero,product,start!=0);
      }
      ++stats_.spin_prefix_products;
    }
    export_product(product,*gram);
    Phase(comm_,[&]{if(rank_==owner)for(S q=0;q<queries.size();++q){const auto action=Compile(block,queries[q]->operators);
      if(action.flip||action.sign)continue;
      for(S j=0;j<s.r;++j)for(S k=0;k<s.r;++k){
        const C value=(*gram)[k*s.r+j]*action.coefficient*(*left[q])[0];Finite(value);output[q][j*s.r+k]=value;
      }
    }});
  }
  S site_count=0;for(S mask=cross_bits|diagonal_bits;mask;mask&=mask-1)++site_count;
  event_.panel_count=Mul(site_count,s.d/2/window);S site_index=0;
  for(S mask=1;mask<s.d;mask*=2){
    if(!((cross_bits|diagonal_bits)&mask))continue;
    Phase(comm_,[&]{
      for(S q=0;q<queries.size();++q){const auto action=Compile(block,queries[q]->operators);
        if(action.flip==mask||action.sign==mask){event_.query=q;event_.query_id=ids[q];break;}
      }
      Emit("spin_prefix_site");
    });
    for(S start=0;start<s.d/2;start+=window){
      pack(zero,start,mask,false);
      if(cross_bits&mask)pack(one,start,mask,true);
      event_.panel=site_index*(s.d/2/window)+start/window;++stats_.panels;
      if(cross_bits&mask){Gemm(session,Op::kConjugateTranspose,Op::kNoTranspose,zero,one,product,start!=0);++stats_.spin_prefix_products;}
      if(diagonal_bits&mask){Gemm(session,Op::kConjugateTranspose,Op::kNoTranspose,zero,zero,second,start!=0);++stats_.spin_prefix_products;}
      ++stats_.spin_prefix_source_reuses;
    }
    if(cross_bits&mask)export_product(product,*cross);
    if(diagonal_bits&mask)export_product(second,*diagonal);
    Phase(comm_,[&]{if(rank_==owner)for(S q=0;q<queries.size();++q){const auto action=Compile(block,queries[q]->operators);
      if(action.flip!=mask&&!(action.flip==0&&action.sign==mask))continue;
      for(S j=0;j<s.r;++j)for(S k=0;k<s.r;++k){
        // Export is row-major [bra,ket]; the transfer boundary is [ket,bra].
        C raw;
        if(!action.flip)raw=2.0*(*diagonal)[k*s.r+j]-(*gram)[k*s.r+j];
        else if(action.sign)raw=std::conj((*cross)[j*s.r+k])-(*cross)[k*s.r+j];
        else raw=(*cross)[k*s.r+j]+std::conj((*cross)[j*s.r+k]);
        const C value=raw*action.coefficient*(*left[q])[0];Finite(value);output[q][j*s.r+k]=value;
      }
    }});
    ++site_index;++stats_.spin_prefix_sites;
  }
  Phase(comm_,[&]{Emit("end");});return true;
}
