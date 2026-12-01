// Private operator-only compilation. No MPS virtual index is replicated.
bool PrepareGroupedColumn(const p::ScalapackNativeGemm& s,const symmetry::ZnColumnBasis& basis,
    ColumnSpins spins,Options& options,GroupedColumn& cache,Statistics& stats) {
  const S order=basis.rows(),physical=basis.dimension();
  const S allowance=batch_prefix::GroupedAllowance(options);
  std::optional<singleton::PauliPreparation> plan;
  const auto comm=s.borrowed_communicator();
  n::Phase(comm,[&]{plan=singleton::PauliShape(basis,spins,allowance);});
  if(!plan||!batch_prefix::GroupedRouteFits(options,s.logical_size()))return false;
  const S dl=spins[0].left_dim,dr=spins[order-1].right_dim;
  const auto& offsets=plan->offsets;
  const S stage_limit=batch_prefix::GroupedStageLimit(options);
  using LocalLayout=p::ScalapackLocalMatrixLayout;
  const S slots=n::Mul(order,order);
  const S metadata_bytes=n::Add(1024,n::Mul(slots,sizeof(LocalLayout)+sizeof(T)+512));
  const S word_elements=n::Mul(physical,plan->largest_bond);
  const S scratch_elements=n::Add(n::Add(n::Mul(2,word_elements),offsets[order]),n::Mul(physical,order));
  const S workspace_bytes=n::Add(metadata_bytes,n::Mul(scratch_elements,sizeof(C)));
  S factor_bytes=0;
  int fits=0;
  n::Phase(comm,[&]{
    S resident_bytes=0;
    for(S out=0;out<order;++out)for(S in=0;in<order;++in)
      resident_bytes=n::Add(resident_bytes,n::Mul(s.LocalLayout(
          {n::Mul(basis.charge_size(out),dr),n::Mul(basis.charge_size(in),dl)},options.tile).storage_elements,sizeof(N)));
    if(spins.query.physical_source)for(S i=0;i<order;++i)
      factor_bytes=std::max(factor_bytes,n::Mul(s.LocalLayout(
          {n::Mul(2,spins[i].right_dim),n::Mul(2,spins[i].left_dim)},options.tile).storage_elements,sizeof(N)));
    const auto room=s.ledger()->available_headroom();
    const S resident=n::Add(resident_bytes,factor_bytes),total=n::Add(workspace_bytes,resident);
    fits=total<=allowance&&resident<=room.available_resident_bytes&&
      n::Add(workspace_bytes,s.safety_reserve_bytes())<=room.available_workspace_bytes&&
      (!room.available_total_bytes||n::Add(total,s.safety_reserve_bytes())<=*room.available_total_bytes);
    if(fits&&spins.query.physical_source)for(S i=0;i<order&&fits;++i)
      fits=!spins.query.physical_source->LoadRejection(spins.first+i,s.logical_rank(),s.logical_size(),
          s.safety_reserve_bytes(),stage_limit).has_value();
  });
  n::Reduce(comm,MPI_IN_PLACE,&fits,1,MPI_INT,MPI_MIN);
  if(!fits)return false;
  std::vector<LocalLayout> locals;
  std::optional<local::MemoryReservation> scratch_lease;
  std::unique_ptr<C[]> scratch;
  n::Phase(comm,[&]{
    cache.metadata.emplace(s.ledger()->ReserveWorkspace(metadata_bytes));
    cache.blocks.resize(slots);locals.resize(slots);
    scratch_lease.emplace(s.ledger()->ReserveWorkspace(n::Mul(scratch_elements,sizeof(C))));
    scratch=std::make_unique<C[]>(scratch_elements);
  });
  for(S out=0;out<order;++out)for(S in=0;in<order;++in){
    const std::array<S,2> shape{n::Mul(basis.charge_size(out),dr),n::Mul(basis.charge_size(in),dl)};
    locals[out*order+in]=s.LocalLayout(shape,options.tile);
    cache.blocks[out*order+in]=Allocate(s,SafeLayout(s,{shape[0],shape[1]},{0},{1},options.tile));
  }
  C* first=scratch.get();C* second=first+word_elements;
  C* packed=second+word_elements;C* phases=packed+offsets[order];
  if(spins.query.physical_source&&options.production_model)options.production_model->BindFactors(true);
  for(S spin=0;spin<order;++spin){
    if(!spins.query.physical_source){
      n::Phase(comm,[&]{grouped::PackSpin(spins.query.spins[spins.first+spin],packed+offsets[spin]);});
      continue;
    }
    const auto edge=spins[spin];
    const double acquisition=MPI_Wtime();
    auto factor=Allocate(s,SafeLayout(s,{n::Mul(2,edge.right_dim),n::Mul(2,edge.left_dim)},{0},{1},options.tile));
    spins.query.physical_source->FillWithStatistics(s,spins.first+spin,factor,options.frame_elements,stage_limit,stats);
    stats.operator_input.source_acquisition_seconds+=MPI_Wtime()-acquisition;
    ++stats.operator_source_loads;
    stats.operator_source_local_bytes=n::Add(stats.operator_source_local_bytes,factor.matrix.lease->bytes());
    if(options.production_model)options.production_model->Movement(factor.matrix.shape[0],factor.matrix.shape[1],true);
    const auto local=s.LocalLayout(factor.matrix.shape,options.tile);
    n::Phase(comm,[&]{
      for(S j=0;j<local.local_columns;++j)for(S i=0;i<local.local_rows;++i){
        const S row=panel::Global(i,options.tile,s.grid()[0],local.process_row);
        const S col=panel::Global(j,options.tile,s.grid()[1],local.process_column);
        const auto z=factor.matrix.data[i+j*factor.matrix.leading_dimension];
        n::Require(std::isfinite(z.real)&&std::isfinite(z.imag),"compiled MPO factor nonfinite");
        packed[offsets[spin]+((row%2)*2+col%2)*edge.left_dim*edge.right_dim+
               (col/2)*edge.right_dim+row/2]={z.real,z.imag};
      }
    });
    const S elements=offsets[spin+1]-offsets[spin];
    const double start=MPI_Wtime();
    n::Reduce(comm,MPI_IN_PLACE,reinterpret_cast<double*>(packed+offsets[spin]),
        static_cast<int>(2*elements),MPI_DOUBLE,MPI_SUM);
    stats.compiled_factor_reduce_seconds+=MPI_Wtime()-start;
    ++stats.compiled_factor_reductions;
    stats.compiled_factor_reduce_payload_bytes=n::Add(stats.compiled_factor_reduce_payload_bytes,n::Mul(elements,sizeof(C)));
  }
  n::Phase(comm,[&]{
    for(S i=0;i<offsets[order];++i)n::Require(std::isfinite(packed[i].real())&&std::isfinite(packed[i].imag()),
        "compiled MPO factor reduction nonfinite");
    for(S i=0;i<physical;++i){
      const auto& words=basis.orbits()[basis.entries()[i].orbit].words;
      for(S t=0;t<words.size();++t)phases[i*order+t]=basis.amplitude(i,words[t]);
    }
    for(S in=0;in<order;++in){
      const auto& owner=locals[in];bool has_rows=false;
      for(S out=0;out<order;++out)has_rows=has_rows||locals[out*order+in].local_rows!=0;
      if(!has_rows)continue;
      for(S j=0;j<owner.local_columns;++j){
        const S column=panel::Global(j,options.tile,s.grid()[1],owner.process_column);
        const S i=basis.charge_offset(in)+column/dl,alpha=column%dl;
        const auto& words=basis.orbits()[basis.entries()[i].orbit].words;
        std::fill_n(first,physical*dl,C{});
        for(S t=0;t<words.size();++t)first[words[t]*dl+alpha]=phases[i*order+t];
        for(S spin=0;spin<order;++spin){
          const auto f=spins[spin];
          grouped::ApplySpin(physical,spin,f.left_dim,f.right_dim,packed+offsets[spin],first,second);
          std::swap(first,second);
        }
        for(S out=0;out<order;++out){
          const auto& loc=locals[out*order+in];auto& target=cache.blocks[out*order+in].matrix;
          for(S r=0;r<loc.local_rows;++r){
            const S row=panel::Global(r,options.tile,s.grid()[0],loc.process_row),k=basis.charge_offset(out)+row/dr;
            const auto& orbit=basis.orbits()[basis.entries()[k].orbit].words;
            const C value=grouped::Project(orbit,phases+k*order,dr,row%dr,first);
            n::Require(std::isfinite(value.real())&&std::isfinite(value.imag()),"compiled MPO operator nonfinite");
            target.data[r+j*target.leading_dimension]={value.real(),value.imag()};
          }
        }
      }
    }
  });
  if(spins.query.physical_source)++stats.compiled_physical_columns;
  options.workspace_limit_bytes=stage_limit;
  return true;
}
