// Included in namespace sam::platform. The baseline implementation above is
// intentionally unchanged. Numerical buffers never enter the session cache.
namespace {
struct CenterInputBlock {
  const NativeGemmMatrixView* view=nullptr;
  const symmetry::ZnTensorBlock* block=nullptr;
  ScalapackLocalMatrixLayout local{};
  S charge=0,offset=0;
  bool right=false;
};
S CenterFind(const std::vector<S>& prefix,S at){
  Require(!prefix.empty()&&at<prefix.back(),"center route address outside storage");
  return S(std::upper_bound(prefix.begin(),prefix.end(),at)-prefix.begin()-1);
}
void CenterPoison(const NativeGemmMatrixView& v,const ScalapackLocalMatrixLayout& l){
  for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i)
    v.data[i+v.leading_dimension*j]={std::numeric_limits<double>::quiet_NaN(),0};
}
void CenterWrite(const ScalapackNativeGemm& s,const NativeGemmMatrixView& v,
                 const ScalapackLocalMatrixLayout& l,S row,S column,N value){
  Require(row<v.shape[0]&&column<v.shape[1],"center write outside matrix");
  const auto address=detail::ZnSplitBlockAddress(v.shape[0],row,column,v.tile,s.grid());
  Require(s.rank_order()[address.rank]==s.logical_rank(),"center route reached wrong owner");
  const S i=address.offset%l.leading_dimension,j=address.offset/l.leading_dimension;
  Require(i<l.local_rows&&j<l.local_columns&&i+v.leading_dimension*j<v.storage_elements,
          "center write outside local storage");
  auto& target=v.data[i+v.leading_dimension*j];
  Require(std::isnan(target.real),"duplicate center route destination");target=value;
}
NativeTensorRoutePlan CenterRoutePlan(const ScalapackNativeGemm& s,S maximum,const NativeZnTensorOptions& o){
  return PlanNativeTensorBatchRoute(o.frame_elements,maximum,s.logical_size(),
      Mul(s.logical_size(),7*sizeof(int)),o.route_policy.admitted_workspace_bytes);
}
}

NativeZnCenterResult CenterScalapackZnPairGrouped(const ScalapackNativeGemm& s,
    const NativeZnTensor& a,const NativeZnTensor& b,NativeZnCenterDirection direction,
    NativeZnTensorOptions o,detail::NativeZnSectorExecutionContext* context){
  const double begin=MPI_Wtime();const auto comm=s.borrowed_communicator();
  Header(s,8,a.layout?a.layout->order():0,a.blocks.size(),b.blocks.size(),S(direction),o);
  CheckPair(s,a,b,o);
  Phase(comm,[&]{Require(direction==NativeZnCenterDirection::kRight||direction==NativeZnCenterDirection::kLeft,"Zn center direction invalid");});
  Agree(comm,2,[&](S i){return U(i?context&&context->implementation:context!=nullptr);});
  const bool qr=direction==NativeZnCenterDirection::kRight;const S n=a.layout->order();
  NativeZnCenterResult out;auto& stats=out.statistics;
  std::optional<local::MemoryReservation> metadata;
  std::optional<ZnTwoColumnLayout> layout;
  std::optional<ZnChargeSpace> kept;
  std::vector<S> left_offsets,right_offsets,left_index,right_index,target_prefix;
  std::vector<CenterInputBlock> sources;
  std::vector<NativeGemmMatrixView*> targets;
  std::vector<ScalapackLocalMatrixLayout> target_local;
  std::vector<detail::SectorGridWork> work;
  std::vector<std::vector<S>> waves;
  std::shared_ptr<sector_parallel::Groups> prepared,group;
  Phase(comm,[&]{
    // Covers all structural vectors, wave vector growth, route prefixes and
    // view slots below. Payload and provider memory have their own leases.
    metadata.emplace(s.ledger()->ReserveWorkspace(local::CheckedAdd({PairMetadata(n),
        Mul(2,SingleMetadata(n,Mul(n,n))),Mul(Add(Mul(n,n),Add(a.blocks.size(),b.blocks.size())),1024),Mul(Add(n,1),2048),
        Mul(Add(Mul(2,Mul(n,n)),Mul(2,n)),sizeof(ScalapackLocalMatrixLayout))})));
    layout.emplace(ZnTwoColumnLayout::Adjacent(*a.layout,*b.layout));
    work=detail::ZnCenterWork(*layout,a.layout->right(),qr,o.tile);
    std::vector<S> ranks(n);for(S q=0;q<n;++q)ranks[q]=std::min(work[q].rows,work[q].columns);
    kept.emplace(std::move(ranks));
    out.left=Metadata(s,ZnTensorLayout(a.layout->left(),a.layout->physical(),*kept));
    out.right=Metadata(s,ZnTensorLayout(*kept,b.layout->physical(),b.layout->right()));
    prepared=std::make_shared<sector_parallel::Groups>(s,work,detail::SectorGroupRequest{0,false});
    // A single group borrows the actual parent grid (which need not be square).
    // Agree/cache the topology Initialize will use, not Groups' default grid.
    if(prepared->count==1)prepared->grids[0]=s.grid();
    // Fresh shape-dependent plans are always rebuilt. Only topology is reused.
    waves=detail::ZnCenterWaves(work,prepared->assignment,prepared->count);
    left_offsets.resize(Mul(n,n));right_offsets.resize(Mul(n,n));
    for(const auto& sector:layout->sectors()){
      for(const auto& f:sector.row_fusions)left_offsets[f.left_charge*n+f.physical_charge]=f.offset;
      for(const auto& f:sector.column_fusions)right_offsets[sector.charge*n+f.physical_charge]=f.offset;
    }
    sources.reserve(Add(a.blocks.size(),b.blocks.size()));
    for(bool right:{false,true}){
      const auto& t=right?b:a;
      for(S i=0;i<t.blocks.size();++i){const auto& block=t.layout->blocks()[i];const auto& v=t.blocks[i].matrix;
        // CheckPair already checked every immutable input in a typed parent
        // phase, including unused/opposite-empty sectors; do not rescan here.
        sources.push_back({&v,&block,s.LocalLayout(v.shape,v.tile),right?block.left_charge:block.right_charge,
            (right?right_offsets:left_offsets)[block.left_charge*n+block.physical_charge],right});}
    }
  });
  Agree(comm,n,[&](S q){return U(prepared->Group(q));});
  Agree(comm,1,[&](S){return U(prepared->count);});
  Agree(comm,Mul(prepared->count,3),[&](S i){const S g=i/3;return U(i%3?prepared->grids[g][i%3-1]:prepared->sizes[g]);});
  auto cached=context&&context->implementation?std::static_pointer_cast<sector_parallel::Groups>(context->implementation):nullptr;
  const bool reuse=context&&context->parent==&s&&context->parent_grid_identity==s.grid_identity()&&
      context->groups==prepared->count&&cached&&detail::SameSectorSessionTopology(*cached,*prepared);
  Agree(comm,1,[&](S){return U(reuse);});
  stats.planning_seconds=MPI_Wtime()-begin;
  const double session_begin=MPI_Wtime();
  if(reuse){cached->AdoptPlan(*prepared);group=std::move(cached);prepared.reset();++context->session_hits;stats.session_hits=1;}
  else{
    if(context){context->implementation.reset();context->parent=nullptr;context->parent_grid_identity=nullptr;context->groups=0;}
    cached.reset();group=std::move(prepared);
    Phase(comm,[&]{group->Initialize();});
    if(context){context->parent=&s;context->parent_grid_identity=s.grid_identity();context->groups=group->count;
      context->implementation=group;++context->session_builds;}
    stats.session_builds=1;
  }
  stats.session_seconds=MPI_Wtime()-session_begin;stats.groups=group->count;stats.local_group=group->id;
  stats.local_group_ranks=group->local->logical_size();stats.parallel=group->count>1;stats.session_reused=reuse;stats.waves=waves.size();
  const double output_begin=MPI_Wtime();const S left_count=out.left.blocks.size(),count=Add(left_count,out.right.blocks.size());
  Phase(comm,[&]{targets.resize(count);target_local.resize(count);target_prefix.resize(Add(count,1));
    left_index.assign(Mul(n,n),count);right_index.assign(Mul(n,n),count);});
  for(S i=0;i<count;++i){
    auto& t=i<left_count?out.left:out.right;const S j=i<left_count?i:i-left_count;
    t.blocks[j]=NewBlock(s,t.layout->blocks()[j],o.tile);
    Phase(comm,[&]{const auto& block=t.layout->blocks()[j];auto& v=t.blocks[j].matrix;targets[i]=&v;
      target_prefix[i+1]=Add(target_prefix[i],Mul(v.shape[0],v.shape[1]));
      (i<left_count?left_index:right_index)[block.left_charge*n+block.physical_charge]=i;
      target_local[i]=s.LocalLayout(v.shape,v.tile);CenterPoison(v,target_local[i]);});
  }
  stats.output_allocation_seconds=MPI_Wtime()-output_begin;
  for(const auto& wave:waves){
    const double input_begin=MPI_Wtime();
    std::vector<bool> active;
    std::vector<std::array<S,2>> shapes;
    std::vector<NativeGemmMatrixView> matrices;
    std::vector<S> input_prefix,child_prefix,output_prefix;
    std::vector<ScalapackLocalMatrixLayout> child_local;
    NativeTensorRoutePlan input_plan,output_plan;
    Phase(comm,[&]{active.assign(n,false);shapes.resize(Mul(2,n));matrices.resize(Mul(2,n));
      child_prefix.resize(Add(Mul(2,n),1));input_prefix.resize(Add(sources.size(),1));
      output_prefix.resize(Add(Mul(2,n),1));child_local.resize(Mul(2,n));
      for(S q:wave){active[q]=true;const auto& sec=layout->sector(q);const S incoming=a.layout->right().multiplicity(q);
        shapes[2*q]={sec.rows,incoming};shapes[2*q+1]={incoming,sec.columns};}
      for(S i=0;i<2*n;++i)child_prefix[i+1]=Add(child_prefix[i],Mul(shapes[i][0],shapes[i][1]));
      for(S i=0;i<sources.size();++i)input_prefix[i+1]=Add(input_prefix[i],active[sources[i].charge]?sources[i].local.local_elements:0);
      input_plan=CenterRoutePlan(s,child_prefix.back(),o);
    });
    // Independent child collectives, with exactly one parent failure boundary.
    Phase(comm,[&]{for(S q:wave)if(group->Owns(q))for(S side=0;side<2;++side){const S i=2*q+side;
      if(shapes[i][0]&&shapes[i][1]){matrices[i]=NewMatrix(*group->local,shapes[i][0],shapes[i][1],o.tile).matrix;
        Phase(group->local->borrowed_communicator(),[&]{
          child_local[i]=group->local->LocalLayout(matrices[i].shape,matrices[i].tile);
          CenterPoison(matrices[i],child_local[i]);
        });}}});
    native_runtime::Route(comm,s.ledger(),input_prefix.back(),o.frame_elements,
      [&](S at){const S i=CenterFind(input_prefix,at);const auto& source=sources[i];const auto& v=*source.view;const auto& l=source.local;
        const S pos=at-input_prefix[i],r=pos%l.local_rows,c=pos/l.local_rows;
        const S row=GlobalCoordinate(r,v.tile,s.grid()[0],l.process_row),col=GlobalCoordinate(c,v.tile,s.grid()[1],l.process_column);
        const auto dst=detail::ZnCenterInputCoordinate(*source.block,source.right,source.offset,row,col);
        const S j=2*source.charge+S(source.right);const N value=v.data[r+v.leading_dimension*c];
        return native_runtime::Entry{Add(child_prefix[j],Add(dst[0],Mul(shapes[j][0],dst[1]))),value};
      },[&](S encoded){const S i=CenterFind(child_prefix,encoded),at=encoded-child_prefix[i],g=group->Group(i/2);
        const auto address=detail::ZnSplitBlockAddress(shapes[i][0],at%shapes[i][0],at/shapes[i][0],o.tile,group->grids[g]);
        return std::pair<S,S>{group->ParentOwner(g,address.rank),encoded};
      },[&](S encoded,N value){const S i=CenterFind(child_prefix,encoded),at=encoded-child_prefix[i];
        Require(group->Owns(i/2),"center input reached wrong group");
        CenterWrite(*group->local,matrices[i],child_local[i],at%shapes[i][0],at/shapes[i][0],value);
      },&stats.input_route,true,0,native_runtime::EmptyRoutePreparation{},input_plan);
    stats.input_route_seconds+=MPI_Wtime()-input_begin;
    const double solve_begin=MPI_Wtime();double factor_elapsed=0;
    Phase(comm,[&]{for(S q:wave)if(group->Owns(q)){
      const auto& child=*group->local;const auto child_comm=child.borrowed_communicator();const S fi=2*q+S(!qr),ni=2*q+S(qr);
      Phase(child_comm,[&]{Finite(child,matrices[fi]);Finite(child,matrices[ni]);});
      const double factor_begin=MPI_Wtime();
      auto factors=FactorizeScalapackNativeOrthogonalConsuming(child,matrices[fi],
          qr?NativeOrthogonalization::kQr:NativeOrthogonalization::kLq,o.factor_workspace_limit_bytes,o.center_lq_route);
      factor_elapsed+=MPI_Wtime()-factor_begin;
      NativeGemmMatrixView absorbed;const S k=kept->multiplicity(q);
      const auto& sec=layout->sector(q);const std::array<S,2> shape=qr?std::array<S,2>{k,sec.columns}:std::array<S,2>{sec.rows,k};
      if(shape[0]&&shape[1]){absorbed=NewMatrix(child,shape[0],shape[1],o.tile).matrix;
        if(qr)child.MultiplyBoundedNoTranspose(factors.triangular,matrices[ni],absorbed);
        else child.MultiplyBoundedNoTranspose(matrices[ni],factors.triangular,absorbed);}
      matrices[fi]=std::move(factors.q);matrices[ni]=std::move(absorbed);
      Phase(child_comm,[&]{Finite(child,matrices[fi]);Finite(child,matrices[ni]);});
    }});
    stats.factor_seconds+=factor_elapsed;
    // Includes absorption allocation, finite checks and the safe parent join.
    stats.absorb_seconds+=MPI_Wtime()-solve_begin-factor_elapsed;
    const double route_begin=MPI_Wtime();
    Phase(comm,[&]{for(S i=0;i<2*n;++i){
        child_local[i]=matrices[i].shape[0]&&matrices[i].shape[1]?
          group->local->LocalLayout(matrices[i].shape,matrices[i].tile):ScalapackLocalMatrixLayout{};
        output_prefix[i+1]=Add(output_prefix[i],child_local[i].local_elements);}
      output_plan=CenterRoutePlan(s,target_prefix.back(),o);
    });
    native_runtime::Route(comm,s.ledger(),output_prefix.back(),o.frame_elements,
      [&](S at){const S i=CenterFind(output_prefix,at),q=i/2;const bool right=i%2;const auto& v=matrices[i];const auto& l=child_local[i];
        const S pos=at-output_prefix[i],r=pos%l.local_rows,c=pos/l.local_rows;
        const auto grid=group->local->grid();const S row=GlobalCoordinate(r,o.tile,grid[0],l.process_row),col=GlobalCoordinate(c,o.tile,grid[1],l.process_column);
        const auto dst=detail::ZnCenterOutputCoordinate(*layout,q,kept->multiplicity(q),right,row,col);
        const S j=(right?right_index:left_index)[dst.left_charge*n+dst.physical_charge];Require(j<count,"center output block absent");
        return native_runtime::Entry{Add(target_prefix[j],Add(dst.row,Mul(targets[j]->shape[0],dst.column))),v.data[r+v.leading_dimension*c]};
      },[&](S encoded){const S i=CenterFind(target_prefix,encoded),at=encoded-target_prefix[i],m=targets[i]->shape[0];
        const auto address=detail::ZnSplitBlockAddress(m,at%m,at/m,o.tile,s.grid());return std::pair<S,S>{s.rank_order()[address.rank],encoded};
      },[&](S encoded,N value){const S i=CenterFind(target_prefix,encoded),at=encoded-target_prefix[i],m=targets[i]->shape[0];
        CenterWrite(s,*targets[i],target_local[i],at%m,at/m,value);
      },&stats.output_route,true,0,native_runtime::EmptyRoutePreparation{},output_plan);
    // All child payloads die at this wave boundary; only the session persists.
    matrices.clear();stats.output_route_seconds+=MPI_Wtime()-route_begin;out.factorized_sectors+=wave.size();
  }
  const double validation_begin=MPI_Wtime();
  Phase(comm,[&]{Validate(s,out.left);Validate(s,out.right);for(auto* v:targets)Finite(s,*v);});
  if(!context)group.reset(); // Include uncached session teardown in total time.
  stats.validation_seconds=MPI_Wtime()-validation_begin;stats.ledger_peak_total_bytes=s.ledger()->peak_total_bytes();
  stats.total_seconds=MPI_Wtime()-begin;return out;
}
