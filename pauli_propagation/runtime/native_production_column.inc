// Included after ColumnFits. Both direct and nested execution pass only
// admitted panel dimensions here. An optional cost failure leaves ownership
// and the original kernel unchanged.
namespace pc=production_cost;
pc::FactorMode PlannedFactors(const p::ScalapackNativeGemm& child,const p::NativeZnTensor& col,
    const Environments& env,const symmetry::ZnColumnBasis& basis,ColumnSpins spins,S width,const Options& o,
    grouped_mps::Panels panels,const lane_partition::Intervals* owned){
  if(width==1&&panels.pauli_grouped)return pc::FactorMode::cached;
  if(!o.operator_cache_limit_bytes)return pc::FactorMode::streaming;
  // The subgroup's warm proof is monotone. Charge all copies that survive
  // Replicate, this ownership's partial output and the real nonstreaming
  // kernel reserve. Double-site metadata is already included in SiteTemporary:
  // the executing code subtracts it after paying the identical resident lease.
  enum {warm,unknown,stream};
  int decision=unknown;
  try{
    const S count=pc::Mul(width,basis.rows()),bond=spins[count-1].right_dim;
    const auto storage=[&](S r,S c,S tile){return child.LocalLayout({r,c},tile).storage_elements;};
    const auto bytes=PhysicalCacheBytes(count,o.operator_cache_limit_bytes,
        [&](S i){return spins[i];},[&](S r,S c){return storage(r,c,o.tile);});
    if(!bytes)decision=stream;
    else if(!o.profile_column){
      S resident=batch_prefix::SiteTemporary(storage,*col.layout,basis,spins,o.tile,width,panels,false,&o);
      const auto charge=[&](S r,S c,S tile){
        resident=admission::BoundSum({resident,admission::BoundProduct({sizeof(N),storage(r,c,tile)})});
      };
      if(owned)for(const auto* tensors:{&col.blocks,&env})for(const auto& t:*tensors)
        if(t.matrix.shape[0])charge(t.matrix.shape[0],t.matrix.shape[1],t.matrix.tile);
      for(S q=0;q<basis.rows();++q){
        const auto* interval=owned?lane_partition::Find(*owned,q):nullptr;
        const S columns=owned?(interval?interval->width:0):col.layout->right().multiplicity(q);
        if(columns)for(S r:col.layout->right().multiplicities())if(r)charge(pc::Mul(r,bond),columns,o.tile);
      }
      const auto workspace=admission::BoundSum({o.workspace_limit_bytes,child.safety_reserve_bytes(),
          panels.prepared?o.prepared_cache_limit_bytes:0});
      if(PhysicalCacheFits(bytes,resident,workspace,child.ledger()->available_headroom()))decision=warm;
    }
  }catch(const std::overflow_error&){decision=unknown;}
   catch(const local::ResourceLimit&){decision=unknown;}
  n::Reduce(child.borrowed_communicator(),MPI_IN_PLACE,&decision,1,MPI_INT,MPI_MAX);
  return decision==stream?pc::FactorMode::streaming:decision==warm?pc::FactorMode::cached:pc::FactorMode::unresolved;
}
pc::Forecast ForecastWork(const p::ScalapackNativeGemm& child,const p::NativeZnTensor& column,
    const Environments& env,const symmetry::ZnColumnBasis& basis,ColumnSpins spins,S width,const Options& o,
    grouped_mps::Panels panels,const lane_partition::Intervals* owned,S groups,S group,
    const p::ScalapackNativeGemm* parent=nullptr){
  pc::Forecast forecast;
  if(!spins.query.physical_source||!o.production_model){forecast.reason="unmodelled_path";return forecast;}
  const auto factor_mode=PlannedFactors(child,column,env,basis,spins,width,o,panels,owned);
  try{
    forecast.key={groups,group,child.grid()[0],child.grid()[1],o.tile,GemmElements(o),o.production_model->threads,
      width+(panels.pauli_grouped?2:0),o.frame_elements,o.operator_cache_limit_bytes,panels.prepared?o.prepared_cache_limit_bytes:0,basis.rows(),o.workspace_limit_bytes};
    forecast.key.back()=static_cast<S>(factor_mode);
    if(groups>1){
      // Exactly the inputs passed to Replicate, and the one full publication.
      for(const auto* set:{&column.blocks,&env})for(const auto& t:*set)if(t.matrix.shape[0]){
        forecast.outer[0]=pc::CheckedAdd(forecast.outer[0],1);
        forecast.outer[1]=pc::CheckedAdd(forecast.outer[1],pc::Mul(t.matrix.shape[0],t.matrix.shape[1]));
      }
      S total=0;for(S w:column.layout->right().multiplicities())total=pc::CheckedAdd(total,w);
      forecast.outer[2]=pc::Product({total,total,spins[width*basis.rows()-1].right_dim});
    }
    forecast.work=pc::Describe(*column.layout,basis,spins,width,panels,owned,GemmElements(o),
        {child.grid()[0],child.grid()[1],o.tile},[&](S r,S c){
          const auto l=child.LocalLayout({r,c},o.tile);return groups>1?pc::Mul(l.local_rows,l.local_columns):0;
        },nullptr,std::all_of(column.blocks.begin(),column.blocks.end(),[&](const auto& t){return t.matrix.tile==o.tile;}));
    if(parent&&owned){
      const auto src=child.LocalLayout({1,1},o.tile),dst=parent->LocalLayout({1,1},o.tile);
      const S bond=spins[width*basis.rows()-1].right_dim;
      S same=0;
      for(const auto& part:*owned){
        const auto cols=pc::SharedAxis(part.width,part.first,o.tile,child.grid()[1],src.process_column,parent->grid()[1],dst.process_column);
        for(S r:column.layout->right().multiplicities())if(r){
          const auto rows=pc::SharedAxis(pc::Mul(r,bond),0,o.tile,child.grid()[0],src.process_row,parent->grid()[0],dst.process_row);
          same=pc::CheckedAdd(same,pc::Mul(rows,cols));
        }
      }
      if(same>forecast.work->publication_entries)throw std::logic_error("invalid production publication ownership");
      forecast.work->publication_wire=pc::Mul(sizeof(n::Entry),forecast.work->publication_entries-same);
    }
  }catch(const std::overflow_error&){forecast.work.reset();forecast.reason="counter_capacity";}
   catch(const std::length_error&){forecast.work.reset();forecast.reason="planning_bound";}
   catch(const local::ResourceLimit&){forecast.work.reset();forecast.reason="layout_capacity";}
  return forecast;
}
void ChooseMeasuredPartition(const lanes::Groups& groups,const p::NativeZnTensor& column,
    const Environments& env,const std::vector<const T*>& inputs,const symmetry::ZnColumnBasis& basis,
    ColumnSpins spins,S width,const Options& o,grouped_mps::Panels panels,
    lane_partition::Intervals& owned,Statistics& stats){
  auto& model=*o.production_model;const auto& child=groups.local();const auto& parent=groups.world;
  const auto comm=parent.borrowed_communicator();
  auto describe=[&](const auto& part){return ForecastWork(child,column,env,basis,spins,width,o,panels,&part,groups.count,groups.id,&parent);};
  std::optional<local::MemoryReservation> scratch;
  auto reserve=[&]{return lanes::PlannerSetup(comm,true,[&]{
    const auto bytes=admission::BoundSum({batch_prefix::PlanningBytes(basis.rows(),groups.count),
        admission::BoundProduct({2,basis.rows(),sizeof(ColumnLaneInterval)})});
    return lanes::ReservePlannerWorkspace(parent.ledger(),scratch,bytes,true);
  });};
  auto admit=[&](S step,lane_partition::Intervals& part){return lanes::PlannerSetup(comm,true,[&]{
    try{
      const auto& layout=*column.layout;
      const auto base=batch_prefix::CompleteIntervals(layout,spins,false,width,basis,panels);
      auto parts=complete_column::Partition(base,layout.right().multiplicities(),groups.count,step);
      part=std::move(parts[groups.id]);
      return !part.empty()&&ColumnFits(groups,inputs,layout,basis,spins,o,part,stats,width,panels,true);
    }catch(const std::overflow_error&){return false;}
     catch(const local::ResourceLimit&){return false;}
  });};
  const auto reduce=[&](std::array<double,4>& values){n::Reduce(comm,MPI_IN_PLACE,values.data(),4,MPI_DOUBLE,MPI_MAX);};
  pc::SelectPartition(model,owned,o.tile,stats.active_streaming_total_bound,describe,reserve,admit,reduce);
}
