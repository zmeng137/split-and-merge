// One bounded route scatters U/Vh into final tensor axes and absorbs lambda.
// Included inside scalapack_zn_tensor.cc's private namespace.
bool SplitDirectEnabled(MPI_Comm comm,const NativeZnSvdResult& svd){
  S retained=0;Phase(comm,[&]{for(const auto& f:svd.sectors)retained=Add(retained,f.retained_rank);});
  // The complete chi256 trajectory improved. The large-factor sample showed
  // mixed timing, so require explicit opt-in beyond the measured small range.
  bool enabled=retained<=256;
  Phase(comm,[&]{if(const char* text=std::getenv("SAM_ZN_SPLIT_DIRECT")){
    const std::string value(text);Require(value=="0"||value=="1","SAM_ZN_SPLIT_DIRECT must be 0 or 1");enabled=value=="1";
  }});
  Agree(comm,1,[&](S){return U(enabled);});return enabled;
}
void SplitDirect(const ScalapackNativeGemm& s,const ZnTwoColumnLayout& layout,
                 const NativeZnSvdResult& svd,NativeZnLambdaSide side,
                 NativeZnTensorPair& out,const NativeZnTensorOptions& opts,
                 const detail::NativeZnFactorPlacement* placement=nullptr){
  const auto comm=s.borrowed_communicator();const S n=layout.order();
  const bool profile=detail::ZnCommunicationProfileEnabled();
  const double begin=profile?MPI_Wtime():0;
  NativeTensorStatistics route_statistics;
  const S left_count=out.left.blocks.size(),count=Add(left_count,out.right.blocks.size());
  std::optional<local::MemoryReservation> metadata;
  std::vector<S> source_prefix,target_prefix,left_index,right_index,target_lld;
  std::vector<ScalapackLocalMatrixLayout> local_source;
  std::vector<NativeGemmMatrixView*> target;
  Phase(comm,[&]{
    metadata.emplace(s.ledger()->ReserveWorkspace(Add(
        Add(16384,Mul(Add(Add(Mul(2,n),count),4),128)),Mul(count,sizeof(S)))));
    source_prefix.assign(Add(Mul(2,n),1),0);target_prefix.assign(Add(count,1),0);local_source.resize(Mul(2,n));
    target.resize(count);target_lld.resize(count);left_index.assign(Mul(n,n),count);right_index.assign(Mul(n,n),count);
  });
  for(S i=0;i<count;++i){
    auto& t=i<left_count?out.left:out.right;const S j=i<left_count?i:i-left_count;
    t.blocks[j]=NewBlock(s,t.layout->blocks()[j],opts.tile);
    Phase(comm,[&]{
      const auto& b=t.layout->blocks()[j];target[i]=&t.blocks[j].matrix;
      target_prefix[i+1]=Add(target_prefix[i],Mul(target[i]->shape[0],target[i]->shape[1]));
      (i<left_count?left_index:right_index)[b.left_charge*n+b.physical_charge]=i;
      const auto l=s.LocalLayout(target[i]->shape,opts.tile);
      target_lld[i]=l.leading_dimension;
      for(S c=0;c<l.local_columns;++c)for(S r=0;r<l.local_rows;++r)
        target[i]->data[r+target[i]->leading_dimension*c]={std::numeric_limits<double>::quiet_NaN(),0};
    });
  }
  Phase(comm,[&]{for(S j=0;j<2*n;++j){
    const auto& v=j%2?svd.sectors[j/2].vh:svd.sectors[j/2].u;
    const auto* source=placement?placement->sources[j/2]:&s;
    if(source&&v.shape[0]&&v.shape[1])local_source[j]=source->LocalLayout(v.shape,v.tile);
    source_prefix[j+1]=Add(source_prefix[j],local_source[j].local_elements);
  }});

  const double prepared_at=profile?MPI_Wtime():0;
  native_runtime::Route(comm,s.ledger(),source_prefix.back(),opts.frame_elements,
    [&](S at){
      const S j=S(std::upper_bound(source_prefix.begin(),source_prefix.end(),at)-source_prefix.begin()-1),q=j/2;
      const bool right=j%2;const auto& f=svd.sectors[q];const auto& v=right?f.vh:f.u;const auto& l=local_source[j];
      const S pos=at-source_prefix[j],i=pos%l.local_rows,c=pos/l.local_rows;
      const auto source_grid=(placement?placement->sources[q]:&s)->grid();
      const S row=GlobalCoordinate(i,v.tile,source_grid[0],l.process_row),col=GlobalCoordinate(c,v.tile,source_grid[1],l.process_column);
      N value=v.data[i+v.leading_dimension*c];
      Require(std::isfinite(value.real)&&std::isfinite(value.imag),"nonfinite direct split source");
      const auto dst=detail::ZnSplitFactorCoordinate(layout,q,f.retained_rank,right,row,col);
      const S b=(right?right_index:left_index)[dst.left_charge*n+dst.physical_charge];
      const S r=dst.row,z=dst.column;
      Require(b<count,"direct split destination block absent");
      if((right&&side==NativeZnLambdaSide::kRight)||(!right&&side==NativeZnLambdaSide::kLeft)){
        const double weight=f.lambda[dst.lambda_index];value.real*=weight;value.imag*=weight;
      }
      Require(std::isfinite(value.real)&&std::isfinite(value.imag),"direct split scaling nonfinite");
      return native_runtime::Entry{Add(target_prefix[b],Add(r,Mul(target[b]->shape[0],z))),value};
    },[&](S encoded){
      const S b=S(std::upper_bound(target_prefix.begin(),target_prefix.end(),encoded)-target_prefix.begin()-1);
      Require(b<count,"direct split address outside output");const S at=encoded-target_prefix[b],m=target[b]->shape[0];
      const auto address=detail::ZnSplitBlockAddress(m,at%m,at/m,opts.tile,s.grid());
      return std::pair<S,S>{s.rank_order()[address.rank],encoded};
    },[&](S encoded,N value){
      const S b=S(std::upper_bound(target_prefix.begin(),target_prefix.end(),encoded)-target_prefix.begin()-1);
      Require(b<count,"direct split write outside output");auto& v=*target[b];const S at=encoded-target_prefix[b],r=at%v.shape[0],c=at/v.shape[0];
      const auto address=detail::ZnSplitBlockAddress(v.shape[0],r,c,opts.tile,s.grid());
      Require(s.rank_order()[address.rank]==s.logical_rank(),"direct split wrong owner");
      // The allocator may pad leading_dimension above its minimal local rows.
      // Shape, tile and session are immutable for the whole route.
      const S i=address.offset/target_lld[b],j=address.offset%target_lld[b];
      auto& z=v.data[j+v.leading_dimension*i];Require(std::isnan(z.real),"duplicate direct split destination");z=value;
    },profile?&route_statistics:nullptr);
  const double routed_at=profile?MPI_Wtime():0;
  Phase(comm,[&]{for(auto* v:target)Finite(s,*v);});
  if(profile){
    const auto& t=route_statistics;
    std::fprintf(stderr,"[sam.zn_split_handoff] scope=rank_local rank=%zu from_group=%d detail_available=%d exchange_available=%d prepare_seconds=%.12g route_seconds=%.12g validation_seconds=%.12g setup_seconds=%.12g mapping_seconds=%.12g packing_seconds=%.12g send_pack_seconds=%.12g receive_apply_seconds=%.12g agreement_seconds=%.12g count_exchange_seconds=%.12g payload_exchange_seconds=%.12g count_calls=%llu payload_calls=%llu frames=%llu wire_sent_bytes=%llu wire_received_bytes=%llu local_source_values=%zu\n",
        s.logical_rank(),int(placement!=nullptr),int(t.route_detail_available),int(t.owner_exchange_detail_available),
        prepared_at-begin,routed_at-prepared_at,MPI_Wtime()-routed_at,t.redistribution_setup_seconds,
        t.redistribution_mapping_seconds,t.redistribution_packing_seconds,t.redistribution_send_pack_seconds,
        t.redistribution_receive_apply_seconds,t.redistribution_agreement_seconds,
        t.redistribution_counts_exchange_seconds,t.redistribution_payload_exchange_seconds,
        (unsigned long long)t.redistribution_counts_exchange_calls,(unsigned long long)t.redistribution_payload_exchange_calls,
        (unsigned long long)t.redistribution_frames,(unsigned long long)t.redistribution_wire_sent_bytes,
        (unsigned long long)t.redistribution_wire_received_bytes,source_prefix.back());
    std::fflush(stderr);
  }
}
