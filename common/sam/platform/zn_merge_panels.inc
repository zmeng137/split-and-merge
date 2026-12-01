// Included inside scalapack_zn_tensor.cc's private namespace.
// Route each input value once to a process-row/column root, then broadcast
// only the input panels needed by that row/column. Output stays distributed.
struct MergePanelPacket { U offset; N value; };
static_assert(sizeof(MergePanelPacket)==24,"merge panel packet ABI");
S MergeLocalCount(S n,S tile,S process,S processes){
  const S blocks=n/tile;
  return blocks/processes*tile+(process<blocks%processes?tile:0)+(process==blocks%processes?n%tile:0);
}
bool MergePanels(const ScalapackNativeGemm& s,const NativeZnTensor& a,
                 const NativeZnTensor& b,NativeZnTwoColumn& out,
                 S selected=std::numeric_limits<S>::max()){
  const auto comm=s.borrowed_communicator();S limit=S{512}<<20,panel_k=std::numeric_limits<S>::max();bool enabled=true,streaming=true;
  Phase(comm,[&]{
    if(const char* x=std::getenv("SAM_ZN_MERGE_PANELS")){
      Require(std::string(x)=="0"||std::string(x)=="1","SAM_ZN_MERGE_PANELS must be 0 or 1");enabled=std::string(x)=="1";
    }
    if(const char* x=std::getenv("SAM_ZN_MERGE_PANEL_BYTES")){
      const std::string text(x);S used=0;limit=std::stoull(text,&used);
      Require(used==text.size()&&!text.empty()&&text[0]!='-'&&limit<=(S{1}<<30),"merge panel budget must be at most 1 GiB");
    }
    if(const char* x=std::getenv("SAM_ZN_MERGE_STREAMING")){
      Require(std::string(x)=="0"||std::string(x)=="1","SAM_ZN_MERGE_STREAMING must be 0 or 1");streaming=std::string(x)=="1";
    }
    if(const char* x=std::getenv("SAM_ZN_MERGE_PANEL_K")){
      const std::string text(x);S used=0;panel_k=std::stoull(text,&used);
      Require(used==text.size()&&!text.empty()&&text[0]!='-'&&panel_k>0,"invalid merge K panel size");
    }
  });
  Agree(comm,4,[&](S i){return U(i==0?limit:i==1?panel_k:i==2?enabled:streaming);});if(!enabled||!limit)return false;
  const S peers=s.logical_size();const auto grid=s.grid();
  const auto groups=s.BorrowRowColumnCommunicators();
  std::optional<local::MemoryReservation> metadata;
  std::vector<int> counts,received,offsets,incoming,cursor;
  Phase(comm,[&]{metadata.emplace(s.ledger()->ReserveWorkspace(Mul(peers,5*sizeof(int))));
    counts.resize(peers);received.resize(peers);offsets.resize(peers);incoming.resize(peers);cursor.resize(peers);});
  constexpr U right_tag=U{1}<<63;
  constexpr S panel_columns=256;
  for(const auto& sec:out.layout->sectors()){
    if(selected!=std::numeric_limits<S>::max()&&sec.charge!=selected)continue;
    const S inner=a.layout->right().multiplicity(sec.charge);if(!sec.elements||!inner)continue;
    auto& result=out.sectors[sec.charge].matrix;const auto l=s.LocalLayout(result.shape,result.tile);
    // Start with the original all-K panel. If collective admission fails,
    // halve K before allocating any output contribution. All later slabs use
    // the admitted width; the final short slab is checked independently.
    S first=0,width=streaming?std::min(inner,panel_k):inner;
    while(first<inner){
    const S span=std::min(width,inner-first);
    const S na=Mul(l.local_rows,span),nb=Mul(span,l.local_columns),nc=Mul(l.local_rows,std::min(panel_columns,l.local_columns));
    // Both roots receive compact column-major matrices. Actual communicator
    // ranks come from rank_order, so reordered BLACS grids are supported.
    const auto visit=[&](auto put){
      for(const auto& fusion:sec.row_fusions){
        const auto& v=a.blocks[BlockIndex(*a.layout,fusion.left_charge,fusion.physical_charge)].matrix;
        const auto vl=s.LocalLayout(v.shape,v.tile);
        for(S j=0;j<vl.local_columns;++j){const S k=GlobalCoordinate(j,v.tile,grid[1],vl.process_column);
          if(k<first||k-first>=span)continue;
          for(S i=0;i<vl.local_rows;++i){
            const S row=fusion.offset+GlobalCoordinate(i,v.tile,grid[0],vl.process_row),pr=row/result.tile%grid[0];
            const S lr=row/(result.tile*grid[0])*result.tile+row%result.tile;
            put(s.rank_order()[pr*grid[1]],U(lr+MergeLocalCount(sec.rows,result.tile,pr,grid[0])*(k-first)),v.data[i+v.leading_dimension*j]);
          }
        }
      }
      for(const auto& fusion:sec.column_fusions){
        const S bi=BlockIndex(*b.layout,sec.charge,fusion.physical_charge);const auto& v=b.blocks[bi].matrix;
        const auto& block=b.layout->blocks()[bi];const auto vl=s.LocalLayout(v.shape,v.tile);
        for(S j=0;j<vl.local_columns;++j){const S r=GlobalCoordinate(j,v.tile,grid[1],vl.process_column);
          for(S i=0;i<vl.local_rows;++i){
            const S row=GlobalCoordinate(i,v.tile,grid[0],vl.process_row),k=row%inner,p=row/inner;
            if(k<first||k-first>=span)continue;
            const S col=fusion.offset+r*block.physical_size+p,pc=col/result.tile%grid[1];
            const S lc=col/(result.tile*grid[1])*result.tile+col%result.tile;
            put(s.rank_order()[pc],right_tag|U(k-first+span*lc),v.data[i+v.leading_dimension*j]);
          }
        }
      }
    };
    std::fill(counts.begin(),counts.end(),0);
    Phase(comm,[&]{visit([&](S rank,U,N){Require(counts[rank]<INT_MAX,"merge panel packet count overflow");++counts[rank];});});
    Mpi(MPI_Alltoall(counts.data(),1,MPI_INT,received.data(),1,MPI_INT,comm));
    S ns=0,nr=0;std::optional<local::MemoryReservation> lease;
    std::vector<MergePanelPacket> send,recv;std::unique_ptr<Complex[]> packed;
    int ready=0,all=0;
    Phase(comm,[&]{
      for(S r=0;r<peers;++r){offsets[r]=Int(ns);incoming[r]=Int(nr);ns=Add(ns,S(counts[r]));nr=Add(nr,S(received[r]));}
      const S values=local::CheckedAdd({na,nb,nc}),bytes=Add(Mul(Add(ns,nr),sizeof(MergePanelPacket)),Mul(values,sizeof(Complex)));
      if(ns>INT_MAX||nr>INT_MAX||na>S(INT_MAX)/2||nb>S(INT_MAX)/2||bytes>limit)return;
      try{lease.emplace(s.ledger()->ReserveWorkspace(Add(bytes,s.safety_reserve_bytes())));
        send.resize(ns);recv.resize(nr);packed=std::make_unique<Complex[]>(std::max<S>(values,1));ready=1;
      }catch(const local::ResourceLimit&){}catch(const std::bad_alloc&){}
    });
    Mpi(MPI_Allreduce(&ready,&all,1,MPI_INT,MPI_MIN,comm));
    if(!all){
      if(!streaming||span==1)return false; // Caller recomputes the selected output before publication.
      width=std::max<S>(1,span/2);continue;
    }
    Phase(comm,[&]{cursor=offsets;visit([&](S rank,U offset,N value){send[cursor[rank]++]={offset,value};});});
    {
      const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeRedistribution,false);
      MPI_Datatype type;Mpi(MPI_Type_contiguous(int(sizeof(MergePanelPacket)),MPI_BYTE,&type));Mpi(MPI_Type_commit(&type));
      MergePanelPacket dummy{};
      const int status=MPI_Alltoallv(send.empty()?&dummy:send.data(),counts.data(),offsets.data(),type,
          recv.empty()?&dummy:recv.data(),received.data(),incoming.data(),type,comm);
      MPI_Type_free(&type);Mpi(status);
      Phase(comm,[&]{for(const auto& p:recv){const bool right=(p.offset&right_tag)!=0;const U at=p.offset&~right_tag;
        Require(at<(right?nb:na),"merge panel destination overflow");
        packed[(right?na:0)+at]={p.value.real,p.value.imag};}
      });
      Mpi(MPI_Bcast(reinterpret_cast<double*>(packed.get()),Int(2*na),MPI_DOUBLE,0,groups[0]));
      Mpi(MPI_Bcast(reinterpret_cast<double*>(packed.get()+na),Int(2*nb),MPI_DOUBLE,0,groups[1]));
    }
    Phase(comm,[&]{
      if(!l.local_rows||!l.local_columns)return;
      const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kLocalGemm,false);
      const char normal='N';const Complex one{1,0},zero{0,0};const int m=Int(l.local_rows),k=Int(span);
      Complex* panel=packed.get()+na+nb;
      for(S start=0;start<l.local_columns;start+=panel_columns){
        const int n=Int(std::min(panel_columns,l.local_columns-start));
        zgemm_(&normal,&normal,&m,&n,&k,&one,packed.get(),&m,packed.get()+na+span*start,&k,&zero,panel,&m);
        for(int j=0;j<n;++j)for(int i=0;i<m;++i){const auto z=panel[i+l.local_rows*j];
          if(!std::isfinite(z.real())||!std::isfinite(z.imag()))throw local::NumericalFailure("Zn panel merge produced nonfinite values");
          auto& target=result.data[i+result.leading_dimension*(start+j)];
          if(!first)target={z.real(),z.imag()};
          else{target.real+=z.real();target.imag+=z.imag();}
          if(!std::isfinite(target.real)||!std::isfinite(target.imag))throw local::NumericalFailure("Zn streamed merge sum nonfinite");
        }
      }
    });
    first+=span;
    }
  }
  return true;
}
