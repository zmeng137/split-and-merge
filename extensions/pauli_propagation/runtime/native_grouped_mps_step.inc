// Private implementation included by native_mpo.cc after the distributed helpers.
T Fourier(const p::ScalapackNativeGemm& s,const symmetry::ZnColumnBasis& basis,S charge,S first,S count,
    bool project,const T& input,const Options& o,Statistics& stats){
  const S d=basis.dimension(),offset=n::Add(basis.charge_offset(charge),first);
  auto u=Matrix(s,project?count:d,project?d:count,o.tile,[&](S row,S col){
    return project?std::conj(basis.amplitude(offset+row,col)):basis.amplitude(offset+col,row);
  });
  auto out=Allocate(s,SafeLayout(s,{project?count:d,input.matrix.shape[1]},{0},{1},o.tile));
  Gemm(s,Op::kNoTranspose,u.matrix,input.matrix,out.matrix,o,stats,nullptr,lane_cost::Family::op);
  ++stats.operator_gemms;
  return out;
}

// Columns flatten (spectator, incoming MPO edge, right panel). The spectator
// combines the unchanged Fourier coordinate and the incoming bra virtual index.
void ApplyWordFactors(const p::ScalapackNativeGemm& s,T& y,const symmetry::ZnColumnBasis& basis,
    ColumnSpins spins,S first,S spectator,S width,const Options& o,Statistics& stats,
    PreparedRoutes& prepared,PhysicalColumnFactors* cache,bool skip_identity){
  const S order=basis.rows();
  std::vector<S> ext,bits,tail;
  n::Phase(s.borrowed_communicator(),[&]{
    ext.assign(order,2);bits.resize(order);tail={order,order+1,order+2};
    for(S a=0;a<order;++a)bits[a]=a;
    ext.push_back(spectator);ext.push_back(spins[first].left_dim);ext.push_back(width);
  });
  y.layout=SafeLayout(s,ext,bits,tail,o.tile);
  for(S spin=0;spin<order;++spin){
    const S i=first+spin,bit=order-1-spin;const auto dims=spins[i];
    if(skip_identity&&!cache&&o.enable_identity_shortcuts&&ExactIdentity(spins.query.spins[spins.first+i])){
      ++stats.identity_spin_applications_skipped;continue;
    }
    std::vector<S> rest;
    n::Phase(s.borrowed_communicator(),[&]{rest.reserve(order+1);for(S a=0;a<order+3;++a)if(a!=bit&&a!=order+1)rest.push_back(a);});
    y=Route(s,y,SafeLayout(s,ext,{order+1,bit},rest,o.tile),o,stats,prepared);
    T transient;const V* g=nullptr;
    if(cache){
      g=&cache->Get(i,transient);
      if(o.production_model)o.production_model->Movement(g->shape[0],g->shape[1],true);
    }
    else{
      const auto& f=spins.query.spins[spins.first+i];
      transient=Matrix(s,n::Mul(2,dims.right_dim),n::Mul(2,dims.left_dim),o.tile,[&](S row,S col){
        C z{};for(S a=0;a<4;++a)z+=f.coefficients[(col/2*4+a)*f.right_dim+row/2]*Pauli(a,row%2,col%2);
        return z;
      });g=&transient.matrix;
    }
    ext[order+1]=dims.right_dim;
    auto out=Allocate(s,SafeLayout(s,ext,{order+1,bit},rest,o.tile));
    Gemm(s,Op::kNoTranspose,*g,y.matrix,out.matrix,o,stats,nullptr,lane_cost::Family::op);++stats.operator_gemms;
    y=std::move(out);
  }
  y=Route(s,y,SafeLayout(s,ext,bits,tail,o.tile),o,stats,prepared);
  y.layout=SafeLayout(s,{basis.dimension(),spectator,spins[first+order-1].right_dim,width},{0},{1,2,3},o.tile);
}
void CopyRectangle(const p::ScalapackNativeGemm& s,const V& source,const V& target,
    std::array<S,2> from,std::array<S,2> to,std::array<S,2> shape,bool add,const Options& o,Statistics& stats){
  const double start=MPI_Wtime();
  if(o.production_model)o.production_model->Movement(shape[0],shape[1],false);
  RoutePanel(s,source,target,from,to,shape,o.frame_elements,o.workspace_limit_bytes,add,&stats.routes);
  stats.route_seconds+=MPI_Wtime()-start;
  if(add)++stats.grouped_add_routes;else ++stats.grouped_panel_copies;
}
struct OperatorTimer{
  Statistics& stats;double start,routes,acquisition;
  explicit OperatorTimer(Statistics& st):stats(st),start(MPI_Wtime()),routes(st.route_seconds),
      acquisition(st.operator_input.source_acquisition_seconds){}
  ~OperatorTimer(){stats.RecordOperatorStage(MPI_Wtime()-start,routes,acquisition);}
};
void DoublePanel(const p::ScalapackNativeGemm& s,const p::NativeZnTensor& column,
    const symmetry::ZnColumnBasis& basis,const symmetry::ZnColumnProduct& product,ColumnSpins spins,
    const symmetry::ZnTensorBlock& kb,S qb,const T& e,S start,S width,S first,
    Environments& next,grouped_mps::Panels panel,const Options& o,Statistics& stats,PreparedRoutes& prepared,
    PhysicalColumnFactors* cache){
  const auto& layout=*column.layout;
  const S h=basis.rows(),bl=layout.left().multiplicity(qb),kl=kb.left_size;
  const S din=spins[0].left_dim,mid=spins[h-1].right_dim,dout=spins[2*h-1].right_dim;
  const auto& ket=column.blocks[BlockIndex(layout,kb.left_charge,kb.physical_charge)];
  auto index=[&](S a,S ia,S b,S ib){return product.encode({{{a,ia},{b,ib},{}}}).index;};
  for(S a=0;a<h;++a){
    const S b=(kb.physical_charge+h-a)%h,ma=basis.charge_size(a),mb=basis.charge_size(b);
    if(!ma)continue;
    for(S j=0;j<mb;){
      const S nj=std::min(panel.j,mb-j);
      auto x=Allocate(s,SafeLayout(s,{bl,din,nj,ma,width},{0,1},{2,3,4},o.tile));
      const double t=MPI_Wtime(),routes=stats.route_seconds;
      for(S jj=0;jj<nj;++jj)for(S ia=0;ia<ma;++ia){
        auto copy=Allocate(s,SafeLayout(s,{kl,width},{0},{1},o.tile));
        CopyRectangle(s,ket.matrix,copy.matrix,{n::Mul(index(a,ia,b,j+jj),kl),start},{0,0},{kl,width},false,o,stats);
        auto dest=x.matrix;dest.origin={0,n::Mul(n::Add(n::Mul(jj,ma),ia),width)};dest.shape={n::Mul(bl,din),width};
        Gemm(s,Op::kNoTranspose,e.matrix,copy.matrix,dest,o,stats);++stats.ket_gemms;
      }
      stats.ket_seconds+=std::max(0.,MPI_Wtime()-t-(stats.route_seconds-routes));
      T y;
      {
        OperatorTimer timer(stats);
        x=Route(s,x,SafeLayout(s,{bl,din,nj,ma,width},{3},{2,0,1,4},o.tile),o,stats,prepared);
        y=Fourier(s,basis,a,0,ma,false,x,o,stats);x={};
        ApplyWordFactors(s,y,basis,spins,0,n::Mul(nj,bl),width,o,stats,prepared,cache,false);
        stats.first_column_factors=n::Add(stats.first_column_factors,h);
      }
      for(S ap=0;ap<h;++ap)for(S v=0;v<basis.charge_size(ap);){
        const S nv=std::min(panel.v,basis.charge_size(ap)-v);
        T z;
        {
          OperatorTimer timer(stats);
          auto partial=Fourier(s,basis,ap,v,nv,true,y,o,stats);
          ++stats.grouped_projections;
          partial.layout=SafeLayout(s,{nv,nj,bl,mid,width},{0},{1,2,3,4},o.tile);
          partial=Route(s,partial,SafeLayout(s,{nv,nj,bl,mid,width},{1},{0,2,3,4},o.tile),o,stats,prepared);
          z=Fourier(s,basis,b,j,nj,false,partial,o,stats);partial={};
          ApplyWordFactors(s,z,basis,spins,h,n::Mul(nv,bl),width,o,stats,prepared,cache,false);
          stats.second_column_factors=n::Add(stats.second_column_factors,h);
        }
        for(const auto& bb:layout.blocks())if(bb.left_charge==qb){
          const S bp=(bb.physical_charge+h-ap)%h;
          const auto& original=column.blocks[BlockIndex(layout,qb,bb.physical_charge)];
          for(S w=0;w<basis.charge_size(bp);){
            const S nw=std::min(panel.w,basis.charge_size(bp)-w);
            T proj;
            {
              OperatorTimer timer(stats);
              proj=Fourier(s,basis,bp,w,nw,true,z,o,stats);++stats.grouped_projections;
              proj.layout=SafeLayout(s,{nw,nv,bl,dout,width},{0},{1,2,3,4},o.tile);
              proj=Route(s,proj,SafeLayout(s,{nw,nv,bl,dout,width},{0,1,2},{3,4},o.tile),o,stats,prepared);
            }
            const double bra_start=MPI_Wtime(),route_start=stats.route_seconds;
            for(S ww=0;ww<nw;++ww){
              const S rows=n::Mul(nv,bl);
              auto bra=Allocate(s,SafeLayout(s,{rows,bb.right_size},{0},{1},o.tile));
              CopyRectangle(s,original.matrix,bra.matrix,{n::Mul(index(ap,v,bp,w+ww),bl),0},{0,0},
                  {rows,bb.right_size},false,o,stats);
              auto rhs=proj.matrix;rhs.origin={n::Mul(ww,rows),0};rhs.shape={rows,n::Mul(dout,width)};
              auto c=Allocate(s,SafeLayout(s,{bb.right_size,dout,width},{0},{1,2},o.tile));
              Gemm(s,Op::kConjugateTranspose,bra.matrix,rhs,c.matrix,o,stats,nullptr,lane_cost::Family::bra);++stats.bra_gemms;
              bra={};
              c=Route(s,c,SafeLayout(s,{bb.right_size,dout,width},{0,1},{2},o.tile),o,stats,prepared);
              CopyRectangle(s,c.matrix,next[bb.right_charge*h+kb.right_charge].matrix,{0,0},{0,start-first},
                  {n::Mul(bb.right_size,dout),width},true,o,stats);
            }
            stats.bra_seconds+=std::max(0.,MPI_Wtime()-bra_start-(stats.route_seconds-route_start));
            w+=nw;
          }
        }
        v+=nv;
      }
      j+=nj;
    }
  }
}
