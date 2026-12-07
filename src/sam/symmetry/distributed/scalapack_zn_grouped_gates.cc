#include "symmetry/distributed/scalapack_zn_grouped_gates.h"
#include "mps/native/mpi_native_tensor_runtime.h"
#include "runtime/mpi_uint64_sequence_agreement.h"
#include "symmetry/zn_physical_frame_blas.h"
#include "symmetry/zn_physical_frame_batch.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>

namespace sam::platform {
namespace {
using S=std::size_t;
using C=symmetry::ZnComplex;
using N=ScalapackComplex128;
using Index=symmetry::ZnColumnIndex;
using Product=symmetry::ZnColumnProduct;
using Basis=symmetry::ZnColumnBasis;
using Coordinates=std::array<Index,3>;
using native_runtime::Add;
using native_runtime::Mul;
using native_runtime::Phase;
using native_runtime::Require;
constexpr S max_order=Basis::kMaxRows,max_blocks=max_order*max_order,max_groups=max_blocks*max_order;
enum class Op { rx, vertical, horizontal };
bool Finite(C z){return std::isfinite(z.real())&&std::isfinite(z.imag());}
std::uint64_t Bits(double v){std::uint64_t u;std::memcpy(&u,&v,sizeof(u));return u;}
template<class F>void Agree(MPI_Comm c,S n,F value){
  bool same=false;native_runtime::Mpi(detail::AllreduceUint64SequenceAgreement(c,n,value,&same));
  Require(same,"Zn grouped operation disagrees across ranks");
}
S Global(S i,S tile,S processes,S coordinate){return (i/tile*processes+coordinate)*tile+i%tile;}
S Find(const S* offsets,S count,S value){
  const S* p=std::upper_bound(offsets,offsets+count+1,value);
  Require(p!=offsets&&p!=offsets+count+1,"Zn grouped index outside partition");
  return static_cast<S>(p-offsets-1);
}
void CheckProduct(const Basis& basis,const Product& product){
  Require(product.width()>=1&&product.width()<=3&&basis.rows()==product.space().order(),
    "Zn grouped basis width/order invalid");
  for(S q=0;q<basis.rows();++q)
    Require(product.column_multiplicity(q)==basis.charge_size(q),"Zn grouped column basis multiplicities differ");
}
struct Block {
  ScalapackLocalMatrixLayout source{},target{};
  std::array<S,2> shape{};
};
struct Group {
  S first_frame=0,frames=0,active_charge=0,length=0;
};
struct Plan {
  std::array<Block,max_blocks> block{};
  std::array<Group,max_groups> group{};
  std::array<S,max_groups+1> global{},local{};
  std::array<S,max_blocks+1> input{},matrix{};
  std::array<std::array<S,max_order+1>,max_order> pair{};
  std::array<S,3> spectator_axes{};
  std::optional<Product> spectator;
  S n=0,blocks=0,groups=0,axis=0,other=0,spectators=0,local_frames=0;
  bool horizontal=false;
};
void Describe(const ScalapackNativeGemm& s,const Basis& basis,const Product& product,
              const NativeZnTensor& site,Op op,S axis,S other,const NativeZnGateOptions& o,
              Plan& p,NativeZnGateMemory& memory){
  p.n=basis.rows();p.blocks=site.blocks.size();p.axis=axis;p.other=other;p.horizontal=op==Op::horizontal;
  Require(p.blocks<=max_blocks&&site.layout&&site.metadata_lease&&site.metadata_lease->BelongsTo(s.ledger())&&
    site.layout->blocks().size()==p.blocks&&
    site.layout->physical()==product.space(),"Zn grouped tensor layout invalid");
  Require(axis<product.width()&&other<product.width(),"Zn grouped gate axis outside site");
  Require(o.output_tile&&o.output_tile<=INT_MAX&&o.route_frame_elements&&
    std::isfinite(o.charge_leakage_tolerance)&&o.charge_leakage_tolerance>=0,"Zn grouped gate options invalid");
  Require(Mul(Mul(s.logical_size(),o.route_frame_elements),sizeof(native_runtime::Entry))<=INT_MAX,
    "Zn grouped route frame exceeds MPI count");
  for(S j=0;j<product.width();++j)if(j!=axis&&j!=other)p.spectator_axes[p.spectators++]=j;
  if(p.spectators)p.spectator.emplace(symmetry::ZnChargeSpace::Physical(basis),p.spectators);
  for(S q=0;q<p.n;++q)for(S k2=0;k2<p.n;++k2)
    p.pair[q][k2+1]=Add(p.pair[q][k2],Mul(basis.charge_size((q+p.n-k2)%p.n),basis.charge_size(k2)));
  S first=0;
  for(S b=0;b<p.blocks;++b){
    const auto& t=site.layout->blocks()[b];const auto& v=site.blocks[b].matrix;
    const auto& axes=site.blocks[b].layout;
    Require(axes.extents.size()==3&&axes.extents[0]==t.left_size&&axes.extents[1]==t.physical_size&&
      axes.extents[2]==t.right_size&&axes.row_axes.size()==2&&axes.row_axes[0]==1&&axes.row_axes[1]==0&&
      axes.column_axes.size()==1&&axes.column_axes[0]==2&&axes.tile==v.tile,"Zn grouped native axis convention differs");
    auto& block=p.block[b];block.shape={Mul(t.left_size,t.physical_size),t.right_size};
    Require(v.shape==block.shape&&v.global_shape==v.shape&&v.origin==std::array<S,2>{0,0}&&
      v.tile&&v.tile<=INT_MAX&&v.grid_identity==s.grid_identity()&&v.lifetime&&v.lease&&
      v.lease->BelongsTo(s.ledger())&&Mul(v.storage_elements,sizeof(N))<=v.lease->bytes(),
      "Zn grouped input view or lease invalid");
    block.source=s.LocalLayout(v.shape,v.tile);block.target=s.LocalLayout(v.shape,o.output_tile);
    Require(v.leading_dimension>=block.source.leading_dimension&&v.leading_dimension<=INT_MAX&&
      (!v.data||reinterpret_cast<std::uintptr_t>(v.data)%alignof(N)==0)&&
      (!block.source.local_elements||(v.data&&v.storage_elements>=Mul(v.leading_dimension,block.source.local_columns))),
      "Zn grouped native local input missing");
    p.matrix[b+1]=Add(p.matrix[b],t.elements);p.input[b+1]=Add(p.input[b],block.source.local_elements);
    memory.input_storage_bytes=Add(memory.input_storage_bytes,Mul(v.storage_elements,sizeof(N)));
    memory.output_storage_bytes=Add(memory.output_storage_bytes,Mul(block.target.storage_elements,sizeof(N)));
    for(S ks=0;ks<p.n;++ks){
      const S i=p.groups++;auto& g=p.group[i];
      const S ds=p.spectator?p.spectator->space().multiplicity(ks):S(ks==0);
      g.active_charge=(t.physical_charge+p.n-ks)%p.n;
      g.length=p.horizontal?p.pair[g.active_charge][p.n]:basis.charge_size(g.active_charge);
      g.frames=Mul(Mul(t.left_size,t.right_size),ds);g.first_frame=first;first=Add(first,g.frames);
      const S start=(s.logical_rank()+s.logical_size()-g.first_frame%s.logical_size())%s.logical_size();
      const S owned=start<g.frames?1+(g.frames-1-start)/s.logical_size():0;
      p.local_frames=Add(p.local_frames,owned);
      p.global[i+1]=Add(p.global[i],Mul(g.frames,g.length));p.local[i+1]=Add(p.local[i],Mul(owned,g.length));
    }
  }
  Require(p.global[p.groups]==site.layout->elements(),"Zn grouped gate frame partition incomplete");
  memory.output_metadata_bytes=Mul(p.blocks,sizeof(NativeGemmMatrixView));
  memory.local_physical_frames=p.local_frames;memory.packed_shard_elements=p.local[p.groups];
}
void AllocateViews(const ScalapackNativeGemm& s,const Plan& p,S tile,NativeZnGateMatrices& out){
  out.metadata_lease=std::make_shared<local::MemoryReservation>(s.ledger()->ReserveResident(out.memory.output_metadata_bytes));
  out.matrices.resize(p.blocks);
  Require(out.matrices.capacity()==p.blocks,"Zn grouped matrix metadata exceeds lease");
  const double nan=std::numeric_limits<double>::quiet_NaN();
  for(S b=0;b<p.blocks;++b){
    const auto& t=p.block[b];const S count=t.target.storage_elements;
    auto lease=std::make_shared<local::MemoryReservation>(s.ledger()->ReserveResident(Mul(count,sizeof(N))));
    auto data=std::make_shared<std::vector<N>>(count,N{nan,nan});
    Require(data->capacity()==count,"Zn grouped output storage exceeds lease");
    out.matrices[b]={data->data(),count,t.target.leading_dimension,t.shape,{0,0},t.shape,tile,data,lease,s.grid_identity()};
  }
}
// Changes of grouping never alter the axes carried by the physical state.
// 'frame' combines external degeneracy with the passive physical coordinates;
// all terms of the selected single-column/column-pair gate meet on one owner.
S EncodeFrame(const Plan& p,const Basis& basis,const Product& product,const NativeZnTensor& site,
              S b,S row,S col){
  const auto& t=site.layout->blocks()[b];
  const auto x=product.decode(t.physical_charge,row/t.left_size);
  Coordinates passive{};
  for(S j=0;j<p.spectators;++j)passive[j]=x[p.spectator_axes[j]];
  const Index spectator=p.spectator?p.spectator->encode(passive):Index{0,0};
  const S i=b*p.n+spectator.charge;const auto& g=p.group[i];
  const S frame=row%t.left_size+t.left_size*(col+t.right_size*spectator.index);
  const auto a=x[p.axis],c=x[p.other];
  const S active=p.horizontal?p.pair[g.active_charge][c.charge]+a.index+basis.charge_size(a.charge)*c.index:a.index;
  return p.global[i]+frame*g.length+active;
}
S MatrixIndex(const Plan& p,const Basis& basis,const Product& product,const NativeZnTensor& site,
              S i,S frame,S active){
  const S b=i/p.n;const auto& g=p.group[i];const auto& t=site.layout->blocks()[b];
  Coordinates x{};const S external=t.left_size*t.right_size;
  if(p.spectator){
    const auto passive=p.spectator->decode(i%p.n,frame/external);
    for(S j=0;j<p.spectators;++j)x[p.spectator_axes[j]]=passive[j];
  }
  if(p.horizontal){
    const S k2=Find(p.pair[g.active_charge].data(),p.n,active),k1=(g.active_charge+p.n-k2)%p.n;
    const S at=active-p.pair[g.active_charge][k2],d1=basis.charge_size(k1);
    x[p.axis]={k1,at%d1};x[p.other]={k2,at/d1};
  }else x[p.axis]={g.active_charge,active};
  const auto physical=product.encode(x);
  Require(physical.charge==t.physical_charge,"Zn grouped gate changed total physical charge");
  return p.matrix[b]+frame%t.left_size+t.left_size*(physical.index+t.physical_size*(frame%external/t.left_size));
}
void Kernel(const Basis& basis,const Plan& p,Op op,double angle,const NativeZnGateOptions& options,
            C* packed,NativeZnGateMatrices& out){
  native_runtime::Measure time(&out.physical_kernel_seconds);
  const S d=basis.dimension();
  std::array<symmetry::ZnDenseMatrix,max_order> rx;
  std::optional<symmetry::ZnHorizontalOrbitGate> orbit;
  std::optional<symmetry::ZnPairWorkspace> scratch;
  std::optional<symmetry::ZnHorizontalZZKernel> horizontal;
  std::optional<symmetry::ZnPhysicalFrameBatch> batch;
  symmetry::ZnVector work;
  if(op==Op::rx){
    for(S q=0;q<p.n;++q)rx[q]=symmetry::ZnColumnRXMatrix(basis,q,angle);
    batch.emplace(d);
  }else if(op==Op::vertical){
    work=symmetry::ApplyZnColumnZZ(basis,angle,symmetry::ZnVector(d,C{1,0}));
  }else{
    if(p.n<=symmetry::ZnHorizontalOrbitGate::kMaxRows&&
       options.charge_leakage_tolerance>=64*p.n*std::numeric_limits<double>::epsilon()){
      orbit.emplace(basis,angle);
      if(!orbit->invariant_phases())orbit.reset();
    }
    if(!orbit){scratch.emplace(basis,options.max_pair_elements);horizontal.emplace(basis,angle,*scratch);work.resize(Mul(d,d));}
    if(orbit){out.horizontal_orbit_frames=p.local_frames;out.horizontal_phase_certificates=p.local_frames?1:0;}
    else out.horizontal_full_transform_frames=p.local_frames;
  }
  for(S i=0;i<p.groups;++i){
    const auto& g=p.group[i];const S q=g.active_charge;
    if(op==Op::rx){
      const S count=(p.local[i+1]-p.local[i])/g.length;
      if(count)out.rx_batch_calls+=batch->Apply(rx[q],count,packed+p.local[i],
        [](C z){return z;},[](C z){return z;},local::ZnPhysicalFrameBlas{});
      out.rx_batched_frames+=count;
      continue;
    }
    for(S start=p.local[i];start<p.local[i+1];start+=g.length){
      C* const frame=packed+start;
      if(op==Op::vertical){
        for(S j=0;j<g.length;++j)frame[j]*=work[basis.charge_offset(q)+j];
      }else if(orbit)orbit->Apply(q,frame,g.length);
      else{
        std::fill(work.begin(),work.end(),C{});
        for(S k2=0;k2<p.n;++k2){
          const S k1=(q+p.n-k2)%p.n,w=basis.charge_size(k1);
          for(S j=0;j<basis.charge_size(k2);++j)
            std::copy_n(frame+p.pair[q][k2]+w*j,w,work.data()+basis.charge_offset(k1)+d*(basis.charge_offset(k2)+j));
        }
        horizontal->Apply(work);long double total=0,leak=0;
        for(S right=0;right<d;++right)for(S left=0;left<d;++left){
          const C z=work[left+d*right];
          Require(Finite(z),"Zn grouped horizontal result nonfinite");
          const long double w=static_cast<long double>(z.real())*z.real()+static_cast<long double>(z.imag())*z.imag();
          total+=w;
          if((basis.entries()[left].charge+basis.entries()[right].charge)%p.n!=q)leak+=w;
        }
        if(!std::isfinite(total)||!std::isfinite(leak)||leak>total*options.charge_leakage_tolerance*options.charge_leakage_tolerance)
          throw local::NumericalFailure("Zn grouped horizontal gate violates charge conservation");
        if(total>0)out.maximum_charge_leakage=std::max(out.maximum_charge_leakage,static_cast<double>(std::sqrt(leak/total)));
        for(S k2=0;k2<p.n;++k2){
          const S k1=(q+p.n-k2)%p.n,w=basis.charge_size(k1);
          for(S j=0;j<basis.charge_size(k2);++j)
            std::copy_n(work.data()+basis.charge_offset(k1)+d*(basis.charge_offset(k2)+j),w,frame+p.pair[q][k2]+w*j);
        }
      }
    }
  }
}
NativeZnGateMatrices Apply(const ScalapackNativeGemm& s,const Basis& basis,const Product& product,
    const NativeZnTensor& site,Op op,S axis,S other,double angle,NativeZnGateOptions o){
  const auto comm=s.borrowed_communicator();
  const std::array<std::uint64_t,12> args{static_cast<std::uint64_t>(op),basis.rows(),product.width(),
    site.blocks.size(),axis,other,Bits(angle),o.output_tile,o.route_frame_elements,o.max_pair_elements,
    Bits(o.charge_leakage_tolerance),site.layout?site.layout->order():0};
  Agree(comm,args.size(),[&](S i){return args[i];});
  Plan p;NativeZnGateMatrices out;auto& m=out.memory;
  std::optional<local::MemoryReservation> mapping,scratch,shard;
  std::unique_ptr<C[]> packed;
  Phase(comm,[&]{
    // Product maps contain charge offsets, independent of the full physical
    // Hilbert dimension. The bound includes temporary copies of charge spaces.
    m.mapping_metadata_bytes=Add(sizeof(Plan),Mul(1024,Mul(basis.rows()+1,basis.rows()+1)));
    mapping.emplace(s.ledger()->ReserveWorkspace(m.mapping_metadata_bytes));
    CheckProduct(basis,product);Require(std::isfinite(angle),"Zn grouped gate angle nonfinite");
    Describe(s,basis,product,site,op,axis,other,o,p,m);
  });
  for(S q=0;q<p.n;++q){
    const std::array<S,3> dims{site.layout->left().multiplicity(q),site.layout->physical().multiplicity(q),
                              site.layout->right().multiplicity(q)};
    Agree(comm,dims.size(),[&](S i){return dims[i];});
  }
  Agree(comm,p.blocks,[&](S b){return site.blocks[b].matrix.tile;});
  const bool diagonal_local=op==Op::vertical&&std::all_of(site.blocks.begin(),site.blocks.end(),
    [&](const auto& b){return b.matrix.tile==o.output_tile;});
  if(diagonal_local){
    // On a fixed computational translation orbit the vertical ZZ energy is
    // constant. It stays diagonal in the column momentum basis on this axis.
    Phase(comm,[&]{
      m.local_physical_frames=0;m.packed_shard_elements=0;
      m.physical_scratch_bytes=Mul(4*sizeof(C),basis.dimension());
      m.workspace_bound=Add(m.mapping_metadata_bytes,m.physical_scratch_bytes);
      m.additional_peak_bytes=local::CheckedAdd({m.workspace_bound,m.output_metadata_bytes,m.output_storage_bytes});
      scratch.emplace(s.ledger()->ReserveWorkspace(m.physical_scratch_bytes));
      AllocateViews(s,p,o.output_tile,out);
      native_runtime::Measure time(&out.physical_kernel_seconds);
      const auto phases=symmetry::ApplyZnColumnZZ(basis,angle,symmetry::ZnVector(basis.dimension(),C{1,0}));
      for(S b=0;b<p.blocks;++b){
        const auto& l=p.block[b].source;const auto& t=site.layout->blocks()[b];
        const auto& src=site.blocks[b].matrix;auto& dst=out.matrices[b];
        for(S i=0;i<l.local_rows;++i){
          const S row=Global(i,src.tile,s.grid()[0],l.process_row);
          const auto x=product.decode(t.physical_charge,row/t.left_size)[axis];
          const C phase=phases[basis.charge_offset(x.charge)+x.index];
          for(S j=0;j<l.local_columns;++j){
            const N z=src.data[i+j*src.leading_dimension];const C value=phase*C{z.real,z.imag};
            if(!Finite(value))throw local::NumericalFailure("Zn local grouped ZZ produced nonfinite output");
            dst.data[i+j*dst.leading_dimension]={value.real(),value.imag()};
          }
        }
        out.statistics.diagonal_local_values+=l.local_elements;
      }
      out.statistics.diagonal_chains=1;out.statistics.diagonal_gates=1;
      out.statistics.diagonal_complex_multiplies=out.statistics.diagonal_local_values;
    });
    return out;
  }
  Phase(comm,[&]{
    const S d=basis.dimension();
    if(op==Op::horizontal){
      Require(Mul(d,d)<=o.max_pair_elements,"Zn grouped active pair exceeds physical scratch cap");
      m.physical_scratch_bytes=Mul(3*sizeof(C),Mul(d,d));
      if(basis.rows()<=symmetry::ZnHorizontalOrbitGate::kMaxRows)
        m.physical_scratch_bytes=std::max(m.physical_scratch_bytes,symmetry::ZnHorizontalOrbitGate::TableBytesBound(basis));
    }else{
      S matrix=0;
      if(op==Op::rx)for(S q=0;q<p.n;++q)matrix=Add(matrix,Mul(basis.charge_size(q),basis.charge_size(q)));
      const S panels=op==Op::rx?symmetry::ZnPhysicalFrameBatch::WorkspaceElements(d):0;
      m.physical_scratch_bytes=Add(Mul(local::CheckedAdd({matrix,Mul(8,d),panels}),sizeof(C)),Mul(max_order,sizeof(symmetry::ZnDenseMatrix)));
    }
    m.route_workspace_bound=NativeTensorRouteWorkspaceBytes(o.route_frame_elements,s.logical_size());
    const S packed_bytes=Mul(m.packed_shard_elements,sizeof(C));
    m.workspace_bound=local::CheckedAdd({m.mapping_metadata_bytes,packed_bytes,m.physical_scratch_bytes,m.route_workspace_bound});
    m.additional_peak_bytes=local::CheckedAdd({m.workspace_bound,m.output_metadata_bytes,m.output_storage_bytes});
    const auto headroom=s.ledger()->available_headroom();
    const S additional=m.additional_peak_bytes-m.mapping_metadata_bytes;
    if(m.workspace_bound-m.mapping_metadata_bytes>headroom.available_workspace_bytes||
       Add(m.output_metadata_bytes,m.output_storage_bytes)>headroom.available_resident_bytes||
       (headroom.available_total_bytes&&additional>*headroom.available_total_bytes))
      throw local::ResourceLimit("Zn grouped gate exceeds native memory ledger");
    scratch.emplace(s.ledger()->ReserveWorkspace(m.physical_scratch_bytes));
    shard.emplace(s.ledger()->ReserveWorkspace(packed_bytes));
    AllocateViews(s,p,o.output_tile,out);
    packed=std::make_unique<C[]>(m.packed_shard_elements);
    std::fill_n(packed.get(),m.packed_shard_elements,C{std::numeric_limits<double>::quiet_NaN(),0});
  });
  const S ranks=s.logical_size(),rank=s.logical_rank();
  native_runtime::Route(comm,s.ledger(),p.input[p.blocks],o.route_frame_elements,
    [&](S local){
      const S b=Find(p.input.data(),p.blocks,local);local-=p.input[b];
      const auto& layout=p.block[b].source;const auto& v=site.blocks[b].matrix;
      const S i=local%layout.local_rows,j=local/layout.local_rows;
      const auto z=v.data[i+v.leading_dimension*j];Require(std::isfinite(z.real)&&std::isfinite(z.imag),"Zn grouped gate nonfinite input");
      const S key=EncodeFrame(p,basis,product,site,b,Global(i,v.tile,s.grid()[0],layout.process_row),
          Global(j,v.tile,s.grid()[1],layout.process_column));
      return native_runtime::Entry{key,z};
    },[&](S key){
      const S i=Find(p.global.data(),p.groups,key);const auto& g=p.group[i];
      const S frame=(key-p.global[i])/g.length;
      return std::pair<S,S>{(g.first_frame+frame)%ranks,key};
    },[&](S key,N z){
      const S i=Find(p.global.data(),p.groups,key);const auto& g=p.group[i];
      const S offset=key-p.global[i],frame=offset/g.length;
      const S local=p.local[i]+frame/ranks*g.length+offset%g.length;
      Require((g.first_frame+frame)%ranks==rank&&local<p.local[i+1]&&std::isnan(packed[local].real()),"Zn grouped input frame duplicate or invalid owner");
      packed[local]={z.real,z.imag};
    },&out.statistics);
  Phase(comm,[&]{
    for(S i=0;i<m.packed_shard_elements;++i)Require(Finite(packed[i]),"Zn grouped input frame incomplete");
    Kernel(basis,p,op,angle,o,packed.get(),out);
    out.statistics.packed_gate_outputs=1;out.statistics.exchanged_gate_outputs=1;
    out.statistics.packed_gate_frames=p.local_frames;out.statistics.packed_local_values=m.packed_shard_elements;
  });
  native_runtime::Route(comm,s.ledger(),m.packed_shard_elements,o.route_frame_elements,
    [&](S local){
      const S i=Find(p.local.data(),p.groups,local);const auto& g=p.group[i];
      const S offset=local-p.local[i];
      const S frame=(rank+ranks-g.first_frame%ranks)%ranks+(offset/g.length)*ranks;
      const S key=MatrixIndex(p,basis,product,site,i,frame,offset%g.length);
      const C z=packed[local];Require(Finite(z),"Zn grouped gate result nonfinite");
      return native_runtime::Entry{key,{z.real(),z.imag()}};
    },[&](S key){
      const S b=Find(p.matrix.data(),p.blocks,key),offset=key-p.matrix[b],rows=p.block[b].shape[0];
      const S prow=(offset%rows)/o.output_tile%s.grid()[0],pcol=(offset/rows)/o.output_tile%s.grid()[1];
      return std::pair<S,S>{s.rank_order()[prow*s.grid()[1]+pcol],key};
    },[&](S key,N z){
      const S b=Find(p.matrix.data(),p.blocks,key),offset=key-p.matrix[b];auto& v=out.matrices[b];
      const S row=offset%v.shape[0],col=offset/v.shape[0];
      const S i=row/v.tile/s.grid()[0]*v.tile+row%v.tile,j=col/v.tile/s.grid()[1]*v.tile+col%v.tile;
      const auto& target=p.block[b].target;
      Require(row/v.tile%s.grid()[0]==target.process_row&&col/v.tile%s.grid()[1]==target.process_column&&
        i<target.local_rows&&j<target.local_columns,"Zn grouped output routed to incorrect owner");
      N& value=v.data[i+j*v.leading_dimension];Require(std::isnan(value.real),"Zn grouped output written twice");value=z;
    },&out.statistics);
  Phase(comm,[&]{
    for(S b=0;b<p.blocks;++b){
      const auto& l=p.block[b].target;const auto& v=out.matrices[b];
      for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i){
        const auto z=v.data[i+v.leading_dimension*j];
        Require(std::isfinite(z.real)&&std::isfinite(z.imag),"Zn grouped output incomplete");
      }
    }
  });
  return out;
}
} // namespace

NativeZnTensor InitializeScalapackZnGroupedSite(const ScalapackNativeGemm& s,const Basis& basis,
    const Product& product,double theta,S tile){
  const auto comm=s.borrowed_communicator();
  const std::array<std::uint64_t,4> args{basis.rows(),product.width(),Bits(theta),tile};
  Agree(comm,args.size(),[&](S i){return args[i];});
  std::optional<local::MemoryReservation> scratch;
  std::optional<symmetry::ZnTensorLayout> layout;symmetry::ZnVector initial;
  Phase(comm,[&]{
    scratch.emplace(s.ledger()->ReserveWorkspace(Add(Mul(1024,Mul(basis.rows()+1,basis.rows()+1)),Mul(8*sizeof(C),basis.dimension()))));
    CheckProduct(basis,product);Require(std::isfinite(theta),"Zn grouped initial angle nonfinite");
    std::vector<S> dims(basis.rows(),0);dims[0]=1;symmetry::ZnChargeSpace boundary(std::move(dims));
    layout.emplace(boundary,product.space(),boundary);initial=basis.uniform_ry(theta);
  });
  auto out=AllocateScalapackZnTensor(s,*layout,tile);
  Phase(comm,[&]{
    Require(out.blocks.size()==1,"Zn grouped product state must have one nonempty block");
    auto& v=out.blocks[0].matrix;const auto l=s.LocalLayout(v.shape,v.tile);
    if(!l.local_columns)return;
    for(S i=0;i<l.local_rows;++i){
      const S row=Global(i,v.tile,s.grid()[0],l.process_row);
      const auto x=product.decode(0,row);C value=1;
      for(S j=0;j<product.width();++j)value*=initial[basis.charge_offset(x[j].charge)+x[j].index];
      v.data[i]={value.real(),value.imag()};
    }
  });
  return out;
}
std::vector<std::vector<double>> ZnGroupedTotalZWeights(const Basis& basis,const Product& product){
  CheckProduct(basis,product);
  const auto one=symmetry::ZnColumnTotalZWeights(basis);std::vector<std::vector<double>> result(basis.rows());
  for(S q=0;q<basis.rows();++q){
    result[q].resize(product.space().multiplicity(q));
    for(S p=0;p<result[q].size();++p){
      const auto x=product.decode(q,p);double m=0;
      for(S j=0;j<product.width();++j)m+=one[basis.charge_offset(x[j].charge)+x[j].index];
      result[q][p]=m;
    }
  }
  return result;
}
NativeZnGateMatrices ApplyScalapackZnGroupedRX(const ScalapackNativeGemm& s,const Basis& basis,
    const Product& product,const NativeZnTensor& site,S axis,double angle,NativeZnGateOptions options){
  return Apply(s,basis,product,site,Op::rx,axis,axis,angle,options);
}
NativeZnGateMatrices ApplyScalapackZnGroupedZZ(const ScalapackNativeGemm& s,const Basis& basis,
    const Product& product,const NativeZnTensor& site,S first,S second,double angle,NativeZnGateOptions options){
  return Apply(s,basis,product,site,first==second?Op::vertical:Op::horizontal,first,second,angle,options);
}
} // namespace sam::platform
