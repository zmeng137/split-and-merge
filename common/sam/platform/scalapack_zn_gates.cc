#include "platform/scalapack_zn_gates.h"
#include "platform/mpi_native_tensor_runtime.h"
#include "platform/mpi_uint64_sequence_agreement.h"
#include "local/local_errors.h"
#include "local/zn_physical_frame_blas.h"
#include "symmetry/zn_physical_frame_batch.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <optional>

namespace sam::platform {
namespace {
using S=std::size_t;using U=std::uint64_t;using N=ScalapackComplex128;
using C=symmetry::ZnComplex;
constexpr S kMaxOrder=symmetry::ZnColumnBasis::kMaxRows;
constexpr S kMaxBlocks=kMaxOrder*kMaxOrder;
constexpr S kInvalid=std::numeric_limits<S>::max();
void Require(bool ok,const char* why){if(!ok)throw local::LocalInputError(why);}
S Add(S a,S b){return local::CheckedAdd({a,b});}
S Mul(S a,S b){return local::CheckedMultiply({a,b});}
void Mpi(int e){if(e!=MPI_SUCCESS)throw local::InternalFault("Zn gates MPI failed");}
U Bits(double x){U b=0;static_assert(sizeof(b)==sizeof(x));std::memcpy(&b,&x,sizeof(b));return b;}
bool Finite(N z){return std::isfinite(z.real)&&std::isfinite(z.imag);}
bool Finite(C z){return std::isfinite(z.real())&&std::isfinite(z.imag());}
template<class F>void Phase(MPI_Comm comm,F action){
  int code=0,all=0;
  const auto report=[&](int c,const char* why)noexcept{
    code=c;int rank=-1;(void)MPI_Comm_rank(comm,&rank);
    std::fprintf(stderr,"[sam.zn_gates] member_rank=%d category=%d reason=%.400s\n",rank,c,why);std::fflush(stderr);
  };
  try{action();}
  catch(const std::bad_alloc& e){report(1,e.what());}
  catch(const local::ResourceLimit& e){report(1,e.what());}
  catch(const std::invalid_argument& e){report(2,e.what());}
  catch(const local::NumericalFailure& e){report(3,e.what());}
  catch(const std::exception& e){report(4,e.what());}
  catch(...){report(4,"unknown exception");}
  Mpi(MPI_Allreduce(&code,&all,1,MPI_INT,MPI_MAX,comm));
  if(all==1)throw local::ResourceLimit("Zn gate allocation rejected on a member");
  if(all==2)throw local::LocalInputError("Zn gate input rejected on a member");
  if(all==3)throw local::NumericalFailure("Zn gate numerical validation failed on a member");
  if(all)throw local::InternalFault("Zn gate preparation failed on a member");
}
template<class F>void Agree(MPI_Comm c,S n,F value){
  bool same=false;Mpi(detail::AllreduceUint64SequenceAgreement(c,n,value,&same));
  Require(same,"Zn gate metadata or parameters differ across members");
}
void AgreeView(MPI_Comm c,const NativeGemmMatrixView& v){
  const std::array<U,7> a{v.global_shape[0],v.global_shape[1],v.origin[0],v.origin[1],v.shape[0],v.shape[1],v.tile};
  Agree(c,a.size(),[&](S i){return a[i];});
}
void AgreeSpace(MPI_Comm c,const symmetry::ZnChargeSpace& a){
  Agree(c,a.order(),[&](S q){return static_cast<U>(a.multiplicity(q));});
}
void Options(const NativeZnGateOptions& o,S members){
  Require(o.output_tile&&o.output_tile<=INT_MAX&&o.route_frame_elements&&members,
          "Zn gate output tile/frame/member count invalid");
  Require(Mul(Mul(o.route_frame_elements,members),sizeof(native_runtime::Entry))<=INT_MAX,
          "Zn gate worst concentrated route exceeds MPI LP64 count");
  Require(std::isfinite(o.charge_leakage_tolerance)&&o.charge_leakage_tolerance>=0,
          "Zn gate charge leakage tolerance invalid");
}
void Validate(const ScalapackNativeGemm& s,const NativeGemmMatrixView& v,std::array<S,2> shape){
  if(!shape[0]||!shape[1]){
    Require(v.shape==std::array<S,2>{0,0}&&v.global_shape==v.shape&&v.origin==v.shape&&
      !v.data&&!v.storage_elements&&!v.leading_dimension&&!v.tile&&!v.lifetime&&!v.lease&&!v.grid_identity,
      "Zn empty sector requires a default native view");return;
  }
  Require(v.shape==shape&&v.global_shape==shape&&v.origin==std::array<S,2>{0,0},"Zn native gate matrix shape/origin differs");
  Require(v.tile&&v.tile<=INT_MAX&&v.grid_identity==s.grid_identity(),"Zn native gate matrix grid/tile differs");
  Require(v.lifetime&&v.lease&&v.lease->BelongsTo(s.ledger()),"Zn gate matrix lifetime/lease missing");
  Require(Mul(v.storage_elements,sizeof(N))<=v.lease->bytes(),"Zn gate matrix exceeds its ledger charge");
  Require(shape[0]<=INT_MAX&&shape[1]<=INT_MAX,"Zn gate shape exceeds LP64");
  const auto l=s.LocalLayout(shape,v.tile);
  Require(v.leading_dimension>=l.leading_dimension&&v.leading_dimension<=INT_MAX,"Zn gate matrix LLD invalid");
  const S count=l.local_elements?Mul(v.leading_dimension,l.local_columns):0;
  Require(v.storage_elements>=count&&(!v.storage_elements||v.data),"Zn gate native payload missing");
  Require(!v.data||reinterpret_cast<std::uintptr_t>(v.data)%alignof(N)==0,"Zn gate native payload misaligned");
}
struct Storage {
  std::shared_ptr<const local::MemoryReservation> lease;
  std::unique_ptr<N[]> values;
};
NativeGemmMatrixView Allocate(const ScalapackNativeGemm& s,std::array<S,2> shape,S tile){
  if(!shape[0]||!shape[1])return {};
  const auto l=s.LocalLayout(shape,tile);const S count=std::max<S>(1,l.storage_elements);
  auto lease=std::make_shared<local::MemoryReservation>(s.ledger()->ReserveResident(Mul(count,sizeof(N))));
  auto storage=std::make_shared<Storage>();storage->lease=lease;storage->values=std::make_unique<N[]>(count);
  const double nan=std::numeric_limits<double>::quiet_NaN();
  for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i)storage->values[i+l.leading_dimension*j]={nan,nan};
  return {storage->values.get(),count,l.leading_dimension,shape,{0,0},shape,tile,storage,lease,s.grid_identity()};
}
S Find(const S* prefix,S count,S index){
  const auto at=std::upper_bound(prefix,prefix+count+1,index);
  Require(at!=prefix&&at!=prefix+count+1,"Zn gate packed coordinate outside plan");
  return static_cast<S>(at-prefix-1);
}
S FirstOwned(S first,S members,S owner){return (owner+members-first%members)%members;}
S OwnedCount(S first,S count,S members,S owner){
  const S begin=FirstOwned(first,members,owner);return begin<count?1+(count-1-begin)/members:0;
}
struct FrameGroup {
  S ql=0,qr=0,k=0,left=0,right=0,physical=0,frames=0,first=0;
};
// Bounded metadata; no virtual-bond-sized coordinate list is constructed.
struct Geometry {
  S order=0,groups=0,matrices=0,total_frames=0,local_frames=0;
  std::array<FrameGroup,kMaxBlocks> group{};
  std::array<S,kMaxBlocks> lookup{},pair_base{};
  std::array<S,kMaxOrder> pair_size{};
  std::array<S,kMaxBlocks+1> global{},source_prefix{},matrix_prefix{};
  std::array<std::array<S,2>,kMaxBlocks> shape{};
  std::array<ScalapackLocalMatrixLayout,kMaxBlocks> source_local{},target_local{};
  void Append(FrameGroup g){
    Require(groups<kMaxBlocks,"Zn gate frame group count exceeds supported order");
    g.first=total_frames;g.frames=Mul(g.left,g.right);
    group[groups]=g;total_frames=Add(total_frames,g.frames);
    global[groups+1]=Add(global[groups],Mul(g.frames,g.physical));++groups;
  }
  S PackedCount(S members,S owner)const{
    S out=0;for(S g=0;g<groups;++g)out=Add(out,Mul(OwnedCount(group[g].first,group[g].frames,members,owner),group[g].physical));return out;
  }
};
Geometry ColumnGeometry(const symmetry::ZnColumnBasis& basis,const symmetry::ZnTensorLayout& l){
  Geometry g;g.order=l.order();g.lookup.fill(kInvalid);
  Require(g.order==basis.rows()&&g.order<=kMaxOrder&&l.blocks().size()<=kMaxBlocks,"Zn column basis/order invalid");
  Require(l.physical()==symmetry::ZnChargeSpace::Physical(basis),"Zn column physical charge basis differs");
  Require(l.left().dimension()&&l.right().dimension(),"Zn column has an empty external bond");
  g.matrices=l.blocks().size();
  for(S b=0;b<g.matrices;++b){const auto& t=l.blocks()[b];
    g.shape[b]={Mul(t.left_size,t.physical_size),t.right_size};
    g.Append({t.left_charge,t.right_charge,t.physical_charge,t.left_size,t.right_size,t.physical_size,0,0});
  }
  Require(g.global[g.groups]==l.elements(),"Zn column frame element count differs");return g;
}
Geometry PairGeometry(const symmetry::ZnTwoColumnLayout& l){
  Geometry g;g.order=l.order();g.lookup.fill(kInvalid);
  Require(g.order&&g.order<=kMaxOrder,"Zn pair order invalid");
  Require(l.left().dimension()&&l.right().dimension(),"Zn pair has an empty external bond");
  g.matrices=g.order;
  for(S q=0;q<g.order;++q){const auto& a=l.sector(q);g.shape[q]={a.rows,a.columns};}
  for(S k=0;k<g.order;++k){S count=0;
    for(S k2=0;k2<g.order;++k2){g.pair_base[k*g.order+k2]=count;
      count=Add(count,Mul(l.first_physical().multiplicity((k+g.order-k2)%g.order),l.second_physical().multiplicity(k2)));
    }g.pair_size[k]=count;
  }
  for(S ql=0;ql<g.order;++ql)for(S qr=0;qr<g.order;++qr){
    const S k=(qr+g.order-ql)%g.order,dl=l.left().multiplicity(ql),dr=l.right().multiplicity(qr);
    if(!dl||!dr||!g.pair_size[k])continue;
    g.lookup[ql*g.order+qr]=g.groups;g.Append({ql,qr,k,dl,dr,g.pair_size[k],0,0});
  }
  Require(g.global[g.groups]==l.elements(),"Zn pair frame element count differs");return g;
}
void PrepareShapes(const ScalapackNativeGemm& s,Geometry& g,
    const std::vector<NativeGemmMatrixView>& views,S tile,NativeZnGateMemory& m){
  Require(views.size()==g.matrices,"Zn gate matrix count differs from layout");
  for(S i=0;i<g.matrices;++i){
    Validate(s,views[i],g.shape[i]);m.input_storage_bytes=Add(m.input_storage_bytes,Mul(views[i].storage_elements,sizeof(N)));
    g.matrix_prefix[i+1]=Add(g.matrix_prefix[i],Mul(g.shape[i][0],g.shape[i][1]));
    S local=0;
    if(g.shape[i][0]&&g.shape[i][1]){
      g.source_local[i]=s.LocalLayout(g.shape[i],views[i].tile);local=g.source_local[i].local_elements;
      g.target_local[i]=s.LocalLayout(g.shape[i],tile);
      m.output_storage_bytes=Add(m.output_storage_bytes,Mul(std::max<S>(1,g.target_local[i].storage_elements),sizeof(N)));
    }
    g.source_prefix[i+1]=Add(g.source_prefix[i],local);
  }
}
NativeZnGateMemory Memory(const ScalapackNativeGemm& s,const Geometry& g,
    const symmetry::ZnColumnBasis* basis,const NativeZnGateOptions& o,bool pair,bool packed){
  NativeZnGateMemory m;const S members=s.logical_size(),rank=s.logical_rank();
  Options(o,members);
  m.output_metadata_bytes=Mul(g.matrices,sizeof(NativeGemmMatrixView));
  m.mapping_metadata_bytes=Add(sizeof(Geometry),Mul(Mul(members,g.groups+1),sizeof(S)));
  m.route_workspace_bound=NativeTensorRouteWorkspaceBytes(o.route_frame_elements,members);
  if(packed){
    m.packed_shard_elements=g.PackedCount(members,rank);
    for(S i=0;i<g.groups;++i)m.local_physical_frames=Add(m.local_physical_frames,OwnedCount(g.group[i].first,g.group[i].frames,members,rank));
    Require(basis,"Zn gate physical basis missing");const S d=basis->dimension();
    if(pair){
      Require(d<=o.max_pair_elements/d,"Zn horizontal pair exceeds physical scratch allowance");
      m.physical_scratch_bytes=Mul(Mul(3,Mul(d,d)),sizeof(C));
    }else{
      S matrix=0;for(S q=0;q<basis->rows();++q)matrix=Add(matrix,Mul(basis->charge_size(q),basis->charge_size(q)));
      // Retained small charge matrices plus bounded RX construction vectors
      // and one maximum-size input/output frame. Includes vector descriptors.
      // RX panels are bounded independently of virtual bonds/frame counts.
      const S panels=symmetry::ZnPhysicalFrameBatch::WorkspaceElements(d);
      m.physical_scratch_bytes=Add(Mul(local::CheckedAdd({matrix,Mul(8,d),panels}),sizeof(C)),Mul(basis->rows(),sizeof(symmetry::ZnDenseMatrix)));
    }
  }
  m.workspace_bound=local::CheckedAdd({Mul(m.packed_shard_elements,sizeof(N)),m.physical_scratch_bytes,m.mapping_metadata_bytes,m.route_workspace_bound});
  return m;
}
void FinishMemory(NativeZnGateMemory& m){
  m.additional_peak_bytes=local::CheckedAdd({m.output_storage_bytes,m.output_metadata_bytes,m.workspace_bound});
}
void Admit(const ScalapackNativeGemm& s,const NativeZnGateMemory& m){
  const auto h=s.ledger()->available_headroom();const S resident=Add(m.output_storage_bytes,m.output_metadata_bytes);
  if(resident>h.available_resident_bytes||m.workspace_bound>h.available_workspace_bytes||
      (h.available_total_bytes&&m.additional_peak_bytes>*h.available_total_bytes))
    throw local::ResourceLimit("Zn gate complete local lifetime bound exceeds available ledger headroom");
}
void AllocateOutput(const ScalapackNativeGemm& s,const Geometry& g,const NativeZnGateOptions& o,
                    NativeZnGateMatrices& result){
  result.metadata_lease=std::make_shared<local::MemoryReservation>(s.ledger()->ReserveResident(result.memory.output_metadata_bytes));
  result.matrices.resize(g.matrices);Require(result.matrices.capacity()==g.matrices,"Zn gate output descriptor capacity exceeds admission");
  for(S i=0;i<g.matrices;++i)result.matrices[i]=Allocate(s,g.shape[i],o.output_tile);
}
std::pair<S,S> GlobalCoordinate(const ScalapackNativeGemm& s,const NativeGemmMatrixView& v,
    const ScalapackLocalMatrixLayout& loc,S compact){
  const S i=compact%loc.local_rows,j=compact/loc.local_rows,t=v.tile;
  return {(i/t*s.grid()[0]+loc.process_row)*t+i%t,(j/t*s.grid()[1]+loc.process_column)*t+j%t};
}
N Read(const NativeGemmMatrixView& v,const ScalapackLocalMatrixLayout& l,S compact){
  const N z=v.data[compact%l.local_rows+v.leading_dimension*(compact/l.local_rows)];
  if(!Finite(z))throw local::NumericalFailure("Zn gate source contains nonfinite values");
  return z;
}
S Owner(const ScalapackNativeGemm& s,S row,S col,S tile){
  return s.rank_order()[(row/tile%s.grid()[0])*s.grid()[1]+col/tile%s.grid()[1]];
}
void WriteMatrix(const ScalapackNativeGemm& s,const Geometry& g,NativeZnGateMatrices& result,S encoded,N z){
  const S q=Find(g.matrix_prefix.data(),g.matrices,encoded),at=encoded-g.matrix_prefix[q];
  auto& v=result.matrices[q];const S row=at%v.shape[0],col=at/v.shape[0],t=v.tile;
  Require(Owner(s,row,col,t)==s.logical_rank(),"Zn gate output routed to wrong native owner");
  const S i=row/(t*s.grid()[0])*t+row%t,j=col/(t*s.grid()[1])*t+col%t;
  const S offset=Add(i,Mul(v.leading_dimension,j));Require(offset<v.storage_elements,"Zn gate native output offset outside storage");
  Require(std::isnan(v.data[offset].real),"Zn gate route duplicated a destination value");
  if(!Finite(z))throw local::NumericalFailure("Zn gate result contains nonfinite values");
  v.data[offset]=z;
}
void CompleteOutput(const ScalapackNativeGemm& s,const Geometry& g,const NativeZnGateMatrices& result){
  for(S q=0;q<g.matrices;++q){const auto& l=g.target_local[q];const auto& v=result.matrices[q];
    for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i)
      if(!Finite(v.data[i+v.leading_dimension*j]))throw local::NumericalFailure("Zn gate output incomplete or nonfinite");
  }
  (void)s;
}
void AgreementStart(const ScalapackNativeGemm& s,S operation,S order,S count,S basis_rows,
                    double angle,const NativeZnGateOptions& o){
  const std::array<U,10> first{operation,order,count,basis_rows,Bits(angle),o.output_tile,
    o.route_frame_elements,o.max_pair_elements,Bits(o.charge_leakage_tolerance),0};
  Agree(s.borrowed_communicator(),first.size(),[&](S i){return first[i];});
}
void Agreement(const ScalapackNativeGemm& s,const symmetry::ZnTensorLayout& l,
               const std::vector<NativeGemmMatrixView>& views){
  const auto c=s.borrowed_communicator();AgreeSpace(c,l.left());AgreeSpace(c,l.physical());AgreeSpace(c,l.right());
  for(const auto& v:views)AgreeView(c,v);
}
void Agreement(const ScalapackNativeGemm& s,const symmetry::ZnTwoColumnLayout& l,
               const std::vector<NativeGemmMatrixView>& views){
  const auto c=s.borrowed_communicator();AgreeSpace(c,l.left());AgreeSpace(c,l.first_physical());
  AgreeSpace(c,l.second_physical());AgreeSpace(c,l.right());for(const auto& v:views)AgreeView(c,v);
}
struct Packed {
  // Workspace claims precede and outlive all their backed allocations.
  std::optional<local::MemoryReservation> metadata,shard,scratch;
  std::vector<S> prefix;
  std::unique_ptr<N[]> values;
};
void AllocatePacked(const ScalapackNativeGemm& s,const Geometry& g,const NativeZnGateMemory& m,Packed& p){
  p.metadata.emplace(s.ledger()->ReserveWorkspace(m.mapping_metadata_bytes));
  p.shard.emplace(s.ledger()->ReserveWorkspace(Mul(m.packed_shard_elements,sizeof(N))));
  p.scratch.emplace(s.ledger()->ReserveWorkspace(m.physical_scratch_bytes));
  const S stride=g.groups+1,n=Mul(s.logical_size(),stride);p.prefix.resize(n);
  Require(p.prefix.capacity()==n,"Zn gate packed prefix capacity exceeds admission");
  for(S rank=0;rank<s.logical_size();++rank)for(S b=0;b<g.groups;++b)
    p.prefix[rank*stride+b+1]=Add(p.prefix[rank*stride+b],Mul(OwnedCount(g.group[b].first,g.group[b].frames,s.logical_size(),rank),g.group[b].physical));
  if(m.packed_shard_elements){p.values=std::make_unique<N[]>(m.packed_shard_elements);
    const double nan=std::numeric_limits<double>::quiet_NaN();
    std::fill_n(p.values.get(),m.packed_shard_elements,N{nan,nan});
  }
}
std::pair<S,S> PackedDestination(const ScalapackNativeGemm& s,const Geometry& g,const Packed& p,S encoded){
  const S b=Find(g.global.data(),g.groups,encoded),at=encoded-g.global[b];const auto& f=g.group[b];
  const S frame=at/f.physical,physical=at%f.physical,owner=(f.first+frame)%s.logical_size();
  const S local_frame=(frame-FirstOwned(f.first,s.logical_size(),owner))/s.logical_size();
  return {owner,Add(p.prefix[owner*(g.groups+1)+b],Add(Mul(local_frame,f.physical),physical))};
}
native_runtime::Entry ReadPacked(const ScalapackNativeGemm& s,const Geometry& g,const Packed& p,S at){
  const S* prefix=p.prefix.data()+s.logical_rank()*(g.groups+1);
  const S b=Find(prefix,g.groups,at),offset=at-prefix[b];const auto& f=g.group[b];
  const S frame=Add(FirstOwned(f.first,s.logical_size(),s.logical_rank()),Mul(offset/f.physical,s.logical_size()));
  const S encoded=Add(g.global[b],Add(Mul(frame,f.physical),offset%f.physical));
  if(!Finite(p.values[at]))throw local::NumericalFailure("Zn packed gate result nonfinite");
  return {encoded,p.values[at]};
}
void WritePacked(Packed& p,S count,S at,N z){
  Require(at<count,"Zn gate packed destination outside local shard");
  Require(std::isnan(p.values[at].real),"Zn gate packed destination duplicated");
  if(!Finite(z))throw local::NumericalFailure("Zn gate packed input nonfinite");
  p.values[at]=z;
}
S PairPhysicalIndex(const Geometry& g,const symmetry::ZnTwoColumnLayout& l,
                    const symmetry::ZnTwoColumnCoordinates& c){
  const S k=(c.first_charge+c.second_charge)%g.order;
  return Add(g.pair_base[k*g.order+c.second_charge],Add(Mul(c.second_index,l.first_physical().multiplicity(c.first_charge)),c.first_index));
}
symmetry::ZnTwoColumnCoordinates PairCoordinates(const Geometry& g,
    const symmetry::ZnTwoColumnLayout& l,S b,S frame,S physical){
  const auto& f=g.group[b];S k2=0;
  for(;k2<g.order;++k2){const S k1=(f.k+g.order-k2)%g.order;
    const S count=Mul(l.first_physical().multiplicity(k1),l.second_physical().multiplicity(k2));
    if(physical>=g.pair_base[f.k*g.order+k2]&&physical-g.pair_base[f.k*g.order+k2]<count)break;
  }
  Require(k2<g.order,"Zn pair physical frame coordinate invalid");const S k1=(f.k+g.order-k2)%g.order;
  const S at=physical-g.pair_base[f.k*g.order+k2],d=l.first_physical().multiplicity(k1);
  return {f.ql,frame%f.left,k1,at%d,k2,at/d,f.qr,frame/f.left};
}
} // namespace

NativeZnGateMemory PlanScalapackZnColumnGate(const ScalapackNativeGemm& s,
    const symmetry::ZnColumnBasis& b,const symmetry::ZnTensorLayout& l,
    const std::vector<NativeGemmMatrixView>& v,NativeZnGateOptions o){
  auto g=ColumnGeometry(b,l);auto m=Memory(s,g,&b,o,false,true);PrepareShapes(s,g,v,o.output_tile,m);FinishMemory(m);return m;
}
NativeZnGateMemory PlanScalapackZnHorizontalGate(const ScalapackNativeGemm& s,
    const symmetry::ZnColumnBasis& b,const symmetry::ZnTwoColumnLayout& l,
    const std::vector<NativeGemmMatrixView>& v,NativeZnGateOptions o){
  Require(l.first_physical()==symmetry::ZnChargeSpace::Physical(b)&&l.second_physical()==l.first_physical(),"Zn horizontal physical basis differs");
  auto g=PairGeometry(l);auto m=Memory(s,g,&b,o,true,true);PrepareShapes(s,g,v,o.output_tile,m);FinishMemory(m);return m;
}

namespace {
NativeZnGateMatrices ColumnGate(const ScalapackNativeGemm& s,const symmetry::ZnColumnBasis& basis,
    const symmetry::ZnTensorLayout& layout,const std::vector<NativeGemmMatrixView>& input,
    double angle,NativeZnGateOptions o,bool rx){
  const auto comm=s.borrowed_communicator();AgreementStart(s,rx?0:1,layout.order(),input.size(),basis.rows(),angle,o);
  Geometry g;NativeZnGateMatrices out;
  Phase(comm,[&]{Require(std::isfinite(angle),"Zn column angle is nonfinite");g=ColumnGeometry(basis,layout);
    out.memory=Memory(s,g,&basis,o,false,true);PrepareShapes(s,g,input,o.output_tile,out.memory);FinishMemory(out.memory);});
  Agreement(s,layout,input);
  Packed packed;
  Phase(comm,[&]{Admit(s,out.memory);AllocateOutput(s,g,o,out);AllocatePacked(s,g,out.memory,packed);});
  native_runtime::Route(comm,s.ledger(),g.source_prefix[g.matrices],o.route_frame_elements,
    [&](S at){const S b=Find(g.source_prefix.data(),g.matrices,at),local=at-g.source_prefix[b];
      const auto c=GlobalCoordinate(s,input[b],g.source_local[b],local);const auto& f=g.group[b];
      const S l=c.first%f.left,p=c.first/f.left,frame=Add(l,Mul(f.left,c.second));
      return native_runtime::Entry{Add(g.global[b],Add(Mul(frame,f.physical),p)),Read(input[b],g.source_local[b],local)};
    },[&](S at){return PackedDestination(s,g,packed,at);},
    [&](S at,N z){WritePacked(packed,out.memory.packed_shard_elements,at,z);},&out.statistics);
  Phase(comm,[&]{
    const native_runtime::Measure measured(&out.physical_kernel_seconds);
    const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeGate,false);
    std::array<symmetry::ZnDenseMatrix,kMaxOrder> gates;
    for(S q=0;q<basis.rows();++q){gates[q]=rx?symmetry::ZnColumnRXMatrix(basis,q,angle):symmetry::ZnColumnZZMatrix(basis,q,angle);
      Require(gates[q].values.capacity()==gates[q].values.size(),"Zn physical gate allocation exceeds admitted matrix");
    }
    symmetry::ZnVector values;
    std::optional<symmetry::ZnPhysicalFrameBatch> batch;
    if(rx)batch.emplace(basis.dimension());
    else values.resize(basis.dimension());
    Require(rx||values.capacity()==basis.dimension(),"Zn column frame allocation exceeds admission");
    const S* prefix=packed.prefix.data()+s.logical_rank()*(g.groups+1);
    for(S b=0;b<g.groups;++b){const auto& f=g.group[b];const auto& gate=gates[f.k];
      if(rx){
        const S count=(prefix[b+1]-prefix[b])/f.physical;
        if(count)out.rx_batch_calls+=batch->Apply(gate,count,packed.values.get()+prefix[b],
          [](N z){return C{z.real,z.imag};},[](C z){return N{z.real(),z.imag()};},local::ZnPhysicalFrameBlas{});
        out.rx_batched_frames+=count;
        continue;
      }
      for(S start=prefix[b];start<prefix[b+1];start+=f.physical){
        for(S p=0;p<f.physical;++p){const auto z=packed.values[start+p];
          if(!Finite(z))throw local::NumericalFailure("Zn column input frame incomplete");
          values[p]={z.real,z.imag};
        }
        for(S p=0;p<f.physical;++p){C sum=0;
          for(S j=0;j<f.physical;++j)sum+=gate(p,j)*values[j];
          if(!Finite(sum))throw local::NumericalFailure("Zn column gate result nonfinite");
          packed.values[start+p]={sum.real(),sum.imag()};
        }
      }
    }
    out.statistics.packed_gate_outputs=1;out.statistics.exchanged_gate_outputs=1;
    out.statistics.packed_gate_frames=out.memory.local_physical_frames;
    out.statistics.packed_local_values=out.memory.packed_shard_elements;
  });
  native_runtime::Route(comm,s.ledger(),out.memory.packed_shard_elements,o.route_frame_elements,
    [&](S at){return ReadPacked(s,g,packed,at);},
    [&](S encoded){const S b=Find(g.global.data(),g.groups,encoded),at=encoded-g.global[b];const auto& f=g.group[b];
      const S frame=at/f.physical,row=frame%f.left+f.left*(at%f.physical),col=frame/f.left;
      return std::pair<S,S>{Owner(s,row,col,o.output_tile),g.matrix_prefix[b]+row+g.shape[b][0]*col};
    },[&](S at,N z){WriteMatrix(s,g,out,at,z);},&out.statistics);
  Phase(comm,[&]{CompleteOutput(s,g,out);});return out;
}
} // namespace
NativeZnGateMatrices ApplyScalapackZnColumnRX(const ScalapackNativeGemm& s,
    const symmetry::ZnColumnBasis& b,const symmetry::ZnTensorLayout& l,
    const std::vector<NativeGemmMatrixView>& v,double angle,NativeZnGateOptions o){return ColumnGate(s,b,l,v,angle,o,true);}
NativeZnGateMatrices ApplyScalapackZnColumnZZ(const ScalapackNativeGemm& s,
    const symmetry::ZnColumnBasis& b,const symmetry::ZnTensorLayout& l,
    const std::vector<NativeGemmMatrixView>& v,double angle,NativeZnGateOptions o){return ColumnGate(s,b,l,v,angle,o,false);}

namespace {
bool ApplyPackedOrbitFrames(const symmetry::ZnColumnBasis& basis,double angle,double tolerance,
                            const Geometry& g,Packed& packed,S rank,const NativeZnGateMemory& memory) {
  if(!memory.local_physical_frames)return true;
  // Preserve the old measured floating-point leakage decision for extremely
  // strict tolerances. The direct kernel uses exact phase invariance instead.
  if(basis.rows()>symmetry::ZnHorizontalOrbitGate::kMaxRows ||
     tolerance<64*basis.rows()*std::numeric_limits<double>::epsilon())return false;
  const S largest=*std::max_element(g.pair_size.begin(),g.pair_size.begin()+g.order);
  const S bytes=Add(symmetry::ZnHorizontalOrbitGate::TableBytesBound(basis),Mul(largest,sizeof(C)));
  if(bytes>memory.physical_scratch_bytes)return false;
  const symmetry::ZnHorizontalOrbitGate gate(basis,angle);
  if(!gate.invariant_phases())return false;
  symmetry::ZnVector frame(largest);
  Require(frame.capacity()==largest,"Zn orbit frame exceeds scratch admission");
  const S* prefix=packed.prefix.data()+rank*(g.groups+1);
  for(S i=0;i<g.groups;++i) {
    const auto& group=g.group[i];
    Require(gate.frame_size(group.k)==group.physical,"Zn packed orbit gate frame layout mismatch");
    for(S start=prefix[i];start<prefix[i+1];start+=group.physical) {
      long double norm=0;
      for(S p=0;p<group.physical;++p) {
        const auto z=packed.values[start+p];
        if(!Finite(z))throw local::NumericalFailure("Zn horizontal input frame incomplete");
        frame[p]={z.real,z.imag};
        norm+=static_cast<long double>(z.real)*z.real+static_cast<long double>(z.imag)*z.imag;
      }
      if(!std::isfinite(norm))throw local::NumericalFailure("Zn horizontal input frame norm nonfinite");
      gate.Apply(group.k,frame.data(),group.physical);
      for(S p=0;p<group.physical;++p) {
        const auto z=frame[p];
        if(!Finite(z))throw local::NumericalFailure("Zn horizontal result nonfinite");
        packed.values[start+p]={z.real(),z.imag()};
      }
    }
  }
  // All physical phases were checked on every translated computational pair.
  // Thus the off-total-charge component of the full gate is exactly zero for
  // every packed input, without projecting away untested output amplitudes.
  return true;
}
} // namespace

NativeZnGateMatrices ApplyScalapackZnHorizontalZZ(const ScalapackNativeGemm& s,
    const symmetry::ZnColumnBasis& basis,const symmetry::ZnTwoColumnLayout& layout,
    const std::vector<NativeGemmMatrixView>& input,double angle,NativeZnGateOptions o){
  const auto comm=s.borrowed_communicator();AgreementStart(s,2,layout.order(),input.size(),basis.rows(),angle,o);
  Geometry g;NativeZnGateMatrices out;
  Phase(comm,[&]{Require(std::isfinite(angle),"Zn horizontal angle is nonfinite");
    Require(layout.first_physical()==symmetry::ZnChargeSpace::Physical(basis)&&layout.second_physical()==layout.first_physical(),"Zn horizontal physical charge basis differs");
    g=PairGeometry(layout);out.memory=Memory(s,g,&basis,o,true,true);PrepareShapes(s,g,input,o.output_tile,out.memory);FinishMemory(out.memory);});
  Agreement(s,layout,input);Packed packed;
  Phase(comm,[&]{Admit(s,out.memory);AllocateOutput(s,g,o,out);AllocatePacked(s,g,out.memory,packed);});
  native_runtime::Route(comm,s.ledger(),g.source_prefix[g.matrices],o.route_frame_elements,
    [&](S at){const S q=Find(g.source_prefix.data(),g.matrices,at),local=at-g.source_prefix[q];
      const auto rc=GlobalCoordinate(s,input[q],g.source_local[q],local);
      const auto c=layout.expand(q,rc.first,rc.second);
      const S b=g.lookup[c.left_charge*g.order+c.right_charge];Require(b!=kInvalid,"Zn horizontal source frame missing");const auto& f=g.group[b];
      const S frame=Add(c.left_index,Mul(f.left,c.right_index));
      return native_runtime::Entry{Add(g.global[b],Add(Mul(frame,f.physical),PairPhysicalIndex(g,layout,c))),Read(input[q],g.source_local[q],local)};
    },[&](S at){return PackedDestination(s,g,packed,at);},
    [&](S at,N z){WritePacked(packed,out.memory.packed_shard_elements,at,z);},&out.statistics);
  Phase(comm,[&]{
    const native_runtime::Measure measured(&out.physical_kernel_seconds);
    const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeGate,false);
    out.statistics.packed_gate_outputs=1;out.statistics.exchanged_gate_outputs=1;
    out.statistics.packed_gate_frames=out.memory.local_physical_frames;
    out.statistics.packed_local_values=out.memory.packed_shard_elements;
    if(ApplyPackedOrbitFrames(basis,angle,o.charge_leakage_tolerance,g,packed,s.logical_rank(),out.memory)){
      out.horizontal_orbit_frames=out.memory.local_physical_frames;
      out.horizontal_phase_certificates=out.horizontal_orbit_frames?1:0;
      return;
    }
    out.horizontal_full_transform_frames=out.memory.local_physical_frames;
    const S d=basis.dimension(),pair=Mul(d,d);symmetry::ZnVector full(pair);symmetry::ZnPairWorkspace work(basis,o.max_pair_elements);
    Require(full.capacity()==pair&&work.first.capacity()==pair&&work.second.capacity()==pair,"Zn pair scratch capacity exceeds admission");
    const symmetry::ZnHorizontalZZKernel horizontal(basis,angle,work);
    const S* prefix=packed.prefix.data()+s.logical_rank()*(g.groups+1);
    for(S b=0;b<g.groups;++b){const auto& f=g.group[b];
      for(S start=prefix[b];start<prefix[b+1];start+=f.physical){
        std::fill(full.begin(),full.end(),C{});long double norm=0;
        for(S p=0;p<f.physical;++p){const auto c=PairCoordinates(g,layout,b,0,p);const N z=packed.values[start+p];
          if(!Finite(z))throw local::NumericalFailure("Zn horizontal input frame incomplete");
          full[basis.charge_offset(c.first_charge)+c.first_index+d*(basis.charge_offset(c.second_charge)+c.second_index)]={z.real,z.imag};
          norm+=static_cast<long double>(z.real)*z.real+static_cast<long double>(z.imag)*z.imag;
        }
        horizontal.Apply(full);long double leak=0;
        for(S p2=0;p2<d;++p2)for(S p1=0;p1<d;++p1){const C z=full[p1+d*p2];
          if(!Finite(z))throw local::NumericalFailure("Zn horizontal result nonfinite");
          if((basis.entries()[p1].charge+basis.entries()[p2].charge)%g.order!=f.k)
            leak+=static_cast<long double>(z.real())*z.real()+static_cast<long double>(z.imag())*z.imag();
        }
        if(!std::isfinite(norm)||!std::isfinite(leak)||leak>static_cast<long double>(o.charge_leakage_tolerance)*o.charge_leakage_tolerance*norm)
          throw local::NumericalFailure("Zn complete horizontal group violates conserved physical charge");
        if(norm>0)out.maximum_charge_leakage=std::max(out.maximum_charge_leakage,static_cast<double>(std::sqrt(leak/norm)));
        for(S p=0;p<f.physical;++p){const auto c=PairCoordinates(g,layout,b,0,p);
          const C z=full[basis.charge_offset(c.first_charge)+c.first_index+d*(basis.charge_offset(c.second_charge)+c.second_index)];
          packed.values[start+p]={z.real(),z.imag()};
        }
      }
    }
  });
  native_runtime::Route(comm,s.ledger(),out.memory.packed_shard_elements,o.route_frame_elements,
    [&](S at){return ReadPacked(s,g,packed,at);},
    [&](S encoded){const S b=Find(g.global.data(),g.groups,encoded),at=encoded-g.global[b];const auto& f=g.group[b];
      const auto c=PairCoordinates(g,layout,b,at/f.physical,at%f.physical);
      const auto pos=layout.locate(c);
      return std::pair<S,S>{Owner(s,pos.row,pos.column,o.output_tile),g.matrix_prefix[pos.charge]+pos.row+g.shape[pos.charge][0]*pos.column};
    },[&](S at,N z){WriteMatrix(s,g,out,at,z);},&out.statistics);
  Phase(comm,[&]{CompleteOutput(s,g,out);});return out;
}

NativeZnGateMatrices SwapScalapackZnColumns(const ScalapackNativeGemm& s,
    const symmetry::ZnTwoColumnLayout& source,const std::vector<NativeGemmMatrixView>& input,
    const symmetry::ZnTwoColumnLayout& target,NativeZnGateOptions o){
  const auto comm=s.borrowed_communicator();AgreementStart(s,3,source.order(),input.size(),target.order(),0,o);
  Geometry from,to;NativeZnGateMatrices out;
  Phase(comm,[&]{
    Require(source.left()==target.left()&&source.right()==target.right()&&source.first_physical()==target.second_physical()&&source.second_physical()==target.first_physical(),"Zn column swap target is not the exchanged physical layout");
    from=PairGeometry(source);to=PairGeometry(target);out.memory=Memory(s,to,nullptr,o,true,false);
    NativeZnGateMemory unused;PrepareShapes(s,from,input,o.output_tile,unused);out.memory.input_storage_bytes=unused.input_storage_bytes;
    for(S q=0;q<to.matrices;++q){to.matrix_prefix[q+1]=Add(to.matrix_prefix[q],Mul(to.shape[q][0],to.shape[q][1]));
      if(to.shape[q][0]&&to.shape[q][1]){to.target_local[q]=s.LocalLayout(to.shape[q],o.output_tile);
        out.memory.output_storage_bytes=Add(out.memory.output_storage_bytes,Mul(std::max<S>(1,to.target_local[q].storage_elements),sizeof(N)));}
    }
    out.memory.mapping_metadata_bytes=Mul(2,sizeof(Geometry));
    out.memory.workspace_bound=Add(out.memory.mapping_metadata_bytes,out.memory.route_workspace_bound);FinishMemory(out.memory);
  });
  Agreement(s,source,input);Agreement(s,target,{});std::optional<local::MemoryReservation> mapping;
  Phase(comm,[&]{Admit(s,out.memory);mapping.emplace(s.ledger()->ReserveWorkspace(out.memory.mapping_metadata_bytes));AllocateOutput(s,to,o,out);});
  native_runtime::Route(comm,s.ledger(),from.source_prefix[from.matrices],o.route_frame_elements,
    [&](S at){const S q=Find(from.source_prefix.data(),from.matrices,at),local=at-from.source_prefix[q];
      const auto rc=GlobalCoordinate(s,input[q],from.source_local[q],local);auto c=source.expand(q,rc.first,rc.second);
      std::swap(c.first_charge,c.second_charge);std::swap(c.first_index,c.second_index);const auto p=target.locate(c);
      return native_runtime::Entry{to.matrix_prefix[p.charge]+p.row+to.shape[p.charge][0]*p.column,Read(input[q],from.source_local[q],local)};
    },[&](S encoded){const S q=Find(to.matrix_prefix.data(),to.matrices,encoded),at=encoded-to.matrix_prefix[q];
      return std::pair<S,S>{Owner(s,at%to.shape[q][0],at/to.shape[q][0],o.output_tile),encoded};
    },[&](S at,N z){WriteMatrix(s,to,out,at,z);},&out.statistics);
  Phase(comm,[&]{CompleteOutput(s,to,out);});return out;
}
} // namespace sam::platform
