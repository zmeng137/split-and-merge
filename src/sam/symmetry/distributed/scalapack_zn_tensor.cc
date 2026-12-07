#include "symmetry/distributed/scalapack_zn_tensor.h"
#include "symmetry/distributed/zn_split_coordinates.h"
#include "symmetry/distributed/zn_center_coordinates.h"
#include "symmetry/distributed/sector_parallel/sector_parallel_support.h"
#include "symmetry/distributed/sector_parallel/sector_session_plan.h"
#include "symmetry/distributed/zn_communication_profile.h"
#include "parallel/scalapack_lp64_abi.h"
#include "runtime/mpi_uint64_sequence_agreement.h"
#include "mps/native/mpi_native_tensor_runtime.h"
#include "core/local_errors.h"
#include "profiling/factor_stage_profile.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <optional>
#include <cstdlib>
#include <string>

// Ordinary LP64 BLAS, as in local/complex_gemm_backend.cc.
extern "C" void zgemm_(const char*,const char*,const int*,const int*,const int*,
    const sam::Complex*,const sam::Complex*,const int*,const sam::Complex*,
    const int*,const sam::Complex*,sam::Complex*,const int*);

namespace sam::platform {
namespace {
using S=std::size_t;using U=std::uint64_t;using N=ScalapackComplex128;
using symmetry::ZnTensorLayout;using symmetry::ZnTwoColumnLayout;
using symmetry::ZnChargeSpace;
S Mul(S a,S b){return local::CheckedMultiply({a,b});}
S Add(S a,S b){return local::CheckedAdd({a,b});}
void Require(bool ok,const char* why){if(!ok)throw local::LocalInputError(why);}
int Int(S x){Require(x<=INT_MAX,"Zn tensor exceeds LP64");return static_cast<int>(x);}
void Mpi(int status){if(status!=MPI_SUCCESS)throw local::InternalFault("Zn tensor MPI failed");}
template<class F>void Phase(MPI_Comm comm,F action){
  int code=0,all=0;
  const auto report=[&](int c,const char* why)noexcept{code=c;int rank=-1;(void)MPI_Comm_rank(comm,&rank);
    std::fprintf(stderr,"[sam.zn_tensor] member_rank=%d category=%d reason=%.400s\n",rank,c,why);std::fflush(stderr);};
  try{action();}catch(const std::bad_alloc& e){report(1,e.what());}
  catch(const local::ResourceLimit& e){report(1,e.what());}
  catch(const std::invalid_argument& e){report(2,e.what());}
  catch(const local::NumericalFailure& e){report(3,e.what());}
  catch(const std::exception& e){report(4,e.what());}catch(...){report(4,"unknown exception");}
  Mpi(MPI_Allreduce(&code,&all,1,MPI_INT,MPI_MAX,comm));
  if(all==1)throw local::ResourceLimit("Zn tensor memory admission failed on a member");
  if(all==2)throw local::LocalInputError("Zn tensor input rejected on a member");
  if(all==3)throw local::NumericalFailure("Zn tensor numerical validation failed on a member");
  if(all)throw local::InternalFault("Zn tensor preparation failed on a member");
}
template<class F>void Agree(MPI_Comm comm,S count,F value){bool same=false;
  Mpi(detail::AllreduceUint64SequenceAgreement(comm,count,value,&same));
  Require(same,"Zn tensor metadata differ across members");
}
void Header(const ScalapackNativeGemm& s,S op,S n,S a,S b,S c,const NativeZnTensorOptions& o){
  const std::array<U,12> v{op,n,a,b,c,o.tile,o.frame_elements,o.factor_workspace_limit_bytes,
    static_cast<U>(o.center_lq_route),o.route_policy.admitted_workspace_bytes,0,0};
  Agree(s.borrowed_communicator(),v.size(),[&](S i){return v[i];});
}
void Options(const NativeZnTensorOptions& o){Require(o.tile&&o.frame_elements,"Zn tensor tile/frame must be positive");
  Int(o.tile);Require(o.center_lq_route==NativeCenterLqRoute::kNativeLq||
    o.center_lq_route==NativeCenterLqRoute::kAdjointQr,"Zn center LQ route invalid");
}
NativeTensorLayout BlockLayout(const symmetry::ZnTensorBlock& b,S tile,bool fused=false){
  return {{b.left_size,b.physical_size,b.right_size},fused?std::vector<S>{0}:std::vector<S>{1,0},
          fused?std::vector<S>{2,1}:std::vector<S>{2},tile};
}
NativeTensorLayout MatrixLayout(S m,S n,S tile){return {{m,n},{0},{1},tile};}
bool SameLayout(const NativeTensorLayout& a,const NativeTensorLayout& b){
  return a.extents==b.extents&&a.row_axes==b.row_axes&&a.column_axes==b.column_axes&&a.tile==b.tile;
}
void AgreeView(MPI_Comm comm,const NativeGemmMatrixView& v){
  const std::array<U,7> f{v.global_shape[0],v.global_shape[1],v.origin[0],v.origin[1],v.shape[0],v.shape[1],v.tile};
  Agree(comm,f.size(),[&](S i){return f[i];});
}
void AgreeLayout(MPI_Comm comm,const ZnTensorLayout& l){
  for(S q=0;q<l.order();++q){const std::array<U,3> f{l.left().multiplicity(q),l.physical().multiplicity(q),l.right().multiplicity(q)};
    Agree(comm,f.size(),[&](S i){return f[i];});}
}
void AgreeLayout(MPI_Comm comm,const ZnTwoColumnLayout& l){
  for(S q=0;q<l.order();++q){const std::array<U,4> f{l.left().multiplicity(q),l.first_physical().multiplicity(q),l.second_physical().multiplicity(q),l.right().multiplicity(q)};
    Agree(comm,f.size(),[&](S i){return f[i];});}
}
void Validate(const ScalapackNativeGemm& s,const NativeGemmMatrixView& v,std::array<S,2> expected,bool full=true){
  if(!expected[0]||!expected[1]){
    Require(v.shape==std::array<S,2>{0,0}&&v.global_shape==v.shape&&v.origin==v.shape&&
      !v.data&&!v.storage_elements&&!v.leading_dimension&&!v.tile&&!v.lifetime&&!v.lease&&!v.grid_identity,
      "Zn empty sector must use a default native view");return;
  }
  Require(v.shape==expected&&v.tile&&v.grid_identity==s.grid_identity(),"Zn native matrix shape/grid differs");
  Int(v.tile);Int(v.leading_dimension);
  for(S d=0;d<2;++d){Int(v.global_shape[d]);Require(v.origin[d]<=v.global_shape[d]&&v.shape[d]<=v.global_shape[d]-v.origin[d],"Zn view outside native allocation");}
  if(full)Require(v.origin==std::array<S,2>{0,0}&&v.global_shape==v.shape,"Zn block must be a full native matrix");
  Require(v.lifetime&&v.lease&&v.lease->BelongsTo(s.ledger()),"Zn native lifetime/lease missing");
  Require(Mul(v.storage_elements,sizeof(N))<=v.lease->bytes(),"Zn native payload exceeds lease");
  const auto l=s.LocalLayout(v.global_shape,v.tile);
  Require(v.leading_dimension>=l.leading_dimension&&v.storage_elements>=Mul(v.leading_dimension,l.local_columns)&&
    (!v.storage_elements||v.data),"Zn native local storage missing");
  Require(!v.data||reinterpret_cast<std::uintptr_t>(v.data)%alignof(N)==0,"Zn native matrix misaligned");
}
void Finite(const ScalapackNativeGemm& s,const NativeGemmMatrixView& v){
  if(!v.shape[0]||!v.shape[1])return;
  const auto l=s.LocalLayout(v.global_shape,v.tile);
  for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i){
    const S row=(i/v.tile*s.grid()[0]+l.process_row)*v.tile+i%v.tile;
    const S col=(j/v.tile*s.grid()[1]+l.process_column)*v.tile+j%v.tile;
    if(row<v.origin[0]||row-v.origin[0]>=v.shape[0]||col<v.origin[1]||col-v.origin[1]>=v.shape[1])continue;
    const auto z=v.data[j*v.leading_dimension+i];
    if(!std::isfinite(z.real)||!std::isfinite(z.imag))throw local::NumericalFailure("Zn native matrix nonfinite");
  }
}
S SingleMetadata(S n,S count);
void Validate(const ScalapackNativeGemm& s,const NativeZnTensor& t){
  Require(t.layout&&t.blocks.size()==t.layout->blocks().size(),"Zn tensor layout/block count missing");
  Require(t.metadata_lease&&t.metadata_lease->BelongsTo(s.ledger()),"Zn tensor metadata lease missing");
  Require(t.metadata_lease->bytes()>=SingleMetadata(t.layout->order(),t.blocks.size()),"Zn tensor metadata lease too small");
  for(S i=0;i<t.blocks.size();++i){const auto& b=t.layout->blocks()[i];const auto& v=t.blocks[i];
    Require(SameLayout(v.layout,BlockLayout(b,v.matrix.tile)),"Zn tensor block axis convention differs");
    Validate(s,v.matrix,{Mul(b.left_size,b.physical_size),b.right_size});
  }
}
void AgreeTensor(const ScalapackNativeGemm& s,const NativeZnTensor& t){
  AgreeLayout(s.borrowed_communicator(),*t.layout);for(const auto& b:t.blocks)AgreeView(s.borrowed_communicator(),b.matrix);
}
// Conservative metadata payload envelopes cover layout vectors' geometric
// growth, cloned spaces, tensor axis vectors, and the native view array. The
// existing ledger convention excludes allocator/control-block bookkeeping.
S SingleMetadata(S n,S count){return local::CheckedAdd({sizeof(ZnTensorLayout),
  Mul(Add(Mul(n,12),12),sizeof(S)),Mul(Mul(n,n),2*sizeof(symmetry::ZnTensorBlock)),
  Mul(count,Add(sizeof(NativeDistributedTensor),24*sizeof(S)))});}
S PairMetadata(S n){return local::CheckedAdd({sizeof(ZnTwoColumnLayout),
  Mul(Add(Mul(n,16),16),sizeof(S)),Mul(n,2*sizeof(symmetry::ZnTwoColumnSector)),
  Mul(Mul(n,n),2*(sizeof(symmetry::ZnRowFusion)+sizeof(symmetry::ZnColumnFusion))),
  Mul(n,Add(sizeof(NativeDistributedTensor),16*sizeof(S)))});}
NativeZnTensor Metadata(const ScalapackNativeGemm& s,const ZnTensorLayout& l){
  NativeZnTensor out;out.metadata_lease=std::make_shared<local::MemoryReservation>(
    s.ledger()->ReserveResident(SingleMetadata(l.order(),l.blocks().size())));
  out.layout=std::make_shared<ZnTensorLayout>(l);out.blocks.resize(l.blocks().size());
  Require(out.blocks.capacity()==out.blocks.size(),"Zn tensor block metadata exceeds admission");return out;
}
NativeZnTwoColumn Metadata(const ScalapackNativeGemm& s,const ZnTwoColumnLayout& l){
  NativeZnTwoColumn out;out.metadata_lease=std::make_shared<local::MemoryReservation>(s.ledger()->ReserveResident(PairMetadata(l.order())));
  out.layout=std::make_shared<ZnTwoColumnLayout>(l);out.sectors.resize(l.order());
  Require(out.sectors.capacity()==out.sectors.size(),"Zn sector metadata exceeds admission");return out;
}
NativeDistributedTensor Allocate(const ScalapackNativeGemm& s,const NativeTensorLayout& layout){
  return AllocateScalapackNativeTensor(s,layout,s.borrowed_communicator());
}
NativeDistributedTensor NewBlock(const ScalapackNativeGemm& s,const symmetry::ZnTensorBlock& b,S tile,bool fused=false){
  NativeTensorLayout l;Phase(s.borrowed_communicator(),[&]{l=BlockLayout(b,tile,fused);});return Allocate(s,l);
}
NativeDistributedTensor NewMatrix(const ScalapackNativeGemm& s,S m,S n,S tile){
  NativeTensorLayout l;Phase(s.borrowed_communicator(),[&]{l=MatrixLayout(m,n,tile);});return Allocate(s,l);
}
NativeDistributedTensor Reshape(const ScalapackNativeGemm& s,const NativeDistributedTensor& t,
    const symmetry::ZnTensorBlock& b,const NativeZnTensorOptions& o,bool fused){
  NativeTensorLayout l;Phase(s.borrowed_communicator(),[&]{l=BlockLayout(b,o.tile,fused);});
  return RedistributeScalapackNativeTensor(s,t,s,l,s.borrowed_communicator(),o.frame_elements,nullptr,o.route_policy);
}
std::array<int,9> Descriptor(const ScalapackNativeGemm& s,const NativeGemmMatrixView& v){
  std::array<int,9> d{};int info=0;
  const int m=Int(v.global_shape[0]),n=Int(v.global_shape[1]),tile=Int(v.tile),lld=Int(v.leading_dimension),zero=0,context=s.borrowed_context();
  descinit_(d.data(),&m,&n,&tile,&tile,&zero,&zero,&context,&lld,&info);
  Require(!info,"Zn rectangle descriptor rejected");return d;
}
// Real native descriptor-to-descriptor rectangle copy, including unaligned
// origins and changed tiles. No logical/global offset is used as a local one.
// Source and destination are independent allocations from this component.
void Copy(const ScalapackNativeGemm& s,const NativeGemmMatrixView& source,std::array<S,2> from,
          const NativeGemmMatrixView& target,std::array<S,2> to,std::array<S,2> shape){
  const auto comm=s.borrowed_communicator();auto a=source,b=target;
  std::optional<local::MemoryReservation> safety;std::array<int,9> da{},db{};
  Phase(comm,[&]{
    Require(shape[0]&&shape[1],"Zn copy rectangle empty");
    for(S d=0;d<2;++d){Require(from[d]<=source.shape[d]&&shape[d]<=source.shape[d]-from[d]&&
      to[d]<=target.shape[d]&&shape[d]<=target.shape[d]-to[d],"Zn copy rectangle exceeds active view");
      a.origin[d]=Add(source.origin[d],from[d]);b.origin[d]=Add(target.origin[d],to[d]);}
    a.shape=shape;b.shape=shape;Validate(s,a,shape,false);Validate(s,b,shape,false);
    Require(!source.data||source.data!=target.data,"Zn rectangle copy aliases its input");
    Finite(s,a);safety.emplace(s.ledger()->ReserveWorkspace(s.safety_reserve_bytes()));da=Descriptor(s,a);db=Descriptor(s,b);
  });
  // Keep every library transfer below 256 MiB globally (LP64 byte counts).
  constexpr S bound=(256U<<20)/sizeof(N);const S rows=std::min(shape[0],bound);
  const S columns=std::min(shape[1],bound/rows);const int context=s.borrowed_context();N dummy{};
  for(S j=0;j<shape[1];j+=std::min(columns,shape[1]-j))for(S i=0;i<shape[0];i+=std::min(rows,shape[0]-i)){
    const int m=Int(std::min(rows,shape[0]-i)),n=Int(std::min(columns,shape[1]-j));
    const int ar=Int(a.origin[0]+i+1),ac=Int(a.origin[1]+j+1),br=Int(b.origin[0]+i+1),bc=Int(b.origin[1]+j+1);
    pzgemr2d_(&m,&n,a.data?a.data:&dummy,&ar,&ac,da.data(),b.data?b.data:&dummy,&br,&bc,db.data(),&context);
  }
  Phase(comm,[&]{Finite(s,b);});
}
S BlockIndex(const ZnTensorLayout& l,S q,S k){const auto* b=l.block(q,k);Require(b,"Zn required block absent");return static_cast<S>(b-l.blocks().data());}
void Scale(const ScalapackNativeGemm& s,const NativeGemmMatrixView& v,const std::vector<double>& values,bool rows){
  Phase(s.borrowed_communicator(),[&]{
    Require(v.origin==std::array<S,2>{0,0}&&values.size()==v.shape[rows?0:1],"Zn lambda scale axis differs");
    const auto l=s.LocalLayout(v.global_shape,v.tile);
    for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i){
      const S row=(i/v.tile*s.grid()[0]+l.process_row)*v.tile+i%v.tile;
      const S col=(j/v.tile*s.grid()[1]+l.process_column)*v.tile+j%v.tile;
      if(row>=v.shape[0]||col>=v.shape[1])continue;
      auto& z=v.data[j*v.leading_dimension+i];const double factor=values[rows?row:col];
      z.real*=factor;z.imag*=factor;
      if(!std::isfinite(z.real)||!std::isfinite(z.imag))throw local::NumericalFailure("Zn lambda scaling returned nonfinite values");
    }
  });
}
void CheckPair(const ScalapackNativeGemm& s,const NativeZnTensor& a,const NativeZnTensor& b,const NativeZnTensorOptions& o){
  Phase(s.borrowed_communicator(),[&]{Options(o);Validate(s,a);Validate(s,b);
    Require(a.layout->right()==b.layout->left(),"Zn adjacent bond differs");
    for(const auto& block:a.blocks)Finite(s,block.matrix);
    for(const auto& block:b.blocks)Finite(s,block.matrix);});
  AgreeTensor(s,a);AgreeTensor(s,b);
}

S GlobalCoordinate(S local_index,S tile,S processes,S coordinate){
  return (local_index/tile*processes+coordinate)*tile+local_index%tile;
}
void PackMergeInput(const ScalapackNativeGemm& session,const NativeZnTensor& tensor,Complex* data){
  for(S i=0;i<tensor.blocks.size();++i){
    const auto& v=tensor.blocks[i].matrix;
    const auto l=session.LocalLayout(v.shape,v.tile);
    Complex* block=data+tensor.layout->blocks()[i].offset;
    for(S j=0;j<l.local_columns;++j){
      const S column=GlobalCoordinate(j,v.tile,session.grid()[1],l.process_column);
      for(S k=0;k<l.local_rows;++k){
        const S row=GlobalCoordinate(k,v.tile,session.grid()[0],l.process_row);
        const auto z=v.data[k+j*v.leading_dimension];
        block[row+v.shape[0]*column]={z.real,z.imag};
      }
    }
  }
}

// Within a middle charge the full result is one matrix product. Gather the
// much smaller single-column inputs once. Each member then needs only the
// rows of A and columns of B that correspond to its own output shard.
struct MergeCompactWorkspace {
  std::optional<local::MemoryReservation> lease;
  std::unique_ptr<Complex[]> buffer;
  S max_a=0,max_b=0,max_c=0;
};
bool PrepareMergeCompact(const ScalapackNativeGemm& s,const NativeZnTensor& a,
    const NativeZnTensor& b,const ZnTwoColumnLayout& layout,S tile,MergeCompactWorkspace& state,
    S pending_output_bytes=0){
  constexpr S limit=(8U<<20)/sizeof(Complex);
  constexpr S panel_columns=32;
  const S a_count=a.layout->elements(),b_count=b.layout->elements();
  if(a_count>limit||b_count>limit-a_count)return false;
  const S inputs=a_count+b_count;
  const auto comm=s.borrowed_communicator();
  auto& max_a=state.max_a;auto& max_b=state.max_b;auto& max_c=state.max_c;
  auto& lease=state.lease;auto& buffer=state.buffer;
  std::optional<local::MemoryReservation> safety;
  int ready=0,all_ready=0;
  try{
    for(const auto& sec:layout.sectors()){
      const S inner=a.layout->right().multiplicity(sec.charge);
      if(!sec.elements||!inner)continue;
      const auto l=s.LocalLayout({sec.rows,sec.columns},tile);
      if(!l.local_elements)continue;
      max_a=std::max(max_a,Mul(l.local_rows,inner));
      max_b=std::max(max_b,Mul(l.local_columns,inner));
      max_c=std::max(max_c,Mul(l.local_rows,std::min(panel_columns,l.local_columns)));
    }
    const S count=local::CheckedAdd({inputs,max_a,max_b,max_c});
    const S work=Add(Mul(count,sizeof(Complex)),s.safety_reserve_bytes());
    const auto headroom=s.ledger()->available_headroom();
    if(count&&count<=limit&&work<=headroom.available_workspace_bytes&&
        pending_output_bytes<=headroom.available_resident_bytes&&
        (!headroom.available_total_bytes||Add(work,pending_output_bytes)<=*headroom.available_total_bytes)){
      lease.emplace(s.ledger()->ReserveWorkspace(Mul(inputs,sizeof(Complex))));
      safety.emplace(s.ledger()->ReserveWorkspace(s.safety_reserve_bytes()));
      buffer=std::make_unique<Complex[]>(inputs);
      ready=1;
    }
  }catch(const local::ResourceLimit&){}catch(const std::bad_alloc&){}
  Mpi(MPI_Allreduce(&ready,&all_ready,1,MPI_INT,MPI_MIN,comm));
  if(!all_ready){state.buffer.reset();state.lease.reset();return false;}
  Complex* const left=buffer.get();
  Complex* const right=left+a_count;
  Phase(comm,[&]{PackMergeInput(s,a,left);PackMergeInput(s,b,right);});
  // The unique native owner supplies each value, with zero on other members.
  Mpi(MPI_Allreduce(MPI_IN_PLACE,reinterpret_cast<double*>(left),
      Int(2*inputs),MPI_DOUBLE,MPI_SUM,comm));
  return true;
}
void MergeCompactSector(const ScalapackNativeGemm& s,const NativeZnTensor& a,
    const NativeZnTensor& b,const symmetry::ZnTwoColumnSector& sec,
    NativeGemmMatrixView& v,MergeCompactWorkspace& state){
  const auto comm=s.borrowed_communicator();constexpr S panel_columns=32;
  const S inner=a.layout->right().multiplicity(sec.charge);
  if(!sec.elements||!inner)return; // Allocator zero-fills a zero shared charge.
  std::optional<local::MemoryReservation> lease;
  std::unique_ptr<Complex[]> scratch;
  Phase(comm,[&]{
    const S count=local::CheckedAdd({state.max_a,state.max_b,state.max_c});
    lease.emplace(s.ledger()->ReserveWorkspace(Add(Mul(count,sizeof(Complex)),s.safety_reserve_bytes())));
    scratch=std::make_unique<Complex[]>(count);
  });
  Complex* const left=state.buffer.get();
  Complex* const right=left+a.layout->elements();
  Complex* const packed_a=scratch.get();
  Complex* const packed_b=packed_a+state.max_a;
  Complex* const panel=packed_b+state.max_b;
  Phase(comm,[&]{
    constexpr char normal='N';
    const Complex one{1,0},zero{0,0};
      const auto l=s.LocalLayout(v.shape,v.tile);
      if(!l.local_elements)return;
      S segment=0;
      const Complex* block_data=nullptr;
      for(S i=0;i<l.local_rows;++i){
        const S row=GlobalCoordinate(i,v.tile,s.grid()[0],l.process_row);
        while(row>=sec.row_fusions[segment].offset+sec.row_fusions[segment].size){++segment;block_data=nullptr;}
        const auto& f=sec.row_fusions[segment];
        if(!block_data)block_data=left+a.layout->block(f.left_charge,f.physical_charge)->offset;
        const Complex* from=block_data+(row-f.offset);
        for(S k=0;k<inner;++k)packed_a[i+l.local_rows*k]=from[f.size*k];
      }
      segment=0;block_data=nullptr;
      for(S j=0;j<l.local_columns;++j){
        const S col=GlobalCoordinate(j,v.tile,s.grid()[1],l.process_column);
        while(col>=sec.column_fusions[segment].offset+sec.column_fusions[segment].size){++segment;block_data=nullptr;}
        const auto& f=sec.column_fusions[segment];
        if(!block_data)block_data=right+b.layout->block(sec.charge,f.physical_charge)->offset;
        // [middle, physical2, right] is already contiguous in this fusion.
        std::copy_n(block_data+inner*(col-f.offset),inner,packed_b+inner*j);
      }
      const int m=Int(l.local_rows),k=Int(inner);
      for(S start=0;start<l.local_columns;start+=panel_columns){
        const int n=Int(std::min(panel_columns,l.local_columns-start));
        zgemm_(&normal,&normal,&m,&n,&k,&one,packed_a,&m,packed_b+inner*start,&k,&zero,panel,&m);
        for(int j=0;j<n;++j)for(int i=0;i<m;++i){
          const auto z=panel[i+l.local_rows*j];
          if(!std::isfinite(z.real())||!std::isfinite(z.imag()))
            throw local::NumericalFailure("Zn compact merge produced nonfinite values");
          v.data[i+v.leading_dimension*(start+j)]={z.real(),z.imag()};
        }
      }
  });
}
bool MergeCompact(const ScalapackNativeGemm& s,const NativeZnTensor& a,const NativeZnTensor& b,
                  NativeZnTwoColumn& out){
  MergeCompactWorkspace state;
  S tile=1;for(const auto& t:out.sectors)if(t.matrix.tile){tile=t.matrix.tile;break;}
  if(!PrepareMergeCompact(s,a,b,*out.layout,tile,state))return false;
  for(const auto& sec:out.layout->sectors())
    MergeCompactSector(s,a,b,sec,out.sectors[sec.charge].matrix,state);
  return true;
}
void MergePblasSector(const ScalapackNativeGemm& s,const NativeZnTensor& a,
    const NativeZnTensor& b,const symmetry::ZnTwoColumnSector& sector,
    NativeDistributedTensor& output,const NativeZnTensorOptions& o){
    const S q=sector.charge,inner=a.layout->right().multiplicity(q);if(!sector.elements||!inner)return;
    for(const auto& col:sector.column_fusions){const S bi=BlockIndex(*b.layout,q,col.physical_charge);
      auto right=Reshape(s,b.blocks[bi],b.layout->blocks()[bi],o,true);
      for(const auto& row:sector.row_fusions){const S ai=BlockIndex(*a.layout,row.left_charge,row.physical_charge);
        auto destination=output.matrix;destination.origin={row.offset,col.offset};destination.shape={row.size,col.size};
        s.MultiplyBoundedNoTranspose(a.blocks[ai].matrix,right.matrix,destination);
      }
    }
}
#include "symmetry/distributed/zn_merge_panels.inc"
#include "symmetry/distributed/zn_split_route.inc"
}  // namespace

NativeZnTensor BindScalapackZnTensor(const ScalapackNativeGemm& s,const ZnTensorLayout& l,const std::vector<NativeGemmMatrixView>& views){
  const auto comm=s.borrowed_communicator();Header(s,0,l.order(),l.blocks().size(),views.size(),0,{});
  Phase(comm,[&]{Require(views.size()==l.blocks().size(),"Zn bind block count differs");
    for(S i=0;i<views.size();++i){const auto& b=l.blocks()[i];Validate(s,views[i],{Mul(b.left_size,b.physical_size),b.right_size});Finite(s,views[i]);}});
  AgreeLayout(comm,l);for(const auto& v:views)AgreeView(comm,v);
  NativeZnTensor out;Phase(comm,[&]{out=Metadata(s,l);for(S i=0;i<views.size();++i)out.blocks[i]={views[i],BlockLayout(l.blocks()[i],views[i].tile)};});return out;
}
NativeZnTwoColumn BindScalapackZnTwoColumn(const ScalapackNativeGemm& s,const ZnTwoColumnLayout& l,const std::vector<NativeGemmMatrixView>& views){
  const auto comm=s.borrowed_communicator();Header(s,1,l.order(),l.sectors().size(),views.size(),0,{});
  Phase(comm,[&]{Require(views.size()==l.order(),"Zn bind sector count differs");
    for(S q=0;q<views.size();++q){const auto& b=l.sector(q);Validate(s,views[q],{b.rows,b.columns});Finite(s,views[q]);}});
  AgreeLayout(comm,l);for(const auto& v:views)AgreeView(comm,v);
  NativeZnTwoColumn out;Phase(comm,[&]{out=Metadata(s,l);for(S q=0;q<views.size();++q){const auto& b=l.sector(q);
    if(b.elements)out.sectors[q]={views[q],MatrixLayout(b.rows,b.columns,views[q].tile)};}});return out;
}
NativeZnTensor AllocateScalapackZnTensor(const ScalapackNativeGemm& s,const ZnTensorLayout& l,S tile){
  NativeZnTensorOptions o;o.tile=tile;Header(s,2,l.order(),l.blocks().size(),0,0,o);
  Phase(s.borrowed_communicator(),[&]{Options(o);});AgreeLayout(s.borrowed_communicator(),l);
  NativeZnTensor out;Phase(s.borrowed_communicator(),[&]{out=Metadata(s,l);});
  for(S i=0;i<out.blocks.size();++i)out.blocks[i]=NewBlock(s,l.blocks()[i],tile);
  return out;
}
NativeZnTwoColumn AllocateScalapackZnTwoColumn(const ScalapackNativeGemm& s,const ZnTwoColumnLayout& l,S tile){
  NativeZnTensorOptions o;o.tile=tile;Header(s,3,l.order(),l.sectors().size(),0,0,o);
  Phase(s.borrowed_communicator(),[&]{Options(o);});AgreeLayout(s.borrowed_communicator(),l);
  NativeZnTwoColumn out;Phase(s.borrowed_communicator(),[&]{out=Metadata(s,l);});
  for(const auto& b:l.sectors())if(b.elements)out.sectors[b.charge]=NewMatrix(s,b.rows,b.columns,tile);
  return out;
}
NativeZnTwoColumn MergeScalapackZnTensors(const ScalapackNativeGemm& s,const NativeZnTensor& a,const NativeZnTensor& b,NativeZnTensorOptions o){
  NativeZnMergeRoute unused=NativeZnMergeRoute::kNone;
  return MergeScalapackZnTensors(s,a,b,o,unused);
}
NativeZnTwoColumn MergeScalapackZnTensors(const ScalapackNativeGemm& s,const NativeZnTensor& a,const NativeZnTensor& b,
    NativeZnTensorOptions o,NativeZnMergeRoute& used_route){
  const auto comm=s.borrowed_communicator();Header(s,4,a.layout?a.layout->order():0,a.blocks.size(),b.blocks.size(),0,o);CheckPair(s,a,b,o);
  std::optional<local::MemoryReservation> temporary_metadata;std::optional<ZnTwoColumnLayout> layout;
  Phase(comm,[&]{temporary_metadata.emplace(s.ledger()->ReserveWorkspace(PairMetadata(a.layout->order())));layout.emplace(ZnTwoColumnLayout::Adjacent(*a.layout,*b.layout));});
  NativeZnTwoColumn out=AllocateScalapackZnTwoColumn(s,*layout,o.tile);
  if(MergeCompact(s,a,b,out)){
    used_route=NativeZnMergeRoute::kCompactLocalBlas;
    return out;
  }
  if(MergePanels(s,a,b,out)){
    used_route=NativeZnMergeRoute::kReplicatedPanels;
    return out;
  }
  for(const auto& sector:layout->sectors())
    MergePblasSector(s,a,b,sector,out.sectors[sector.charge],o);
  used_route=NativeZnMergeRoute::kDistributedPblas;
  return out;
}
void ForEachMergedScalapackZnSector(const ScalapackNativeGemm& s,
    const NativeZnTensor& a,const NativeZnTensor& b,NativeZnTensorOptions o,
    const NativeZnMergedSectorConsumer& consume,NativeZnMergeRoute& used_route){
  const auto comm=s.borrowed_communicator();
  Header(s,7,a.layout?a.layout->order():0,a.blocks.size(),b.blocks.size(),consume?1:0,o);
  Phase(comm,[&]{Require(bool(consume),"Zn merged sector sink missing");});
  CheckPair(s,a,b,o);
  std::optional<local::MemoryReservation> temporary_metadata;
  std::optional<ZnTwoColumnLayout> layout;
  NativeZnTwoColumn current;
  Phase(comm,[&]{
    temporary_metadata.emplace(s.ledger()->ReserveWorkspace(PairMetadata(a.layout->order())));
    layout.emplace(ZnTwoColumnLayout::Adjacent(*a.layout,*b.layout));
    current=Metadata(s,*layout);
  });
  // Plan compact eligibility against every future padded source shard before
  // gathering. The gathered inputs persist; packed GEMM scratch dies before
  // each sink route and the next source allocation.
  S maximum_source_bytes=0;
  Phase(comm,[&]{for(const auto& sec:layout->sectors())if(sec.elements)
    maximum_source_bytes=std::max(maximum_source_bytes,
        Mul(s.LocalLayout({sec.rows,sec.columns},o.tile).storage_elements,sizeof(N)));});
  MergeCompactWorkspace compact;
  const bool use_compact=PrepareMergeCompact(s,a,b,*layout,o.tile,compact,maximum_source_bytes);
  NativeZnMergeRoute route=use_compact?NativeZnMergeRoute::kCompactLocalBlas:
      NativeZnMergeRoute::kReplicatedPanels;
  for(const auto& sec:layout->sectors()){
    const S q=sec.charge;
    if(sec.elements)current.sectors[q]=NewMatrix(s,sec.rows,sec.columns,o.tile);
    if(use_compact)MergeCompactSector(s,a,b,sec,current.sectors[q].matrix,compact);
    else if(!MergePanels(s,a,b,current,q)){
      // Panels may have written some K slabs. PBLAS overwrites every rectangle
      // of this sector; previously consumed sectors are never recomputed.
      MergePblasSector(s,a,b,sec,current.sectors[q],o);
      route=NativeZnMergeRoute::kDistributedPblas;
    }
    Phase(comm,[&]{consume(*layout,q,current.sectors[q]);});
    // NativeGemmMatrixView has a destructor: moving it may COPY its shared
    // tokens. Explicitly clear the sole container before the next allocation.
    current.sectors[q]={};
  }
  used_route=route;
}
NativeZnCenterResult CenterScalapackZnPair(const ScalapackNativeGemm& s,const NativeZnTensor& a,const NativeZnTensor& b,
    NativeZnCenterDirection direction,NativeZnTensorOptions o){
  const auto comm=s.borrowed_communicator();Header(s,5,a.layout?a.layout->order():0,a.blocks.size(),b.blocks.size(),static_cast<S>(direction),o);
  CheckPair(s,a,b,o);Phase(comm,[&]{Require(direction==NativeZnCenterDirection::kRight||direction==NativeZnCenterDirection::kLeft,"Zn center direction invalid");});
  const bool qr=direction==NativeZnCenterDirection::kRight;const S n=a.layout->order();
  std::optional<local::MemoryReservation> temporary_metadata;std::optional<ZnTwoColumnLayout> layout;
  std::optional<ZnChargeSpace> kept;std::optional<ZnTensorLayout> left_layout,right_layout;NativeZnCenterResult out;
  Phase(comm,[&]{
    temporary_metadata.emplace(s.ledger()->ReserveWorkspace(local::CheckedAdd({PairMetadata(n),Mul(2,SingleMetadata(n,Mul(n,n))),Mul(Add(Mul(n,4),4),sizeof(S))})));
    layout.emplace(ZnTwoColumnLayout::Adjacent(*a.layout,*b.layout));std::vector<S> ranks(n);
    for(const auto& sector:layout->sectors())ranks[sector.charge]=std::min(a.layout->right().multiplicity(sector.charge),qr?sector.rows:sector.columns);
    kept.emplace(std::move(ranks));left_layout.emplace(a.layout->left(),a.layout->physical(),*kept);right_layout.emplace(*kept,b.layout->physical(),b.layout->right());
    out.left=Metadata(s,*left_layout);out.right=Metadata(s,*right_layout);
  });
  for(const auto& sector:layout->sectors()){
    const S q=sector.charge,incoming=a.layout->right().multiplicity(q),k=kept->multiplicity(q);if(!k)continue;
    auto aggregate=NewMatrix(s,qr?sector.rows:incoming,qr?incoming:sector.columns,o.tile);
    if(qr){for(const auto& row:sector.row_fusions){const S ai=BlockIndex(*a.layout,row.left_charge,row.physical_charge);
      Copy(s,a.blocks[ai].matrix,{0,0},aggregate.matrix,{row.offset,0},{row.size,incoming});}}
    else{for(const auto& col:sector.column_fusions){const S bi=BlockIndex(*b.layout,q,col.physical_charge);
      auto right=Reshape(s,b.blocks[bi],b.layout->blocks()[bi],o,true);
      Copy(s,right.matrix,{0,0},aggregate.matrix,{0,col.offset},{incoming,col.size});}}
    auto factors=FactorizeScalapackNativeOrthogonalConsuming(s,aggregate.matrix,
      qr?NativeOrthogonalization::kQr:NativeOrthogonalization::kLq,o.factor_workspace_limit_bytes,o.center_lq_route);
    ++out.factorized_sectors;
    for(const auto& row:sector.row_fusions){const S oi=BlockIndex(*left_layout,row.left_charge,row.physical_charge);
      out.left.blocks[oi]=NewBlock(s,left_layout->blocks()[oi],o.tile);
      if(qr)Copy(s,factors.q,{row.offset,0},out.left.blocks[oi].matrix,{0,0},{row.size,k});
      else{const S ai=BlockIndex(*a.layout,row.left_charge,row.physical_charge);
        s.MultiplyBoundedNoTranspose(a.blocks[ai].matrix,factors.triangular,out.left.blocks[oi].matrix);}
    }
    for(const auto& col:sector.column_fusions){const S oi=BlockIndex(*right_layout,q,col.physical_charge);
      auto output=NewBlock(s,right_layout->blocks()[oi],o.tile,true);
      if(qr){const S bi=BlockIndex(*b.layout,q,col.physical_charge);auto right=Reshape(s,b.blocks[bi],b.layout->blocks()[bi],o,true);
        s.MultiplyBoundedNoTranspose(factors.triangular,right.matrix,output.matrix);}
      else Copy(s,factors.q,{0,col.offset},output.matrix,{0,0},{k,col.size});
      out.right.blocks[oi]=Reshape(s,output,right_layout->blocks()[oi],o,false);
    }
  }
  Phase(comm,[&]{Validate(s,out.left);Validate(s,out.right);});return out;
}
#include "symmetry/distributed/zn_center_parallel.inc"

static NativeZnTensorPair SplitZnImpl(const ScalapackNativeGemm& s,const ZnTwoColumnLayout& layout,
    const NativeZnSvdResult& svd,NativeZnLambdaSide side,NativeZnTensorOptions o,
    const detail::NativeZnFactorPlacement* placement){
  const auto comm=s.borrowed_communicator();const S n=layout.order();
  Header(s,6,n,layout.sectors().size(),svd.sectors.size(),static_cast<S>(side),o);
  Phase(comm,[&]{Options(o);Require(side==NativeZnLambdaSide::kLeft||side==NativeZnLambdaSide::kRight,"Zn lambda absorption side invalid");
    Require(svd.sectors.size()==n,"Zn SVD sector count differs from split layout");
    Require(!placement||(placement->lifetime&&placement->sources.size()==n),"Zn split source placement missing");
    for(S q=0;q<n;++q){const auto& sec=layout.sector(q);const auto& f=svd.sectors[q];const S k=f.retained_rank;
      Require(k<=std::min(sec.rows,sec.columns)&&f.lambda.size()==k,"Zn split retained rank/lambda count invalid");
      if(k)Require(f.spectrum_lease&&f.spectrum_lease->BelongsTo(s.ledger())&&
        f.spectrum_lease->bytes()>=Mul(f.lambda.capacity(),sizeof(double)),"Zn split lambda lease missing or too small");
      for(double x:f.lambda)Require(std::isfinite(x)&&x>=0,"Zn split lambda negative/nonfinite");
      const auto* source=placement?placement->sources[q]:&s;
      Validate(source?*source:s,f.u,k&&source?std::array<S,2>{sec.rows,k}:std::array<S,2>{0,0});
      Validate(source?*source:s,f.vh,k&&source?std::array<S,2>{k,sec.columns}:std::array<S,2>{0,0});
    }
  });
  AgreeLayout(comm,layout);
  // All rank counts agree before the variable-length spectrum comparison.
  Agree(comm,n,[&](S q){return static_cast<U>(svd.sectors[q].retained_rank);});
  for(const auto& f:svd.sectors){if(!placement){AgreeView(comm,f.u);AgreeView(comm,f.vh);}
    Agree(comm,f.lambda.size(),[&](S i){U bits=0;static_assert(sizeof(bits)==sizeof(double));std::memcpy(&bits,&f.lambda[i],sizeof(bits));return bits;});}
  std::optional<local::MemoryReservation> temporary_metadata;std::optional<ZnChargeSpace> kept;
  std::optional<ZnTensorLayout> left_layout,right_layout;NativeZnTensorPair out;
  Phase(comm,[&]{
    temporary_metadata.emplace(s.ledger()->ReserveWorkspace(Add(Mul(2,SingleMetadata(n,Mul(n,n))),Mul(Add(Mul(n,4),4),sizeof(S)))));
    std::vector<S> ranks(n);for(S q=0;q<n;++q)ranks[q]=svd.sectors[q].retained_rank;kept.emplace(std::move(ranks));
    left_layout.emplace(layout.left(),layout.first_physical(),*kept);right_layout.emplace(*kept,layout.second_physical(),layout.right());
    out.left=Metadata(s,*left_layout);out.right=Metadata(s,*right_layout);
  });
  if(placement){
    SplitDirect(s,layout,svd,side,out,o,placement);
    Phase(comm,[&]{Validate(s,out.left);Validate(s,out.right);});return out;
  }
  for(const auto& sector:layout.sectors()){
    const S q=sector.charge;const auto& f=svd.sectors[q];const S k=f.retained_rank;if(!k)continue;
    for(const auto& row:sector.row_fusions){const S i=BlockIndex(*left_layout,row.left_charge,row.physical_charge);
      out.left.blocks[i]=NewBlock(s,left_layout->blocks()[i],o.tile);
      Copy(s,f.u,{row.offset,0},out.left.blocks[i].matrix,{0,0},{row.size,k});
      if(side==NativeZnLambdaSide::kLeft)Scale(s,out.left.blocks[i].matrix,f.lambda,false);
    }
    for(const auto& col:sector.column_fusions){const S i=BlockIndex(*right_layout,q,col.physical_charge);
      auto block=NewBlock(s,right_layout->blocks()[i],o.tile,true);
      Copy(s,f.vh,{0,col.offset},block.matrix,{0,0},{k,col.size});
      if(side==NativeZnLambdaSide::kRight)Scale(s,block.matrix,f.lambda,true);
      out.right.blocks[i]=Reshape(s,block,right_layout->blocks()[i],o,false);
    }
  }
  Phase(comm,[&]{Validate(s,out.left);Validate(s,out.right);});return out;
}
NativeZnTensorPair SplitScalapackZnSvd(const ScalapackNativeGemm& s,const ZnTwoColumnLayout& layout,
    const NativeZnSvdResult& svd,NativeZnLambdaSide side,NativeZnTensorOptions options){
  return SplitZnImpl(s,layout,svd,side,options,nullptr);
}
NativeZnTensorPair detail::SplitScalapackZnSvdFromSources(const ScalapackNativeGemm& s,const ZnTwoColumnLayout& layout,
    const NativeZnSvdResult& svd,NativeZnLambdaSide side,NativeZnTensorOptions options,
    const NativeZnFactorPlacement& placement){
  return SplitZnImpl(s,layout,svd,side,options,&placement);
}
NativeZnFactorSplitResult FactorAndSplitScalapackZnConsuming(
    const ScalapackNativeGemm& s,std::vector<NativeGemmMatrixView> input,
    const local::ZnTruncationConfig& config,const NativeZnSplitConsumer& consumer,
    bool swapped,bool retain,detail::NativeZnSectorExecutionContext* context){
  const auto comm=s.borrowed_communicator();
  Phase(comm,[&]{
    Options(consumer.options);
    Require(consumer.grid==s.grid()&&consumer.owners==s.rank_order(),"split consumer differs from final MPS session");
    Require(consumer.absorb==NativeZnLambdaSide::kLeft||consumer.absorb==NativeZnLambdaSide::kRight,"invalid split consumer absorption");
    Require(input.size()==consumer.layout.order(),"split consumer sector count differs");
    for(S q=0;q<input.size();++q){const auto& sector=consumer.layout.sector(q);
      const std::array<S,2> expected=sector.rows&&sector.columns?std::array<S,2>{sector.rows,sector.columns}:std::array<S,2>{0,0};
      Require(input[q].shape==expected,"split consumer shape differs from factor input");
    }
  });
  detail::NativeZnFactorPlacement placement;NativeZnFactorSplitResult out;
  out.svd=detail::FactorizeScalapackZnSvdToConsumer(s,input,consumer.layout,config,
      consumer.options.factor_workspace_limit_bytes,true,retain,swapped,placement,context);
  input.clear();  // Drop consuming input leases before allocating final MPS blocks.
  out.direct_from_sector_groups=!placement.sources.empty();
  out.tensors=out.direct_from_sector_groups?detail::SplitScalapackZnSvdFromSources(
      s,consumer.layout,out.svd,consumer.absorb,consumer.options,placement):
      SplitScalapackZnSvd(s,consumer.layout,out.svd,consumer.absorb,consumer.options);
  if(out.direct_from_sector_groups){
    for(auto& f:out.svd.sectors){f.u={};f.vh={};}
    out.svd.factors_consumed_by_split=true;
    if(!s.logical_rank()&&std::getenv("SAM_ZN_GROUP_TRACE")){
      long double total=0,maximum=0;
      // Structural load only, computed without inspecting payload or MPI.
      for(S slot=0;slot<s.logical_size();++slot){long double elements=0;
        for(const auto* tensor:{&out.tensors.left,&out.tensors.right})for(const auto& block:tensor->blocks)
          elements+=detail::ZnSplitLocalElements(block.matrix.shape,consumer.options.tile,s.grid(),slot);
        total+=elements;maximum=std::max(maximum,elements);
      }
      std::fprintf(stderr,"[sam.zn_group_split] direct=1 parent_factor_materializations=0 tile=%zu frame=%zu output_owner_elements_max=%.0Lf output_owner_elements_mean=%.9Lg output_owner_imbalance=%.9Lg session_builds=%zu session_hits=%zu\n",
          consumer.options.tile,consumer.options.frame_elements,maximum,total/s.logical_size(),
          total?maximum*s.logical_size()/total:0,context?context->session_builds:0,context?context->session_hits:0);std::fflush(stderr);
    }
  }
  return out;
}
}  // namespace sam::platform
