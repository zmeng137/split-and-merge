#include "platform/scalapack_zn_moments.h"
#include "platform/scalapack_zn_moment_panel.h"
#include "platform/scalapack_zn_moment_team.h"
#include "platform/mpi_native_tensor_runtime.h"
#include "platform/mpi_uint64_sequence_agreement.h"
#include "local/local_errors.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <cstdlib>
#include <string>

// Ordinary LP64 BLAS, the same ABI used by local/complex_gemm_backend.cc.
extern "C" void zgemm_(const char*, const char*, const int*, const int*, const int*,
    const sam::Complex*, const sam::Complex*, const int*, const sam::Complex*,
    const int*, const sam::Complex*, sam::Complex*, const int*);

namespace sam::platform {
namespace {
using S=std::size_t;using U=std::uint64_t;using N=ScalapackComplex128;
void Require(bool ok,const char* message){if(!ok)throw local::LocalInputError(message);}
void Mpi(int status){if(status!=MPI_SUCCESS)throw local::InternalFault("Zn moments MPI failed");}
S Mul(S a,S b){return local::CheckedMultiply({a,b});}
S Add(S a,S b){return local::CheckedAdd({a,b});}
U Bits(double x){U bits=0;static_assert(sizeof(bits)==sizeof(x));std::memcpy(&bits,&x,sizeof(x));return bits;}
template<class F>void Phase(MPI_Comm comm,F action){
  int category=0,global=0;
  const auto report=[&](int c,const char* why)noexcept{
    category=c;int rank=-1;(void)MPI_Comm_rank(comm,&rank);
    std::fprintf(stderr,"[sam.zn_moments] member_rank=%d category=%d reason=%.400s\n",rank,c,why);std::fflush(stderr);
  };
  try{action();}
  catch(const std::bad_alloc& e){report(1,e.what());}
  catch(const local::ResourceLimit& e){report(1,e.what());}
  catch(const std::invalid_argument& e){report(2,e.what());}
  catch(const local::NumericalFailure& e){report(3,e.what());}
  catch(const std::exception& e){report(4,e.what());}
  catch(...){report(4,"unknown exception");}
  Mpi(MPI_Allreduce(&category,&global,1,MPI_INT,MPI_MAX,comm));
  if(global==1)throw local::ResourceLimit("Zn moments memory admission failed on a member");
  if(global==2)throw local::LocalInputError("Zn moments input rejected on a member");
  if(global==3)throw local::NumericalFailure("Zn moments numerical validation failed on a member");
  if(global)throw local::InternalFault("Zn moments preparation failed on a member");
}
template<class F>void Agree(MPI_Comm comm,S count,F value){
  bool same=false;Mpi(detail::AllreduceUint64SequenceAgreement(comm,count,value,&same));
  Require(same,"Zn moments metadata or physical weights differ across members");
}
void AgreeView(MPI_Comm comm,const NativeGemmMatrixView& v){
  const std::array<U,7> fields{v.global_shape[0],v.global_shape[1],v.shape[0],v.shape[1],v.origin[0],v.origin[1],v.tile};
  Agree(comm,fields.size(),[&](S i){return fields[i];});
}
void Validate(const ScalapackNativeGemm& s,const NativeGemmMatrixView& v,std::array<S,2> shape){
  if(!shape[0]||!shape[1]){
    Require(shape==std::array<S,2>{0,0}&&v.shape==shape&&v.global_shape==shape&&
      v.origin==shape&&!v.data&&!v.storage_elements&&!v.leading_dimension&&!v.tile&&
      !v.lifetime&&!v.lease&&!v.grid_identity,"Zn empty moment charge requires default views");return;
  }
  Require(v.shape==shape&&v.global_shape==shape&&v.origin==std::array<S,2>{0,0},"Zn native matrix shape/order mismatch");
  Require(v.tile&&v.tile<=static_cast<S>(std::numeric_limits<int>::max())&&
    v.grid_identity==s.grid_identity(),"Zn moment matrix grid/tile differs");
  Require(v.lifetime&&v.lease&&v.lease->BelongsTo(s.ledger()),"Zn moment matrix storage lifetime/lease missing");
  Require(Mul(v.storage_elements,sizeof(N))<=v.lease->bytes(),"Zn moment matrix exceeds ledger charge");
  for(S d:shape)Require(d<=static_cast<S>(std::numeric_limits<int>::max()),"Zn moment shape exceeds LP64");
  const auto l=s.LocalLayout(shape,v.tile);
  Require(v.leading_dimension>=l.leading_dimension&&v.leading_dimension<=static_cast<S>(std::numeric_limits<int>::max()),"Zn moment LLD invalid");
  const S count=l.local_elements?Mul(v.leading_dimension,l.local_columns):0;
  Require(v.storage_elements>=count&&(!v.storage_elements||v.data),"Zn moment local storage missing");
  Require(!v.data||reinterpret_cast<std::uintptr_t>(v.data)%alignof(N)==0,"Zn moment data misaligned");
}
struct Storage{
  std::shared_ptr<const local::MemoryReservation> lease;
  std::unique_ptr<N[]> values;
};
NativeGemmMatrixView Allocate(const ScalapackNativeGemm& s,std::array<S,2> shape,S tile,bool workspace){
  const auto l=s.LocalLayout(shape,tile);const S count=std::max<S>(1,l.storage_elements);
  auto lease=std::make_shared<local::MemoryReservation>(workspace?
    s.ledger()->ReserveWorkspace(Mul(count,sizeof(N))):s.ledger()->ReserveResident(Mul(count,sizeof(N))));
  auto storage=std::make_shared<Storage>();storage->lease=lease;storage->values=std::make_unique<N[]>(count);
  return {storage->values.get(),count,l.leading_dimension,shape,{0,0},shape,tile,storage,lease,s.grid_identity()};
}
void AllocateEnvironment(const ScalapackNativeGemm& s,const std::vector<S>& dims,S tile,
                         NativeZnMomentEnvironment& out){
  const S n=dims.size();
  out.metadata_lease=std::make_shared<local::MemoryReservation>(s.ledger()->ReserveResident(
    Mul(n,sizeof(S)+sizeof(std::array<NativeGemmMatrixView,3>))));
  out.bond_dimensions=dims;out.moments.resize(n);
  Require(out.bond_dimensions.capacity()==n&&out.moments.capacity()==n,"Zn environment metadata capacity exceeds charge");
  for(S q=0;q<n;++q)if(dims[q])for(auto& v:out.moments[q])v=Allocate(s,{dims[q],dims[q]},tile,false);
}
void ValidateEnvironment(const ScalapackNativeGemm& s,const NativeZnMomentEnvironment& e){
  Require(!e.bond_dimensions.empty()&&e.moments.size()==e.bond_dimensions.size(),"Zn environment charge count invalid");
  for(S q=0;q<e.bond_dimensions.size();++q)for(const auto& v:e.moments[q])
    Validate(s,v,{e.bond_dimensions[q],e.bond_dimensions[q]});
}
void AgreeEnvironment(const ScalapackNativeGemm& s,const NativeZnMomentEnvironment& e){
  const auto comm=s.borrowed_communicator();
  Agree(comm,e.bond_dimensions.size(),[&](S q){return static_cast<U>(e.bond_dimensions[q]);});
  for(const auto& triple:e.moments)for(const auto& v:triple)AgreeView(comm,v);
}

// For small sectors, pack just the nonempty charge blocks plus the neutral
// environments. Never form a tensor containing forbidden charge coordinates.
struct CompactPlan {
  std::array<S,symmetry::ZnColumnBasis::kMaxRows> left{},right{};
  S input=0,output=0,temporary=0,second=0,total=0;
};
bool PlanCompact(const symmetry::ZnTensorLayout& layout,S limit_bytes,bool canonical,CompactPlan& plan){
  const S limit=limit_bytes/sizeof(Complex);
  if(!limit||layout.order()>plan.left.size()||layout.elements()>limit)return false;
  plan.input=layout.elements();
  for(S q=0;q<layout.order();++q){
    const S l=layout.left().multiplicity(q),r=layout.right().multiplicity(q);
    plan.left[q]=plan.input;plan.right[q]=plan.output;
    if((l&&l>(limit-plan.input)/3/l)||(r&&r>(limit-plan.output)/3/r))return false;
    plan.input=Add(plan.input,Mul(3,Mul(l,l)));
    plan.output=Add(plan.output,Mul(3,Mul(r,r)));
  }
  for(const auto& b:layout.blocks()){
    plan.temporary=std::max(plan.temporary,Mul(b.left_size,b.right_size));
    if(!canonical)plan.second=std::max(plan.second,Mul(b.right_size,b.right_size));
  }
  if(canonical)plan.second=plan.temporary;
  for(S count:{plan.input,plan.output,plan.temporary,plan.second}){
    if(count>limit-plan.total)return false;
    plan.total=Add(plan.total,count);
  }
  // Both payload collectives use two MPI_DOUBLE per complex element.
  return plan.total&&plan.total<=static_cast<S>(std::numeric_limits<int>::max()/2);
}

template<class F>void VisitOwned(const ScalapackNativeGemm& s,const NativeGemmMatrixView& v,F visit){
  const auto l=s.LocalLayout(v.shape,v.tile);
  const auto grid=s.grid();
  for(S j=0;j<l.local_columns;++j){
    const S col=(j/v.tile*grid[1]+l.process_column)*v.tile+j%v.tile;
    for(S i=0;i<l.local_rows;++i){
      const S row=(i/v.tile*grid[0]+l.process_row)*v.tile+i%v.tile;
      visit(row+v.shape[0]*col,v.data[i+v.leading_dimension*j]);
    }
  }
}
void PackMatrix(const ScalapackNativeGemm& s,const NativeGemmMatrixView& view,Complex* dest){
  VisitOwned(s,view,[&](S i,const N& z){
    Require(std::isfinite(z.real)&&std::isfinite(z.imag),"Zn moment nonfinite input");
    dest[i]={z.real,z.imag};
  });
}
void SumComplex(MPI_Comm comm,Complex* buffer,S count){
  // std::complex<double> arrays have the standard interleaved double layout.
  Mpi(MPI_Allreduce(MPI_IN_PLACE,reinterpret_cast<double*>(buffer),
      static_cast<int>(2*count),MPI_DOUBLE,MPI_SUM,comm));
}

#include "platform/scalapack_zn_moment_kernel.inc"

using PhysicalMomentKernel=decltype(&AccumulatePhysicalMoment);

template<class Offsets>
void InstallCanonicalNorm(Complex* accum,const std::vector<S>& dimensions,const Offsets& offsets){
  // Workers leave the norm channel zero. Install one identity in each replica
  // after the SUM, including sectors that span many physical terms/workers.
  for(S q=0;q<dimensions.size();++q){
    const S d=dimensions[q];
    for(S i=0;i<d;++i)accum[offsets[q]+i+i*d]={1,0};
  }
}

template<class Offsets>
void FinishLocalMoments(const ScalapackNativeGemm& s,Complex* accum,S count,
    const Offsets& offsets,U local_calls,NativeZnMomentEnvironment& out,
    const std::function<void()>& complete){
  const auto comm=s.borrowed_communicator();
  auto& stats=out.statistics;
  {
    const native_runtime::Measure timer(&stats.reduction_seconds);
    SumComplex(comm,accum,count);
    ++stats.result_reductions;
    stats.reduction_payload_bytes+=Mul(count,sizeof(Complex));
    Mpi(MPI_Allreduce(&local_calls,&out.gemm_calls,1,MPI_UINT64_T,MPI_SUM,comm));
  }
  stats.local_gemm_calls=out.gemm_calls;
  stats.member_gemm_calls=local_calls;
  Phase(comm,[&]{
    if(stats.canonical_prefix_used)InstallCanonicalNorm(accum,out.bond_dimensions,offsets);
    for(S q=0;q<out.bond_dimensions.size();++q){
      const S d=out.bond_dimensions[q];
      if(d)for(S c=0;c<3;++c){
        const Complex* const values=accum+offsets[q]+c*d*d;
        VisitOwned(s,out.moments[q][c],[&](S i,N& z){
          if(!std::isfinite(values[i].real())||!std::isfinite(values[i].imag()))
            throw local::NumericalFailure("Zn local moment nonfinite output");
          z={values[i].real(),values[i].imag()};
        });
      }
    }
    if(complete)complete();
  });
}

bool AdvanceCompact(const ScalapackNativeGemm& s,const symmetry::ZnTensorLayout& layout,
    const std::vector<NativeGemmMatrixView>& tensors,const std::vector<std::vector<double>>& weights,
    const NativeZnMomentEnvironment& left,const CompactPlan& plan,NativeZnMomentEnvironment& out,
    const std::function<void()>& complete){
  const auto comm=s.borrowed_communicator();
  std::optional<local::MemoryReservation> lease;
  std::unique_ptr<Complex[]> payload;
  int ready=0,all_ready=0;
  try{
    lease.emplace(s.ledger()->ReserveWorkspace(Add(Mul(plan.total,sizeof(Complex)),s.safety_reserve_bytes())));
    payload=std::make_unique<Complex[]>(plan.total);
    ready=1;
  }catch(const local::ResourceLimit&){}catch(const std::bad_alloc&){}
  Mpi(MPI_Allreduce(&ready,&all_ready,1,MPI_INT,MPI_MIN,comm));
  if(!all_ready)return false; // The ordinary distributed contraction may still fit.

  auto& stats=out.statistics;
  stats.path=NativeZnMomentPath::kCompact;
  stats.canonical_prefix_used=stats.canonical_prefix_requested&&!tensors.empty();
  const PhysicalMomentKernel kernel=stats.canonical_prefix_used?
      AccumulateCanonicalPhysicalMoment:AccumulatePhysicalMoment;
  const S calls_per_term=stats.canonical_prefix_used?4:6;
  stats.admitted_workspace_bytes=lease->bytes();
  Complex* const input=payload.get();
  Complex* const accum=input+plan.input;
  Complex* const temporary=accum+plan.output;
  Complex* const second=temporary+plan.temporary;
  Phase(comm,[&]{
    const native_runtime::Measure timer(&stats.pack_seconds);
    for(S b=0;b<tensors.size();++b)PackMatrix(s,tensors[b],input+layout.blocks()[b].offset);
    for(S q=0;q<layout.order();++q){
      const S d=left.bond_dimensions[q];
      if(d)for(S c=0;c<3;++c)PackMatrix(s,left.moments[q][c],input+plan.left[q]+c*d*d);
    }
  });
  // Exactly one member owns each addressed input value. Empty owners added zero.
  {
    const native_runtime::Measure timer(&stats.reduction_seconds);
    SumComplex(comm,input,plan.input);
    ++stats.environment_reductions;
    stats.reduction_payload_bytes+=Mul(plan.input,sizeof(Complex));
  }
  const S rank=s.logical_rank(),ranks=s.logical_size();
  U local_calls=0;
  Phase(comm,[&]{
    const native_runtime::Measure timer(&stats.local_gemm_seconds);
    S first_physical=0;
    for(const auto& b:layout.blocks()){
      const S lda=b.left_size*b.physical_size;
      const S start=(rank+ranks-first_physical%ranks)%ranks;
      for(S p=start;p<b.physical_size;p+=ranks){
        kernel(b,lda,weights[b.physical_charge][p],
            input+b.offset+p*b.left_size,input+plan.left[b.left_charge],
            accum+plan.right[b.right_charge],temporary,second);
        local_calls+=calls_per_term;
      }
      first_physical+=b.physical_size;
    }
  });
  stats.worker_ranks=std::min<S>(ranks,stats.physical_terms);
  stats.worker_groups=stats.worker_ranks;stats.actual_compute_ranks=stats.worker_ranks;
  stats.active_worker=local_calls!=0;
  FinishLocalMoments(s,accum,plan.output,plan.right,local_calls,out,complete);
  return true;
}

#include "platform/scalapack_zn_moment_stream.inc"
}  // namespace

NativeZnMomentEnvironment InitializeScalapackZnMoments(const ScalapackNativeGemm& s,
    const symmetry::ZnChargeSpace& boundary,S tile){
  const auto comm=s.borrowed_communicator();
  const std::array<U,8> first{0,boundary.order(),tile,0,0,0,0,0};
  Agree(comm,first.size(),[&](S i){return first[i];});
  Phase(comm,[&]{Require(boundary.dimension()==1&&tile&&tile<=static_cast<S>(std::numeric_limits<int>::max()),
    "Zn moments require a singleton open boundary and valid tile");});
  Agree(comm,boundary.order(),[&](S q){return static_cast<U>(boundary.multiplicity(q));});
  NativeZnMomentEnvironment out;
  Phase(comm,[&]{
    AllocateEnvironment(s,boundary.multiplicities(),tile,out);
    for(S q=0;q<boundary.order();++q)if(boundary.multiplicity(q)){
      const auto l=s.LocalLayout({1,1},tile);if(l.local_rows&&l.local_columns)out.moments[q][0].data[0]={1,0};
    }
  });
  return out;
}

NativeZnMomentEnvironment AdvanceScalapackZnMoments(const ScalapackNativeGemm& s,
    const symmetry::ZnTensorLayout& layout,const std::vector<NativeGemmMatrixView>& tensors,
    const std::vector<std::vector<double>>& weights,const NativeZnMomentEnvironment& left,S tile){
  return AdvanceScalapackZnMoments(s,layout,tensors,weights,left,tile,NativeZnMomentOptions{});
}

NativeZnMomentEnvironment AdvanceScalapackZnMoments(const ScalapackNativeGemm& s,
    const symmetry::ZnTensorLayout& layout,const std::vector<NativeGemmMatrixView>& tensors,
    const std::vector<std::vector<double>>& weights,const NativeZnMomentEnvironment& left,S tile,S compact_limit_bytes){
  return AdvanceScalapackZnMoments(s,layout,tensors,weights,left,tile,
      NativeZnMomentOptions{compact_limit_bytes,0,0});
}

namespace {
NativeZnMomentEnvironment AdvanceMomentsImpl(const ScalapackNativeGemm& s,
    const symmetry::ZnTensorLayout& layout,const std::vector<NativeGemmMatrixView>& tensors,
    const std::vector<std::vector<double>>& weights,const NativeZnMomentEnvironment& left,S tile,
    const NativeZnMomentOptions& options,MomentWorkspace& work,bool retain_cache,
    S left_canonical_prefix,S sites_advanced,
    const NativeZnMomentProgressObserver& observer){
  const auto comm=s.borrowed_communicator();const S n=layout.order();
  NativeZnMomentEnvironment out;
  MomentProgress progress{observer,out.statistics};
  out.statistics.world_ranks=s.logical_size();
  out.statistics.left_canonical_prefix=left_canonical_prefix;
  out.statistics.canonical_prefix_requested=sites_advanced<left_canonical_prefix;
  const std::array<U,18> first{1,n,layout.blocks().size(),tensors.size(),weights.size(),
      left.moments.size(),tile,options.compact_limit_bytes,options.streamed_limit_bytes,options.max_batch_terms,
      options.max_workers,U(options.reuse_environment),U(retain_cache),U(bool(observer)),
      left_canonical_prefix,sites_advanced,U(options.parallel_route_mapping),options.max_team_ranks};
  Agree(comm,first.size(),[&](S i){return first[i];});
  S call_bound=0;
  Phase(comm,[&]{
    progress.Emit("begin",0,true);
    Require(options.max_team_ranks>0,"Zn moment max_team_ranks must be positive");
    Require(tile&&tile<=static_cast<S>(std::numeric_limits<int>::max()),"Zn moment output tile invalid");
    Require(tensors.size()==layout.blocks().size()&&weights.size()==n,"Zn moment tensor/weight count invalid");
    Require(left.bond_dimensions==layout.left().multiplicities(),"Zn left environment bond differs from tensor layout");
    ValidateEnvironment(s,left);
    for(S q=0;q<n;++q){
      Require(weights[q].size()==layout.physical().multiplicity(q),"Zn physical weight count differs");
      for(double m:weights[q])Require(std::isfinite(m)&&std::isfinite(2*m)&&std::isfinite(m*m),"Zn total-Z weight or square nonfinite");
    }
    for(S b=0;b<tensors.size();++b){const auto& t=layout.blocks()[b];
      Validate(s,tensors[b],{Mul(t.left_size,t.physical_size),t.right_size});
      call_bound=Add(call_bound,Mul(t.physical_size,9));
    }
  });
  // Agree all dimensions before any length-dependent physical-weight loop.
  for(S q=0;q<n;++q){
    const std::array<U,3> dims{layout.left().multiplicity(q),layout.physical().multiplicity(q),layout.right().multiplicity(q)};
    Agree(comm,dims.size(),[&](S i){return dims[i];});
  }
  for(S q=0;q<n;++q)Agree(comm,weights[q].size(),[&](S p){return Bits(weights[q][p]);});
  for(S b=0;b<tensors.size();++b){
    const auto& t=layout.blocks()[b];
    const std::array<U,8> fields{t.left_charge,t.physical_charge,t.right_charge,t.left_size,t.physical_size,t.right_size,t.offset,t.elements};
    Agree(comm,fields.size(),[&](S i){return fields[i];});AgreeView(comm,tensors[b]);
  }
  AgreeEnvironment(s,left);
  std::optional<local::MemoryReservation> flush_headroom;
  try{
    Phase(comm,[&]{
      // Keep enough route space to evict the lazy replica even when the next
      // destination itself would otherwise consume the last total-budget bytes.
      if(work.valid&&!work.materialized)
        flush_headroom.emplace(s.ledger()->ReserveWorkspace(RouteBytes(s.logical_size(),1,Add(s.logical_size(),1))));
      AllocateEnvironment(s,layout.right().multiplicities(),tile,out);
    });
    flush_headroom.reset();
  }catch(const local::ResourceLimit&){
    flush_headroom.reset();
    if(!work.valid)throw;
    // Allocation can fail on only one member. Phase makes that failure
    // collective; release partial outputs everywhere before evicting the
    // optional cache and retrying the necessary distributed destination.
    {
      NativeZnMomentEnvironment partial;
      partial.metadata_lease=std::move(out.metadata_lease);
      partial.bond_dimensions.swap(out.bond_dimensions);
      partial.moments.swap(out.moments);
    }
    FlushEnvironment(s,left,work,out.statistics);
    Phase(comm,[&]{AllocateEnvironment(s,layout.right().multiplicities(),tile,out);});
  }
  out.statistics.physical_terms=call_bound/9;
  CompactPlan compact;
  if(PlanCompact(layout,options.compact_limit_bytes,out.statistics.canonical_prefix_requested,compact)){
    FlushEnvironment(s,left,work,out.statistics);
    if(AdvanceCompact(s,layout,tensors,weights,left,compact,out,[&]{
      out.statistics.total_seconds=MPI_Wtime()-progress.started;
      progress.Emit("end",out.statistics.physical_terms,true);
    }))return out;
  }
  if(AdvanceStreamed(s,layout,tensors,weights,left,options,out,work,retain_cache,progress))return out;
  FlushEnvironment(s,left,work,out.statistics);
  out.statistics.worker_ranks=s.logical_size();out.statistics.active_worker=true;
  ScopedNativeGemmStatisticsCapture capture(&out.statistics.distributed_gemm);
  bool reuse_gram=true;
  Phase(comm,[&]{if(const char* x=std::getenv("SAM_ZN_MOMENT_REUSE")){
    const std::string value(x);Require(value=="0"||value=="1","SAM_ZN_MOMENT_REUSE must be 0 or 1");
    reuse_gram=value=="1";
  }progress.Emit("native_gemm",0,true);});
  Agree(comm,1,[&](S){return U(reuse_gram);});
  S completed_terms=0;
  for(S b=0;b<tensors.size();++b){
    const auto& block=layout.blocks()[b];NativeGemmMatrixView temporary,gram;
    Phase(comm,[&]{temporary=Allocate(s,{block.left_size,block.right_size},tile,true);
      progress.Emit("native_gemm",completed_terms);});
    // One A* E A serves every target moment. Admission is collective; use
    // the original path when the extra distributed square does not fit.
    int ready=0,all_ready=0;
    if(reuse_gram){
      try{gram=Allocate(s,{block.right_size,block.right_size},tile,true);ready=1;}
      catch(const local::ResourceLimit&){}catch(const std::bad_alloc&){}
      Mpi(MPI_Allreduce(&ready,&all_ready,1,MPI_INT,MPI_MIN,comm));
      if(!all_ready)gram={};
    }
    for(S p=0;p<block.physical_size;++p){
      // A_p remains a submatrix of the actual distributed block allocation.
      auto a=tensors[b];a.origin={Mul(p,block.left_size),0};a.shape={block.left_size,block.right_size};
      const double m=weights[block.physical_charge][p];
      const auto coefficient=MomentCoefficients(m);
      for(S source=0;source<3;++source){
        s.Multiply(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,
          {1,0},left.moments[block.left_charge][source],a,{0,0},temporary);
        out.gemm_calls=Add(out.gemm_calls,1);
        if(all_ready){
          s.Multiply(NativeGemmOperation::kConjugateTranspose,NativeGemmOperation::kNoTranspose,
            {1,0},a,temporary,{0,0},gram);
          out.gemm_calls=Add(out.gemm_calls,1);
          const auto l=s.LocalLayout(gram.shape,tile);
          Phase(comm,[&]{
            for(S target=source;target<3;++target)if(coefficient[source][target]!=0){
              auto& v=out.moments[block.right_charge][target];const double weight=coefficient[source][target];
              for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i){
                const auto z=gram.data[i+gram.leading_dimension*j];auto& y=v.data[i+v.leading_dimension*j];
                y.real+=weight*z.real;y.imag+=weight*z.imag;
                if(!std::isfinite(y.real)||!std::isfinite(y.imag))
                  throw local::NumericalFailure("Zn reused moment Gram produced nonfinite values");
              }
            }
            progress.Emit("native_gemm",completed_terms+p+(source==2?1:0));
          });
          continue;
        }
        for(S target=source;target<3;++target)if(coefficient[source][target]!=0){
          s.Multiply(NativeGemmOperation::kConjugateTranspose,NativeGemmOperation::kNoTranspose,
            {coefficient[source][target],0},a,temporary,{1,0},out.moments[block.right_charge][target]);
          out.gemm_calls=Add(out.gemm_calls,1);
        }
      }
      // This branch has no inner preparation Phase. Keep logging local and
      // defer any callback exception to the next existing coordinated Phase.
      if(!all_ready)progress.ObserveLocal("native_gemm",completed_terms+p+1);
    }
    completed_terms=Add(completed_terms,block.physical_size);
  }
  out.statistics.distributed_gemm_calls=out.gemm_calls;
  out.statistics.member_gemm_calls=out.gemm_calls;
  out.statistics.actual_compute_ranks=out.gemm_calls?s.logical_size():0;
  Phase(comm,[&]{
    Require(out.gemm_calls<=call_bound,"Zn moment GEMM count exceeds admitted bound");
    out.statistics.total_seconds=MPI_Wtime()-progress.started;
    progress.Emit("end",completed_terms,true);
  });
  return out;
}
} // namespace

NativeZnMomentEnvironment AdvanceScalapackZnMoments(const ScalapackNativeGemm& s,
    const symmetry::ZnTensorLayout& layout,const std::vector<NativeGemmMatrixView>& tensors,
    const std::vector<std::vector<double>>& weights,const NativeZnMomentEnvironment& left,S tile,
    const NativeZnMomentOptions& options){
  MomentWorkspace work;
  return AdvanceMomentsImpl(s,layout,tensors,weights,left,tile,options,work,false,0,0,{});
}

namespace {
NativeZnMoments FinalizeMomentsImpl(const ScalapackNativeGemm& s,
    const NativeZnMomentEnvironment& e,S sites,double tolerance,S left_canonical_prefix,S sites_advanced){
  const auto comm=s.borrowed_communicator();
  const std::array<U,8> first{2,e.bond_dimensions.size(),e.moments.size(),sites,Bits(tolerance),
      left_canonical_prefix,sites_advanced,0};
  Agree(comm,first.size(),[&](S i){return first[i];});
  S active=0;
  Phase(comm,[&]{
    Require(sites&&std::isfinite(tolerance)&&tolerance>=0,"Zn terminal sites/tolerance invalid");
    Require(left_canonical_prefix<=sites_advanced,"Zn left-canonical prefix exceeds completed advances");
    ValidateEnvironment(s,e);S dimension=0;
    for(S q=0;q<e.bond_dimensions.size();++q){dimension=Add(dimension,e.bond_dimensions[q]);if(e.bond_dimensions[q])active=q;}
    Require(dimension==1,"Zn terminal environment must be a singleton boundary, not a bond trace");
  });
  AgreeEnvironment(s,e);
  std::array<double,6> raw{};
  Phase(comm,[&]{
    for(S c=0;c<3;++c){const auto& v=e.moments[active][c];const auto l=s.LocalLayout({1,1},v.tile);
      if(l.local_rows&&l.local_columns){const auto z=v.data[0];
        if(!std::isfinite(z.real)||!std::isfinite(z.imag))throw local::NumericalFailure("Zn terminal scalar nonfinite");
        raw[2*c]=z.real;raw[2*c+1]=z.imag;
      }
    }
  });
  Mpi(MPI_Allreduce(MPI_IN_PLACE,raw.data(),static_cast<int>(raw.size()),MPI_DOUBLE,MPI_SUM,comm));
  NativeZnMoments out;
  Phase(comm,[&]{
    for(double x:raw)if(!std::isfinite(x))throw local::NumericalFailure("Zn terminal reduction nonfinite");
    if(raw[0]<=0)throw local::NumericalFailure("Zn terminal norm is nonpositive");
    const long double norm=raw[0],count=sites;
    const std::array<long double,3> scales{norm,norm*count,norm*count*count};
    for(S c=0;c<3;++c){
      if(!std::isfinite(scales[c])||scales[c]<=0)throw local::NumericalFailure("Zn terminal normalization scale out of range");
      const long double residual=std::fabs(static_cast<long double>(raw[2*c+1]))/scales[c];
      if(!std::isfinite(residual)||residual>tolerance)throw local::NumericalFailure("Zn terminal imaginary residual exceeds tolerance");
      out.imaginary_relative_residual[c]=static_cast<double>(residual);
    }
    out.norm2=raw[0];out.mz=static_cast<double>(static_cast<long double>(raw[2])/scales[1]);
    out.mz2=static_cast<double>(static_cast<long double>(raw[4])/scales[2]);
    if(!std::isfinite(out.mz)||!std::isfinite(out.mz2))throw local::NumericalFailure("Zn normalized moments nonfinite");
  });
  return out;
}
}  // namespace

NativeZnMoments FinalizeScalapackZnMoments(const ScalapackNativeGemm& s,
    const NativeZnMomentEnvironment& e,S sites,double tolerance){
  return FinalizeMomentsImpl(s,e,sites,tolerance,0,0);
}

struct NativeZnMomentSweep::Impl {
  std::optional<local::MemoryReservation> lease;
  const ScalapackNativeGemm* session;
  S tile,left_canonical_prefix,sites_advanced=0;
  bool failed=false;
  NativeZnMomentOptions options;
  NativeZnMomentEnvironment environment;
  MomentWorkspace work;
  Impl(const ScalapackNativeGemm& s,S t,NativeZnMomentOptions o,S prefix)
      :session(&s),tile(t),left_canonical_prefix(prefix),options(o){}
};

NativeZnMomentSweep::NativeZnMomentSweep(const ScalapackNativeGemm& s,
    const symmetry::ZnChargeSpace& boundary,S tile,NativeZnMomentOptions options,S left_canonical_prefix){
  Phase(s.borrowed_communicator(),[&]{
    auto lease=s.ledger()->ReserveWorkspace(sizeof(Impl));
    impl_=std::make_unique<Impl>(s,tile,options,left_canonical_prefix);impl_->lease.emplace(std::move(lease));
  });
  impl_->environment=InitializeScalapackZnMoments(s,boundary,tile);
}
NativeZnMomentSweep::~NativeZnMomentSweep()=default;
NativeZnMomentStatistics NativeZnMomentSweep::Advance(const symmetry::ZnTensorLayout& layout,
    const std::vector<NativeGemmMatrixView>& tensors,const std::vector<std::vector<double>>& weights,
    const NativeZnMomentProgressObserver& observer){
  auto& p=*impl_;
  Require(!p.failed,"Zn moment sweep unusable after a failed advance");
  try{
    p.environment=AdvanceMomentsImpl(*p.session,layout,tensors,weights,p.environment,p.tile,
        p.options,p.work,true,p.left_canonical_prefix,p.sites_advanced,observer);
  }catch(...){p.failed=true;throw;}
  ++p.sites_advanced;
  return p.environment.statistics;
}
NativeZnMoments NativeZnMomentSweep::Finalize(S sites,double tolerance){
  auto& p=*impl_;NativeZnMomentStatistics final_statistics;
  Require(!p.failed,"Zn moment sweep unusable after a failed advance");
  FlushEnvironment(*p.session,p.environment,p.work,final_statistics);
  return FinalizeMomentsImpl(*p.session,p.environment,sites,tolerance,p.left_canonical_prefix,p.sites_advanced);
}

}  // namespace sam::platform
