#include "native_operator_evolution.h"
#include "native_preparation_admission.h"
#include "symmetry/zn_projected_core_limits.h"
#include "core/sha256_stream.h"
#include "mps/native/mpi_native_tensor_runtime.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <optional>

namespace sam::mpo_measurement::inverse {
namespace {
namespace rt = p::native_runtime;
using rt::Require;
using local::CheckedAdd;
using local::CheckedMultiply;
using Tensor=p::NativeDistributedTensor;
using Layout=p::NativeTensorLayout;
using Team=p::ScalapackNativeGemm;
using Shape=std::array<S,2>;

bool Digest(const std::string& s) {
  return s.size()==64 && std::all_of(s.begin(),s.end(),[](char c){
    return (c>='0' && c<='9') || (c>='a' && c<='f');
  });
}
// Domain for team equality only. The physical identity supplied by the
// authenticated caller is included verbatim and is never synthesized here.
class CommandHash {
 public:
  void Bytes(const void* data,S length) {
    if(length>UINT64_MAX/8-used_) throw std::length_error("operator command too large for SHA256");
    used_+=length;
    hash_.Update(static_cast<const std::uint8_t*>(data),length);
  }
  void Number(std::uint64_t value) {Bytes(&value,sizeof(value));}
  void String(const std::string& value) {Number(value.size()); Bytes(value.data(),value.size());}
  sam::Sha256Digest Finish() {return hash_.Final();}
 private:
  sam::detail::Sha256State hash_;
  std::uint64_t used_=0;
};

void AgreeDigest(MPI_Comm comm,sam::Sha256Digest digest) {
  auto root=digest;
  rt::Mpi(MPI_Bcast(root.data(),int(root.size()),MPI_BYTE,0,comm));
  rt::Phase(comm,[&]{Require(root==digest,"inverse operator command differs across team");});
}

S MetadataBase(S n,bool track_factors) {
  // Each spin owns up to 8 axis/extent words in 3 vectors, its matrix/view
  // and layout, an order entry, plus allocator and shared-token bookkeeping.
  // Reserve another 64 transient six-axis layouts, gate arrays, route plans
  // and callback/stat structures for the deepest live merge/gate/QR/SVD path.
  constexpr S overhead=128;
  const S site=CheckedAdd({sizeof(Tensor),track_factors?sizeof(std::weak_ptr<const void>):0,9*sizeof(S),8*overhead});
  const S transient=64*(sizeof(Layout)+12*sizeof(S)+6*overhead)+
                    8*sizeof(Progress)+8*sizeof(Cut)+4096;
  return CheckedAdd({sizeof(OperatorChain),transient,CheckedMultiply({n,site})});
}
void CheckMetadata(const Team& team,S required,S cap) {
  if(required>cap) throw std::length_error("inverse metadata rank "+std::to_string(team.logical_rank())+
      " requires "+std::to_string(required)+" bytes, cap "+std::to_string(cap));
}

void Admit(const Team& s,const OperatorWindow& w,const EvolutionOptions& o,
                bool observer,bool visitor,OperatorChain& chain) {
  const auto comm=s.borrowed_communicator();
  const S sites=w.physical_order.size();
  std::optional<local::MemoryReservation> position_lease;
  std::vector<S> position;
  S position_bytes=0,base=0,persistent=0,minimum_route=0;
  rt::Agree(comm,bool(o.preparation));
  const PhaseLocation metadata{PreparationStage::Metadata,w.target_step,0,0,{sites,1},1};
  if(o.preparation)rt::Agree(comm,bool(o.preparation->run));
  if(o.preparation && o.preparation->run) {
    auto& run=*o.preparation->run;
    rt::Phase(comm,[&]{
      Require(run.attempt && !run.serial && !run.tile,"preparation attempt must be fresh");
      Require(run.lease && run.lease->BelongsTo(s.ledger()) && run.lease->kind()==local::MemoryKind::kResident &&
              run.lease->bytes()>=PreparationEvidenceBytes,"preparation evidence storage was not admitted");
      CommandHash owner;
      owner.String(w.program_sha256);owner.String(w.window_sha256);owner.String(w.query_id);
      owner.Number(w.source_step);owner.Number(w.target_step);
      run.owner=PreparationDigestWords(owner.Finish());run.layout=PreparationLayoutTag(s,o.tile);
      run.tile=o.tile;run.frame=o.frame_elements;run.factor=o.factor_workspace_bytes;run.route=o.route_workspace_bytes;
    });
    rt::Agree(comm,run.attempt);
    for(auto word:run.owner)rt::Agree(comm,word);
    for(auto word:run.layout)rt::Agree(comm,word);
    for(auto value:{run.frame,run.factor,run.route})rt::Agree(comm,value);
  }
  rt::Phase(comm,[&]{
    Require(s.ledger() && s.ledger()->available_headroom().available_total_bytes.has_value(),
            "inverse evolution requires a finite session total ledger");
    Require(sites && sites==w.logical_pauli.size() && w.source_step<=w.target_step &&
            w.target_step-w.source_step==w.reverse_layers.size(),"invalid inverse window geometry");
    Require(Digest(w.program_sha256) && Digest(w.window_sha256) && !w.query_id.empty(),
            "invalid inverse window identity");
    Require(o.tile && o.tile<=INT_MAX && o.frame_elements && o.factor_workspace_bytes &&
            o.factor_workspace_bytes!=std::numeric_limits<S>::max() &&
            o.route_workspace_bytes!=std::numeric_limits<S>::max(),"invalid inverse native options");
    const S frame_bound=CheckedAdd({p::NativeTensorRouteWorkspaceBytes(o.frame_elements,s.logical_size()),
                                   sizeof(p::NativeTensorRouteGeometry)});
    // ExchangedGate rounds a short frame up to a complete four-state orbit.
    // Its five integer peer arrays are separate from three 24-byte entries
    // and two size_t words per value. Panel tensors have native resident leases.
    const S gate_frame=CheckedAdd({CheckedMultiply({std::max<S>(4,o.frame_elements),72+2*sizeof(S)}),
                                   CheckedMultiply({s.logical_size(),5*sizeof(int)})});
    minimum_route=std::max(frame_bound,gate_frame);
    if(!o.preparation)Require(minimum_route<=o.route_workspace_bytes,"inverse route frame exceeds authority");
    rt::Int(CheckedMultiply({24,o.frame_elements,s.logical_size()}));
    base=MetadataBase(sites,o.preparation!=nullptr);
    position_bytes=CheckedAdd({CheckedMultiply({sites,sizeof(S)}),256});
  });
  CheckPreparationPhase(s,o.preparation,metadata,[&](PhaseDemand& d){
    d.Cap(minimum_route,o.route_workspace_bytes,PreparationLimit::Route);
    d.Cap(CheckedAdd({base,position_bytes}),o.metadata_limit_bytes_per_rank,PreparationLimit::Metadata);
    d.Moment(position_bytes,0);
  });
  rt::Phase(comm,[&]{
    CheckMetadata(s,CheckedAdd({base,position_bytes}),o.metadata_limit_bytes_per_rank);
    position_lease.emplace(s.ledger()->ReserveResident(position_bytes));
    position.assign(sites,sites);
    Require(position.capacity()==sites,"position map exceeds admission");
  });
  S cuts=0,command_bytes=0;
  sam::Sha256Digest digest{};
  rt::Phase(comm,[&]{
    CommandHash h;
    // Independently require the live command lease to cover the decoded owner.
    // Extra tables, I/O and allocator overhead remain a caller-side admission.
    if(o.preparation)command_bytes=CheckedAdd({sizeof(w),w.program_sha256.capacity()+1,
        w.window_sha256.capacity()+1,w.query_id.capacity()+1,
        CheckedMultiply({w.physical_order.capacity(),sizeof(S)}),
        CheckedMultiply({w.logical_pauli.capacity(),sizeof(unsigned)}),
        CheckedMultiply({w.reverse_layers.capacity(),sizeof(ReverseLayer)})});
    h.String(w.program_sha256);h.String(w.window_sha256);h.String(w.query_id);
    for(auto v:{w.source_step,w.target_step,sites,o.tile,o.frame_elements,
                o.factor_workspace_bytes,o.route_workspace_bytes}) h.Number(v);
    h.Number(observer);h.Number(visitor);
    h.Number(o.preparation && bool(o.preparation->needs_writer));
    for(S at=0;at<sites;++at) {
      const S logical=w.physical_order[at];
      Require(logical<sites && position[logical]==sites && w.logical_pauli[at]<4,
              "invalid inverse spin permutation or Pauli");
      position[logical]=at;
      h.Number(logical);h.Number(w.logical_pauli[at]);
    }
    S step=w.target_step;
    for(const auto& layer:w.reverse_layers) {
      Require(layer.step==--step && Digest(layer.physical_prefix_sha256),"invalid reverse layer provenance");
      h.Number(layer.step);h.String(layer.physical_prefix_sha256);h.Number(layer.gates.size());
      if(o.preparation)command_bytes=CheckedAdd({command_bytes,layer.physical_prefix_sha256.capacity()+1,
          CheckedMultiply({layer.gates.capacity(),sizeof(Gate)})});
      for(const auto& g:layer.gates) {
        const S arity=g.sites.size();
        if(o.preparation)command_bytes=CheckedAdd({command_bytes,CheckedMultiply({g.sites.capacity(),sizeof(S)}),
            CheckedMultiply({g.forward.capacity(),sizeof(C)})});
        Require(arity==1 || arity==2,"invalid inverse gate arity");
        h.Number(arity);
        for(S site:g.sites) {Require(site<sites,"inverse gate site outside chain");h.Number(site);}
        Require(g.forward.size()==(S(1)<<(2*arity)),"inverse gate matrix has wrong size");
        for(C z:g.forward) {
          Require(std::isfinite(z.real()) && std::isfinite(z.imag()),"inverse gate nonfinite");
          const double parts[]={z.real(),z.imag()}; h.Bytes(parts,sizeof(parts));
        }
        if(arity==2) {
          const S a=position[g.sites[0]],b=position[g.sites[1]];
          cuts=AddRoutingCuts(cuts,std::max(a,b)-std::min(a,b));
        }
      }
    }
    persistent=CheckedAdd({base,ReceiptBytes<Cut>(cuts)});
    chain.metadata_admission_bytes=CheckedAdd({persistent,position_bytes});
    digest=h.Finish();
  });
  AgreeDigest(comm,digest);
  CheckPreparationPhase(s,o.preparation,metadata,[&](PhaseDemand& d){
    Require(o.preparation->command && o.preparation->command->bytes()>=command_bytes,
            "decoded window exceeds its preparation command lease");
    d.Cap(chain.metadata_admission_bytes,o.metadata_limit_bytes_per_rank,PreparationLimit::Metadata);
    d.Moment(persistent,0); // position map already has its separate live lease
  });
  rt::Phase(comm,[&]{
    CheckMetadata(s,chain.metadata_admission_bytes,o.metadata_limit_bytes_per_rank);
    chain.metadata_lease=std::make_shared<local::MemoryReservation>(s.ledger()->ReserveResident(persistent));
    chain.spins.resize(sites);chain.order=w.physical_order;
    if(o.preparation) {
      chain.factor_backings.resize(sites);
      Require(chain.factor_backings.capacity()==sites,"factor witnesses exceed metadata admission");
    }
    Require(chain.spins.capacity()==sites && chain.order.capacity()==sites,"chain exceeds metadata admission");
    if(cuts) chain.cuts.reset(new Cut[cuts]);
    chain.cut_capacity=cuts;
  });
}

Layout SpinLayout(S left,S right,S tile,bool left_form) {
  rt::Int(CheckedMultiply({left_form ? left : right,4}));rt::Int(left_form ? right : left);
  if(left_form) return {{left,2,2,right},{0,1,2},{3},tile};
  return {{left,2,2,right},{0},{1,2,3},tile};
}
S FactorBytes(const Team& s,Shape dims,S tile) {
  return CheckedMultiply({std::max<S>(1,s.LocalLayout(dims,tile).storage_elements),sizeof(p::ScalapackComplex128)});
}
void RequireResidentRoom(const Team& s,S additional) {
  const auto room=s.ledger()->available_headroom();
  Require(additional<=room.available_resident_bytes && room.available_total_bytes &&
          additional<=*room.available_total_bytes,"insufficient live headroom for complete inverse factors");
}
template<class F> void Owned(const Team& s,const p::NativeGemmMatrixView& view,F fn) {
  const auto local=s.LocalLayout(view.global_shape,view.tile);
  Require(view.shape==view.global_shape && view.origin==Shape{0,0} && view.grid_identity==s.grid_identity(),
          "inverse factor requires a compact current-team descriptor");
  Require(view.leading_dimension>=local.local_rows &&
          (!local.local_columns || !local.local_rows ||
           CheckedAdd({CheckedMultiply({local.local_columns-1,view.leading_dimension}),local.local_rows})<=view.storage_elements),
          "invalid inverse local descriptor");
  const auto global=[&](S index,S process,S axis) {
    return CheckedAdd({CheckedMultiply({CheckedAdd({CheckedMultiply({index/view.tile,s.grid()[axis]}),process}),view.tile}),
                       index%view.tile});
  };
  for(S j=0;j<local.local_columns;++j) {
    const S col=global(j,local.process_column,1);
    for(S i=0;i<local.local_rows;++i) {
      const S row=global(i,local.process_row,0);
      Require(row<view.shape[0] && col<view.shape[1],"inverse local coordinate outside factor");
      fn(row,col,view.data[j*view.leading_dimension+i]);
    }
  }
}

class Evolution {
 public:
  Evolution(const Team& team,const EvolutionOptions& opts,const Observer& progress,OperatorChain& chain,
            S initial_step=0,S initial_gate=0)
    : s(team),o(opts),observer(progress),c(chain),comm(team.borrowed_communicator()),
      step(initial_step),gate(initial_gate) {}
  void Seed(const OperatorWindow& w) {
    Layout layout;
    rt::Phase(comm,[&]{layout=SpinLayout(1,1,o.tile,false);});
    for(S i=0;i<c.spins.size();++i) {
      CheckPreparationPhase(s,o.preparation,{PreparationStage::Seed,w.target_step,0,i,{1,4},1},
          [&](PhaseDemand& d){
            d.next_rectangle={1,4};d.fixed_workspace=s.safety_reserve_bytes();
            d.Moment(PreparationTensorBytes(s,d.next_rectangle,o.tile),d.fixed_workspace);
          });
      auto spin=p::AllocateScalapackNativeTensor(s,layout,comm);
      rt::Phase(comm,[&]{
        Owned(s,spin.matrix,[&](S,S column,p::ScalapackComplex128& v){
          const C z=NormalizedPauli(w.logical_pauli[c.order[i]],column/2,column%2);
          v={z.real(),z.imag()};
        });
      });
      c.spins[i]=std::move(spin);
    }
  }
  void RunGate(S step_id,S gate_id,const Gate& g) {
    step=step_id;gate=gate_id;
    const S first=Position(g.sites[0]);
    if(g.sites.size()==1) {
      auto& spin=c.spins[first];
      ApplyLegs(spin,g.forward,true,false,first);
      return;
    }
    const S second=Position(g.sites[1]),lo=std::min(first,second),hi=std::max(first,second);
    // Move lower-position endpoint to hi-1, keeping the supplied endpoint
    // order in the gate basis. Every physical SWAP also exchanges the labels.
    std::vector<C> swap;
    if(hi-lo>1) rt::Phase(comm,[&]{
      swap.assign(16,0.);
      for(S j=0;j<4;++j) swap[4*j+(j%2)*2+j/2]=1.;
    });
    for(S i=lo;i<hi-1;++i) Pair(i,swap,false,true);
    Pair(hi-1,g.forward,first>second,false);
    for(S i=hi-1;i>lo;--i) Pair(i-1,swap,false,true);
  }

  void MoveCenter(S target) {
    while(c.center!=target) {
      const bool qr=c.center<target;
      const S current=c.center,next=qr?current+1:current-1;
      auto& a=c.spins[current]; auto& b=c.spins[next];
      Layout input,neighbor,q_layout,product_layout;
      rt::Phase(comm,[&]{
        input=SpinLayout(a.layout.extents.front(),a.layout.extents.back(),o.tile,qr);
        neighbor=SpinLayout(b.layout.extents.front(),b.layout.extents.back(),o.tile,!qr);
      });
      Route(a,input,current);Route(b,neighbor,next);
      const auto dims=a.matrix.shape;
      const S k=std::min(dims[0],dims[1]);
      rt::Phase(comm,[&]{
        q_layout=SpinLayout(qr?a.layout.extents.front():k,qr?k:a.layout.extents.back(),o.tile,qr);
        product_layout=SpinLayout(qr?k:b.layout.extents.front(),qr?b.layout.extents.back():k,o.tile,!qr);
      });
      const auto stage=qr?"qr":"lq";
      const PhaseLocation where{qr?PreparationStage::Qr:PreparationStage::Lq,step,gate,current,dims,k};
      const auto operation=qr?p::NativeOrthogonalization::kQr:p::NativeOrthogonalization::kLq;
      const bool mirror=!qr && dims[0]==1 && dims[1]>1;
      if(o.preparation) {
        const S query=mirror?0:PreparationFactor(s,o.preparation,where,[&]{
          return p::QueryNativeQrLqWorkspace(s,dims,o.tile,operation);
        });
        CheckPreparationPhase(s,o.preparation,where,[&](PhaseDemand& d){
          const S triangular=FactorBytes(s,qr?Shape{k,dims[1]}:Shape{dims[0],k},o.tile);
          const auto qshape=p::NativeTensorMatrixShape(q_layout);
          const S compact=qshape==dims?0:FactorBytes(s,qshape,o.tile);
          const S product=PreparationTensorBytes(s,p::NativeTensorMatrixShape(product_layout),o.tile);
          const auto witness=current<c.factor_backings.size()?c.factor_backings[current]:std::weak_ptr<const void>{};
          const bool retires=PreparationInputRetires(a.matrix,witness);
          if(mirror) {
            PlanPreparationMirrorLq(d,s,dims,o.tile,o.factor_workspace_bytes,product,retires?a.matrix.lease->bytes():0);
            return;
          }
          d.queried_workspace=query;
          d.Cap(query,o.factor_workspace_bytes,PreparationLimit::Factor);
          d.Moment(triangular,CheckedAdd({query,s.safety_reserve_bytes()}));
          d.Moment(CheckedAdd({triangular,compact}),0);
          // The consumed input is still a live alias of Q when no copy occurs.
          // For a real copy only the current view's exclusive input can retire.
          const bool releases=compact && retires;
          const S released=releases?a.matrix.lease->bytes():0;
          const S additions=CheckedAdd({triangular,compact,product});
          d.Moment(additions>released?additions-released:0,s.safety_reserve_bytes());
        });
      }
      const auto start=Begin(stage,current,dims);
      auto f=PreparationFactor(s,o.preparation,where,[&]{
        return p::FactorizeScalapackNativeOrthogonalConsuming(s,a.matrix,operation,o.factor_workspace_bytes);
      });
      a={}; // q may still own this full input
      CompactFactor(f.q,qr?Shape{dims[0],k}:Shape{k,dims[1]},current);
      CheckPreparationPhase(s,o.preparation,{PreparationStage::Product,step,gate,next,dims,k},
          [&](PhaseDemand& d){d.Moment(PreparationTensorBytes(s,p::NativeTensorMatrixShape(product_layout),
              o.tile),s.safety_reserve_bytes());});
      auto product=p::AllocateScalapackNativeTensor(s,product_layout,comm);
      s.MultiplyBoundedNoTranspose(qr?f.triangular:b.matrix,qr?b.matrix:f.triangular,product.matrix);
      f.triangular={}; b={};
      End(stage,current,dims,start);
      a.matrix=f.q; a.layout=std::move(q_layout);
      b=std::move(product);
      if(current<c.factor_backings.size() && (mirror || p::NativeTensorMatrixShape(a.layout)!=dims))
        c.factor_backings[current]=a.matrix.lifetime;
      c.center=next;
    }
  }
 private:
  const Team& s; const EvolutionOptions& o; const Observer& observer; OperatorChain& c;
  MPI_Comm comm;
  S step=0,gate=0;
  void CompactFactor(p::NativeGemmMatrixView& factor,Shape keep,S at) {
    // The collective producer derives descriptor geometry from agreed inputs.
    // SVD also agrees the retained rank before selecting either prefix.
    if(factor.global_shape==keep && factor.shape==keep && factor.origin==Shape{0,0}) return;
    // The old allocation and the other factor remain live during a real copy.
    CheckPreparationPhase(s,o.preparation,{PreparationStage::Compact,step,gate,at,keep,std::min(keep[0],keep[1])},
        [&](PhaseDemand& d){if(factor.global_shape!=keep)d.Moment(FactorBytes(s,keep,factor.tile),0);});
    if(factor.global_shape!=keep)
      rt::Phase(comm,[&]{RequireResidentRoom(s,FactorBytes(s,keep,factor.tile));});
    p::CompactScalapackNativePrefix(s,factor,keep);
  }
  S Position(S site) const {return S(std::find(c.order.begin(),c.order.end(),site)-c.order.begin());}
  void Emit(const char* name,S position,Shape dims,bool complete,double seconds,const p::NativeTensorStatistics& stats) {
    if(observer) rt::Phase(comm,[&]{
      observer({step,gate,position,dims[0],dims[1],name,complete,seconds,s.logical_size(),
                s.ledger()->peak_total_bytes(),stats});
    });
  }
  double Begin(const char* name,S position,Shape dims) {
    Emit(name,position,dims,false,0.,{});return MPI_Wtime();
  }
  void End(const char* name,S position,Shape dims,double start,const p::NativeTensorStatistics& stats={}) {
    Emit(name,position,dims,true,MPI_Wtime()-start,stats);
  }
  void Route(Tensor& t,const Layout& next,S position) {
    p::NativeTensorStatistics stats{};
    const Shape dims=t.matrix.shape;
    CheckPreparationPhase(s,o.preparation,{PreparationStage::Route,step,gate,position,dims,t.layout.extents.back()},
        [&](PhaseDemand& d){PlanPreparationRoute(d,s,t.layout,next,o.frame_elements,o.route_workspace_bytes);});
    const auto start=Begin("route",position,dims);
    t=p::RedistributeScalapackNativeTensor(s,t,s,next,comm,o.frame_elements,&stats,{o.route_workspace_bytes});
    End("route",position,dims,start,stats);
  }
  void ApplyLegs(Tensor& t,const std::vector<C>& forward,bool single,bool reversed,S at) {
    std::pair<std::vector<C>,std::vector<C>> matrices;
    std::array<std::vector<S>,2> axes;
    rt::Phase(comm,[&]{
      matrices=ConjugationLegs(single?1:2,forward);
      if(single) axes={std::vector<S>{1},std::vector<S>{2}};
      else if(reversed) axes={std::vector<S>{3,1},std::vector<S>{4,2}};
      else axes={std::vector<S>{1,3},std::vector<S>{2,4}};
    });
    for(S leg=0;leg<2;++leg) {
      p::NativeTensorStatistics stats{};
      const auto dims=t.matrix.shape;
      const auto name=leg?"column":"row";
      const auto& matrix=leg?matrices.second:matrices.first;
      CheckPreparationPhase(s,o.preparation,{leg?PreparationStage::Column:PreparationStage::Row,step,gate,at,
          dims,t.layout.extents.back()},[&](PhaseDemand& d){
        PlanPreparationLeg(d,s,dims,o.tile,o.frame_elements,axes[leg].size(),
                           p::NativeTensorPhysicalGateIsDiagonal(matrix,axes[leg].size()));
      });
      const auto start=Begin(name,at,dims);
      t=p::ApplyScalapackNativeTensorGate(s,t,axes[leg],leg?matrices.second:matrices.first,t.layout,
                                         comm,o.frame_elements,&stats,nullptr);
      End(name,at,dims,start,stats);
    }
  }
  void Pair(S at,const std::vector<C>& forward,bool reversed,bool swap) {
    detail::MovePrivateCenter(s,c,at,o,observer,step,gate);
    auto& a=c.spins[at]; auto& b=c.spins[at+1];
    const S L=a.layout.extents.front(),D=a.layout.extents.back(),R=b.layout.extents.back();
    Layout split;
    Shape dims{};
    std::optional<local::MemoryReservation> ones_lease;
    std::vector<double> ones;
    rt::Phase(comm,[&]{
      Require(D==b.layout.extents.front() && c.cut_count<c.cut_capacity,"inverse pair bond/cut capacity mismatch");
      dims={CheckedMultiply({4,L}),CheckedMultiply({4,R})};rt::Int(dims[0]);rt::Int(dims[1]);
      split={{L,2,2,2,2,R},{0,1,2},{3,4,5},o.tile};
    });
    CheckPreparationPhase(s,o.preparation,{PreparationStage::Merge,step,gate,at,dims,D},[&](PhaseDemand& d){
      const auto left=SpinLayout(L,D,o.tile,true),right=SpinLayout(D,R,o.tile,false);
      const S connector=CheckedMultiply({D,sizeof(double)});
      const S left_copy=p::NativeTensorMatrixLayoutEquivalent(a.layout,left)?0:
          PreparationTensorBytes(s,{dims[0],D},o.tile);
      const S right_copy=p::NativeTensorMatrixLayoutEquivalent(b.layout,right)?0:
          PreparationTensorBytes(s,{D,dims[1]},o.tile);
      PlanPreparationRoute(d,s,a.layout,left,o.frame_elements,o.route_workspace_bytes,0,connector);
      PlanPreparationRoute(d,s,b.layout,right,o.frame_elements,o.route_workspace_bytes,left_copy,connector);
      // split is the canonical natural GEMM output, so its final route aliases.
      d.Moment(CheckedAdd({left_copy,right_copy,PreparationTensorBytes(s,dims,o.tile)}),
               CheckedAdd({connector,s.safety_reserve_bytes()}));
    });
    rt::Phase(comm,[&]{
      ones_lease.emplace(s.ledger()->ReserveWorkspace(CheckedMultiply({D,sizeof(double)})));
      ones.assign(D,1.);Require(ones.capacity()==D,"merge connector exceeds admission");
    });
    p::NativeTensorStatistics merge{};
    const auto merge_start=Begin("merge",at,dims);
    Tensor merged=p::MergeScalapackNativeTensorsConsuming(s,a,ones,b,split,comm,o.frame_elements,
                                                          &merge,{o.route_workspace_bytes});
    a={};b={};std::vector<double>().swap(ones);ones_lease.reset();
    End("merge",at,dims,merge_start,merge);
    ApplyLegs(merged,forward,false,reversed,at);
    // Gate output already uses the explicit split layout.
    detail::SplitPrivatePair(s,c,at,merged,o,observer,step,gate,swap);
    if(swap) std::swap(c.order[at],c.order[at+1]);
  }
 public:
  void Split(S at,Tensor& merged,bool swap) {
    const S L=merged.layout.extents.front(),R=merged.layout.extents.back();
    rt::Phase(comm,[&]{Require(c.cut_count<c.cut_capacity,"inverse cut capacity exhausted");});
    const Shape dims=merged.matrix.shape;
    const PhaseLocation where{PreparationStage::Svd,step,gate,at,dims,std::min(dims[0],dims[1])};
    const S full=std::min(dims[0],dims[1]);
    rt::Phase(comm,[&]{
      const char* local_svd=std::getenv("SAM_LOCAL_CORE_SVD");
      Require(s.logical_size()!=1 || !local_svd || std::strcmp(local_svd,"1")!=0,
              "inverse cut requires native PZGESVD; singleton LAPACK override active");
    });
    if(o.preparation) {
      const auto core=p::ScalapackSvdCoreShape(dims);
      std::optional<S> query;
      if(core[0]==core[1] && local::ZnProjectedCoreShapeFits(core[0],o.tile,s.grid(),true))
        query=PreparationFactor(s,o.preparation,where,[&]{
          return p::QueryNativeDistributedSquareSvdWorkspace(s,core[0],o.tile);
        });
      CheckPreparationPhase(s,o.preparation,where,[&](PhaseDemand& d){
        PlanPreparationSvd(d,s,dims,o.tile,o.factor_workspace_bytes,query);
      });
    }
    const auto start=Begin("svd",at,dims);
    rt::Phase(comm,[&]{
      // The full thin U, Vh and spectrum coexist with the still-owned input.
      // Internal provider queries charge their actual work separately.
      RequireResidentRoom(s,CheckedAdd({FactorBytes(s,{dims[0],full},o.tile),
                          FactorBytes(s,{full,dims[1]},o.tile),CheckedMultiply({full,sizeof(double)})}));
    });
    p::NativeSvdStatistics stats{};
    auto f=PreparationFactor(s,o.preparation,where,[&]{
      return p::FactorizeScalapackNativeBalancedSvdConsuming(s,merged.matrix,full,
                                                           o.factor_workspace_bytes,nullptr,&stats);
    });
    merged={};
    SpectrumSelection sel;
    Layout left,right;
    rt::Phase(comm,[&]{
      Require(f.singular_values.size()==std::min(dims[0],dims[1]) && !stats.counter_overflow,
              "incomplete inverse native spectrum or statistics overflow");
      sel=SelectSpectrum(f.singular_values);
      left=SpinLayout(L,sel.kept,o.tile,true);right=SpinLayout(sel.kept,R,o.tile,false);
    });
    rt::Agree(comm,sel.kept);
    CompactFactor(f.u,{dims[0],sel.kept},at);
    CompactFactor(f.vh,{sel.kept,dims[1]},at);
    rt::Phase(comm,[&]{
      Owned(s,f.vh,[&](S row,S,p::ScalapackComplex128& v){
        const double d=f.singular_values[row];v.real*=d;v.imag*=d;
        Require(std::isfinite(v.real) && std::isfinite(v.imag),"nonfinite weighted inverse factor");
      });
      Owned(s,f.u,[&](S,S,p::ScalapackComplex128& v){
        Require(std::isfinite(v.real) && std::isfinite(v.imag),"nonfinite inverse U factor");
      });
    });
    End("svd",at,dims,start);
    c.spins[at]={f.u,std::move(left)};c.spins[at+1]={f.vh,std::move(right)};
    if(at+1<c.factor_backings.size()) {
      c.factor_backings[at]=f.u.lifetime;c.factor_backings[at+1]=f.vh.lifetime;
    }
    c.center=at+1;
    c.cuts[c.cut_count++]={step,gate,at,dims[0],dims[1],sel.kept,swap,sel.smallest_kept,
                          sel.first_discarded,sel.discarded_l2,MPI_Wtime()-start,s.ledger()->peak_total_bytes(),stats};
  }
};
} // namespace

void detail::MovePrivateCenter(const Team& s,OperatorChain& c,S target,const EvolutionOptions& o,
                               const Observer& observer,S step,S gate) {
  Evolution(s,o,observer,c,step,gate).MoveCenter(target);
}
void detail::SplitPrivatePair(const Team& s,OperatorChain& c,S at,Tensor& t,const EvolutionOptions& o,
                              const Observer& observer,S step,S gate,bool swap) {
  Evolution(s,o,observer,c,step,gate).Split(at,t,swap);
}

OperatorChain EvolveOperator(const Team& s,const OperatorWindow& w,const EvolutionOptions& o,
                             const Observer& observer,const LayerVisitor& visitor) {
  OperatorChain c;
  Admit(s,w,o,bool(observer),bool(visitor),c);
  Evolution engine(s,o,observer,c);
  engine.Seed(w);
  S count=0;
  for(const auto& layer:w.reverse_layers) {
    for(S i=0;i<layer.gates.size();++i) engine.RunGate(layer.step,i,layer.gates[i]);
    ++count;
    rt::Phase(s.borrowed_communicator(),[&]{Require(c.order==w.physical_order,"reverse layer changed physical ordering");});
    if(visitor) {
      bool writes=true;
      if(o.preparation && o.preparation->needs_writer){
        const auto comm=s.borrowed_communicator();
        rt::Phase(comm,[&]{writes=o.preparation->needs_writer(count,layer.physical_prefix_sha256);});
        rt::Agree(comm,writes);
      }
      if(writes)CheckPreparationPhase(s,o.preparation,{PreparationStage::Publication,layer.step,0,0,{c.spins.size(),1},0},
          [&](PhaseDemand& d){
        rt::Require(o.preparation->writer_metadata && o.preparation->writer_workspace,
                    "missing preparation writer limits");
        d.opaque_workspace_cap=o.preparation->writer_workspace;
        d.fixed_resident=o.preparation->writer_metadata;d.fixed_workspace=o.preparation->writer_workspace;
        // A nonempty envelope also covers a writer that aliases every G.
        d.next_rectangle={1,1};
        for(const auto& spin:c.spins) {
          const auto& ext=spin.layout.extents;
          const Layout target{{ext.front(),2,2,ext.back()},{3,1},{0,2},spin.matrix.tile};
          S g=0;
          if(!p::NativeTensorMatrixLayoutEquivalent(spin.layout,target)) {
            const auto shape=p::NativeTensorMatrixShape(target);
            for(S axis=0;axis<2;++axis)d.next_rectangle[axis]=std::max(d.next_rectangle[axis],shape[axis]);
            g=PreparationTensorBytes(s,shape,target.tile);
          }
          d.Moment(CheckedAdd({o.preparation->writer_metadata,g}),o.preparation->writer_workspace);
        }
      });
      rt::Phase(s.borrowed_communicator(),[&]{visitor(count,layer.physical_prefix_sha256,c);});
    }
  }
  rt::Phase(s.borrowed_communicator(),[&]{Require(c.cut_count==c.cut_capacity,"incomplete inverse cut receipts");});
  return c;
}

void VisitOperatorSpins(const Team& s,const OperatorChain& c,const SpinVisitor& visitor) {
  const auto comm=s.borrowed_communicator();
  rt::Phase(comm,[&]{
    Require(visitor && c.metadata_lease && c.metadata_lease->BelongsTo(s.ledger()) &&
            c.order.size()==c.spins.size() && c.center<c.order.size(),"invalid inverse chain visit");
  });
  rt::Agree(comm,c.spins.size());
  for(S i=0;i<c.spins.size();++i) {
    const auto& t=c.spins[i];
    rt::Phase(comm,[&]{
      Require(t.matrix.grid_identity==s.grid_identity() && t.layout.extents.size()==4 &&
              t.layout.extents[1]==2 && t.layout.extents[2]==2,"invalid inverse spin borrow");
    });
    rt::Phase(comm,[&]{visitor(i,c.order[i],t,std::sqrt(2.));});
  }
}
}
