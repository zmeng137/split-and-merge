#include "native_preparation_admission.h"
#include "mps/native/mpi_native_tensor_runtime.h"
#include "native_panel_geometry.h"
#include "symmetry/zn_projected_core_limits.h"
#include <algorithm>
#include <climits>
#include <type_traits>

namespace sam::mpo_measurement::inverse {
namespace p=platform;
namespace rt=p::native_runtime;
using local::CheckedAdd;
using local::CheckedMultiply;

std::array<std::uint64_t,4> PreparationDigestWords(const sam::Sha256Digest& digest) {
  std::array<std::uint64_t,4> words{};
  for(S i=0;i<digest.size();++i)words[i/8]=(words[i/8]<<8)|digest[i];
  return words;
}
namespace {
void HashWord(sam::detail::Sha256State& hash,std::uint64_t word) {
  std::array<std::uint8_t,8> bytes{};
  for(S i=bytes.size();i>0;--i){bytes[i-1]=std::uint8_t(word);word>>=8;}
  hash.Update(bytes.data(),bytes.size());
}
}
std::array<std::uint64_t,4> PreparationLayoutTag(const PreparationTeam& s,S tile) {
  sam::detail::Sha256State hash;
  for(auto v:{s.grid()[0],s.grid()[1],tile})HashWord(hash,v);
  for(auto rank:s.rank_order())HashWord(hash,rank);
  return PreparationDigestWords(hash.Final());
}
PreparationBinding BindPreparationPhase(const PreparationRun& run,PhaseLocation where) {
  PreparationBinding key{run.attempt,run.serial,S(where.stage),where.step,where.gate,where.cut,
                         where.shape[0],where.shape[1],where.bond};
  std::copy(run.owner.begin(),run.owner.end(),key.begin()+9);
  std::copy(run.layout.begin(),run.layout.end(),key.begin()+13);
  return key;
}
void PhaseDemand::Moment(S r,S w) {
  resident=std::max(resident,r);workspace=std::max(workspace,w);
  total=std::max(total,CheckedAdd({r,w}));
}
void PhaseDemand::Cap(S required,S allowed,PreparationLimit source) {
  auto& bound=bounds[S(source)];
  bound.required=std::max(bound.required,required);
  bound.allowed=bound.applicable?std::min(bound.allowed,allowed):allowed;
  bound.applicable=true;
  if(required>allowed)authority_gap=std::max(authority_gap,required-allowed);
}
void AgreePreparationPhase(const PreparationTeam& team,const PreparationAdmission& a,
                           PhaseLocation location,PhaseDemand demand,std::exception_ptr error) {
  const auto comm=team.borrowed_communicator();
  const int rank=int(team.logical_rank());
  const S quota=a.budget.max_total_bytes.value_or(0);
  PhaseReport report{location,team.grid(),team.logical_rank(),quota,0,0,demand,0,false};
  if(!error)try {
    const auto ledger=team.ledger();
    if(a.run) {
      rt::Require(a.run->attempt && a.run->tile && a.run->lease && a.run->lease->BelongsTo(ledger) &&
                  a.run->lease->kind()==local::MemoryKind::kResident && a.run->lease->bytes()>=PreparationEvidenceBytes,
                  "missing bounded preparation evidence lease");
      a.run->serial=CheckedAdd({a.run->serial,1});
      report.binding=BindPreparationPhase(*a.run,location);
    }
    const auto room=ledger->available_headroom();
    report.live_resident=ledger->resident_bytes();report.live_workspace=ledger->workspace_bytes();
    rt::Require(quota && room.available_total_bytes &&
        CheckedAdd({*room.available_total_bytes,report.live_resident,report.live_workspace})==quota &&
        CheckedAdd({room.available_resident_bytes,report.live_resident})==a.budget.max_tensor_bytes &&
        CheckedAdd({room.available_workspace_bytes,report.live_workspace})==a.budget.max_workspace_bytes &&
        a.command && a.command->BelongsTo(ledger) && a.command->kind()==local::MemoryKind::kResident &&
        a.command->bytes(),"preparation placement or command lease differs from ledger");
    demand.Cap(CheckedAdd({report.live_resident,demand.resident}),a.budget.max_tensor_bytes,PreparationLimit::Resident);
    demand.Cap(CheckedAdd({report.live_workspace,demand.workspace}),a.budget.max_workspace_bytes,PreparationLimit::Workspace);
    demand.Cap(CheckedAdd({report.live_resident,report.live_workspace,demand.total}),quota,PreparationLimit::Combined);
    report.next=demand;
    report.missing=demand.authority_gap;
    if(a.inspect)try {a.inspect(report);}
    catch(const PreparationDenied&) {throw local::InternalFault("receipt sink raised a preparation denial");}
  } catch(...) {error=std::current_exception();}
  // One bounded agreement on success. A terminal error takes precedence over
  // capacity on another member. Elect a deterministic reporter on refusal.
  int verdict[2]={error?rank:INT_MAX,report.missing?rank:INT_MAX};
  rt::Mpi(MPI_Allreduce(MPI_IN_PLACE,verdict,2,MPI_INT,MPI_MIN,comm));
  if(verdict[0]!=INT_MAX) {
    if(error)std::rethrow_exception(error);
    throw local::InternalFault("peer preparation descriptor or evidence invalid");
  }
  if(verdict[1]==INT_MAX)return;
  std::array<std::uint64_t,18> limits{};
  for(S i=0;i<demand.bounds.size();++i)if(demand.bounds[i].applicable) {
    limits[3*i]=1;limits[3*i+1]=demand.bounds[i].required;
    limits[3*i+2]=~std::uint64_t(demand.bounds[i].allowed);
  }
  rt::Mpi(MPI_Allreduce(MPI_IN_PLACE,limits.data(),int(limits.size()),MPI_UINT64_T,MPI_MAX,comm));
  for(S i=0;i<report.team_bounds.size();++i)if(limits[3*i])
    report.team_bounds[i]={S(limits[3*i+1]),S(~limits[3*i+2]),true};
  if(const auto* run=a.run) {
    auto& w=report.proof;
    w[0]=1;std::copy(report.binding.begin(),report.binding.end(),w.begin()+1);
    w[18]=team.grid()[0];w[19]=team.grid()[1];w[20]=run->tile;w[21]=run->frame;
    w[22]=run->factor;w[23]=run->route;w[24]=team.safety_reserve_bytes();
    w[25]=a.writer_metadata;w[26]=a.writer_workspace;
    w[27]=report.missing;w[28]=report.live_resident;w[29]=report.live_workspace;
    w[30]=demand.resident;w[31]=demand.workspace;w[32]=demand.total;
    for(S i=0;i<3;++i)w[33+i]=report.team_bounds[3+i].required;
    w[36]=demand.next_rectangle[0];w[37]=demand.next_rectangle[1];
    w[38]=demand.fixed_resident;w[39]=demand.fixed_workspace;w[40]=demand.opaque_workspace_cap;
    // All source members contribute. No stage data or application pointer
    // escapes through a borrow; the bounded receipt owns the resulting words.
    rt::Mpi(MPI_Allreduce(MPI_IN_PLACE,w.data()+25,16,MPI_UINT64_T,MPI_MAX,comm));
    sam::detail::Sha256State hash;
    for(S i=0;i<41;++i)HashWord(hash,w[i]);
    const auto seal=PreparationDigestWords(hash.Final());
    std::copy(seal.begin(),seal.end(),w.begin()+41);
  }
  static_assert(std::is_trivially_copyable_v<PhaseReport>);
  rt::Mpi(MPI_Bcast(&report,sizeof(report),MPI_BYTE,verdict[1],comm));
  throw PreparationDenied(report);
}
S PreparationTensorBytes(const PreparationTeam& team,PhaseShape shape,S tile,bool factor) {
  const auto layout=team.LocalLayout(shape,tile);
  return CheckedMultiply({std::max(S(factor),layout.storage_elements),sizeof(p::ScalapackComplex128)});
}
bool PreparationInputRetires(const p::NativeGemmMatrixView& input,const std::weak_ptr<const void>& known_factor) {
  if(!input.lifetime || !input.lease || input.lifetime.use_count()!=1)return false;
  const bool factor=!known_factor.owner_before(input.lifetime) && !input.lifetime.owner_before(known_factor);
  // A native factor's Storage holds precisely one lease in addition to the
  // view. A tensor vector holds none. Unrecognized backing never gains that credit.
  return input.lease.use_count()==(factor?2:1);
}
void PlanPreparationMirrorLq(PhaseDemand& d,const PreparationTeam& s,PhaseShape shape,S tile,S cap,
                             S product,S released) {
  rt::Require(shape[0]==1 && shape[1]>1,"unexpected forced adjoint center shape");
  const auto grid=s.grid();
  const PhaseShape mirror{grid[1],grid[0]};
  rt::Require(local::ZnQrLqShapeFits(shape[1],shape[0],tile,mirror),"mirrored QR exceeds LP64");
  // Transposed slot order keeps the same physical rank at (parent col,parent row).
  const auto input=s.LocalLayout(shape,tile);
  const auto bytes=[&](PhaseShape dims) {
    const S rows=panel::OwnedPrefix(dims[0],tile,mirror[0],input.process_column);
    const S cols=panel::OwnedPrefix(dims[1],tile,mirror[1],input.process_row);
    return CheckedMultiply({16,std::max<S>(1,CheckedMultiply({std::max<S>(1,rows),cols}))});
  };
  const S b=bytes({shape[1],1}),t=bytes({1,1});
  const S returned_t=PreparationTensorBytes(s,{1,1},tile,true);
  const S returned_q=PreparationTensorBytes(s,shape,tile,true);
  const S session=PreparationTeam::MetadataResidentBytes(s.logical_size());
  const S order=CheckedMultiply({s.logical_size(),sizeof(S)}),safety=s.safety_reserve_bytes();
  const S tau=CheckedMultiply({16,CheckedAdd({input.local_rows,tile})});
  const S nbwork=CheckedMultiply({tile,CheckedAdd({input.local_columns,input.local_rows,tile})});
  d.Cap(CheckedAdd({tau,CheckedMultiply({16,nbwork})}),cap,PreparationLimit::Factor);
  d.opaque_workspace_cap=cap; // no public descriptor-only exact mirror QR query
  d.Moment(CheckedAdd({session,b,t}),CheckedAdd({order,safety,cap}));
  d.Moment(CheckedAdd({session,b,t,returned_t}),CheckedAdd({order,safety}));
  d.Moment(CheckedAdd({session,b,returned_t,returned_q}),CheckedAdd({order,safety}));
  const S next=CheckedAdd({returned_t,returned_q,product});
  d.Moment(next>released?next-released:0,safety);
}

void PlanPreparationRoute(PhaseDemand& demand,const PreparationTeam& team,const p::NativeTensorLayout& from,
    const p::NativeTensorLayout& to,S frame,S cap,S resident,S workspace) {
  if(p::NativeTensorMatrixLayoutEquivalent(from,to)){demand.Moment(resident,workspace);return;}
  const auto shape=p::NativeTensorMatrixShape(from),grid=team.grid();
  const S size=team.logical_size(),mapper=sizeof(p::NativeTensorRouteGeometry);
  const S maximum=CheckedMultiply({p::NativeTensorMaximumLocalExtent(shape[0],from.tile,grid[0]),
                                   p::NativeTensorMaximumLocalExtent(shape[1],from.tile,grid[1])});
  const auto plan=p::PlanNativeTensorRoute(frame,maximum,size,CheckedMultiply({28,size}),mapper,cap);
  const S bound=CheckedAdd({p::NativeTensorRouteWorkspaceBytes(plan.frame,size),mapper});
  demand.Cap(bound,cap,PreparationLimit::Route);
  demand.Moment(CheckedAdd({resident,PreparationTensorBytes(team,p::NativeTensorMatrixShape(to),to.tile)}),
                CheckedAdd({workspace,team.safety_reserve_bytes(),bound}));
}
void PlanPreparationLeg(PhaseDemand& demand,const PreparationTeam& team,PhaseShape dims,
                        S tile,S frame,S arity,bool diagonal) {
  const S output=PreparationTensorBytes(team,dims,tile),safety=team.safety_reserve_bytes();
  if(diagonal) {
    // One CompiledDiagonalGate: arity, two strides/dimensions and four C128.
    demand.Moment(output,CheckedAdd({safety,5*sizeof(S),4*sizeof(p::ScalapackComplex128)}));
    return;
  }
  const S d=S(1)<<arity;
  const S capacity=std::min(CheckedMultiply({dims[0],dims[1]})/d,
      std::max<S>(1,std::min(frame/d,S(INT_MAX)/24/d)));
  const S panel=PreparationTensorBytes(team,{d,capacity},d);
  const S gate=PreparationTensorBytes(team,{d,d},d);
  const S exchange=CheckedAdd({CheckedMultiply({capacity,d,72+2*sizeof(S)}),
                               CheckedMultiply({5,sizeof(int),team.logical_size()})});
  demand.Moment(CheckedAdd({output,panel,panel,gate}),CheckedAdd({safety,exchange}));
}
namespace {
PhaseShape ChildGrid(S ranks) {
  S rows=1;
  for(S i=2;i<=ranks/i;++i)if(ranks%i==0)rows=i;
  return {rows,ranks/rows};
}
// The provider creates this prefix subgroup internally when max(core)<ranks.
// Before creation use its identical row-major grid, tile=1 and parent-rank
// prefix, with the same LLD/empty-owner minimum as AllocateNativeSvdMatrix.
S ChildBytes(S ranks,S rank,PhaseShape shape) {
  if(rank>=ranks)return 0;
  const auto [rows,cols]=ChildGrid(ranks);
  const S m=panel::OwnedPrefix(shape[0],1,rows,rank/cols);
  const S n=panel::OwnedPrefix(shape[1],1,cols,rank%cols);
  return CheckedMultiply({16,std::max<S>(1,CheckedMultiply({std::max<S>(1,m),n}))});
}
}
void CheckPreparationCutGeometry(PhaseDemand& d,PhaseShape shape,PhaseShape parent_grid,S tile,
                                 PhaseShape local_extent,S cap) {
  const auto core=p::ScalapackSvdCoreShape(shape);
  const S size=CheckedMultiply({parent_grid[0],parent_grid[1]});
  const S extent=std::max(core[0],core[1]);
  const bool balanced=core!=shape,wide=shape[0]<shape[1];
  const bool child=extent<size;
  const auto grid=child?ChildGrid(extent):parent_grid;
  const S solver_tile=child?1:tile;
  // Direct rectangular PZGESVD has no public query. Bound its integer terms
  // by a square of the larger extent, including internal one-dimensional grids.
  // The public group guard excludes singletons by query policy. Reproduce its
  // INTEGER expressions for a one-rank PZGESVD (the LAPACK override is disabled).
  bool fits=local::ZnProjectedCoreShapeFits(extent,solver_tile,grid,true);
  if(grid==PhaseShape{1,1} && local::ZnQrLqShapeFits(extent,extent,solver_tile,grid)) {
    const S t=solver_tile,e=extent;
    const S bidiagonal=t*(2*e+1)+e,apply=std::max(t*(t-1)/2,2*e*t)+t*t;
    fits=1+4*e<=INT_MAX && 1+2*e+std::max(bidiagonal,2*e*e+std::max(4*e,apply))<=INT_MAX;
  }
  rt::Require(fits,"preparation PZGESVD geometry exceeds supported LP64 envelope");
  if(balanced)rt::Require(local::ZnQrLqShapeFits(shape[0],shape[1],tile,parent_grid),
                          "balance QR/LQ exceeds LP64");
  const S tau=balanced?CheckedMultiply({16,CheckedAdd({wide?local_extent[0]:local_extent[1],tile})}):0;
  if(balanced) {
    const S square=CheckedMultiply({tile,tile}),triangle=CheckedMultiply({tile,tile-1});
    const S work=CheckedAdd({std::max(triangle/2,CheckedMultiply({tile,CheckedAdd({local_extent[0],local_extent[1]})})),square});
    rt::Int(square);rt::Int(triangle);rt::Int(work);
    d.Cap(CheckedAdd({tau,CheckedMultiply({16,work})}),cap,PreparationLimit::Factor);
  }
  d.Cap(CheckedAdd({CheckedMultiply({8,CheckedAdd({1,CheckedMultiply({4,extent})})}),16,8}),
        cap,PreparationLimit::Factor);
  if(child) {
    rt::Int(CheckedMultiply({32,size})); // even the smallest frame uses this MPI count
    const S first=CheckedAdd({CheckedMultiply({5,sizeof(int),size}),CheckedMultiply({32,CheckedAdd({size,1})})});
    d.Cap(first,cap,PreparationLimit::Factor);
    if(cap>=first)(void)p::PlanNativeCoreRouteWorkspace(size,cap);
  }
}
void PlanPreparationSvd(PhaseDemand& d,const PreparationTeam& team,PhaseShape shape,S tile,S cap,
                        std::optional<S> square_query) {
  const auto core=p::ScalapackSvdCoreShape(shape);
  const S k=std::min(shape[0],shape[1]),size=team.logical_size(),rank=team.logical_rank();
  const S extent=std::max(core[0],core[1]),safety=team.safety_reserve_bytes();
  const bool balanced=core!=shape,wide=shape[0]<shape[1];
  const auto bytes=[&](PhaseShape dims){return PreparationTensorBytes(team,dims,tile,true);};
  const auto local=team.LocalLayout(shape,tile);
  const S tau=balanced?CheckedMultiply({16,CheckedAdd({wide?local.local_rows:local.local_columns,tile})}):0;
  CheckPreparationCutGeometry(d,shape,team.grid(),tile,{local.local_rows,local.local_columns},cap);
  const S triangular=balanced?bytes(core):0;
  const S spectrum=CheckedMultiply({k,sizeof(double)});
  const S u=bytes({core[0],k}),vh=bytes({k,core[1]});
  const S solve=square_query.value_or(cap);
  if(square_query)d.Cap(solve,cap,PreparationLimit::Factor);
  d.queried_workspace=square_query.value_or(0);
  d.opaque_workspace_cap=balanced || !square_query?cap:0;
  if(balanced)d.Moment(triangular,CheckedAdd({safety,cap})); // reflectors alias A
  if(extent>=size) {
    d.Moment(CheckedAdd({triangular,u,vh,spectrum}),CheckedAdd({safety,tau,solve}));
  } else {
    const S child_session=rank<extent?PreparationTeam::MetadataResidentBytes(extent):0;
    const S group_work=CheckedAdd({tau,CheckedMultiply({extent,sizeof(S)}),safety,cap});
    const S input=ChildBytes(extent,rank,core),cu=ChildBytes(extent,rank,{core[0],k});
    const S cv=ChildBytes(extent,rank,{k,core[1]});
    // Direct SolveCore may retain caller's triangular alias through the child solve.
    const S persistent=CheckedAdd({triangular,child_session});
    d.Moment(CheckedAdd({persistent,input,cu,cv,spectrum}),group_work);
    d.Moment(CheckedAdd({persistent,cu,cv,u,spectrum}),group_work);
    d.Moment(CheckedAdd({persistent,cv,u,vh,spectrum}),group_work);
  }
  if(balanced) {
    const S transformed=bytes(wide?PhaseShape{k,shape[1]}:PhaseShape{shape[0],k});
    d.Moment(CheckedAdd({u,vh,spectrum,transformed}),CheckedAdd({safety,tau}));
    d.Moment(CheckedAdd({wide?u:vh,spectrum,transformed}),CheckedAdd({safety,cap}));
  }
  // Original public cut contract admits complete thin outputs on this team.
  d.Moment(CheckedAdd({bytes({shape[0],k}),bytes({k,shape[1]}),spectrum}),0);
}
}
