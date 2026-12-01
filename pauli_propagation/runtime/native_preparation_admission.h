#pragma once
#include "platform/scalapack_native_factorization.h"
#include "platform/scalapack_native_tensor.h"
#include "contracts/sha256_stream.h"
#include <exception>

namespace sam::mpo_measurement::inverse {
using S=std::size_t;
using PreparationTeam=platform::ScalapackNativeGemm;
using PhaseShape=std::array<S,2>;

// Fixed placement from admit_placement. command is the caller's already-live
// lease for the command, gate table and decoding buffers. Writer authorities
// must bound the actual Task4 writer passed by the synchronous layer visitor.
struct PhaseReport;
// Caller-owned, single attempt and exclusive to one EvolveOperator invocation.
// Keep its resident lease through receipt transport/consumption after unwinding.
struct PreparationRun {
  std::uint64_t attempt;
  const local::MemoryReservation* lease;
  std::array<std::uint64_t,4> owner{},layout{};
  S serial=0,tile=0,frame=0,factor=0,route=0;
};
struct PreparationAdmission {
  local::LocalMemoryBudget budget; // install the same object when creating the session ledger
  const local::MemoryReservation* command;
  S writer_metadata,writer_workspace;
  // Optional bounded rank-local receipt, before agreement and consumption.
  // No MPI or publication here. A throwing receipt sink is a terminal failure.
  std::function<void(const PhaseReport&)> inspect={};
  PreparationRun* run=nullptr;
  // Optional MPI-free decision on the actual completed layer, agreed before
  // planning any writer overlap. The layer visitor still receives every layer.
  std::function<bool(S,const std::string&)> needs_writer={};
};
enum class PreparationStage : unsigned {
  Metadata, Seed, Route, Qr, Lq, Compact, Product, Merge, Row, Column, Svd, Publication
};
struct PhaseLocation {
  PreparationStage stage;
  S step,gate,cut;
  PhaseShape shape;
  S bond;
};
enum class PreparationLimit : unsigned { Resident, Workspace, Combined, Route, Metadata, Factor };
struct PhaseBound { S required=0,allowed=0; bool applicable=false; };
struct PhaseDemand {
  S resident=0,workspace=0,total=0,authority_gap=0;
  std::array<PhaseBound,6> bounds{};
  const PhaseBound& operator[](PreparationLimit source) const {return bounds[S(source)];}
  S queried_workspace=0,opaque_workspace_cap=0;
  // One extra tensor per moment (seed/publication); enclosing shape bounds
  // all such tensors, also with padded LLD. Fixed terms coexist with that tensor.
  PhaseShape next_rectangle{};
  S fixed_resident=0,fixed_workspace=0;
  // Independent moments in this operation share the same CURRENT ledger.
  void Moment(S next_resident,S next_workspace);
  void Cap(S required,S allowed,PreparationLimit source);
};
using PreparationProof=std::array<std::uint64_t,45>;
using PreparationBinding=std::array<std::uint64_t,17>;
PreparationBinding BindPreparationPhase(const PreparationRun&,PhaseLocation);
struct PhaseReport {
  PhaseLocation location{};
  PhaseShape grid{};
  S rank=0,quota=0,live_resident=0,live_workspace=0;
  PhaseDemand next{};
  S missing=0;
  bool provider=false;
  PreparationProof proof{};
  PreparationBinding binding{}; // available to the inspect sink before election
  // Envelope over all source ranks: maximum requirement and smallest authority
  // for each applicable limit. Local next.bounds remains the elected rank.
  std::array<PhaseBound,6> team_bounds{};
};
std::array<std::uint64_t,4> PreparationDigestWords(const sam::Sha256Digest&);
std::array<std::uint64_t,4> PreparationLayoutTag(const PreparationTeam&,S tile);
// Fixed producer scratch, receipt, exception and one transport copy. Reserve
// separately before creating a run. Passing no run disables automatic retry.
inline constexpr S PreparationEvidenceBytes=8*sizeof(PhaseReport)+sizeof(PreparationRun)+2048;
class PreparationDenied final : public std::exception {
 public:
  explicit PreparationDenied(PhaseReport value) noexcept : report(value) {}
  const char* what() const noexcept override {return "RESOURCE_DENIED";}
  PhaseReport report;
};

// Every member calls in identical sequence. The builder uses only rank-local
// descriptors, makes no MPI calls and borrows its inputs until return. Live
// leases (including independently held aliases) are counted by the ledger.
// Admission is prospective and takes no lease. The exclusive owner then calls
// the original provider. The callback itself never wraps a numerical operation.
void AgreePreparationPhase(const PreparationTeam&,const PreparationAdmission&,
                           PhaseLocation,PhaseDemand,std::exception_ptr);
template<class F>
void CheckPreparationPhase(const PreparationTeam& team,const PreparationAdmission* authority,
                           PhaseLocation location,F build) {
  if(!authority)return;
  PhaseDemand demand;
  std::exception_ptr error;
  try {build(demand);} catch(...) {error=std::current_exception();}
  AgreePreparationPhase(team,*authority,location,demand,error);
}
// Only for canonical factorization calls that already coordinate ResourceLimit
// on every participating member. Its private agreement erases the failed rank
// and byte deficit. Preserve those as unknown in the wire record.
template<class F>
auto PreparationFactor(const PreparationTeam& team,const PreparationAdmission* authority,
                       PhaseLocation location,F call) {
  try {return call();}
  catch(const local::ResourceLimit&) {
    if(!authority)throw;
    PhaseReport report{};
    report.location=location;report.grid=team.grid();
    report.rank=std::numeric_limits<S>::max();report.provider=true;
    throw PreparationDenied(report);
  }
}

S PreparationTensorBytes(const PreparationTeam&,PhaseShape,S tile,bool factor=false);
bool PreparationInputRetires(const platform::NativeGemmMatrixView&,const std::weak_ptr<const void>& factor_backing);
void PlanPreparationMirrorLq(PhaseDemand&,const PreparationTeam&,PhaseShape,S tile,S cap,S product,S released);
void PlanPreparationRoute(PhaseDemand&,const PreparationTeam&,const platform::NativeTensorLayout&,
    const platform::NativeTensorLayout&,S frame,S route_cap,S resident=0,S workspace=0);
void PlanPreparationLeg(PhaseDemand&,const PreparationTeam&,PhaseShape,S tile,S frame,S arity,bool diagonal);
void PlanPreparationSvd(PhaseDemand&,const PreparationTeam&,PhaseShape,S tile,S cap,
                        std::optional<S> square_query);
// Metadata-only structural and minimum-cap checks. local_extent is the real
// parent LocalLayout row/column count (including zero owners, excluding LLD).
void CheckPreparationCutGeometry(PhaseDemand&,PhaseShape shape,PhaseShape grid,S tile,
                                 PhaseShape local_extent,S cap);
}
