#include "platform/sector_parallel/sector_group_runtime_policy.h"
#include "platform/scalapack_zn_swap_runtime.h"
#include "platform/scalapack_zn_columns.h"
#include "platform/scalapack_zn_grouped_gates.h"
#include "platform/mpi_uint64_sequence_agreement.h"
#include "platform/zn_merge_cut_handoff.h"
#include "local/local_errors.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string_view>
#include <optional>
#include <limits>
#include <type_traits>

namespace sam::platform {
namespace {
using S=std::size_t;
using U=std::uint64_t;
using Complex=symmetry::ZnComplex;
void Require(bool ok,const char* why){if(!ok)throw local::LocalInputError(why);}
void Mpi(int status){if(status!=MPI_SUCCESS)throw local::InternalFault("Zn runtime MPI failed");}
template<class F> void Phase(MPI_Comm comm,F action) {
  std::exception_ptr error;
  try {action();} catch(...){error=std::current_exception();}
  int local=error?1:0,any=0;Mpi(MPI_Allreduce(&local,&any,1,MPI_INT,MPI_MAX,comm));
  if(!any)return;
  if(error)std::rethrow_exception(error);
  throw local::InternalFault("Zn runtime preparation or output failed on another member");
}
void AddCenter(NativeZnSwapOperationRecord& record,const NativeZnCenterResult& value) noexcept {
  const auto& s=value.statistics;auto& out=record.center_statistics;
  const auto add=[&](auto& target,auto amount) noexcept {
    using Value=std::decay_t<decltype(target)>;
    if(amount>std::numeric_limits<Value>::max()-target){
      target=std::numeric_limits<Value>::max();record.center_counter_overflow=true;
    }else target+=amount;
  };
  add(record.center_hops,std::size_t{1});
  if(s.parallel)add(record.center_parallel_hops,std::size_t{1});
  out.parallel=out.parallel||s.parallel;out.session_reused=out.session_reused||s.session_reused;
  out.groups=std::max(out.groups,s.groups);
  out.local_group_ranks=std::max(out.local_group_ranks,s.local_group_ranks);
  out.ledger_peak_total_bytes=std::max(out.ledger_peak_total_bytes,s.ledger_peak_total_bytes);
  add(out.waves,s.waves);add(out.session_builds,s.session_builds);add(out.session_hits,s.session_hits);
#define SAM_CENTER_SECONDS(field) out.field+=s.field
  SAM_CENTER_SECONDS(planning_seconds);SAM_CENTER_SECONDS(session_seconds);
  SAM_CENTER_SECONDS(output_allocation_seconds);SAM_CENTER_SECONDS(input_route_seconds);
  SAM_CENTER_SECONDS(factor_seconds);SAM_CENTER_SECONDS(absorb_seconds);
  SAM_CENTER_SECONDS(output_route_seconds);SAM_CENTER_SECONDS(validation_seconds);SAM_CENTER_SECONDS(total_seconds);
#undef SAM_CENTER_SECONDS
  const auto route=[&](NativeTensorStatistics& target,const NativeTensorStatistics& source) noexcept {
    add(target.redistribution_passes,source.redistribution_passes);
    add(target.redistribution_frames,source.redistribution_frames);
    add(target.remote_sent_values,source.remote_sent_values);add(target.remote_received_values,source.remote_received_values);
    add(target.redistribution_wire_sent_bytes,source.redistribution_wire_sent_bytes);
    add(target.redistribution_wire_received_bytes,source.redistribution_wire_received_bytes);
  };
  route(out.input_route,s.input_route);route(out.output_route,s.output_route);
}
U Bits(double x){U u=0;std::memcpy(&u,&x,sizeof(u));return u;}
S PlanningWorkspace(const distributed::SwapProgram& p){
  // A deliberately conservative envelope for deterministic rebuild plus the
  // two ordered-JSON DOMs used by SAM's existing authentication. This is
  // metadata only; no bound is divided by charge count or MPI rank count.
  S cells=1024;
  const auto add=[&](S n){cells=local::CheckedAdd({cells,n});};
  const auto layout=[&](const distributed::SwapLayout& l){
    add(32);add(l.bond_bounds.size());add(l.physical_cut_bounds.size());
    add(l.physical_dimensions.size());add(l.tensor_elements_bounds.size());
    for(const auto& columns:l.columns){add(4);add(columns.size());}
  };
  layout(p.initial_layout);
  for(const auto& op:p.operations){add(64);layout(op.before);layout(op.after);
    add(op.columns.size());add(op.left_columns.size());add(op.right_columns.size());
    add(local::CheckedMultiply({4,op.edges.size()}));}
  for(const auto& partition:p.spec.partitions){add(partition.name.size());
    for(const auto& columns:partition.columns){add(4);add(columns.size());}
    for(const auto& sites:partition.sites){add(4);add(sites.size());}
    add(partition.column_to_block.size());add(partition.directed_cuts.size());}
  return local::CheckedMultiply({512,cells});
}
S ClosedPlanBytes(const symmetry::ZnSwapExecutionPlan& p){
  S bytes=local::CheckedAdd({sizeof(p),p.program_fingerprint.capacity()+1,
    local::CheckedMultiply({p.closed_zz.capacity(),sizeof(std::vector<symmetry::ZnClosedZZGroup>)})});
  for(const auto& groups:p.closed_zz){bytes=local::CheckedAdd({bytes,
    local::CheckedMultiply({groups.capacity(),sizeof(symmetry::ZnClosedZZGroup)})});
    for(const auto& group:groups)bytes=local::CheckedAdd({bytes,
      local::CheckedMultiply({group.source_operations.capacity(),sizeof(S)})});}
  return bytes;
}
template<class F> void Agree(MPI_Comm comm,S count,F at) {
  bool equal=false;Mpi(detail::AllreduceUint64SequenceAgreement(comm,count,at,&equal));
  Require(equal,"Zn runtime scientific input or execution options differ across members");
}
struct BorrowedViews {
  std::optional<local::MemoryReservation> metadata;
  std::vector<NativeGemmMatrixView> matrices;
  operator const std::vector<NativeGemmMatrixView>&() const{return matrices;}
  void clear(){std::vector<NativeGemmMatrixView>().swap(matrices);metadata.reset();}
};
BorrowedViews Views(const ScalapackNativeGemm& session,const NativeZnTensor& t){
  BorrowedViews v;
  Phase(session.borrowed_communicator(),[&]{
    v.metadata.emplace(session.ledger()->ReserveWorkspace(local::CheckedMultiply({t.blocks.size(),sizeof(NativeGemmMatrixView)})));
    v.matrices.reserve(t.blocks.size());Require(v.matrices.capacity()==t.blocks.size(),"Zn borrowed view capacity exceeds reservation");
    for(const auto& b:t.blocks)v.matrices.push_back(b.matrix);
  });
  return v;
}
BorrowedViews Views(const ScalapackNativeGemm& session,const NativeZnTwoColumn& t){
  BorrowedViews v;
  Phase(session.borrowed_communicator(),[&]{
    v.metadata.emplace(session.ledger()->ReserveWorkspace(local::CheckedMultiply({t.sectors.size(),sizeof(NativeGemmMatrixView)})));
    v.matrices.reserve(t.sectors.size());Require(v.matrices.capacity()==t.sectors.size(),"Zn borrowed view capacity exceeds reservation");
    for(const auto& b:t.sectors)v.matrices.push_back(b.matrix);
  });
  return v;
}
void AddGate(NativeZnSwapOperationRecord& record,const NativeZnGateMatrices& gate,bool permutation=false){
  if(permutation)++record.permutation_calls;else ++record.gate_calls;
  record.gate_route_passes+=gate.statistics.redistribution_passes;
  record.gate_sent_values+=gate.statistics.remote_sent_values;
  record.gate_received_values+=gate.statistics.remote_received_values;
  record.gate_wire_sent_bytes+=gate.statistics.redistribution_wire_sent_bytes;
  record.gate_wire_received_bytes+=gate.statistics.redistribution_wire_received_bytes;
  record.horizontal_orbit_frames+=gate.horizontal_orbit_frames;
  record.horizontal_full_transform_frames+=gate.horizontal_full_transform_frames;
  record.horizontal_phase_certificates+=gate.horizontal_phase_certificates;
  record.gate_physical_seconds+=gate.physical_kernel_seconds;
  record.rx_batch_calls+=gate.rx_batch_calls;
  record.rx_batched_frames+=gate.rx_batched_frames;
  record.gate_route_seconds+=gate.statistics.redistribution_seconds;
  record.gate_charge_leakage=std::max(record.gate_charge_leakage,gate.maximum_charge_leakage);
  record.gate_max_workspace_bound=std::max(record.gate_max_workspace_bound,gate.memory.workspace_bound);
  record.gate_max_additional_peak_bytes=std::max(record.gate_max_additional_peak_bytes,gate.memory.additional_peak_bytes);
  record.gate_max_packed_shard_elements=std::max(record.gate_max_packed_shard_elements,gate.memory.packed_shard_elements);
}
template<class F> void EachLocal(const ScalapackNativeGemm& session,NativeGemmMatrixView& v,F apply){
  if(!v.shape[0]||!v.shape[1])return;
  const auto layout=session.LocalLayout(v.global_shape,v.tile);
  for(S c=0;c<layout.local_columns;++c)for(S r=0;r<layout.local_rows;++r){
    const S row=(r/v.tile*session.grid()[0]+layout.process_row)*v.tile+r%v.tile;
    const S col=(c/v.tile*session.grid()[1]+layout.process_column)*v.tile+c%v.tile;
    auto& z=v.data[r+v.leading_dimension*c];apply(row,col,z);
    if(!std::isfinite(z.real)||!std::isfinite(z.imag))throw local::NumericalFailure("Zn runtime produced a nonfinite local value");
  }
}
struct Site {
  distributed::SwapColumns columns;
  NativeZnTensor one;
  NativeZnTwoColumn two;
  bool swap_for_split=false;
  // Present until the exact split consumes the retained or recut pair.
  std::optional<detail::ZnMergeCutHandoff> retained;
};
bool FuseSwapSvd(const ScalapackNativeGemm& s,const NativeZnTwoColumn& pair,bool reflection){
  // Enable only after the eligibility checks below: the exact transfer and a
  // complete finite-chi trajectory are covered by paired numerical tests.
  const auto comm=s.borrowed_communicator();bool enabled=true;
  Phase(comm,[&]{if(const char* text=std::getenv("SAM_ZN_FUSE_SWAP_SVD")){
    const std::string value(text);Require(value=="0"||value=="1","SAM_ZN_FUSE_SWAP_SVD must be 0 or 1");enabled=value=="1";
  }});
  int flag=enabled,lo=0,hi=0;Mpi(MPI_Allreduce(&flag,&lo,1,MPI_INT,MPI_MIN,comm));Mpi(MPI_Allreduce(&flag,&hi,1,MPI_INT,MPI_MAX,comm));
  Require(lo==hi,"fused swap switch differs across ranks");
  if(!lo)return false;
  const S order=pair.sectors.size();
  const auto request=detail::ReadNativeZnSectorGroupRequest(comm,order,s.logical_size());
  const S active=std::count_if(pair.sectors.begin(),pair.sectors.end(),[](const auto& sector){
    return sector.matrix.shape[0]&&sector.matrix.shape[1];
  });
  const bool eligible=!reflection&&pair.layout->first_physical()==pair.layout->second_physical()&&
      detail::ResolveSectorGroupCount(order,active,s.logical_size(),request)>1;
  flag=eligible;Mpi(MPI_Allreduce(&flag,&lo,1,MPI_INT,MPI_MIN,comm));Mpi(MPI_Allreduce(&flag,&hi,1,MPI_INT,MPI_MAX,comm));
  Require(lo==hi,"fused swap eligibility differs across ranks");return lo;
}
void CheckState(const std::vector<Site>& sites,S center,const distributed::SwapLayout& expected){
  Require(sites.size()==expected.columns.size()&&center==expected.center,"Zn live layout or center differs from frozen SAM schedule");
  for(S i=0;i<sites.size();++i){
    const auto& s=sites[i];Require(s.columns==expected.columns[i],"Zn live physical column order differs from SAM schedule");
    Require(static_cast<bool>(s.one.layout)!=static_cast<bool>(s.two.layout),"Zn site must have one physical representation");
    Require(!s.retained||(s.two.layout&&!s.swap_for_split),"Zn retained pair has inconsistent representation");
    const auto& left=s.one.layout?s.one.layout->left():s.two.layout->left();
    const auto& right=s.one.layout?s.one.layout->right():s.two.layout->right();
    Require(left.dimension()<=expected.bond_bounds[i]&&right.dimension()<=expected.bond_bounds[i+1],"Zn actual bond exceeds frozen SAM shape bound");
    if(i){const auto& previous=sites[i-1];const auto& bond=previous.one.layout?previous.one.layout->right():previous.two.layout->right();
      Require(bond==left,"Zn adjacent charge dimensions differ");}
  }
}
void CheckRetainedBoundary(const std::vector<Site>& sites,const distributed::SwapOperation& op,S at){
  using Kind=distributed::SwapOperationKind;
  for(S i=0;i<sites.size();++i)if(const auto& pending=sites[i].retained){
    Require(i==op.index&&at==pending->next_operation&&
        (at==pending->split_operation?op.kind==Kind::kSplit:op.kind==Kind::kPermute),
        "Zn retained pair escaped its scheduled next operation");
  }
}
S FindColumn(const std::vector<Site>& sites,S column){
  for(S i=0;i<sites.size();++i)if(std::find(sites[i].columns.begin(),sites[i].columns.end(),column)!=sites[i].columns.end())return i;
  throw local::InternalFault("Zn gate logical column has no resident site");
}
std::vector<std::vector<double>> ZWeights(const symmetry::ZnColumnBasis& basis){
  const auto all=symmetry::ZnColumnTotalZWeights(basis);
  std::vector<std::vector<double>> result(basis.rows());
  for(S q=0;q<basis.rows();++q)result[q]=std::vector<double>(all.begin()+basis.charge_offset(q),all.begin()+basis.charge_offset(q)+basis.charge_size(q));
  return result;
}
// A complete vertical orbit is exactly diagonal even in the orbit-Fourier
// basis: its energy is constant on every translated computational orbit.
std::vector<Complex> VerticalPhases(const symmetry::ZnColumnBasis& basis,double angle){
  std::vector<Complex> phase(basis.dimension());
  for(S p=0;p<phase.size();++p){
    const auto word=basis.orbits()[basis.entries()[p].orbit].representative;
    int energy=0;for(S r=0;r<basis.rows();++r)energy+=((word>>r)&1)==((word>>((r+1)%basis.rows()))&1)?1:-1;
    phase[p]=std::exp(Complex(0,-angle*energy));
  }
  return phase;
}
double Vertical(const ScalapackNativeGemm& session,const symmetry::ZnColumnBasis& basis,
                Site& site,S column,double angle){
  double seconds=0;
  Phase(session.borrowed_communicator(),[&]{
    const double started=MPI_Wtime();
    const auto phase=VerticalPhases(basis,angle);
    const auto multiply=[&](S p,ScalapackComplex128& z){const Complex w=Complex(z.real,z.imag)*phase[p];z={w.real(),w.imag()};};
    if(site.columns.size()==1){
      for(S b=0;b<site.one.blocks.size();++b){const auto& block=site.one.layout->blocks()[b];
        EachLocal(session,site.one.blocks[b].matrix,[&](S row,S,ScalapackComplex128& z){multiply(basis.charge_offset(block.physical_charge)+row/block.left_size,z);});}
    }else{
      const bool first=site.columns[0]==column;
      for(S q=0;q<site.two.sectors.size();++q)EachLocal(session,site.two.sectors[q].matrix,[&](S r,S c,ScalapackComplex128& z){
        const auto x=site.two.layout->expand(q,r,c);multiply(basis.charge_offset(first?x.first_charge:x.second_charge)+(first?x.first_index:x.second_index),z);});
    }
    seconds=MPI_Wtime()-started;
  });
  return seconds;
}
} // namespace

NativeZnSwapState RunScalapackZnSwap(const ScalapackNativeGemm& session,
    const distributed::SwapProgram& program,NativeZnSwapOptions options,const NativeZnSwapObserver& observer,
    std::optional<NativeZnSwapContinuation> continuation,NativeZnStateCheckpoint* checkpoint){
  const auto comm=session.borrowed_communicator();
  struct CheckpointScope {
    NativeZnStateCheckpoint* value;
    ~CheckpointScope(){if(value)value->CancelPending();}
  } checkpoint_scope{checkpoint};
  std::optional<S> streamed_measurement;
  const bool grouped=symmetry::ZnSwapUsesGroupedColumns(program.spec);
  bool split_from_groups=false,center_parallel=false,merge_cut_handoff=false,merge_cut_streaming=true;
  // Leases precede metadata they cover. The incoming frozen program belongs
  // to the caller; its parse/storage budget is separate from this runtime.
  std::optional<local::MemoryReservation> planning_lease,closed_lease;
  std::string identity;std::optional<symmetry::ZnSwapExecutionPlan> closed;
  Phase(comm,[&]{
    if(const char* text=std::getenv("SAM_ZN_SPLIT_FROM_GROUP")){
      const std::string value(text);Require(value=="0"||value=="1","SAM_ZN_SPLIT_FROM_GROUP must be 0 or 1");split_from_groups=value=="1";
    }
    if(const char* text=std::getenv("SAM_ZN_CENTER_PARALLEL")){
      const std::string value(text);Require(value=="0"||value=="1","SAM_ZN_CENTER_PARALLEL must be 0 or 1");center_parallel=value=="1";
    }
    if(const char* text=std::getenv("SAM_ZN_MERGE_CUT_HANDOFF")){
      const std::string_view value(text);Require(value=="0"||value=="1","SAM_ZN_MERGE_CUT_HANDOFF must be 0 or 1");
      merge_cut_handoff=value=="1";
    }
    if(const char* text=std::getenv("SAM_ZN_MERGE_CUT_STREAMING")){
      const std::string_view value(text);Require(value=="0"||value=="1","SAM_ZN_MERGE_CUT_STREAMING must be 0 or 1");
      merge_cut_streaming=value=="1";
    }
    planning_lease.emplace(session.ledger()->ReserveWorkspace(PlanningWorkspace(program)));
    closed=symmetry::BuildZnSwapExecutionPlan(program);
    // BuildZnSwapExecutionPlan has authenticated EVERY original operation by
    // deterministic rebuild. Exact agreement on the small scientific spec
    // therefore also agrees the whole route, without another large JSON DOM.
    identity=distributed::SwapSpecToJson(program.spec).dump()+program.fingerprint;
    Require(options.tensor.tile&&options.gate.output_tile==options.tensor.tile,"Zn gate/tensor tiles must match and be positive");
    Require(options.tensor.frame_elements&&options.gate.route_frame_elements,"Zn route frames must be positive");
    Require(session.ledger()->available_headroom().available_total_bytes.has_value(),"Zn runtime requires an explicit total-memory budget");
    closed_lease.emplace(session.ledger()->ReserveResident(ClosedPlanBytes(*closed)));
  });
  Agree(comm,1,[&](S){return U(identity.size());});
  Agree(comm,identity.size(),[&](S i){return U(static_cast<unsigned char>(identity[i]));});
  const std::array<U,33> metadata{options.tensor.tile,options.tensor.frame_elements,
    options.tensor.factor_workspace_limit_bytes,static_cast<U>(options.tensor.center_lq_route),
    options.gate.output_tile,options.gate.route_frame_elements,options.gate.max_pair_elements,
    Bits(options.gate.charge_leakage_tolerance),options.reflection_partners?1ULL:0ULL,
    Bits(options.partner_rtol),Bits(options.partner_atol),options.retain_complete_spectra?1ULL:0ULL,
    observer.split?1ULL:0ULL,observer.measurement?1ULL:0ULL,observer.operation?1ULL:0ULL,
    options.tensor.route_policy.admitted_workspace_bytes,split_from_groups?1ULL:0ULL,center_parallel?1ULL:0ULL,
    continuation?1ULL:0ULL,continuation?continuation->next_operation:0,merge_cut_handoff?1ULL:0ULL,
    options.measurement.compact_limit_bytes,options.measurement.streamed_limit_bytes,
    options.measurement.max_batch_terms,options.measurement.max_workers,
    options.measurement.reuse_environment?1ULL:0ULL,observer.measurement_stage?1ULL:0ULL,
    options.measurement.parallel_route_mapping?1ULL:0ULL,options.measurement.max_team_ranks,merge_cut_streaming?1ULL:0ULL,
    continuation&&continuation->measurement_pending?1ULL:0ULL,checkpoint?1ULL:0ULL,
    checkpoint&&checkpoint->can_stream_final_rx()?1ULL:0ULL};
  Agree(comm,metadata.size(),[&](S i){return metadata[i];});
  Phase(comm,[&]{std::string().swap(identity);planning_lease.reset();});
  std::optional<local::MemoryReservation> work_lease;
  NativeZnSwapState result;std::vector<Site> sites;
  std::optional<symmetry::ZnColumnBasis> basis;
  std::array<std::optional<symmetry::ZnColumnProduct>,4> products;
  std::optional<symmetry::ZnChargeSpace> single_physical;
  std::vector<std::vector<double>> paired_z;
  std::vector<std::vector<double>> z;
  const S first=continuation?continuation->next_operation:0;
  S center=0;
  Phase(comm,[&]{
    // Conservative small metadata/basis envelope; numeric native tensors and
    // all provider/gate workspaces retain their own actual reservations.
    const S small=local::CheckedAdd({local::CheckedMultiply({512,program.spec.grid.rows,
      local::CheckedPowerOfTwo(program.spec.grid.rows)}),local::CheckedMultiply({program.spec.grid.columns,4096})});
    const S grouped_metadata=grouped?local::CheckedAdd({sizeof(products),
      local::CheckedMultiply({sizeof(double),local::CheckedPowerOfTwo(2*program.spec.grid.rows)})}):0;
    work_lease.emplace(session.ledger()->ReserveWorkspace(local::CheckedAdd({small,grouped_metadata})));
    basis.emplace(program.spec.grid.rows);z=ZWeights(*basis);
    if(grouped){
      single_physical.emplace(symmetry::ZnChargeSpace::Physical(*basis));
      for(S width=1;width<=closed->max_live_block_columns;++width)products[width].emplace(*single_physical,width);
      if(products[2])paired_z=ZnGroupedTotalZWeights(*basis,*products[2]);
    }
    sites.reserve(program.spec.grid.columns);
    if(continuation){
      using Kind=distributed::SwapOperationKind;
      const bool pending=continuation->measurement_pending;
      Require(first&&first<=program.operations.size()&&(!pending||first<program.operations.size()),
              "Zn continuation ordinal is outside the program");
      const auto& measurement=program.operations[first-(pending?0:1)];
      Require(measurement.kind==Kind::kMeasurement,"Zn continuation is not at a measurement boundary");
      result=std::move(continuation->state);
      const auto& layout=pending?measurement.before:measurement.after;
      const auto& groups=layout.columns;
      Require(result.metadata_lease&&result.metadata_lease->BelongsTo(session.ledger())&&
              result.completed_steps==measurement.step&&std::isfinite(result.log_retained_weight_product)&&
              result.columns.size()==program.spec.grid.columns&&result.tensors.size()==groups.size(),
              "Zn continuation state metadata differs from the program or session");
      center=result.center;
      S offset=0;
      for(S i=0;i<groups.size();++i){
        const auto& columns=groups[i];auto& tensor=result.tensors[i];
        Require(columns.size()<=result.columns.size()-offset&&
                std::equal(columns.begin(),columns.end(),result.columns.begin()+offset)&&tensor.layout&&
                tensor.blocks.size()==tensor.layout->blocks().size(),"Zn continuation site metadata differs");
        for(const auto& block:tensor.blocks){
          const auto& v=block.matrix;
          Require(v.tile==options.tensor.tile&&v.grid_identity==session.grid_identity()&&
                  v.lease&&v.lease->BelongsTo(session.ledger()),"Zn continuation block belongs to another session or tile");
        }
        sites.emplace_back();sites.back().columns=columns;sites.back().one=std::move(tensor);
        offset+=columns.size();
      }
      Require(offset==result.columns.size(),"Zn continuation physical columns are incomplete");
      CheckState(sites,center,layout);
      result.columns.clear();result.tensors.clear();
    }else{
      result.metadata_lease=std::make_shared<local::MemoryReservation>(session.ledger()->ReserveResident(
        local::CheckedMultiply({program.spec.grid.columns,sizeof(NativeZnTensor)+sizeof(S)})));
    }
    result.columns.reserve(program.spec.grid.columns);result.tensors.reserve(program.spec.grid.columns);
  });
  detail::NativeZnSectorExecutionContext sector_context;
  // Dedicated cache: center topology must not evict SVD subgroup sessions.
  detail::NativeZnSectorExecutionContext center_context;
  for(S at=first;at<program.operations.size();++at){
    const auto& op=program.operations[at];const double started=MPI_Wtime();
    NativeZnSwapOperationRecord record;
    if(op.kind!=distributed::SwapOperationKind::kInitialize)Phase(comm,[&]{
      CheckState(sites,center,op.before);
      if(merge_cut_handoff&&grouped)CheckRetainedBoundary(sites,op,at);
    });
    using Kind=distributed::SwapOperationKind;
    switch(op.kind){
      case Kind::kInitialize:{
        if(grouped){
          for(const auto& columns:op.after.columns){
            Site site;
            site.one=InitializeScalapackZnGroupedSite(session,*basis,*products[columns.size()],
                program.spec.initial.theta,options.tensor.tile);
            Phase(comm,[&]{site.columns=columns;sites.push_back(std::move(site));});
          }
          center=op.after.center;break;
        }
        std::optional<symmetry::ZnTensorLayout> layout;
        symmetry::ZnVector initial;
        Phase(comm,[&]{std::vector<S> boundary(program.spec.grid.rows,0);boundary[0]=1;
          layout.emplace(*basis,symmetry::ZnChargeSpace(boundary),symmetry::ZnChargeSpace(boundary));
          initial=basis->uniform_ry(program.spec.initial.theta);});
        for(const auto& columns:op.after.columns){
          Site site;Phase(comm,[&]{site.columns=columns;});
          site.one=AllocateScalapackZnTensor(session,*layout,options.tensor.tile);
          Phase(comm,[&]{for(S b=0;b<site.one.blocks.size();++b){const auto& block=layout->blocks()[b];
            EachLocal(session,site.one.blocks[b].matrix,[&](S row,S,ScalapackComplex128& out){
              const auto v=initial[basis->charge_offset(block.physical_charge)+row];out={v.real(),v.imag()};});}
            sites.push_back(std::move(site));});
        }center=op.after.center;break;
      }
      case Kind::kRX:{
        const auto* next=at+1<program.operations.size()?&program.operations[at+1]:nullptr;
        const bool stream=checkpoint&&checkpoint->can_stream_final_rx()&&next&&next->kind==Kind::kMeasurement&&
            next->step&&next->step-1==op.step&&detail::SameZnSwapLayout(op.before,op.after)&&
            detail::SameZnSwapLayout(op.after,next->before)&&detail::SameZnSwapLayout(next->before,next->after);
        if(stream){
          const auto tensor_at=[&](S i)->const NativeZnTensor&{return sites.at(i).one;};
          checkpoint->Begin(session,program,at+1,center,result.log_retained_weight_product,std::cref(tensor_at),true);
          streamed_measurement=at+1;
        }
        for(S i=0;i<sites.size();++i){
          auto& site=sites[i];
          if(grouped && site.columns.size()>1){
            for(S axis=0;axis<site.columns.size();++axis){
              const auto gate=ApplyScalapackZnGroupedRX(session,*basis,*products[site.columns.size()],site.one,axis,op.angle,options.gate);
              AddGate(record,gate);site.one=BindScalapackZnTensor(session,*site.one.layout,gate.matrices);
            }
          }else{
            const auto changed=ApplyScalapackZnColumnRX(session,*basis,*site.one.layout,Views(session,site.one),op.angle,options.gate);
            AddGate(record,changed);
            site.one=BindScalapackZnTensor(session,*site.one.layout,changed.matrices);
          }
          if(stream)checkpoint->SubmitFinalRxSite(session,i,site.one);
        }
        break;
      }
      case Kind::kZZ:{
        for(const auto& gate:closed->closed_zz[at]){
          const S i=FindColumn(sites,gate.first_column);
          if(grouped && sites[i].columns.size()>1){
            auto& site=sites[i];
            const auto a=std::find(site.columns.begin(),site.columns.end(),gate.first_column);
            const auto b=std::find(site.columns.begin(),site.columns.end(),gate.second_column);
            Require(a!=site.columns.end()&&b!=site.columns.end(),"Zn grouped ZZ lies across a live site boundary");
            const auto changed=ApplyScalapackZnGroupedZZ(session,*basis,*products[site.columns.size()],site.one,
                static_cast<S>(a-site.columns.begin()),static_cast<S>(b-site.columns.begin()),gate.angle,options.gate);
            AddGate(record,changed);
            if(a==b)++record.vertical_gate_calls;
            site.one=BindScalapackZnTensor(session,*site.one.layout,changed.matrices);
            continue;
          }
          if(gate.first_column==gate.second_column){
            record.gate_physical_seconds+=Vertical(session,*basis,sites[i],gate.first_column,gate.angle);
            ++record.vertical_gate_calls;++record.gate_calls;
          }
          else{
            Require(FindColumn(sites,gate.second_column)==i&&sites[i].columns.size()==2,"Zn horizontal gate columns are not in one merged block");
            const auto changed=ApplyScalapackZnHorizontalZZ(session,*basis,*sites[i].two.layout,Views(session,sites[i].two),gate.angle,options.gate);
            AddGate(record,changed);
            sites[i].two=BindScalapackZnTwoColumn(session,*sites[i].two.layout,changed.matrices);
          }
        }break;
      }
      case Kind::kMerge:{
        const S i=op.index;Site next;
        if(merge_cut_handoff&&grouped)next.retained=detail::FindZnMergeCutHandoff(program,at);
        if(next.retained){
          if(merge_cut_streaming){
            std::vector<S> permutation;
            Phase(comm,[&]{
              const auto& source=op.after.columns[i];
              const auto& target=program.operations[next.retained->split_operation].before.columns[i];
              for(const auto column:target){
                const auto found=std::find(source.begin(),source.end(),column);
                Require(found!=source.end(),"Zn streamed cut has an unknown future column");
                permutation.push_back(static_cast<S>(found-source.begin()));
              }
            });
            next.two=MergeRecutScalapackZnColumns(session,*single_physical,
                sites[i].one,sites[i].columns.size(),sites[i+1].one,sites[i+1].columns.size(),
                next.retained->target_left_width,permutation,options.tensor,&record.column_statistics);
            next.retained->cut_prepared=true;
            record.merge_route=record.column_statistics.merge_route;
            record.merge_cut_streamed=true;
          }else{
            const double merge_started=MPI_Wtime();
            next.two=MergeScalapackZnTensors(session,sites[i].one,sites[i+1].one,options.tensor,record.merge_route);
            record.column_statistics.merge_seconds=MPI_Wtime()-merge_started;
            record.column_statistics.merge_route=record.merge_route;
          }
          record.merge_pair_retained=true;
        }else if(grouped){next.one=MergeScalapackZnColumns(session,*single_physical,sites[i].one,sites[i].columns.size(),
              sites[i+1].one,sites[i+1].columns.size(),options.tensor,&record.column_statistics,merge_cut_streaming);
          record.merge_route=record.column_statistics.merge_route;}
        else next.two=MergeScalapackZnTensors(session,sites[i].one,sites[i+1].one,options.tensor,record.merge_route);
        Phase(comm,[&]{next.columns=op.after.columns[i];sites[i]=std::move(next);sites.erase(sites.begin()+i+1);});
        center=op.after.center;break;
      }
      case Kind::kPermute:{
        auto& site=sites[op.index];
        if(grouped){
          std::vector<S> permutation;
          Phase(comm,[&]{for(auto col:op.columns){
            const auto pos=std::find(site.columns.begin(),site.columns.end(),col);
            Require(pos!=site.columns.end(),"unknown column in Zn site permutation");
            permutation.push_back(static_cast<S>(pos-site.columns.begin()));
          }});
          const auto* next=at+1<program.operations.size()?&program.operations[at+1]:nullptr;
          const bool fuse=next&&next->kind==Kind::kSplit&&next->index==op.index;
          if(site.retained){
            const auto pending=*site.retained;
            if(!pending.cut_prepared)
              site.two=RecutScalapackZnColumns(session,*single_physical,site.two,site.columns.size(),
                  pending.source_left_width,pending.target_left_width,permutation,options.tensor,&record.column_statistics);
            site.retained->next_operation=pending.split_operation;
            site.retained->cut_prepared=true;
            record.cut_from_retained_pair=!pending.cut_prepared;
            record.permutation_fused_with_cut=true;
          }else if(fuse){
            Phase(comm,[&]{
              auto columns=next->left_columns;
              columns.insert(columns.end(),next->right_columns.begin(),next->right_columns.end());
              Require(columns==op.columns&&detail::SameZnSwapLayout(next->before,op.after),
                "Zn fused permutation does not match the following cut");
            });
            site.two=CutPermutedScalapackZnColumns(session,*single_physical,site.one,
                site.columns.size(),next->left_columns.size(),permutation,options.tensor,&record.column_statistics);
            site.one={};
            record.permutation_fused_with_cut=true;
          }else{
            site.one=PermuteScalapackZnColumns(session,*single_physical,site.one,permutation,options.tensor,&record.column_statistics);
          }
          Phase(comm,[&]{site.columns=op.after.columns[op.index];});
          ++record.permutation_calls;break;
        }
        const auto* following=at+1<program.operations.size()?&program.operations[at+1]:nullptr;
        if(following&&following->kind==Kind::kSplit&&following->index==op.index&&
            FuseSwapSvd(session,site.two,options.reflection_partners)){
          Phase(comm,[&]{
            Require(!site.swap_for_split&&following->left_columns.size()==1&&following->right_columns.size()==1&&
                following->left_columns[0]==site.columns[1]&&following->right_columns[0]==site.columns[0],"fused swap does not match next cut");
            site.swap_for_split=true;site.columns=op.after.columns[op.index];record.permutation_fused_with_cut=true;
          });++record.permutation_calls;break;
        }
        const auto& old=*site.two.layout;
        std::optional<symmetry::ZnTwoColumnLayout> next;
        Phase(comm,[&]{next.emplace(old.left(),old.second_physical(),old.first_physical(),old.right());});
        const auto changed=SwapScalapackZnColumns(session,old,Views(session,site.two),*next,options.gate);
        AddGate(record,changed,true);
        auto swapped=BindScalapackZnTwoColumn(session,*next,changed.matrices);
        Phase(comm,[&]{site.two=std::move(swapped);site.columns=op.after.columns[op.index];});break;
      }
      case Kind::kSplit:{
        const S i=op.index;auto& site=sites[i];NativeZnTwoColumn input;
        if(grouped){
          if(site.retained){
            const auto pending=*site.retained;
            if(!pending.cut_prepared&&pending.source_left_width!=pending.target_left_width){
              std::vector<S> permutation;
              Phase(comm,[&]{
                permutation.resize(site.columns.size());
                for(S j=0;j<permutation.size();++j)permutation[j]=j;
              });
              site.two=RecutScalapackZnColumns(session,*single_physical,site.two,site.columns.size(),
                  pending.source_left_width,pending.target_left_width,permutation,options.tensor,&record.column_statistics);
            }
            site.retained.reset();
            record.cut_from_retained_pair=!pending.cut_prepared;
          }
          if(site.two.layout){
            Phase(comm,[&]{
              Require(site.two.layout->first_physical()==products[op.left_columns.size()]->space()&&
                      site.two.layout->second_physical()==products[op.right_columns.size()]->space(),
                      "Zn prepared cut physical spaces differ from the frozen split");
            });
            input=std::move(site.two);
            record.used_prepared_cut=true;
          }else{
            input=CutScalapackZnColumns(session,*single_physical,site.one,site.columns.size(),op.left_columns.size(),options.tensor,&record.column_statistics);
            site.one={};
          }
        }else input=std::move(sites[i].two);
        const auto layout=input.layout;
        auto views=Views(session,input);
        const local::ZnTruncationConfig config{program.spec.numerics.chi_max,program.spec.numerics.trunc_tol,
          options.reflection_partners,options.partner_rtol,options.partner_atol};
        const auto side=op.absorb==distributed::SwapAbsorbSide::kLeft?NativeZnLambdaSide::kLeft:NativeZnLambdaSide::kRight;
        // The frozen split operation fixes physical spaces and absorption;
        // these blocks are consumed by the next compiled MPS operation on the
        // existing session. No speculative grid hint is introduced.
        const NativeZnSplitConsumer consumer{*layout,side,options.tensor,session.grid(),session.rank_order()};
        const bool swapped=sites[i].swap_for_split;
        record.used_prepared_cut=record.used_prepared_cut||swapped;
        NativeZnSvdResult svd;NativeZnTensorPair pair;
        if(split_from_groups){
          input={};
          auto split=FactorAndSplitScalapackZnConsuming(session,std::move(views),config,consumer,
              swapped,options.retain_complete_spectra,&sector_context);
          svd=std::move(split.svd);pair=std::move(split.tensors);
          record.split_direct_from_sector_groups=split.direct_from_sector_groups;
        }else{
          svd=swapped?FactorizeScalapackZnSwappedSvdConsuming(session,views,*layout,config,
              options.tensor.factor_workspace_limit_bytes,true,options.retain_complete_spectra):
            FactorizeScalapackZnSvdConsuming(session,views,config,options.tensor.factor_workspace_limit_bytes,
              true,NativeWideSvdRoute::kNativeLq,options.retain_complete_spectra);
          views.clear();input={};
          pair=SplitScalapackZnSvd(session,*layout,svd,side,options.tensor);
        }
        Phase(comm,[&]{
          result.log_retained_weight_product+=std::log(svd.truncation.kept_weight/svd.truncation.total_weight);
          if(observer.split)observer.split(at,svd);
          Site left,right;left.columns=op.left_columns;right.columns=op.right_columns;
          left.one=std::move(pair.left);right.one=std::move(pair.right);
          sites[i]=std::move(left);sites.insert(sites.begin()+i+1,std::move(right));
        });center=op.after.center;break;
      }
      case Kind::kMoveCenter:{
        while(center!=op.target_center){
          const bool forward=center<op.target_center;const S i=forward?center:center-1;
          const auto direction=forward?NativeZnCenterDirection::kRight:NativeZnCenterDirection::kLeft;
          auto pair=center_parallel?
            CenterScalapackZnPairGrouped(session,sites[i].one,sites[i+1].one,direction,options.tensor,&center_context):
            CenterScalapackZnPair(session,sites[i].one,sites[i+1].one,direction,options.tensor);
          AddCenter(record,pair);
          sites[i].one=std::move(pair.left);sites[i+1].one=std::move(pair.right);center=forward?center+1:center-1;
        }break;
      }
      case Kind::kMeasurement:{
        const bool save=checkpoint&&op.step;
        if(save){
          if(streamed_measurement==at)checkpoint->StartMeasurement();
          else{
            const auto tensor_at=[&](S i)->const NativeZnTensor&{return sites.at(i).one;};
            checkpoint->Begin(session,program,at,center,result.log_retained_weight_product,std::cref(tensor_at));
          }
        }
        std::optional<NativeZnMoments> measured;
        std::exception_ptr measurement_error;
        try{
          NativeZnMomentSweep sweep(session,sites.front().one.layout->left(),options.tensor.tile,options.measurement,center);
          for(S i=0;i<sites.size();++i){
            const auto& site=sites[i];
            const auto& weights=site.columns.size()==1?z:paired_z;
            const auto emit=[&](const NativeZnMomentProgress& progress){
              observer.measurement_stage({at,op.step,i,sites.size(),site.columns,*site.one.layout,progress});
            };
            const NativeZnMomentProgressObserver progress=observer.measurement_stage?
                NativeZnMomentProgressObserver(std::cref(emit)):NativeZnMomentProgressObserver{};
            sweep.Advance(*site.one.layout,Views(session,site.one),weights,progress);
          }
          const auto value=sweep.Finalize(program.spec.grid.rows*program.spec.grid.columns);
          Phase(comm,[&]{if(observer.measurement)observer.measurement(op.step,value);});
          measured=value;
        }catch(...){measurement_error=std::current_exception();}
        if(save){
          checkpoint->Finish(session,measured);
          record.checkpoint_timing=checkpoint->last_receipt().checkpoint_timing;
          streamed_measurement.reset();
        }
        if(measurement_error)std::rethrow_exception(measurement_error);
        result.completed_steps=op.step;break;
      }
    }
    Phase(comm,[&]{
      if(streamed_measurement==at+1)checkpoint->ValidateFinalRx();
      CheckState(sites,center,op.after);
    });
    record.operation=at;record.step=op.step;record.center=center;record.elapsed_seconds=MPI_Wtime()-started;
    Mpi(MPI_Allreduce(&record.elapsed_seconds,&record.maximum_member_seconds,1,MPI_DOUBLE,MPI_MAX,comm));
    record.resident_bytes=session.ledger()->resident_bytes();record.workspace_bytes=session.ledger()->workspace_bytes();
    record.peak_total_bytes=session.ledger()->peak_total_bytes();record.log_retained_weight_product=result.log_retained_weight_product;
    Phase(comm,[&]{if(observer.operation)observer.operation(record);});
  }
  Phase(comm,[&]{
    Require(result.completed_steps==program.spec.steps,"Zn runtime did not reach final measurement");
    for(auto& site:sites){
      Require(!site.retained&&site.one.layout&&(grouped||site.columns.size()==1),"Zn final site is not exportable");
      result.columns.insert(result.columns.end(),site.columns.begin(),site.columns.end());
      result.tensors.push_back(std::move(site.one));}
    result.center=center;
  });
  return result;
}
} // namespace sam::platform
