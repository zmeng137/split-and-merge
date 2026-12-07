#include "native_live_forward.h"
#include "mps/native/mpi_native_tensor_runtime.h"
#include "symmetry/distributed/scalapack_zn_grouped_gates.h"
#include <chrono>

namespace sam::mpo_measurement::live {
namespace {
namespace p=platform;
namespace n=p::native_runtime;
using S=std::size_t;
using Clock=std::chrono::steady_clock;
using local::CheckedAdd;
using local::CheckedMultiply;

p::NativeZnSwapState InitialSource(const p::ScalapackNativeGemm& s,const distributed::SwapProgram& program,
    const ForwardPlan& plan,const p::NativeZnSwapOptions& options,const p::NativeZnSwapObserver& observer){
  const auto comm=s.borrowed_communicator();
  const auto& boundary=program.operations.at(plan.operation).after;
  const S rows=program.spec.grid.rows,columns=program.spec.grid.columns,tile=options.tensor.tile;
  p::NativeZnSwapState state;
  std::optional<local::MemoryReservation> scratch;
  std::optional<symmetry::ZnColumnBasis> basis;
  std::array<std::optional<symmetry::ZnColumnProduct>,2> products;
  std::array<std::vector<std::vector<double>>,2> weights;
  const auto start=Clock::now();
  n::Phase(comm,[&]{
    const bool paired=std::any_of(boundary.columns.begin(),boundary.columns.end(),
                                [](const auto& group){return group.size()==2;});
    const S dim=local::CheckedPowerOfTwo(rows);
    scratch.emplace(s.ledger()->ReserveWorkspace(CheckedAdd({8192,CheckedMultiply({512,rows,dim}),
        paired?CheckedMultiply({sizeof(double),dim,dim}):0,CheckedMultiply({4096,columns})})));
    basis.emplace(rows);
    auto physical=symmetry::ZnChargeSpace::Physical(*basis);
    for(const auto& group:boundary.columns){
      const auto i=group.size()-1;
      if(products.at(i))continue;
      products[i].emplace(physical,i+1);
      weights[i]=p::ZnGroupedTotalZWeights(*basis,*products[i]);
    }
    state.metadata_lease=std::make_shared<local::MemoryReservation>(s.ledger()->ReserveResident(
        CheckedMultiply({columns,sizeof(p::NativeZnTensor)+sizeof(S)})));
    state.columns.reserve(columns);state.tensors.reserve(boundary.columns.size());state.center=boundary.center;
  });
  for(const auto& group:boundary.columns){
    auto tensor=p::InitializeScalapackZnGroupedSite(s,*basis,*products.at(group.size()-1),program.spec.initial.theta,tile);
    n::Phase(comm,[&]{state.columns.insert(state.columns.end(),group.begin(),group.end());
                      state.tensors.push_back(std::move(tensor));});
  }
  const auto measure_start=Clock::now();
  auto record=[&](S operation,double elapsed){
    p::NativeZnSwapOperationRecord r;
    r.operation=operation;r.center=state.center;r.elapsed_seconds=elapsed;
    n::Reduce(comm,&r.elapsed_seconds,&r.maximum_member_seconds,1,MPI_DOUBLE,MPI_MAX);
    r.resident_bytes=s.ledger()->resident_bytes();r.workspace_bytes=s.ledger()->workspace_bytes();
    r.peak_total_bytes=s.ledger()->peak_total_bytes();
    n::Phase(comm,[&]{if(observer.operation)observer.operation(r);});
  };
  record(0,std::chrono::duration<double>(measure_start-start).count());
  p::NativeZnMomentSweep sweep(s,state.tensors.front().layout->left(),tile,options.measurement,state.center);
  for(S i=0;i<state.tensors.size();++i){
    const auto& tensor=state.tensors[i];const auto& group=boundary.columns[i];
    std::optional<local::MemoryReservation> view_lease;
    std::vector<p::NativeGemmMatrixView> views;
    p::NativeZnMomentProgressObserver progress;
    n::Phase(comm,[&]{
      view_lease.emplace(s.ledger()->ReserveWorkspace(CheckedMultiply({tensor.blocks.size(),sizeof(p::NativeGemmMatrixView)})));
      views.reserve(tensor.blocks.size());
      for(const auto& block:tensor.blocks)views.push_back(block.matrix);
      if(observer.measurement_stage)progress=[&](const auto& event){
        observer.measurement_stage({plan.operation,0,i,state.tensors.size(),group,*tensor.layout,event});
      };
    });
    sweep.Advance(*tensor.layout,views,weights.at(group.size()-1),progress);
  }
  auto value=sweep.Finalize(CheckedMultiply({rows,columns}));
  n::Phase(comm,[&]{observer.measurement(0,value);});
  record(plan.operation,std::chrono::duration<double>(Clock::now()-measure_start).count());
  return state;
}
}

ForwardResult RunForward(const p::ScalapackNativeGemm& s,const distributed::SwapProgram& full,
    const ForwardPlan& plan,const p::NativeZnSwapOptions& options,const p::NativeZnSwapObserver& callbacks){
  ForwardResult result;
  p::NativeZnSwapObserver observer;
  n::Phase(s.borrowed_communicator(),[&]{
    observer=callbacks;
    observer.measurement=[&](S step,const p::NativeZnMoments& value){
      n::Require(step==result.measurements&&step<=plan.step&&std::isfinite(value.norm2)&&value.norm2>0&&
                 std::isfinite(value.mz)&&std::isfinite(value.mz2),"invalid ordinary moment/sequence");
      result.last=value;++result.measurements;
      if(callbacks.measurement)callbacks.measurement(step,value);
    };
  });
  result.state=plan.step?p::RunScalapackZnSwap(s,plan.prefix?*plan.prefix:full,options,observer):
                         InitialSource(s,full,plan,options,observer);
  n::Phase(s.borrowed_communicator(),[&]{
    n::Require(result.state.completed_steps==plan.step&&result.measurements==plan.step+1,
               "live forward source coverage differs");
  });
  return result;
}

MpsSiteMap BindSource(const p::ScalapackNativeGemm& s,const ForwardResult& forward,
    const distributed::SwapProgram& full,const ForwardPlan& plan,const Sha256Digest& generation,
    const Sha256Digest& instance){
  const auto& state=forward.state;
  MpsSiteMap map{generation,instance,state.center,forward.last.norm2,{}};
  n::Phase(s.borrowed_communicator(),[&]{
    const auto& boundary=full.operations.at(plan.operation);
    n::Require(boundary.kind==distributed::SwapOperationKind::kMeasurement&&boundary.step==state.completed_steps&&
        boundary.after.center==state.center&&boundary.after.columns.size()==state.tensors.size()&&
        state.metadata_lease&&state.metadata_lease->BelongsTo(s.ledger()),"live source boundary/session differs");
    const auto h=full.spec.grid.rows;
    symmetry::ZnColumnBasis basis(h);
    const auto physical=symmetry::ZnChargeSpace::Physical(basis);
    map.sites.reserve(state.tensors.size());
    S offset=0;
    for(S i=0;i<state.tensors.size();++i){
      const auto& group=boundary.after.columns[i];const auto& t=state.tensors[i];
      n::Require(!group.empty()&&group.size()<=2&&t.layout&&
          t.layout->physical()==symmetry::ZnColumnProduct(physical,group.size()).space()&&
          t.blocks.size()==t.layout->blocks().size()&&(!i||state.tensors[i-1].layout->right()==t.layout->left()),
          "live source grouped tensor dimensions differ");
      for(const auto& block:t.blocks)n::Require(block.matrix.grid_identity==s.grid_identity()&&
          block.matrix.lease&&block.matrix.lease->BelongsTo(s.ledger()),"live tensor belongs to different session");
      map.sites.push_back({offset,{group[0],group.size()==2?group[1]:0}});
      offset=CheckedAdd({offset,CheckedMultiply({h,group.size()})});
    }
    map.Validate(h,state.columns,state.center,state.tensors.size());
  });
  return map;
}
}
