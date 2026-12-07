#include "native_live_forward.h"
#include "native_core_compat.h"
#include "native_live_history.h"
#include "native_live_profile.h"
#include "native_live_export.h"
#include "native_live_service.h"
#include "native_saved_source.h"
#include "platforms/lingsheng/thread_policy.h"
#include "native_blas_policy.h"
#include <chrono>
#include <iostream>
#include <omp.h>

namespace {
using namespace sam;
using namespace mpo_measurement::worker_io;
namespace live=mpo_measurement::live;
namespace p=platform;
using Clock=std::chrono::steady_clock;
double Seconds(Clock::time_point start){return std::chrono::duration<double>(Clock::now()-start).count();}
std::string Hash(const J& value){return Sha256Hex(a::HashBytes(value.dump()));}
p::NativeZnSwapOptions ForwardOptions(const J& cfg){
  p::NativeZnSwapOptions o;
  o.tensor.tile=Num(cfg,"tile");o.gate.output_tile=o.tensor.tile;
  o.tensor.frame_elements=Num(cfg,"frame");o.gate.route_frame_elements=o.tensor.frame_elements;
  o.tensor.factor_workspace_limit_bytes=Num(cfg,"factor_workspace_bytes");
  mpo_measurement::core_compat::ForwardRoutePolicy(o,cfg.value("zz_route_workspace_bytes",S{0}),
      cfg.value("layout_handoff",false));
  o.reflection_partners=cfg.value("reflection_partners",false);
  o.partner_rtol=cfg.value("partner_rtol",o.partner_rtol);o.partner_atol=cfg.value("partner_atol",o.partner_atol);
  if(cfg.contains("measurement")){
    const auto& m=cfg.at("measurement");auto& v=o.measurement;
    v.compact_limit_bytes=m.value("compact_limit_bytes",v.compact_limit_bytes);
    v.streamed_limit_bytes=m.value("streamed_limit_bytes",v.streamed_limit_bytes);
    v.max_batch_terms=m.value("max_batch_terms",v.max_batch_terms);v.max_workers=m.value("max_workers",v.max_workers);
    v.max_team_ranks=m.value("max_team_ranks",v.max_team_ranks);v.reuse_environment=m.value("reuse_environment",v.reuse_environment);
    v.parallel_route_mapping=m.value("parallel_route_mapping",v.parallel_route_mapping);
  }
  return o;
}
J Binding(const J& member,const Group& group,S expected){
  const auto cpus=member.at("cpus").get<std::vector<S>>();const auto host=Line("/proc/sys/kernel/hostname");
  auto main=CpuMask("/proc/self/status",cpus.size());
  Require(host==member.at("host")&&group.path==member.at("cgroup")&&
      !main.empty()&&std::includes(cpus.begin(),cpus.end(),main.begin(),main.end()),"forward host/cgroup/main binding differs");
  std::vector<std::vector<S>> masks(expected);int actual=0,invalid=0;
#pragma omp parallel reduction(max:invalid)
  {
#pragma omp single
    actual=omp_get_num_threads();
    try{
      const auto i=S(omp_get_thread_num());
      if(i>=expected)invalid=1;
      else{masks[i]=CpuMask("/proc/thread-self/status",cpus.size());
        if(masks[i].empty()||!std::includes(cpus.begin(),cpus.end(),masks[i].begin(),masks[i].end()))invalid=1;}
    }catch(const std::exception&){invalid=1;}
  }
  Require(!invalid&&S(actual)==expected&&expected<=cpus.size(),"forward thread binding differs");
  return {{"host",host},{"cgroup",group.path},{"main_mask",main},{"thread_masks",masks},{"library_threads",expected},
          {"blas_provider",mpo_measurement::blas_policy::Name()}};
}
struct ParentExit {fs::path root;std::string run;S rank=0;};
void Run(int argc,char** argv,int rank,int size,ParentExit& exit){
  const auto comm=MPI_COMM_WORLD;J cfg,member,observed;Group group;
  std::unique_ptr<lingsheng::ScopedThreadPolicy> threads;
  std::shared_ptr<local::MemoryLedger> ledger;
  std::optional<local::MemoryReservation> config_memory,program_memory,profile_memory;
  std::optional<distributed::SwapProgram> full;
  live::ForwardPlan plan{};std::string pin;
  bool matched_saved=false;
  rt::Phase(comm,[&]{
    Require(argc==5,"usage: native_live_run CONFIG SHA256 LENGTH METADATA_BYTES");
    pin=argv[2];const S length=std::stoull(argv[3]),cap=std::stoull(argv[4]);
    cfg=ReadJson(argv[1],length,a::Digest(pin),cap);
    const auto& parent=cfg.at("forward");Require(parent.at("budgets").size()==S(size),"forward launcher rank count differs");
    member=parent.at("budgets").at(rank);
    local::LocalMemoryBudget budget{Num(member,"max_tensor_bytes"),Num(member,"max_workspace_bytes"),Num(member,"max_total_bytes")};
    ledger=local::MemoryLedger::Create(budget);
    config_memory.emplace(ledger->ReserveResident(JsonCost(length)));
    profile_memory.emplace(ledger->ReserveResident(Num(parent,"callback_bytes")));
    const auto path=fs::path(Text(cfg,"program"));
    const auto bytes=fs::file_size(path);const auto envelope=CheckedAdd({1U<<20,CheckedMultiply({256,S(bytes)})});
    Require(envelope<=Num(parent,"program_metadata_bytes"),"forward compiled program exceeds metadata cap");
    program_memory.emplace(ledger->ReserveResident(envelope));const auto raw=Raw(path,bytes);
    Require(Sha256Hex(a::HashBytes(raw))==Text(cfg,"program_sha256"),"forward program SHA differs");
    full=distributed::ParseAuthenticatedSwapProgram(torus::Json::parse(raw));
    if(cfg.contains("saved_state")){
      const auto& saved=cfg.at("saved_state");
      Require(saved.at("program")==cfg.at("program")&&saved.at("program_sha256")==cfg.at("program_sha256"),
              "saved program identity differs");
      const S step=Num(saved,"completed_steps"),operation=Num(saved,"completed_operation");
      Require(operation<full->operations.size()&&full->operations[operation].kind==distributed::SwapOperationKind::kMeasurement&&
              full->operations[operation].step==step&&step<=full->spec.steps,"invalid saved program boundary");
      // Preserve the shortened exporter program only when re-export is requested.
      if(parent.contains("state_export")&&step!=full->spec.steps)
        plan=live::PlanForward(*full,full->spec.steps-step);
      else plan={step,operation,{}};
      Require(plan.operation==operation,"saved export boundary differs");
      Require(!cfg.contains("performance_only")||cfg.at("performance_only").is_boolean(),"invalid saved measurement mode");
      matched_saved=!cfg.value("performance_only",true);
      if(matched_saved){
        const auto& ref=cfg.at("operator_reference");
        const auto target_pin=Text(ref,"program_sha256");
        if(target_pin==Text(cfg,"program_sha256")){
          live::ValidateSavedWindow(*full,*full,plan,ref,Num(cfg,"depth"));
        }else{
          const auto target_path=fs::path(Text(ref,"program"));
          const S target_bytes=fs::file_size(target_path);
          const auto target_envelope=CheckedAdd({1U<<20,CheckedMultiply({256,target_bytes})});
          Require(CheckedAdd({envelope,target_envelope})<=Num(parent,"program_metadata_bytes"),
                  "saved and operator programs together exceed metadata cap");
          auto target_memory=ledger->ReserveResident(target_envelope);
          const auto target_raw=Raw(target_path,target_bytes);
          Require(Sha256Hex(a::HashBytes(target_raw))==target_pin,"operator program SHA differs");
          const auto target=distributed::ParseAuthenticatedSwapProgram(torus::Json::parse(target_raw));
          live::ValidateSavedWindow(*full,target,plan,ref,Num(cfg,"depth"));
        }
      }
    }else plan=live::PlanForward(*full,Num(cfg,"depth"));
    Require(plan.step==Num(cfg,"source_step")&&plan.operation==Num(cfg,"source_operation"),
            "native authenticated boundary differs from preparation timeline");
    exit={Text(cfg,"output"),Text(cfg,"session"),S(rank)};
    const auto wanted=Num(member,"threads");
    threads=mpo_measurement::blas_policy::Apply(wanted);
    Require(threads&&threads->applied_threads()==wanted,"forward linked math library thread getter differs");
    group=Cgroup();observed=Binding(member,group,threads->applied_threads());
  });
  AgreeDigest(comm,a::Digest(pin));
  auto& parent=cfg.at("forward");
  auto assembly=p::BuildScalapackNativeGemmForAssembly(comm,parent.at("grid").get<std::array<S,2>>(),
      parent.at("rank_order").get<std::vector<S>>(),ledger,Num(parent,"safety"));
  auto s=assembly.TakeBackend();
  const auto root=exit.root;const auto name=std::to_string(rank);
  const auto started=Clock::now();double evolution_s=0,ordinary_s=0,export_s=0;
  WriteTiming profile_io;
  live::StepTiming current_step;
  p::NativeZnSwapObserver obs;p::NativeZnSwapOptions opts;
  Clock::time_point last_moment_progress{};
  rt::Phase(comm,[&]{
    opts=ForwardOptions(parent);
    if(parent.value("detailed_profile",false))obs.split=[&](S operation,const p::NativeZnSvdResult& value){
      auto row=live::ForwardSplitProfile(value);row.update({{"session",exit.run},{"operation",operation},{"rank",rank}});
      Write(root/("split-"+std::to_string(operation)+"-rank-"+name+".json"),row,false,&profile_io);
    };
    obs.measurement=[&](S step,const p::NativeZnMoments& m){
      if(!rank)Write(root/("moment-"+std::to_string(step)+".json"),{{"session",exit.run},{"step",step},
        {"norm2",m.norm2},{"mz",m.mz},{"mz2",m.mz2},{"imaginary_residual",m.imaginary_relative_residual}});
    };
    obs.measurement_stage=[&](const p::NativeZnSwapMeasurementStage& e){
      const auto now=Clock::now();
      const bool complete=e.progress.total_terms&&e.progress.completed_terms==e.progress.total_terms;
      if(!complete&&std::chrono::duration<double>(now-last_moment_progress).count()<30)return;
      last_moment_progress=now;
      Write(root/("ordinary-progress-"+name+".json"),{{"session",exit.run},{"operation",e.operation},
        {"step",e.step},{"site",e.site_index},{"stage",e.progress.stage},{"completed",e.progress.completed_terms},
        {"total",e.progress.total_terms},{"elapsed_seconds",e.progress.elapsed_seconds}},true);
    };
    obs.operation=[&](const auto& e){
      if(parent.value("detailed_profile",false)){
        auto row=live::ForwardOperationProfile(e,full->operations.at(e.operation));
        row.update({{"session",exit.run},{"rank",rank}});
        Write(root/("operation-"+std::to_string(e.operation)+"-rank-"+name+".json"),row,false,&profile_io);
      }
      const bool measure=full->operations.at(e.operation).kind==distributed::SwapOperationKind::kMeasurement;
      (measure?ordinary_s:evolution_s)+=e.elapsed_seconds;
      current_step.Record(measure,e.elapsed_seconds);
      if(measure){
        Write(root/("step-"+std::to_string(e.step)+"-rank-"+name+".json"),{{"session",exit.run},{"step",e.step},
          {"last_operation",e.operation},{"operations",current_step.operations},
          {"ordinary_seconds",current_step.ordinary},{"evolution_seconds",current_step.evolution}});
        current_step={};
      }
      Write(root/("forward-"+name+".json"),{{"session",exit.run},{"operation",e.operation},{"step",e.step},
        {"elapsed_seconds",e.elapsed_seconds},{"ordinary_seconds",ordinary_s},{"evolution_seconds",evolution_s},
        {"peak_total_bytes",e.peak_total_bytes}},true);
    };
  });
  if(cfg.contains("saved_state")&&!rank)Write(root/"restore-start.json",{{"session",exit.run},{"step",plan.step}});
  J restore_profile;
  auto forward=cfg.contains("saved_state")?live::RestoreSource(s,*full,plan,cfg.at("saved_state"),opts.tensor.tile,restore_profile):
    live::RunForward(s,*full,plan,opts,obs);
  const double forward_wall=Seconds(started);
  if(parent.contains("state_export"))export_s=live::ExportBoundary(s,forward.state,forward.last,
      plan.prefix?*plan.prefix:*full,parent.at("state_export"),root,S(rank));
  const auto handoff_start=Clock::now();
  if(cfg.contains("saved_state"))rt::Phase(comm,[&]{
    Write(root/("restore-"+name+".json"),{{"session",exit.run},{"seconds",forward_wall},{"state_step",plan.step},
      {"state_operation",plan.operation},{"manifest_sha256",cfg.at("saved_state").at("manifest_sha256")},
      {"evolution_operations",0},{"ordinary_measurements",0},{"io_profile",restore_profile}});
  });
  if(Num(cfg,"depth")){
    J descriptor,source;std::vector<live::Layout> topology;
    rt::Phase(comm,[&]{
      const auto rows=full->spec.grid.rows;
      const auto& after=full->operations.at(plan.operation).after;
      S blocks=0;
      for(const auto& site:forward.state.tensors)blocks=CheckedAdd({blocks,site.blocks.size()});
      const auto metadata=CheckedAdd({32768,CheckedMultiply({1024,blocks}),
        CheckedMultiply({1024,rows,forward.state.columns.size()}),CheckedMultiply({256,S(size)})});
      Require(metadata<=profile_memory->bytes(),"live source descriptor exceeds retained callback budget");
      J widths=J::array(),bonds=J::array(),charges=J::array(),order=J::array(),shapes=J::array();
      for(S i=0;i<forward.state.tensors.size();++i){
        const auto& tensor=forward.state.tensors[i];Require(bool(tensor.layout),"returned source missing layout");
        const auto& layout=*tensor.layout;
        if(!i){charges.push_back(layout.left().multiplicities());bonds.push_back(layout.left().dimension());}
        charges.push_back(layout.right().multiplicities());bonds.push_back(layout.right().dimension());
        for(const auto& block:tensor.blocks)shapes.push_back(block.matrix.shape);
        widths.push_back(rows*after.columns.at(i).size());
        for(S c:after.columns[i])for(S row=0;row<rows;++row)order.push_back((c-1)*rows+row);
      }
      descriptor={{"session",exit.run},{"config",pin},{"program",cfg.at("program_sha256")},{"fingerprint",full->fingerprint},
        {"prefix_fingerprint",plan.prefix?plan.prefix->fingerprint:full->fingerprint},{"step",plan.step},
        {"operation",plan.operation},{"grid",s.grid()},{"rank_order",s.rank_order()},{"tile",opts.tensor.tile},
        {"groups",after.columns},{"center",forward.state.center},{"charge_bonds",charges},{"shapes",shapes},
        {"norm2",forward.last.norm2}};
      source={{"instance_sha256",Hash(descriptor)},{"program_sha256",cfg.at("program_sha256")},
        {"generation_sha256",cfg.at("generation_sha256")},{"source_step",plan.step},{"source_operation",plan.operation},
        {"physical_order",order},{"widths",widths},{"bonds",bonds},{"norm2",forward.last.norm2}};
      if(cfg.contains("saved_state")){
        const auto& ref=cfg.at("operator_reference");
        if(matched_saved)Require(order==ref.at("physical_order"),"restored source and operator spin orders differ");
        descriptor["measurement_scope"]=matched_saved?"saved_state_matched":"saved_state_performance";
        descriptor["matched_time"]=matched_saved;
        descriptor["state_manifest_sha256"]=cfg.at("saved_state").at("manifest_sha256");
        descriptor["operator_reference"]=ref;
        source["instance_sha256"]=Hash(descriptor);
        source["state_manifest_sha256"]=descriptor.at("state_manifest_sha256");
        source["operator_program_sha256"]=ref.at("program_sha256");
        source["operator_source_step"]=ref.at("source_step");
        source["operator_source_operation"]=ref.at("source_operation");
      }
      const auto room=ledger->available_headroom();
      Write(root/("room-"+name+".json"),{{"instance",source.at("instance_sha256")},{"local_rank",rank},
        {"transfer_metadata_bytes",mpo_measurement::lanes::TransferMetadataBytes(blocks)},
        {"route_minimum_bytes",p::NativeTensorRouteWorkspaceBytes(opts.tensor.frame_elements,s.logical_size())},
        {"resident",room.available_resident_bytes},{"workspace",room.available_workspace_bytes},{"total",*room.available_total_bytes}});
      if(!rank)Write(root/"source.json",{{"source",source},{"descriptor_wire",descriptor.dump()}});
    });
    const auto map=live::BindSource(s,forward,*full,plan,a::Digest(Text(source,"generation_sha256")),a::Digest(Text(source,"instance_sha256")));
    const auto topology_config=live::WaitPinnedConfiguration(s,root,"topology",Num(parent,"callback_bytes"),cfg.at("deadline"));
    rt::Phase(comm,[&]{
      Require(topology_config.at("session")==exit.run&&topology_config.at("instance")==source.at("instance_sha256"),
              "stale live team topology");
      for(const auto& team:topology_config.at("teams")){
        Require(Num(team,"tile")==opts.tensor.tile,"resident team source tensor tile differs");
        topology.push_back({team.at("parent_members").get<std::vector<S>>(),
          team.at("rank_order").get<std::vector<S>>(),team.at("grid").get<std::array<S,2>>()});
      }
    });
    live::LocalExit local;
    {
      live::Teams teams(s,forward.state,topology,opts.tensor.frame_elements,Num(parent,"distribution_workspace_bytes"));
      const auto& team=topology_config.at("teams").at(teams.id);std::string layout;
      rt::Phase(teams.comm,[&]{
        layout=Hash({{"source",source.at("instance_sha256")},{"grid",teams.grid},{"rank_order",teams.local().rank_order()},
                     {"parent_members",team.at("parent_members")},{"tile",opts.tensor.tile}});
        if(!teams.local().logical_rank())Write(root/("layout-"+Text(team,"id")+".json"),
          {{"layout_sha256",layout},{"source_instance_sha256",source.at("instance_sha256")},{"borrowed",teams.borrowed()}});
        Write(root/("handoff-"+name+".json"),{{"session",exit.run},{"source_step",plan.step},{"team",team.at("id")},
          {"distribution_seconds",Seconds(handoff_start)},{"borrowed",teams.borrowed()},
          {"wire_sent_bytes",teams.distribution.redistribution_wire_sent_bytes},
          {"explicit_communication_seconds",teams.distribution.redistribution_communication_seconds}});
      });
      local=live::Serve(teams,map,source,team,observed,member,layout,root/"inbox",Text(cfg,"plan"),cfg.at("deadline"));
    }
    local.Publish();
  }
  rt::Mpi(MPI_Barrier(comm));
  rt::Phase(comm,[&]{
    Require(threads->applied_threads()==Num(member,"threads"),"library thread count changed before parent exit");
    auto evidence=observed;evidence.update({{"session",exit.run},{"parent_rank",rank},{"allocation_rank",member.at("rank")},
      {"source_step",plan.step},{"ordinary_count",forward.measurements},{"forward_wall_seconds",forward_wall},
      {"evolution_seconds",evolution_s},{"ordinary_seconds",ordinary_s},{"peak_total_bytes",ledger->peak_total_bytes()},
      {"state_export_seconds",export_s},{"profile_serialization_seconds",profile_io.serialization},
      {"profile_publication_seconds",profile_io.publication},{"profile_files",profile_io.calls},{"profile_bytes",profile_io.bytes},
      {"cgroup_peak",MeasuredPeak(group)}});
    Write(root/("parent-"+name+".json"),evidence);
  });
}
}
int main(int argc,char** argv){
  int level=0,rank=-1,size=0;
  if(MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&level)!=MPI_SUCCESS)return 2;
  ParentExit exit;
  try{
    rt::Mpi(MPI_Comm_rank(MPI_COMM_WORLD,&rank));rt::Mpi(MPI_Comm_size(MPI_COMM_WORLD,&size));
    Require(level>=MPI_THREAD_FUNNELED,"live forward requires MPI_THREAD_FUNNELED");Run(argc,argv,rank,size,exit);
    rt::Mpi(MPI_Finalize());
    Write(exit.root/("finalize-"+std::to_string(rank)+".json"),{{"session",exit.run},{"parent_rank",rank},{"exit",0}});
    return 0;
  }catch(const std::exception& e){
    std::cerr<<"live forward rank="<<rank<<" "<<e.what()<<std::endl;
    try{if(!exit.root.empty())Write(exit.root/("fatal-"+std::to_string(rank)+".json"),{{"session",exit.run},{"reason",e.what()}});}
    catch(const std::exception&){}
    int done=0;MPI_Finalized(&done);if(!done)MPI_Abort(MPI_COMM_WORLD,3);return 3;
  }
}
