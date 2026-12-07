// One MPI launch per disjoint admitted resident team in the external allocation.
#include "native_preparation_window.h"
#include "native_worker_io.h"
#include "native_preparation_boundaries.h"
#include "native_preparation_profile.h"
#include "native_preparation_admission.h"
#include "native_operator_io.h"
#include "mps/native/mpi_native_tensor_runtime.h"
#include "platforms/lingsheng/thread_policy.h"
#include "native_blas_policy.h"
#include "json.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>
#include <omp.h>
#include <unistd.h>

namespace {
namespace x=sam::mpo_measurement::inverse;
namespace a=sam::mpo_measurement::artifact;
namespace rt=sam::platform::native_runtime;
namespace fs=std::filesystem;
using J=nlohmann::json;
using S=std::size_t;
using Team=x::PreparationTeam;
using sam::local::CheckedAdd;
using sam::local::CheckedMultiply;
using rt::Require;

using namespace sam::mpo_measurement::worker_io;
x::WindowPins Pins(const J& owner,const J& table){
  auto pin=[](const J& j,const char* key){return a::Digest(Text(j,key));};
  const auto& page=owner.at("page");
  return {Num(owner,"source_operation"),Num(owner,"source_step"),Num(owner,"target_step"),Num(owner,"site_count"),
    Num(owner,"depth"),Num(owner,"gate_count"),Num(table,"entry_count"),Num(page,"byte_length"),Num(table,"byte_length"),
    Text(owner,"query_id"),pin(owner,"id"),pin(owner,"logical_id"),pin(owner,"program_sha256"),pin(owner,"physical_sha256"),
    pin(owner,"physical_prefix_sha256"),pin(owner,"seed_sha256"),pin(owner,"compression_sha256"),
    pin(owner,"generation_sha256"),pin(page,"sha256"),pin(table,"sha256")};
}
struct Files {
  fs::path base,team;
  std::string team_name,plan;
  S sequence=0;
  std::string stem()const{return "seq-"+std::to_string(sequence);}
  fs::path Event(const std::string& name)const{return team/(stem()+"-"+name+".json");}
};
J Execute(const Team& team,const Files& files,const J& command,const J& opts,
          sam::local::LocalMemoryBudget budget,const sam::local::MemoryReservation& evidence){
  const auto comm=team.borrowed_communicator();const auto rank=team.logical_rank();
  const auto started=MPI_Wtime();
  const auto token=Num(command,"attempt");
  x::WindowPins pins;
  std::optional<sam::local::MemoryReservation> window_lease;
  x::OperatorWindow window;std::map<S,J> layers;
  const auto& owner=command.at("owner");const auto id=Text(owner,"id");
  const auto output=files.team_name+"/attempt-"+std::to_string(token);
  rt::Phase(comm,[&]{
    Require(token&&Text(command,"plan")==files.plan&&Text(command,"team")==files.team_name&&
            Num(command,"sequence")==files.sequence&&Text(command,"output")==output,"preparation dispatch identity differs");
    pins=Pins(owner,command.at("table"));
    const S bytes=x::PreparationDecodeBytes(pins);
    Require(bytes<=Num(opts,"metadata_limit"),"preparation decode exceeds metadata authority");
    window_lease.emplace(team.ledger()->ReserveResident(bytes));
    window=x::DecodePreparationWindow(pins,Raw(files.base/"inputs"/(id+".bin"),pins.page_bytes),
       Raw(files.base/"inputs"/"table.bin",pins.table_bytes),window_lease->bytes());
    Require(command.at("layers").is_array()&&command.at("layers").size()<=pins.depth,"invalid publication count");
    for(const auto& record:command.at("layers")){
      const S depth=Num(record,"depth");
      Require(depth&&depth<=pins.depth&&Text(record,"prefix")==window.reverse_layers[depth-1].physical_prefix_sha256&&
              record.at("ids").is_array()&&!record.at("ids").empty()&&record.at("skip").is_boolean()&&
              layers.emplace(depth,record).second,"invalid publication authority");
      for(const auto& logical:record.at("ids"))(void)a::Digest(logical.get<std::string>());
    }
    Require(layers.count(pins.depth),"long owner publication missing");
  });
  const S tile=Num(command,"tile"),frame=Num(opts,"frame"),factor=Num(opts,"factor"),route=Num(opts,"route");
  x::PreparationRun run{token,&evidence};
  x::PreparationBinding activity{};
  const a::WriterLimits writer_limits{{Num(opts,"wire"),Num(opts,"writer_metadata")},Num(opts,"writer_workspace"),
                                      Num(opts,"chunk"),frame};
  x::PreparationAdmission admission{budget,&*window_lease,writer_limits.metadata.metadata_bytes,
    writer_limits.workspace_bytes,[&](const x::PhaseReport& r){activity=r.binding;},&run};
  rt::Phase(comm,[&]{
    admission.needs_writer=[&](S depth,const std::string& prefix){
      const auto it=layers.find(depth);
      if(it==layers.end())return false;
      Require(Text(it->second,"prefix")==prefix,"completed prefix differs from writer decision");
      return !it->second.at("skip").get<bool>();
    };
  });
  x::EvolutionOptions evolution{tile,frame,factor,route,Num(opts,"metadata_limit"),&admission};
  x::profile::Profile profile;
  x::profile::Gates gate_history;
  auto identity=[&](){return J{{"plan",files.plan},{"team",files.team_name},{"sequence",files.sequence},
                                {"attempt",token},{"owner",id}};};
  auto save_gate=[&](S step,S gate_id,J row){
    const S depth=window.target_step-step;
    Require(depth&&depth<=window.reverse_layers.size()&&window.reverse_layers[depth-1].step==step,"gate profile layer mismatch");
    row.update(identity());row.update({{"step",step},{"gate",gate_id},{"depth",depth},{"rank",rank},
        {"prefix",window.reverse_layers[depth-1].physical_prefix_sha256}});
    Write(files.Event("gate-"+std::to_string(step)+"-"+std::to_string(gate_id)+"-"+std::to_string(rank)),row);
  };
  x::PreparationProgressClock clock;
  std::optional<S> last_step;
  S gate=0,cut=0,m=0,n=0;
  const char* stage="seed";bool complete=false;
  auto flush=[&](bool force,const char* boundary){
    const auto now=std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    clock.Record(now,force,[&]{
      auto event=profile.Record();
      event.update({{"step",last_step.value_or(window.target_step)},{"gate",gate},{"cut",cut},{"shape",{m,n}},
                    {"stage",stage},{"completed",complete},{"attempt",token},{"boundary",boundary}});
      Write(files.Event("progress-"+std::to_string(rank)),event,true);
    });
  };
  auto observer=[&](const x::Progress& p){
    gate_history.Observe(p,save_gate);profile.Observe(p);
    const bool entering=!last_step || *last_step!=p.step;
    last_step=p.step;gate=p.gate;cut=p.cut;m=p.m;n=p.n;stage=p.stage;complete=p.completed;
    flush(entering,entering?"layer_enter":"progress");
  };
  auto visitor=[&](S depth,const std::string& prefix,const x::OperatorChain& chain){
    const J* record=nullptr;bool skip=false;std::string payload; a::PayloadIdentity physical;
    rt::Phase(comm,[&]{
      gate_history.Flush(save_gate);
      profile.Layer(chain,[&](S step,S gate_id,const x::profile::CutSummary& cuts){
        if(rank)return; // truncation spectrum and selected rank are replicated
        auto row=identity();row.update({{"depth",depth},{"step",step},{"gate",gate_id},{"prefix",prefix},
          {"cut_norm","normalized_pauli_hilbert_schmidt_local_svd"},{"cut_tail",cuts.Record()}});
        Write(files.Event("gate-cuts-"+std::to_string(step)+"-"+std::to_string(gate_id)),row);
      });
      flush(true,"layer_complete");
      auto local=profile.Record();local.update({{"depth",depth},{"prefix",prefix},{"attempt",token}});
      local.update(identity());
      Write(files.Event("layer-profile-"+std::to_string(depth)+"-"+std::to_string(rank)),local);
      const auto it=layers.find(depth);
      if(it==layers.end())return;
      record=&it->second;
      Require(Text(*record,"prefix")==prefix,"completed prefix differs");
      skip=record->at("skip").get<bool>();payload=output+"/layer-"+std::to_string(depth);
      physical={pins.program,a::Digest(prefix),pins.seed,pins.compression,pins.generation};
    });
    if(!record||skip)return;
    const auto start=MPI_Wtime();
    auto writer=a::OperatorWriter::Begin(team,files.base,payload,physical,window.physical_order,writer_limits);
    x::SpinVisitor append;
    rt::Phase(comm,[&]{append=[&](S pos,S site,const sam::platform::NativeDistributedTensor& spin,double scale){
      writer->AppendNormalizedSpin(pos,site,spin.layout.extents[0],spin.layout.extents[3],spin,scale);
    };});
    x::VisitOperatorSpins(team,chain,append);
    const auto receipt=writer->Finish();writer.reset();profile.publication+=MPI_Wtime()-start;
    rt::Phase(comm,[&]{
      auto local=profile.Record();
      local.update({{"depth",depth},{"prefix",prefix},{"attempt",token},{"payload_bytes",receipt.shards.payload_written_bytes},
        {"index_bytes",receipt.shards.index_written_bytes},{"writer_collective_head_s",receipt.head_gather_seconds},
        {"writer_layout_route_s",receipt.layout_route.redistribution_seconds}});
      local.update(identity());
      Write(files.Event("published-"+std::to_string(depth)+"-"+std::to_string(rank)),local);
      if(rank)return;
      auto event=identity();event.update({{"depth",depth},{"prefix",prefix},{"ids",record->at("ids")},
        {"payload",payload},{"root",sam::Sha256Hex(receipt.root)},{"profile",profile.Record()}});
      Write(files.Event("layer-"+std::to_string(depth)),event);
    });
  };
  x::Observer progress;x::LayerVisitor completed;
  rt::Phase(comm,[&]{progress=observer;completed=visitor;});
  J result;
  try{
    (void)x::EvolveOperator(team,window,evolution,progress,completed);
    rt::Phase(comm,[&]{flush(true,"attempt_complete");});
    result=identity();result["status"]="DONE";
  }catch(const x::PreparationDenied& denied){
    const auto& r=denied.report;
    // The independent binding came from the elected member's actual pre-election inspect callback.
    if(!r.provider){
      Require(r.rank<team.logical_size(),"invalid preparation refusal member");
      rt::Mpi(MPI_Bcast(activity.data(),static_cast<int>(activity.size()),MPI_UINT64_T,static_cast<int>(r.rank),comm));
    }
    rt::Phase(comm,[&]{
      gate_history.Denied(r.location,save_gate);
      last_step=r.location.step;gate=r.location.gate;cut=r.location.cut;m=r.location.shape[0];n=r.location.shape[1];
      stage="admission";complete=false;flush(true,"denied");
    });
    result=identity();result.update({{"status","RESOURCE_DENIED"},{"provider",r.provider},{"proof",r.proof},
      {"binding",activity},{"rank",r.rank},{"missing",r.missing},{"stage",static_cast<unsigned>(r.location.stage)},
      {"step",r.location.step},{"gate",r.location.gate},{"cut",r.location.cut},
      {"shape",r.location.shape},{"bond",r.location.bond},{"ledger_resident",r.live_resident},
      {"ledger_workspace",r.live_workspace}});
  }catch(...){
    try{flush(true,"fatal");}catch(...){/* Preserve the original fatal error. */}
    throw;
  }
  result["profile"]=profile.Record();result["worker_wall_s"]=MPI_Wtime()-started;return result;
}

// Normal launch returns only after all members received STOP and destroyed their session.
void Serve(int argc,char** argv,int rank,int size,Files& f){
  const auto comm=MPI_COMM_WORLD;J cfg,member,opts;
  std::string host;Group group;std::vector<S> cpus,main_mask,order;std::array<S,2> grid;
  std::unique_ptr<sam::lingsheng::ScopedThreadPolicy> policy;
  std::shared_ptr<sam::local::MemoryLedger> ledger;std::optional<sam::local::MemoryReservation> retained;
  std::optional<sam::local::MemoryReservation> mask_lease;std::vector<std::vector<S>> masks;
  sam::local::LocalMemoryBudget budget{};sam::Sha256Digest config_pin{};S safety=0;
  rt::Phase(comm,[&]{
    Require(argc==6,"usage: preparation_worker root team config_sha config_bytes bootstrap_limit");
    f.base=argv[1];f.team_name=argv[2];a::ValidateRelativePath(f.team_name);
    Require(f.team_name.find('/')==std::string::npos,"team directory must be one component");
    f.team=f.base/f.team_name;config_pin=a::Digest(argv[3]);
    const S length=std::stoull(argv[4]),bootstrap=std::stoull(argv[5]);
    cfg=ReadJson(f.team/"config.json",length,config_pin,bootstrap);
    f.plan=Text(cfg,"plan");(void)a::Digest(f.plan);opts=cfg.at("options");
    Require(Text(cfg,"team")==f.team_name&&cfg.at("budgets").size()==S(size),"actual team size differs");
    grid=cfg.at("grid").get<std::array<S,2>>();order=cfg.at("rank_order").get<std::vector<S>>();
    member=cfg.at("budgets").at(rank);budget={Num(member,"max_tensor_bytes"),Num(member,"max_workspace_bytes"),
                                            Num(member,"max_total_bytes")};
    ledger=sam::local::MemoryLedger::Create(budget);retained.emplace(ledger->ReserveResident(JsonCost(length)));
    cpus=member.at("cpus").get<std::vector<S>>();std::sort(cpus.begin(),cpus.end());
    main_mask=CpuMask("/proc/self/status",cpus.size());host=Line("/proc/sys/kernel/hostname");group=Cgroup();
    Require(!host.empty()&&host==Text(member,"host")&&group.path==member.at("cgroup")&&!main_mask.empty()&&
            std::includes(cpus.begin(),cpus.end(),main_mask.begin(),main_mask.end()),
            "actual host, memory cgroup or main thread CPU binding differs");
    policy=sam::mpo_measurement::blas_policy::Apply(Num(member,"threads"));
    Require(policy&&policy->applied_threads()==Num(member,"threads"),"actual library threads differ");
    const S wanted=Num(member,"threads");
    mask_lease.emplace(ledger->ReserveResident(CheckedAdd({65536,CheckedMultiply({wanted,
      CheckedAdd({8192,CheckedMultiply({256,cpus.size()})})})})));
    masks.resize(wanted);
    int threads=0,invalid=0;
#pragma omp parallel reduction(max:invalid)
    {
#pragma omp single
      threads=omp_get_num_threads();
      const auto index=static_cast<S>(omp_get_thread_num());
      try{
        if(index>=wanted)invalid=1;
        else masks[index]=CpuMask("/proc/thread-self/status",cpus.size());
      }catch(const std::exception&){invalid=1;}
    }
    Require(!invalid&&S(threads)==wanted&&wanted<=cpus.size(),"actual OpenMP team differs");
    safety=Num(opts,"safety");
  });
  AgreeDigest(comm,config_pin);
  auto assembly=sam::platform::BuildScalapackNativeGemmForAssembly(comm,grid,order,ledger,safety);
  auto team=assembly.TakeBackend();
  rt::Phase(comm,[&]{
    const auto room=ledger->available_headroom();
    Require(team.logical_rank()==S(rank)&&team.logical_size()==S(size)&&team.grid()==grid&&team.rank_order()==order&&
            room.available_total_bytes.has_value(),"actual session does not match prepared team");
    const std::uint64_t one=1;
    J ready={{"config",sam::Sha256Hex(config_pin)},{"team",f.team_name},{"size",size},{"local_rank",rank},
      {"word_order",*reinterpret_cast<const unsigned char*>(&one)?"little":"big"},
      {"rank",member.at("rank")},{"host",host},{"cpus",cpus},{"cgroup",group.path},{"threads",Num(member,"threads")},
      {"main_mask",main_mask},{"thread_masks",masks},
      {"library_threads",policy->applied_threads()},{"blas_provider",sam::mpo_measurement::blas_policy::Name()},
      {"grid",team.grid()},{"rank_order",team.rank_order()},
      {"max_tensor_bytes",budget.max_tensor_bytes},{"max_workspace_bytes",budget.max_workspace_bytes},
      {"max_total_bytes",*budget.max_total_bytes},{"evidence_bytes",x::PreparationEvidenceBytes},
      {"headroom",{{"resident",room.available_resident_bytes},
        {"workspace",room.available_workspace_bytes},{"total",*room.available_total_bytes},{"metadata_limit",Num(opts,"metadata_limit")}}}};
    Write(f.team/("ready-"+std::to_string(rank)+".json"),ready);
  });
  decltype(masks){}.swap(masks);mask_lease.reset();
  for(f.sequence=1;;++f.sequence){
    std::array<char,85> marker{};
    rt::Phase(comm,[&]{
      if(rank)return;
      const auto path=f.team/(f.stem()+".pin");
      while(!fs::exists(path)){
        const auto now=std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
        Require(now<cfg.at("deadline").get<double>(),"preparation pool absolute deadline");
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      const auto raw=Raw(path,marker.size());std::copy(raw.begin(),raw.end(),marker.begin());
    });
    rt::Mpi(MPI_Bcast(marker.data(),static_cast<int>(marker.size()),MPI_BYTE,0,comm));
    std::optional<sam::local::MemoryReservation> envelope;J cmd;
    rt::Phase(comm,[&]{
      const std::string message(marker.begin(),marker.end());const S length=std::stoull(message.substr(64,20));
      Require(message.back()=='\n'&&JsonCost(length)<=Num(opts,"command_metadata"),"command envelope exceeds cap");
      // A retry can change token digits or output names. Its command holding is fixed
      // by the admitted team authority, independently of this particular JSON wire length.
      envelope.emplace(ledger->ReserveResident(Num(opts,"command_metadata")));
      cmd=ReadJson(f.team/(f.stem()+".json"),length,a::Digest(message.substr(0,64)),envelope->bytes());
      Require(Text(cmd,"plan")==f.plan&&Text(cmd,"team")==f.team_name&&Num(cmd,"sequence")==f.sequence,
              "stale preparation command");
      const auto now=std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
      Require(x::PreparationCommandInTime(Text(cmd,"op"),now,cfg.at("deadline").get<double>()),
              "invalid or expired preparation command");
    });
    if(Text(cmd,"op")=="STOP"){
      rt::Mpi(MPI_Barrier(comm));rt::Phase(comm,[&]{
        Write(f.Event("stop-"+std::to_string(rank)),{{"sequence",f.sequence},{"config",sam::Sha256Hex(config_pin)},
              {"local_rank",rank},{"host",host},{"cgroup",group.path},{"measured_peak",MeasuredPeak(group)}});
      });return;
    }
    Require(Text(cmd,"op")=="WORK"&&Num(cmd,"tile")==Num(cfg,"tile"),"unauthorized preparation opcode/tile");
    std::optional<sam::local::MemoryReservation> evidence;
    rt::Phase(comm,[&]{evidence.emplace(ledger->ReserveResident(x::PreparationEvidenceBytes));});
    auto done=Execute(team,f,cmd,opts,budget,*evidence);
    rt::Phase(comm,[&]{if(!rank)Write(f.Event("result"),done);});
  }
}
}
int main(int argc,char** argv){
  int level=0,rank=-1,size=0;
  if(MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&level)!=MPI_SUCCESS)return 2;
  Files f;
  try{
    rt::Mpi(MPI_Comm_rank(MPI_COMM_WORLD,&rank));rt::Mpi(MPI_Comm_size(MPI_COMM_WORLD,&size));
    Require(level>=MPI_THREAD_FUNNELED,"preparation requires MPI_THREAD_FUNNELED");
    Serve(argc,argv,rank,size,f);
    rt::Mpi(MPI_Finalize());
    Write(f.Event("exit-"+std::to_string(rank)),{{"local_rank",rank},{"sequence",f.sequence},{"exit",0}});
    return 0;
  }catch(const std::exception& e){
    std::cerr<<"preparation rank="<<rank<<" sequence="<<f.sequence<<" "<<e.what()<<std::endl;
    try{if(!f.team.empty())Write(f.Event("fatal-"+std::to_string(rank)),{{"reason",e.what()},{"local_rank",rank}});}
    catch(const std::exception&){/* keep original error and abort other ranks */}
    int finalized=0;MPI_Finalized(&finalized);
    if(!finalized)MPI_Abort(MPI_COMM_WORLD,3);
    return 3;
  }
}
