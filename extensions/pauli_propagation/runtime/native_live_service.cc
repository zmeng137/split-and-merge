#include "native_live_service.h"
#include "native_live_history.h"
#include "native_production_cost.h"
#include "native_batch_prefix.h"
#include "native_query_input.h"
#include "native_async_publish.h"
#include "native_suffix_transfer.h"
#include <chrono>
#include <thread>
namespace sam::mpo_measurement::live {
using namespace worker_io;
namespace bp=batch_prefix;
namespace p=platform;
namespace {
double Now(){return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();}
struct Message {J body;std::string digest;bool preview=false;S length=0;};
// Only the team leader waits on files. One broadcast makes the chosen message visible to every member.
Message Receive(const p::ScalapackNativeGemm& s,const fs::path& folder,const std::string& command,
    const std::string& preview,S cap,double deadline){
  const auto comm=s.borrowed_communicator();std::string raw;std::array<std::uint64_t,2> wire{};
  sam::Sha256Digest pin{};
  rt::Phase(comm,[&]{
    if(s.logical_rank())return;
    for(;;){
      Require(Now()<deadline,"resident team deadline expired");
      Require(!fs::exists(folder/"abort.json"),"controller aborted resident team");
      const bool is_preview=!preview.empty()&&fs::exists(folder/(preview+".pin"));
      const auto& stem=is_preview?preview:command;
      if(fs::exists(folder/(stem+".pin"))){
        const auto text=Raw(folder/(stem+".pin"),85);
        Require(text.back()=='\n'&&text.substr(64,20).find_first_not_of("0123456789")==std::string::npos,
                "invalid live message pin");
        const auto length=std::stoull(text.substr(64,20));pin=a::Digest(text.substr(0,64));
        Require(length<=INT_MAX&&JsonCost(length)<=cap,"live command exceeds certified envelope");
        raw=Raw(folder/(stem+".json"),length);Require(a::HashBytes(raw)==pin,"live command digest differs");
        wire={length,is_preview};break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
  });
  rt::Mpi(MPI_Bcast(wire.data(),2,MPI_UINT64_T,0,comm));rt::Mpi(MPI_Bcast(pin.data(),32,MPI_BYTE,0,comm));
  rt::Phase(comm,[&]{Require(wire[0]<=INT_MAX&&JsonCost(wire[0])<=cap,"live team command cap differs");raw.resize(wire[0]);});
  rt::Mpi(MPI_Bcast(raw.data(),int(wire[0]),MPI_BYTE,0,comm));Message result;
  rt::Phase(comm,[&]{Require(Now()<deadline&&a::HashBytes(raw)==pin,"live command expired or mismatched");
    result={J::parse(raw),Sha256Hex(pin),bool(wire[1]),raw.size()};});
  return result;
}
Options Settings(const J& team){
  const auto& c=team.at("measurement");Options o;
  o.tile=Num(team,"tile");o.frame_elements=Num(c,"frame");o.workspace_limit_bytes=Num(c,"workspace");
  o.right_panel=Num(c,"right_panel");o.column_groups=c.value("column_groups",std::size_t{0});
  o.column_grid=c.value("column_grid",std::array<S,2>{0,0});
  o.operator_cache_limit_bytes=c.value("operator_cache_bytes",S{0});
  o.enable_grouped_columns=c.value("compiled_columns",false);
  o.compiled_cache_limit_bytes=c.value("compiled_cache_bytes",S{64}<<20);
  o.batch_metadata_limit_bytes=Num(c,"batch_metadata_bytes");
  o.enable_prepared_routes=c.value("prepared_routes",true);
  o.prepared_cache_limit_bytes=c.value("prepared_cache_bytes",o.workspace_limit_bytes/8);
  return o;
}
J Stat(const Statistics& s){
  return {{"sites",s.columns},{"columns",s.logical_columns},{"double_sites",s.double_sites},
    {"complex_mac",s.multiply_adds},{"compiled_physical_columns",s.compiled_physical_columns},
    {"column_prepare_seconds",s.grouped_prepare_seconds},{"ket_batches",s.ket_batches},
    {"ket_layout_builds",s.ket_layout_builds},{"ket_layout_reuses",s.ket_layout_reuses},
    {"bra_layout_borrows",s.bra_layout_borrows},{"compiled_factor_reductions",s.compiled_factor_reductions},
    {"compiled_factor_reduce_payload_bytes",s.compiled_factor_reduce_payload_bytes},
    {"compiled_factor_reduce_seconds",s.compiled_factor_reduce_seconds},
    {"ket_seconds",s.ket_seconds},{"operator_seconds",s.operator_seconds},{"bra_seconds",s.bra_seconds},
    {"gemm_calls",s.gemm.calls},{"gemm_library_seconds",s.gemm.library_seconds},{"leader_gemm_calls",s.leader_gemm_calls},
    {"gemm_prepare_seconds",s.gemm.preparation_seconds},{"gemm_explicit_protocol_seconds",s.gemm.protocol_seconds},
    {"last_prepared_batch_first_mnk",{s.gemm.first_m,s.gemm.first_n,s.gemm.first_k}},
    {"last_prepared_batch_last_mnk",{s.gemm.last_m,s.gemm.last_n,s.gemm.last_k}},
    {"last_prepared_grid",{s.gemm.grid_rows,s.gemm.grid_columns}},{"last_prepared_tiles",{s.gemm.left_tile,s.gemm.right_tile,s.gemm.output_tile}},
    {"ket_gemms",s.ket_gemms},{"operator_gemms",s.operator_gemms},{"bra_gemms",s.bra_gemms},
    {"route_seconds",s.route_seconds},{"route_explicit_communication_seconds",s.routes.redistribution_communication_seconds},
    {"route_mapping_seconds",s.routes.redistribution_mapping_seconds},
    {"route_packing_seconds",s.routes.redistribution_packing_seconds},
    {"route_send_pack_seconds",s.routes.redistribution_send_pack_seconds},
    {"route_receive_apply_seconds",s.routes.redistribution_receive_apply_seconds},
    {"route_setup_seconds",s.routes.redistribution_setup_seconds},
    {"route_agreement_seconds",s.routes.redistribution_agreement_seconds},
    {"route_counts_exchange_seconds",s.routes.redistribution_counts_exchange_seconds},
    {"route_payload_exchange_seconds",s.routes.redistribution_payload_exchange_seconds},
    {"route_index_exchange_seconds",s.prepared_index_exchange_seconds},
    {"route_counts_exchange_calls",s.routes.redistribution_counts_exchange_calls},
    {"route_payload_exchange_calls",s.routes.redistribution_payload_exchange_calls},
    {"gemm_finite_seconds",s.gemm.finite_seconds},
    {"route_coordinate_decodes",s.routes.redistribution_coordinate_decodes},
    {"prepared_route_builds",s.prepared_route_builds},{"prepared_route_hits",s.prepared_route_hits},
    {"prepared_route_fallbacks",s.prepared_route_fallbacks},
    {"route_sent_bytes",s.routes.redistribution_wire_sent_bytes},{"team_create_seconds",s.team_create_seconds},
    {"staging_explicit_mpi_seconds",s.column_replication.redistribution_communication_seconds},
    {"publication_explicit_mpi_seconds",s.column_publication.redistribution_communication_seconds},
    {"team_stage_seconds",s.team_stage_seconds},{"team_kernel_seconds",s.team_kernel_seconds},
    {"team_publish_seconds",s.team_publish_seconds},{"acquisition_seconds",s.operator_input.source_acquisition_seconds},
    {"file_head_scatter_seconds",s.operator_input.head_scatter_seconds},{"factor_loads",s.operator_source_loads}};
}
void CheckPin(const J& doc,const J& identity){
  for(const auto& field:identity.items())Require(doc.at(field.key())==field.value(),"resident command identity differs");
}
J ModelProfile(const production_cost::Result& r){
  const auto mode=[](production_cost::FactorMode m){
    return m==production_cost::FactorMode::streaming?"streaming":m==production_cost::FactorMode::cached?"whole_column":"unresolved";
  };
  J prediction=nullptr,error=nullptr,kernel=nullptr,outer=nullptr,uncertainty=nullptr;
  if(r.prediction){
    kernel=r.prediction->kernel;outer=r.prediction->outer;uncertainty=r.prediction->uncertainty;
    prediction=r.prediction->Seconds();error=r.kernel_seconds+r.outer_seconds-r.prediction->Seconds();
  }
  J shapes=J::array();for(const auto& range:r.shapes)shapes.push_back({{"min_mnk",range.low},{"max_mnk",range.high}});
  return {{"reason",r.reason},{"descriptor_closed",r.closed},{"prior_sites",r.previous_sites},{"fit_rank",r.fit_rank},
    {"planner_prior_sites",r.planner_prior_sites},{"selected_cut_step",r.selected_cut_step},
    {"planned_factor_mode",mode(r.planned_mode)},{"actual_factor_mode",mode(r.actual_mode)},
    {"factor_loads",r.factor_loads},{"factor_cache_hits",r.factor_hits},{"factor_route_sent_bytes",r.factor_route_sent},
    {"factor_head_scatter_sent_bytes",r.factor_head_sent},
    {"shape_bounds_ket_op_bra",std::move(shapes)},{"candidates_scored",r.candidates_scored},
    {"geometric_critical_seconds",r.geometric_critical?J(*r.geometric_critical):J(nullptr)},
    {"chosen_critical_seconds",r.chosen_critical?J(*r.chosen_critical):J(nullptr)},
    {"learned_sites",r.sites},{"logical_gemm_observations",r.observations},{"physical_calls_ket_op_bra",r.physical_calls},
    {"route_calls",r.route_calls},{"logical_route_entries",r.route_entries},{"factor_uses",r.factor_uses},
    {"predicted_seconds",prediction},{"predicted_kernel_seconds",kernel},{"predicted_shared_seconds",outer},
    {"relative_uncertainty",uncertainty},{"observed_kernel_seconds",r.kernel_observed?J(r.kernel_seconds):J(nullptr)},
    {"observed_shared_seconds",r.outer_observed?J(r.outer_seconds):J(nullptr)},
    {"observed_minus_predicted_seconds",error},{"kernel_sent_bytes",r.wire.kernel_sent},{"factor_sent_bytes",r.wire.factor_sent},
    {"replication_sent_bytes",r.wire.stage_sent},{"publication_sent_bytes",r.wire.publish_sent},
    {"planned_publication_sent_bytes",r.predicted_publication_wire}};
}
}

J WaitPinnedConfiguration(const p::ScalapackNativeGemm& s,const fs::path& folder,const std::string& stem,S cap,double deadline){
  return Receive(s,folder,stem,"",cap,deadline).body;
}
LocalExit Serve(Teams& teams,const MpsSiteMap& map,const J& source,const J& team,const J& observed,
    const J& budget,const std::string& layout_pin,const fs::path& inbox,const std::string& plan,double deadline){
  const auto& s=teams.local();const auto& state=teams.state();const auto comm=s.borrowed_communicator();
  const auto rank=s.logical_rank();const auto name=Text(team,"id");const auto folder=inbox/name;
  const S cap=Num(team,"command_bytes"),cache=Num(team,"cache_bytes");auto options=Settings(team);
  std::optional<local::MemoryReservation> model_charge;
  std::unique_ptr<production_cost::Session> model;
  // Covers persistent history plus fixed-size forecasting and fitting temporaries.
  const S model_bytes=2*sizeof(production_cost::Session);
  const auto drop_model=[&]{options.production_model=nullptr;model.reset();model_charge.reset();};
  admission::Peak pending_peak; // any previously admitted preview may be dispatched
  std::optional<local::MemoryReservation> commands,cache_reserve,config_storage,publication_storage;
  rt::Phase(comm,[&]{publication_storage.emplace(s.ledger()->ReserveResident(async_publish::Writer::ReservationBytes));});
  rt::Phase(comm,[&]{commands.emplace(s.ledger()->ReserveResident(cap));cache_reserve.emplace(s.ledger()->ReserveResident(cache));});
  const auto attachment=Receive(s,folder,"attach","",cap,deadline);
  rt::Phase(comm,[&]{const auto amount=JsonCost(Num(attachment.body,"length"));
    Require(amount<=cap,"resident configuration exceeds session command quota");
    config_storage.emplace(s.ledger()->ReserveResident(CheckedAdd({amount,JsonCost(attachment.length)})));});
  const auto startup=Receive(s,folder,"config","",cap,deadline);
  const auto& cfg=startup.body;
  J identity;S sequence=0,preview=0,queries_done=0;
  rt::Phase(comm,[&]{
    Require(attachment.body.at("instance")==source.at("instance_sha256")&&
      attachment.body.at("layout")==layout_pin&&attachment.body.at("team")==name&&
      attachment.body.at("sha256")==startup.digest&&Num(attachment.body,"length")==startup.length&&
      Num(attachment.body,"metadata_bytes")==cap,"workflow configuration pin differs from resident team");
    Require(Text(cfg,"plan")==plan&&Text(cfg,"team")==name&&cfg.at("deadline")==deadline&&
      cfg.at("source")==source&&Text(cfg,"layout_sha256")==layout_pin&&
      cfg.at("grid")==J(s.grid())&&cfg.at("rank_order")==J(s.rank_order())&&
      cfg.at("budgets").at(rank)==budget&&cfg.at("tile")==options.tile&&cfg.at("cache_bytes")==cache&&
      cfg.at("command_bytes")==cap&&cfg.at("max_batch")==team.at("max_batch")&&
      cfg.at("reader_limits")==team.at("reader_limits")&&Text(cfg,"backend")==Text(team,"backend")&&
      Text(cfg,"options_sha256")==Sha256Hex(a::HashBytes(team.at("measurement").dump())),
      "resident config mismatches source, backend, allocation or options");
    identity={{"run",cfg.at("run")},{"team",name},{"config",startup.digest},{"layout_sha256",layout_pin}};
    auto ready=identity;ready.update(budget);ready.update(observed);
    ready.update({{"local_rank",rank},{"size",s.logical_size()},{"grid",s.grid()},{"rank_order",s.rank_order()},
      {"suffix_fork_group",teams.id},
      {"tile",options.tile},{"backend",team.at("backend")},{"options_sha256",cfg.at("options_sha256")},
      {"source_instance_sha256",source.at("instance_sha256")},{"generation_sha256",source.at("generation_sha256")}});
    const auto h=s.ledger()->available_headroom();const S total=h.available_total_bytes.value();
    ready["headroom"]={{"resident",std::min(total,h.available_resident_bytes)},
      {"workspace",std::min(total,h.available_workspace_bytes)},
      {"total",std::min(total,admission::BoundSum({h.available_resident_bytes,h.available_workspace_bytes}))}};
    Write(folder/("ready-"+std::to_string(rank)+".json"),ready);
  });
  for(;;){
    const auto stem="seq-"+std::to_string(sequence+1),probe="preview-"+std::to_string(preview+1);
    const double waiting=MPI_Wtime();
    auto message=Receive(s,folder,stem,probe,cap,deadline);const double started=MPI_Wtime();
    const auto& cmd=message.body;J answer;
    rt::Phase(comm,[&]{CheckPin(cmd,identity);answer=identity;
      if(message.preview){Require(Num(cmd,"preview")==++preview&&Num(cmd,"sequence")==sequence+1,
                            "stale measurement preview");answer["preview"]=preview;answer["sequence"]=sequence+1;}
      else{Require(Num(cmd,"sequence")==++sequence,"stale measurement sequence");answer["sequence"]=sequence;
           answer["attempt"]=cmd.at("attempt");}
      answer["command_sha256"]=message.digest;});
    if(!message.preview&&Text(cmd,"action")=="stop"){
      rt::Phase(comm,[&]{Require(Num(cmd,"completed_commands")==sequence-1&&Num(cmd,"completed_queries")==queries_done,
        "resident team STOP count differs");auto stopped=answer;stopped.update({{"local_rank",rank},
        {"completed_commands",sequence-1},{"completed_queries",queries_done}});
        Write(folder/(stem+"-stop-"+std::to_string(rank)+".json"),stopped);});
      return {folder,std::move(answer),sequence,rank};
    }
    std::vector<MpoQuery> queries;J items;
    rt::Phase(comm,[&]{
      const auto action=Text(cmd,"action");Require(action==(message.preview?"preview":"query_batch")||
        (!message.preview&&action=="query"),"unknown resident team action");
      items=action=="query"?J::array({cmd.at("task")}):cmd.at("tasks");
      Require(items.is_array()&&!items.empty()&&items.size()<=Num(team,"max_batch"),"invalid resident batch");
      const auto check_item=[&](const J& item){Require(item.at("limits")==cfg.at("reader_limits")&&
        item.at("expected").at("generation_sha256")==source.at("generation_sha256")&&
        item.at("expected").at("source_step")==source.at(source.contains("state_manifest_sha256")?
          "operator_source_step":"source_step")&&
        item.at("expected").at("program_sha256")==source.at(source.contains("state_manifest_sha256")?
          "operator_program_sha256":"program_sha256")&&
        item.at("expected").at("source_operation")==source.at(source.contains("state_manifest_sha256")?
          "operator_source_operation":"source_operation"),"resident task constraints differ");};
      for(const auto& item:items)check_item(item);
      if(cmd.contains("suffix_fork")){
        Require(!message.preview&&items.size()==1,"fork must own one full logical query");
        check_item(cmd.at("suffix_fork").at("peer_task"));
      }
    });
    if(message.preview){
      // Open one authenticated catalog at a time. This reads only bounded metadata, never factor coefficients.
      admission::Peak peak;const auto meta=Num(cfg.at("reader_limits"),"metadata_bytes");
      const S r=admission::BoundProduct({items.size(),meta});
      auto room=s.ledger()->available_headroom();
      const auto catalogs_fit=[&]{return r<=room.available_resident_bytes&&meta<=room.available_workspace_bytes&&
        admission::BoundSum({r,meta})<=room.available_total_bytes.value();};
      if(model){
        int keep=catalogs_fit();rt::Reduce(comm,MPI_IN_PLACE,&keep,1,MPI_INT,MPI_MIN);
        if(!keep){drop_model();room=s.ledger()->available_headroom();}
      }
      std::uint64_t fits=bp::RequiredBatchMetadata(items.size(),state.tensors.size(),options).Fits(options.batch_metadata_limit_bytes)&&catalogs_fit();
      rt::Reduce(comm,MPI_IN_PLACE,&fits,1,MPI_UINT64_T,MPI_MIN);
      if(fits){
        for(const auto& task:items){
          nlohmann::ordered_json wire;
          rt::Phase(comm,[&]{wire=task;});
          const auto q=ReadPhysicalQuery(s,wire);
          rt::Phase(comm,[&]{
            symmetry::ZnColumnBasis basis(state.tensors.front().layout->order());
            peak.Include(bp::QueryPeak(s,state.tensors,q,options,0,state.tensors.size(),basis,nullptr,&map));
          });
        }
        const S h=state.tensors.front().layout->order(),d=S{1}<<h;
        const S mapped=admission::BoundSum({8192,admission::BoundProduct({map.sites.capacity(),sizeof(MpsSite)+2*sizeof(S)}),
          state.columns.size(),bp::RollingMetadataBytes(h,true),admission::BoundProduct({d,64,h+8})});
        // Both resident result vectors and workspace pages are included in their independently finite cap.
        peak=peak.WithLive(admission::BoundSum({r,mapped,options.batch_metadata_limit_bytes,options.operator_cache_limit_bytes}),
                           options.batch_metadata_limit_bytes);
        peak.Include(admission::Peak{}.WithLive(r,meta)); // simultaneous catalog opening
        if(model){
          int keep=peak.Fits(room.available_resident_bytes,room.available_workspace_bytes,room.available_total_bytes);
          rt::Reduce(comm,MPI_IN_PLACE,&keep,1,MPI_INT,MPI_MIN);
          if(!keep){drop_model();room=s.ledger()->available_headroom();}
        }
        fits=peak.Fits(room.available_resident_bytes,room.available_workspace_bytes,room.available_total_bytes);
        if(fits)pending_peak.Include(peak);
        if(!model){
          const bool ready=lanes::PlannerSetup(comm,true,[&]{
            if(!fits||!pending_peak.WithLive(model_bytes,0).Fits(room.available_resident_bytes,room.available_workspace_bytes,
                room.available_total_bytes))return false;
            try{model_charge.emplace(s.ledger()->ReserveResident(model_bytes));}
            catch(const local::ResourceLimit&){return false;}
            model=std::make_unique<production_cost::Session>(&s,Num(observed,"library_threads"));return true;
          });
          if(ready)options.production_model=model.get();else drop_model();
        }
      }
      if(model&&fits)peak=peak.WithLive(model_bytes,0);
      rt::Phase(comm,[&]{answer["local_rank"]=rank;answer["rank"]=budget.at("rank");
        answer["need"]=fits?J{{"resident",peak.resident},{"workspace",peak.workspace},{"total",peak.total}}:J(nullptr);
        Write(folder/(probe+"-rank-"+std::to_string(rank)+".json"),answer);});
      continue;
    }
    pending_peak={};
    rt::Phase(comm,[&]{cache_reserve.reset();queries.reserve(items.size());});
    const double read_started=MPI_Wtime();
    for(const auto& task:items){
      nlohmann::ordered_json wire;rt::Phase(comm,[&]{wire=task;});
      queries.push_back(ReadPhysicalQuery(s,wire));
    }
    std::optional<MpoQuery> peer_query;
    if(cmd.contains("suffix_fork")){
      nlohmann::ordered_json wire;rt::Phase(comm,[&]{wire=cmd.at("suffix_fork").at("peer_task");});
      peer_query.emplace(ReadPhysicalQuery(s,wire));
    }
    {
      const double catalog_seconds=MPI_Wtime()-read_started;
      double last=0,observer_seconds=0,abort_check_seconds=0;SiteHistory history;
      std::array<double,3> serialization{};std::vector<S> io_cpus;
      std::optional<async_publish::Writer> writer;
      rt::Phase(comm,[&]{writer.emplace(async_publish::Writer::DefaultCap,[&](const auto& record){
        if(io_cpus.empty())io_cpus=CpuMask("/proc/thread-self/status",4096);
        WriteSerialized(record.path,record.body,record.replace);
      });});
      auto enqueue=[&](const fs::path& path,const J& value,S kind,bool replace=false){
        const double start=MPI_Wtime();auto raw=value.dump();serialization[kind]+=MPI_Wtime()-start;
        writer->Post({path.string(),std::move(raw),kind,replace});
      };
      auto observe=[&](const Progress& event){
        struct Timing {double& elapsed;double start=MPI_Wtime();~Timing(){elapsed+=MPI_Wtime()-start;}} timing{observer_seconds};
        const double now=std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        const std::string_view stage=event.stage;
        writer->Check();
        if(stage=="site_planning")history.Begin(event);
        const bool completed=stage=="column_complete";
        if(completed){
          auto site=history.Finish(event,s.grid());
          if(model){
            site["cost"]=ModelProfile(model->last);site["cost"]["team_identity_sha256"]=startup.digest;
            site["cost"]["library_threads"]=model->threads;site["cost"]["backend"]=team.at("backend");
            site["cost"]["collective_count_owner"]=s.logical_rank()%(s.logical_size()/site.at("groups").get<S>())==0;
          }else site["cost"]={{"reason","model_headroom"},{"predicted_seconds",nullptr}};
          site["sequence"]=sequence;site["command_sha256"]=message.digest;
          enqueue(folder/(stem+"-site-"+std::to_string(history.completed())+"-rank-"+std::to_string(rank)+".json"),site,1);
        }
        const bool boundary=stage=="site_planning"||stage=="site_admitted"||
            stage=="column_teams_ready"||stage=="column_start";
        if(!boundary&&!completed&&!event.batch_query&&now-last<30)return;
        last=now;
        const double checking=MPI_Wtime();
        if(Now()>=deadline||fs::exists(folder/"abort.json"))throw std::runtime_error("measurement aborted at native boundary");
        abort_check_seconds+=MPI_Wtime()-checking;
        // Immutable per-rank evidence is retained. Mutable status is only a
        // leader heartbeat: redundant worker progress files added filesystem
        // contention at exactly the next collective boundary.
        if(!event.batch_query&&(rank||(!completed&&stage!="site_planning"&&boundary)))return;
        J row={{"stage",event.stage},{"site",event.column},{"panel",event.panel},{"sequence",sequence}};
        if(event.batch_query){row["query"]=*event.batch_query;row["value"]={event.batch_value->real(),event.batch_value->imag()};}
        if(event.statistics&&event.batch_query){
          row["statistics"]=Stat(*event.statistics);
          const auto& profile=event.statistics->column_teams;
          if(profile&&profile->selections.size()){
            const auto& geometry=profile->selections.back();
            row["inner_team"]={{"column",geometry.column},{"group",geometry.group},
              {"groups",geometry.groups},{"grid",geometry.grid}};
          }
        }
        const auto file=event.batch_query?stem+"-leaf-"+std::to_string(*event.batch_query):"progress";
        enqueue(folder/(file+"-"+std::to_string(rank)+".json"),row,event.batch_query?2:0,!event.batch_query);
      };
      std::optional<SuffixTransfer> fork;Continuation continuation;PrefixVerification prefix;
      bool shared_prefix=false;
      if(peer_query){
        const auto& f=cmd.at("suffix_fork");const S cut=Num(f,"cut");
        fork.emplace(teams,Num(f,"source"),Num(f,"target"),cut,map,queries.front(),options,
                     Text(source,"instance_sha256")+Text(f,"id"));
        prefix=VerifySharedPrefix(s,state,map,queries.front(),*peer_query,options,cut,cache);
        shared_prefix=fork->Confirm(prefix.matched);
        if(shared_prefix){
          if(fork->donor())continuation.checkpoint=[&,cut](S completed,const auto& env){
            if(completed==cut)(void)fork->Exchange(&env);
          };
          else{continuation.first=cut;continuation.input=fork->Exchange(nullptr);}
        }
      }
      auto batch=shared_prefix?ContractContinuation(s,state,map,queries.front(),options,continuation,observe):
          ContractBatch(s,state,map,queries,options,cache,observe);
      if(peer_query){batch.authentication_statistics=std::move(prefix.statistics);batch.authentication_seconds+=prefix.seconds;}
      rt::Phase(comm,[&]{
        const auto async=writer->Finish();
        Require(batch.sealed&&batch.results.size()==items.size()&&history.completed()==batch.executed_sites,
                "unsealed live batch or incomplete site history");
        J profile={{"catalog_open_seconds",catalog_seconds},{"observer_and_publication_seconds",observer_seconds},
          {"observer_abort_check_seconds",abort_check_seconds},
          {"command_receive_wait_seconds",started-waiting},
          {"site_history_count",history.completed()},{"shared",Stat(batch.shared_statistics)},{"authentication",Stat(batch.authentication_statistics)},
          {"batch_seconds",batch.batch_seconds},{"authentication_seconds",batch.authentication_seconds},
          {"executed_sites",batch.executed_sites},{"executed_columns",batch.executed_columns},{"saved_sites",batch.saved_sites},
          {"saved_columns",batch.saved_columns},{"saved_gemm_calls",batch.saved_gemm_calls},{"scalar_replays",batch.scalar_replays},
          {"cache_peak_bytes",batch.cache_bytes},{"fallback",batch.fallback_reason},{"private",J::array()}};
        const auto io=[&](S i){return J{{"serialization_seconds",serialization[i]},
          {"publication_seconds",async.publication_seconds[i]},{"calls",async.writes[i]},{"bytes",async.bytes[i]}};};
        profile["observer_io"]={{"site",io(1)},{"progress",io(0)},{"leaf",io(2)}};
        profile["async_publication"]={{"backpressure_seconds",async.backpressure_seconds},
          {"drain_seconds",async.drain_seconds},{"coalesced",async.coalesced},
          {"dropped_progress",async.dropped_progress},{"peak_queued_bytes",async.max_bytes},
          {"worker_cpus",io_cpus},{"worker_stack_bytes",async_publish::Writer::StackBytes}};
        if(fork){
          Require(!shared_prefix||fork->completed(),"accepted suffix transfer never completed");
          const auto& f=cmd.at("suffix_fork");
          J receipt={{"id",f.at("id")},{"source",f.at("source")},{"target",f.at("target")},{"cut",f.at("cut")},
            {"transferred",fork->completed()},{"role",fork->donor()?"donor":"receiver"},
            {"resumed_sites",fork->received_sites},{"setup_seconds",fork->setup_seconds},
            {"exchange_seconds",fork->exchange_seconds},{"authentication_seconds",prefix.seconds},
            {"wire_sent_bytes",fork->statistics.redistribution_wire_sent_bytes},
            {"explicit_mpi_seconds",fork->statistics.redistribution_communication_seconds}};
          profile["suffix_fork"]=receipt;answer["suffix_fork"]=std::move(receipt);
        }
        answer["items"]=J::array();
        for(S i=0;i<items.size();++i){
          const auto& result=batch.results[i];profile["private"].push_back(Stat(result.statistics));
          answer["items"].push_back({{"id",items[i].at("id")},{"sha256",items[i].at("sha256")},{"status","PASS"},
            {"value",{result.expectation.real(),result.expectation.imag()}},{"suffix_seconds",batch.query_seconds[i]}});
        }
        Write(folder/(stem+"-profile-"+std::to_string(rank)+".json"),profile);
        answer.update({{"status",Text(cmd,"action")=="query"?"PASS":"BATCH_PASS"},{"shared_seconds",batch.shared_seconds},
          {"shared_sites",batch.shared_columns},{"command_idle_seconds",started-waiting},{"seconds",MPI_Wtime()-started}});
      });
    }
    queries.clear();
    rt::Phase(comm,[&]{cache_reserve.emplace(s.ledger()->ReserveResident(cache));queries_done+=items.size();
      if(!rank)Write(folder/(stem+"-result.json"),answer);});
  }
}
void LocalExit::Publish()const{
  auto exited=identity;exited.update({{"local_rank",rank},{"exit",0}});
  Write(folder/("seq-"+std::to_string(sequence)+"-exit-"+std::to_string(rank)+".json"),exited);
}
}
