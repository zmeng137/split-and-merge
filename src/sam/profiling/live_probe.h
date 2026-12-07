#ifndef SAM_BENCHMARK_LIVE_PROBE_H_
#define SAM_BENCHMARK_LIVE_PROBE_H_

#include "profiling/performance_profile.h"
#include "profiling/factor_stage_profile.h"
#include "profiling/frontend_event.h"
#include "profiling/native_operation_profile.h"
#include "profiling/performance_profile_schema.h"
#include <algorithm>
#include <cstring>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <mutex>
#include <set>
#include <sstream>
#include <fcntl.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace sam::benchmark {

/// Independent of the main-thread profiler: workers only observe affinity.
class LiveAffinityObserver {
 public:
  virtual ~LiveAffinityObserver() = default;
  virtual void Observe(const char *role) noexcept = 0;
};
inline std::atomic<LiveAffinityObserver *> active_live_affinity{nullptr};
inline void ObserveLiveAffinity(const char *role) noexcept {
  auto *observer = active_live_affinity.load(std::memory_order_acquire);
  if (observer != nullptr) observer->Observe(role);
}

/// Supplemental Linux diagnostics. SAM_LIVE_PROBE_ROOT must name an existing
/// fresh shared directory. No files are overwritten, and I/O failure never
/// changes scientific control flow. Lifetime encloses all worker joins.
class LiveProbe final : public LiveProfileSink, public LiveAffinityObserver {
 public:
  static std::unique_ptr<LiveProbe> FromEnvironment(
      PerformanceProfileRecorder *recorder, int rank) noexcept {
    const char *root = std::getenv("SAM_LIVE_PROBE_ROOT");
    if (root == nullptr || *root == '\0') return nullptr;
    try { return std::unique_ptr<LiveProbe>(new LiveProbe(root, recorder, rank)); }
    catch (...) { std::fputs("SAM live probe initialization failed\n", stderr); }
    return nullptr;
  }
  ~LiveProbe() noexcept override {
    factor_stage_observer={};
    if (recorder_ != nullptr) recorder_->SetLiveSink(nullptr);
    active_live_affinity.store(nullptr, std::memory_order_release);
    if (live_ != nullptr && std::fclose(live_) != 0) Error();
    if (frontend_ != nullptr && std::fclose(frontend_) != 0) Error();
    if (affinity_ != nullptr && std::fclose(affinity_) != 0) Error();
  }
  /// Diagnostic callers may require complete evidence without changing products.
  bool healthy() const noexcept { return errors_.load() == 0; }
  void Completed(const PerformanceProfileSnapshot &snapshot) noexcept override {
    Milestone(snapshot, "periodic", layer_);
  }
  void Milestone(const PerformanceProfileSnapshot &snapshot, const char *event,
                 std::size_t layer) noexcept override {
    const auto now = recorder_ == nullptr ? SteadyClockNanoseconds() : recorder_->Now();
    PublishFrontend(event,now);
    // Operation and factor boundaries can occur millions of times in a phase.
    // Gate them before building JSON; counters and the current operation are
    // still updated at every boundary. Failures and coarse milestones bypass
    // this gate so completed layers and the final state are always durable.
    const bool progress = std::strcmp(event, "periodic") == 0 ||
        std::strcmp(event, "native_operation_start") == 0 ||
        std::strcmp(event, "native_operation_end") == 0 ||
        std::strcmp(event, "factor_stage_start") == 0 ||
        std::strcmp(event, "factor_stage_end") == 0 ||
        std::strcmp(event, "factor_progress") == 0;
    if (progress && now >= last_ns_ && now - last_ns_ < kProgressIntervalNs)
      return;
    if (std::strcmp(event, "layer_start") == 0 && !saw_layer_start_) {
      // The first layer index also carries a resumed run's completed baseline.
      if (layer > 0) completed_layers_ = std::max(completed_layers_, layer - 1);
      saw_layer_start_ = true;
    }
    if (std::strcmp(event, "layer_end") == 0) completed_layers_ = layer;
    if (layer != 0) layer_ = layer;
    last_ns_ = now;
    const auto capture_begin=SteadyClockNanoseconds();
    try {
      nlohmann::ordered_json regions = nlohmann::ordered_json::object();
      nlohmann::ordered_json mpi = nlohmann::ordered_json::object();
      for (std::size_t i = 0; i < snapshot.regions.size(); ++i)
        if (snapshot.regions[i].calls != 0)
          regions[PerformanceRegionName(static_cast<PerformanceRegion>(i))] =
              Counter(snapshot.regions[i]);
      for (std::size_t i = 0; i < snapshot.native_mpi.size(); ++i) {
        if (snapshot.native_mpi[i].calls == 0) continue;
        auto counter = Counter(snapshot.native_mpi[i]);
        if (snapshot.native_mpi_logical_payload_state[i] ==
            LogicalPayloadState::kUnavailable) {
          counter["outbound_bytes"] = nullptr;
          counter["inbound_bytes"] = nullptr;
        }
        mpi[NativeMpiOperationName(static_cast<NativeMpiOperation>(i))] = counter;
      }
      nlohmann::ordered_json trace = {{"available", false}};
      const auto *ledger = recorder_ == nullptr ? nullptr : recorder_->exclusive_ledger();
      if (ledger != nullptr) {
        const auto count = ledger->record_count(), capacity = ledger->capacity();
        trace = {{"available", true}, {"record_count", count},
                 {"record_capacity", capacity}, {"overflowed", ledger->overflowed()},
                 {"near_capacity", capacity != 0 && count >= (capacity * 4 + 4) / 5},
                 {"reserved_storage_bytes", capacity * sizeof(ProfileIntervalRecord)},
                 {"storage_scope", "interval_records_only_excludes_analysis_scratch"}};
      }
      const bool operation_key_detail_frozen =
          snapshot.operation_key_detail_frozen == 1;
      nlohmann::ordered_json operation_key_detail = {
          {"state", operation_key_detail_frozen ? "frozen" : "recording"},
          {"reason", operation_key_detail_frozen
                         ? nlohmann::ordered_json("capacity_exhausted")
                         : nlohmann::ordered_json(nullptr)},
          {"record_capacity", kOperationKeyBucketCapacity}};
      auto factor_stages=nlohmann::ordered_json::object();
      for(std::size_t i=0;i<factor_stage_counters.size();++i){const auto& c=factor_stage_counters[i];
        if(c.calls||c.active)factor_stages[kFactorStageNames[i]]={{"calls",c.calls},{"ns",c.nanoseconds},
            {"failures",c.failures},{"active",c.active},{"active_begin_ns",c.active?c.begin:0}};
      }
      nlohmann::ordered_json record = {{"schema", "sam.live_probe.v1"}, {"rank", rank_},
                   {"event", event}, {"layer", layer_},
                   {"monotonic_ns", last_ns_}, {"regions", regions},
                   {"native_mpi", mpi}, {"factor_stages",factor_stages},
                   {"factor_stage_scope","rank-local inclusive wall time; nested stages overlap"},
                   {"progress_policy", {{"interval_ns", kProgressIntervalNs},
                       {"native_operation_detail", "periodic_samples_failures_and_opt_in_completions"},
                       {"counters", "cumulative_all_observed_calls"}}},
                   {"counter_overflow", snapshot.overflowed},
                   {"non_detail_overflow", snapshot.non_detail_overflowed},
                   {"exclusive_trace", trace},
                   {"operation_key_detail", std::move(operation_key_detail)},
                   {"diagnostic_errors", errors_.load()},
                   {"prior_write_calls", writes_.load()},
                   {"prior_write_ns", write_ns_.load()},
                   {"prior_serialization_ns", serialization_ns_.load()},
                   {"write_timing_scope", "jsonl_write_and_flush_excludes_serialization"},
                   {"startup_maps_capture_ns", maps_ns_},
                   {"scientific_status", "diagnostic_only"}};
      const auto operation=CurrentNativeOperation();
      if(operation.available){const auto& m=operation.metadata;const auto& s=operation.statistics;const auto& g=s.gemm_details;
        record["native_operation"]={{"kind",m.kind},{"layer",m.layer},
          {"layer_ordinal",m.layer_ordinal?nlohmann::ordered_json(*m.layer_ordinal):nlohmann::ordered_json(nullptr)},{"ordinal",m.ordinal},
          {"block",m.block},{"source_block",m.source_block},{"participants",m.participants},{"active",operation.active},{"failed",operation.failed},
          {"begin_ns",operation.begin_ns},{"end_ns",operation.end_ns},
          {"owner_ranks",m.owner_ranks},{"owner_nodes",m.owner_nodes? nlohmann::ordered_json(m.owner_nodes):nlohmann::ordered_json(nullptr)},{"threads",m.threads? nlohmann::ordered_json(m.threads):nlohmann::ordered_json(nullptr)},{"owner_first_rank",m.owner_first_rank},{"grid",m.grid},{"tile",m.tile},
          {"input_layout_hash",m.input_layout_hash},{"output_layout_hash",m.output_layout_hash},{"core_nodes",m.core_nodes},{"core_threads",m.core_threads},{"core_tile",m.core_tile? nlohmann::ordered_json(m.core_tile):nlohmann::ordered_json(nullptr)},{"input_shape",m.input_shape},{"output_shape",m.output_shape},{"core_ranks",m.core_ranks},{"core_grid",m.core_grid},
          {"full_rank",m.full_rank},{"retained_rank",m.retained_rank},{"planned_peak_bytes",m.planned_peak_bytes},
          {"selection_reason",m.selection_reason},{"source_group",m.source_group},{"environment_group",m.environment_group},
          {"physical_count",m.physical_count},{"physical_panel",m.physical_panel},{"opening_output_tile_owners",m.opening_output_tile_owners},{"closing_output_tile_owners",m.closing_output_tile_owners},
          {"geometry_heuristic",m.geometry_heuristic},{"geometry_scope","metadata heuristic; output owners are not measured compute participation; no library MPI model"},
          {"resident_bytes",operation.resident_bytes},{"workspace_bytes",operation.workspace_bytes},
          {"ledger_peak_total_bytes",operation.ledger_peak_total_bytes},
          {"memory_scope","ledger charges since process start; not OS RSS or per-operation peak"},
          {"gemm_calls",std::max(s.gemm_calls,g.calls)},{"gemm_batches",g.batches},{"gemm_preparations",g.preparations},
          {"gemm_protocol_collectives",g.protocol_collectives},{"gemm_finite_collectives",g.finite_collectives},
          {"gemm_first_mnk",{g.first_m,g.first_n,g.first_k}},{"gemm_last_mnk",{g.last_m,g.last_n,g.last_k}},
          {"gemm_preparation_seconds",g.preparation_seconds},{"gemm_protocol_seconds",g.protocol_seconds},
          {"gemm_finite_seconds",g.finite_seconds},{"gemm_library_seconds",g.library_seconds},
          {"redistribution_passes",s.redistribution_passes},{"reused_buffers",s.reused_buffers},
          {"redistribution_seconds",s.redistribution_seconds},
          {"mapping_seconds",s.redistribution_mapping_seconds},{"packing_seconds",s.redistribution_packing_seconds},
          {"communication_seconds",s.redistribution_communication_seconds},{"owner_exchange_detail_available",s.owner_exchange_detail_available},{"counts_exchange_seconds",s.redistribution_counts_exchange_seconds},{"payload_exchange_seconds",s.redistribution_payload_exchange_seconds},{"counts_exchange_calls",s.redistribution_counts_exchange_calls},{"payload_exchange_calls",s.redistribution_payload_exchange_calls},{"route_frames",s.redistribution_frames},
          {"route_detail_available",s.route_detail_available},
          {"route_detail_scope","instrumented tensor/owner routes; excludes core bridge and library MPI; child timers overlap one another and parent; legacy communication includes remote-any agreement"},
          {"route_setup_seconds",s.redistribution_setup_seconds},
          {"route_send_pack_seconds",s.redistribution_send_pack_seconds},
          {"route_receive_apply_seconds",s.redistribution_receive_apply_seconds},
          {"route_agreement_seconds",s.redistribution_agreement_seconds},
          {"route_agreement_calls",s.redistribution_agreement_calls},
          {"numeric_sent_bytes",s.remote_sent_values*16},
          {"wire_sent_bytes",s.redistribution_wire_sent_bytes},{"wire_received_bytes",s.redistribution_wire_received_bytes},
          {"local_repacked_values",s.local_repacked_values},{"coordinate_decodes",s.redistribution_coordinate_decodes},
          {"core_statistics_available",s.core_statistics_available},{"core_statistics_overflow",s.core_statistics_overflow},
          {"core_numeric_sent_bytes",s.core_sent_values*16},{"core_numeric_received_bytes",s.core_received_values*16},
          {"core_wire_sent_bytes",s.core_wire_bytes},{"core_wire_received_bytes",s.core_received_wire_bytes},
          {"actual_core_shape",{s.actual_core_m,s.actual_core_n}},
          {"actual_core_ranks",s.actual_core_ranks},{"actual_core_grid",{s.actual_core_grid_rows,s.actual_core_grid_columns}},
          {"actual_core_tile",s.actual_core_tile},{"core_route_calls",s.core_route_calls},{"core_route_frames",s.core_route_frames},
          {"tensor_path_statistics_available",s.tensor_path_statistics_available},{"merge_direct_outputs",s.merge_direct_outputs},
          {"retained_gate_outputs",s.retained_gate_outputs},{"input_redistribution_passes",s.input_redistribution_passes},
          {"output_redistribution_passes",s.output_redistribution_passes},
          {"input_redistribution_wire_bytes",s.input_redistribution_wire_bytes},{"output_redistribution_wire_bytes",s.output_redistribution_wire_bytes},
          {"packed_gate_outputs",s.packed_gate_outputs},{"packed_gate_frames",s.packed_gate_frames},
          {"exchanged_gate_outputs",s.exchanged_gate_outputs},
          {"partner_gate_outputs",s.partner_gate_outputs},
          {"diagonal_chains",s.diagonal_chains},{"diagonal_gates",s.diagonal_gates},
          {"diagonal_local_values",s.diagonal_local_values},{"diagonal_complex_multiplies",s.diagonal_complex_multiplies},
          {"diagonal_threads",s.diagonal_threads},{"diagonal_metadata_bytes",s.diagonal_metadata_bytes},
          {"diagonal_local_seconds",s.diagonal_local_seconds},
          {"diagonal_count_scope","observed rank-local operation only; owner chain/gate counts replicated; progress records sampled"},
          {"packed_local_values",s.packed_local_values},{"packed_padded_values",s.packed_padded_values},
          {"packed_pack_bytes",s.packed_pack_bytes},{"packed_unpack_bytes",s.packed_unpack_bytes},
          {"packed_complex_multiply_adds",s.packed_complex_multiply_adds},
          {"packed_threads",s.packed_threads},{"packed_dimension",s.packed_dimension},
          {"packed_pack_seconds",s.packed_pack_seconds},{"packed_unpack_seconds",s.packed_unpack_seconds},
          {"core_route_seconds",s.core_route_nanoseconds/1e9},{"core_svd_seconds",s.core_svd_nanoseconds/1e9},
          {"core_qr_lq_seconds",s.core_qr_lq_nanoseconds/1e9},{"core_backtransform_seconds",s.core_backtransform_nanoseconds/1e9},
          {"used_wide_adjoint_qr",s.used_wide_adjoint_qr},{"actual_factor_m",s.actual_factor_m},{"actual_factor_n",s.actual_factor_n},
          {"input_adjoint_seconds",s.input_adjoint_nanoseconds/1e9},{"output_adjoint_seconds",s.output_adjoint_nanoseconds/1e9},
          {"adjoint_timing_scope","included in core_qr_lq/core_backtransform respectively; provider internal memory/cgroup NOT_VERIFIED"},
          {"communication_scope","explicit native routes only; excludes MPI internal to ScaLAPACK"}};
        if(operation.split_profile)record["native_operation"]["split_detail"]=SplitProfileJson(*operation.split_profile,s);
        if(operation.merge_profile)record["native_operation"]["merge_detail"]=MergeProfileJson(*operation.merge_profile);
        if(operation.rx_profile)record["native_operation"]["rx_detail"]=RxProfileJson(*operation.rx_profile);
      }
      if (std::strcmp(event, "layer_end") == 0 || std::strcmp(event, "run_end") == 0) {
        auto prefix = nlohmann::ordered_json{{"available", false}};
        if (ledger != nullptr) {
          const auto analysis = ledger->OnlinePrefixAt(last_ns_);
          if (analysis.has_value()) {
            auto categories = nlohmann::ordered_json::object();
            for (std::size_t i = 0; i < analysis->category_ns.size(); ++i)
              categories[ExclusiveActivityCategoryName(
                  static_cast<ExclusiveActivityCategory>(i))] = analysis->category_ns[i];
            prefix = {{"available", true}, {"valid", analysis->valid},
                      {"error", static_cast<unsigned>(analysis->error)},
                      {"begin_ns", ledger->window().begin_ns}, {"end_ns", last_ns_},
                      {"covered_union_ns", analysis->covered_union_ns},
                      {"category_ns", std::move(categories)},
                      {"observed_scope_count", ledger->observed_scope_count()}};
          }
        }
        record["layer_profile"] = {
            {"schema", "sam.layer_profile.v1"},
            {"scope", std::strcmp(event, "layer_end") == 0
                ? "cumulative_through_completed_layer" : "cumulative_through_run_end"},
            {"completed_layer_count", completed_layers_},
            {"counters", BuildRankPerformanceCountersJson(snapshot)},
            {"exclusive_prefix", std::move(prefix)}};
      }
      // One append/flush per milestone; no new MPI, file or worker per layer.
      record["sink_capture_ns"]=SteadyClockNanoseconds()-capture_begin;
      record["diagnostic_overhead_scope"]="rank-local capture, JSON serialization and write/flush separate; prior serialization/write exclude this record; final milestone reports preceding completed writes";
      Write(live_, record);
    } catch (...) { Error(); }
  }
  void Observe(const char *role) noexcept override {
    try {
      std::lock_guard<std::mutex> lock(affinity_mutex_);
      if (!roles_.insert(role).second) return;
      cpu_set_t mask;
      char host[256]{};
      if (sched_getaffinity(0, sizeof(mask), &mask) != 0 ||
          gethostname(host, sizeof(host) - 1) != 0) { Error(); return; }
      auto cpus = nlohmann::ordered_json::array();
      for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
        if (CPU_ISSET(cpu, &mask)) cpus.push_back(cpu);
      Write(affinity_, {{"schema", "sam.live_affinity.v1"}, {"rank", rank_},
                        {"role", role}, {"native_thread_id", syscall(SYS_gettid)},
                        {"host", host}, {"cpu_mask", cpus},
                        {"observation", "sched_getaffinity"}});
    } catch (...) { Error(); }
  }
 private:
  void PublishFrontend(const char* event,std::uint64_t now) noexcept {
    const auto transition=factor_stage_transition;
    const auto op=CurrentNativeOperation();
    if(!op.available||frontend_==nullptr)return;
    const bool factor=transition.available&&FrontendFactorStage(transition.stage)&&op.active;
    const bool operation=op.metadata.frontend_boundaries&&
        (std::strcmp(event,"native_operation_start")==0||
         std::strcmp(event,"native_operation_end")==0||
         std::strcmp(event,"native_operation_completed")==0||
         std::strcmp(event,"native_operation_failed")==0);
    if(!factor&&!operation)return;
    try {
      const auto record=operation
          ?FrontendOperationEventJson(op,event,now,rank_,++frontend_sequence_)
          :FrontendEventJson(op,transition,event,now,rank_,++frontend_sequence_);
      Write(frontend_,record);
    }catch(...){Error();}
  }
  static nlohmann::ordered_json RxProfileJson(const NativeRxProfile& value){
    using J=nlohmann::ordered_json;const auto& s=value.gates;
    const char* coverage=value.completed_gate_samples==value.local_gate_attempts?
      (value.completed_gate_samples?"COMPLETED_LOCAL_GATES":"NO_LOCAL_GATES"):"PARTIAL_COMPLETED_LOCAL_GATES";
    J result={{"scope","rank-local complete Gates call for non-diagonal RX; excludes ApplyRX gate construction; five disjoint intervals; gate and route child counters overlap outer intervals and are not additive"},
      {"statistics_coverage",coverage},{"unobserved","library-internal MPI, allocation-only wall, and uninstrumented per-gate agreement calls; zero legacy counters are not evidence of no work"},
      {"gemm_geometry_scope","most recently prepared completed local gate batch"},
      {"operation_geometry_scope","whole WORLD call has no single tensor/grid; top-level zero shape/grid/owner fields are not applicable; see existing logical operation blocks and child gate metadata"},
      {"chains_world",value.chains},{"local_chains",value.local_chains},{"local_gate_attempts",value.local_gate_attempts},
      {"completed_gate_samples",value.completed_gate_samples},{"route_instrumented_gate_samples",value.route_instrumented_gate_samples},
      {"tensor_path_gate_samples",value.tensor_path_gate_samples},{"layout_searches_world",value.layout_searches},
      {"layout_cache_hits_world",value.layout_cache_hits},{"layout_conversions_world",value.layout_conversions},
      {"gate_gemm_seconds_inclusive",s.gemm_seconds},{"capture_ns",value.capture_ns},{"capture_failed",value.capture_failed},
      {"capture_scope","counter snapshot/accumulation only; interval-clock and scope overhead not isolated; existing sink_capture/prior_serialization/prior_write fields report sink overhead"},
      {"counter_overflow",value.counter_overflow}};
    constexpr std::array<const char*,5> names{"prepare","input_routes","owner_execution","output_routes","publication"};
    result["intervals"]=J::array();for(std::size_t i=0;i<names.size();++i){const auto& p=value.intervals[i];
      result["intervals"].push_back({{"name",names[i]},{"begin_ns",p.begin_ns},{"end_ns",p.end_ns},{"failed",p.failed},{"completed",p.end_ns!=0&&!p.failed}});}
    for(std::size_t i=0;i<value.routes.size();++i){const auto& r=value.routes[i];
      result["layout_routes"][i?"output":"input"]={{"coverage",value.route_samples[i]?"COMPLETED_LOCAL_ROUTE_SCOPES":"NO_COMPLETED_ROUTE_SCOPES"},
        {"samples",value.route_samples[i]},{"passes",r.redistribution_passes},{"seconds_inclusive",r.redistribution_seconds},
        {"setup_seconds",r.redistribution_setup_seconds},{"mapping_seconds",r.redistribution_mapping_seconds},
        {"send_pack_seconds",r.redistribution_send_pack_seconds},{"receive_apply_seconds",r.redistribution_receive_apply_seconds},
        {"communication_seconds",r.redistribution_communication_seconds},{"owner_exchange_detail_available",r.owner_exchange_detail_available},{"counts_exchange_seconds",r.redistribution_counts_exchange_seconds},{"payload_exchange_seconds",r.redistribution_payload_exchange_seconds},{"counts_exchange_calls",r.redistribution_counts_exchange_calls},{"payload_exchange_calls",r.redistribution_payload_exchange_calls},{"agreement_seconds",r.redistribution_agreement_seconds},
        {"agreement_calls",r.redistribution_agreement_calls},{"frames",r.redistribution_frames},
        {"wire_sent_bytes",r.redistribution_wire_sent_bytes},{"wire_received_bytes",r.redistribution_wire_received_bytes}};}
    return result;
  }
  static nlohmann::ordered_json MergeProfileJson(const NativeMergeProfile& value){
    using J=nlohmann::ordered_json;
    J result={{"scope","rank-local logical merge; three disjoint intervals; kernel/route child counters inclusive, not additive wall time; library MPI unobserved"},
      {"capture_ns",value.capture_ns},{"capture_failed",value.capture_failed}};
    constexpr std::array<const char*,3> names{"input_preparation","kernel","final_route_store"};
    result["intervals"]=J::array();for(std::size_t i=0;i<names.size();++i){const auto& p=value.intervals[i];
      result["intervals"].push_back({{"name",names[i]},{"begin_ns",p.begin_ns},{"end_ns",p.end_ns},{"failed",p.failed},{"completed",p.end_ns!=0&&!p.failed}});}
    constexpr std::array<const char*,6> descriptors{"source_left","source_right","prepared_left","prepared_right","kernel_output","stored_output"};
    for(std::size_t i=0;i<descriptors.size();++i){const auto& d=value.descriptors[i];
      result["descriptors"][descriptors[i]]={{"available",d.available},{"participant",d.participant},
        {"owners",d.owners?J(*d.owners):J(nullptr)},{"grid",d.grid},{"shape",d.shape},{"tile",d.tile},
        {"layout_hash",d.layout_hash},{"local_rows",d.local_rows},{"local_columns",d.local_columns},
        {"leading_dimension",d.leading_dimension},{"storage_elements",d.storage_elements}};}
    constexpr std::array<const char*,3> routes{"prepared_left","prepared_right","stored_output"};
    for(std::size_t i=0;i<routes.size();++i){const auto& s=value.routes[i];
      result["routes"][routes[i]]={{"available",s.route_detail_available},{"passes",s.redistribution_passes},
        {"reused_buffers",s.reused_buffers},{"seconds",s.redistribution_seconds},
        {"wire_sent_bytes",s.redistribution_wire_sent_bytes},{"wire_received_bytes",s.redistribution_wire_received_bytes},
        {"agreement_calls",s.redistribution_agreement_calls},{"frames",s.redistribution_frames},{"owner_exchange_detail_available",s.owner_exchange_detail_available},{"counts_exchange_seconds",s.redistribution_counts_exchange_seconds},{"payload_exchange_seconds",s.redistribution_payload_exchange_seconds},{"counts_exchange_calls",s.redistribution_counts_exchange_calls},{"payload_exchange_calls",s.redistribution_payload_exchange_calls}};}
    return result;
  }
  static nlohmann::ordered_json SplitProfileJson(const NativeSplitProfile& value,const platform::NativeTensorStatistics& factor){
    using J=nlohmann::ordered_json;
    J result={{"scope","rank-local elapsed after MoveCenter; seven disjoint intervals; factor/route child counters inclusive, not additive wall time; library MPI unobserved"},
      {"capture_ns",value.capture_ns},{"capture_failed",value.capture_failed}};
    constexpr std::array<const char*,7> names{"setup","private_input","factor_call","factor_result_scale","left_store","right_store","publication"};
    result["intervals"]=J::array();for(std::size_t i=0;i<names.size();++i){const auto& p=value.intervals[i];
      result["intervals"].push_back({{"name",names[i]},{"begin_ns",p.begin_ns},{"end_ns",p.end_ns},{"failed",p.failed},{"completed",p.end_ns!=0&&!p.failed}});}
    constexpr std::array<const char*,6> descriptors{"source","private_input","left_factor","stored_left","right_factor","stored_right"};
    for(std::size_t i=0;i<descriptors.size();++i){const auto& d=value.descriptors[i];
      result["descriptors"][descriptors[i]]={{"available",d.available},{"participant",d.participant},
        {"owners",d.owners?J(*d.owners):J(nullptr)},{"grid",d.grid},{"shape",d.shape},{"tile",d.tile},
        {"layout_hash",d.layout_hash},{"local_rows",d.local_rows},{"local_columns",d.local_columns},
        {"leading_dimension",d.leading_dimension},{"storage_elements",d.storage_elements}};}
    const auto core_owners=[&](std::size_t count,bool& valid){J owners=J::array();valid=value.parent_owners!=nullptr;
      for(std::size_t i=0;valid&&i<count;++i){std::size_t parent=i;
        if(value.core_parent_ranks&&!value.core_parent_ranks->empty()){
          if(i>=value.core_parent_ranks->size()){valid=false;break;}parent=(*value.core_parent_ranks)[i];}
        if(parent>=value.parent_owners->size()){valid=false;break;}owners.push_back((*value.parent_owners)[parent]);}
      return owners;};
    bool selected_valid=false;auto owners=core_owners(value.core_ranks,selected_valid);
    result["selected_core"]={{"mapping_valid",selected_valid},{"owners",std::move(owners)},{"grid",value.core_grid},{"tile",value.core_tile},
      {"scope","selected owner contract; actual shape/grid/tile from factor counters on factor participants"}};
    bool actual_valid=false;auto actual_owners=core_owners(factor.actual_core_ranks,actual_valid);
    result["actual_core"]={{"available",actual_valid&&factor.core_statistics_available&&factor.actual_core_ranks!=0},
      {"owners",std::move(actual_owners)},{"shape",{factor.actual_core_m,factor.actual_core_n}},
      {"grid",{factor.actual_core_grid_rows,factor.actual_core_grid_columns}},{"tile",factor.actual_core_tile},
      {"scope","observed on factor parent participants only; spectators do not invent core measurements"}};
    constexpr std::array<const char*,3> routes{"private_input","left_store","right_store"};
    for(std::size_t i=0;i<routes.size();++i){const auto& s=value.routes[i];
      result["routes"][routes[i]]={{"available",s.route_detail_available},{"passes",s.redistribution_passes},
        {"seconds",s.redistribution_seconds},{"wire_sent_bytes",s.redistribution_wire_sent_bytes},{"wire_received_bytes",s.redistribution_wire_received_bytes},
        {"frames",s.redistribution_frames},{"agreement_calls",s.redistribution_agreement_calls},{"agreement_seconds",s.redistribution_agreement_seconds},
        {"setup_seconds",s.redistribution_setup_seconds},{"mapping_seconds",s.redistribution_mapping_seconds},
        {"packing_seconds",s.redistribution_packing_seconds},{"send_pack_seconds",s.redistribution_send_pack_seconds},
        {"receive_apply_seconds",s.redistribution_receive_apply_seconds},{"communication_seconds",s.redistribution_communication_seconds},{"owner_exchange_detail_available",s.owner_exchange_detail_available},{"counts_exchange_seconds",s.redistribution_counts_exchange_seconds},{"payload_exchange_seconds",s.redistribution_payload_exchange_seconds},{"counts_exchange_calls",s.redistribution_counts_exchange_calls},{"payload_exchange_calls",s.redistribution_payload_exchange_calls}};}
    for(std::size_t i=0;i<kFactorStageNames.size();++i){const auto& a=value.factor_begin[i];const auto& b=value.factor_end[i];
      result["factor_counter_snapshots"][kFactorStageNames[i]]={{"begin_calls",a.calls},{"end_calls",b.calls},
        {"begin_ns",a.nanoseconds},{"end_ns",b.nanoseconds},{"begin_active",a.active},{"end_active",b.active},
        {"begin_failures",a.failures},{"end_failures",b.failures}};}
    return result;
  }
  static constexpr std::uint64_t kProgressIntervalNs = UINT64_C(30000000000);
  LiveProbe(const char *root, PerformanceProfileRecorder *recorder, int rank)
      : recorder_(recorder), rank_(rank) {
    std::ostringstream stem;
    stem << "rank-" << std::setfill('0') << std::setw(5) << rank;
    const auto base = std::filesystem::path(root) / stem.str();
    live_ = Open(base.string() + ".live.jsonl");
    frontend_ = Open(base.string() + ".progress.jsonl");
    affinity_ = Open(base.string() + ".affinity.jsonl");
    // Actual loaded mappings at startup; later dlopen activity is not covered.
    const auto maps_begin = SteadyClockNanoseconds();
    FILE *maps = Open(base.string() + ".maps.txt");
    FILE *source = std::fopen("/proc/self/maps", "r");
    if (maps != nullptr && source != nullptr) {
      char buffer[8192];
      std::size_t bytes = 0;
      while ((bytes = std::fread(buffer, 1, sizeof(buffer), source)) != 0)
        if (std::fwrite(buffer, 1, bytes, maps) != bytes) { Error(); break; }
      if (std::ferror(source) != 0) Error();
    } else { Error(); }
    if (source != nullptr && std::fclose(source) != 0) Error();
    if (maps != nullptr && std::fclose(maps) != 0) Error();
    const auto maps_end = SteadyClockNanoseconds();
    if (maps_end > maps_begin && maps_begin != 0)
      maps_ns_ = maps_end - maps_begin;
    else Error();
    active_live_affinity.store(this, std::memory_order_release);
    Observe("main");
    if (recorder_ != nullptr) {
      factor_stage_counters={};
      factor_stage_observer={recorder_,[](void* state,const char* event)noexcept{
        static_cast<PerformanceProfileRecorder*>(state)->LiveMilestone(event,0);
      },FactorStageClock};
      recorder_->SetLiveSink(this);
      recorder_->LiveMilestone("startup", 0);
    } else { Error(); }
  }
  FILE *Open(const std::string &path) noexcept {
    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0) { Error(); return nullptr; }
    FILE *stream = fdopen(fd, "w");
    if (stream == nullptr) { close(fd); Error(); }
    return stream;
  }
  static nlohmann::ordered_json Counter(const ProfileCounter &c) {
    return {{"calls", c.calls}, {"ns", c.nanoseconds},
            {"outbound_bytes", c.outbound_bytes}, {"inbound_bytes", c.inbound_bytes}};
  }
  void Write(FILE *&stream, const nlohmann::ordered_json &record) {
    const auto serialization_begin=SteadyClockNanoseconds();
    const auto text = record.dump() + '\n';
    const auto begin = SteadyClockNanoseconds();
    if(begin>=serialization_begin)serialization_ns_.fetch_add(begin-serialization_begin);
    ++writes_;
    if (stream == nullptr ||
        std::fwrite(text.data(), 1, text.size(), stream) != text.size() ||
        std::fflush(stream) != 0) {
      Error();
      // Stop this stream permanently: a short write may leave only the final
      // line incomplete, never a broken line followed by valid records.
      if (stream != nullptr) std::fclose(stream);
      stream = nullptr;
    }
    const auto end = SteadyClockNanoseconds();
    if (end > begin && begin != 0) write_ns_.fetch_add(end - begin);
    else Error();
  }
  void Error() noexcept {
    if (errors_.fetch_add(1) == 0)
      std::fputs("SAM live probe diagnostic health failure\n", stderr);
  }
  PerformanceProfileRecorder *recorder_;
  int rank_;
  FILE *live_ = nullptr;
  FILE *frontend_ = nullptr;
  std::uint64_t frontend_sequence_=0;
  FILE *affinity_ = nullptr;
  std::uint64_t last_ns_ = 0;
  std::uint64_t maps_ns_ = 0;
  std::size_t layer_ = 0;
  std::size_t completed_layers_ = 0;
  bool saw_layer_start_ = false;
  std::atomic<std::uint64_t> errors_{0}, writes_{0}, write_ns_{0},serialization_ns_{0};
  std::mutex affinity_mutex_;
  std::set<std::string> roles_;
};
}  // namespace sam::benchmark
#endif
