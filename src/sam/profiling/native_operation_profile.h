#ifndef SAM_BENCHMARK_NATIVE_OPERATION_PROFILE_H_
#define SAM_BENCHMARK_NATIVE_OPERATION_PROFILE_H_
#include "profiling/factor_stage_profile.h"
#include "profiling/native_operation_statistics.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <vector>

namespace sam::benchmark {
// Execution-layer identity shared by serial and parallel observations. Torus,
// bootstrap and measurement do not enter this scope; their ordinal is unknown.
inline thread_local std::optional<std::size_t> circuit_layer_ordinal;
class ScopedCircuitLayer final {
 public:
  explicit ScopedCircuitLayer(std::size_t ordinal) noexcept
      : previous_(circuit_layer_ordinal) { circuit_layer_ordinal=ordinal; }
  ~ScopedCircuitLayer() noexcept { circuit_layer_ordinal=previous_; }
  ScopedCircuitLayer(const ScopedCircuitLayer&)=delete;
  ScopedCircuitLayer& operator=(const ScopedCircuitLayer&)=delete;
 private:
  std::optional<std::size_t> previous_;
};
struct NativeOperationMemory {
  std::size_t resident_bytes=0,workspace_bytes=0,peak_total_bytes=0;
};
// Bounded stack data, borrowed ONLY during synchronous scope observation.
// Owner vectors belong to the runtime's cached groups. No tensor is retained.
struct NativeSplitDescriptor {
  bool available=false,participant=false;
  const std::vector<std::size_t>* owners=nullptr;
  std::array<std::size_t,2> shape{},grid{};
  std::uint64_t layout_hash=0;
  std::size_t tile=0,local_rows=0,local_columns=0,leading_dimension=0,storage_elements=0;
};
struct NativeSplitInterval {
  std::uint64_t begin_ns=0,end_ns=0;
  bool failed=false;
};
struct NativeSplitProfile {
  std::array<NativeSplitInterval,7> intervals{};
  // source, private input, left factor, stored left, right factor, stored right
  std::array<NativeSplitDescriptor,6> descriptors{};
  // private input route, left Store route, right Store route
  std::array<platform::NativeTensorStatistics,3> routes{};
  std::array<FactorStageCounter,kFactorStageNames.size()> factor_begin{},factor_end{};
  const std::vector<std::size_t>* parent_owners=nullptr;
  const std::vector<std::size_t>* core_parent_ranks=nullptr;
  std::size_t core_ranks=0,core_tile=0;
  std::array<std::size_t,2> core_grid{};
  std::uint64_t capture_ns=0;
  bool capture_failed=false;
};
struct NativeMergeProfile {
  // preparation, kernel, final route/store (including publication).
  std::array<NativeSplitInterval,3> intervals{};
  // published left/right, prepared left/right, kernel output, stored output.
  std::array<NativeSplitDescriptor,6> descriptors{};
  // prepared left/right routes, final output route; inclusive child counters.
  std::array<platform::NativeTensorStatistics,3> routes{};
  std::uint64_t capture_ns=0;
  bool capture_failed=false;
};
struct NativeRxProfile {
  // Complete Gates call, excluding ApplyRX's small gate construction. Fixed
  // metadata only; counters describe this rank, never an inferred WORLD sum.
  std::array<NativeSplitInterval,5> intervals{};
  platform::NativeTensorStatistics gates;
  std::array<platform::NativeTensorStatistics,2> routes{};
  std::array<std::uint64_t,2> route_samples{};
  std::uint64_t chains=0,local_chains=0,local_gate_attempts=0,completed_gate_samples=0;
  std::uint64_t route_instrumented_gate_samples=0,tensor_path_gate_samples=0;
  std::uint64_t layout_searches=0,layout_cache_hits=0,layout_conversions=0,capture_ns=0;
  bool capture_failed=false,counter_overflow=false;
  void Add(std::uint64_t& out,std::uint64_t value) noexcept {
    if(value>std::numeric_limits<std::uint64_t>::max()-out){out=std::numeric_limits<std::uint64_t>::max();counter_overflow=true;}
    else out+=value;
  }
  void Accumulate(platform::NativeTensorStatistics& out,const platform::NativeTensorStatistics& in) noexcept {
    using T=platform::NativeTensorStatistics;
    constexpr std::array integers{&T::reused_buffers,&T::redistribution_passes,&T::local_repacked_values,
      &T::remote_sent_values,&T::remote_received_values,&T::gemm_calls,&T::retained_gate_outputs,
      &T::input_redistribution_passes,&T::output_redistribution_passes,&T::input_redistribution_wire_bytes,&T::output_redistribution_wire_bytes,
      &T::packed_gate_outputs,&T::packed_gate_frames,&T::packed_local_values,&T::packed_padded_values,
      &T::exchanged_gate_outputs,&T::partner_gate_outputs,&T::packed_pack_bytes,&T::packed_unpack_bytes,&T::packed_complex_multiply_adds,
      &T::redistribution_counts_exchange_calls,&T::redistribution_payload_exchange_calls,
      &T::redistribution_agreement_calls,&T::redistribution_frames,&T::redistribution_wire_sent_bytes,
      &T::redistribution_wire_received_bytes,&T::redistribution_coordinate_decodes};
    for(auto field:integers)Add(out.*field,in.*field);
    constexpr std::array seconds{&T::gemm_seconds,&T::redistribution_seconds,&T::packed_pack_seconds,&T::packed_unpack_seconds,
      &T::redistribution_counts_exchange_seconds,&T::redistribution_payload_exchange_seconds,
      &T::redistribution_mapping_seconds,&T::redistribution_packing_seconds,&T::redistribution_communication_seconds,
      &T::redistribution_setup_seconds,&T::redistribution_send_pack_seconds,&T::redistribution_receive_apply_seconds,&T::redistribution_agreement_seconds};
    for(auto field:seconds)out.*field+=in.*field;
    out.packed_threads=std::max(out.packed_threads,in.packed_threads);out.packed_dimension=std::max(out.packed_dimension,in.packed_dimension);
    out.tensor_path_statistics_available=out.tensor_path_statistics_available||in.tensor_path_statistics_available;
    out.route_detail_available=out.route_detail_available||in.route_detail_available;
    out.owner_exchange_detail_available=out.owner_exchange_detail_available||in.owner_exchange_detail_available;
    using G=platform::NativeGemmStatistics;auto& a=out.gemm_details;const auto& b=in.gemm_details;
    constexpr std::array gemm_counts{&G::calls,&G::batches,&G::preparations,&G::protocol_collectives,&G::finite_collectives};
    for(auto field:gemm_counts)Add(a.*field,b.*field);
    a.preparation_seconds+=b.preparation_seconds;a.protocol_seconds+=b.protocol_seconds;
    a.finite_seconds+=b.finite_seconds;a.library_seconds+=b.library_seconds;
    if(b.preparations){a.first_m=b.first_m;a.first_n=b.first_n;a.first_k=b.first_k;a.last_m=b.last_m;a.last_n=b.last_n;a.last_k=b.last_k;}
  }
};
class NativeSplitIntervalScope final {
 public:
  explicit NativeSplitIntervalScope(NativeSplitInterval* value)noexcept:value_(value),exceptions_(std::uncaught_exceptions()){
    if(value_)value_->begin_ns=FactorStageClock();
  }
  ~NativeSplitIntervalScope()noexcept{if(value_){value_->end_ns=FactorStageClock();value_->failed=std::uncaught_exceptions()>exceptions_;}}
 private:
  NativeSplitInterval* value_;int exceptions_;
};
struct NativeOperationMetadata {
  const char* kind="unknown";
  std::size_t layer=0,ordinal=0,block=0,source_block=0;
  std::size_t owner_ranks=0,owner_first_rank=0,owner_nodes=0,threads=0,participants=0;
  std::uint64_t input_layout_hash=0,output_layout_hash=0;
  std::array<std::size_t,2> grid{0,0};
  std::size_t tile=0;
  std::array<std::size_t,2> input_shape{0,0},output_shape{0,0};
  std::size_t core_ranks=0,core_nodes=0,core_threads=0,core_tile=0;
  std::array<std::size_t,2> core_grid{0,0};
  std::size_t full_rank=0,retained_rank=0,planned_peak_bytes=0;
  const char* selection_reason="";
  std::uint64_t source_group=0,environment_group=0;
  std::size_t physical_count=0,physical_panel=0,opening_output_tile_owners=0,closing_output_tile_owners=0;
  double geometry_heuristic=0;
  bool center_move=false;
  std::size_t center_from=0,center_to=0;
  const void* memory_context=nullptr;
  void (*read_memory)(const void*,NativeOperationMemory*)=nullptr;
  // Opt in coarse parallel-operation boundaries without changing the event
  // frequency of existing native kernels. No extra global synchronization.
  bool frontend_boundaries=false;
  // Borrowed from the executing plan, valid for this scope's synchronous
  // observations only. Transient regroup block IDs can be mapped by sites.
  const std::vector<std::size_t>* physical_sites=nullptr;
  std::size_t physical_site_begin=0;
  std::optional<std::size_t> layer_ordinal;
};
struct NativeOperationSnapshot {
  bool available=false,active=false,failed=false;
  std::uint64_t instance=0;
  NativeOperationMetadata metadata;
  std::uint64_t begin_ns=0,end_ns=0;
  std::size_t resident_bytes=0,workspace_bytes=0,ledger_peak_total_bytes=0;
  platform::NativeTensorStatistics statistics;
  // Only CurrentNativeOperation() inside the synchronous observer exposes it.
  // native_operation_last always clears this pointer before publication.
  const NativeSplitProfile* split_profile=nullptr;
  const NativeMergeProfile* merge_profile=nullptr;
  const NativeRxProfile* rx_profile=nullptr;
};
class NativeOperationScope;
inline thread_local const NativeOperationScope* native_operation_active=nullptr;
inline thread_local NativeOperationSnapshot native_operation_last{};
inline thread_local std::uint64_t native_operation_instance=0;

// One fixed-size record per active operation. No MPI, tensor scan or numerical
// probe; publication reuses the live sink's bounded progress policy.
class NativeOperationScope final {
 public:
  explicit NativeOperationScope(NativeOperationMetadata metadata,
      const platform::NativeTensorStatistics* statistics=nullptr,bool durable_completion=false,
      const NativeSplitProfile* split_profile=nullptr,const NativeMergeProfile* merge_profile=nullptr,
      const NativeRxProfile* rx_profile=nullptr) noexcept
      :metadata_(metadata),statistics_(statistics),parent_(native_operation_active),
       observer_(factor_stage_observer),exceptions_(std::uncaught_exceptions()),
       begin_(FactorStageClock()),durable_completion_(durable_completion),split_profile_(split_profile),merge_profile_(merge_profile),rx_profile_(rx_profile) {
    metadata_.layer_ordinal=circuit_layer_ordinal;
    instance_=++native_operation_instance;
    native_operation_active=this;Publish("native_operation_start");
  }
  ~NativeOperationScope() noexcept {
    end_=FactorStageClock();failed_=failed_||std::uncaught_exceptions()>exceptions_;
    native_operation_last=Snapshot();
    native_operation_last.split_profile=nullptr;
    native_operation_last.merge_profile=nullptr;
    native_operation_last.rx_profile=nullptr;
    native_operation_last.metadata.physical_sites=nullptr;
    Publish(native_operation_last.failed?"native_operation_failed":durable_completion_?"native_operation_completed":"native_operation_end");
    native_operation_active=parent_;
  }
  NativeOperationScope(const NativeOperationScope&)=delete;
  NativeOperationScope& operator=(const NativeOperationScope&)=delete;
  NativeOperationMetadata& metadata() noexcept{return metadata_;}
  void SetOutputShape(std::array<std::size_t,2> shape) noexcept{metadata_.output_shape=shape;}
  void MarkFailed() noexcept{failed_=true;}
  NativeOperationSnapshot Snapshot() const noexcept {
    NativeOperationSnapshot result;result.available=true;result.active=!end_;
    result.instance=instance_;
    result.failed=failed_;result.metadata=metadata_;result.metadata.memory_context=nullptr;result.metadata.read_memory=nullptr;
    result.begin_ns=begin_;result.end_ns=end_;
    if(statistics_)result.statistics=*statistics_;
    result.split_profile=split_profile_;
    result.merge_profile=merge_profile_;
    result.rx_profile=rx_profile_;
    try{if(metadata_.read_memory){NativeOperationMemory memory;metadata_.read_memory(metadata_.memory_context,&memory);
      result.resident_bytes=memory.resident_bytes;result.workspace_bytes=memory.workspace_bytes;
      result.ledger_peak_total_bytes=memory.peak_total_bytes;}}
    catch(...){result.failed=true;}
    return result;
  }
 private:
  void Publish(const char* event) const noexcept{if(observer_.publish)observer_.publish(observer_.state,event);}
  NativeOperationMetadata metadata_;
  const platform::NativeTensorStatistics* statistics_;
  const NativeOperationScope* parent_;
  FactorStageObserver observer_;int exceptions_;
  std::uint64_t begin_,end_=0,instance_=0;bool failed_=false;
  bool durable_completion_=false;
  const NativeSplitProfile* split_profile_=nullptr;
  const NativeMergeProfile* merge_profile_=nullptr;
  const NativeRxProfile* rx_profile_=nullptr;
};
inline NativeOperationSnapshot CurrentNativeOperation() noexcept {
  return native_operation_active?native_operation_active->Snapshot():native_operation_last;
}
}  // namespace sam::benchmark
#endif
