#ifndef SAM_MEASUREMENT_TRANSFER_BACKEND_H_
#define SAM_MEASUREMENT_TRANSFER_BACKEND_H_

#include "contracts/sam_types.h"
#include "measurement/streaming_conditional_cdf.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <limits>
#include <stdexcept>
#include <vector>

namespace sam::distributed { class DistributedBlockMps; }
namespace sam::local { class MemoryLedger; }
namespace sam::measurement {
struct ContractionQuery;

// Local cumulative counters. Explicit routed bytes exclude library-internal
// PBLAS traffic; configured library threads are not an observed thread count.
struct TransferBackendStatistics {
  // Reused local-operator right boundaries; hits avoid tensor GEMM for a new
  // left prefix. These are local counters, not memory or speed estimates.
  std::uint64_t suffix_cache_builds=0,suffix_cache_hits=0,suffix_cache_evictions=0;
  std::uint64_t suffix_cache_skips=0,suffix_cache_dots=0;
  std::uint64_t spin_prefix_batches=0,spin_prefix_sites=0;
  std::uint64_t spin_prefix_source_imports=0,spin_prefix_source_reuses=0,spin_prefix_products=0;
  std::uint64_t ready_group_waves=0,ready_group_jobs=0,ready_group_maximum=0;
  std::uint64_t ready_group_admission_skips=0,ready_group_source_values=0;
  std::uint64_t ready_group_source_reuses=0;
  double ready_group_compute_seconds=0,ready_group_wait_seconds=0;
  std::uint64_t pzgemm_calls=0, panels=0, imported_values=0;
  std::uint64_t remote_sent_bytes=0, layout_changes=0;
  std::uint64_t route_frames=0, redistribution_frames=0;
  std::uint64_t scatter_route_frames=0, gather_route_frames=0,route_workspace_reuses=0;
  // Local pack includes self-destination stores. Payload/metadata are MPI wall
  // times including waiting. Agreement overlaps older inclusive phase timers.
  double agreement_seconds=0,route_metadata_seconds=0,route_pack_local_seconds=0;
  double route_payload_seconds=0,route_apply_seconds=0,route_allocation_seconds=0;
  // Native tensor remapping child timers, previously omitted by the adapter.
  double redistribution_mapping_seconds=0,redistribution_setup_seconds=0;
  double redistribution_send_pack_seconds=0,redistribution_receive_apply_seconds=0;
  double redistribution_agreement_seconds=0;
  std::uint64_t redistribution_agreement_calls=0,agreement_calls=0;
  // Real terminal probabilities: one cached plan per block/batch, no wire offsets.
  std::uint64_t probability_route_plans=0,probability_route_calls=0,probability_route_bytes=0;
  double probability_route_pack_seconds=0,probability_route_seconds=0;
  std::uint64_t boundary_imports=0, boundary_exports=0;
  std::uint64_t shared_input_reuses=0, shared_environment_reuses=0, shared_gemm_reuses=0;
  std::uint64_t local_routed_values=0, paired_panel_reuses=0, selected_prefix_rows=0;
  std::uint64_t initial_distribution_builds=0,initial_distribution_hits=0;
  std::uint64_t streamed_weight_panels=0,peak_weight_panel_values=0;
  double pack_seconds=0, kernel_seconds=0, communication_seconds=0;
  std::uint64_t distributed_cdf_panels=0,shared_prefix_rows=0,cdf_threads_max=1;
  std::uint64_t probability_reduce_calls=0,probability_reduce_values=0;
  double cdf_seconds=0,probability_buffer_seconds=0;
  // Child timer of communication_seconds.
  double probability_reduce_seconds=0;
  // Child timers of kernel_seconds; library_seconds includes unobserved PBLAS MPI.
  std::uint64_t fused_closure_queries=0,shared_right_gemm_reuses=0;
  std::uint64_t local_dot_calls=0,local_dot_batches=0;
  double local_contraction_seconds=0;
  std::uint64_t panel_source_reuses=0,local_panel_views=0;
  std::uint64_t peer_panel_exchanges=0,peer_panel_reuses=0,peer_panel_bytes=0,deferred_local_groups=0;
  double peer_panel_seconds=0;
  std::uint64_t panel_permutation_plans=0;
  double peer_panel_pack_seconds=0;
  // Cumulative admitted cache work; local_values counts sharded tensor values,
  // not a process RSS or memory peak. The physical axis stays rank-local.
  std::uint64_t closed_cache_batches=0,closed_cache_local_values=0,closed_cache_groups=0;
  std::uint64_t terminal_cache_batches=0,terminal_cache_imports=0,terminal_cache_hits=0;
  std::uint64_t terminal_cache_local_values=0,terminal_cache_groups=0,terminal_cache_evictions=0;
  double gemm_preparation_seconds=0,gemm_protocol_seconds=0,gemm_finite_seconds=0,gemm_library_seconds=0;
  std::uint64_t gemm_protocol_collectives=0,gemm_finite_collectives=0;
};
struct TransferProgress {
  const char* stage="";
  const char* phase="";
  std::size_t block=0, query=0, panel=0, panel_count=0;
  std::size_t batch_begin=0, query_id=0, sampling_shots=0, sampling_rows=0;
  std::size_t fixed_completed=0,fixed_requested=0;
  // Global canonical graph work, cumulative over the whole fixed request.
  // Nodes have unequal costs; this fraction is not elapsed/remaining time.
  std::size_t fixed_nodes_completed=0,fixed_nodes_total=0;
  std::size_t group_id=0,group_count=1,group_rank=0,group_size=0,ready_job_id=0;
  std::size_t ready_wave_id=0,group_queries=0;
  double group_estimated_work=0;
  bool group_source_reused=false;
  std::array<std::size_t,3> shape{},gemm_shape{},gemm_tiles{};
  std::array<std::size_t,2> gemm_grid{};
  std::array<std::size_t,2> process_grid{}, next_grid{};
  std::size_t configured_threads=1, observed_packing_threads=1;
  TransferBackendStatistics totals;
};
// Owner-only physical-major panel. The sink runs in an existing collective
// exception phase and must not call MPI or retain the borrowed pointer.
using ConditionalWeightSink=std::function<void(std::size_t,std::size_t,const sam::Complex*)>;
using TransferProgressSink=std::function<void(const TransferProgress&)>;
struct TransferBackendWorkspace {
  std::size_t fixed_bytes=0, per_shot_bytes=0;
  // Metadata for every requested result, even when numerical inputs are shared.
  std::size_t per_result_bytes=0;
};

// One dependency-ready graph batch. The descriptor and pointed-to inputs are
// immutable and remain alive throughout ContractReadyBatches. Owner is always
// a rank in the original state communicator, including for subgroup backends.
// Empty closure flags select propagation; right is consulted only for closure.
struct TransferReadyBatch {
  std::size_t job_id=0,block=0,owner=0,batch_begin=0;
  std::vector<const ContractionQuery*> queries;
  std::vector<const std::vector<sam::Complex>*> left;
  std::vector<std::size_t> query_ids;
  std::vector<bool> close;
  const std::vector<sam::Complex>* right=nullptr;
};
using TransferReadyResult=std::vector<std::vector<std::vector<sam::Complex>>>;

// One leaf of the canonical query graph. Leaves with the same parent share a
// left prefix; query pointers are borrowed only for PlanFixedClosures.
struct FixedClosureReuse {
  std::size_t block;
  const ContractionQuery* query;
  std::size_t parent=0;
};

// Optional platform numerical implementation. All calls are collective on the
// state process group and remain on the calling MPI thread. State and ledger
// identities must match. Inputs and returned row-major boundaries live only
// on owner; ContractBlock's outer result has queries.size() on every rank.
// Caller charges its boundary vectors; backend charges its added workspace.
class TransferBackend {
 public:
  virtual ~TransferBackend()=default;
  // A conservative ready-frontier capacity, not a promised concurrency count.
  // All ranks must return the same value. Existing backends retain DFS behavior.
  virtual std::size_t ReadyBatchCapacity() const noexcept { return 1; }
  // Collective on the original state communicator. [job][query] exists on
  // every rank; only each job.owner receives its row-major numerical payload.
  // No result is published by the graph until this whole call succeeds.
  // Caller pre-sizes output to jobs.size() under its error agreement. Moving
  // each returned batch into a slot adds no allocation between collective jobs.
  virtual void ContractReadyBatches(const std::vector<TransferReadyBatch>& jobs,
      TransferReadyResult& output) {
    if(output.size()!=jobs.size())throw std::logic_error("ready output size differs");
    for(std::size_t j=0;j<jobs.size();++j) {
      const auto& job=jobs[j];
      if(job.close.empty())output[j]=ContractBlock(job.block,job.owner,
          job.queries,job.left,job.batch_begin,job.query_ids);
      else output[j]=ContractBlockAndClose(job.block,job.owner,
          job.queries,job.left,job.batch_begin,job.query_ids,job.close,job.right);
      RecordFixedGraphBatchComplete(job.queries.size());
    }
  }
  virtual bool IsBound(const distributed::DistributedBlockMps&,
      const std::shared_ptr<local::MemoryLedger>&) const noexcept=0;
  virtual std::vector<std::vector<sam::Complex>> ContractBlock(
      std::size_t block, std::size_t owner,
      const std::vector<const ContractionQuery*>& queries,
      const std::vector<const std::vector<sam::Complex>*>& left,
      std::size_t batch_begin, const std::vector<std::size_t>& query_ids)=0;
  // Optional scalar closure. A true entry returns one complex value instead
  // of a chi_right squared boundary. nullptr right is an established identity;
  // otherwise right is row-major [ket,bra] on owner. False entries propagate.
  virtual bool SupportsFusedClosures() const noexcept { return false; }
  virtual std::vector<std::vector<sam::Complex>> ContractBlockAndClose(
      std::size_t, std::size_t, const std::vector<const ContractionQuery*>&,
      const std::vector<const std::vector<sam::Complex>*>&, std::size_t,
      const std::vector<std::size_t>&, const std::vector<bool>&,
      const std::vector<sam::Complex>*) {
    throw std::logic_error("fused block closure unsupported");
  }
  virtual std::vector<sam::Complex> ContractRight(std::size_t block,
      std::size_t owner, const std::vector<sam::Complex>& right)=0;
  // nullptr right means an identity environment established by gauge authority.
  // Return raw complex weights: caller retains hermiticity/roundoff checks.
  virtual std::vector<sam::Complex> ConditionalWeights(std::size_t block,
      std::size_t owner, std::size_t batch,
      const std::vector<sam::Complex>& prefixes,
      const std::vector<sam::Complex>* right,
      std::size_t threads_per_rank)=0;
  virtual bool SupportsStreamingWeights() const noexcept { return false; }
  virtual void StreamConditionalWeights(std::size_t,std::size_t,std::size_t,
      const std::vector<sam::Complex>&,const std::vector<sam::Complex>*,
      std::size_t,const ConditionalWeightSink&) {
    throw std::logic_error("streaming conditional weights unsupported");
  }
  virtual bool SupportsRowSampling(std::size_t) const { return false; }
  // row_for_shot is identical metadata on every rank; uniforms/prefixes/right
  // originate at owner. Only owner receives the final choices.
  virtual ConditionalChoices SampleRows(std::size_t,std::size_t,std::size_t,
      const std::vector<sam::Complex>&,const std::vector<sam::Complex>*,
      const std::vector<std::size_t>&,const std::vector<double>&,
      ConditionalCdfPolicy,std::size_t) {
    throw std::logic_error("row-distributed conditional sampling unsupported");
  }
  virtual void RecordCdfThreads(std::size_t) {}
  virtual void RecordInitialDistributionCache(bool) {}
  virtual void SetFixedContext(std::size_t,std::size_t) {}
  virtual void SetFixedGraphContext(std::size_t,std::size_t) {}
  virtual void RecordFixedGraphBatchComplete(std::size_t) {}
  // Local lifetime/pressure hooks for optional immutable sources. Scope begin
  // may fail and must be called within the caller's agreed exception phase.
  // The graph owns one scope; callers outside it retain no cache after a call.
  // A backend must reconcile rank-local eviction before collective cache use.
  virtual void BeginFixedCacheScope(std::size_t = std::numeric_limits<std::size_t>::max()) {}
  // Optional metadata-only plan. No tensor payload is read by the caller.
  virtual void PlanFixedClosures(const std::vector<FixedClosureReuse>&) {}
  virtual void EndFixedCacheScope() noexcept {}
  virtual void TrimFixedCache(std::size_t) noexcept {}
  virtual std::size_t FixedAvailableBytes() const { return std::numeric_limits<std::size_t>::max(); }
  virtual void SetSamplingContext(std::size_t,std::size_t,std::size_t) {}
  virtual std::vector<sam::Complex> AdvancePrefixes(std::size_t block,
      std::size_t owner, const std::vector<std::size_t>& physical,
      const std::vector<sam::Complex>& prefixes,
      std::size_t threads_per_rank)=0;
  virtual std::size_t observed_packing_threads() const noexcept=0;
  virtual TransferBackendStatistics statistics() const noexcept=0;
  // Admission floor only; the backend charges its actual buffers when used.
  virtual TransferBackendWorkspace WorkspaceFloor() const { return {}; }
  virtual TransferBackendWorkspace FixedWorkspaceFloor() const { return WorkspaceFloor(); }
};
}  // namespace sam::measurement
#endif
