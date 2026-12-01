#ifndef SAM_MEASUREMENT_TRANSFER_BACKEND_H_
#define SAM_MEASUREMENT_TRANSFER_BACKEND_H_

#include "contracts/sam_types.h"
#include "measurement/streaming_conditional_cdf.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

namespace sam::distributed { class DistributedBlockMps; }
namespace sam::local { class MemoryLedger; }
namespace sam::measurement {
struct ContractionQuery;

// Local cumulative counters. Explicit routed bytes exclude library-internal
// PBLAS traffic; configured library threads are not an observed thread count.
struct TransferBackendStatistics {
  std::uint64_t pzgemm_calls=0, panels=0, imported_values=0;
  std::uint64_t remote_sent_bytes=0, layout_changes=0;
  std::uint64_t route_frames=0, redistribution_frames=0;
  std::uint64_t scatter_route_frames=0, gather_route_frames=0;
  std::uint64_t boundary_imports=0, boundary_exports=0;
  std::uint64_t shared_input_reuses=0, shared_environment_reuses=0, shared_gemm_reuses=0;
  std::uint64_t local_routed_values=0, paired_panel_reuses=0, selected_prefix_rows=0;
  std::uint64_t streamed_weight_panels=0,peak_weight_panel_values=0;
  double pack_seconds=0, kernel_seconds=0, communication_seconds=0;
  std::uint64_t distributed_cdf_panels=0,shared_prefix_rows=0,cdf_threads_max=1;
  std::uint64_t probability_reduce_calls=0,probability_reduce_values=0;
  double cdf_seconds=0,probability_buffer_seconds=0;
  // Child timer of communication_seconds.
  double probability_reduce_seconds=0;
  // Child timers of kernel_seconds; library_seconds includes unobserved PBLAS MPI.
  std::uint64_t local_dot_calls=0;
  double local_contraction_seconds=0;
  double gemm_preparation_seconds=0,gemm_protocol_seconds=0,gemm_finite_seconds=0,gemm_library_seconds=0;
  std::uint64_t gemm_protocol_collectives=0,gemm_finite_collectives=0;
};
struct TransferProgress {
  const char* stage="";
  const char* phase="";
  std::size_t block=0, query=0, panel=0, panel_count=0;
  std::size_t batch_begin=0, query_id=0, sampling_shots=0, sampling_rows=0;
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
};

// Optional platform numerical implementation. All calls are collective on the
// state process group and remain on the calling MPI thread. State and ledger
// identities must match. Inputs and returned row-major boundaries live only
// on owner; ContractBlock's outer result has queries.size() on every rank.
// Caller charges its boundary vectors; backend charges its added workspace.
class TransferBackend {
 public:
  virtual ~TransferBackend()=default;
  virtual bool IsBound(const distributed::DistributedBlockMps&,
      const std::shared_ptr<local::MemoryLedger>&) const noexcept=0;
  virtual std::vector<std::vector<sam::Complex>> ContractBlock(
      std::size_t block, std::size_t owner,
      const std::vector<const ContractionQuery*>& queries,
      const std::vector<const std::vector<sam::Complex>*>& left,
      std::size_t batch_begin, const std::vector<std::size_t>& query_ids)=0;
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
