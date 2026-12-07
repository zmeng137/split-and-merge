#ifndef SAM_PLATFORM_MPI_SWAP_MPS_RUNTIME_H_
#define SAM_PLATFORM_MPI_SWAP_MPS_RUNTIME_H_
#include "mps/native/mpi_native_tensor_runtime.h"
#include "mps/native/scalapack_native_mps.h"
#include <functional>
namespace sam::platform {
enum class SwapCenterSide { kLeft, kRight };
// Metadata-only admission hook, called identically on all world ranks. The
// supplied output layouts are the actual NEXT shapes (after rank selection).
struct SwapNativePlacementRequest {
  const char* operation=nullptr;
  std::size_t index=0;
  std::vector<std::vector<std::size_t>> input_sites,output_sites;
  std::vector<NativeTensorLayout> input_layouts,output_layouts;
};
struct SwapNativeExecutionOptions {
  NativeTensorRuntimeLimits limits;
  std::size_t packed_frame_elements=std::size_t{1}<<22;
  std::size_t chi_max=1,workspace_limit_bytes=std::numeric_limits<std::size_t>::max();
  double truncation_tolerance=1e-13;
  NativeResidentBlockPlacement default_placement;
  NativeCoreSvdLayout core;
  NativeWideSvdRoute wide_svd_route=NativeWideSvdRoute::kNativeLq;
  std::function<NativeCoreSvdLayout(const SwapNativePlacementRequest&)> core_layout;
  std::function<NativeResidentBlockPlacement(const SwapNativePlacementRequest&)> placement;
  // Called for each resident output after the operation. May select a different
  // storage group and matrix partition, while preserving canonical extents.
  std::function<NativeTensorLayout(const SwapNativePlacementRequest&,std::size_t)> next_layout;
};
struct SwapNativeStatistics {
  std::size_t center_moves=0,merges=0,splits=0,permutations=0,gates=0;
  std::size_t gate_layout_searches=0,gate_layout_cache_hits=0,gate_layout_conversions=0;
  // Logical successful chains/gates, identical on WORLD ranks; not summed
  // rank-local kernel counters or sampled LiveProbe whole-run totals.
  std::size_t diagonal_chains=0,diagonal_gates=0;
  std::size_t last_full_rank=0,last_retained_rank=0;
  double discarded_weight_sum=0,last_discarded_weight=0;
  long double log_amplitude_scale=0;
};
// Column labels in Initialize/Permute/Split are one-based, matching TorusIsingSpec.
// Block.sites uses zero-based physical ids in low-bit-first order.
// World collective API. Published blocks are immutable generations. Every
// operation consumes private storage and publishes only after world agreement.
class MpiSwapMpsRuntime final:public MpiNativeTensorRuntime {
 public:
  MpiSwapMpsRuntime(MPI_Comm,const std::shared_ptr<local::MemoryLedger>&,
      SwapNativeExecutionOptions,std::shared_ptr<NativeContainedGroupPolicy> = nullptr,
      distributed::CollectiveTransport* = nullptr);
  void Initialize(std::size_t rows,std::size_t columns,
      const std::vector<std::vector<std::size_t>>& partition,double theta);
  void Initialize(std::size_t rows,std::size_t columns,
      const std::vector<std::size_t>& widths,double theta);
  void MoveCenter(std::size_t target);
  void Merge(std::size_t index);
  void Permute(std::size_t index,const std::vector<std::size_t>& columns);
  void Split(std::size_t index,const std::vector<std::size_t>& left,
      const std::vector<std::size_t>& right,SwapCenterSide);
  void ApplyRX(double angle);
  void ApplyZZ(const std::vector<std::pair<std::size_t,std::size_t>>&,double angle);
  const std::vector<Block>& blocks()const noexcept{return blocks_;}
  const std::vector<std::vector<std::size_t>>& columns()const noexcept{return columns_;}
  std::size_t center()const noexcept{return center_;}
  const SwapNativeStatistics& statistics()const noexcept{return statistics_;}
  void SetOperationProgress(std::size_t ordinal)noexcept{operation_progress_=ordinal;}
 private:
  std::vector<std::size_t> Sites(const std::vector<std::size_t>&)const;
  std::shared_ptr<Group> Select(const char*,std::size_t,const std::vector<Block>&,
      const std::vector<std::vector<std::size_t>>&,const std::vector<NativeTensorLayout>&);
  Block Store(Block,const char*,std::size_t);
  std::pair<std::shared_ptr<Group>,NativeTensorLayout> PrepareStore(const Block&,const char*,std::size_t);
  void MoveOne(bool right);
  void Gates(const std::vector<std::pair<std::vector<std::size_t>,std::vector<sam::Complex>>>&,bool profile_rx=false);
  void Publish(std::vector<Block>,const std::vector<std::vector<std::size_t>>&,std::size_t);
  SwapNativeExecutionOptions options_;
  distributed::CollectiveTransport* transport_;
  std::vector<Block> blocks_;
  std::vector<std::vector<std::size_t>> columns_;
  std::size_t rows_=0,columns_count_=0,center_=0;
  // Actual retained extents, ordered axes, grid and frame limits form the
  // owned key. FIFO eviction bounds metadata across long evolutions.
  struct GateLayoutEntry {NativeTensorLayout layout;std::size_t bytes=0;};
  std::map<std::vector<std::uint64_t>,GateLayoutEntry> gate_layout_cache_;
  std::vector<std::vector<std::uint64_t>> gate_layout_order_;
  std::optional<local::MemoryReservation> gate_layout_cache_memory_;
  std::size_t gate_layout_cache_bytes_=0;
  SwapNativeStatistics statistics_;
};
}
#endif
