#ifndef SAM_PLATFORM_MPI_NATIVE_RESIDENT_FLOW_H_
#define SAM_PLATFORM_MPI_NATIVE_RESIDENT_FLOW_H_
#include "platform/mpi_native_tensor_runtime.h"
#include "platform/scalapack_native_factorization.h"
#include "contracts/circuit_ir.h"
#include "distributed/dynamic_partition_program.h"
#include <optional>
#include <limits>
namespace sam::distributed { class NativeResidentFlowExecutor; }
namespace sam::platform {
// Immutable deployment placement for one physical block in a partition.
// Runtime chi is bounded by the input/cut capacities, never a fixed preset.
struct NativeResidentSplitPlacement {
  std::vector<std::size_t> source_partition,target_partition;
  std::size_t source_block_index=0,core_threads=0,core_nodes=0;
  NativeCoreSvdLayout core;
};
struct NativeResidentFlowOptions {
  // Sequential bond updates with distributed QR/LQ, SVD and contractions.
  bool incremental_qr=false;
  bool center_right_bond_panels=false;
  NativeWideSvdRoute wide_svd_route=NativeWideSvdRoute::kNativeLq;
  NativeCenterLqRoute center_lq_route=NativeCenterLqRoute::kNativeLq;
  CircuitIR circuit;
  std::optional<distributed::DynamicPartitionSchedule> schedule;
  std::vector<NativeResidentBlockPlacement> placements;
  std::vector<NativeResidentSplitPlacement> split_placements;
  std::size_t planned_peak_bytes=0;
  std::size_t frame_elements=4096;
  // Explicit v2 route workspace authority; zero retains the legacy route.
  std::size_t admitted_route_workspace_bytes=0;
  // Zero keeps the ordinary path for callers without a frozen packed budget.
  std::size_t packed_frame_elements=0;
  // Production binds this to the frozen provider workspace reservation.
  std::size_t workspace_limit_bytes=std::numeric_limits<std::size_t>::max();
};
std::shared_ptr<distributed::NativeResidentFlowExecutor>
BuildMpiNativeResidentFlow(MPI_Comm,
    const std::shared_ptr<local::MemoryLedger>&,
    NativeResidentFlowOptions,
    std::shared_ptr<NativeContainedGroupPolicy> policy=nullptr);
}
#endif
