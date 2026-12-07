#ifndef SAM_PLATFORM_NATIVE_OPERATION_STATISTICS_H_
#define SAM_PLATFORM_NATIVE_OPERATION_STATISTICS_H_
#include <cstdint>
namespace sam::platform {
struct NativeGemmStatistics {
  // Rank-local, nonoverlapping timers. library_seconds is opaque PZGEMM wall
  // time INCLUDING any library-internal MPI; protocol_seconds covers only
  // this adapter's explicit MPI. finite_seconds is local scanning only.
  double preparation_seconds=0,protocol_seconds=0,finite_seconds=0,library_seconds=0;
  std::uint64_t calls=0,batches=0,preparations=0,protocol_collectives=0,finite_collectives=0;
  // Geometry of the most recently prepared batch (counters/times accumulate).
  std::uint64_t first_m=0,first_n=0,first_k=0,last_m=0,last_n=0,last_k=0;
  std::uint64_t grid_rows=0,grid_columns=0,left_tile=0,right_tile=0,output_tile=0;
  char left_operation='N',right_operation='N';
};
namespace detail {
inline thread_local NativeGemmStatistics* native_gemm_statistics_capture=nullptr;
}
// An explicit caller sink always wins. It is neither copied to nor merged
// into an ambient capture, so a GEMM is accounted exactly once. Selecting a
// capture adds no MPI, allocation, clock read or counter update by itself.
inline NativeGemmStatistics* ResolveNativeGemmStatistics(NativeGemmStatistics* explicit_sink) noexcept {
  return explicit_sink?explicit_sink:detail::native_gemm_statistics_capture;
}
// Synchronous calling-thread scope; the borrowed sink must outlive the scope.
// Nested captures replace the current sink, then restore it on destruction.
// Passing nullptr disables ambient capture while preserving explicit sinks.
class ScopedNativeGemmStatisticsCapture final {
 public:
  explicit ScopedNativeGemmStatisticsCapture(NativeGemmStatistics* sink) noexcept
      : previous_(detail::native_gemm_statistics_capture) { detail::native_gemm_statistics_capture=sink; }
  ~ScopedNativeGemmStatisticsCapture() noexcept { detail::native_gemm_statistics_capture=previous_; }
  ScopedNativeGemmStatisticsCapture(const ScopedNativeGemmStatisticsCapture&)=delete;
  ScopedNativeGemmStatisticsCapture& operator=(const ScopedNativeGemmStatisticsCapture&)=delete;
 private:
  NativeGemmStatistics* previous_;
};
struct NativeTensorStatistics {
  double gemm_seconds=0,redistribution_seconds=0;
  std::uint64_t reused_buffers=0, redistribution_passes=0;
  std::uint64_t local_repacked_values=0, remote_sent_values=0, remote_received_values=0;
  std::uint64_t gemm_calls=0;
  // Rank-local execution counts, including empty owner shards. Chain/gate
  // counts are replicated on the chain's owners; values/multiplies are local.
  std::uint64_t diagonal_chains=0,diagonal_gates=0,diagonal_local_values=0;
  std::uint64_t diagonal_complex_multiplies=0,diagonal_threads=0,diagonal_metadata_bytes=0;
  double diagonal_local_seconds=0;
  bool tensor_path_statistics_available=false;
  std::uint64_t merge_direct_outputs=0,retained_gate_outputs=0;
  std::uint64_t input_redistribution_passes=0,output_redistribution_passes=0;
  std::uint64_t input_redistribution_wire_bytes=0,output_redistribution_wire_bytes=0;
  std::uint64_t packed_gate_outputs=0,packed_gate_frames=0,packed_local_values=0,packed_padded_values=0;
  // Subset of packed_gate_outputs that used bounded directed owner exchanges.
  std::uint64_t exchanged_gate_outputs=0;
  // Subset of exchanged_gate_outputs using actual orbit partners.
  std::uint64_t partner_gate_outputs=0;
  std::uint64_t packed_pack_bytes=0,packed_unpack_bytes=0,packed_complex_multiply_adds=0;
  std::uint64_t packed_threads=0,packed_dimension=0;
  double packed_pack_seconds=0,packed_unpack_seconds=0;
  NativeGemmStatistics gemm_details;
  double redistribution_mapping_seconds=0,redistribution_packing_seconds=0,redistribution_communication_seconds=0;
  // Rank-local child timers for instrumented tensor/owner routes. These do
  // not cover the core bridge or MPI internal to ScaLAPACK. Old/uninstrumented
  // producers remain unavailable; a zero is observed only when enabled.
  bool route_detail_available=false;
  // Native owner Route only. MPI call wall includes peer/progress waiting;
  // it is not wire-only time and does not cover library-internal transfers.
  bool owner_exchange_detail_available=false;
  double redistribution_counts_exchange_seconds=0,redistribution_payload_exchange_seconds=0;
  std::uint64_t redistribution_counts_exchange_calls=0,redistribution_payload_exchange_calls=0;
  double redistribution_setup_seconds=0,redistribution_send_pack_seconds=0;
  double redistribution_receive_apply_seconds=0,redistribution_agreement_seconds=0;
  std::uint64_t redistribution_agreement_calls=0;
  std::uint64_t redistribution_frames=0,redistribution_wire_sent_bytes=0,redistribution_wire_received_bytes=0;
  std::uint64_t redistribution_coordinate_decodes=0;
  // Availability distinguishes observed zero traffic from an uninstrumented
  // SVD path. Core traffic is also included in aggregate remote/wire totals.
  std::uint64_t actual_core_m=0,actual_core_n=0,actual_core_ranks=0;
  std::uint64_t actual_core_grid_rows=0,actual_core_grid_columns=0,actual_core_tile=0;
  bool core_statistics_available=false,core_statistics_overflow=false;
  std::uint64_t core_sent_values=0,core_received_values=0,core_wire_bytes=0,core_received_wire_bytes=0;
  std::uint64_t core_route_calls=0,core_route_frames=0,core_route_nanoseconds=0;
  std::uint64_t core_svd_nanoseconds=0,core_qr_lq_nanoseconds=0,core_backtransform_nanoseconds=0;
  bool used_wide_adjoint_qr=false;
  std::uint64_t actual_factor_m=0,actual_factor_n=0;
  std::uint64_t input_adjoint_nanoseconds=0,output_adjoint_nanoseconds=0;
};
}
#endif
