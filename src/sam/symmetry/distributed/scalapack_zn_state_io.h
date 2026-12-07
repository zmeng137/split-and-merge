#ifndef SAM_PLATFORM_SCALAPACK_ZN_STATE_IO_H_
#define SAM_PLATFORM_SCALAPACK_ZN_STATE_IO_H_

#include "mps/swap/swap_program.h"
#include "symmetry/distributed/scalapack_zn_moments.h"
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sam::platform {
struct NativeZnSwapState;
struct NativeZnTensor;

struct NativeZnStateExportContext {
  // SHA-256 values identify the actual caller artifacts, including any dirty
  // source bundle. program_sha256 hashes the exact saved authenticated program
  // file. Writer records its supplied hash and the original plan fingerprint.
  std::string source_commit, source_sha256, executable_sha256;
  std::string input_sha256, program_sha256;
  bool final_moments_available=false;
  NativeZnMoments final_moments{};
  bool reflection_partners=false;
  double partner_rtol=1e-10, partner_atol=1e-14;
  torus::Json execution_metadata=torus::Json::object();
};

struct NativeZnStateExportOptions {
  std::size_t io_buffer_bytes=1U<<20;
  // Separate finite ledger reservation for writer metadata and JSON strings.
  // Payload streaming buffer is charged in addition to this envelope.
  std::size_t metadata_budget_bytes=16U<<20;
  bool async_io=true; // per-step writer only
  std::size_t keep_last=1; // per-step writer only
};

struct NativeZnCheckpointTiming {
  bool async_io=false;
  double before_measurement_seconds=0,measurement_seconds=0,local_shard_seconds=0;
  double measurement_io_overlap_seconds=0,wait_seconds=0,publication_seconds=0;
  std::uint64_t local_payload_bytes=0;
  bool streamed_final_rx=false;
  double final_rx_seconds=0,final_rx_io_overlap_seconds=0;
  double first_site_ready_seconds=0,final_site_ready_seconds=0;
  double retirement_seconds=0;
  std::size_t retired_generations=0,retirement_failures=0,keep_last=1;
};

struct NativeZnCheckpointGeneration {
  std::string name,manifest_sha256;
  std::size_t shard_count=0;
};

struct NativeZnStateExportReceipt {
  std::filesystem::path manifest_path;
  std::string manifest_sha256;
  std::uint64_t payload_bytes=0;
  std::size_t shard_count=0;
  std::optional<NativeZnCheckpointTiming> checkpoint_timing;
  // Read only from an authenticated v2 manifest. Paths in this inventory
  // are individual generation names, relative to the exact owning root.
  std::filesystem::path retention_root;
  std::string retention_generation;
  std::vector<NativeZnCheckpointGeneration> owned_predecessors;
};

// Decode optional v2 retention metadata after authenticating the manifest.
// Copying a generation to another location never transfers its predecessors.
void ReadZnCheckpointRetention(const torus::Json&,NativeZnStateExportReceipt&);

// Collective on the exact native session. Writes actual resident tensors,
// without mutation, normalization, Lambda insertion or gathering tensor data.
// output_directory MUST NOT EXIST and its parent must already exist. Each rank
// writes only its logical block-cyclic entries (no leading-dimension padding),
// then rank zero publishes a complete versioned master manifest last, with
// no-replace publication. Failed/incomplete directories are retained as evidence.
// All local validation/IO failures propagate collectively before further work.
// Only small rank receipt metadata is gathered. Source and input digests are
// caller-provided provenance, not implicitly verified file paths.
NativeZnStateExportReceipt WriteScalapackZnFinalState(
    const ScalapackNativeGemm&, const NativeZnSwapState&,
    const distributed::SwapProgram&, const std::filesystem::path& output_directory,
    const NativeZnStateExportContext&, NativeZnStateExportOptions={});
// Coordinates one generation on the main MPI thread. Its local worker owns
// only immutable view metadata, shared buffer lifetimes and a finite I/O lease.
// Finish joins and publishes before the next mutation. A final RX whose
// layout is invariant can submit finished sites in the final MPS order.
class NativeZnStateCheckpoint {
 public:
  NativeZnStateCheckpoint(std::filesystem::path root,const NativeZnStateExportContext&,
                          NativeZnStateExportOptions,std::filesystem::path resumed_generation={},
                          const NativeZnStateExportReceipt* authenticated_resume=nullptr);
  ~NativeZnStateCheckpoint();
  NativeZnStateCheckpoint(const NativeZnStateCheckpoint&)=delete;
  NativeZnStateCheckpoint& operator=(const NativeZnStateCheckpoint&)=delete;

  void Begin(const ScalapackNativeGemm&,const distributed::SwapProgram&,std::size_t measurement_operation,
             std::size_t center,long double retained_weight,
             const std::function<const NativeZnTensor&(std::size_t)>& tensor_at,bool stream_final_rx=false);
  bool can_stream_final_rx()const noexcept{return options_.async_io;}
  // Local producer. Reports errors in ValidateFinalRx at the existing
  // operation agreement, so ranks never diverge during subsequent RX gates.
  void SubmitFinalRxSite(const ScalapackNativeGemm&,std::size_t site,const NativeZnTensor&)noexcept;
  void ValidateFinalRx();
  void StartMeasurement()noexcept;
  void CancelPending()noexcept;
  void Finish(const ScalapackNativeGemm&,const std::optional<NativeZnMoments>&);
  const NativeZnStateExportReceipt& last_receipt()const noexcept{return last_receipt_;}

 private:
  struct Pending;
  std::filesystem::path root_,resumed_generation_;
  const NativeZnStateExportContext& context_;
  NativeZnStateExportOptions options_;
  NativeZnStateExportReceipt last_receipt_;
  std::vector<NativeZnCheckpointGeneration> owned_;
  std::unique_ptr<Pending> pending_;
};
}  // namespace sam::platform
#endif
