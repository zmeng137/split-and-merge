#ifndef SAM_BENCHMARK_LINGSHENG_BENCHMARK_INPUTS_H_
#define SAM_BENCHMARK_LINGSHENG_BENCHMARK_INPUTS_H_

#include "distributed/distributed_checkpoint_io.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

namespace sam::benchmark {

/// Verified authority shared by the formal ten-gate and norm drivers.
struct LingshengBenchmarkInputs final {
  std::filesystem::path root;
  std::filesystem::path checkpoint;
  std::filesystem::path circuit;
  std::filesystem::path gate_manifest;
  std::filesystem::path norm_reference;
  std::string checkpoint_sha256;
  std::string circuit_sha256;
  std::string gate_manifest_sha256;
  double reference_norm2;
  double tolerance;
  std::string reference_norm2_text;
  std::string tolerance_text;
};

/// Strictly validates the immutable input-manifest and all four leaf files.
///
/// Only rank zero should set `verify_checkpoint_bytes`; streaming SAMDPC2
/// recovery subsequently verifies the canonical checkpoint on every rank.
LingshengBenchmarkInputs VerifyLingshengBenchmarkInputs(
    const std::filesystem::path &input_manifest,
    const std::filesystem::path &checkpoint,
    bool verify_checkpoint_bytes);

/// Read-only bounded adapter for an already-published immutable checkpoint.
class LingshengReadOnlyCheckpointIo final
    : public sam::distributed::DistributedCheckpointIo {
 public:
  explicit LingshengReadOnlyCheckpointIo(std::filesystem::path checkpoint);
  ~LingshengReadOnlyCheckpointIo() override;

  std::uint64_t request_identity() const noexcept override;
  bool SupportsExclusiveTempNoReplaceAndDirectorySync()
      const noexcept override;
  void CreateExclusiveTemporary(std::uint64_t, std::uint64_t) override;
  void OpenTemporaryForPayloadWrites() override;
  void WriteExactAt(std::uint64_t, const std::byte *, std::size_t) override;
  void SyncAndClosePayloadWrites() override;
  void OpenTemporaryForReadback() override;
  void ReadExactAt(std::uint64_t, std::byte *, std::size_t) override;
  std::uint64_t TemporaryLength() override;
  void CloseReadback() override;
  void OpenTemporaryForTrailerWrite() override;
  void SyncAndCloseTrailerWrite() override;
  void PublishNoReplace() override;
  void SyncParentDirectory() override;
  void CleanupTemporaryNoThrow() noexcept override;
  void OpenPublishedForReadback() override;
  void ReadPublishedExactAt(std::uint64_t offset, std::byte *data,
                            std::size_t bytes) override;
  std::uint64_t PublishedLength() override;
  void ClosePublishedReadback() override;

 private:
  [[noreturn]] static void Unsupported();

  std::filesystem::path checkpoint_;
  std::uint64_t request_identity_;
  std::ifstream input_;
  bool open_ = false;
};

}  // namespace sam::benchmark

#endif  // SAM_BENCHMARK_LINGSHENG_BENCHMARK_INPUTS_H_
