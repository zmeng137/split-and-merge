#ifndef SAM_DISTRIBUTED_DISTRIBUTED_CHECKPOINT_IO_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_CHECKPOINT_IO_H_

#include <cstddef>
#include <cstdint>

namespace sam::distributed {

/// Phase-checked positional I/O required for crash-safe checkpoint publication.
class DistributedCheckpointIo {
 public:
  virtual ~DistributedCheckpointIo() = default;

  /// Stable logical target request; paths themselves are never canonical data.
  virtual std::uint64_t request_identity() const noexcept = 0;
  virtual bool SupportsExclusiveTempNoReplaceAndDirectorySync()
      const noexcept = 0;
  virtual void CreateExclusiveTemporary(std::uint64_t request_id,
                                        std::uint64_t final_bytes) = 0;
  virtual void OpenTemporaryForPayloadWrites() = 0;
  virtual void WriteExactAt(std::uint64_t offset, const std::byte *data,
                            std::size_t bytes) = 0;
  virtual void SyncAndClosePayloadWrites() = 0;
  virtual void OpenTemporaryForReadback() = 0;
  virtual void ReadExactAt(std::uint64_t offset, std::byte *data,
                           std::size_t bytes) = 0;
  virtual std::uint64_t TemporaryLength() = 0;
  virtual void CloseReadback() = 0;
  virtual void OpenTemporaryForTrailerWrite() = 0;
  virtual void SyncAndCloseTrailerWrite() = 0;
  virtual void PublishNoReplace() = 0;
  virtual void SyncParentDirectory() = 0;
  virtual void CleanupTemporaryNoThrow() noexcept = 0;

  /// Optional retirement of a checkpoint published by this exact I/O instance.
  /// Called only on the publication rank, after a durable successor exists.
  /// Never removes restart inputs; no MPI calls are allowed in these methods.
  virtual bool SupportsPublishedRetirement() const noexcept { return false; }
  virtual bool RetirePublished() noexcept { return false; }

  /// Opens an already published checkpoint for restart-only reads.
  virtual void OpenPublishedForReadback() = 0;
  virtual void ReadPublishedExactAt(std::uint64_t offset, std::byte *data,
                                    std::size_t bytes) = 0;
  virtual std::uint64_t PublishedLength() = 0;
  virtual void ClosePublishedReadback() = 0;
};

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_CHECKPOINT_IO_H_
