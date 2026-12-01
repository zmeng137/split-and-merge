#include "benchmark/profiled_external_call.h"
#include "platform/mpi_distributed_checkpoint_io.h"

#include "local/local_errors.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <limits>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <utility>

#if defined(__linux__)
#include <sys/syscall.h>
#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE (1U << 0U)
#endif
#endif

namespace sam::platform {
namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

[[noreturn]] void ThrowErrno(const char *site) {
  const int error = errno;
  throw std::runtime_error(std::string(site) + ": " +
                           std::strerror(error));
}

void RequireMpi(int result, const char *site) {
  if (result == MPI_SUCCESS) return;
  char text[MPI_MAX_ERROR_STRING]{};
  int length = 0;
  sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kErrorString,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_Error_string(result, text, &length); });
  throw std::runtime_error(std::string(site) + ": " +
                           std::string(text, static_cast<std::size_t>(length)));
}

void HashByte(std::uint8_t value, std::uint64_t *hash) noexcept {
  *hash ^= value;
  *hash *= kFnvPrime;
}

void HashU64(std::uint64_t value, std::uint64_t *hash) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    HashByte(static_cast<std::uint8_t>((value >> shift) & UINT64_C(0xff)),
             hash);
  }
}

void HashString(std::string_view value, std::uint64_t *hash) noexcept {
  HashU64(value.size(), hash);
  for (const unsigned char byte : value) HashByte(byte, hash);
}

std::uint64_t RequestIdentity(const std::string &path) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString("sam.mpi_distributed_checkpoint_io.v1", &hash);
  HashString(path, &hash);
  return hash == 0 ? 1 : hash;
}

std::string TemporaryPath(const std::string &final_path,
                          std::uint64_t request_identity) {
  std::ostringstream suffix;
  suffix << ".tmp." << std::hex << std::setw(16) << std::setfill('0')
         << request_identity;
  return final_path + suffix.str();
}

std::string ParentPath(const std::filesystem::path &path) {
  const auto parent = path.parent_path();
  return parent.empty() ? std::string(".") : parent.string();
}

bool FitsOffT(std::uint64_t value) noexcept {
  return value <=
         static_cast<std::uint64_t>(std::numeric_limits<off_t>::max());
}

bool FitsMpiOffset(std::uint64_t value) noexcept {
  return value <= static_cast<std::uint64_t>(
                      std::numeric_limits<MPI_Offset>::max());
}

std::uint64_t ByteRangeCount(std::uint64_t total_bytes,
                             std::size_t maximum_mpi_byte_count) {
  if (maximum_mpi_byte_count == 0 ||
      maximum_mpi_byte_count > static_cast<std::size_t>(INT_MAX)) {
    throw sam::local::LocalInputError(
        "MPI checkpoint byte-range limit is invalid");
  }
  const auto maximum = static_cast<std::uint64_t>(maximum_mpi_byte_count);
  return total_bytes / maximum + (total_bytes % maximum == 0 ? 0 : 1);
}

std::pair<std::uint64_t, std::size_t> ByteRangeAt(
    std::uint64_t total_bytes, std::size_t maximum_mpi_byte_count,
    std::uint64_t ordinal) {
  const auto count = ByteRangeCount(total_bytes, maximum_mpi_byte_count);
  if (ordinal >= count) {
    throw sam::local::LocalInputError(
        "MPI checkpoint byte-range ordinal is invalid");
  }
  const auto maximum = static_cast<std::uint64_t>(maximum_mpi_byte_count);
  if (ordinal > std::numeric_limits<std::uint64_t>::max() / maximum) {
    throw sam::local::ResourceLimit(
        "MPI checkpoint byte-range offset overflows");
  }
  const auto offset = ordinal * maximum;
  const auto remaining = total_bytes - offset;
  return {offset,
          static_cast<std::size_t>(std::min(remaining, maximum))};
}

enum class NoReplacePublication {
  kPublished,
  kDestinationExists,
};

bool SupportsHardLinkFallback(int error) noexcept {
  return error == EINVAL || error == ENOSYS || error == EOPNOTSUPP;
}

NoReplacePublication PublishRegularFileNoReplace(
    const std::string &source, const std::string &target) {
#if defined(__linux__)
#if defined(SYS_renameat2)
  if (syscall(SYS_renameat2, AT_FDCWD, source.c_str(), AT_FDCWD,
              target.c_str(), RENAME_NOREPLACE) == 0) {
    return NoReplacePublication::kPublished;
  }
  const int rename_error = errno;
  if (rename_error == EEXIST) {
    return NoReplacePublication::kDestinationExists;
  }
  if (!SupportsHardLinkFallback(rename_error)) {
    errno = rename_error;
    ThrowErrno("renameat2(checkpoint no-replace)");
  }
#endif
  if (link(source.c_str(), target.c_str()) != 0) {
    if (errno == EEXIST) {
      return NoReplacePublication::kDestinationExists;
    }
    ThrowErrno("link(checkpoint no-replace fallback)");
  }
  if (unlink(source.c_str()) != 0) {
    const int unlink_error = errno;
    static_cast<void>(unlink(target.c_str()));
    errno = unlink_error;
    ThrowErrno("unlink(checkpoint no-replace fallback source)");
  }
  return NoReplacePublication::kPublished;
#else
  static_cast<void>(source);
  static_cast<void>(target);
  throw std::runtime_error(
      "formal no-replace checkpoint publication is unsupported");
#endif
}

bool ProbeFormalDurability(const std::string &parent) noexcept {
#if defined(__linux__)
  std::string source;
  std::string target;
  try {
    source = parent + "/.sam-checkpoint-probe-source-XXXXXX";
    target = parent + "/.sam-checkpoint-probe-target-XXXXXX";
    int source_descriptor = mkstemp(source.data());
    int target_descriptor = mkstemp(target.data());
    if (source_descriptor < 0 || target_descriptor < 0) {
      const bool source_created = source_descriptor >= 0;
      const bool target_created = target_descriptor >= 0;
      if (source_created) static_cast<void>(close(source_descriptor));
      if (target_created) static_cast<void>(close(target_descriptor));
      if (source_created) static_cast<void>(unlink(source.c_str()));
      if (target_created) static_cast<void>(unlink(target.c_str()));
      return false;
    }
    const bool source_closed = close(source_descriptor) == 0;
    const bool target_closed = close(target_descriptor) == 0;
    source_descriptor = -1;
    target_descriptor = -1;
    const bool collision_rejected =
        PublishRegularFileNoReplace(source, target) ==
        NoReplacePublication::kDestinationExists;
    const bool target_removed = unlink(target.c_str()) == 0;
    const bool published = collision_rejected && target_removed &&
                           PublishRegularFileNoReplace(source, target) ==
                               NoReplacePublication::kPublished;
    const int directory =
        open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    const bool publication_synced = directory >= 0 && fsync(directory) == 0;
    const bool publication_closed = directory >= 0 && close(directory) == 0;
    static_cast<void>(unlink(source.c_str()));
    const bool published_removed = unlink(target.c_str()) == 0;
    const int cleanup_directory =
        open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    const bool cleanup_synced =
        cleanup_directory >= 0 && fsync(cleanup_directory) == 0;
    const bool cleanup_closed =
        cleanup_directory >= 0 && close(cleanup_directory) == 0;
    return source_closed && target_closed && collision_rejected &&
           target_removed && published && publication_synced &&
           publication_closed && published_removed && cleanup_synced &&
           cleanup_closed;
  } catch (...) {
    if (!source.empty()) static_cast<void>(unlink(source.c_str()));
    if (!target.empty()) static_cast<void>(unlink(target.c_str()));
    return false;
  }
#else
  (void)parent;
  return false;
#endif
}

void CloseNoThrow(int *descriptor) noexcept {
  if (*descriptor < 0) return;
  while (close(*descriptor) != 0 && errno == EINTR) {
  }
  *descriptor = -1;
}

void ReadExactDescriptor(int descriptor, std::uint64_t offset,
                         std::byte *data, std::size_t bytes,
                         std::size_t maximum_chunk) {
  if (!FitsOffT(offset) ||
      bytes > std::numeric_limits<std::uint64_t>::max() - offset) {
    throw sam::local::ResourceLimit("checkpoint read offset overflows");
  }
  std::size_t cursor = 0;
  while (cursor < bytes) {
    const auto count = std::min(maximum_chunk, bytes - cursor);
    const auto position = offset + cursor;
    if (!FitsOffT(position)) {
      throw sam::local::ResourceLimit("checkpoint read offset overflows");
    }
    ssize_t result = 0;
    do {
      result = pread(descriptor, data + cursor, count,
                     static_cast<off_t>(position));
    } while (result < 0 && errno == EINTR);
    if (result < 0) ThrowErrno("pread(checkpoint)");
    if (result == 0) {
      throw std::runtime_error("checkpoint positional read was short");
    }
    cursor += static_cast<std::size_t>(result);
  }
}

void WriteExactDescriptor(int descriptor, std::uint64_t offset,
                          const std::byte *data, std::size_t bytes,
                          std::size_t maximum_chunk) {
  if (!FitsOffT(offset) ||
      bytes > std::numeric_limits<std::uint64_t>::max() - offset) {
    throw sam::local::ResourceLimit("checkpoint write offset overflows");
  }
  std::size_t cursor = 0;
  while (cursor < bytes) {
    const auto count = std::min(maximum_chunk, bytes - cursor);
    const auto position = offset + cursor;
    if (!FitsOffT(position)) {
      throw sam::local::ResourceLimit("checkpoint write offset overflows");
    }
    ssize_t result = 0;
    do {
      result = pwrite(descriptor, data + cursor, count,
                      static_cast<off_t>(position));
    } while (result < 0 && errno == EINTR);
    if (result < 0) ThrowErrno("pwrite(checkpoint)");
    if (result == 0) {
      throw std::runtime_error("checkpoint positional write was short");
    }
    cursor += static_cast<std::size_t>(result);
  }
}

class MpiDistributedCheckpointIo final
    : public sam::distributed::DistributedCheckpointIo {
 public:
  MpiDistributedCheckpointIo(MPI_Comm communicator, std::size_t logical_rank,
                             std::string final_path, std::string parent_path,
                             std::size_t maximum_mpi_byte_count,
                             bool formal_capability,
                             CheckpointPayloadBackend payload_backend)
      : communicator_(communicator),
        logical_rank_(logical_rank),
        final_path_(std::move(final_path)),
        parent_path_(std::move(parent_path)),
        request_identity_(RequestIdentity(final_path_)),
        temporary_path_(TemporaryPath(final_path_, request_identity_)),
        maximum_mpi_byte_count_(maximum_mpi_byte_count),
        formal_capability_(formal_capability),
        payload_backend_(payload_backend) {}

  MpiDistributedCheckpointIo(const MpiDistributedCheckpointIo &) = delete;
  MpiDistributedCheckpointIo &operator=(
      const MpiDistributedCheckpointIo &) = delete;

  ~MpiDistributedCheckpointIo() override {
    CloseTemporaryHandlesNoThrow();
    CloseNoThrow(&published_descriptor_);
    RemoveOwnedTemporaryNoThrow();
    if (communicator_ != MPI_COMM_NULL) {
      int finalized = 0;
      sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kFinalized,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_Finalized(&finalized); });
      if (!finalized) {
        const int result = sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommFree,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_Comm_free(&communicator_); });
        if (result != MPI_SUCCESS) {
          sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAbort,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_Abort(MPI_COMM_WORLD, 87); });
        }
      }
    }
  }

  std::uint64_t request_identity() const noexcept override {
    return request_identity_;
  }

  bool SupportsExclusiveTempNoReplaceAndDirectorySync()
      const noexcept override {
    return formal_capability_;
  }

  void CreateExclusiveTemporary(std::uint64_t request_id,
                                std::uint64_t final_bytes) override {
    if (!formal_capability_ || logical_rank_ != 0 ||
        phase_ != Phase::kInitial || request_id != request_identity_ ||
        !FitsOffT(final_bytes)) {
      throw sam::local::LocalInputError(
          "MPI checkpoint temporary creation arguments are invalid");
    }
    const int descriptor = open(temporary_path_.c_str(),
                                O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
    if (descriptor < 0) ThrowErrno("open(exclusive checkpoint temporary)");
    temporary_owned_ = true;
    if (ftruncate(descriptor, static_cast<off_t>(final_bytes)) != 0) {
      const int error = errno;
      close(descriptor);
      if (unlink(temporary_path_.c_str()) == 0) temporary_owned_ = false;
      errno = error;
      ThrowErrno("ftruncate(checkpoint temporary)");
    }
    if (close(descriptor) != 0) ThrowErrno("close(checkpoint temporary)");
    phase_ = Phase::kCreated;
  }

  void OpenTemporaryForPayloadWrites() override {
    if ((logical_rank_ == 0 && phase_ != Phase::kCreated) ||
        (logical_rank_ != 0 && phase_ != Phase::kInitial) ||
        payload_file_ != MPI_FILE_NULL || payload_descriptor_ >= 0) {
      throw sam::local::LocalInputError(
          "MPI checkpoint payload open phase is invalid");
    }
    if (payload_backend_ == CheckpointPayloadBackend::kPosix) {
      payload_descriptor_ =
          open(temporary_path_.c_str(), O_WRONLY | O_CLOEXEC);
      if (payload_descriptor_ < 0) ThrowErrno("open(checkpoint payload)");
      phase_ = Phase::kPayload;
      return;
    }
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kFileOpen,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_File_open(communicator_, temporary_path_.data(),
                             MPI_MODE_WRONLY, MPI_INFO_NULL, &payload_file_); }),
               "MPI_File_open(checkpoint payload)");
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kFileSetErrhandler,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_File_set_errhandler(payload_file_, MPI_ERRORS_RETURN); }),
               "MPI_File_set_errhandler(checkpoint payload)");
    phase_ = Phase::kPayload;
  }

  void WriteExactAt(std::uint64_t offset, const std::byte *data,
                    std::size_t bytes) override {
    if ((phase_ != Phase::kPayload && phase_ != Phase::kTrailer) ||
        (bytes != 0 && data == nullptr)) {
      throw sam::local::LocalInputError(
          "MPI checkpoint positional write phase is invalid");
    }
    if (phase_ == Phase::kTrailer) {
      WriteExactDescriptor(temporary_descriptor_, offset, data, bytes,
                           maximum_mpi_byte_count_);
      return;
    }
    if (payload_backend_ == CheckpointPayloadBackend::kPosix) {
      if (payload_descriptor_ < 0) {
        throw sam::local::LocalInputError(
            "POSIX checkpoint payload descriptor is closed");
      }
      WriteExactDescriptor(payload_descriptor_, offset, data, bytes,
                           maximum_mpi_byte_count_);
      return;
    }
    if (payload_file_ == MPI_FILE_NULL || !FitsMpiOffset(offset) ||
        bytes > std::numeric_limits<std::uint64_t>::max() - offset) {
      throw sam::local::ResourceLimit("MPI checkpoint write offset overflows");
    }
    const auto range_count =
        ByteRangeCount(static_cast<std::uint64_t>(bytes),
                       maximum_mpi_byte_count_);
    for (std::uint64_t ordinal = 0; ordinal < range_count; ++ordinal) {
      const auto range = ByteRangeAt(static_cast<std::uint64_t>(bytes),
                                     maximum_mpi_byte_count_, ordinal);
      const auto position = offset + range.first;
      if (!FitsMpiOffset(position)) {
        throw sam::local::ResourceLimit(
            "MPI checkpoint write offset overflows");
      }
      MPI_Status status{};
      RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kFileWriteAt,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_File_write_at(payload_file_,
                                   static_cast<MPI_Offset>(position),
                                   const_cast<std::byte *>(data + range.first),
                                   static_cast<int>(range.second), MPI_BYTE,
                                   &status); }),
                 "MPI_File_write_at(checkpoint payload)");
      int actual = 0;
      RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kGetCount,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_Get_count(&status, MPI_BYTE, &actual); }),
                 "MPI_Get_count(checkpoint payload write)");
      if (actual != static_cast<int>(range.second)) {
        throw std::runtime_error("MPI checkpoint positional write was short");
      }
    }
  }

  void SyncAndClosePayloadWrites() override {
    if (phase_ != Phase::kPayload ||
        (payload_backend_ == CheckpointPayloadBackend::kMpiIo
             ? payload_file_ == MPI_FILE_NULL
             : payload_descriptor_ < 0)) {
      throw sam::local::LocalInputError(
          "MPI checkpoint payload sync phase is invalid");
    }
    if (payload_backend_ == CheckpointPayloadBackend::kPosix) {
      const int sync_result = fsync(payload_descriptor_);
      const int sync_error = errno;
      // Close even after fsync failure; on Linux close errors consume the fd.
      const int close_result = close(payload_descriptor_);
      const int close_error = errno;
      payload_descriptor_ = -1;
      if (sync_result != 0) {
        errno = sync_error;
        ThrowErrno("fsync(checkpoint payload)");
      }
      if (close_result != 0) {
        errno = close_error;
        ThrowErrno("close(checkpoint payload)");
      }
      phase_ = Phase::kClosed;
      return;
    }
    const int sync_result = sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kFileSync,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_File_sync(payload_file_); });
    const int close_result = sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kFileClose,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_File_close(&payload_file_); });
    payload_file_ = MPI_FILE_NULL;
    phase_ = Phase::kClosed;
    RequireMpi(sync_result, "MPI_File_sync(checkpoint payload)");
    RequireMpi(close_result, "MPI_File_close(checkpoint payload)");
  }

  void OpenTemporaryForReadback() override {
    if (phase_ != Phase::kClosed || temporary_descriptor_ >= 0) {
      throw sam::local::LocalInputError(
          "MPI checkpoint readback open phase is invalid");
    }
    temporary_descriptor_ =
        open(temporary_path_.c_str(), O_RDONLY | O_CLOEXEC);
    if (temporary_descriptor_ < 0) ThrowErrno("open(checkpoint readback)");
    phase_ = Phase::kRead;
  }

  void ReadExactAt(std::uint64_t offset, std::byte *data,
                   std::size_t bytes) override {
    if (phase_ != Phase::kRead || temporary_descriptor_ < 0 ||
        (bytes != 0 && data == nullptr)) {
      throw sam::local::LocalInputError(
          "MPI checkpoint readback phase is invalid");
    }
    ReadExactDescriptor(temporary_descriptor_, offset, data, bytes,
                        maximum_mpi_byte_count_);
  }

  std::uint64_t TemporaryLength() override {
    if (phase_ != Phase::kRead || temporary_descriptor_ < 0) {
      throw sam::local::LocalInputError(
          "MPI checkpoint length phase is invalid");
    }
    struct stat metadata {};
    if (fstat(temporary_descriptor_, &metadata) != 0) {
      ThrowErrno("fstat(checkpoint temporary)");
    }
    if (metadata.st_size < 0) {
      throw std::runtime_error("MPI checkpoint temporary length is negative");
    }
    return static_cast<std::uint64_t>(metadata.st_size);
  }

  void CloseReadback() override {
    if (phase_ != Phase::kRead || temporary_descriptor_ < 0) {
      throw sam::local::LocalInputError(
          "MPI checkpoint readback close phase is invalid");
    }
    if (close(temporary_descriptor_) != 0) {
      temporary_descriptor_ = -1;
      ThrowErrno("close(checkpoint readback)");
    }
    temporary_descriptor_ = -1;
    phase_ = Phase::kClosed;
  }

  void OpenTemporaryForTrailerWrite() override {
    if (logical_rank_ != 0 || phase_ != Phase::kClosed ||
        temporary_descriptor_ >= 0) {
      throw sam::local::LocalInputError(
          "MPI checkpoint trailer open phase is invalid");
    }
    temporary_descriptor_ =
        open(temporary_path_.c_str(), O_WRONLY | O_CLOEXEC);
    if (temporary_descriptor_ < 0) ThrowErrno("open(checkpoint trailer)");
    phase_ = Phase::kTrailer;
  }

  void SyncAndCloseTrailerWrite() override {
    if (phase_ != Phase::kTrailer || temporary_descriptor_ < 0) {
      throw sam::local::LocalInputError(
          "MPI checkpoint trailer sync phase is invalid");
    }
    if (fsync(temporary_descriptor_) != 0) {
      ThrowErrno("fsync(checkpoint trailer)");
    }
    if (close(temporary_descriptor_) != 0) {
      temporary_descriptor_ = -1;
      ThrowErrno("close(checkpoint trailer)");
    }
    temporary_descriptor_ = -1;
    phase_ = Phase::kClosed;
  }

  void PublishNoReplace() override {
    if (!formal_capability_ || logical_rank_ != 0 ||
        phase_ != Phase::kClosed) {
      throw sam::local::LocalInputError(
          "MPI checkpoint publish phase is invalid");
    }
#if defined(__linux__)
    if (PublishRegularFileNoReplace(temporary_path_, final_path_) ==
        NoReplacePublication::kDestinationExists) {
      errno = EEXIST;
      ThrowErrno("publish(checkpoint no-replace)");
    }
    temporary_owned_ = false;
    phase_ = Phase::kPublished;
    struct stat published{};
    if (lstat(final_path_.c_str(), &published) != 0 || !S_ISREG(published.st_mode)) {
      throw std::runtime_error("cannot identify owned published checkpoint");
    }
    published_device_ = published.st_dev;
    published_inode_ = published.st_ino;
    published_owned_ = true;
#else
    throw std::runtime_error(
        "formal no-replace checkpoint publication is unsupported");
#endif
  }

  void SyncParentDirectory() override {
    if (logical_rank_ != 0 || phase_ != Phase::kPublished) {
      throw sam::local::LocalInputError(
          "MPI checkpoint directory sync phase is invalid");
    }
    const int directory =
        open(parent_path_.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (directory < 0) ThrowErrno("open(checkpoint parent directory)");
    if (fsync(directory) != 0) {
      const int error = errno;
      close(directory);
      errno = error;
      ThrowErrno("fsync(checkpoint parent directory)");
    }
    if (close(directory) != 0) {
      ThrowErrno("close(checkpoint parent directory)");
    }
  }

  bool SupportsPublishedRetirement() const noexcept override {
    return formal_capability_;
  }

  bool RetirePublished() noexcept override {
    // The publication instance owns only its successful no-replace output.
    if (logical_rank_ != 0 || phase_ != Phase::kPublished ||
        !published_owned_ || published_descriptor_ >= 0) return false;
    struct stat current{};
    if (lstat(final_path_.c_str(), &current) != 0 || !S_ISREG(current.st_mode) ||
        current.st_dev != published_device_ || current.st_ino != published_inode_) {
      return false;
    }
    if (unlink(final_path_.c_str()) != 0) return false;
    published_owned_ = false;
    try {
      SyncParentDirectory();
      return true;
    } catch (...) { return false; }
  }

  void CleanupTemporaryNoThrow() noexcept override {
    CloseTemporaryHandlesNoThrow();
    RemoveOwnedTemporaryNoThrow();
    if (phase_ != Phase::kPublished) phase_ = Phase::kInitial;
  }

  void OpenPublishedForReadback() override {
    if (published_descriptor_ >= 0) {
      throw sam::local::LocalInputError(
          "MPI checkpoint published readback is already open");
    }
    published_descriptor_ = open(final_path_.c_str(), O_RDONLY | O_CLOEXEC);
    if (published_descriptor_ < 0) ThrowErrno("open(published checkpoint)");
    if (fstat(published_descriptor_, &published_open_metadata_) != 0) {
      const auto saved_errno=errno;
      close(published_descriptor_);published_descriptor_=-1;errno=saved_errno;
      ThrowErrno("fstat(published checkpoint at open)");
    }
  }

  void ReadPublishedExactAt(std::uint64_t offset, std::byte *data,
                            std::size_t bytes) override {
    if (published_descriptor_ < 0 || (bytes != 0 && data == nullptr)) {
      throw sam::local::LocalInputError(
          "MPI checkpoint published read phase is invalid");
    }
    ReadExactDescriptor(published_descriptor_, offset, data, bytes,
                        maximum_mpi_byte_count_);
  }

  std::uint64_t PublishedLength() override {
    if (published_descriptor_ < 0) {
      throw sam::local::LocalInputError(
          "MPI checkpoint published length phase is invalid");
    }
    struct stat metadata {};
    if (fstat(published_descriptor_, &metadata) != 0) {
      ThrowErrno("fstat(published checkpoint)");
    }
    if (metadata.st_size < 0) {
      throw std::runtime_error("published checkpoint length is negative");
    }
    return static_cast<std::uint64_t>(metadata.st_size);
  }

  void ClosePublishedReadback() override {
    if (published_descriptor_ < 0) {
      throw sam::local::LocalInputError(
          "MPI checkpoint published close phase is invalid");
    }
    struct stat current {};
    const bool unchanged=fstat(published_descriptor_, &current)==0 &&
        current.st_dev==published_open_metadata_.st_dev &&
        current.st_ino==published_open_metadata_.st_ino &&
        current.st_size==published_open_metadata_.st_size &&
        current.st_mtim.tv_sec==published_open_metadata_.st_mtim.tv_sec &&
        current.st_mtim.tv_nsec==published_open_metadata_.st_mtim.tv_nsec &&
        current.st_ctim.tv_sec==published_open_metadata_.st_ctim.tv_sec &&
        current.st_ctim.tv_nsec==published_open_metadata_.st_ctim.tv_nsec;
    if (close(published_descriptor_) != 0) {
      published_descriptor_ = -1;
      ThrowErrno("close(published checkpoint)");
    }
    published_descriptor_ = -1;
    if (!unchanged) throw sam::local::LocalInputError(
        "published checkpoint changed during readback");
  }

 private:
  enum class Phase {
    kInitial,
    kCreated,
    kPayload,
    kClosed,
    kRead,
    kTrailer,
    kPublished,
  };

  void CloseTemporaryHandlesNoThrow() noexcept {
    CloseNoThrow(&temporary_descriptor_);
    // Do not retry close on Linux: even EINTR consumes the descriptor.
    if (payload_descriptor_ >= 0) {
      static_cast<void>(close(payload_descriptor_));
      payload_descriptor_ = -1;
    }
    if (payload_file_ != MPI_FILE_NULL) {
      static_cast<void>(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kFileClose,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_File_close(&payload_file_); }));
      payload_file_ = MPI_FILE_NULL;
    }
  }

  void RemoveOwnedTemporaryNoThrow() noexcept {
    if (!temporary_owned_ || logical_rank_ != 0) return;
    if (unlink(temporary_path_.c_str()) == 0 || errno == ENOENT) {
      temporary_owned_ = false;
    }
  }

  MPI_Comm communicator_ = MPI_COMM_NULL;
  MPI_File payload_file_ = MPI_FILE_NULL;
  std::size_t logical_rank_;
  std::string final_path_;
  std::string parent_path_;
  std::uint64_t request_identity_;
  std::string temporary_path_;
  std::size_t maximum_mpi_byte_count_;
  bool formal_capability_;
  CheckpointPayloadBackend payload_backend_;
  bool temporary_owned_ = false;
  bool published_owned_ = false;
  dev_t published_device_ = 0;
  ino_t published_inode_ = 0;
  Phase phase_ = Phase::kInitial;
  int temporary_descriptor_ = -1;
  int payload_descriptor_ = -1;
  int published_descriptor_ = -1;
  struct stat published_open_metadata_ {};
};

bool PlacementLocallyValid(
    const sam::distributed::ProcessGroupPlacement &placement,
    int world_size, std::size_t maximum_mpi_byte_count) noexcept {
  if (placement.ranks().empty() || maximum_mpi_byte_count == 0 ||
      maximum_mpi_byte_count > static_cast<std::size_t>(INT_MAX)) {
    return false;
  }
  std::vector<std::size_t> ranks;
  try {
    ranks.reserve(placement.ranks().size());
    for (const auto &rank : placement.ranks()) {
      if (rank.world_rank() >= static_cast<std::size_t>(world_size)) {
        return false;
      }
      ranks.push_back(rank.world_rank());
    }
  } catch (...) {
    return false;
  }
  std::sort(ranks.begin(), ranks.end());
  return std::adjacent_find(ranks.begin(), ranks.end()) == ranks.end();
}

}  // namespace

#if defined(SAM_STAGE3C_MPI_CHECKPOINT_TEST_HOOKS) && \
    SAM_STAGE3C_MPI_CHECKPOINT_TEST_HOOKS == 1
std::uint64_t detail::MpiCheckpointByteRangeCount(
    std::uint64_t total_bytes, std::size_t maximum_mpi_byte_count) {
  return ByteRangeCount(total_bytes, maximum_mpi_byte_count);
}

detail::MpiCheckpointByteRange detail::BuildMpiCheckpointByteRange(
    std::uint64_t total_bytes, std::size_t maximum_mpi_byte_count,
    std::uint64_t ordinal) {
  const auto range =
      ByteRangeAt(total_bytes, maximum_mpi_byte_count, ordinal);
  return {range.first, range.second};
}

#endif

bool detail::MpiCheckpointParentSupportsFormalDurability(
    const std::filesystem::path &parent) noexcept {
  try {
    return ProbeFormalDurability(parent.string());
  } catch (...) {
    return false;
  }
}

std::unique_ptr<sam::distributed::DistributedCheckpointIo>
BuildMpiDistributedCheckpointIo(
    MPI_Comm world,
    const sam::distributed::ProcessGroupPlacement &placement,
    std::filesystem::path final_path,
    std::size_t maximum_mpi_byte_count,
    sam::benchmark::PerformanceProfileRecorder * /*performance_profile*/,
    CheckpointPayloadBackend payload_backend) {
  // MPI timing uses the active job profile scope.
  int world_rank = 0;
  int world_size = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommRank,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_Comm_rank(world, &world_rank); }),
             "MPI_Comm_rank(checkpoint world)");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSize,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_Comm_size(world, &world_size); }),
             "MPI_Comm_size(checkpoint world)");

  std::string final_text;
  std::string parent_text;
  bool path_valid = false;
  try {
    const auto normalized = final_path.lexically_normal();
    final_text = normalized.string();
    parent_text = ParentPath(normalized);
    path_valid = !final_text.empty() && normalized.filename() != "." &&
                 normalized.filename() != "..";
  } catch (...) {
    path_valid = false;
  }
  const bool local_valid =
      path_valid &&
      (payload_backend == CheckpointPayloadBackend::kMpiIo ||
       payload_backend == CheckpointPayloadBackend::kPosix) &&
      PlacementLocallyValid(placement, world_size, maximum_mpi_byte_count);
  const std::array<std::uint64_t, 6> local_summary{
      local_valid ? 1U : 0U, placement.fingerprint(),
      RequestIdentity(final_text), placement.ranks().size(),
      maximum_mpi_byte_count, static_cast<std::uint64_t>(payload_backend)};
  std::array<std::uint64_t, 6> minimum{};
  std::array<std::uint64_t, 6> maximum{};
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_Allreduce(local_summary.data(), minimum.data(),
                           static_cast<int>(local_summary.size()),
                           MPI_UINT64_T, MPI_MIN, world); }),
             "MPI_Allreduce(checkpoint factory minimum)");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_Allreduce(local_summary.data(), maximum.data(),
                           static_cast<int>(local_summary.size()),
                           MPI_UINT64_T, MPI_MAX, world); }),
             "MPI_Allreduce(checkpoint factory maximum)");
  if (minimum != maximum || minimum[0] != 1) {
    throw sam::local::LocalInputError(
        "MPI checkpoint factory arguments disagree across world ranks");
  }

  std::size_t logical_rank = placement.ranks().size();
  for (std::size_t index = 0; index < placement.ranks().size(); ++index) {
    if (placement.ranks()[index].world_rank() ==
        static_cast<std::size_t>(world_rank)) {
      logical_rank = index;
      break;
    }
  }
  const int color =
      logical_rank == placement.ranks().size() ? MPI_UNDEFINED : 1;
  MPI_Comm communicator = MPI_COMM_NULL;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSplit,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_Comm_split(world, color,
                            color == MPI_UNDEFINED
                                ? 0
                                : static_cast<int>(logical_rank),
                            &communicator); }),
             "MPI_Comm_split(checkpoint process group)");
  if (color == MPI_UNDEFINED) return nullptr;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSetErrhandler,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_Comm_set_errhandler(communicator, MPI_ERRORS_RETURN); }),
             "MPI_Comm_set_errhandler(checkpoint process group)");

  int actual_rank = 0;
  int actual_size = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommRank,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_Comm_rank(communicator, &actual_rank); }),
             "MPI_Comm_rank(checkpoint process group)");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSize,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_Comm_size(communicator, &actual_size); }),
             "MPI_Comm_size(checkpoint process group)");
  const int mapping_ok =
      actual_rank == static_cast<int>(logical_rank) &&
              actual_size == static_cast<int>(placement.ranks().size())
          ? 1
          : 0;
  int all_mapping_ok = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_Allreduce(&mapping_ok, &all_mapping_ok, 1, MPI_INT, MPI_MIN,
                           communicator); }),
             "MPI_Allreduce(checkpoint process-group mapping)");
  if (all_mapping_ok != 1) {
    sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommFree,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_Comm_free(&communicator); });
    throw sam::local::LocalInputError(
        "MPI checkpoint process-group mapping is invalid");
  }

  int capability = 0;
  if (logical_rank == 0) {
    capability = ProbeFormalDurability(parent_text) ? 1 : 0;
  }
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBcast,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_Bcast(&capability, 1, MPI_INT, 0, communicator); }),
             "MPI_Bcast(checkpoint durability capability)");

  auto *raw = new (std::nothrow) MpiDistributedCheckpointIo(
      communicator, logical_rank, final_text, parent_text,
      maximum_mpi_byte_count, capability == 1, payload_backend);
  const int allocation_ok = raw == nullptr ? 0 : 1;
  int all_allocation_ok = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_Allreduce(&allocation_ok, &all_allocation_ok, 1, MPI_INT,
                           MPI_MIN, communicator); }),
             "MPI_Allreduce(checkpoint adapter allocation)");
  if (all_allocation_ok != 1) {
    delete raw;
    if (raw == nullptr) sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommFree,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCheckpointIo,
        [&]() noexcept { return MPI_Comm_free(&communicator); });
    throw sam::local::ResourceLimit(
        "MPI checkpoint adapter allocation failed");
  }
  return std::unique_ptr<sam::distributed::DistributedCheckpointIo>(raw);
}

}  // namespace sam::platform
