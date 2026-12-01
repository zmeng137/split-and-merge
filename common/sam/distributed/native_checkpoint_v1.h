#ifndef SAM_DISTRIBUTED_NATIVE_CHECKPOINT_V1_H_
#define SAM_DISTRIBUTED_NATIVE_CHECKPOINT_V1_H_

#include "distributed/distributed_checkpoint_v2.h"
#include "distributed/distributed_native_storage.h"
#include "contracts/sha256.h"
#include "json.hpp"
#include <filesystem>
#include <thread>

namespace sam::distributed {
// SAMNCP1 stores native local matrices without padding. Integrity is explicitly
// per chunk, with a SHA-256 of the manifest; it is not a whole-payload SHA-256.
struct NativeCheckpointV1Options {
  std::size_t chunk_bytes = 4U << 20U;
  std::size_t maximum_metadata_bytes = 64U << 20U;
  bool strict_readback = false;
};
struct NativeCheckpointV1Manifest {
  CanonicalDistributedCheckpointV2Header header;
  std::vector<DistributedNativeBlockMetadata> blocks;
  std::vector<std::vector<double>> bond_values;
  nlohmann::ordered_json rank_files;
  std::uint64_t storage_fingerprint = 0;
  std::size_t chunk_bytes = 0;
};
class NativeCheckpointV1Receipt {
 public:
  const std::filesystem::path& directory() const noexcept { return directory_; }
  const Sha256Digest& manifest_sha256() const noexcept { return sha_; }
  std::uint64_t generation() const noexcept { return generation_; }
  std::uint64_t payload_bytes() const noexcept { return bytes_; }
 private:
  std::filesystem::path directory_;
  Sha256Digest sha_{};
  std::uint64_t generation_=0, bytes_=0;
  friend class NativeCheckpointV1Write;
};
// Begin captures shared immutable native-buffer ownership and an I/O lease;
// no tensor payload is copied. Local workers do encoding/checksums/POSIX I/O
// only. MPI belongs to Begin/Finish. The input snapshot need not outlive Begin.
class NativeCheckpointV1Write {
 public:
  NativeCheckpointV1Write(NativeCheckpointV1Write&&) noexcept;
  ~NativeCheckpointV1Write();
  NativeCheckpointV1Write(const NativeCheckpointV1Write&)=delete;
  NativeCheckpointV1Write& operator=(const NativeCheckpointV1Write&)=delete;
  static NativeCheckpointV1Write Begin(const CommittedGenerationSnapshot&,
      const DistributedCheckpointV2PublicationInput&, const std::filesystem::path&,
      const NativeCheckpointV1Options&, CollectiveTransport&,
      const std::shared_ptr<local::MemoryLedger>&);
  const CanonicalDistributedCheckpointV2Header& header() const noexcept;
  NativeCheckpointV1Receipt Finish(CollectiveTransport&);
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  explicit NativeCheckpointV1Write(std::unique_ptr<Impl>) noexcept;
};
// Reads only bounded metadata and verifies the completion/manifest binding and
// exact file lengths. Payload chunk digests are checked during actual recovery.
NativeCheckpointV1Manifest InspectNativeCheckpointV1(
    const std::filesystem::path&, std::size_t maximum_metadata_bytes);
NativeCheckpointV1Manifest ParseNativeCheckpointV1Manifest(
    const nlohmann::ordered_json&);
nlohmann::ordered_json NativeCheckpointV1ManifestJson(
    const NativeCheckpointV1Manifest&);
}  // namespace sam::distributed
#endif
