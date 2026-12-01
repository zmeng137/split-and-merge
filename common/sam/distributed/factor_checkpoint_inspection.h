#ifndef SAM_DISTRIBUTED_FACTOR_CHECKPOINT_INSPECTION_H_
#define SAM_DISTRIBUTED_FACTOR_CHECKPOINT_INSPECTION_H_
#include "distributed/factor_checkpoint_v1.h"
namespace sam::distributed {
struct FactorCheckpointInspectionLimits final {
  std::size_t maximum_index_bytes=1024*1024,io_tile_bytes=65536;
  std::uint64_t native_offset_max=std::numeric_limits<std::int64_t>::max();
};
struct FactorCheckpointDiagonalLocation final {
  std::uint64_t object_id,fingerprint;
  std::size_t element_count;
  std::uint64_t file_offset;
};
// Read-only verified file metadata. No tensors are materialized and no run,
// normalization, completion or resume authority can be issued from this object.
class InspectedFactorCheckpointV1 final {
 public:
  InspectedFactorCheckpointV1(InspectedFactorCheckpointV1&&)noexcept;
  InspectedFactorCheckpointV1& operator=(InspectedFactorCheckpointV1&&)noexcept;
  ~InspectedFactorCheckpointV1()noexcept;
  InspectedFactorCheckpointV1(const InspectedFactorCheckpointV1&)=delete;
  InspectedFactorCheckpointV1& operator=(const InspectedFactorCheckpointV1&)=delete;
  std::uint64_t source_fingerprint()const;
  std::uint64_t generation()const;
  std::uint64_t representation_revision()const;
  std::uint64_t scientific_configuration_fingerprint()const;
  std::uint64_t transport_fingerprint()const;
  std::uint64_t total_bytes()const;
  std::size_t writer_world_size()const;
  std::size_t metadata_reserved_bytes()const;
  const Sha256Digest& index_digest()const;
  const Sha256Digest& payload_digest()const;
  const FactorStorageIdentity& storage_identity()const;
  const FactorProgress& progress()const;
  const FactorStateLimits& state_limits()const;
  std::size_t tensor_count()const;
  const ImmutableFactorTensor::Input& tensor(std::size_t)const;
  std::uint64_t tensor_fingerprint(std::size_t)const;
  std::uint64_t piece_file_offset(std::size_t tensor,std::size_t piece)const;
  FactorCheckpointDiagonalLocation diagonal(std::size_t)const;
  const std::vector<FactorGateOccurrence>& gate_tape()const;
 private:
  struct Data;std::unique_ptr<Data> data_;
  explicit InspectedFactorCheckpointV1(std::unique_ptr<Data>)noexcept;
  const Data& Read()const;
  friend InspectedFactorCheckpointV1 InspectPublishedFactorCheckpointV1(
      DistributedCheckpointIo&,const FactorCheckpointInspectionLimits&,
      const std::shared_ptr<local::MemoryLedger>&);
};
// Serial positioned reads only, usable by a single bundle/comparator reader.
// Every object checksum and both SHA digests are verified using bounded tiles.
// The I/O handle is closed on return. This is a metadata snapshot, not authority
// for later reads: a consumer must guard the copied file identity or reverify
// the piece/diagonal checksums and bound digests of the bytes it actually uses.
InspectedFactorCheckpointV1 InspectPublishedFactorCheckpointV1(
    DistributedCheckpointIo&,const FactorCheckpointInspectionLimits&,
    const std::shared_ptr<local::MemoryLedger>&);
}
#endif
