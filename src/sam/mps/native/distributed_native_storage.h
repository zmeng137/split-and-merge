#ifndef SAM_DISTRIBUTED_DISTRIBUTED_NATIVE_STORAGE_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_NATIVE_STORAGE_H_

#include "linalg/memory_budget.h"
#include "linalg/dense_matrix.h"
#include <stdexcept>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sam::platform { class MpiNativeResidentFlow; }
namespace sam::distributed {

/// Authority issued only by the successful native final preparation boundary.
class NativeRightCanonicalEvidence final {
 public:
  std::uint64_t generation() const noexcept { return generation_; }
  std::uint64_t storage_fingerprint() const noexcept { return storage_; }
  std::uint64_t normalization_fingerprint() const noexcept { return normalization_; }
 private:
  NativeRightCanonicalEvidence(std::uint64_t g,std::uint64_t s,std::uint64_t n)
      :generation_(g),storage_(s),normalization_(n) {}
  friend class sam::platform::MpiNativeResidentFlow;
  std::uint64_t generation_,storage_,normalization_;
};
struct DistributedNativeCanonicalValue {
  std::size_t canonical_index;
  sam::Complex value;
};

enum class DistributedMpsStorageKind { kCanonicalShards, kNativeBlocks };

/// Rank-common description of authoritative column-major block storage.
/// Owner digests are execution receipts, never canonical payload checksums.
struct DistributedNativeBlockMetadata {
  std::size_t block_id;
  std::array<std::size_t, 3> canonical_shape;
  std::vector<std::size_t> tensor_extents, row_axes, column_axes;
  std::array<std::size_t, 2> process_grid;
  std::size_t tile;
  std::vector<std::size_t> world_rank_by_grid_slot;
  std::vector<std::uint64_t> owner_payload_digests;
  std::uint64_t layout_fingerprint, runtime_fingerprint;
};

/// Immutable ownership boundary. Concrete storage retains native matrices,
/// their resident leases, and the collective sessions needed to consume them.
class DistributedNativeMpsStorage {
 public:
  virtual ~DistributedNativeMpsStorage() = default;
  virtual const std::vector<DistributedNativeBlockMetadata>& blocks() const noexcept = 0;
  virtual std::uint64_t fingerprint() const noexcept = 0;
  virtual std::size_t local_resident_bytes() const noexcept = 0;
  virtual const std::shared_ptr<sam::local::MemoryLedger>& ledger() const noexcept = 0;
  virtual const NativeRightCanonicalEvidence* right_canonical_evidence() const noexcept { return nullptr; }
  // All reads are local, immutable and do not call MPI. Ordinals index blocks().
  virtual bool ReadLocalCanonicalValue(std::size_t, std::size_t, sam::Complex*) const {
    throw std::logic_error("native storage does not expose canonical reads");
  }
  virtual std::size_t local_value_count(std::size_t) const {
    throw std::logic_error("native storage does not expose canonical reads");
  }
  virtual void ReadLocalCanonicalValues(std::size_t, std::size_t, std::size_t,
      DistributedNativeCanonicalValue*) const {
    throw std::logic_error("native storage does not expose canonical reads");
  }
};

}  // namespace sam::distributed
#endif
