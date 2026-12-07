#ifndef SAM_DISTRIBUTED_PERSISTENT_MPS_IDENTITY_H_
#define SAM_DISTRIBUTED_PERSISTENT_MPS_IDENTITY_H_

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sam::distributed {

/// Distinguishes a published MPS tensor from a transient factor tensor.
enum class PersistentMpsObjectKind { kGamma, kTemporaryFactor };

/// Complete logical identity input for one persistent MPS tensor.
struct PersistentMpsTensorIdentityInput {
  std::uint64_t tensor_id;
  std::uint64_t partition_fingerprint;
  std::size_t block_id;
  std::uint64_t generation;
  PersistentMpsObjectKind object_kind;
  std::vector<std::size_t> ordered_physical_sites;
  std::vector<std::size_t> local_site_to_physical_bit;
};

/// Immutable authenticated identity independent of placement and addresses.
class PersistentMpsTensorIdentity {
 public:
  PersistentMpsTensorIdentity(const PersistentMpsTensorIdentity &) = default;
  PersistentMpsTensorIdentity &operator=(
      const PersistentMpsTensorIdentity &) = default;
  PersistentMpsTensorIdentity(PersistentMpsTensorIdentity &&) = delete;
  PersistentMpsTensorIdentity &operator=(PersistentMpsTensorIdentity &&) =
      delete;

  std::uint64_t tensor_id() const noexcept;
  std::uint64_t partition_fingerprint() const noexcept;
  std::size_t block_id() const noexcept;
  std::uint64_t generation() const noexcept;
  PersistentMpsObjectKind object_kind() const noexcept;
  const std::vector<std::size_t> &ordered_physical_sites() const noexcept;
  const std::vector<std::size_t> &local_site_to_physical_bit() const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  PersistentMpsTensorIdentity(
      std::uint64_t tensor_id, std::uint64_t partition_fingerprint,
      std::size_t block_id, std::uint64_t generation,
      PersistentMpsObjectKind object_kind,
      std::vector<std::size_t> ordered_physical_sites,
      std::vector<std::size_t> local_site_to_physical_bit,
      std::uint64_t fingerprint);
  friend PersistentMpsTensorIdentity BuildPersistentMpsTensorIdentity(
      PersistentMpsTensorIdentityInput);

  std::uint64_t tensor_id_;
  std::uint64_t partition_fingerprint_;
  std::size_t block_id_;
  std::uint64_t generation_;
  PersistentMpsObjectKind object_kind_;
  std::vector<std::size_t> ordered_physical_sites_;
  std::vector<std::size_t> local_site_to_physical_bit_;
  std::uint64_t fingerprint_;
};

/// Validates site identity and builds its deterministic authenticated digest.
PersistentMpsTensorIdentity BuildPersistentMpsTensorIdentity(
    PersistentMpsTensorIdentityInput input);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_PERSISTENT_MPS_IDENTITY_H_
