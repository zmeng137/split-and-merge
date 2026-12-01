#include "distributed/persistent_mps_identity.h"

#include "local/local_errors.h"

#include <string_view>
#include <unordered_set>
#include <utility>

namespace sam::distributed {
namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void HashByte(unsigned char value, std::uint64_t *hash) noexcept {
  *hash ^= static_cast<std::uint64_t>(value);
  *hash *= kFnvPrime;
}

void HashWord(std::uint64_t value, std::uint64_t *hash) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    HashByte(static_cast<unsigned char>((value >> shift) & UINT64_C(0xff)),
             hash);
  }
}

void HashText(std::string_view text, std::uint64_t *hash) noexcept {
  HashWord(static_cast<std::uint64_t>(text.size()), hash);
  for (const unsigned char value : text) HashByte(value, hash);
}

std::uint64_t Nonzero(std::uint64_t value) noexcept {
  return value == 0 ? UINT64_C(1) : value;
}

}  // namespace

PersistentMpsTensorIdentity::PersistentMpsTensorIdentity(
    std::uint64_t tensor_id, std::uint64_t partition_fingerprint,
    std::size_t block_id, std::uint64_t generation,
    PersistentMpsObjectKind object_kind,
    std::vector<std::size_t> ordered_physical_sites,
    std::vector<std::size_t> local_site_to_physical_bit,
    std::uint64_t fingerprint)
    : tensor_id_(tensor_id),
      partition_fingerprint_(partition_fingerprint),
      block_id_(block_id),
      generation_(generation),
      object_kind_(object_kind),
      ordered_physical_sites_(std::move(ordered_physical_sites)),
      local_site_to_physical_bit_(std::move(local_site_to_physical_bit)),
      fingerprint_(fingerprint) {}

std::uint64_t PersistentMpsTensorIdentity::tensor_id() const noexcept {
  return tensor_id_;
}
std::uint64_t PersistentMpsTensorIdentity::partition_fingerprint() const
    noexcept {
  return partition_fingerprint_;
}
std::size_t PersistentMpsTensorIdentity::block_id() const noexcept {
  return block_id_;
}
std::uint64_t PersistentMpsTensorIdentity::generation() const noexcept {
  return generation_;
}
PersistentMpsObjectKind PersistentMpsTensorIdentity::object_kind() const
    noexcept {
  return object_kind_;
}
const std::vector<std::size_t> &
PersistentMpsTensorIdentity::ordered_physical_sites() const noexcept {
  return ordered_physical_sites_;
}
const std::vector<std::size_t> &
PersistentMpsTensorIdentity::local_site_to_physical_bit() const noexcept {
  return local_site_to_physical_bit_;
}
std::uint64_t PersistentMpsTensorIdentity::fingerprint() const noexcept {
  return fingerprint_;
}

PersistentMpsTensorIdentity BuildPersistentMpsTensorIdentity(
    PersistentMpsTensorIdentityInput input) {
  if (input.tensor_id == 0 || input.partition_fingerprint == 0) {
    throw sam::local::LocalInputError(
        "persistent MPS identity requires nonzero tensor and partition IDs");
  }
  switch (input.object_kind) {
    case PersistentMpsObjectKind::kGamma:
    case PersistentMpsObjectKind::kTemporaryFactor:
      break;
    default:
      throw sam::local::LocalInputError(
          "persistent MPS identity has an unknown object kind");
  }
  if (input.ordered_physical_sites.empty() ||
      input.local_site_to_physical_bit.size() !=
          input.ordered_physical_sites.size()) {
    throw sam::local::LocalInputError(
        "persistent MPS site order and site-to-bit map must be nonempty and "
        "equal length");
  }
  std::unordered_set<std::size_t> sites;
  std::vector<bool> seen_bits(input.ordered_physical_sites.size(), false);
  for (std::size_t index = 0; index < input.ordered_physical_sites.size();
       ++index) {
    if (!sites.insert(input.ordered_physical_sites[index]).second) {
      throw sam::local::LocalInputError(
          "persistent MPS physical sites must be unique");
    }
    const auto bit = input.local_site_to_physical_bit[index];
    if (bit >= seen_bits.size() || seen_bits[bit]) {
      throw sam::local::LocalInputError(
          "persistent MPS site-to-bit map must be a bijection");
    }
    seen_bits[bit] = true;
  }

  std::uint64_t hash = kFnvOffset;
  HashText("persistent-mps-identity-v1", &hash);
  HashWord(input.tensor_id, &hash);
  HashWord(input.partition_fingerprint, &hash);
  HashWord(static_cast<std::uint64_t>(input.block_id), &hash);
  HashWord(input.generation, &hash);
  HashWord(static_cast<std::uint64_t>(input.object_kind), &hash);
  HashWord(static_cast<std::uint64_t>(input.ordered_physical_sites.size()),
           &hash);
  for (const auto site : input.ordered_physical_sites) {
    HashWord(static_cast<std::uint64_t>(site), &hash);
  }
  for (const auto bit : input.local_site_to_physical_bit) {
    HashWord(static_cast<std::uint64_t>(bit), &hash);
  }
  return PersistentMpsTensorIdentity(
      input.tensor_id, input.partition_fingerprint, input.block_id,
      input.generation, input.object_kind,
      std::move(input.ordered_physical_sites),
      std::move(input.local_site_to_physical_bit), Nonzero(hash));
}

}  // namespace sam::distributed
