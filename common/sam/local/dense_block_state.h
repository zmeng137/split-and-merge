#ifndef SAM_LOCAL_DENSE_BLOCK_STATE_H_
#define SAM_LOCAL_DENSE_BLOCK_STATE_H_

#include "contracts/sam_types.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace sam::local {

class CanonicalGaugeCertificateData;
class CheckpointCodec;
class FixedPartitionStateEditor;
class LayerExecutionTransaction;
class VerifiedCheckpointPublication;
void CommitVerifiedPublication(
    LayerExecutionTransaction *, VerifiedCheckpointPublication &&) noexcept;
class MutationTracker;
class PartitionIdentity;
class PayloadMutationTracker;
class PreparedAdjacentBlockReplacement;
class PreparedRawAdjacentBlockReplacement;
class PreparedRawSingleBlockReplacement;
class PreparedSingleBlockReplacement;
struct CanonicalGaugeTolerance;
struct ResidualTolerancePolicy;
namespace detail {
class FixedPartitionStateTestPeer;
class LayerExecutionTransactionTestPeer;
}  // namespace detail

using CanonicalGaugeCertificate =
    std::shared_ptr<const CanonicalGaugeCertificateData>;
using PartitionIdentityHandle = std::shared_ptr<const PartitionIdentity>;

enum class StateStatus {
  kValid,
  kIncompleteLayer,
  kTaintedByNumericalFailure,
  kIncompleteLayerTainted,
  kCheckpointDurabilityUncertain,
};

struct BlockDescriptor {
  std::size_t block_id;
  std::vector<std::size_t> physical_sites;
  std::size_t chi_left;
  std::size_t chi_right;
};

struct SiteLocation {
  std::size_t block_index;
  std::size_t local_position;
};

struct BlockLayoutIdentity {
  std::size_t block_id;
  std::vector<std::size_t> physical_sites;
  std::size_t chi_left;
  std::size_t chi_right;

  bool operator==(const BlockLayoutIdentity &other) const;
};

using LayoutIdentity = std::vector<BlockLayoutIdentity>;
using ShapeSnapshot = LayoutIdentity;

// Mutable, fixed-length access to a dense payload. It intentionally omits
// vector capacity and size mutators so ledger accounting cannot be bypassed.
class MutableComplexView {
 public:
  using iterator = std::vector<Complex>::iterator;

  std::size_t size() const { return data_->size(); }
  Complex &operator[](std::size_t index) { return (*data_)[index]; }
  iterator begin() { return data_->begin(); }
  iterator end() { return data_->end(); }

 private:
  friend class DenseBlockTensor;

  explicit MutableComplexView(std::vector<Complex> *data) : data_(data) {}

  std::vector<Complex> *data_;
};

class DenseBlockTensor {
 public:
  /**
   * @brief Creates a detached tensor with a zero-filled payload.
   *
   * @warning A later successful call to non-const At() or data() records
   * sticky mutable exposure even if the tensor is still detached. Adoption
   * into a DenseBlockMps does not clear that exposure, and a shape scan cannot
   * make the payload certifiable again.
   * @post The tensor owns descriptor storage independent of the caller's
   * moved-from input object.
   * @note Prefer FromData() when the complete detached payload can be assembled
   * once before state adoption. Zeros() followed by mutable access is not a
   * certifiable initialization path after adoption.
   */
  static DenseBlockTensor Zeros(
      BlockDescriptor descriptor, const std::shared_ptr<MemoryLedger> &ledger);

  /**
   * @brief Creates a detached tensor from one complete payload vector.
   *
   * This one-shot construction does not obtain a mutable capability and is the
   * preferred initialization path for a payload that will later be adopted by
   * DenseBlockMps. Any subsequent non-const At() or data() call still records
   * sticky exposure that no shape scan can clear.
   * @post The tensor owns descriptor and payload storage independent of the
   * caller's moved-from input objects.
   */
  static DenseBlockTensor FromData(
      BlockDescriptor descriptor, std::vector<Complex> data,
      const std::shared_ptr<MemoryLedger> &ledger);

  DenseBlockTensor(DenseBlockTensor &&) noexcept = default;
  DenseBlockTensor &operator=(DenseBlockTensor &&) noexcept = default;
  DenseBlockTensor(const DenseBlockTensor &) = delete;
  DenseBlockTensor &operator=(const DenseBlockTensor &) = delete;
  ~DenseBlockTensor() = default;

  /**
   * @brief Returns a mutable element capability.
   *
   * @warning A successful call records sticky mutable exposure before the
   * reference is returned; writing through the reference is not required. For
   * a state-bound payload this advances the mutation epoch and clears the
   * canonical certificate. Detached exposure persists across later adoption,
   * and a shape scan cannot restore certifiability.
   * @note For read-only access, call the const overload through a const
   * DenseBlockTensor object.
   */
  Complex &At(std::size_t mu, std::size_t physical_index, std::size_t nu);
  const Complex &At(std::size_t mu, std::size_t physical_index,
                    std::size_t nu) const;

  /**
   * @brief Returns a fixed-length mutable view of the complete payload.
   *
   * @warning Merely obtaining the view records sticky mutable exposure. For a
   * state-bound payload this advances the mutation epoch and clears the
   * canonical certificate; detached exposure survives later adoption. A shape
   * scan cannot clear the exposure or make the payload certifiable again.
   * @note For read-only access, call the const overload through a const
   * DenseBlockTensor object.
   */
  MutableComplexView data();
  const std::vector<Complex> &data() const;
  std::size_t LocalPosition(std::size_t site) const;
  std::size_t block_id() const;
  const std::vector<std::size_t> &physical_sites() const;
  std::size_t chi_left() const;
  std::size_t chi_right() const;
  std::size_t physical_dimension() const;
  std::size_t elements() const;
  const std::shared_ptr<MemoryLedger> &ledger() const;

 private:
  DenseBlockTensor(BlockDescriptor descriptor,
                   std::unordered_map<std::size_t, std::size_t> site_to_local,
                   std::size_t physical_dimension, std::vector<Complex> data,
                   std::shared_ptr<MemoryLedger> ledger,
                   MemoryReservation reservation,
                   std::shared_ptr<PayloadMutationTracker> mutation_tracker);

  std::size_t Offset(std::size_t mu, std::size_t physical_index,
                     std::size_t nu) const;

  BlockDescriptor descriptor_;
  std::unordered_map<std::size_t, std::size_t> site_to_local_;
  std::size_t physical_dimension_ = 0;
  std::vector<Complex> data_;
  std::shared_ptr<MemoryLedger> ledger_;
  MemoryReservation reservation_;
  std::shared_ptr<PayloadMutationTracker> mutation_tracker_;

  friend class DenseBlockMps;
  friend class FixedPartitionStateEditor;
  friend class detail::FixedPartitionStateTestPeer;
};

class SchmidtBond {
 public:
  /**
   * @brief Creates a detached Schmidt bond with independent payload storage.
   * @post The bond does not alias the caller's moved-from values container.
   */
  static SchmidtBond Create(std::vector<double> values,
                            const std::shared_ptr<MemoryLedger> &ledger);

  SchmidtBond(SchmidtBond &&) noexcept = default;
  SchmidtBond &operator=(SchmidtBond &&) noexcept = default;
  SchmidtBond(const SchmidtBond &) = delete;
  SchmidtBond &operator=(const SchmidtBond &) = delete;
  ~SchmidtBond() = default;

  const std::vector<double> &values() const;
  std::size_t size() const;
  const std::shared_ptr<MemoryLedger> &ledger() const;

 private:
  SchmidtBond(std::vector<double> values, std::shared_ptr<MemoryLedger> ledger,
              MemoryReservation reservation,
              std::shared_ptr<PayloadMutationTracker> mutation_tracker);

  std::vector<double> values_;
  std::shared_ptr<MemoryLedger> ledger_;
  MemoryReservation reservation_;
  std::shared_ptr<PayloadMutationTracker> mutation_tracker_;

  friend class DenseBlockMps;
  friend class FixedPartitionStateEditor;
  friend class detail::FixedPartitionStateTestPeer;
};

class DenseBlockMps {
 public:
  /**
   * @brief Validates and adopts detached blocks and bonds into formal state.
   * @post Aggregate containers and the circuit fingerprint do not alias the
   * caller's moved-from input containers; payload capabilities obtained before
   * adoption remain governed by their sticky mutation trackers.
   */
  static DenseBlockMps Create(std::size_t num_sites,
                              std::string source_circuit_fingerprint,
                              std::vector<DenseBlockTensor> blocks,
                              std::vector<SchmidtBond> bonds);

  /**
   * @brief Move-constructs a state by transferring all owned payloads and
   * shared identity/tracker handles.
   * @warning The moved-from source may only be destroyed or assigned a new
   * value. Calling any observer or mutable API on it violates the precondition
   * because its shared handles may be empty.
   */
  DenseBlockMps(DenseBlockMps &&) noexcept = default;

  /**
   * @brief Move-assigns a state by transferring all owned payloads and shared
   * identity/tracker handles.
   * @warning The moved-from source may only be destroyed or assigned a new
   * value. Calling any observer or mutable API on it violates the precondition
   * because its shared handles may be empty.
   */
  DenseBlockMps &operator=(DenseBlockMps &&) noexcept = default;
  DenseBlockMps(const DenseBlockMps &) = delete;
  DenseBlockMps &operator=(const DenseBlockMps &) = delete;
  ~DenseBlockMps() = default;

  const std::string &source_circuit_fingerprint() const;
  SiteLocation LocateSite(std::size_t site) const;
  /**
   * @brief Returns a mutable block capability.
   *
   * @warning A successful call records sticky exposure before returning the
   * reference, advances the state mutation epoch, and clears its canonical
   * certificate. No shape scan can undo this exposure.
   * @note For read-only access, call the const overload through a const
   * DenseBlockMps object.
   * @pre This object is not moved-from.
   */
  DenseBlockTensor &block(std::size_t block_index);
  const DenseBlockTensor &block(std::size_t block_index) const;

  /**
   * @brief Returns a mutable bond capability.
   *
   * @warning A successful call records sticky exposure before returning the
   * reference, advances the state mutation epoch, and clears its canonical
   * certificate. No shape scan can undo this exposure.
   * @note For read-only access, call the const overload through a const
   * DenseBlockMps object.
   * @pre This object is not moved-from.
   */
  SchmidtBond &bond(std::size_t bond_index);
  const SchmidtBond &bond(std::size_t bond_index) const;

  /**
   * @brief Returns the immutable fixed-partition identity.
   * @pre This object is not moved-from; the shared identity handle must exist.
   */
  const PartitionIdentity &partition_identity() const noexcept;
  const ShapeSnapshot &shape_snapshot() const noexcept;
  const LayoutIdentity &layout_identity() const noexcept;
  std::uint64_t working_state_revision() const noexcept;
  std::uint64_t layer_generation() const noexcept;
  /**
   * @brief Returns the current canonical-gauge certificate handle.
   * @pre This object is not moved-from; the shared mutation tracker must exist.
   */
  const CanonicalGaugeCertificate &canonical_certificate() const noexcept;
  StateStatus status() const noexcept;
  void MarkTainted();

 private:
  friend CanonicalGaugeCertificate VerifyCanonicalGauge(
      DenseBlockMps &, CanonicalGaugeTolerance, const std::string &,
      std::size_t);
  friend void RequireCertificateForTruncation(
      const DenseBlockMps &, const CanonicalGaugeCertificate &,
      const ResidualTolerancePolicy &);
  friend PreparedSingleBlockReplacement VerifyAndFinalizeCanonicalSuccessor(
      const CanonicalGaugeCertificate &, const DenseBlockMps &,
      PreparedRawSingleBlockReplacement &&,
      const ResidualTolerancePolicy &, std::size_t);
  friend PreparedAdjacentBlockReplacement VerifyAndFinalizeCanonicalSuccessor(
      const CanonicalGaugeCertificate &, const DenseBlockMps &,
      PreparedRawAdjacentBlockReplacement &&,
      const ResidualTolerancePolicy &, std::size_t);

  bool PayloadsAreCertifiableForVerification() const noexcept;
  std::uint64_t MutationEpochForVerification() const noexcept;
  void InstallVerifiedCertificate(
      CanonicalGaugeCertificate certificate) noexcept;

  DenseBlockMps(std::string source_circuit_fingerprint,
                std::vector<DenseBlockTensor> blocks,
                std::vector<SchmidtBond> bonds,
                std::vector<SiteLocation> site_owner,
                PartitionIdentityHandle partition_identity,
                ShapeSnapshot shape_snapshot,
                std::shared_ptr<MutationTracker> mutation_tracker);

  std::string source_circuit_fingerprint_;
  std::vector<DenseBlockTensor> blocks_;
  std::vector<SchmidtBond> bonds_;
  std::vector<SiteLocation> site_owner_;
  std::shared_ptr<const PartitionIdentity> partition_identity_;
  ShapeSnapshot shape_snapshot_;
  std::shared_ptr<MutationTracker> mutation_tracker_;
  std::uint64_t working_state_revision_ = 0;
  std::uint64_t layer_generation_ = 0;
  StateStatus status_ = StateStatus::kValid;

  friend class FixedPartitionStateEditor;
  friend class LayerExecutionTransaction;
  friend class CheckpointCodec;
  friend void CommitVerifiedPublication(
      LayerExecutionTransaction *, VerifiedCheckpointPublication &&) noexcept;
  friend class detail::FixedPartitionStateTestPeer;
  friend class detail::LayerExecutionTransactionTestPeer;
};

}  // namespace sam::local

#endif  // SAM_LOCAL_DENSE_BLOCK_STATE_H_
