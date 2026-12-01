#include "local/dense_block_state.h"

#include "local/fixed_partition_state.h"
#include "local/local_errors.h"

#include <cmath>
#include <limits>
#include <unordered_set>
#include <utility>

namespace sam::local {
namespace {

struct CheckedTensorShape {
  std::size_t physical_dimension;
  std::size_t elements;
  std::size_t bytes;
  std::unordered_map<std::size_t, std::size_t> site_to_local;
};

void RequireLedger(const std::shared_ptr<MemoryLedger> &ledger) {
  if (ledger == nullptr) {
    throw LocalInputError("a dense local object requires a memory ledger");
  }
}

bool IsFinite(const Complex &value) {
  return std::isfinite(value.real()) && std::isfinite(value.imag());
}

CheckedTensorShape ValidateDescriptor(const BlockDescriptor &descriptor) {
  if (descriptor.physical_sites.empty()) {
    throw LocalInputError("a dense block must contain at least one physical site");
  }
  if (descriptor.chi_left == 0 || descriptor.chi_right == 0) {
    throw LocalInputError("dense block virtual dimensions must be positive");
  }

  CheckedTensorShape shape;
  shape.site_to_local.reserve(descriptor.physical_sites.size());
  for (std::size_t local = 0; local < descriptor.physical_sites.size(); ++local) {
    const std::size_t site = descriptor.physical_sites[local];
    if (!shape.site_to_local.emplace(site, local).second) {
      throw LocalInputError("a dense block cannot contain duplicate physical sites");
    }
  }
  shape.physical_dimension = CheckedPowerOfTwo(descriptor.physical_sites.size());
  shape.elements = CheckedMultiply(
      {descriptor.chi_left, shape.physical_dimension, descriptor.chi_right});
  shape.bytes = CheckedMultiply({shape.elements, sizeof(Complex)});
  return shape;
}

}  // namespace

bool BlockLayoutIdentity::operator==(const BlockLayoutIdentity &other) const {
  return block_id == other.block_id && physical_sites == other.physical_sites &&
         chi_left == other.chi_left && chi_right == other.chi_right;
}

DenseBlockTensor DenseBlockTensor::Zeros(
    BlockDescriptor descriptor, const std::shared_ptr<MemoryLedger> &ledger) {
  const CheckedTensorShape shape = ValidateDescriptor(descriptor);
  RequireLedger(ledger);
  MemoryReservation reservation = ledger->ReserveResident(shape.bytes);
  BlockDescriptor owned_descriptor = descriptor;
  std::vector<Complex> data(shape.elements, Complex{0.0, 0.0});
  return DenseBlockTensor(
      std::move(owned_descriptor), std::move(shape.site_to_local),
      shape.physical_dimension, std::move(data), ledger,
      std::move(reservation), std::make_shared<PayloadMutationTracker>());
}

DenseBlockTensor DenseBlockTensor::FromData(
    BlockDescriptor descriptor, std::vector<Complex> data,
    const std::shared_ptr<MemoryLedger> &ledger) {
  const CheckedTensorShape shape = ValidateDescriptor(descriptor);
  RequireLedger(ledger);
  if (data.size() != shape.elements) {
    throw LocalInputError("dense block data does not match its declared shape");
  }
  for (const Complex &value : data) {
    if (!IsFinite(value)) {
      throw NumericalFailure("dense block data must be finite");
    }
  }
  MemoryReservation reservation = ledger->ReserveResident(shape.bytes);
  BlockDescriptor owned_descriptor = descriptor;
  std::vector<Complex> owned_data(data.begin(), data.end());
  return DenseBlockTensor(
      std::move(owned_descriptor), std::move(shape.site_to_local),
      shape.physical_dimension, std::move(owned_data), ledger,
      std::move(reservation), std::make_shared<PayloadMutationTracker>());
}

DenseBlockTensor::DenseBlockTensor(
    BlockDescriptor descriptor,
    std::unordered_map<std::size_t, std::size_t> site_to_local,
    std::size_t physical_dimension, std::vector<Complex> data,
    std::shared_ptr<MemoryLedger> ledger, MemoryReservation reservation,
    std::shared_ptr<PayloadMutationTracker> mutation_tracker)
    : descriptor_(std::move(descriptor)),
      site_to_local_(std::move(site_to_local)),
      physical_dimension_(physical_dimension),
      data_(std::move(data)),
      ledger_(std::move(ledger)),
      reservation_(std::move(reservation)),
      mutation_tracker_(std::move(mutation_tracker)) {}

Complex &DenseBlockTensor::At(std::size_t mu, std::size_t physical_index,
                              std::size_t nu) {
  const std::size_t offset = Offset(mu, physical_index, nu);
  mutation_tracker_->RecordMutableExposure();
  return data_.at(offset);
}

const Complex &DenseBlockTensor::At(std::size_t mu, std::size_t physical_index,
                                    std::size_t nu) const {
  return data_.at(Offset(mu, physical_index, nu));
}

MutableComplexView DenseBlockTensor::data() {
  mutation_tracker_->RecordMutableExposure();
  return MutableComplexView(&data_);
}

const std::vector<Complex> &DenseBlockTensor::data() const { return data_; }

std::size_t DenseBlockTensor::LocalPosition(std::size_t site) const {
  const auto found = site_to_local_.find(site);
  if (found == site_to_local_.end()) {
    throw LocalInputError("physical site is not owned by this dense block");
  }
  return found->second;
}

std::size_t DenseBlockTensor::block_id() const { return descriptor_.block_id; }

const std::vector<std::size_t> &DenseBlockTensor::physical_sites() const {
  return descriptor_.physical_sites;
}

std::size_t DenseBlockTensor::chi_left() const { return descriptor_.chi_left; }

std::size_t DenseBlockTensor::chi_right() const { return descriptor_.chi_right; }

std::size_t DenseBlockTensor::physical_dimension() const {
  return physical_dimension_;
}

std::size_t DenseBlockTensor::elements() const { return data_.size(); }

const std::shared_ptr<MemoryLedger> &DenseBlockTensor::ledger() const {
  return ledger_;
}

std::size_t DenseBlockTensor::Offset(std::size_t mu,
                                     std::size_t physical_index,
                                     std::size_t nu) const {
  if (mu >= descriptor_.chi_left || physical_index >= physical_dimension_ ||
      nu >= descriptor_.chi_right) {
    throw LocalInputError("dense block index is outside its declared shape");
  }
  return (mu * physical_dimension_ + physical_index) * descriptor_.chi_right +
         nu;
}

SchmidtBond SchmidtBond::Create(
    std::vector<double> values, const std::shared_ptr<MemoryLedger> &ledger) {
  RequireLedger(ledger);
  if (values.empty()) {
    throw LocalInputError("a Schmidt bond must contain at least one value");
  }
  for (double value : values) {
    if (!std::isfinite(value)) {
      throw NumericalFailure("Schmidt values must be finite");
    }
    if (value < 0.0) {
      throw LocalInputError("Schmidt values must be nonnegative");
    }
  }
  const std::size_t bytes = CheckedMultiply({values.size(), sizeof(double)});
  MemoryReservation reservation = ledger->ReserveResident(bytes);
  std::vector<double> owned_values(values.begin(), values.end());
  return SchmidtBond(std::move(owned_values), ledger, std::move(reservation),
                     std::make_shared<PayloadMutationTracker>());
}

SchmidtBond::SchmidtBond(std::vector<double> values,
                         std::shared_ptr<MemoryLedger> ledger,
                         MemoryReservation reservation,
                         std::shared_ptr<PayloadMutationTracker> mutation_tracker)
    : values_(std::move(values)),
      ledger_(std::move(ledger)),
      reservation_(std::move(reservation)),
      mutation_tracker_(std::move(mutation_tracker)) {}

const std::vector<double> &SchmidtBond::values() const { return values_; }

std::size_t SchmidtBond::size() const { return values_.size(); }

const std::shared_ptr<MemoryLedger> &SchmidtBond::ledger() const {
  return ledger_;
}

DenseBlockMps DenseBlockMps::Create(
    std::size_t num_sites, std::string source_circuit_fingerprint,
    std::vector<DenseBlockTensor> blocks, std::vector<SchmidtBond> bonds) {
  if (num_sites == 0 || source_circuit_fingerprint.empty()) {
    throw LocalInputError("MPS requires sites and a source circuit fingerprint");
  }
  if (blocks.empty() || bonds.size() != blocks.size() - 1) {
    throw LocalInputError("MPS has an invalid number of Schmidt bonds");
  }

  const std::shared_ptr<MemoryLedger> &ledger = blocks.front().ledger();
  RequireLedger(ledger);
  std::vector<SiteLocation> site_owner(
      num_sites, SiteLocation{std::numeric_limits<std::size_t>::max(), 0});
  std::unordered_set<std::size_t> block_ids;
  std::vector<BlockDescriptor> descriptors;
  descriptors.reserve(blocks.size());
  ShapeSnapshot shape_snapshot;
  shape_snapshot.reserve(blocks.size());

  for (std::size_t block_index = 0; block_index < blocks.size(); ++block_index) {
    const DenseBlockTensor &block = blocks[block_index];
    if (block.ledger().get() != ledger.get()) {
      throw LocalInputError("all MPS tensors must share one memory ledger");
    }
    if (!block_ids.insert(block.block_id()).second) {
      throw LocalInputError("MPS block identifiers must be unique");
    }
    for (std::size_t local = 0; local < block.physical_sites().size(); ++local) {
      const std::size_t site = block.physical_sites()[local];
      if (site >= num_sites) {
        throw LocalInputError("MPS physical site is out of range");
      }
      if (site_owner[site].block_index != std::numeric_limits<std::size_t>::max()) {
        throw LocalInputError("MPS physical site has more than one owner");
      }
      site_owner[site] = SiteLocation{block_index, local};
    }
    descriptors.push_back(
        {block.block_id(), block.physical_sites(), block.chi_left(),
         block.chi_right()});
    shape_snapshot.push_back(
        {block.block_id(), block.physical_sites(), block.chi_left(),
         block.chi_right()});
  }
  for (const SiteLocation &owner : site_owner) {
    if (owner.block_index == std::numeric_limits<std::size_t>::max()) {
      throw LocalInputError("MPS physical sites must have exact coverage");
    }
  }
  for (std::size_t bond_index = 0; bond_index < bonds.size(); ++bond_index) {
    const SchmidtBond &bond = bonds[bond_index];
    if (bond.ledger().get() != ledger.get()) {
      throw LocalInputError("all MPS bonds must share the tensor memory ledger");
    }
    if (bond.size() != blocks[bond_index].chi_right() ||
        bond.size() != blocks[bond_index + 1].chi_left()) {
      throw LocalInputError("Schmidt bond dimension does not match adjacent blocks");
    }
  }
  PartitionIdentityHandle partition_identity = BuildPartitionIdentity(
      source_circuit_fingerprint, 0, descriptors);

  // Formal state must not retain aliases to caller-owned container storage.
  // Allocate every aggregate before consuming the validated input objects so
  // an allocation failure leaves their ownership and reservations intact.
  std::string owned_fingerprint(source_circuit_fingerprint);
  std::vector<DenseBlockTensor> owned_blocks;
  std::vector<SchmidtBond> owned_bonds;
  owned_blocks.reserve(blocks.size());
  owned_bonds.reserve(bonds.size());
  for (DenseBlockTensor &block : blocks) {
    owned_blocks.push_back(std::move(block));
  }
  for (SchmidtBond &bond : bonds) {
    owned_bonds.push_back(std::move(bond));
  }
  return DenseBlockMps(
      std::move(owned_fingerprint), std::move(owned_blocks),
      std::move(owned_bonds), std::move(site_owner),
      std::move(partition_identity), std::move(shape_snapshot),
      std::make_shared<MutationTracker>());
}

DenseBlockMps::DenseBlockMps(std::string source_circuit_fingerprint,
                             std::vector<DenseBlockTensor> blocks,
                             std::vector<SchmidtBond> bonds,
                             std::vector<SiteLocation> site_owner,
                             PartitionIdentityHandle partition_identity,
                             ShapeSnapshot shape_snapshot,
                             std::shared_ptr<MutationTracker> mutation_tracker)
    : source_circuit_fingerprint_(std::move(source_circuit_fingerprint)),
      blocks_(std::move(blocks)),
      bonds_(std::move(bonds)),
      site_owner_(std::move(site_owner)),
      partition_identity_(std::move(partition_identity)),
      shape_snapshot_(std::move(shape_snapshot)),
      mutation_tracker_(std::move(mutation_tracker)) {
  for (DenseBlockTensor &block : blocks_) {
    block.mutation_tracker_->BindParent(mutation_tracker_);
  }
  for (SchmidtBond &bond : bonds_) {
    bond.mutation_tracker_->BindParent(mutation_tracker_);
  }
}

const std::string &DenseBlockMps::source_circuit_fingerprint() const {
  return source_circuit_fingerprint_;
}

SiteLocation DenseBlockMps::LocateSite(std::size_t site) const {
  if (site >= site_owner_.size()) {
    throw LocalInputError("physical site is outside the MPS range");
  }
  return site_owner_[site];
}

DenseBlockTensor &DenseBlockMps::block(std::size_t block_index) {
  if (block_index >= blocks_.size()) {
    throw LocalInputError("MPS block index is out of range");
  }
  blocks_[block_index].mutation_tracker_->RecordMutableExposure();
  return blocks_[block_index];
}

const DenseBlockTensor &DenseBlockMps::block(std::size_t block_index) const {
  if (block_index >= blocks_.size()) {
    throw LocalInputError("MPS block index is out of range");
  }
  return blocks_[block_index];
}

SchmidtBond &DenseBlockMps::bond(std::size_t bond_index) {
  if (bond_index >= bonds_.size()) {
    throw LocalInputError("MPS bond index is out of range");
  }
  bonds_[bond_index].mutation_tracker_->RecordMutableExposure();
  return bonds_[bond_index];
}

const SchmidtBond &DenseBlockMps::bond(std::size_t bond_index) const {
  if (bond_index >= bonds_.size()) {
    throw LocalInputError("MPS bond index is out of range");
  }
  return bonds_[bond_index];
}

const PartitionIdentity &DenseBlockMps::partition_identity() const noexcept {
  return *partition_identity_;
}

const ShapeSnapshot &DenseBlockMps::shape_snapshot() const noexcept {
  return shape_snapshot_;
}

const LayoutIdentity &DenseBlockMps::layout_identity() const noexcept {
  return shape_snapshot_;
}

std::uint64_t DenseBlockMps::working_state_revision() const noexcept {
  return working_state_revision_;
}

std::uint64_t DenseBlockMps::layer_generation() const noexcept {
  return layer_generation_;
}

const CanonicalGaugeCertificate &DenseBlockMps::canonical_certificate()
    const noexcept {
  return mutation_tracker_->canonical_certificate();
}

bool DenseBlockMps::PayloadsAreCertifiableForVerification() const noexcept {
  if (mutation_tracker_ == nullptr || mutation_tracker_->epoch_exhausted() ||
      mutation_tracker_->shape_dirty()) {
    return false;
  }
  for (const DenseBlockTensor &block : blocks_) {
    if (block.mutation_tracker_ == nullptr ||
        block.mutation_tracker_->mutable_exposed() ||
        !block.mutation_tracker_->IsBoundTo(mutation_tracker_)) {
      return false;
    }
  }
  for (const SchmidtBond &bond : bonds_) {
    if (bond.mutation_tracker_ == nullptr ||
        bond.mutation_tracker_->mutable_exposed() ||
        !bond.mutation_tracker_->IsBoundTo(mutation_tracker_)) {
      return false;
    }
  }
  return true;
}

std::uint64_t DenseBlockMps::MutationEpochForVerification() const noexcept {
  return mutation_tracker_->epoch();
}

void DenseBlockMps::InstallVerifiedCertificate(
    CanonicalGaugeCertificate certificate) noexcept {
  mutation_tracker_->canonical_certificate_.swap(certificate);
}

StateStatus DenseBlockMps::status() const noexcept { return status_; }

void DenseBlockMps::MarkTainted() {
  switch (status_) {
    case StateStatus::kValid:
      status_ = StateStatus::kTaintedByNumericalFailure;
      return;
    case StateStatus::kIncompleteLayer:
      status_ = StateStatus::kIncompleteLayerTainted;
      return;
    case StateStatus::kTaintedByNumericalFailure:
    case StateStatus::kIncompleteLayerTainted:
      return;
    case StateStatus::kCheckpointDurabilityUncertain:
      throw LocalInputError(
          "durability-uncertain state cannot be overwritten by taint");
  }
  throw InternalFault("state has an unknown lifecycle status");
}

}  // namespace sam::local
