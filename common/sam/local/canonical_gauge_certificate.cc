#include "local/canonical_gauge_certificate.h"

#include "local/local_errors.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace sam::local {
namespace {

constexpr std::uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

struct CanonicalScanResult {
  std::uint64_t bond_fingerprint;
  double maximum_left_vidal_residual;
  double maximum_right_vidal_residual;
  double maximum_bond_normalization_residual;
};

class CanonicalStateView {
 public:
  CanonicalStateView(const DenseBlockMps &state, const ShapeSnapshot &shape,
                     const std::size_t replacement_index,
                     const DenseBlockTensor *left,
                     const SchmidtBond *bond,
                     const DenseBlockTensor *right) noexcept
      : state_(state),
        shape_(shape),
        replacement_index_(replacement_index),
        left_(left),
        bond_(bond),
        right_(right) {}

  const ShapeSnapshot &shape() const noexcept { return shape_; }

  const DenseBlockTensor &block(const std::size_t index) const {
    if (left_ != nullptr && index == replacement_index_) {
      return *left_;
    }
    if (right_ != nullptr && index == replacement_index_ + 1) {
      return *right_;
    }
    return state_.block(index);
  }

  const SchmidtBond &bond(const std::size_t index) const {
    if (bond_ != nullptr && index == replacement_index_) {
      return *bond_;
    }
    return state_.bond(index);
  }

 private:
  const DenseBlockMps &state_;
  const ShapeSnapshot &shape_;
  std::size_t replacement_index_;
  const DenseBlockTensor *left_;
  const SchmidtBond *bond_;
  const DenseBlockTensor *right_;
};

CanonicalStateView CurrentView(const DenseBlockMps &state) noexcept {
  return CanonicalStateView(
      state, state.shape_snapshot(), std::numeric_limits<std::size_t>::max(),
      nullptr, nullptr, nullptr);
}

void ValidateResidualPolicy(const ResidualTolerancePolicy &policy) {
  if (!std::isfinite(policy.reconstruction_tolerance) ||
      !std::isfinite(policy.orthogonality_tolerance) ||
      !std::isfinite(policy.support_projection_tolerance) ||
      !std::isfinite(policy.denominator_floor) ||
      policy.reconstruction_tolerance < 0.0 ||
      policy.orthogonality_tolerance < 0.0 ||
      policy.support_projection_tolerance < 0.0 ||
      policy.denominator_floor <= 0.0) {
    throw LocalInputError("canonical residual tolerance is invalid");
  }
}

void ValidateTolerance(const CanonicalGaugeTolerance &tolerance) {
  ValidateResidualPolicy(tolerance.residual);
  if (!std::isfinite(tolerance.bond_normalization) ||
      !std::isfinite(tolerance.support_absolute_floor) ||
      !std::isfinite(tolerance.support_relative_floor) ||
      tolerance.bond_normalization < 0.0 ||
      tolerance.support_absolute_floor < 0.0 ||
      tolerance.support_relative_floor < 0.0) {
    throw LocalInputError("canonical gauge tolerance is invalid");
  }
}

void HashUint64(const std::uint64_t value, std::uint64_t *hash) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    *hash ^= static_cast<unsigned char>(value >> shift);
    *hash *= kFnvPrime;
  }
}

std::uint64_t DoubleBits(const double value) noexcept {
  static_assert(sizeof(std::uint64_t) == sizeof(double));
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

bool SameResidualPolicy(const ResidualTolerancePolicy &left,
                        const ResidualTolerancePolicy &right) noexcept {
  return DoubleBits(left.reconstruction_tolerance) ==
             DoubleBits(right.reconstruction_tolerance) &&
         DoubleBits(left.orthogonality_tolerance) ==
             DoubleBits(right.orthogonality_tolerance) &&
         DoubleBits(left.support_projection_tolerance) ==
             DoubleBits(right.support_projection_tolerance) &&
         DoubleBits(left.denominator_floor) ==
             DoubleBits(right.denominator_floor);
}

bool SameTolerance(const CanonicalGaugeTolerance &left,
                   const CanonicalGaugeTolerance &right) noexcept {
  return SameResidualPolicy(left.residual, right.residual) &&
         DoubleBits(left.bond_normalization) ==
             DoubleBits(right.bond_normalization) &&
         DoubleBits(left.support_absolute_floor) ==
             DoubleBits(right.support_absolute_floor) &&
         DoubleBits(left.support_relative_floor) ==
             DoubleBits(right.support_relative_floor);
}

std::uint64_t BondFingerprint(const CanonicalStateView &view) {
  const std::size_t block_count = view.shape().size();
  std::uint64_t hash = kFnvOffsetBasis;
  HashUint64(static_cast<std::uint64_t>(block_count - 1), &hash);
  for (std::size_t index = 0; index + 1 < block_count; ++index) {
    const std::vector<double> &values = view.bond(index).values();
    HashUint64(static_cast<std::uint64_t>(values.size()), &hash);
    for (const double value : values) {
      HashUint64(DoubleBits(value), &hash);
    }
  }
  return hash;
}

std::complex<long double> Extended(const Complex &value) {
  return {static_cast<long double>(value.real()),
          static_cast<long double>(value.imag())};
}

double RelativeGramResidual(
    const std::vector<std::complex<long double>> &gram,
    const std::size_t dimension, const double denominator_floor) {
  long double squared_residual = 0.0L;
  for (std::size_t row = 0; row < dimension; ++row) {
    for (std::size_t column = 0; column < dimension; ++column) {
      const std::complex<long double> target =
          row == column ? std::complex<long double>{1.0L, 0.0L}
                        : std::complex<long double>{0.0L, 0.0L};
      squared_residual += std::norm(gram[row * dimension + column] - target);
    }
  }
  const long double numerator = std::sqrt(squared_residual);
  const long double denominator = std::max(
      std::sqrt(static_cast<long double>(dimension)),
      static_cast<long double>(denominator_floor));
  const double result = static_cast<double>(numerator / denominator);
  if (!std::isfinite(result)) {
    throw NumericalFailure("canonical Vidal residual is not finite");
  }
  return result;
}

CanonicalScanResult ScanCanonicalState(
    const CanonicalStateView &view,
    const CanonicalGaugeTolerance &tolerance) {
  const std::size_t block_count = view.shape().size();
  if (block_count == 0) {
    throw LocalInputError("canonical verification requires at least one block");
  }

  CanonicalScanResult result{BondFingerprint(view), 0.0, 0.0, 0.0};
  for (std::size_t index = 0; index + 1 < block_count; ++index) {
    const std::vector<double> &bond = view.bond(index).values();
    if (bond.empty()) {
      throw LocalInputError("canonical verification found an empty bond");
    }
    long double squared_norm = 0.0L;
    for (const double value : bond) {
      if (!std::isfinite(value)) {
        throw NumericalFailure("canonical verification found a nonfinite bond");
      }
      if (value < 0.0) {
        throw LocalInputError("canonical verification found a negative bond");
      }
      squared_norm += static_cast<long double>(value) * value;
    }
    const double residual =
        static_cast<double>(std::fabs(squared_norm - 1.0L));
    if (!std::isfinite(residual) || residual > tolerance.bond_normalization) {
      throw NumericalFailure("Schmidt bond is not normalized");
    }
    result.maximum_bond_normalization_residual =
        std::max(result.maximum_bond_normalization_residual, residual);
  }

  const std::vector<double> boundary{1.0};
  for (std::size_t index = 0; index < block_count; ++index) {
    const DenseBlockTensor &block = view.block(index);
    const BlockLayoutIdentity &shape = view.shape()[index];
    if (shape.block_id != block.block_id() ||
        shape.physical_sites != block.physical_sites() ||
        shape.chi_left != block.chi_left() ||
        shape.chi_right != block.chi_right()) {
      throw LocalInputError("canonical state shape snapshot is stale");
    }
    const std::vector<double> &left =
        index == 0 ? boundary : view.bond(index - 1).values();
    const std::vector<double> &right =
        index + 1 == block_count ? boundary : view.bond(index).values();
    if (left.size() != block.chi_left() ||
        right.size() != block.chi_right()) {
      throw LocalInputError("canonical bond dimension does not match its block");
    }

    std::vector<std::complex<long double>> left_gram(
        CheckedMultiply({block.chi_right(), block.chi_right()}),
        {0.0L, 0.0L});
    std::vector<std::complex<long double>> right_gram(
        CheckedMultiply({block.chi_left(), block.chi_left()}),
        {0.0L, 0.0L});
    for (std::size_t mu = 0; mu < block.chi_left(); ++mu) {
      for (std::size_t physical = 0;
           physical < block.physical_dimension(); ++physical) {
        for (std::size_t nu = 0; nu < block.chi_right(); ++nu) {
          const Complex &raw = block.At(mu, physical, nu);
          if (!std::isfinite(raw.real()) || !std::isfinite(raw.imag())) {
            throw NumericalFailure(
                "canonical verification found a nonfinite tensor");
          }
          const std::complex<long double> value = Extended(raw);
          const long double left_weight =
              static_cast<long double>(left[mu]) * left[mu];
          const long double right_weight =
              static_cast<long double>(right[nu]) * right[nu];
          for (std::size_t other_nu = 0;
               other_nu < block.chi_right(); ++other_nu) {
            left_gram[nu * block.chi_right() + other_nu] +=
                left_weight * std::conj(value) *
                Extended(block.At(mu, physical, other_nu));
          }
          for (std::size_t other_mu = 0;
               other_mu < block.chi_left(); ++other_mu) {
            right_gram[mu * block.chi_left() + other_mu] +=
                right_weight * value *
                std::conj(Extended(block.At(other_mu, physical, nu)));
          }
        }
      }
    }

    const double left_residual = RelativeGramResidual(
        left_gram, block.chi_right(), tolerance.residual.denominator_floor);
    const double right_residual = RelativeGramResidual(
        right_gram, block.chi_left(), tolerance.residual.denominator_floor);
    if (left_residual > tolerance.residual.orthogonality_tolerance ||
        right_residual > tolerance.residual.orthogonality_tolerance) {
      throw NumericalFailure("state does not satisfy the Vidal gauge");
    }
    result.maximum_left_vidal_residual =
        std::max(result.maximum_left_vidal_residual, left_residual);
    result.maximum_right_vidal_residual =
        std::max(result.maximum_right_vidal_residual, right_residual);
  }
  return result;
}

}  // namespace

CanonicalGaugeCertificateData::CanonicalGaugeCertificateData(
    std::string circuit_fingerprint, PartitionIdentity partition_identity,
    const std::uint64_t working_state_revision,
    const std::uint64_t mutation_epoch, const std::uint64_t bond_fingerprint,
    const CanonicalGaugeTolerance tolerance, std::string verifier_version,
    const double maximum_left_vidal_residual,
    const double maximum_right_vidal_residual,
    const double maximum_bond_normalization_residual)
    : circuit_fingerprint_(std::move(circuit_fingerprint)),
      partition_identity_(partition_identity),
      working_state_revision_(working_state_revision),
      mutation_epoch_(mutation_epoch),
      bond_fingerprint_(bond_fingerprint),
      tolerance_(tolerance),
      verifier_version_(std::move(verifier_version)),
      maximum_left_vidal_residual_(maximum_left_vidal_residual),
      maximum_right_vidal_residual_(maximum_right_vidal_residual),
      maximum_bond_normalization_residual_(
          maximum_bond_normalization_residual) {}

const std::string &CanonicalGaugeCertificateData::circuit_fingerprint()
    const noexcept {
  return circuit_fingerprint_;
}

const PartitionIdentity &CanonicalGaugeCertificateData::partition_identity()
    const noexcept {
  return partition_identity_;
}

std::uint64_t CanonicalGaugeCertificateData::working_state_revision()
    const noexcept {
  return working_state_revision_;
}

std::uint64_t CanonicalGaugeCertificateData::mutation_epoch() const noexcept {
  return mutation_epoch_;
}

std::uint64_t CanonicalGaugeCertificateData::bond_fingerprint() const noexcept {
  return bond_fingerprint_;
}

const CanonicalGaugeTolerance &CanonicalGaugeCertificateData::tolerance()
    const noexcept {
  return tolerance_;
}

const std::string &CanonicalGaugeCertificateData::verifier_version()
    const noexcept {
  return verifier_version_;
}

double CanonicalGaugeCertificateData::maximum_left_vidal_residual()
    const noexcept {
  return maximum_left_vidal_residual_;
}

double CanonicalGaugeCertificateData::maximum_right_vidal_residual()
    const noexcept {
  return maximum_right_vidal_residual_;
}

double CanonicalGaugeCertificateData::maximum_bond_normalization_residual()
    const noexcept {
  return maximum_bond_normalization_residual_;
}

CanonicalGaugeCertificate VerifyCanonicalGauge(
    DenseBlockMps &state, const CanonicalGaugeTolerance tolerance,
    const std::string &verifier_version, const std::size_t threads) {
  ValidateTolerance(tolerance);
  if (threads == 0) {
    throw LocalInputError("canonical verification requires at least one thread");
  }
  if (verifier_version.empty()) {
    throw LocalInputError("canonical verifier version must not be empty");
  }
  if (state.mutation_tracker_ == nullptr ||
      state.partition_identity_ == nullptr || state.blocks_.empty() ||
      state.status() != StateStatus::kValid ||
      state.source_circuit_fingerprint() !=
          state.partition_identity().circuit_fingerprint() ||
      !state.PayloadsAreCertifiableForVerification()) {
    throw LocalInputError("state is not eligible for canonical verification");
  }

  const CanonicalGaugeCertificate &installed =
      state.canonical_certificate();
  if (installed != nullptr) {
    RequireCertificateForTruncation(
        state, installed, installed->tolerance().residual);
    if (!SameTolerance(installed->tolerance(), tolerance) ||
        installed->verifier_version() != verifier_version) {
      throw LocalInputError(
          "an installed certificate cannot be reinterpreted");
    }
  }

  const CanonicalScanResult scan =
      ScanCanonicalState(CurrentView(state), tolerance);
  const CanonicalGaugeCertificate certificate(
      new CanonicalGaugeCertificateData(
          state.source_circuit_fingerprint(), state.partition_identity(),
          state.working_state_revision(),
          state.MutationEpochForVerification(), scan.bond_fingerprint,
          tolerance, verifier_version, scan.maximum_left_vidal_residual,
          scan.maximum_right_vidal_residual,
          scan.maximum_bond_normalization_residual));
  state.InstallVerifiedCertificate(certificate);
  return certificate;
}

PreparedSingleBlockReplacement VerifyAndFinalizeCanonicalSuccessor(
    const CanonicalGaugeCertificate &prior_certificate,
    const DenseBlockMps &prior_state,
    PreparedRawSingleBlockReplacement &&raw,
    const ResidualTolerancePolicy &effective_policy,
    const std::size_t threads) {
  PreparedRawSingleBlockReplacement candidate(std::move(raw));
  RequireCertificateForTruncation(
      prior_state, prior_certificate, effective_policy);
  if (threads == 0 || candidate.owner_ == nullptr ||
      candidate.partition_identity_ == nullptr ||
      candidate.ledger_ == nullptr || candidate.block_.ledger() == nullptr ||
      prior_state.mutation_tracker_ == nullptr ||
      prior_state.partition_identity_ == nullptr ||
      prior_state.blocks_.empty() ||
      prior_state.blocks_.front().ledger() == nullptr ||
      candidate.owner_.get() != prior_state.mutation_tracker_.get() ||
      candidate.partition_identity_.get() !=
          prior_state.partition_identity_.get() ||
      candidate.ledger_.get() !=
          prior_state.blocks_.front().ledger().get() ||
      candidate.block_.ledger().get() != candidate.ledger_.get() ||
      candidate.prior_revision_ != prior_state.working_state_revision() ||
      candidate.prior_epoch_ != prior_state.MutationEpochForVerification() ||
      candidate.successor_revision_ != candidate.prior_revision_ + 1 ||
      candidate.block_index_ >= prior_state.blocks_.size() ||
      candidate.successor_shape_.size() != prior_state.blocks_.size()) {
    throw LocalInputError("single canonical successor binding is stale");
  }

  const CanonicalStateView view(
      prior_state, candidate.successor_shape_, candidate.block_index_,
      &candidate.block_, nullptr, nullptr);
  const CanonicalGaugeTolerance &tolerance = prior_certificate->tolerance();
  const CanonicalScanResult scan = ScanCanonicalState(view, tolerance);
  const CanonicalGaugeCertificate successor(
      new CanonicalGaugeCertificateData(
          prior_state.source_circuit_fingerprint(),
          prior_state.partition_identity(), candidate.successor_revision_,
          candidate.prior_epoch_, scan.bond_fingerprint, tolerance,
          prior_certificate->verifier_version(),
          scan.maximum_left_vidal_residual,
          scan.maximum_right_vidal_residual,
          scan.maximum_bond_normalization_residual));
  return PreparedSingleBlockReplacement(std::move(candidate), successor);
}

PreparedAdjacentBlockReplacement VerifyAndFinalizeCanonicalSuccessor(
    const CanonicalGaugeCertificate &prior_certificate,
    const DenseBlockMps &prior_state,
    PreparedRawAdjacentBlockReplacement &&raw,
    const ResidualTolerancePolicy &effective_policy,
    const std::size_t threads) {
  PreparedRawAdjacentBlockReplacement candidate(std::move(raw));
  RequireCertificateForTruncation(
      prior_state, prior_certificate, effective_policy);
  if (threads == 0 || candidate.owner_ == nullptr ||
      candidate.partition_identity_ == nullptr ||
      candidate.ledger_ == nullptr || candidate.left_.ledger() == nullptr ||
      candidate.bond_.ledger() == nullptr ||
      candidate.right_.ledger() == nullptr ||
      prior_state.mutation_tracker_ == nullptr ||
      prior_state.partition_identity_ == nullptr ||
      prior_state.blocks_.empty() ||
      prior_state.blocks_.front().ledger() == nullptr ||
      candidate.owner_.get() != prior_state.mutation_tracker_.get() ||
      candidate.partition_identity_.get() !=
          prior_state.partition_identity_.get() ||
      candidate.ledger_.get() !=
          prior_state.blocks_.front().ledger().get() ||
      candidate.left_.ledger().get() != candidate.ledger_.get() ||
      candidate.bond_.ledger().get() != candidate.ledger_.get() ||
      candidate.right_.ledger().get() != candidate.ledger_.get() ||
      candidate.prior_revision_ != prior_state.working_state_revision() ||
      candidate.prior_epoch_ != prior_state.MutationEpochForVerification() ||
      candidate.successor_revision_ != candidate.prior_revision_ + 1 ||
      candidate.left_block_index_ >= prior_state.bonds_.size() ||
      candidate.left_block_index_ + 1 >= prior_state.blocks_.size() ||
      candidate.successor_shape_.size() != prior_state.blocks_.size()) {
    throw LocalInputError("adjacent canonical successor binding is stale");
  }

  const CanonicalStateView view(
      prior_state, candidate.successor_shape_, candidate.left_block_index_,
      &candidate.left_, &candidate.bond_, &candidate.right_);
  const CanonicalGaugeTolerance &tolerance = prior_certificate->tolerance();
  const CanonicalScanResult scan = ScanCanonicalState(view, tolerance);
  const CanonicalGaugeCertificate successor(
      new CanonicalGaugeCertificateData(
          prior_state.source_circuit_fingerprint(),
          prior_state.partition_identity(), candidate.successor_revision_,
          candidate.prior_epoch_, scan.bond_fingerprint, tolerance,
          prior_certificate->verifier_version(),
          scan.maximum_left_vidal_residual,
          scan.maximum_right_vidal_residual,
          scan.maximum_bond_normalization_residual));
  return PreparedAdjacentBlockReplacement(std::move(candidate), successor);
}

void RequireCertificateForTruncation(
    const DenseBlockMps &state,
    const CanonicalGaugeCertificate &certificate,
    const ResidualTolerancePolicy &effective_policy) {
  ValidateResidualPolicy(effective_policy);
  if (certificate == nullptr || state.mutation_tracker_ == nullptr ||
      state.partition_identity_ == nullptr || state.blocks_.empty() ||
      state.shape_snapshot_.size() != state.blocks_.size() ||
      state.partition_identity_->blocks().size() != state.blocks_.size() ||
      (state.status() != StateStatus::kValid &&
       state.status() != StateStatus::kIncompleteLayer) ||
      !state.PayloadsAreCertifiableForVerification() ||
      state.canonical_certificate().get() != certificate.get()) {
    throw LocalInputError(
        "formal truncation requires the state's installed certificate");
  }

  const CanonicalGaugeTolerance &tolerance = certificate->tolerance();
  ValidateTolerance(tolerance);
  if (!SameResidualPolicy(tolerance.residual, effective_policy) ||
      certificate->verifier_version().empty() ||
      certificate->circuit_fingerprint() !=
          state.source_circuit_fingerprint() ||
      !(certificate->partition_identity() == state.partition_identity()) ||
      certificate->working_state_revision() !=
          state.working_state_revision() ||
      certificate->mutation_epoch() !=
          state.MutationEpochForVerification() ||
      certificate->bond_fingerprint() != BondFingerprint(CurrentView(state)) ||
      !std::isfinite(certificate->maximum_left_vidal_residual()) ||
      !std::isfinite(certificate->maximum_right_vidal_residual()) ||
      !std::isfinite(
          certificate->maximum_bond_normalization_residual()) ||
      certificate->maximum_left_vidal_residual() >
          tolerance.residual.orthogonality_tolerance ||
      certificate->maximum_right_vidal_residual() >
          tolerance.residual.orthogonality_tolerance ||
      certificate->maximum_bond_normalization_residual() >
          tolerance.bond_normalization) {
    throw LocalInputError("canonical certificate does not match formal state");
  }
}

}  // namespace sam::local
