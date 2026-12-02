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

}  // namespace sam::local
