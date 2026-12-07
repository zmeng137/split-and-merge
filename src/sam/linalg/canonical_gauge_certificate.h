#ifndef SAM_LOCAL_CANONICAL_GAUGE_CERTIFICATE_H_
#define SAM_LOCAL_CANONICAL_GAUGE_CERTIFICATE_H_

/**
 * @file canonical_gauge_certificate.h
 * @brief Immutable, revision-bound evidence for Vidal canonical gauge.
 */

#include "mps/local/fixed_partition_state.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace sam::local {

class CheckpointCodec;

/// Shared residual policy used by verification and later numerical records.
struct ResidualTolerancePolicy {
  /// Maximum relative reconstruction residual.
  double reconstruction_tolerance;
  /// Maximum relative orthogonality or Vidal-isometry residual.
  double orthogonality_tolerance;
  /// Maximum relative support-projection residual.
  double support_projection_tolerance;
  /// Strictly positive denominator floor for every relative residual.
  double denominator_floor;
};

/// Complete policy recorded in a canonical-gauge certificate.
struct CanonicalGaugeTolerance {
  /// Residual policy that later formal factorization must match bit-for-bit.
  ResidualTolerancePolicy residual;
  /// Maximum absolute deviation of a Schmidt bond's squared norm from one.
  double bond_normalization;
  /// Absolute positive-support floor used by later weighted factorization.
  double support_absolute_floor;
  /// Relative positive-support floor used by later weighted factorization.
  double support_relative_floor;
};

/// Immutable evidence produced only by an independent Vidal scan.
class CanonicalGaugeCertificateData {
 public:
  const std::string &circuit_fingerprint() const noexcept;
  const PartitionIdentity &partition_identity() const noexcept;
  std::uint64_t working_state_revision() const noexcept;
  std::uint64_t mutation_epoch() const noexcept;
  /**
   * @brief Returns FNV-1a over ordered bond sizes and exact value bits.
   *
   * Integers are fed least-significant byte first, making the fingerprint
   * independent of host byte order.
   */
  std::uint64_t bond_fingerprint() const noexcept;
  const CanonicalGaugeTolerance &tolerance() const noexcept;
  const std::string &verifier_version() const noexcept;
  double maximum_left_vidal_residual() const noexcept;
  double maximum_right_vidal_residual() const noexcept;
  double maximum_bond_normalization_residual() const noexcept;

 private:
  friend class CheckpointCodec;

  CanonicalGaugeCertificateData(
      std::string circuit_fingerprint, PartitionIdentity partition_identity,
      std::uint64_t working_state_revision, std::uint64_t mutation_epoch,
      std::uint64_t bond_fingerprint, CanonicalGaugeTolerance tolerance,
      std::string verifier_version, double maximum_left_vidal_residual,
      double maximum_right_vidal_residual,
      double maximum_bond_normalization_residual);

  std::string circuit_fingerprint_;
  PartitionIdentity partition_identity_;
  std::uint64_t working_state_revision_;
  std::uint64_t mutation_epoch_;
  std::uint64_t bond_fingerprint_;
  CanonicalGaugeTolerance tolerance_;
  std::string verifier_version_;
  double maximum_left_vidal_residual_;
  double maximum_right_vidal_residual_;
  double maximum_bond_normalization_residual_;
};

}  // namespace sam::local

#endif  // SAM_LOCAL_CANONICAL_GAUGE_CERTIFICATE_H_
