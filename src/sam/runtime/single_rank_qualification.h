#ifndef SAM_PLATFORM_SINGLE_RANK_QUALIFICATION_H_
#define SAM_PLATFORM_SINGLE_RANK_QUALIFICATION_H_

#include "linalg/local_math_backend.h"

#include <cstddef>
#include <string>
#include <utility>

namespace sam::platform {

/// Qualification rows produced by the non-MPI one-rank candidate run.
struct SingleRankQualificationRecord {
  std::string provider_version;
  std::string build_manifest;
  std::string compiler_id;
  std::string blas_lapack;
  sam::local::LocalMathBackendKind math_kind;
  std::string math_backend_name;
  sam::local::LapackIntegerAbi integer_abi;
  std::size_t complex128_bytes;
  std::size_t complex128_alignment;
  std::string qualification_test_digest;
  bool local_svd;
  bool local_qr_lq;
  bool local_core;
  bool local_back_transform;
};

/// Build/runtime facts expected independently by the product launch.
struct SingleRankQualificationExpectation {
  std::string provider_version;
  std::string build_manifest;
  std::string compiler_id;
  std::string blas_lapack;
  sam::local::LocalMathBackendKind math_kind;
  std::string math_backend_name;
  sam::local::LapackIntegerAbi integer_abi;
  std::size_t complex128_bytes;
  std::size_t complex128_alignment;
  std::string qualification_test_digest;
};

/// Opaque product authorization created only after qualification, expectation,
/// and the actual linked local-math descriptor agree exactly.
class VerifiedSingleRankQualification {
 public:
  VerifiedSingleRankQualification(const VerifiedSingleRankQualification &) =
      default;
  VerifiedSingleRankQualification &operator=(
      const VerifiedSingleRankQualification &) = default;
  VerifiedSingleRankQualification(VerifiedSingleRankQualification &&) noexcept =
      default;
  VerifiedSingleRankQualification &operator=(
      VerifiedSingleRankQualification &&) noexcept = default;

  const SingleRankQualificationRecord &evidence() const noexcept {
    return evidence_;
  }
  const std::string &validation_manifest() const noexcept {
    return validation_manifest_;
  }

 private:
  VerifiedSingleRankQualification(SingleRankQualificationRecord evidence,
                                  std::string validation_manifest)
      : evidence_(std::move(evidence)),
        validation_manifest_(std::move(validation_manifest)) {}

  friend VerifiedSingleRankQualification VerifySingleRankQualification(
      const SingleRankQualificationRecord &,
      const SingleRankQualificationExpectation &,
      const sam::local::LocalMathBackendDescriptor &);

  SingleRankQualificationRecord evidence_;
  std::string validation_manifest_;
};

VerifiedSingleRankQualification VerifySingleRankQualification(
    const SingleRankQualificationRecord &record,
    const SingleRankQualificationExpectation &expectation,
    const sam::local::LocalMathBackendDescriptor &actual_math);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_SINGLE_RANK_QUALIFICATION_H_
