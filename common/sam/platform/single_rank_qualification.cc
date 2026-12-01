#include "platform/single_rank_qualification.h"

#include "contracts/sam_types.h"
#include "local/local_errors.h"

#include <string>

namespace sam::platform {
namespace {

bool SafeEvidenceToken(const std::string &value) {
  if (value.empty()) return false;
  for (const unsigned char character : value) {
    const bool alpha_numeric =
        (character >= 'a' && character <= 'z') ||
        (character >= 'A' && character <= 'Z') ||
        (character >= '0' && character <= '9');
    if (!alpha_numeric && character != '.' && character != '_' &&
        character != ':' && character != '+' && character != '/' &&
        character != '-') {
      return false;
    }
  }
  return true;
}

void ValidateRecord(const SingleRankQualificationRecord &record) {
  if (!SafeEvidenceToken(record.provider_version) ||
      !SafeEvidenceToken(record.build_manifest) ||
      !SafeEvidenceToken(record.compiler_id) ||
      !SafeEvidenceToken(record.blas_lapack) ||
      !SafeEvidenceToken(record.math_backend_name) ||
      !SafeEvidenceToken(record.qualification_test_digest) ||
      record.complex128_bytes != sizeof(sam::Complex) ||
      record.complex128_alignment != alignof(sam::Complex) ||
      !record.local_svd || !record.local_qr_lq || !record.local_core ||
      !record.local_back_transform) {
    throw sam::local::LocalInputError(
        "single-rank qualification is incomplete or incompatible");
  }
}

}  // namespace

VerifiedSingleRankQualification VerifySingleRankQualification(
    const SingleRankQualificationRecord &record,
    const SingleRankQualificationExpectation &expectation,
    const sam::local::LocalMathBackendDescriptor &actual_math) {
  ValidateRecord(record);
  if (record.provider_version != expectation.provider_version ||
      record.build_manifest != expectation.build_manifest ||
      record.compiler_id != expectation.compiler_id ||
      record.blas_lapack != expectation.blas_lapack ||
      record.math_kind != expectation.math_kind ||
      record.math_backend_name != expectation.math_backend_name ||
      record.integer_abi != expectation.integer_abi ||
      record.complex128_bytes != expectation.complex128_bytes ||
      record.complex128_alignment != expectation.complex128_alignment ||
      record.qualification_test_digest !=
          expectation.qualification_test_digest ||
      actual_math.kind != expectation.math_kind ||
      actual_math.name != expectation.math_backend_name ||
      actual_math.integer_abi != expectation.integer_abi ||
      actual_math.complex128_bytes != expectation.complex128_bytes ||
      actual_math.complex128_alignment !=
          expectation.complex128_alignment ||
      !actual_math.supports_thin_complex_svd ||
      !actual_math.supports_thin_complex_qr) {
    throw sam::local::LocalInputError(
        "single-rank qualification does not match product expectations");
  }
  const std::string validation_manifest =
      "single-rank-qualified-v1:" + record.compiler_id + ':' +
      record.blas_lapack + ':' + record.math_backend_name + ':' +
      record.qualification_test_digest;
  return VerifiedSingleRankQualification(record, validation_manifest);
}

}  // namespace sam::platform
