#ifndef SAM_PLATFORM_GENERIC_MPI_QUALIFICATION_H_
#define SAM_PLATFORM_GENERIC_MPI_QUALIFICATION_H_

#include <array>
#include <cstddef>
#include <string>
#include <utility>

namespace sam::platform {

enum class GenericMpiQualificationScope { kNumericalPassed, kRuntimeBinding };

/// Canonical numerical results or explicitly identified runtime bindings.
struct GenericMpiQualificationInput {
  std::string provider_version;
  std::string build_manifest;
  std::string compiler_id;
  std::string mpi_library;
  std::string blas_lapack;
  std::string scalapack_abi;
  std::size_t complex128_bytes;
  std::size_t complex128_alignment;
  std::size_t rank_count;
  std::array<std::size_t, 2> process_grid;
  std::string qualification_test_digest;
  bool scalapack_svd;
  bool scalapack_qr_lq;
  bool mpi_core;
  bool local_core_svd;
  bool folded_back_transform;
  bool reverse_redistribution;
  GenericMpiQualificationScope scope = GenericMpiQualificationScope::kNumericalPassed;
};

/// External facts that one product launch expects the qualification loader to
/// bind.  Unlike GenericMpiQualificationInput this type cannot assert result
/// rows; the requested scope must match the canonical manifest.
struct GenericMpiQualificationExpectation {
  std::string provider_version;
  std::string build_manifest;
  std::string compiler_id;
  std::string mpi_library;
  std::string blas_lapack;
  std::string scalapack_abi;
  std::size_t complex128_bytes;
  std::size_t complex128_alignment;
  std::size_t rank_count;
  std::array<std::size_t, 2> process_grid;
  std::string qualification_test_digest;
  GenericMpiQualificationScope scope = GenericMpiQualificationScope::kNumericalPassed;
};

/// Bounded matrix geometry used by the generic MPI occurrence qualification.
/// The full matrix dimension is guaranteed to cover every participating rank.
struct GenericMpiQualificationShape {
  std::size_t exterior_rank;
  std::size_t middle_rank;
  std::size_t full_rank;
  std::size_t state_size;
  std::size_t artifact_payload_bytes;
};

/// Opaque result of matching a canonical qualification manifest to external
/// runtime/build expectations.  Product factories accept this type instead of
/// accepting caller-declared JSON directly.
class VerifiedGenericMpiQualification {
 public:
  VerifiedGenericMpiQualification(const VerifiedGenericMpiQualification &) =
      default;
  VerifiedGenericMpiQualification &operator=(
      const VerifiedGenericMpiQualification &) = default;
  VerifiedGenericMpiQualification(VerifiedGenericMpiQualification &&) noexcept =
      default;
  VerifiedGenericMpiQualification &operator=(
      VerifiedGenericMpiQualification &&) noexcept = default;

  const GenericMpiQualificationInput &evidence() const noexcept {
    return evidence_;
  }
  const std::string &manifest() const noexcept { return manifest_; }
  GenericMpiQualificationScope scope() const noexcept { return evidence_.scope; }
  bool numerically_qualified() const noexcept {
    return scope() == GenericMpiQualificationScope::kNumericalPassed;
  }

 private:
  VerifiedGenericMpiQualification(GenericMpiQualificationInput evidence,
                                  std::string manifest)
      : evidence_(std::move(evidence)), manifest_(std::move(manifest)) {}

  friend VerifiedGenericMpiQualification
  VerifyGenericMpiQualificationManifest(
      const std::string &, const GenericMpiQualificationExpectation &);

  GenericMpiQualificationInput evidence_;
  std::string manifest_;
};

/// Returns the deterministic default qualification grid for one rank count.
/// The product schedule may use another validated factorization grid later;
/// this grid identifies the exact qualification run, not a platform guess.
std::array<std::size_t, 2> DefaultGenericMpiQualificationGrid(
    std::size_t rank_count);

/// Returns the checked, rank-scaled bounded qualification geometry.
/// Throws LocalInputError for zero ranks and ResourceLimit when the derived
/// artifact would overflow or exceed the internal qualification byte bound.
GenericMpiQualificationShape BuildGenericMpiQualificationShape(
    std::size_t rank_count);

/// Validates every required row and returns one canonical single-line JSON
/// manifest. Strings are restricted to portable evidence-token characters.
std::string BuildGenericMpiQualificationManifest(
    const GenericMpiQualificationInput &input);

/// Parses only the canonical manifest emitted by the builder and revalidates
/// all required rows. Noncanonical, partial, or stale evidence is rejected.
GenericMpiQualificationInput ParseGenericMpiQualificationManifest(
    const std::string &manifest);

/// Parses and matches every build/runtime/geometry/proof field before
/// producing the only qualification type accepted by the product MPI factory.
VerifiedGenericMpiQualification VerifyGenericMpiQualificationManifest(
    const std::string &manifest,
    const GenericMpiQualificationExpectation &expectation);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_GENERIC_MPI_QUALIFICATION_H_
