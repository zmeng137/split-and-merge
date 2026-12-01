#include "platform/generic_mpi_qualification.h"

#include "contracts/sam_types.h"
#include "local/local_errors.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <string_view>

namespace sam::platform {
namespace {

constexpr std::string_view kSchema = "sam.generic-mpi-qualification.v1";
constexpr std::string_view kBindingSchema = "sam.generic-mpi-runtime-binding.v1";
constexpr std::size_t kQualificationArtifactByteLimit =
    std::size_t{1} << 30U;

std::size_t CheckedQualificationProduct(
    std::initializer_list<std::size_t> factors) {
  std::size_t result = 1;
  for (const auto factor : factors) {
    if (factor == 0 ||
        result > std::numeric_limits<std::size_t>::max() / factor) {
      throw sam::local::ResourceLimit(
          "generic MPI qualification shape overflows size_t");
    }
    result *= factor;
  }
  return result;
}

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

void Validate(const GenericMpiQualificationInput &input) {
  if (!SafeEvidenceToken(input.provider_version) ||
      !SafeEvidenceToken(input.build_manifest) ||
      !SafeEvidenceToken(input.compiler_id) ||
      !SafeEvidenceToken(input.mpi_library) ||
      !SafeEvidenceToken(input.blas_lapack) ||
      !SafeEvidenceToken(input.scalapack_abi) ||
      !SafeEvidenceToken(input.qualification_test_digest) ||
      input.complex128_bytes != sizeof(sam::Complex) ||
      input.complex128_alignment != alignof(sam::Complex) ||
      input.rank_count == 0 || input.process_grid[0] == 0 ||
      input.process_grid[1] == 0 ||
      input.process_grid[0] >
          std::numeric_limits<std::size_t>::max() / input.process_grid[1] ||
      input.process_grid[0] * input.process_grid[1] != input.rank_count) {
    throw sam::local::LocalInputError(
        "generic MPI qualification manifest is incomplete or incompatible");
  }
  const bool numerical = input.scope == GenericMpiQualificationScope::kNumericalPassed;
  if ((!numerical && input.scope != GenericMpiQualificationScope::kRuntimeBinding) ||
      input.scalapack_svd != numerical || input.scalapack_qr_lq != numerical ||
      input.mpi_core != numerical || input.local_core_svd != numerical ||
      input.folded_back_transform != numerical || input.reverse_redistribution != numerical) {
    throw sam::local::LocalInputError("generic MPI evidence rows contradict their scope");
  }
}

class CanonicalReader {
 public:
  explicit CanonicalReader(const std::string &text) : text_(text) {}

  void Literal(std::string_view value) {
    if (text_.compare(cursor_, value.size(), value) != 0) {
      throw sam::local::LocalInputError(
          "generic MPI qualification manifest is not canonical");
    }
    cursor_ += value.size();
  }

  std::string Token() {
    const std::size_t end = text_.find('"', cursor_);
    if (end == std::string::npos) {
      throw sam::local::LocalInputError(
          "generic MPI qualification string is unterminated");
    }
    std::string value = text_.substr(cursor_, end - cursor_);
    if (!SafeEvidenceToken(value)) {
      throw sam::local::LocalInputError(
          "generic MPI qualification string is invalid");
    }
    cursor_ = end;
    return value;
  }

  std::size_t Size() {
    const char *begin = text_.data() + cursor_;
    const char *end = text_.data() + text_.size();
    std::size_t value = 0;
    const auto parsed = std::from_chars(begin, end, value);
    if (parsed.ec != std::errc() || parsed.ptr == begin) {
      throw sam::local::LocalInputError(
          "generic MPI qualification integer is invalid");
    }
    cursor_ = static_cast<std::size_t>(parsed.ptr - text_.data());
    return value;
  }

  bool Boolean() {
    if (text_.compare(cursor_, 4, "true") == 0) {
      cursor_ += 4;
      return true;
    }
    if (text_.compare(cursor_, 5, "false") == 0) {
      cursor_ += 5;
      return false;
    }
    throw sam::local::LocalInputError(
        "generic MPI qualification boolean is invalid");
  }

  bool Done() const noexcept { return cursor_ == text_.size(); }

 private:
  const std::string &text_;
  std::size_t cursor_ = 0;
};

}  // namespace

std::array<std::size_t, 2> DefaultGenericMpiQualificationGrid(
    std::size_t rank_count) {
  if (rank_count == 0) {
    throw sam::local::LocalInputError(
        "generic MPI qualification rank count must be positive");
  }
  std::size_t rows = static_cast<std::size_t>(
      std::sqrt(static_cast<long double>(rank_count)));
  while (rows > 1 && rank_count % rows != 0) --rows;
  return {rows, rank_count / rows};
}

GenericMpiQualificationShape BuildGenericMpiQualificationShape(
    const std::size_t rank_count) {
  if (rank_count == 0) {
    throw sam::local::LocalInputError(
        "generic MPI qualification rank count must be positive");
  }
  const auto half = rank_count / 2 + rank_count % 2;
  const auto exterior = std::max(std::size_t{4}, half);
  const auto full = CheckedQualificationProduct({2, exterior});
  const auto state = CheckedQualificationProduct({4, exterior, exterior});
  const auto payload =
      CheckedQualificationProduct({2, state, sizeof(sam::Complex)});
  if (payload > kQualificationArtifactByteLimit) {
    throw sam::local::ResourceLimit(
        "generic MPI qualification artifact exceeds the bounded byte limit");
  }
  GenericMpiQualificationShape result{};
  result.exterior_rank = exterior;
  result.middle_rank = 2;
  result.full_rank = full;
  result.state_size = state;
  result.artifact_payload_bytes = payload;
  return result;
}

std::string BuildGenericMpiQualificationManifest(
    const GenericMpiQualificationInput &input) {
  Validate(input);
  std::ostringstream stream;
  const bool numerical = input.scope == GenericMpiQualificationScope::kNumericalPassed;
  stream << "{\"schema\":\"" << (numerical ? kSchema : kBindingSchema) << "\","
         << "\"provider_version\":\"" << input.provider_version << "\","
         << "\"build_manifest\":\"" << input.build_manifest << "\","
         << "\"compiler_id\":\"" << input.compiler_id << "\","
         << "\"mpi_library\":\"" << input.mpi_library << "\","
         << "\"blas_lapack\":\"" << input.blas_lapack << "\","
         << "\"scalapack_abi\":\"" << input.scalapack_abi << "\","
         << "\"complex128_bytes\":" << input.complex128_bytes << ','
         << "\"complex128_alignment\":" << input.complex128_alignment << ','
         << "\"rank_count\":" << input.rank_count << ','
         << "\"process_grid_rows\":" << input.process_grid[0] << ','
         << "\"process_grid_columns\":" << input.process_grid[1] << ','
         << "\"qualification_test_digest\":\""
         << input.qualification_test_digest << "\",";
  if (!numerical) stream << "\"numerical_evidence\":\"not-run\",";
  stream << std::boolalpha
         << "\"scalapack_svd\":" << input.scalapack_svd << ","
         << "\"scalapack_qr_lq\":" << input.scalapack_qr_lq << ","
         << "\"mpi_core\":" << input.mpi_core << ","
         << "\"local_core_svd\":" << input.local_core_svd << ","
         << "\"folded_back_transform\":" << input.folded_back_transform << ","
         << "\"reverse_redistribution\":" << input.reverse_redistribution << "}";
  return stream.str();
}

GenericMpiQualificationInput ParseGenericMpiQualificationManifest(
    const std::string &manifest) {
  CanonicalReader reader(manifest);
  GenericMpiQualificationInput result;
  reader.Literal("{\"schema\":\"");
  const std::string schema = reader.Token();
  if (schema == kBindingSchema) result.scope = GenericMpiQualificationScope::kRuntimeBinding;
  else if (schema != kSchema)
    throw sam::local::LocalInputError("generic MPI qualification schema is invalid");
  reader.Literal("\",\"provider_version\":\"");
  result.provider_version = reader.Token();
  reader.Literal("\",\"build_manifest\":\"");
  result.build_manifest = reader.Token();
  reader.Literal("\",\"compiler_id\":\"");
  result.compiler_id = reader.Token();
  reader.Literal("\",\"mpi_library\":\"");
  result.mpi_library = reader.Token();
  reader.Literal("\",\"blas_lapack\":\"");
  result.blas_lapack = reader.Token();
  reader.Literal("\",\"scalapack_abi\":\"");
  result.scalapack_abi = reader.Token();
  reader.Literal("\",\"complex128_bytes\":");
  result.complex128_bytes = reader.Size();
  reader.Literal(",\"complex128_alignment\":");
  result.complex128_alignment = reader.Size();
  reader.Literal(",\"rank_count\":");
  result.rank_count = reader.Size();
  reader.Literal(",\"process_grid_rows\":");
  result.process_grid[0] = reader.Size();
  reader.Literal(",\"process_grid_columns\":");
  result.process_grid[1] = reader.Size();
  reader.Literal(",\"qualification_test_digest\":\"");
  result.qualification_test_digest = reader.Token();
  reader.Literal("\",");
  if (result.scope == GenericMpiQualificationScope::kRuntimeBinding)
    reader.Literal("\"numerical_evidence\":\"not-run\",");
  reader.Literal("\"scalapack_svd\":");
  result.scalapack_svd = reader.Boolean();
  reader.Literal(",\"scalapack_qr_lq\":");
  result.scalapack_qr_lq = reader.Boolean();
  reader.Literal(",\"mpi_core\":");
  result.mpi_core = reader.Boolean();
  reader.Literal(",\"local_core_svd\":");
  result.local_core_svd = reader.Boolean();
  reader.Literal(",\"folded_back_transform\":");
  result.folded_back_transform = reader.Boolean();
  reader.Literal(",\"reverse_redistribution\":");
  result.reverse_redistribution = reader.Boolean();
  reader.Literal("}");
  if (!reader.Done()) {
    throw sam::local::LocalInputError(
        "generic MPI qualification schema is invalid");
  }
  Validate(result);
  if (BuildGenericMpiQualificationManifest(result) != manifest) {
    throw sam::local::LocalInputError(
        "generic MPI qualification manifest is not canonical");
  }
  return result;
}

VerifiedGenericMpiQualification VerifyGenericMpiQualificationManifest(
    const std::string &manifest,
    const GenericMpiQualificationExpectation &expectation) {
  GenericMpiQualificationInput evidence =
      ParseGenericMpiQualificationManifest(manifest);
  if (evidence.scope != expectation.scope ||
      evidence.provider_version != expectation.provider_version ||
      evidence.build_manifest != expectation.build_manifest ||
      evidence.compiler_id != expectation.compiler_id ||
      evidence.mpi_library != expectation.mpi_library ||
      evidence.blas_lapack != expectation.blas_lapack ||
      evidence.scalapack_abi != expectation.scalapack_abi ||
      evidence.complex128_bytes != expectation.complex128_bytes ||
      evidence.complex128_alignment != expectation.complex128_alignment ||
      evidence.rank_count != expectation.rank_count ||
      evidence.process_grid != expectation.process_grid ||
      evidence.qualification_test_digest !=
          expectation.qualification_test_digest) {
    throw sam::local::LocalInputError(
        "generic MPI qualification does not match external expectations");
  }
  return VerifiedGenericMpiQualification(std::move(evidence), manifest);
}

}  // namespace sam::platform
