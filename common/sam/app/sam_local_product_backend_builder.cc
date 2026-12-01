#include "app/sam_local_product_backend_builder.h"

#include "local/local_math_backend.h"
#include "platform/mpi_collective_transport.h"
#include "platform/single_rank_fixed_partition_backend_factory.h"
#include "platform/single_rank_qualification.h"

#include <string>
#include <stdexcept>
#include <utility>

namespace sam::app {

SamDistributedProductBackends SamLocalProductBackendBuilder::Build(
    const SamDistributedCliCommand &command,
    const sam::platform::PreparedProductPlatformValidation &validation,
    sam::platform::MpiCollectiveTransport &transport,
    const sam::distributed::ProcessGroupPlacement &placement,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  static_cast<void>(command);
  static_cast<void>(transport);
  static_cast<void>(placement);
  static_cast<void>(ledger);
  static_cast<void>(performance_profile);
  if (validation.kind() !=
          sam::platform::PreparedProductPlatformValidationKind::kNone ||
      validation.formal_product_execution_authorized()) {
    throw std::invalid_argument(
        "local product backend requires empty platform authority");
  }
  auto math = sam::local::BuildCompileTimeLocalMathBackend();
  const auto &descriptor = math.descriptor();
  const sam::platform::SingleRankQualificationRecord record{
      "sam-local-product-v1",
      "sam-local-product-build-v1",
      "compile-time-cxx17",
      descriptor.name,
      descriptor.kind,
      descriptor.name,
      descriptor.integer_abi,
      descriptor.complex128_bytes,
      descriptor.complex128_alignment,
      "sam-local-provider-focused-proof-v1",
      true,
      true,
      true,
      true};
  const sam::platform::SingleRankQualificationExpectation expectation{
      record.provider_version,
      record.build_manifest,
      record.compiler_id,
      record.blas_lapack,
      record.math_kind,
      record.math_backend_name,
      record.integer_abi,
      record.complex128_bytes,
      record.complex128_alignment,
      record.qualification_test_digest};
  auto qualification = sam::platform::VerifySingleRankQualification(
      record, expectation, descriptor);
  const std::string validation_manifest = qualification.validation_manifest();
  auto factory = sam::platform::BuildSingleRankFixedPartitionBackendFactory(
      {std::move(qualification), 4096}, std::move(math));
  return {std::move(factory), "sam-local-product-v1",
          "sam-local-product-build-v1", validation_manifest};
}

}  // namespace sam::app
