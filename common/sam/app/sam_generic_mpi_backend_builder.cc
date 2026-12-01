#include "app/sam_generic_mpi_backend_builder.h"

#include "local/local_math_backend.h"
#include "platform/generic_fixed_partition_backend_factory.h"
#include "platform/generic_mpi_qualification.h"
#include "platform/generic_mpi_runtime_evidence.h"
#include "platform/mpi_collective_transport.h"
#include "platform/product_platform_context.h"

#include <cstddef>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sam::app {
SamDistributedProductBackends SamGenericMpiBackendBuilder::Build(
    const SamDistributedCliCommand &command,
    const sam::platform::PreparedProductPlatformValidation &validation,
    sam::platform::MpiCollectiveTransport &transport,
    const sam::distributed::ProcessGroupPlacement &placement,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  static_cast<void>(placement);
  static_cast<void>(ledger);
  if (command.platform_validation_path.empty()) {
    throw std::invalid_argument(
        "generic MPI mode requires --platform-validation");
  }
  if (!validation.formal_product_execution_authorized() ||
      validation.kind() ==
          sam::platform::PreparedProductPlatformValidationKind::kNone) {
    throw sam::platform::ProductPlatformUnavailable(
        "generic MPI backend requires prepared platform authority");
  }
  if (validation.kind() ==
      sam::platform::PreparedProductPlatformValidationKind::
          kCompleteProductPlatformContext) {
    const auto &context = validation.complete_context();
    const auto &evidence = context.qualification().evidence();
    const sam::platform::GenericMpiQualificationExpectation expectation{
        evidence.provider_version,
        evidence.build_manifest,
        evidence.compiler_id,
        evidence.mpi_library,
        evidence.blas_lapack,
        evidence.scalapack_abi,
        evidence.complex128_bytes,
        evidence.complex128_alignment,
        transport.logical_size(),
        context.process_grid(),
        evidence.qualification_test_digest,
        context.qualification().scope()};
    auto qualification = sam::platform::LoadGenericMpiProductQualification(
        transport, context.qualification().manifest(), expectation);
    auto math = sam::local::BuildCompileTimeLocalMathBackend();
    auto factory = sam::platform::BuildGenericFixedPartitionBackendFactory(
        transport, {std::move(qualification), 4096}, std::move(math));
    return {std::move(factory), context.provider().fingerprint(),
            context.build().fingerprint(), validation.validation_identity()};
  }

  const std::string &manifest = validation.validation_identity();
  const auto evidence =
      sam::platform::ParseGenericMpiQualificationManifest(manifest);
  const auto runtime =
      sam::platform::ReadGenericMpiRuntimeEvidence(performance_profile);
  const sam::platform::GenericMpiQualificationExpectation expectation{
      "generic-product-v1",
      "generic-netlib-complex128-lp64",
      runtime.compiler_id,
      runtime.mpi_library,
      runtime.blas_lapack,
      runtime.scalapack_abi,
      runtime.complex128_bytes,
      runtime.complex128_alignment,
      transport.logical_size(),
      sam::platform::DefaultGenericMpiQualificationGrid(
          transport.logical_size()),
      evidence.qualification_test_digest};
  auto qualification = sam::platform::LoadGenericMpiProductQualification(
      transport, manifest, expectation);
  auto math = sam::local::BuildCompileTimeLocalMathBackend();
  auto factory = sam::platform::BuildGenericFixedPartitionBackendFactory(
      transport, {std::move(qualification), 4096}, std::move(math));
  const auto compiled_identity =
      sam::platform::ReadCompiledProductPlatformIdentity();
  if (compiled_identity.kind ==
      sam::platform::CompiledProductPlatformKind::kLingShengProviderBuild) {
    return {std::move(factory), compiled_identity.provider_fingerprint,
            compiled_identity.build_fingerprint, manifest};
  }
  return {std::move(factory), "generic-product-v1",
          "generic-netlib-complex128-lp64", manifest};
}

SamStage6BackendKind SelectStage6BackendKind(
    const std::size_t world_size,
    const std::optional<std::filesystem::path> &platform_validation,
    const sam::platform::CompiledProductPlatformKind compiled_platform_kind) {
  if (world_size == 0) {
    throw std::invalid_argument("Stage 6 MPI world size must be positive");
  }
  if (platform_validation.has_value() && platform_validation->empty()) {
    throw std::invalid_argument("Stage 6 platform validation path is empty");
  }
  if (world_size == 1) {
    if (compiled_platform_kind ==
        sam::platform::CompiledProductPlatformKind::kLingShengProviderBuild) {
      throw sam::platform::ProductPlatformUnavailable(
          "LingSheng product builds require a complete MPI platform context");
    }
    if (platform_validation.has_value()) {
      throw std::invalid_argument(
          "N=1 Stage 6 rejects unused platform validation");
    }
    return SamStage6BackendKind::kLocalOneRank;
  }
  if (!platform_validation.has_value()) {
    throw std::invalid_argument(
        "N>=2 Stage 6 requires platform validation");
  }
  return SamStage6BackendKind::kGenericMpi;
}

}  // namespace sam::app
