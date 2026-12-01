#include "platform/thread_qualification_platform_facts.h"

#include <cstdint>
#include <string>
#include <utility>

#include "contracts/sha256.h"
#include "json.hpp"
#include "local/local_errors.h"
#include "platform/product_platform_context.h"

namespace sam::platform {
namespace {

using OrderedJson = nlohmann::ordered_json;

std::string HashBytes(const std::string_view bytes) {
  return sam::Sha256Hex(sam::ComputeSha256(
      reinterpret_cast<const std::uint8_t *>(bytes.data()), bytes.size()));
}

struct VerifiedProjection final {
  const VerifiedProviderIdentity *provider;
  const ProductPlatformBuildIdentity *build;
  const VerifiedGenericMpiQualification *qualification;
  std::array<std::size_t, 2> process_grid;
};

VerifiedProjection Project(const ProductPlatformValidation &validation) {
  switch (validation.kind()) {
    case ProductPlatformValidationKind::kLegacyGenericMpiQualification:
      throw sam::local::LocalInputError(
          "legacy qualification cannot authorize a thread catalog bundle");
    case ProductPlatformValidationKind::kProductPlatformContext: {
      const auto &context = validation.context();
      return {&context.provider(), &context.build(), &context.qualification(),
              context.qualification().evidence().process_grid};
    }
    case ProductPlatformValidationKind::kCompleteProductPlatformContext: {
      const auto &context = validation.complete_context();
      return {&context.provider(), &context.build(), &context.qualification(),
              context.process_grid()};
    }
  }
  throw sam::local::LocalInputError(
      "platform validation kind is unsupported");
}

std::string BuildFactsDocument(
    const std::string &provider_identity,
    const std::string &backend_build_identity,
    const std::string &validation_manifest_identity,
    const std::size_t world_ranks,
    const std::array<std::size_t, 2> &process_grid,
    const std::string &platform_context_sha256) {
  OrderedJson document = OrderedJson::object();
  document["schema"] = "sam.thread-qualification-platform-facts.v1";
  document["provider_identity"] = provider_identity;
  document["backend_build_identity"] = backend_build_identity;
  document["validation_manifest_identity"] = validation_manifest_identity;
  document["world_ranks"] = world_ranks;
  document["process_grid"] =
      OrderedJson::array({process_grid[0], process_grid[1]});
  document["platform_context_sha256"] = platform_context_sha256;
  return document.dump();
}

}  // namespace

VerifiedThreadQualificationPlatformFacts
VerifyThreadQualificationPlatformFacts(
    const std::string_view platform_context_document,
    const std::string_view expected_provider_identity,
    const std::string_view expected_backend_build_identity,
    const std::size_t expected_world_ranks) {
  const auto validation = VerifyProductPlatformValidationDocument(
      platform_context_document,
      {std::string(expected_provider_identity),
       std::string(expected_backend_build_identity), expected_world_ranks});
  const VerifiedProjection projection = Project(validation);
  const auto &evidence = projection.qualification->evidence();
  if (evidence.rank_count != expected_world_ranks ||
      projection.process_grid != evidence.process_grid) {
    throw sam::local::LocalInputError(
        "platform context rank topology differs from the expected launch");
  }

  VerifiedThreadQualificationPlatformFacts facts{
      projection.provider->fingerprint(),
      projection.build->fingerprint(),
      HashBytes(projection.qualification->manifest()),
      evidence.rank_count,
      projection.process_grid,
      HashBytes(platform_context_document),
      {}};
  facts.canonical_document = BuildFactsDocument(
      facts.provider_identity, facts.backend_build_identity,
      facts.validation_manifest_identity, facts.world_ranks,
      facts.process_grid, facts.platform_context_sha256);
  return facts;
}

}  // namespace sam::platform
