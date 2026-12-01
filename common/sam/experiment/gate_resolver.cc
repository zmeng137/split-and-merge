#include "experiment/gate_resolver.h"

#include "contracts/gate_matrix.h"
#include "contracts/sha256.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace sam {
namespace {

using nlohmann::ordered_json;

[[noreturn]] void Invalid(const std::string &message) {
  throw std::invalid_argument("invalid Stage 6 gate definition: " + message);
}

double Finite(double value, const std::string &context) {
  if (!std::isfinite(value)) Invalid(context + " must be finite");
  return value == 0.0 ? 0.0 : value;
}

void RequireNoThetaPhiAxisOrMatrix(const GateDefinition &definition) {
  if (definition.theta.has_value() || definition.phi.has_value() ||
      definition.axis.has_value() || definition.matrix2.has_value() ||
      definition.matrix4.has_value()) {
    Invalid(definition.name + " does not accept parameters or a matrix");
  }
}

void RequireThetaOnly(const GateDefinition &definition) {
  if (!definition.theta.has_value() || definition.phi.has_value() ||
      definition.axis.has_value() || definition.matrix2.has_value() ||
      definition.matrix4.has_value()) {
    Invalid(definition.name + " requires only theta");
  }
  (void)Finite(*definition.theta, definition.name + ".theta");
}

std::array<double, 3> NormalizedAxis(const GateDefinition &definition) {
  if (!definition.theta.has_value() || !definition.axis.has_value() ||
      definition.phi.has_value() || definition.matrix2.has_value() ||
      definition.matrix4.has_value()) {
    Invalid("Rn requires only theta and a three-component axis");
  }
  const double x = Finite((*definition.axis)[0], "Rn.axis[0]");
  const double y = Finite((*definition.axis)[1], "Rn.axis[1]");
  const double z = Finite((*definition.axis)[2], "Rn.axis[2]");
  const double norm = std::hypot(std::hypot(x, y), z);
  if (!std::isfinite(norm) || norm == 0.0) {
    Invalid("Rn axis must be finite and nonzero");
  }
  (void)Finite(*definition.theta, "Rn.theta");
  return {x / norm, y / norm, z / norm};
}

ordered_json MatrixJson(const Matrix2 &matrix) {
  ordered_json result = ordered_json::array();
  for (const Complex value : matrix) {
    result.push_back(ordered_json::array({value.real() == 0.0 ? 0.0 : value.real(),
                                         value.imag() == 0.0 ? 0.0 : value.imag()}));
  }
  return result;
}

ordered_json MatrixJson(const Matrix4 &matrix) {
  ordered_json result = ordered_json::array();
  for (const Complex value : matrix) {
    result.push_back(ordered_json::array({value.real() == 0.0 ? 0.0 : value.real(),
                                         value.imag() == 0.0 ? 0.0 : value.imag()}));
  }
  return result;
}

ordered_json GateDefinitionJson(const GateDefinition &definition) {
  ordered_json axis = nullptr;
  if (definition.axis.has_value()) {
    axis = ordered_json::array({Finite((*definition.axis)[0], "axis[0]"),
                                Finite((*definition.axis)[1], "axis[1]"),
                                Finite((*definition.axis)[2], "axis[2]")});
  }
  return {{"name", definition.name},
          {"theta", definition.theta.has_value()
                        ? ordered_json(Finite(*definition.theta, "theta"))
                        : ordered_json(nullptr)},
          {"phi", definition.phi.has_value()
                      ? ordered_json(Finite(*definition.phi, "phi"))
                      : ordered_json(nullptr)},
          {"axis", std::move(axis)},
          {"matrix2", definition.matrix2.has_value()
                          ? MatrixJson(*definition.matrix2)
                          : ordered_json(nullptr)},
          {"matrix4", definition.matrix4.has_value()
                          ? MatrixJson(*definition.matrix4)
                          : ordered_json(nullptr)}};
}

struct OneSiteResolution {
  Matrix2 matrix;
  ordered_json parameters;
};

OneSiteResolution ResolveOne(const GateDefinition &definition) {
  ValidateGateDefinition(definition, 1);
  if (definition.name == "I2") {
    return {MakeIdentity2(), ordered_json::object()};
  }
  if (definition.name == "X") return {MakeX(), ordered_json::object()};
  if (definition.name == "Y") return {MakeY(), ordered_json::object()};
  if (definition.name == "Z") return {MakeZ(), ordered_json::object()};
  if (definition.name == "H") return {MakeH(), ordered_json::object()};
  if (definition.name == "S") return {MakeS(), ordered_json::object()};
  if (definition.name == "T") return {MakeT(), ordered_json::object()};
  if (definition.name == "sqrtX") {
    return {MakeSqrtX(), ordered_json::object()};
  }
  if (definition.name == "sqrtY") {
    return {MakeSqrtY(), ordered_json::object()};
  }
  if (definition.name == "sqrtW") {
    return {MakeSqrtW(), ordered_json::object()};
  }
  if (definition.name == "explicit_2x2") {
    return {*definition.matrix2, ordered_json::object()};
  }

  std::array<double, 3> axis{};
  if (definition.name == "Rx") axis = {1.0, 0.0, 0.0};
  if (definition.name == "Ry") axis = {0.0, 1.0, 0.0};
  if (definition.name == "Rz") axis = {0.0, 0.0, 1.0};
  if (definition.name == "Rn") axis = NormalizedAxis(definition);
  const double theta = Finite(*definition.theta, definition.name + ".theta");
  ordered_json parameters{{"theta", theta}};
  if (definition.name == "Rn") {
    parameters["axis"] = ordered_json::array({axis[0], axis[1], axis[2]});
  }
  return {MakeRotation(axis, theta), std::move(parameters)};
}

struct TwoSiteResolution {
  Matrix4 matrix;
  ordered_json parameters;
};

TwoSiteResolution ResolveTwo(const GateDefinition &definition) {
  ValidateGateDefinition(definition, 2);
  if (definition.name == "I4") {
    return {MakeIdentity4(), ordered_json::object()};
  }
  if (definition.name == "CZ") return {MakeCZ(), ordered_json::object()};
  if (definition.name == "CNOT") return {MakeCNOT(), ordered_json::object()};
  if (definition.name == "SWAP") {
    return {MakeSWAP(), ordered_json::object()};
  }
  if (definition.name == "iSWAP") {
    return {MakeISwap(), ordered_json::object()};
  }
  if (definition.name == "explicit_4x4") {
    return {*definition.matrix4, ordered_json::object()};
  }
  const double theta = Finite(*definition.theta, "fSim.theta");
  const double phi = Finite(*definition.phi, "fSim.phi");
  return {MakeFSim(theta, phi), {{"theta", theta}, {"phi", phi}}};
}

std::uint64_t Fnv1a64(const std::string &bytes) noexcept {
  std::uint64_t hash = 14695981039346656037ULL;
  for (const unsigned char byte : bytes) {
    hash = (hash ^ byte) * 1099511628211ULL;
  }
  return hash;
}

std::uint64_t SplitMix64Finalize(std::uint64_t value) noexcept {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31U);
}

ordered_json AugmentReceipt(ordered_json receipt,
                            const GateDefinition &definition) {
  if (!receipt.is_object()) Invalid("resolution receipt must be an object");
  receipt["resolver_version"] = kStage6GateResolverVersion;
  receipt["definition_name"] = definition.name;
  return receipt;
}

}  // namespace

void ValidateGateDefinition(const GateDefinition &definition,
                            std::size_t arity) {
  if (arity != 1 && arity != 2) Invalid("gate arity must be one or two");
  if (definition.name.empty() || definition.name == "I") {
    Invalid("gate name must be nonempty and dimensioned");
  }

  if (arity == 1) {
    if (definition.name == "I2" || definition.name == "X" ||
        definition.name == "Y" || definition.name == "Z" ||
        definition.name == "H" || definition.name == "S" ||
        definition.name == "T" || definition.name == "sqrtX" ||
        definition.name == "sqrtY" || definition.name == "sqrtW") {
      RequireNoThetaPhiAxisOrMatrix(definition);
      return;
    }
    if (definition.name == "Rx" || definition.name == "Ry" ||
        definition.name == "Rz") {
      RequireThetaOnly(definition);
      return;
    }
    if (definition.name == "Rn") {
      (void)NormalizedAxis(definition);
      return;
    }
    if (definition.name == "explicit_2x2") {
      if (!definition.matrix2.has_value() || definition.theta.has_value() ||
          definition.phi.has_value() || definition.axis.has_value() ||
          definition.matrix4.has_value()) {
        Invalid("explicit_2x2 requires only one 2x2 matrix");
      }
      ValidateFinite(*definition.matrix2, "explicit_2x2");
      ValidateUnitary(*definition.matrix2, 1e-12);
      return;
    }
    Invalid("unsupported one-site gate " + definition.name);
  }

  if (definition.name == "I4" || definition.name == "CZ" ||
      definition.name == "CNOT" || definition.name == "SWAP" ||
      definition.name == "iSWAP") {
    RequireNoThetaPhiAxisOrMatrix(definition);
    return;
  }
  if (definition.name == "fSim") {
    if (!definition.theta.has_value() || !definition.phi.has_value() ||
        definition.axis.has_value() || definition.matrix2.has_value() ||
        definition.matrix4.has_value()) {
      Invalid("fSim requires only theta and phi");
    }
    (void)Finite(*definition.theta, "fSim.theta");
    (void)Finite(*definition.phi, "fSim.phi");
    return;
  }
  if (definition.name == "explicit_4x4") {
    if (!definition.matrix4.has_value() || definition.theta.has_value() ||
        definition.phi.has_value() || definition.axis.has_value() ||
        definition.matrix2.has_value()) {
      Invalid("explicit_4x4 requires only one 4x4 matrix");
    }
    ValidateFinite(*definition.matrix4, "explicit_4x4");
    ValidateUnitary(*definition.matrix4, 1e-12);
    return;
  }
  Invalid("unsupported two-site gate " + definition.name);
}

ResolvedOneSiteGate ResolveOneSiteGate(
    const GateDefinition &definition, std::string gate_id, std::size_t site,
    ordered_json receipt) {
  if (gate_id.empty()) Invalid("one-site gate_id must be nonempty");
  OneSiteResolution resolved = ResolveOne(definition);
  return {std::move(gate_id), site, definition.name,
          std::move(resolved.parameters), resolved.matrix,
          AugmentReceipt(std::move(receipt), definition)};
}

ResolvedTwoSiteGate ResolveTwoSiteGate(
    const GateDefinition &definition, std::string gate_id, OrderedEdge sites,
    ordered_json receipt) {
  if (gate_id.empty()) Invalid("two-site gate_id must be nonempty");
  if (sites.first == sites.second) Invalid("two-site gate cannot be a self-edge");
  TwoSiteResolution resolved = ResolveTwo(definition);
  return {std::move(gate_id), sites, definition.name,
          std::move(resolved.parameters), resolved.matrix,
          AugmentReceipt(std::move(receipt), definition)};
}

std::string ComputeGateCatalogFingerprint(
    const SeededCatalogPolicy &policy, std::size_t arity) {
  if (policy.policy_version != kFiniteCatalogPolicyVersion) {
    Invalid("seeded catalog policy version is unsupported");
  }
  if (policy.catalog.empty()) Invalid("seeded catalog must be nonempty");
  ordered_json definitions = ordered_json::array();
  for (const GateDefinition &definition : policy.catalog) {
    ValidateGateDefinition(definition, arity);
    definitions.push_back(GateDefinitionJson(definition));
  }
  const ordered_json canonical{{"policy_version", policy.policy_version},
                               {"arity", arity},
                               {"definitions", std::move(definitions)}};
  const std::string bytes = canonical.dump();
  return Sha256Hex(ComputeSha256(
      reinterpret_cast<const std::uint8_t *>(bytes.data()), bytes.size()));
}

std::size_t SelectCatalogIndex(const SeededCatalogPolicy &policy,
                               const GateResolutionContext &context,
                               std::size_t arity) {
  if (context.layer_id.empty() || context.location_id.empty() ||
      context.purpose.empty()) {
    Invalid("catalog selection domain fields must be nonempty");
  }
  const std::string catalog_hash =
      ComputeGateCatalogFingerprint(policy, arity);
  const ordered_json key{{"domain", "sam.stage6.catalog-selection.v1"},
                         {"policy_version", policy.policy_version},
                         {"catalog_sha256", catalog_hash},
                         {"master_seed", context.master_seed},
                         {"circuit_instance", context.circuit_instance},
                         {"arity", arity},
                         {"layer_id", context.layer_id},
                         {"location_id", context.location_id},
                         {"purpose", context.purpose}};
  const std::uint64_t draw = SplitMix64Finalize(Fnv1a64(key.dump()));
  return static_cast<std::size_t>(draw % policy.catalog.size());
}

}  // namespace sam
