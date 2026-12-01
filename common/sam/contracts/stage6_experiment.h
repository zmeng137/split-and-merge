#ifndef SAM_CONTRACTS_STAGE6_EXPERIMENT_H_
#define SAM_CONTRACTS_STAGE6_EXPERIMENT_H_

#include "circuit_ir.h"
#include "sam_types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace sam {

inline constexpr char kFiniteCatalogPolicyVersion[] =
    "finite-catalog-v1";

struct CustomTopologySpec {
  std::size_t tall_height = 0;
  std::size_t width = 0;
  std::size_t trim_rightmost_bottom = 0;
};

/// One symbolic or explicit matrix gate definition before normalization.
struct GateDefinition {
  std::string name;
  std::optional<double> theta;
  std::optional<double> phi;
  std::optional<std::array<double, 3>> axis;
  std::optional<Matrix2> matrix2;
  std::optional<Matrix4> matrix4;
};

struct OneSiteGateAssignment {
  std::size_t site = 0;
  GateDefinition gate;
};

struct TwoSiteGateAssignment {
  OrderedEdge sites{0, 0};
  GateDefinition gate;
};

struct ExplicitGatePolicy {
  std::optional<GateDefinition> default_gate;
  std::vector<OneSiteGateAssignment> one_site_overrides;
  std::vector<TwoSiteGateAssignment> two_site_overrides;
};

struct SeededCatalogPolicy {
  std::string policy_version;
  std::vector<GateDefinition> catalog;
};

using GateAssignmentPolicy =
    std::variant<ExplicitGatePolicy, SeededCatalogPolicy>;

struct CustomOneSiteLayer {
  std::string layer_id;
  GateAssignmentPolicy policy;
};

struct CustomEntanglingLayer {
  std::string layer_id;
  Pattern pattern = Pattern::A;
  GateAssignmentPolicy policy;
};

using CustomCircuitLayer =
    std::variant<CustomOneSiteLayer, CustomEntanglingLayer>;

struct CustomCircuitSource {
  CustomTopologySpec topology;
  std::string initial_bitstring;
  std::vector<CustomCircuitLayer> layers;
  std::optional<std::uint64_t> master_seed;
  std::uint64_t circuit_instance = 0;
};

struct OfficialCircuitSource {
  std::string source_family;
  std::filesystem::path package_path;
  std::string circuit_class;
  std::string entangling_variant;
  std::string instance_id;
  std::optional<std::size_t> site_count;
  std::optional<std::size_t> cycle_count;
};

struct DirectCircuitIrV2Source {
  CircuitIR circuit_ir;
};

using Stage6CircuitSource =
    std::variant<CustomCircuitSource, OfficialCircuitSource,
                 DirectCircuitIrV2Source>;

/// Validates source-level semantics that do not require official package I/O.
void ValidateStage6CircuitSource(const Stage6CircuitSource &source);

}  // namespace sam

#endif  // SAM_CONTRACTS_STAGE6_EXPERIMENT_H_
