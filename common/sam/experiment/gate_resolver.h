#ifndef SAM_EXPERIMENT_GATE_RESOLVER_H_
#define SAM_EXPERIMENT_GATE_RESOLVER_H_

#include "contracts/resolved_circuit.h"
#include "contracts/stage6_experiment.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace sam {

inline constexpr char kStage6GateResolverVersion[] =
    "sam-stage6-gate-resolver-v1";

struct GateResolutionContext {
  std::uint64_t master_seed = 0;
  std::uint64_t circuit_instance = 0;
  std::string layer_id;
  std::string location_id;
  std::string purpose;
};

/// Rejects unsupported names, missing/extraneous parameters, and bad matrices.
void ValidateGateDefinition(const GateDefinition &definition,
                            std::size_t arity);

ResolvedOneSiteGate ResolveOneSiteGate(
    const GateDefinition &definition, std::string gate_id, std::size_t site,
    nlohmann::ordered_json receipt);

ResolvedTwoSiteGate ResolveTwoSiteGate(
    const GateDefinition &definition, std::string gate_id, OrderedEdge sites,
    nlohmann::ordered_json receipt);

/// SHA-256 identity of the ordered, semantically validated finite catalog.
std::string ComputeGateCatalogFingerprint(
    const SeededCatalogPolicy &policy, std::size_t arity);

/// Traversal- and rank-independent finite-catalog selection.
std::size_t SelectCatalogIndex(const SeededCatalogPolicy &policy,
                               const GateResolutionContext &context,
                               std::size_t arity);

}  // namespace sam

#endif  // SAM_EXPERIMENT_GATE_RESOLVER_H_
