#include "contracts/stage6_experiment.h"

#include "experiment/gate_resolver.h"

#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace sam {
namespace {

[[noreturn]] void Invalid(const std::string &message) {
  throw std::invalid_argument("invalid Stage 6 circuit source: " + message);
}

void ValidatePolicy(const GateAssignmentPolicy &policy, std::size_t arity,
                    std::size_t num_sites, bool *uses_random) {
  if (const auto *explicit_policy =
          std::get_if<ExplicitGatePolicy>(&policy)) {
    if (explicit_policy->default_gate.has_value()) {
      ValidateGateDefinition(*explicit_policy->default_gate, arity);
    }
    if (arity == 1) {
      if (!explicit_policy->two_site_overrides.empty()) {
        Invalid("one-site layer cannot contain two-site overrides");
      }
      std::set<std::size_t> sites;
      for (const OneSiteGateAssignment &assignment :
           explicit_policy->one_site_overrides) {
        if (assignment.site >= num_sites ||
            !sites.insert(assignment.site).second) {
          Invalid("one-site override is out of range or duplicate");
        }
        ValidateGateDefinition(assignment.gate, 1);
      }
    } else {
      if (!explicit_policy->one_site_overrides.empty()) {
        Invalid("entangling layer cannot contain one-site overrides");
      }
      std::set<std::pair<std::size_t, std::size_t>> edges;
      for (const TwoSiteGateAssignment &assignment :
           explicit_policy->two_site_overrides) {
        if (assignment.sites.first >= num_sites ||
            assignment.sites.second >= num_sites ||
            assignment.sites.first == assignment.sites.second ||
            !edges.insert({assignment.sites.first,
                           assignment.sites.second})
                 .second) {
          Invalid("two-site override is invalid or duplicate");
        }
        ValidateGateDefinition(assignment.gate, 2);
      }
    }
    return;
  }

  const auto &random_policy = std::get<SeededCatalogPolicy>(policy);
  if (random_policy.policy_version != kFiniteCatalogPolicyVersion) {
    Invalid("seeded catalog policy version is unsupported");
  }
  if (random_policy.catalog.empty()) {
    Invalid("seeded catalog must be nonempty");
  }
  for (const GateDefinition &definition : random_policy.catalog) {
    ValidateGateDefinition(definition, arity);
  }
  *uses_random = true;
}

void ValidateCustom(const CustomCircuitSource &custom) {
  std::size_t num_sites = 0;
  try {
    num_sites =
        CheckedAlternatingGridGeometry(
            custom.topology.tall_height, custom.topology.width,
            custom.topology.trim_rightmost_bottom)
            .active_site_count;
  } catch (const std::invalid_argument &error) {
    Invalid(error.what());
  }
  if (custom.initial_bitstring.size() != num_sites ||
      custom.initial_bitstring.find_first_not_of("01") != std::string::npos) {
    Invalid("custom initial_bitstring must contain one bit per active site");
  }
  if (custom.layers.empty()) Invalid("custom circuit layers must be nonempty");

  bool uses_random = false;
  std::set<std::string> layer_ids;
  for (const CustomCircuitLayer &layer : custom.layers) {
    if (const auto *singles = std::get_if<CustomOneSiteLayer>(&layer)) {
      if (singles->layer_id.empty() ||
          !layer_ids.insert(singles->layer_id).second) {
        Invalid("custom layer_id must be nonempty and unique");
      }
      ValidatePolicy(singles->policy, 1, num_sites, &uses_random);
    } else {
      const auto &entangling = std::get<CustomEntanglingLayer>(layer);
      if (entangling.layer_id.empty() ||
          !layer_ids.insert(entangling.layer_id).second) {
        Invalid("custom layer_id must be nonempty and unique");
      }
      switch (entangling.pattern) {
        case Pattern::A:
        case Pattern::B:
        case Pattern::C:
        case Pattern::D:
          break;
        default:
          Invalid("custom entangling pattern is outside A-D");
      }
      ValidatePolicy(entangling.policy, 2, num_sites, &uses_random);
    }
  }
  if (uses_random && !custom.master_seed.has_value()) {
    Invalid("master_seed is required by a seeded catalog policy");
  }
}

void ValidateOfficial(const OfficialCircuitSource &official) {
  if (official.source_family.empty() || official.package_path.empty() ||
      official.circuit_class.empty() ||
      official.entangling_variant.empty() || official.instance_id.empty()) {
    Invalid("official source path and selectors must be nonempty");
  }
  if (official.site_count == 0 || official.cycle_count == 0) {
    Invalid("optional official site/cycle selectors must be positive");
  }
}

}  // namespace

void ValidateStage6CircuitSource(const Stage6CircuitSource &source) {
  if (const auto *custom = std::get_if<CustomCircuitSource>(&source)) {
    ValidateCustom(*custom);
    return;
  }
  if (const auto *official = std::get_if<OfficialCircuitSource>(&source)) {
    ValidateOfficial(*official);
    return;
  }
  const auto &direct = std::get<DirectCircuitIrV2Source>(source);
  (void)ValidateCircuitIRObject(direct.circuit_ir);
}

}  // namespace sam
