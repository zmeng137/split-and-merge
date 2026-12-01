#ifndef SAM_CONTRACTS_EXPERIMENT_SPEC_H_
#define SAM_CONTRACTS_EXPERIMENT_SPEC_H_

#include "topology.h"

#include "json.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace sam {

enum class ExperimentMode {
  kAlternatingGridRcs,
  kCustomAbcd,
  kSycamore2019,
  kZuchongzhi3_83q
};

enum class ExperimentSpecErrorCode {
  kInputError,
  kPresetDatasetUnavailable,
  kInternalFault
};

/// Typed contract failure used across parsing and later preset materialization.
class ExperimentSpecError : public std::runtime_error {
 public:
  /// Constructs an error without losing its machine-readable category.
  ExperimentSpecError(ExperimentSpecErrorCode code, const std::string &message);
  /// Returns the stable category for callers that must distinguish failures.
  ExperimentSpecErrorCode code() const noexcept { return code_; }

 private:
  ExperimentSpecErrorCode code_;
};

/// Versioned metadata for a preset whose data package may be unavailable.
struct PresetDescriptor {
  std::string id;
  std::string version;
  std::string pattern_sequence;
  bool materializable = false;
  std::string source_status;
};

/// User geometry for an alternating-height rectangular column layout.
struct GeometrySpec {
  std::size_t tall_column_height = 0;
  std::size_t width = 0;
  std::size_t trim_rightmost_bottom = 0;
};

/// Rank-independent inputs for deterministic gate selection.
struct RandomSpec {
  std::uint64_t master_seed = 0;
  std::uint64_t circuit_instance = 0;
  std::string generator_version;
};

/// Validated built-in or explicit two-site gate definition.
struct TwoSiteGateSpec {
  std::string kind;
  std::optional<double> theta;
  std::optional<double> phi;
  Matrix4 matrix{};
};

struct EdgeGateOverride {
  OrderedEdge sites;
  TwoSiteGateSpec gate;
};

struct CycleEdgeGateOverride {
  std::size_t layer = 0;
  OrderedEdge sites;
  TwoSiteGateSpec gate;
};

struct NumericsSpec {
  std::size_t chi_max = 0;
  double trunc_tol = 0.0;
};

struct ResourceSpec {
  std::string mode;
  std::optional<std::size_t> nodes;
  std::optional<std::size_t> world_ranks;
  std::optional<std::size_t> ranks_per_node;
  std::optional<std::size_t> threads_per_rank;
  std::optional<std::size_t> blas_threads;
  std::optional<std::size_t> progress_threads;
  std::optional<double> hbm_budget_per_rank;
  std::optional<double> ddr_budget_per_rank;
  std::optional<std::array<std::size_t, 2>> svd_process_grid;
};

/// Strictly validated and normalized user intent for one fresh experiment.
struct ExperimentSpec {
  std::string schema;
  ExperimentMode mode = ExperimentMode::kAlternatingGridRcs;
  std::size_t num_sites = 0;
  std::size_t cycles = 0;
  std::vector<Pattern> pattern_sequence;
  std::optional<std::string> initial_state;
  std::optional<GeometrySpec> geometry;
  std::optional<Topology> topology;
  std::optional<PresetDescriptor> preset;
  RandomSpec random;
  std::string one_site_gate_set;
  TwoSiteGateSpec two_site_gate;
  std::array<std::optional<TwoSiteGateSpec>, 4> pattern_gate_overrides;
  std::vector<EdgeGateOverride> edge_overrides;
  std::vector<CycleEdgeGateOverride> cycle_edge_overrides;
  NumericsSpec numerics;
  ResourceSpec resources;
};

/// Parses a strict sam.experiment.v1 object without inspecting the machine.
ExperimentSpec ParseExperimentSpec(const nlohmann::json &input);

}  // namespace sam

#endif  // SAM_CONTRACTS_EXPERIMENT_SPEC_H_
