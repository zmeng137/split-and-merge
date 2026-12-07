#ifndef SAM_LINGSHENG_RESOURCE_PLAN_H_
#define SAM_LINGSHENG_RESOURCE_PLAN_H_

#include <cstdint>
#include <array>
#include <string>
#include <vector>

namespace sam::lingsheng {

/** Deployment profile; ranks is the total operator communicator size. */
struct NrtProfile {
  std::uint64_t upper_shape_size = 0;
  std::uint64_t nodes = 0, ranks = 0, threads = 0;
  std::uint64_t process_rows = 0, process_cols = 0;
  // An empty provenance denotes an unmeasured deployment heuristic. Timing
  // comparisons require the exact reference axes, never the tier upper bound.
  std::string provenance = {};
  std::uint64_t measured_m = 0, measured_n = 0, measured_k = 0;
  double measured_seconds = 0;
  std::uint64_t tile = 0;
};

/** Explicit byte ceilings. Workspace is an estimate requiring backend queries. */
struct PlatformBudget {
  std::uint64_t node_cpus = 0, node_memory_bytes = 0;
  std::uint64_t rank_memory_bytes = 0;
  std::uint64_t runtime_guard_bytes = 0, communication_guard_bytes = 0;
  std::uint64_t workspace_guard_bytes = 0, auxiliary_threads = 0;
  double headroom_fraction = 0.2;
  std::uint64_t max_tile = 128;
  std::uint64_t max_matrix_dimension = 2147483647;
  // Legacy serialized metadata only; no aspect-ratio admission limit.
  // Keep the field/default for compatibility with existing deployment/plan JSON.
  double max_aspect_ratio = 4.0;
  bool empty_tiles_qualified = false;
  // Optional workload, independent of the deployment memory ceiling.
  bool performance_profile_enabled = false;
  // Zero means absent in a legacy deployment; explicit capacities are positive.
  std::uint64_t performance_profile_interval_capacity = 0;
};

enum class MatrixOperation { kSvd, kGemm };

/** Paired matrix axes for one operation; SVD has k == 0. */
struct MatrixShape {
  std::uint64_t m = 0, n = 0, k = 0;
};

/** One operator group executes these shapes sequentially with a common N/R/T.
 * The first shape uses m/n/k; subsequent shapes retain their paired axes.
 * Every shape has the same operation and uses complex128 scalars.
 */
struct MatrixTask {
  std::uint64_t id = 0;
  MatrixOperation operation = MatrixOperation::kSvd;
  std::uint64_t m = 0, n = 0, k = 0;
  std::uint64_t workspace_guard_bytes = 0;
  std::vector<MatrixShape> subsequent_shapes = {};
  // Live tensor payloads coexist with temporary kernel buffers. This is a
  // static placement reserve; runtime ledgers already count these objects.
  std::uint64_t resident_guard_bytes = 0;
};

/** Return the first shape followed by every subsequent sequential shape. */
std::vector<MatrixShape> MatrixTaskShapes(const MatrixTask& task);
/** Admit actual axes only if they fit together in one listed paired bound. */
bool MatrixTaskAdmitsShape(const MatrixTask& task, std::uint64_t m,
                           std::uint64_t n, std::uint64_t k = 0);

struct RankResidentBound {
  std::uint64_t rank = 0, bytes = 0;
};

/** All tasks in a stage run concurrently; stages run sequentially. */
struct TaskStage {
  std::uint64_t id = 0;
  std::vector<MatrixTask> tasks;
  // Results retained on earlier task owners, including spectator ranks.
  std::vector<RankResidentBound> inherited_resident = {};
};

/** One physical-axis element occupies left * right complex128 values. */
struct MpsBlockBound {
  std::uint64_t id = 0, left = 0, physical = 0, right = 0;
};

/** Canonical tensor lifetimes, evaluated again for every proposed owner grid. */
struct TensorStepBounds {
  std::vector<MpsBlockBound> earlier, outputs;
  std::uint64_t retained_rank = 0;
};
struct TaskTensorBounds {
  std::vector<MpsBlockBound> inputs, final_fragments;
  std::vector<TensorStepBounds> steps;
};
struct ResidentTaskBinding {
  std::uint64_t task_id = 0, owner_id = 0;
  TaskTensorBounds memory;
};
struct ResidentStorageBinding {
  std::uint64_t block_id = 0, owner_id = 0;
  // Opt-in alignment of contiguous physical slabs; 1 preserves old plans.
  std::uint64_t physical_alignment = 1;
};
struct ResidentStageRetention {
  std::uint64_t stage_id = 0;
  // Retained factors stay on the named producer's final, grown rank group.
  std::vector<std::uint64_t> producer_task_ids;
};
/** Version 0 is legacy placement. Version 1 freezes storage and compute owners.
 * The finite allocation cap is external. Zero density/T means derive the
 * common maximum from selected profiles; explicit values may not reduce it.
 */
struct ResidentResourcePolicy {
  std::uint64_t version = 0, maximum_nodes = 0;
  std::uint64_t ranks_per_node = 0, threads_per_rank = 0;
  std::vector<std::uint64_t> owner_ids;
  std::vector<ResidentTaskBinding> task_bindings;
  std::vector<ResidentStorageBinding> storage_bindings;
  std::vector<ResidentStageRetention> stage_retentions;
  bool balanced_outputs = false;
  // Opt-in binary owner and core process grids; absent in frozen legacy plans.
  bool power_of_two_grids = false;
  // Explicit dependency-driven reuse: logical owners may share physical ranks
  // outside concurrent task/gate phases. Storage remains a distinct lease.
  bool operation_reuse = false;
  // Opt-in stable regions: simultaneous live owners never overlap nodes.
  // Generations and immediate merge inputs may coexist within one region.
  bool independent_residency = false;
  // Separate bounded storage contracts from sequential numerical workspaces.
  bool operation_pool = false;
  // Single-host backend: all tensor leases share WORLD; gate waves serialize.
  bool shared_world = false;
  std::vector<std::array<std::uint64_t,2>> storage_conflicts = {};
};

struct NativeLifetimeTensor {
  std::uint64_t lease_id = 0, owner_id = 0;
  MpsBlockBound tensor;
  bool canonical = false;
  std::vector<MatrixShape> stored_shapes = {};
  std::uint64_t stored_tile = 0;
};
/** One reachable lifetime phase. Aliases carry the same lease_id; different
 * phases are mutually exclusive, while the listed tasks run concurrently. */
struct NativeLifetimePhase {
  std::uint64_t id = 0;
  std::string label;
  std::vector<NativeLifetimeTensor> tensors;
  std::vector<std::uint64_t> task_ids, gate_owner_ids;
  // Opt-in split return lifetime: 1=Store(left), 2=Store(right), 3=commit.
  // The operation owns private A/spectrum; phase tensors own destinations.
  // Zero retains the original full-operation accounting and canonical bytes.
  std::uint64_t split_publication = 0;
};
struct NativeResidentMemoryPolicy {
  std::uint64_t version = 0;
  std::uint64_t frame_elements = 4096;
  std::vector<NativeLifetimePhase> phases = {};
  // V2 freezes the per-rank complex-value target for optional local packing.
  // Zero remains the legacy/no-aux default for low-level test configurations.
  std::uint64_t packed_frame_elements = 0;
  // Empty preserves legacy Cartesian-grid accounting. Swap freezes the exact
  // runtime selector contract in serialized resource requests.
  std::string storage_grid_policy = {};
  // Empty keeps legacy task/default tiles. Formal swap persists the monotone
  // finite admission domain; execution may use only a subset of these tiles.
  std::vector<std::uint64_t> admission_tiles = {};
  // Empty preserves legacy rank-and-node admission and canonical bytes.
  // node-total-v1 uses only configured node capacity, with no rank share quota.
  std::string memory_admission_policy = {};
  std::uint64_t world_ranks = 0, moment_workspace_bytes = 0;
};
struct ResourcePlanRequest {
  std::string platform_id, profile_id;
  // Site operators must verify deployment capacities before clearing this gate.
  bool requires_site_configuration = true;
  PlatformBudget budget;
  std::vector<NrtProfile> svd_profiles, gemm_profiles;
  std::vector<TaskStage> stages;
  std::vector<MpsBlockBound> old_blocks, candidate_blocks;
  // Metadata only: explicit matrix shapes always determine full factor storage.
  std::uint64_t retained_chi_max = 0;
  // World operations run separately from group operations, on every world rank.
  std::uint64_t world_temporary_bytes_per_rank = 0;
  ResidentResourcePolicy resident;
  // Legacy plans retain their max-axis GEMM tier. The opt-in cost metric
  // compares mnk and mn+mk+nk to a square tier; memory admission is separate.
  std::string gemm_profile_metric = "max-dimension-v1";
  // Version 1 admits frozen native tensor layouts and full retained allocations.
  // Native query workspace is hard-capped by budget.workspace_guard_bytes.
  NativeResidentMemoryPolicy native_resident_memory;
  // Optional native-v2 resident square-core band; other paths retain legacy.
  // Inclusive range is [first.upper, last.upper].
  // Outside it retain svd_profiles. Frozen indices concatenate legacy + band.
  std::vector<NrtProfile> svd_core_profiles;
  // Opt-in area tiers and memory growth; old frozen plans preserve square-only selection.
  std::string svd_core_profile_metric = "square-only-v1";
  // Explicit opt-in: aspect > 8 uses an area-seeded parent and an independent
  // square short-axis core tier. Legacy callers keep their exact old plans.
  std::string svd_factor_policy = "legacy-v1";
  // Optional provider route; independent of geometry/profile selection.
  std::string svd_wide_route = "native-lq-v1";
  // Independent opt-in for incremental center movement; does not change SVD.
  std::string center_lq_route = "native-lq-v1";
  std::string center_contract_route = "natural-v1";
  std::string resident_tensor_route = "legacy-frame-v1";

};

// Exact checked ceil(sqrt(m*n)); rejects zero dimensions and product overflow.
std::uint64_t CeilSqrtMatrixArea(std::uint64_t m,std::uint64_t n);
bool IndependentRectangularFactorShape(std::uint64_t m,std::uint64_t n);

struct NativeCoreSvdPlan {
  std::uint64_t profile_index = 0, first_node = 0, nodes = 0;
  std::uint64_t threads = 0, process_rows = 0, process_cols = 0, tile = 0;
  std::vector<std::uint64_t> ranks;
  std::uint64_t matrix_factor_bytes_per_rank = 0, workspace_bytes_per_rank = 0;
  std::uint64_t temporary_bytes_per_rank = 0;
  std::string provenance;
};
struct PlannedTask {
  std::uint64_t id = 0, profile_index = 0, first_node = 0, nodes = 0;
  std::uint64_t threads = 0, process_rows = 0, process_cols = 0, tile = 0;
  std::vector<std::uint64_t> ranks;
  // Component maxima can occur at different steps; temporary is max of totals.
  std::uint64_t matrix_factor_bytes_per_rank = 0;
  std::uint64_t redistribution_bytes_per_rank = 0;
  std::uint64_t workspace_bytes_per_rank = 0, temporary_bytes_per_rank = 0;
  bool empty_tiles = false;
  std::uint64_t resident_guard_bytes = 0;
  // Actual GEMM override only; frozen tasks retain their scalar measured tile.
  std::uint64_t matrix_row_tile = 0, matrix_col_tile = 0;
  // Source/Q/back-transform remain on this task; core SVD keeps its selected
  // profile on an ordered subgroup, independent of source-storage growth.
  NativeCoreSvdPlan core_svd = {};
};

struct PlannedStage {
  std::uint64_t id = 0, compute_nodes = 0;
  std::vector<PlannedTask> tasks;
};

/** Select a tile legal for the input and both factors at the actual shape.
 * Empty local tiles require a live tile-1 qualification. This same rule is
 * used by runtime regroup; upper-bound matrix dimensions do not prove it.
 */
std::uint64_t SelectRuntimeMatrixTile(const PlannedTask& task,
    std::uint64_t maximum_tile, std::uint64_t m, std::uint64_t n,
    std::uint64_t k, bool empty_tiles_qualified);

/** Consecutive physical coordinates without slicing bond axes.
 * Each block uses equal non-final tiles, at most one tile per rank; only its
 * final tile may be shorter, matching the persistent MPS bridge contract.
 */
struct MpsSlicePlacement {
  bool candidate = false;
  std::uint64_t block_id = 0, physical_begin = 0, physical_count = 0;
  std::uint64_t rank = 0, bytes = 0;
};

struct PlannedResidentOwner {
  std::uint64_t id = 0, first_node = 0, nodes = 0;
  std::uint64_t threads = 0, process_rows = 0, process_cols = 0;
  std::vector<std::uint64_t> ranks;
};

struct NativeRankMemoryPeak {
  std::uint64_t rank = 0, phase_id = 0;
  std::uint64_t formal_tensor_bytes = 0, operation_bytes = 0;
  std::uint64_t route_bytes = 0, metadata_bytes = 0, workspace_bytes = 0;
  std::uint64_t peak_bytes = 0;
};

struct ResourcePlan {
  std::uint64_t schema_version = 1;
  ResourcePlanRequest request;
  std::uint64_t required_nodes = 0, compute_nodes = 0;
  std::uint64_t ranks_per_node = 0, world_ranks = 0, threads_per_rank = 0;
  // Under node-total-v1 the rank ceiling equals the node ceiling: it is a
  // redundant compatibility bound, not a per-process reservation or quota.
  std::uint64_t rank_memory_ceiling = 0, node_memory_ceiling = 0;
  bool runtime_workspace_validation_required = true;
  std::vector<PlannedStage> stages;
  std::vector<MpsSlicePlacement> mps_slices;
  std::vector<std::uint64_t> rank_peak_bytes, node_peak_bytes;
  std::vector<PlannedResidentOwner> resident_owners;
  std::vector<NativeRankMemoryPeak> native_memory_peaks;
};

/** Build a deterministic complete allocation; throws on invalid/unsupported input.
 * No queue availability or concurrency reduction enters this API.
 */
ResourcePlan BuildResourcePlan(const ResourcePlanRequest& request);
/** Shared conservative byte ceiling for a validated deployment headroom. */
std::uint64_t DeploymentMemoryCeiling(std::uint64_t memory, double headroom);
/** Recompute and validate every derived assignment and memory bound. */
void ValidateResourcePlan(const ResourcePlan& plan);

}  // namespace sam::lingsheng
#endif  // SAM_LINGSHENG_RESOURCE_PLAN_H_
