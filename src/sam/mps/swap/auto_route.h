#ifndef SAM_DISTRIBUTED_AUTO_ROUTE_H_
#define SAM_DISTRIBUTED_AUTO_ROUTE_H_
#include <cstddef>
#include <vector>
namespace sam::distributed {
using AutoRouteColumns = std::vector<std::size_t>;
using AutoRouteBlocks = std::vector<AutoRouteColumns>;
struct AutoRouteEdge { std::size_t first{}, second{}; };
enum class AutoRouteActionKind { kMoveCenter, kMerge, kPermute, kSplit };
struct AutoRouteAction {
  AutoRouteActionKind kind{};
  std::size_t index{}, target_center{};
  AutoRouteColumns columns, left_columns, right_columns;
  std::vector<std::size_t> ready_edge_ids;
  // Conservative bounds for kSplit; zero on other actions.
  std::size_t matrix_rows_bound{}, matrix_columns_bound{};
};
struct AutoRouteRequest {
  AutoRouteBlocks blocks;
  std::size_t center{};
  std::vector<AutoRouteEdge> pending_edges;
  std::size_t rows{1}, chi{1};
  std::size_t max_search_states{5000}, beam_width{2048};
};
struct AutoRoutePlan {
  std::vector<std::size_t> initial_ready_edge_ids;
  std::vector<AutoRouteAction> actions;
  AutoRouteBlocks final_blocks;
  std::size_t final_center{}, split_count{}, merge_count{}, permute_count{},
      center_shift_count{}, search_states{}, beam_pruned_states{}, max_block_columns{},
      max_matrix_elements_bound{};
  bool used_fallback{}, estimate_saturated{}, search_limit_reached{};
};
// Metadata only. Blocks partition labels 1..N. Output resident width <=2;
// input may include one temporary width3 block, normalized before search.
// Intermediate width <=3. IDs index pending_edges (unique unordered pairs,
// self-pairs allowed). Center and block indices are zero-based. Every merge
// and split is preceded by a center move when necessary. Split absorbs right.
// Shape estimates use chi for both internal bonds, unit open boundaries;
// saturating estimates are diagnostics, never a memory-admission certificate.
AutoRoutePlan PlanAutoRoute(const AutoRouteRequest& request);
}  // namespace sam::distributed
#endif
