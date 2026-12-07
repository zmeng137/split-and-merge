#ifndef SAM_CONTRACTS_TOPOLOGY_H_
#define SAM_CONTRACTS_TOPOLOGY_H_

#include "core/sam_types.h"

#include <array>
#include <cstddef>
#include <vector>

namespace sam {

/// Hard contract limit checked before any topology-sized allocation.
inline constexpr std::size_t kMaxTopologySites = 1000000;

/// Physical sites, directed declarations, and the four disjoint matchings.
struct Topology {
  std::size_t num_sites = 0;
  std::vector<SiteCoordinate> coordinates;
  std::vector<OrderedEdge> physical_edges;
  std::array<std::vector<OrderedEdge>, 4> matchings;
};

/// Checked dimensions shared by alternating-grid validators and builders.
struct AlternatingGridGeometrySummary {
  std::size_t untrimmed_site_count = 0;
  std::size_t rightmost_column_height = 0;
  std::size_t active_site_count = 0;
};

/// Validates alternating-grid dimensions and returns allocation-safe counts.
///
/// The untrimmed materialization must fit `kMaxTopologySites` even when the
/// requested trim would bring the active-site count below that limit.
AlternatingGridGeometrySummary CheckedAlternatingGridGeometry(
    std::size_t tall_height, std::size_t width,
    std::size_t trim_rightmost_bottom);

/// Builds an alternating-height grid using top-to-bottom, left-to-right Z-order.
Topology BuildAlternatingGridTopology(std::size_t tall_height,
                                      std::size_t width);
/// Removes a bottom-contiguous suffix of the rightmost grid column and
/// renumbers all surviving sites and A/B/C/D edges in physical row-major order.
Topology BuildTrimmedAlternatingGridTopology(
    std::size_t tall_height, std::size_t width,
    std::size_t trim_rightmost_bottom);
/// Rejects non-bijective coordinates and any invalid edge partition.
void ValidateTopology(const Topology &topology);

}  // namespace sam

#endif  // SAM_CONTRACTS_TOPOLOGY_H_
