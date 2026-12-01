#include "contracts/topology.h"

#include <map>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace sam {
namespace {

using CoordinateKey = std::pair<std::size_t, std::size_t>;
using EdgeKey = std::pair<std::size_t, std::size_t>;

std::size_t CheckedAdd(std::size_t left, std::size_t right,
                       const char *context) {
  if (right > std::numeric_limits<std::size_t>::max() - left) {
    throw std::invalid_argument(std::string(context) + " overflows size_t");
  }
  return left + right;
}

std::size_t CheckedMultiply(std::size_t left, std::size_t right,
                            const char *context) {
  if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
    throw std::invalid_argument(std::string(context) + " overflows size_t");
  }
  return left * right;
}

std::size_t PatternIndex(Pattern pattern) {
  switch (pattern) {
    case Pattern::A:
      return 0;
    case Pattern::B:
      return 1;
    case Pattern::C:
      return 2;
    case Pattern::D:
      return 3;
  }
  throw std::logic_error("unknown pattern");
}

}  // namespace

AlternatingGridGeometrySummary CheckedAlternatingGridGeometry(
    const std::size_t tall_height, const std::size_t width,
    const std::size_t trim_rightmost_bottom) {
  if (tall_height < 2 || width == 0) {
    throw std::invalid_argument(
        "alternating grid requires tall_height >= 2 and width >= 1");
  }

  const std::size_t column_pairs = width / 2;
  const std::size_t even_columns =
      CheckedAdd(column_pairs, width % 2, "even-column count");
  const std::size_t odd_columns = column_pairs;
  const std::size_t even_sites =
      CheckedMultiply(even_columns, tall_height, "even-column site count");
  const std::size_t odd_sites = CheckedMultiply(
      odd_columns, tall_height - 1, "odd-column site count");
  const std::size_t untrimmed_site_count =
      CheckedAdd(even_sites, odd_sites, "alternating-grid site count");
  if (untrimmed_site_count > kMaxTopologySites) {
    throw std::invalid_argument("alternating grid exceeds kMaxTopologySites");
  }

  const std::size_t rightmost_column_height =
      tall_height - ((width - 1) % 2);
  if (trim_rightmost_bottom >= rightmost_column_height) {
    throw std::invalid_argument(
        "trim_rightmost_bottom must be smaller than rightmost height");
  }
  return {untrimmed_site_count, rightmost_column_height,
          untrimmed_site_count - trim_rightmost_bottom};
}

Topology BuildAlternatingGridTopology(std::size_t tall_height,
                                      std::size_t width) {
  const AlternatingGridGeometrySummary geometry =
      CheckedAlternatingGridGeometry(tall_height, width, 0);

  Topology topology;
  topology.coordinates.reserve(geometry.untrimmed_site_count);
  std::map<CoordinateKey, std::size_t> coordinate_to_site;
  for (std::size_t row = 0; row < tall_height; ++row) {
    for (std::size_t column = 0; column < width; ++column) {
      const std::size_t column_height = tall_height - (column % 2);
      if (row >= column_height) {
        continue;
      }
      const std::size_t site = topology.coordinates.size();
      topology.coordinates.push_back({site, column, row});
      coordinate_to_site.emplace(CoordinateKey{column, row}, site);
    }
  }
  topology.num_sites = topology.coordinates.size();
  if (topology.num_sites != geometry.untrimmed_site_count) {
    throw std::logic_error("alternating-grid site precomputation mismatch");
  }

  const auto add_if_present = [&](Pattern pattern, CoordinateKey first,
                                  CoordinateKey second) {
    const auto first_site = coordinate_to_site.find(first);
    const auto second_site = coordinate_to_site.find(second);
    if (first_site == coordinate_to_site.end() ||
        second_site == coordinate_to_site.end()) {
      return;
    }
    topology.matchings[PatternIndex(pattern)].push_back(
        {first_site->second, second_site->second});
  };

  // Generate every physical edge in coordinates. Row-major traversal pins the
  // public ordering without ever inferring adjacency from integer site IDs.
  for (std::size_t row = 0; row < tall_height; ++row) {
    for (std::size_t boundary = 0; boundary < width - 1; boundary += 2) {
      add_if_present(Pattern::A, {boundary, row}, {boundary + 1, row});
      if (row < tall_height - 1) {
        add_if_present(Pattern::B, {boundary, row + 1}, {boundary + 1, row});
      }
    }
  }
  for (std::size_t row = 0; row < tall_height; ++row) {
    for (std::size_t boundary = 1; boundary < width - 1; boundary += 2) {
      add_if_present(Pattern::C, {boundary, row}, {boundary + 1, row});
      if (row < tall_height - 1) {
        add_if_present(Pattern::D, {boundary, row}, {boundary + 1, row + 1});
      }
    }
  }

  for (const auto &matching : topology.matchings) {
    topology.physical_edges.insert(topology.physical_edges.end(),
                                   matching.begin(), matching.end());
  }
  ValidateTopology(topology);
  return topology;
}

Topology BuildTrimmedAlternatingGridTopology(
    const std::size_t tall_height, const std::size_t width,
    const std::size_t trim_rightmost_bottom) {
  const AlternatingGridGeometrySummary geometry =
      CheckedAlternatingGridGeometry(tall_height, width,
                                     trim_rightmost_bottom);
  Topology full = BuildAlternatingGridTopology(tall_height, width);
  const std::size_t rightmost_column = width - 1;
  if (trim_rightmost_bottom == 0) return full;

  const std::size_t first_removed_row =
      geometry.rightmost_column_height - trim_rightmost_bottom;
  std::vector<std::optional<std::size_t>> old_to_new(full.num_sites);
  Topology trimmed;
  trimmed.coordinates.reserve(geometry.active_site_count);
  for (const SiteCoordinate &coordinate : full.coordinates) {
    if (coordinate.column == rightmost_column &&
        coordinate.row >= first_removed_row) {
      continue;
    }
    const std::size_t new_site = trimmed.coordinates.size();
    old_to_new.at(coordinate.site) = new_site;
    trimmed.coordinates.push_back(
        {new_site, coordinate.column, coordinate.row});
  }
  trimmed.num_sites = trimmed.coordinates.size();
  if (trimmed.num_sites != geometry.active_site_count) {
    throw std::logic_error("trimmed-grid site precomputation mismatch");
  }

  for (std::size_t pattern = 0; pattern < full.matchings.size(); ++pattern) {
    for (const OrderedEdge &edge : full.matchings.at(pattern)) {
      if (!old_to_new.at(edge.first).has_value() ||
          !old_to_new.at(edge.second).has_value()) {
        continue;
      }
      trimmed.matchings.at(pattern).push_back(
          {*old_to_new.at(edge.first), *old_to_new.at(edge.second)});
    }
    trimmed.physical_edges.insert(trimmed.physical_edges.end(),
                                  trimmed.matchings.at(pattern).begin(),
                                  trimmed.matchings.at(pattern).end());
  }
  ValidateTopology(trimmed);
  return trimmed;
}

void ValidateTopology(const Topology &topology) {
  if (topology.num_sites == 0) {
    throw std::invalid_argument("topology must contain at least one site");
  }
  if (topology.num_sites > kMaxTopologySites) {
    throw std::invalid_argument("topology exceeds kMaxTopologySites");
  }
  if (topology.coordinates.size() != topology.num_sites) {
    throw std::invalid_argument("coordinate count does not match num_sites");
  }

  std::set<std::size_t> site_ids;
  std::set<CoordinateKey> coordinate_keys;
  for (const SiteCoordinate &coordinate : topology.coordinates) {
    if (coordinate.site >= topology.num_sites ||
        !site_ids.insert(coordinate.site).second) {
      throw std::invalid_argument("site-to-coordinate mapping is not bijective");
    }
    if (!coordinate_keys.insert({coordinate.column, coordinate.row}).second) {
      throw std::invalid_argument("coordinate-to-site mapping is not bijective");
    }
  }

  std::set<EdgeKey> physical_keys;
  for (const OrderedEdge &edge : topology.physical_edges) {
    if (edge.first >= topology.num_sites || edge.second >= topology.num_sites) {
      throw std::invalid_argument("physical edge endpoint is out of range");
    }
    if (edge.first == edge.second) {
      throw std::invalid_argument("physical topology contains a self-edge");
    }
    if (!physical_keys.insert(UndirectedEdgeKey(edge)).second) {
      throw std::invalid_argument("physical topology contains a duplicate edge");
    }
  }

  std::set<EdgeKey> matching_union;
  for (const auto &matching : topology.matchings) {
    std::set<std::size_t> occupied_sites;
    for (const OrderedEdge &edge : matching) {
      if (edge.first >= topology.num_sites || edge.second >= topology.num_sites ||
          edge.first == edge.second) {
        throw std::invalid_argument("matching contains an invalid edge");
      }
      if (!occupied_sites.insert(edge.first).second ||
          !occupied_sites.insert(edge.second).second) {
        throw std::invalid_argument("matching contains a site conflict");
      }
      const EdgeKey key = UndirectedEdgeKey(edge);
      if (physical_keys.count(key) == 0) {
        throw std::invalid_argument("matching contains a nonphysical edge");
      }
      if (!matching_union.insert(key).second) {
        throw std::invalid_argument("physical edge appears in multiple matchings");
      }
    }
  }
  if (matching_union != physical_keys) {
    throw std::invalid_argument(
        "A/B/C/D matchings do not partition the physical edge set");
  }
}

}  // namespace sam
