#ifndef SAM_EXPERIMENT_IMPORTED_TOPOLOGY_H_
#define SAM_EXPERIMENT_IMPORTED_TOPOLOGY_H_

#include "contracts/topology.h"
#include <algorithm>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>

namespace sam {
struct ImportedEdge {
  Pattern pattern;
  OrderedEdge ordered;
};
using ImportedEdgeIndex = std::map<std::pair<std::size_t,std::size_t>, ImportedEdge>;
inline std::pair<std::size_t,std::size_t> ImportedEdgeKey(std::size_t a, std::size_t b) {
  return {std::min(a,b), std::max(a,b)};
}
inline ImportedEdgeIndex BuildImportedEdgeIndex(const Topology& topology) {
  ValidateTopology(topology);
  ImportedEdgeIndex index;
  for (std::size_t p = 0; p < topology.matchings.size(); ++p)
    for (const auto& edge : topology.matchings[p])
      index.emplace(ImportedEdgeKey(edge.first,edge.second),
                    ImportedEdge{static_cast<Pattern>(p),edge});
  return index;
}
// Both file importers enforce physical adjacency and single-pattern moments here.
inline ImportedEdge ValidateImportedEdge(const ImportedEdgeIndex& index,
    std::size_t first, std::size_t second, std::optional<Pattern>& moment,
    const std::string& format, const std::string& location) {
  const auto found = index.find(ImportedEdgeKey(first,second));
  if (found == index.end())
    throw std::invalid_argument(format + "_NON_NEIGHBOR " + location + ": edge (" +
      std::to_string(first) + "," + std::to_string(second) + ") is absent from the declared topology");
  if (moment && *moment != found->second.pattern)
    throw std::invalid_argument(format + "_MIXED_PATTERN " + location +
                                ": time contains different A/B/C/D matchings");
  moment = found->second.pattern;
  return found->second;
}
}  // namespace sam
#endif
