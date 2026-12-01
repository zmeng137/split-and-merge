#ifndef SAM_DISTRIBUTED_WITHIN_BLOCK_GATE_GEOMETRY_H_
#define SAM_DISTRIBUTED_WITHIN_BLOCK_GATE_GEOMETRY_H_

#include "distributed/gate_orbit_geometry.h"

#include <tuple>
#include <vector>

namespace sam::distributed {

struct GateGeometryRoute {
  std::size_t shard_ordinal;
  std::size_t owner;
  std::size_t count;
  std::size_t first_position;
  std::size_t first_basis;
};

struct GateGeometryPanel {
  std::size_t active_groups = 0;
  std::size_t outputs = 0;
  std::vector<GateGeometryRoute> routes;
};

/// Immutable shard-level gate routing index. Reused across all panel sizes.
/// A route preserves the old first-use (position, input basis) ordering.
class WithinBlockGateGeometry final {
 public:
  WithinBlockGateGeometry(const std::vector<LogicalTensorShard> &manifest,
                          std::size_t block, const GateOrbitGeometry &orbit)
      : manifest_(manifest), orbit_(orbit) {
    shards_.reserve(static_cast<std::size_t>(std::count_if(manifest.begin(), manifest.end(),
        [block](const auto &shard) { return shard.block_id() == block; })));
    for (std::size_t ordinal = 0; ordinal < manifest.size(); ++ordinal) {
      if (manifest[ordinal].block_id() != block) continue;
      Shard shard{ordinal, manifest[ordinal].owner_rank(), {}, {}, 0};
      for (std::size_t basis = 0; basis < orbit_.basis_count(); ++basis)
        shard.bases[basis] = orbit_.Project(manifest[ordinal].logical_range(), basis);
      std::array<GateOrbitInterval, 4> intervals{};
      for (std::size_t basis = 0; basis < orbit_.basis_count(); ++basis)
        intervals[basis] = shard.bases[basis][1];
      // There are at most four bases. A bounded insertion sort also keeps the
      // fixed-array bounds visible to optimized builds with array diagnostics.
      for (std::size_t basis = 1; basis < intervals.size(); ++basis)
        for (std::size_t i = basis; i != 0 &&
             std::tie(intervals[i].begin, intervals[i].end) <
                 std::tie(intervals[i - 1].begin, intervals[i - 1].end); --i)
          std::swap(intervals[i], intervals[i - 1]);
      for (std::size_t basis = 0; basis < intervals.size(); ++basis) {
        const auto interval = intervals[basis];
        if (interval.size() == 0) continue;
        if (shard.active_count != 0 &&
            interval.begin <= shard.active[shard.active_count - 1][1].end) {
          auto &end = shard.active[shard.active_count - 1][1].end;
          end = std::max(end, interval.end);
        } else {
          shard.active[shard.active_count] = shard.bases[0];
          shard.active[shard.active_count++][1] = interval;
        }
      }
      shards_.push_back(shard);
    }
  }

  std::size_t StorageBytes() const {
    return local::CheckedAdd({sizeof(*this),
        local::CheckedMultiply({shards_.capacity(), sizeof(Shard)})});
  }

  std::size_t PanelStorageBytes() const {
    return local::CheckedAdd({sizeof(GateGeometryPanel),
        local::CheckedMultiply({shards_.size(), sizeof(GateGeometryRoute)})});
  }

  bool FullyLocal() const {
    for (const auto &destination : shards_)
      for (const auto &source : shards_) {
        if (destination.owner == source.owner) continue;
        for (std::size_t active = 0; active < destination.active_count; ++active)
          for (std::size_t basis = 0; basis < orbit_.basis_count(); ++basis)
            if (orbit_.Count(IntersectGateOrbit(destination.active[active], source.bases[basis]),
                             0, orbit_.group_count()) != 0) return false;
      }
    return true;
  }

  GateGeometryPanel SpectatorPanel(std::size_t ordinal, std::size_t begin,
                                   std::size_t count) const {
    const auto &destination = Find(ordinal);
    GateGeometryPanel result;
    for (std::size_t active = 0; active < destination.active_count; ++active)
      result.active_groups = local::CheckedAdd({result.active_groups,
          orbit_.Count(destination.active[active], begin, count)});
    if (result.active_groups == 0) return result;
    result.routes.reserve(shards_.size());
    for (std::size_t basis = 0; basis < orbit_.basis_count(); ++basis)
      result.outputs = local::CheckedAdd({result.outputs,
          orbit_.Count(destination.bases[basis], begin, count)});
    for (const auto &source : shards_) {
      GateGeometryRoute route{source.ordinal, source.owner, 0, 0, 0};
      for (std::size_t active = 0; active < destination.active_count; ++active)
        for (std::size_t basis = 0; basis < orbit_.basis_count(); ++basis) {
          const auto box = IntersectGateOrbit(destination.active[active], source.bases[basis]);
          const auto elements = orbit_.Count(box, begin, count);
          if (elements == 0) continue;
          Accumulate(&route, elements, orbit_.First(box, begin, count), basis);
        }
      if (route.count != 0) result.routes.push_back(route);
    }
    SortRoutes(&result.routes);
    return result;
  }

  // The shard owning basis zero owns computation for precisely these orbits.
  GateGeometryPanel SharedGather(std::size_t ordinal, std::size_t begin,
                                 std::size_t count, std::size_t anchor = 0) const {
    if (anchor >= orbit_.basis_count()) throw local::InternalFault("invalid shared gate anchor");
    const auto &leader = Find(ordinal);
    GateGeometryPanel result;
    result.active_groups = orbit_.Count(leader.bases[anchor], begin, count);
    if (result.active_groups == 0) return result;
    result.routes.reserve(shards_.size());
    for (const auto &source : shards_) {
      GateGeometryRoute route{source.ordinal, source.owner, 0, 0, 0};
      for (std::size_t basis = 0; basis < orbit_.basis_count(); ++basis) {
        const auto box = IntersectGateOrbit(leader.bases[anchor], source.bases[basis]);
        const auto n = orbit_.Count(box, begin, count);
        if (source.ordinal == ordinal) result.outputs = local::CheckedAdd({result.outputs,n});
        if (n) Accumulate(&route,n,orbit_.First(box,begin,count),basis);
      }
      if (route.count) result.routes.push_back(route);
    }
    SortRoutes(&result.routes);
    return result;
  }

  std::size_t SharedOutputs(std::size_t leader, std::size_t destination,
                            std::size_t begin, std::size_t count, std::size_t anchor = 0) const {
    std::size_t result = 0;
    for (std::size_t basis = 0; basis < orbit_.basis_count(); ++basis)
      result = local::CheckedAdd({result, orbit_.Count(IntersectGateOrbit(
          Find(leader).bases[anchor], Find(destination).bases[basis]), begin, count)});
    return result;
  }

  // Only different bases of the same orbit must have distinct ranks. A rank
  // may own many shards on disjoint spectator orbits. With this property every
  // anchor has basis_count - 1 remote inputs and outputs, so rotating it cannot
  // increase payload bytes. Check both within-shard and cross-shard conflicts.
  bool SeparateBasisOwners() const {
    for (std::size_t i = 0; i < shards_.size(); ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        if (shards_[i].owner != shards_[j].owner) continue;
        for (std::size_t a = 0; a < orbit_.basis_count(); ++a)
          for (std::size_t b = 0; b < orbit_.basis_count(); ++b) {
            if (a == b || (i == j && b < a)) continue;
            if (orbit_.Count(IntersectGateOrbit(shards_[i].bases[a],shards_[j].bases[b]),
                             0,orbit_.group_count())) return false;
          }
      }
    }
    return true;
  }

  bool SharedInputProfitable() const {
    std::size_t old_remote = 0, gathered_remote = 0;
    for (const auto &destination : shards_) {
      for (const auto &r : SpectatorPanel(destination.ordinal,0,orbit_.group_count()).routes)
        if (r.owner != destination.owner) old_remote = local::CheckedAdd({old_remote,r.count});
      for (const auto &r : SharedGather(destination.ordinal,0,orbit_.group_count()).routes)
        if (r.owner != destination.owner) gathered_remote = local::CheckedAdd({gathered_remote,r.count});
    }
    // Scatter mirrors the gathered coordinate ownership. One/two-consumer
    // cases may be unprofitable and retain the original destination path.
    return local::CheckedMultiply({gathered_remote,std::size_t{2}}) < old_remote;
  }

  GateGeometryPanel OutputPanel(std::size_t ordinal, std::size_t begin,
                                std::size_t count) const {
    const auto &destination = Find(ordinal);
    const auto &range = manifest_[ordinal].logical_range();
    GateGeometryPanel result;
    result.routes.reserve(shards_.size());
    result.outputs = count;
    for (const auto &source : shards_) {
      GateGeometryRoute route{source.ordinal, source.owner, 0, 0, 0};
      for (std::size_t output = 0; output < orbit_.basis_count(); ++output)
        for (std::size_t input = 0; input < orbit_.basis_count(); ++input) {
          const auto box = IntersectGateOrbit(destination.bases[output], source.bases[input]);
          const auto elements = orbit_.CountOutputs(box, output, range, begin, count);
          if (elements == 0) continue;
          std::size_t lo = begin, hi = local::CheckedAdd({begin, count}) - 1;
          while (lo < hi) {
            const auto mid = lo + (hi - lo) / 2;
            if (orbit_.CountOutputs(box, output, range, begin, mid - begin + 1) != 0)
              hi = mid;
            else lo = mid + 1;
          }
          Accumulate(&route, elements, lo, input);
        }
      if (route.count != 0) result.routes.push_back(route);
    }
    SortRoutes(&result.routes);
    return result;
  }

 private:
  struct Shard {
    std::size_t ordinal, owner;
    std::array<GateOrbitBox, 4> bases, active;
    std::size_t active_count;
  };
  const Shard &Find(std::size_t ordinal) const {
    const auto found = std::lower_bound(shards_.begin(), shards_.end(), ordinal,
        [](const auto &shard, std::size_t value) { return shard.ordinal < value; });
    if (found == shards_.end() || found->ordinal != ordinal)
      throw local::InternalFault("gate geometry destination is not in block");
    return *found;
  }
  static void Accumulate(GateGeometryRoute *route, std::size_t count,
                          std::size_t position, std::size_t basis) {
    if (route->count == 0 || std::tie(position, basis) <
        std::tie(route->first_position, route->first_basis)) {
      route->first_position = position;
      route->first_basis = basis;
    }
    route->count = local::CheckedAdd({route->count, count});
  }
  static void SortRoutes(std::vector<GateGeometryRoute> *routes) {
    std::sort(routes->begin(), routes->end(), [](const auto &a, const auto &b) {
      return std::tie(a.first_position, a.first_basis) <
             std::tie(b.first_position, b.first_basis);
    });
  }
  const std::vector<LogicalTensorShard> &manifest_;
  GateOrbitGeometry orbit_;
  std::vector<Shard> shards_;
};

}  // namespace sam::distributed
#endif  // SAM_DISTRIBUTED_WITHIN_BLOCK_GATE_GEOMETRY_H_
