#ifndef SAM_DISTRIBUTED_GATE_ROUTE_PACKING_H_
#define SAM_DISTRIBUTED_GATE_ROUTE_PACKING_H_

#include "distributed/gate_orbit_geometry.h"
#include <tuple>

namespace sam::distributed {

/// Conservative stack scratch bound for one active packing call. Includes
/// the orbit value, fixed cursors/projections and scalar/callback bookkeeping.
constexpr std::size_t GateRoutePackingScratchBytes() noexcept {
  return 16 * (sizeof(GateOrbitBox) + 5 * sizeof(std::size_t)) +
      8 * sizeof(GateOrbitBox) + sizeof(GateOrbitGeometry) + 256;
}

/// Fixed-size merge of at most sixteen monotone intersections. Each step emits
/// one payload element; no ownership lookup or scan of another route occurs.
/// The visitor receives (source coordinate, staging offset, packed offset).
template <typename Visitor>
std::size_t VisitGateRoutePacking(const GateOrbitGeometry &orbit,
    const TensorIndexRange &destination, const TensorIndexRange &source,
    bool spectator_major, std::size_t begin, std::size_t count, Visitor &&visitor) {
  struct Cursor {
    GateOrbitBox box{};
    std::size_t input = 0, output = 0, group = 0, end = 0, position = 0;
  };
  std::array<Cursor, 16> cursors{};
  std::array<GateOrbitBox, 4> active{}, sources{};
  std::size_t cursor_count = 0, active_count = 0;
  const auto bases = orbit.basis_count();
  for (std::size_t b = 0; b < bases; ++b) {
    active[b] = orbit.Project(destination, b);
    sources[b] = orbit.Project(source, b);
  }
  const auto output_position = [&](std::size_t g, std::size_t basis) {
    const auto c = orbit.Coordinate(g, basis);
    return ((c[0] - destination.begin()[0]) * destination.extent()[1] +
        c[1] - destination.begin()[1]) * destination.extent()[2] +
        c[2] - destination.begin()[2];
  };
  const auto add = [&](const GateOrbitBox &box, std::size_t input, std::size_t output,
                       std::size_t first, std::size_t end) {
    const auto g = orbit.Next(box, first, end);
    if (g == end) return;
    if (cursor_count == cursors.size()) throw local::InternalFault("gate route cursor capacity exceeded");
    cursors[cursor_count++] = {box, input, output, g, end,
        spectator_major ? g : output_position(g, output)};
  };
  if (spectator_major) {
    if (begin > orbit.group_count() || count > orbit.group_count() - begin)
      throw local::LocalInputError("gate packing group span exceeds tensor");
    // All projections share left/right ranges. Compact their physical union
    // in place so both branches retain just two sets of four projections.
    for (std::size_t b = 1; b < bases; ++b)
      for (std::size_t j = b; j != 0 && active[j][1].begin < active[j-1][1].begin; --j)
        std::swap(active[j], active[j-1]);
    for (std::size_t b = 0; b < bases; ++b) {
      const auto projected = active[b];
      if (projected[1].size() == 0) continue;
      if (active_count && projected[1].begin <= active[active_count-1][1].end)
        active[active_count-1][1].end = std::max(active[active_count-1][1].end, projected[1].end);
      else active[active_count++] = projected;
    }
    for (std::size_t a = 0; a < active_count; ++a)
      for (std::size_t b = 0; b < bases; ++b)
        add(IntersectGateOrbit(active[a], sources[b]), b, 0, begin, begin + count);
  } else {
    if (begin > destination.element_count() || count > destination.element_count() - begin)
      throw local::LocalInputError("gate packing output span exceeds shard");
    for (std::size_t out = 0; out < bases; ++out) {
      const auto first = orbit.OutputBound(destination, begin, out);
      const auto end = orbit.OutputBound(destination, begin + count, out);
      for (std::size_t in = 0; in < bases; ++in)
        add(IntersectGateOrbit(active[out], sources[in]), in, out, first, end);
    }
  }
  std::size_t packed = 0;
  while (true) {
    auto selected = cursor_count;
    for (std::size_t c = 0; c < cursor_count; ++c) {
      if (cursors[c].group == cursors[c].end) continue;
      if (selected == cursor_count ||
          std::tie(cursors[c].position, cursors[c].input) <
              std::tie(cursors[selected].position, cursors[selected].input)) selected = c;
    }
    if (selected == cursor_count) break;
    auto &c = cursors[selected];
    std::size_t ordinal = c.position - begin;
    if (spectator_major) {
      ordinal = 0;
      for (std::size_t a = 0; a < active_count; ++a)
        ordinal = local::CheckedAdd({ordinal, orbit.Count(active[a], begin, c.group - begin)});
    }
    visitor(orbit.Coordinate(c.group, c.input), bases * ordinal + c.input, packed++);
    c.group = orbit.Next(c.box, c.group + 1, c.end);
    if (c.group != c.end) c.position = spectator_major ? c.group : output_position(c.group, c.output);
  }
  return packed;
}

}  // namespace sam::distributed
#endif