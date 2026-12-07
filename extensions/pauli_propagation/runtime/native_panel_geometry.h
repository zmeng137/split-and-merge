#ifndef SAM_MPO_MEASUREMENT_NATIVE_PANEL_GEOMETRY_H_
#define SAM_MPO_MEASUREMENT_NATIVE_PANEL_GEOMETRY_H_
#include <cstddef>
#include <limits>
#include <stdexcept>
namespace sam::mpo_measurement::panel {
struct Interval { std::size_t begin,end; };
inline std::size_t Multiply(std::size_t a,std::size_t b) {
  if(b && a>std::numeric_limits<std::size_t>::max()/b) throw std::overflow_error("panel geometry product");
  return a*b;
}
inline std::size_t Add(std::size_t a,std::size_t b) {
  if(a>std::numeric_limits<std::size_t>::max()-b) throw std::overflow_error("panel geometry sum");
  return a+b;
}
inline void Validate(std::size_t tile,std::size_t processes,std::size_t rank) {
  if(!tile||!processes||rank>=processes) throw std::invalid_argument("panel geometry grid");
}
inline std::size_t OwnedPrefix(std::size_t end,std::size_t tile,std::size_t processes,std::size_t rank) {
  Validate(tile,processes,rank);
  const auto blocks=end/tile, extra=blocks%processes;
  return Add(Multiply(Add(blocks/processes,rank<extra?1:0),tile),rank==extra?end%tile:0);
}
inline Interval OwnedInterval(std::size_t first,std::size_t end,std::size_t tile,std::size_t processes,std::size_t rank) {
  if(first>end) throw std::invalid_argument("panel geometry interval");
  return {OwnedPrefix(first,tile,processes,rank),OwnedPrefix(end,tile,processes,rank)};
}
// Both intervals use the same tile and logical process axis. Compare block
// residues directly so the full tile-period need not fit in size_t.
inline bool SameOwners(std::size_t source,std::size_t destination,std::size_t length,
                       std::size_t tile,std::size_t processes) noexcept {
  if(processes==1) return true;
  if((source/tile)%processes!=(destination/tile)%processes) return false;
  const auto source_offset=source%tile,destination_offset=destination%tile;
  // Unequal intra-tile offsets diverge at the first unmatched boundary.
  return source_offset==destination_offset||
      (length<=tile-source_offset&&length<=tile-destination_offset);
}
inline std::size_t Global(std::size_t local,std::size_t tile,std::size_t processes,std::size_t rank) {
  Validate(tile,processes,rank);
  return Add(Multiply(Add(Multiply(local/tile,processes),rank),tile),local%tile);
}
} // namespace sam::mpo_measurement::panel
#endif
