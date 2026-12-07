#ifndef SAM_MPO_MEASUREMENT_NATIVE_COMPLETE_COLUMN_GEOMETRY_H_
#define SAM_MPO_MEASUREMENT_NATIVE_COMPLETE_COLUMN_GEOMETRY_H_
#include "native_column_lane_partition.h"
#include "native_panel_geometry.h"
#include <array>
#include <tuple>

namespace sam::mpo_measurement::complete_column {
using S=std::size_t;
using Grid=std::array<S,2>;
using lane_partition::Intervals;
struct Topology { S count; Grid grid; };

inline S Tiles(S width,S tile) {return width?1+(width-1)/tile:0;}

inline Topology Choose(S parent,Grid parent_grid,S requested,Grid specified,
    const std::vector<S>& widths,S rows,S tile) {
  if(!parent||!tile||!rows||panel::Multiply(parent_grid[0],parent_grid[1])!=parent||
      bool(specified[0])!=bool(specified[1])||(requested&&parent%requested))
    throw std::invalid_argument("invalid complete-column topology");
  S atoms=0,max_width=0;
  for(S w:widths) {atoms=panel::Add(atoms,Tiles(w,tile));max_width=std::max(max_width,w);}
  if(!atoms)throw std::invalid_argument("complete column has no output");
  S groups=requested;
  if(specified[0]) {
    const S size=panel::Multiply(specified[0],specified[1]);
    if(!size||parent%size||(groups?groups!=parent/size:parent/size>atoms))
      throw std::invalid_argument("complete-column grid incompatible with available teams");
    groups=parent/size;
  }
  if(!groups) {
    groups=std::min(atoms,parent);
    while(parent%groups)--groups;
  }
  if(groups==1) {
    if(specified[0]&&specified!=parent_grid)throw std::invalid_argument("direct complete-column grid differs from parent");
    return {1,parent_grid};
  }
  if(specified[0])return {groups,specified};
  const S size=parent/groups,row_tiles=Tiles(rows,tile),col_tiles=Tiles(max_width,tile);
  Grid best{1,size};
  // Prefer useful BLACS slots, then small maximum local tile counts.
  const auto score=[&](Grid g) {
    const S active=panel::Multiply(std::min(row_tiles,g[0]),std::min(col_tiles,g[1]));
    return std::make_tuple(size-active,std::max(Tiles(row_tiles,g[0]),Tiles(col_tiles,g[1])));
  };
  for(S r=1;r<=size/r;++r)if(size%r==0)
    for(Grid g:{Grid{r,size/r},Grid{size/r,r}})if(score(g)<score(best))best=g;
  return {groups,best};
}

inline std::vector<Intervals> Partition(const Intervals& source,const std::vector<S>& widths,S groups,S tile) {
  if(!groups||!tile)throw std::invalid_argument("invalid complete-column partition");
  S atoms=0,i=0;
  for(S q=0;q<widths.size();++q)if(widths[q]) {
    if(i==source.size()||source[i].right_charge!=q||source[i].first||source[i].width!=widths[q])
      throw std::invalid_argument("incomplete source charge range");
    ++i;atoms=panel::Add(atoms,Tiles(widths[q],tile));
  }
  if(!atoms||i!=source.size())throw std::invalid_argument("unexpected source charge range");
  auto parts=lane_partition::Plan(source,std::min(groups,atoms),tile,true);
  parts.resize(groups); // Explicit, undersubscribed topology retains idle teams.
  std::vector<S> end(widths.size());
  for(const auto& team:parts)for(const auto& v:team) {
    auto& next=end.at(v.right_charge);
    if(v.first!=next||!v.width)throw std::logic_error("incomplete output ownership");
    next=panel::Add(next,v.width);
  }
  if(end!=widths)throw std::logic_error("output ownership does not cover all charges");
  return parts;
}
} // namespace sam::mpo_measurement::complete_column
#endif
