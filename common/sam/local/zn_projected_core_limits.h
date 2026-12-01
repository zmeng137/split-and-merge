#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace sam::local {
namespace zn_lp64 {
using Count=std::uint64_t;
constexpr Count limit=std::numeric_limits<int>::max();
static_assert(std::numeric_limits<int>::digits==31,"ScaLAPACK requires 32-bit integers");

inline bool LayoutFits(std::size_t tile,std::array<std::size_t,2> grid) {
  return tile && tile<=limit && grid[0] && grid[0]<=limit/tile &&
      grid[1] && grid[1]<=limit/tile && grid[0]<=limit/grid[1];
}
// Largest NUMROC share for a zero-origin block-cyclic dimension.
inline Count LargestShare(Count extent,Count tile,Count processes) {
  const Count blocks=extent/tile;
  return blocks/processes*tile+(blocks%processes ? tile : extent%tile);
}
} // namespace zn_lp64

inline bool ZnQrLqShapeFits(std::size_t rows,std::size_t cols,std::size_t tile,
    std::array<std::size_t,2> grid) {
  using namespace zn_lp64;
  if(!LayoutFits(tile,grid)||!rows||!cols||std::max(rows,cols)>limit-tile)return false;
  const Count mp=LargestShare(rows,tile,grid[0]),nq=LargestShare(cols,tile,grid[1]);
  // Zero-origin PZGEQRF/PZGELQF and PZUNGQR/PZUNGLQ compute
  // NB*(MP0+NQ0+NB) in INTEGER even when LWORK=-1.
  return mp*nq<=limit && mp+nq+tile<=limit/tile;
}
inline bool ZnRangeShapeFits(std::size_t m,std::size_t n,std::size_t width,
    std::size_t tile,std::array<std::size_t,2> grid) {
  return width<=std::min(m,n) && ZnQrLqShapeFits(m,width,tile,grid) &&
      ZnQrLqShapeFits(n,width,tile,grid) && ZnQrLqShapeFits(width,n,tile,grid);
}

inline bool ZnProjectedCoreShapeFits(std::size_t width,std::size_t tile,
    std::array<std::size_t,2> grid,bool group) {
  using namespace zn_lp64;
  if(!LayoutFits(tile,grid)||!width||width>limit)return false;
  const Count k=width;
  if(!group){
    // Gatherv/Scatterv counts and displacements are in complex elements.
    // ZGESDD('S') also indexes the conservative RWORK bound in INTEGER.
    return k*k<=limit && 5*k*k+7*k<=limit;
  }
  const Count ranks=Count(grid[0])*grid[1];
  if(ranks<2||k<ranks||1+4*k>limit||!ZnQrLqShapeFits(k,k,tile,grid))return false;
  // PZGESVD('V','V'): bound LWMIN on every member before querying it.
  // INCLUDE both 1-D grids (block size 1) and the actual 2-D layout.
  const Count mp=LargestShare(k,tile,grid[0]),nq=LargestShare(k,tile,grid[1]);
  const Count nb=tile,one_d=(k+ranks-1)/ranks;
  const Count bidiagonal=nb*(mp+nq+1)+nq;
  const Count apply=std::max(nb*(nb-1)/2,(mp+nq)*nb)+nb*nb;
  const Count vectors=k*(2*one_d)+std::max(4*k,apply);
  return 1+2*k+std::max(bidiagonal,vectors)<=limit;
}
} // namespace sam::local
