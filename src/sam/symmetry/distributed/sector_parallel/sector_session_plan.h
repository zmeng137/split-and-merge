#pragma once
namespace sam::platform::detail {
// Kept separate from MPI lifetime management so admission/topology decisions
// can be checked with the actual group and grid planners on any host.
template<class Plan> bool SameSectorSessionTopology(const Plan& a,const Plan& b) {
  return a.count==b.count&&a.starts==b.starts&&a.sizes==b.sizes&&a.grids==b.grids;
}
}
