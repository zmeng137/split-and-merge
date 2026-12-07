#ifndef SAM_CONTRACTS_TORUS_ISING_H_
#define SAM_CONTRACTS_TORUS_ISING_H_
#include "json.hpp"
#include <string>
#include <vector>
namespace sam::torus {
using Json = nlohmann::ordered_json;
struct Grid { std::size_t rows{}, columns{}; };
struct Model { double J{}, h{}; };
struct InitialState { std::string kind; double theta{}; };
struct Numerics { std::size_t chi_max{}; double trunc_tol{}; };
// Public columns are one-based. Internal sites are column-major, zero-based:
// site=(column-1)*rows+(row-1). Within each ordered sites block, site j
// occupies bit j (low-bit-first) of its local physical basis index.
struct Partition {
  std::string name;
  std::vector<std::vector<std::size_t>> columns, sites;
  std::vector<std::size_t> column_to_block, directed_cuts;
};
struct TorusIsingSpec {
  Grid grid; Model model; InitialState initial; Numerics numerics;
  double dt{}; std::size_t steps{};
  std::vector<Partition> partitions;
  // Generated initial pairs are internal metadata in automatic mode.
  bool automatic_route=false;
};
}  // namespace sam::torus
#endif
