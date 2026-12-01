#ifndef SAM_DISTRIBUTED_SWAP_PROGRAM_H_
#define SAM_DISTRIBUTED_SWAP_PROGRAM_H_
#include "contracts/torus_ising.h"
#include <cstddef>
#include <string>
#include <vector>

namespace sam::distributed {
using SwapColumns = std::vector<std::size_t>;
using SwapBlocks = std::vector<SwapColumns>;
enum class SwapOperationKind { kInitialize, kMoveCenter, kMerge, kPermute,
                               kSplit, kRX, kZZ, kMeasurement };
enum class SwapAbsorbSide { kLeft, kRight };
struct SwapEdge { std::size_t first{}, second{}; };
struct SwapLayout {
  SwapBlocks columns;
  std::size_t center{};
  // Stored shape upper bounds, including unit open ends. Never replace these
  // by Schmidt-rank bounds: off-center tensors can have redundant stored bonds.
  std::vector<std::size_t> bond_bounds;
  // Independent physical-cut rank upper bounds (saturate at SIZE_MAX).
  std::vector<std::size_t> physical_cut_bounds;
  std::vector<std::size_t> physical_dimensions, tensor_elements_bounds;
  std::size_t total_elements_bound{};
};
struct SwapOperation {
  SwapOperationKind kind{};
  // step is zero-based for gates; measurement step is completed steps (0 initial).
  std::size_t step{}, matching{}, index{}, target_center{};
  SwapColumns columns, left_columns, right_columns;
  SwapAbsorbSide absorb{SwapAbsorbSide::kRight};
  std::vector<SwapEdge> edges;
  double angle{};  // RX exp(-i angle X/2), ZZ exp(-i angle ZZ).
  SwapLayout before, after;
  // QR/LQ/SVD input matrix and structural factor-rank upper bounds; zero otherwise.
  std::size_t matrix_rows_bound{}, matrix_columns_bound{}, factor_rank_bound{};
};
struct SwapProgram {
  torus::TorusIsingSpec spec;
  SwapLayout initial_layout;
  std::vector<SwapOperation> operations;
  std::size_t max_block_columns{}, split_count{}, merge_count{}, permute_count{},
      center_shift_count{}, zz_batch_count{}, max_tensor_elements_bound{},
      max_total_elements_bound{};
  std::string fingerprint;
};
// Metadata only. Grouped mode uses two ordered partitions covering all columns;
// automatic_route generates its initial blocks and subsequent routing internally.
// Public column labels are one-based; physical logical sites are zero-based,
// column-major. Physical-axis bit convention is the TorusIsingSpec convention.
SwapProgram CompileSwapProgram(const torus::TorusIsingSpec& spec);
// Separate frontend schema prevents selecting the cyclic-ring adapter.
torus::TorusIsingSpec ParseSwapIsingSpec(const torus::Json& input);
torus::Json SwapSpecToJson(const torus::TorusIsingSpec& spec);
torus::Json ToCanonicalJson(const SwapProgram& program);
// Deterministic rebuild, including scientific input and every shape/operation.
void ValidateSwapProgram(const SwapProgram& program);
SwapProgram ParseAuthenticatedSwapProgram(const torus::Json& saved);
// Read supplied transitions and content identity without selecting/rebuilding a route.
SwapProgram DecodeSwapProgramStructure(const torus::Json& saved);
torus::Json SwapProgramStructureToJson(const SwapProgram& program);
}  // namespace sam::distributed
#endif
