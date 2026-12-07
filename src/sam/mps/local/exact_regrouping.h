#ifndef SAM_LOCAL_EXACT_REGROUPING_H_
#define SAM_LOCAL_EXACT_REGROUPING_H_

#include "mps/local/dense_block_state.h"
#include "linalg/dense_matrix.h"
#include "linalg/exact_factorization.h"
#include "linalg/factorization_planner.h"
#include "mps/local/regrouping_plan.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sam::local {

struct ExactPlannerContext {
  std::size_t workspace_limit;
  FactorizationCapabilities capabilities;
  AnalyticalMachineProfile profile;
};

/// Converts one grouped tensor to the unique split matrix contract.
DenseMatrix BlockToSplitMatrix(const DenseBlockTensor &block,
                               std::size_t cut);

/// Move-only exact split result. Singular values are not renormalized.
class ExactSplitResult {
 public:
  ExactSplitResult(ExactSplitResult &&) noexcept = default;
  ExactSplitResult &operator=(ExactSplitResult &&) noexcept = default;
  ExactSplitResult(const ExactSplitResult &) = delete;
  ExactSplitResult &operator=(const ExactSplitResult &) = delete;

  const DenseBlockTensor &left() const;
  const SchmidtBond &bond() const;
  const DenseBlockTensor &right() const;
  DenseBlockTensor TakeLeft();
  SchmidtBond TakeBond();
  DenseBlockTensor TakeRight();
  ExactFactorizationMethod method() const;
  double reconstruction_residual() const;

 private:

  ExactSplitResult(DenseBlockTensor left, SchmidtBond bond,
                   DenseBlockTensor right, ExactFactorizationMethod method,
                   double reconstruction_residual);

  std::optional<DenseBlockTensor> left_;
  std::optional<SchmidtBond> bond_;
  std::optional<DenseBlockTensor> right_;
  ExactFactorizationMethod method_;
  double reconstruction_residual_;
};

DenseBlockTensor MergeBlocksExact(
    const DenseBlockTensor &left, const SchmidtBond &bond,
    const DenseBlockTensor &right, std::size_t output_block_id,
    const std::shared_ptr<MemoryLedger> &output_ledger);

enum class ExactRegroupingOperation { kCopy, kSplit, kMerge };

struct RegroupingTensorShape {
  std::vector<std::size_t> physical_sites;
  std::size_t chi_left;
  std::size_t chi_right;
  std::size_t block_id;
  std::vector<std::size_t> target_block_ids;
};

/// Numerical provenance for one exact local regrouping operation.
struct RegroupingTraceEntry {
  std::size_t operation_index;
  ExactRegroupingOperation operation;
  std::size_t cut;
  std::size_t matrix_rows;
  std::size_t matrix_columns;
  ExactFactorizationMethod method;
  std::string profile_version;
  std::vector<double> singular_values;
  double reconstruction_residual;
  std::vector<RegroupingTensorShape> inputs;
  std::vector<RegroupingTensorShape> outputs;
  std::size_t bond_rank = 0;
  std::optional<std::size_t> target_block_id;

};

using RegroupingTrace = std::vector<RegroupingTraceEntry>;

}  // namespace sam::local

#endif  // SAM_LOCAL_EXACT_REGROUPING_H_
