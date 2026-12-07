#ifndef SAM_LOCAL_SPLIT_FACTOR_ASSEMBLY_H_
#define SAM_LOCAL_SPLIT_FACTOR_ASSEMBLY_H_

#include "mps/local/dense_block_state.h"
#include "linalg/exact_factorization.h"

#include <cstddef>
#include <memory>
#include <optional>

namespace sam::local {

/// Move-only materialization of U, s, and V^H in the block-MPS layout.
class SplitFactorAssembly {
 public:
  SplitFactorAssembly(SplitFactorAssembly &&) noexcept = default;
  SplitFactorAssembly &operator=(SplitFactorAssembly &&) noexcept = default;
  SplitFactorAssembly(const SplitFactorAssembly &) = delete;
  SplitFactorAssembly &operator=(const SplitFactorAssembly &) = delete;

  const DenseBlockTensor &left() const;
  const SchmidtBond &bond() const;
  const DenseBlockTensor &right() const;
  DenseBlockTensor TakeLeft();
  SchmidtBond TakeBond();
  DenseBlockTensor TakeRight();

 private:
  friend SplitFactorAssembly AssembleSplitFactors(
      const DenseBlockTensor &, std::size_t, std::size_t, std::size_t,
      const ExactSvdResult &, const std::shared_ptr<MemoryLedger> &);

  SplitFactorAssembly(DenseBlockTensor left, SchmidtBond bond,
                      DenseBlockTensor right);

  std::optional<DenseBlockTensor> left_;
  std::optional<SchmidtBond> bond_;
  std::optional<DenseBlockTensor> right_;
};

/// Converts factor rows and columns back to the canonical block-MPS index
/// order. It preserves the supplied singular values without normalization.
SplitFactorAssembly AssembleSplitFactors(
    const DenseBlockTensor &source, std::size_t cut,
    std::size_t left_block_id, std::size_t right_block_id,
    const ExactSvdResult &factors,
    const std::shared_ptr<MemoryLedger> &output_ledger);

}  // namespace sam::local

#endif  // SAM_LOCAL_SPLIT_FACTOR_ASSEMBLY_H_
