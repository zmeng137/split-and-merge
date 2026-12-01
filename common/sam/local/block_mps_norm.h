#ifndef SAM_LOCAL_BLOCK_MPS_NORM_H_
#define SAM_LOCAL_BLOCK_MPS_NORM_H_

#include "local/dense_block_state.h"
#include "local/local_gate_kernel.h"

#include <cstddef>

namespace sam::local {

class LayerExecutionTransaction;

/// Absolute and relative tolerances for the final imaginary residual.
struct NumericalPolicy {
  double absolute_tolerance = 1.0e-12;
  double relative_tolerance = 1.0e-10;
};

/// Exact norm contraction result and its reserved environment peak.
struct NormResult {
  double norm2;
  double imaginary_residual;
  std::size_t peak_environment_bytes;
};

/** @brief Move-only authority for contracting one active incomplete layer. */
class TransactionNormPermit final {
 public:
  TransactionNormPermit(TransactionNormPermit &&) noexcept = default;
  TransactionNormPermit &operator=(TransactionNormPermit &&) noexcept = default;
  TransactionNormPermit(const TransactionNormPermit &) = delete;
  TransactionNormPermit &operator=(const TransactionNormPermit &) = delete;

 private:
  friend class LayerExecutionTransaction;
  friend NormResult ComputeNorm2ForPublication(
      const DenseBlockMps &, const TransactionNormPermit &,
      const NumericalPolicy &, std::size_t);

  TransactionNormPermit(const DenseBlockMps *state,
                        std::size_t transaction_id,
                        std::uint64_t revision) noexcept
      : state_(state),
        transaction_id_(transaction_id),
        revision_(revision) {}

  const DenseBlockMps *state_;
  std::size_t transaction_id_;
  std::uint64_t revision_;
};

/**
 * @brief Contracts a complete dense block MPS without modifying it.
 *
 * The contraction retains only adjacent left/right environments. Independent
 * output pairs may execute in parallel, while every pair uses the fixed
 * physical-index, left-index, left-prime-index summation order. The function
 * neither renormalizes nor otherwise mutates @p state.
 */
NormResult ComputeNorm2(const DenseBlockMps &state,
                        NumericalPolicy numerical,
                        KernelExecutionPolicy execution);

/** @brief Contracts an active incomplete layer through transaction authority. */
NormResult ComputeNorm2ForPublication(
    const DenseBlockMps &state, const TransactionNormPermit &permit,
    const NumericalPolicy &numerical, std::size_t threads);

}  // namespace sam::local

#endif  // SAM_LOCAL_BLOCK_MPS_NORM_H_
