#include "local/block_mps_norm.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace sam::local {
namespace {

bool IsFinite(const Complex &value) {
  return std::isfinite(value.real()) && std::isfinite(value.imag());
}

void ValidatePolicies(NumericalPolicy numerical,
                      KernelExecutionPolicy execution) {
  if (!std::isfinite(numerical.absolute_tolerance) ||
      !std::isfinite(numerical.relative_tolerance) ||
      numerical.absolute_tolerance < 0.0 ||
      numerical.relative_tolerance < 0.0) {
    throw LocalInputError("norm tolerances must be finite and nonnegative");
  }
  if (execution.threads == 0) {
    throw LocalInputError("norm contraction requires positive threads");
  }
  if (execution.threads >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw ResourceLimit(
        "requested norm OpenMP thread count is not representable");
  }
}

std::size_t EnvironmentBytes(std::size_t chi_left,
                             std::size_t chi_right) {
  const std::size_t left_elements = CheckedMultiply({chi_left, chi_left});
  const std::size_t right_elements = CheckedMultiply({chi_right, chi_right});
  const std::size_t simultaneous_elements =
      CheckedAdd({left_elements, right_elements});
  return CheckedMultiply({simultaneous_elements, sizeof(Complex)});
}

std::size_t ValidateStateAndFindPeak(const DenseBlockMps &state,
                                     const StateStatus required_status) {
  if (state.status() != required_status) {
    throw NumericalFailure("cannot contract a numerically tainted MPS");
  }
  const std::size_t block_count = state.layout_identity().size();
  if (block_count == 0) {
    throw LocalInputError("norm contraction requires at least one block");
  }
  if (state.block(0).chi_left() != 1 ||
      state.block(block_count - 1).chi_right() != 1) {
    throw LocalInputError(
        "a complete block MPS requires unit outer virtual dimensions");
  }

  const std::shared_ptr<MemoryLedger> &ledger = state.block(0).ledger();
  if (ledger == nullptr) {
    throw LocalInputError("norm contraction requires a memory ledger");
  }

  std::size_t peak_bytes = 0;
  for (std::size_t block_index = 0; block_index < block_count;
       ++block_index) {
    const DenseBlockTensor &block = state.block(block_index);
    if (block.ledger().get() != ledger.get()) {
      throw LocalInputError("all norm inputs must share one memory ledger");
    }
    for (const Complex &value : block.data()) {
      if (!IsFinite(value)) {
        throw NumericalFailure("norm input tensor must be finite");
      }
    }

    const std::size_t output_pairs =
        CheckedMultiply({block.chi_right(), block.chi_right()});
    if (output_pairs >
        static_cast<std::size_t>(std::numeric_limits<long long>::max())) {
      throw ResourceLimit("norm output pair count exceeds OpenMP loop range");
    }
    peak_bytes = std::max(
        peak_bytes, EnvironmentBytes(block.chi_left(), block.chi_right()));

    if (block_index + 1 < block_count) {
      const SchmidtBond &bond = state.bond(block_index);
      if (bond.ledger().get() != ledger.get()) {
        throw LocalInputError("all norm inputs must share one memory ledger");
      }
      if (bond.size() != block.chi_right() ||
          bond.size() != state.block(block_index + 1).chi_left()) {
        throw LocalInputError(
            "norm Schmidt dimension does not match adjacent blocks");
      }
      for (double value : bond.values()) {
        if (!std::isfinite(value)) {
          throw NumericalFailure("norm input Schmidt values must be finite");
        }
        if (value < 0.0) {
          throw LocalInputError(
              "norm input Schmidt values must be nonnegative");
        }
      }
    }
  }
  return peak_bytes;
}

void RequireFiniteEnvironment(const std::vector<Complex> &environment) {
  for (const Complex &value : environment) {
    if (!IsFinite(value)) {
      throw NumericalFailure("norm contraction produced a non-finite value");
    }
  }
}

NormResult ComputeNorm2Impl(const DenseBlockMps &state,
                            const NumericalPolicy numerical,
                            const KernelExecutionPolicy execution,
                            const StateStatus required_status) {
  ValidatePolicies(numerical, execution);
  const std::size_t peak_bytes =
      ValidateStateAndFindPeak(state, required_status);
  const std::shared_ptr<MemoryLedger> &ledger = state.block(0).ledger();

  // The reservation deliberately precedes both environment allocations.
  MemoryReservation workspace = ledger->ReserveWorkspace(peak_bytes);
  std::vector<Complex> left{Complex{1.0, 0.0}};
  const std::size_t block_count = state.layout_identity().size();

  for (std::size_t block_index = 0; block_index < block_count;
       ++block_index) {
    const DenseBlockTensor &block = state.block(block_index);
    const std::size_t left_elements =
        CheckedMultiply({block.chi_left(), block.chi_left()});
    if (left.size() != left_elements) {
      throw InternalFault("norm input environment dimension is inconsistent");
    }
    const std::size_t output_pairs =
        CheckedMultiply({block.chi_right(), block.chi_right()});
    std::vector<Complex> right(output_pairs, Complex{});

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) \
    num_threads(static_cast<int>(execution.threads))
#endif
    for (long long signed_pair = 0;
         signed_pair < static_cast<long long>(output_pairs); ++signed_pair) {
      const std::size_t pair = static_cast<std::size_t>(signed_pair);
      const std::size_t nu = pair / block.chi_right();
      const std::size_t nu_prime = pair % block.chi_right();
      Complex sum{};
      for (std::size_t physical = 0;
           physical < block.physical_dimension(); ++physical) {
        for (std::size_t mu = 0; mu < block.chi_left(); ++mu) {
          for (std::size_t mu_prime = 0; mu_prime < block.chi_left();
               ++mu_prime) {
            sum += std::conj(block.At(mu, physical, nu)) *
                   left[mu * block.chi_left() + mu_prime] *
                   block.At(mu_prime, physical, nu_prime);
          }
        }
      }
      right[pair] = sum;
    }

    if (block_index + 1 < block_count) {
      const std::vector<double> &lambda = state.bond(block_index).values();
      for (std::size_t nu = 0; nu < block.chi_right(); ++nu) {
        for (std::size_t nu_prime = 0; nu_prime < block.chi_right();
             ++nu_prime) {
          right[nu * block.chi_right() + nu_prime] *=
              lambda[nu] * lambda[nu_prime];
        }
      }
    }
    RequireFiniteEnvironment(right);
    left = std::move(right);
  }

  if (left.size() != 1 || !IsFinite(left[0])) {
    throw NumericalFailure("norm contraction did not produce a finite scalar");
  }
  const double real = left[0].real();
  const double imaginary_residual = std::abs(left[0].imag());
  const double tolerance =
      numerical.absolute_tolerance +
      numerical.relative_tolerance * std::abs(real);
  if (imaginary_residual > tolerance) {
    throw NumericalFailure(
        "norm contraction imaginary residual exceeds tolerance");
  }
  if (!(real > 0.0)) {
    throw NumericalFailure("norm contraction is not strictly positive");
  }
  return {real, imaginary_residual, peak_bytes};
}

}  // namespace

NormResult ComputeNorm2(const DenseBlockMps &state,
                        NumericalPolicy numerical,
                        KernelExecutionPolicy execution) {
  return ComputeNorm2Impl(
      state, numerical, execution, StateStatus::kValid);
}

NormResult ComputeNorm2ForPublication(
    const DenseBlockMps &state, const TransactionNormPermit &permit,
    const NumericalPolicy &numerical, const std::size_t threads) {
  if (permit.state_ == nullptr || permit.state_ != &state ||
      permit.revision_ != state.working_state_revision() ||
      state.status() != StateStatus::kIncompleteLayer) {
    throw LocalInputError("transaction norm permit is stale or foreign");
  }
  return ComputeNorm2Impl(
      state, numerical, KernelExecutionPolicy{threads},
      StateStatus::kIncompleteLayer);
}

}  // namespace sam::local
