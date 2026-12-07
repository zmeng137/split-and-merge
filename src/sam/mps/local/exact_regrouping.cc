#include "mps/local/exact_regrouping.h"

#include "core/local_errors.h"
#include "linalg/memory_budget.h"
#include "mps/local/split_factor_assembly.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sam::local {
namespace {

void RequireLedger(const std::shared_ptr<MemoryLedger> &ledger) {
  if (ledger == nullptr) {
    throw LocalInputError("exact regrouping requires an output memory ledger");
  }
}

std::size_t BlockBytes(std::size_t chi_left, std::size_t physical_dimension,
                       std::size_t chi_right) {
  return CheckedMultiply(
      {chi_left, physical_dimension, chi_right, sizeof(Complex)});
}

struct SplitMatrixShape {
  std::size_t left_dimension;
  std::size_t right_dimension;
  std::size_t rows;
  std::size_t columns;
};

SplitMatrixShape CheckedSplitMatrixShape(const DenseBlockTensor &block,
                                         std::size_t cut) {
  const std::size_t site_count = block.physical_sites().size();
  if (cut == 0 || cut >= site_count) {
    throw LocalInputError("exact block split cut must be internal");
  }
  const std::size_t left_dimension = CheckedPowerOfTwo(cut);
  const std::size_t right_dimension = CheckedPowerOfTwo(site_count - cut);
  return {left_dimension, right_dimension,
          CheckedMultiply({block.chi_left(), left_dimension}),
          CheckedMultiply({right_dimension, block.chi_right()})};
}

}  // namespace

DenseMatrix BlockToSplitMatrix(const DenseBlockTensor &block,
                               std::size_t cut) {
  const SplitMatrixShape shape = CheckedSplitMatrixShape(block, cut);
  std::vector<Complex> values(
      CheckedMultiply({shape.rows, shape.columns}));
  for (std::size_t mu = 0; mu < block.chi_left(); ++mu) {
    for (std::size_t right_bits = 0; right_bits < shape.right_dimension;
         ++right_bits) {
      for (std::size_t left_bits = 0; left_bits < shape.left_dimension;
           ++left_bits) {
        const std::size_t full_bits =
            left_bits + shape.left_dimension * right_bits;
        const std::size_t row = mu * shape.left_dimension + left_bits;
        for (std::size_t nu = 0; nu < block.chi_right(); ++nu) {
          const std::size_t column = right_bits * block.chi_right() + nu;
          values[row * shape.columns + column] = block.At(mu, full_bits, nu);
        }
      }
    }
  }
  return DenseMatrix(shape.rows, shape.columns, std::move(values));
}

ExactSplitResult::ExactSplitResult(DenseBlockTensor left, SchmidtBond bond,
                                   DenseBlockTensor right,
                                   ExactFactorizationMethod method,
                                   double reconstruction_residual)
    : left_(std::move(left)),
      bond_(std::move(bond)),
      right_(std::move(right)),
      method_(method),
      reconstruction_residual_(reconstruction_residual) {}

const DenseBlockTensor &ExactSplitResult::left() const {
  if (!left_.has_value()) {
    throw InternalFault("exact split left factor was already consumed");
  }
  return *left_;
}

const SchmidtBond &ExactSplitResult::bond() const {
  if (!bond_.has_value()) {
    throw InternalFault("exact split bond was already consumed");
  }
  return *bond_;
}

const DenseBlockTensor &ExactSplitResult::right() const {
  if (!right_.has_value()) {
    throw InternalFault("exact split right factor was already consumed");
  }
  return *right_;
}

DenseBlockTensor ExactSplitResult::TakeLeft() {
  if (!left_.has_value()) {
    throw InternalFault("exact split left factor was already consumed");
  }
  DenseBlockTensor result = std::move(*left_);
  left_.reset();
  return result;
}

SchmidtBond ExactSplitResult::TakeBond() {
  if (!bond_.has_value()) {
    throw InternalFault("exact split bond was already consumed");
  }
  SchmidtBond result = std::move(*bond_);
  bond_.reset();
  return result;
}

DenseBlockTensor ExactSplitResult::TakeRight() {
  if (!right_.has_value()) {
    throw InternalFault("exact split right factor was already consumed");
  }
  DenseBlockTensor result = std::move(*right_);
  right_.reset();
  return result;
}

ExactFactorizationMethod ExactSplitResult::method() const { return method_; }

double ExactSplitResult::reconstruction_residual() const {
  return reconstruction_residual_;
}

DenseBlockTensor MergeBlocksExact(
    const DenseBlockTensor &left, const SchmidtBond &bond,
    const DenseBlockTensor &right, std::size_t output_block_id,
    const std::shared_ptr<MemoryLedger> &output_ledger) {
  RequireLedger(output_ledger);
  if (left.chi_right() != bond.size() ||
      right.chi_left() != bond.size()) {
    throw LocalInputError(
        "exact merge bond dimension does not match adjacent blocks");
  }
  std::unordered_set<std::size_t> sites(left.physical_sites().begin(),
                                        left.physical_sites().end());
  for (const std::size_t site : right.physical_sites()) {
    if (!sites.insert(site).second) {
      throw LocalInputError("exact merge blocks contain overlapping sites");
    }
  }
  const std::size_t site_count = CheckedAdd(
      {left.physical_sites().size(), right.physical_sites().size()});
  const std::size_t output_dimension = CheckedPowerOfTwo(site_count);
  const std::size_t output_bytes =
      BlockBytes(left.chi_left(), output_dimension, right.chi_right());
  {
    MemoryReservation preflight =
        output_ledger->ReserveResident(output_bytes);
  }

  std::vector<Complex> output(CheckedMultiply(
      {left.chi_left(), output_dimension, right.chi_right()}));
  for (std::size_t mu = 0; mu < left.chi_left(); ++mu) {
    for (std::size_t right_bits = 0;
         right_bits < right.physical_dimension(); ++right_bits) {
      for (std::size_t left_bits = 0;
           left_bits < left.physical_dimension(); ++left_bits) {
        const std::size_t bits =
            left_bits + left.physical_dimension() * right_bits;
        for (std::size_t nu = 0; nu < right.chi_right(); ++nu) {
          Complex value{};
          for (std::size_t index = 0; index < bond.size(); ++index) {
            value += left.At(mu, left_bits, index) * bond.values()[index] *
                     right.At(index, right_bits, nu);
          }
          if (!std::isfinite(value.real()) ||
              !std::isfinite(value.imag())) {
            throw NumericalFailure("exact merge produced a non-finite value");
          }
          output[(mu * output_dimension + bits) * right.chi_right() + nu] =
              value;
        }
      }
    }
  }

  std::vector<std::size_t> output_sites = left.physical_sites();
  output_sites.insert(output_sites.end(), right.physical_sites().begin(),
                      right.physical_sites().end());
  return DenseBlockTensor::FromData(
      BlockDescriptor{output_block_id, std::move(output_sites),
                      left.chi_left(), right.chi_right()},
      std::move(output), output_ledger);
}

}  // namespace sam::local
