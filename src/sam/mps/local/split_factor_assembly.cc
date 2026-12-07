#include "mps/local/split_factor_assembly.h"

#include "core/local_errors.h"
#include "linalg/memory_budget.h"

#include <cstddef>
#include <utility>
#include <vector>

namespace sam::local {
namespace {

struct SplitShape {
  std::size_t left_dimension;
  std::size_t right_dimension;
  std::size_t rows;
  std::size_t columns;
};

SplitShape RequireShape(const DenseBlockTensor &source,
                        const std::size_t cut) {
  const std::size_t sites = source.physical_sites().size();
  if (cut == 0 || cut >= sites) {
    throw LocalInputError("split factor assembly cut must be internal");
  }
  const std::size_t left_dimension = CheckedPowerOfTwo(cut);
  const std::size_t right_dimension = CheckedPowerOfTwo(sites - cut);
  return {left_dimension, right_dimension,
          CheckedMultiply({source.chi_left(), left_dimension}),
          CheckedMultiply({right_dimension, source.chi_right()})};
}

std::size_t BlockBytes(const std::size_t chi_left,
                       const std::size_t physical_dimension,
                       const std::size_t chi_right) {
  return CheckedMultiply(
      {chi_left, physical_dimension, chi_right, sizeof(Complex)});
}

void PreflightResident(const DenseBlockTensor &source,
                       const SplitShape &shape, const std::size_t rank,
                       const std::shared_ptr<MemoryLedger> &ledger) {
  if (ledger == nullptr) {
    throw LocalInputError("split factor assembly requires a memory ledger");
  }
  const std::size_t bytes = CheckedAdd(
      {BlockBytes(source.chi_left(), shape.left_dimension, rank),
       CheckedMultiply({rank, sizeof(double)}),
       BlockBytes(rank, shape.right_dimension, source.chi_right())});
  MemoryReservation reservation = ledger->ReserveResident(bytes);
}

void RequireFactorShape(const ExactSvdResult &factors,
                        const SplitShape &shape) {
  const std::size_t rank = factors.singular_values().size();
  if (rank == 0 || factors.u().rows() != shape.rows ||
      factors.u().columns() != rank || factors.vh().rows() != rank ||
      factors.vh().columns() != shape.columns) {
    throw LocalInputError(
        "split factor assembly factors do not match source shape");
  }
}

}  // namespace

SplitFactorAssembly::SplitFactorAssembly(DenseBlockTensor left,
                                         SchmidtBond bond,
                                         DenseBlockTensor right)
    : left_(std::move(left)),
      bond_(std::move(bond)),
      right_(std::move(right)) {}

const DenseBlockTensor &SplitFactorAssembly::left() const {
  if (!left_.has_value()) {
    throw InternalFault("split left factor was already consumed");
  }
  return *left_;
}

const SchmidtBond &SplitFactorAssembly::bond() const {
  if (!bond_.has_value()) {
    throw InternalFault("split bond factor was already consumed");
  }
  return *bond_;
}

const DenseBlockTensor &SplitFactorAssembly::right() const {
  if (!right_.has_value()) {
    throw InternalFault("split right factor was already consumed");
  }
  return *right_;
}

DenseBlockTensor SplitFactorAssembly::TakeLeft() {
  if (!left_.has_value()) {
    throw InternalFault("split left factor was already consumed");
  }
  DenseBlockTensor result = std::move(*left_);
  left_.reset();
  return result;
}

SchmidtBond SplitFactorAssembly::TakeBond() {
  if (!bond_.has_value()) {
    throw InternalFault("split bond factor was already consumed");
  }
  SchmidtBond result = std::move(*bond_);
  bond_.reset();
  return result;
}

DenseBlockTensor SplitFactorAssembly::TakeRight() {
  if (!right_.has_value()) {
    throw InternalFault("split right factor was already consumed");
  }
  DenseBlockTensor result = std::move(*right_);
  right_.reset();
  return result;
}

SplitFactorAssembly AssembleSplitFactors(
    const DenseBlockTensor &source, const std::size_t cut,
    const std::size_t left_block_id, const std::size_t right_block_id,
    const ExactSvdResult &factors,
    const std::shared_ptr<MemoryLedger> &output_ledger) {
  const SplitShape shape = RequireShape(source, cut);
  RequireFactorShape(factors, shape);
  const std::size_t rank = factors.singular_values().size();
  PreflightResident(source, shape, rank, output_ledger);

  std::vector<Complex> left_data(
      CheckedMultiply({source.chi_left(), shape.left_dimension, rank}));
  for (std::size_t mu = 0; mu < source.chi_left(); ++mu) {
    for (std::size_t left_bits = 0; left_bits < shape.left_dimension;
         ++left_bits) {
      const std::size_t row = mu * shape.left_dimension + left_bits;
      for (std::size_t alpha = 0; alpha < rank; ++alpha) {
        left_data[(mu * shape.left_dimension + left_bits) * rank + alpha] =
            factors.u()(row, alpha);
      }
    }
  }

  std::vector<Complex> right_data(
      CheckedMultiply({rank, shape.right_dimension, source.chi_right()}));
  for (std::size_t alpha = 0; alpha < rank; ++alpha) {
    for (std::size_t right_bits = 0; right_bits < shape.right_dimension;
         ++right_bits) {
      for (std::size_t nu = 0; nu < source.chi_right(); ++nu) {
        const std::size_t column = right_bits * source.chi_right() + nu;
        right_data[(alpha * shape.right_dimension + right_bits) *
                       source.chi_right() +
                   nu] = factors.vh()(alpha, column);
      }
    }
  }

  const auto middle = source.physical_sites().begin() +
                      static_cast<std::ptrdiff_t>(cut);
  std::vector<std::size_t> left_sites(source.physical_sites().begin(),
                                      middle);
  std::vector<std::size_t> right_sites(middle,
                                       source.physical_sites().end());
  DenseBlockTensor left = DenseBlockTensor::FromData(
      BlockDescriptor{left_block_id, std::move(left_sites), source.chi_left(),
                      rank},
      std::move(left_data), output_ledger);
  SchmidtBond bond =
      SchmidtBond::Create(factors.singular_values(), output_ledger);
  DenseBlockTensor right = DenseBlockTensor::FromData(
      BlockDescriptor{right_block_id, std::move(right_sites), rank,
                      source.chi_right()},
      std::move(right_data), output_ledger);
  return SplitFactorAssembly(std::move(left), std::move(bond),
                             std::move(right));
}

}  // namespace sam::local
