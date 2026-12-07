#include "mps/local/regrouping_tensor_ops.h"

#include "core/local_errors.h"

#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace sam::local {

DenseBlockTensor CopyRegroupBlock(
    const DenseBlockTensor &source, const std::size_t block_id,
    const std::shared_ptr<MemoryLedger> &ledger) {
  return DenseBlockTensor::FromData(
      BlockDescriptor{block_id, source.physical_sites(), source.chi_left(),
                      source.chi_right()},
      source.data(), ledger);
}

SchmidtBond CopyRegroupBond(
    const SchmidtBond &source,
    const std::shared_ptr<MemoryLedger> &ledger) {
  return SchmidtBond::Create(source.values(), ledger);
}

DenseBlockTensor AbsorbLeftSchmidtForRegroup(
    const DenseBlockTensor &source, const SchmidtBond &bond,
    const std::shared_ptr<MemoryLedger> &ledger, bool allow_zero) {
  if (source.chi_left() != bond.size()) {
    throw InternalFault("left Schmidt dimension does not match split tensor");
  }
  std::vector<Complex> data(source.elements());
  for (std::size_t mu = 0; mu < source.chi_left(); ++mu) {
    const double lambda = bond.values()[mu];
    if (!std::isfinite(lambda) || (allow_zero ? lambda < 0.0 : lambda <= 0.0)) {
      throw NumericalFailure("cannot absorb invalid left Schmidt value");
    }
    for (std::size_t physical = 0;
         physical < source.physical_dimension(); ++physical) {
      for (std::size_t nu = 0; nu < source.chi_right(); ++nu) {
        const Complex value = source.At(mu, physical, nu) * lambda;
        if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
          throw NumericalFailure("left Schmidt absorption is non-finite");
        }
        data[(mu * source.physical_dimension() + physical) *
                 source.chi_right() +
             nu] = value;
      }
    }
  }
  return DenseBlockTensor::FromData(
      BlockDescriptor{source.block_id(), source.physical_sites(),
                      source.chi_left(), source.chi_right()},
      std::move(data), ledger);
}

void RemoveLeftSchmidtForRegroup(DenseBlockTensor *left,
                                 const SchmidtBond &bond, bool allow_zero) {
  if (left == nullptr || left->chi_left() != bond.size()) {
    throw InternalFault("left Schmidt inverse dimension is inconsistent");
  }
  for (std::size_t mu = 0; mu < left->chi_left(); ++mu) {
    const double lambda = bond.values()[mu];
    if (!std::isfinite(lambda) || (allow_zero ? lambda < 0.0 : lambda <= 0.0)) {
      throw NumericalFailure("cannot invert invalid left Schmidt value");
    }
    for (std::size_t physical = 0;
         physical < left->physical_dimension(); ++physical) {
      for (std::size_t nu = 0; nu < left->chi_right(); ++nu) {
        Complex &value = left->At(mu, physical, nu);
        value = lambda == 0.0 ? Complex{} : value / lambda;
        if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
          throw NumericalFailure("left Schmidt inverse is non-finite");
        }
      }
    }
  }
}

}  // namespace sam::local
