#include "linalg/norm_panel.h"
#include "linalg/complex_gemm_backend.h"
#include "core/local_errors.h"
#include "linalg/memory_budget.h"
#include <algorithm>
#include <cmath>
namespace sam::local {
namespace {bool Finite(Complex z){return std::isfinite(z.real()) && std::isfinite(z.imag());}}
void ContractNormPanel(const std::vector<Complex>& panel,
    std::size_t left,std::size_t right,std::size_t physical_count,
    const std::vector<Complex>& environment,bool first_panel,
    std::vector<Complex>* next,std::vector<Complex>* x,std::vector<Complex>* y,
    std::vector<Complex>* x2,std::vector<Complex>* y2){
  ContractBilinearNormPanel(panel,panel,left,right,physical_count,environment,
      first_panel,next,x,y,x2,y2);
}

void ContractBilinearNormPanel(const std::vector<Complex> &bra,
                                  const std::vector<Complex> &ket,
                                  std::size_t left, std::size_t right,
                                  std::size_t physical_count,
                                  const std::vector<Complex> &environment,
                                  bool first_panel,
                                  std::vector<Complex> *next,
                                  std::vector<Complex> *x,
                                  std::vector<Complex> *y,
                                  std::vector<Complex> *x2,
                                  std::vector<Complex> *y2) {
  const std::size_t panel_elements =
      sam::local::CheckedMultiply({left, physical_count, right});
  if (bra.size() < panel_elements || ket.size() < panel_elements ||
      environment.size() != sam::local::CheckedMultiply({left, left}) ||
      next == nullptr || x == nullptr || y == nullptr || x2 == nullptr ||
      y2 == nullptr || physical_count == 0) {
    throw sam::local::InternalFault("matrixized norm panel input is invalid");
  }
  const std::size_t next_elements =
      sam::local::CheckedMultiply({right, right});
  if (next->size() < next_elements) {
    throw sam::local::InternalFault("matrixized norm output is undersized");
  }
  if (x->size() < panel_elements || y->size() < panel_elements ||
      x2->size() < panel_elements || y2->size() < panel_elements) {
    throw sam::local::InternalFault("matrixized norm panel is undersized");
  }
  for (std::size_t mu = 0; mu < left; ++mu) {
    for (std::size_t batch = 0; batch < physical_count; ++batch) {
      for (std::size_t nu = 0; nu < right; ++nu) {
        const auto offset=((mu * physical_count + batch) * right) + nu;
        (*x)[mu + (batch * right + nu) * left] = ket.at(offset);
        (*x2)[mu * physical_count + batch +
              nu * (left * physical_count)] = bra.at(offset);
      }
    }
  }
  // Sum_p bra_p^H E ket_p. X packs ket for E*ket; X2 packs bra
  // for the final conjugate product. Equal inputs preserve the old norm order.
  sam::local::MultiplyComplexColumnMajor(
      sam::local::ComplexMatrixOperation::kNone,
      sam::local::ComplexMatrixOperation::kNone, left,
      physical_count * right, left, environment, *x, 0.0, y);
  for (std::size_t mu = 0; mu < left; ++mu) {
    for (std::size_t batch = 0; batch < physical_count; ++batch) {
      for (std::size_t nu = 0; nu < right; ++nu) {
        (*y2)[mu * physical_count + batch +
              nu * (left * physical_count)] =
            (*y)[mu + (batch * right + nu) * left];
      }
    }
  }
  sam::local::MultiplyComplexColumnMajor(
      sam::local::ComplexMatrixOperation::kConjugateTranspose,
      sam::local::ComplexMatrixOperation::kNone, right, right,
      left * physical_count, *x2, *y2, first_panel ? 0.0 : 1.0, next);
}

void ApplyNormSchmidtWeights(const std::vector<double> *lambda,
                         std::size_t right, std::vector<Complex> *next) {
  const std::size_t next_elements =
      sam::local::CheckedMultiply({right, right});
  if (next == nullptr || next->size() < next_elements) {
    throw sam::local::InternalFault("matrixized norm output is undersized");
  }
  if (lambda != nullptr) {
    if (lambda->size() != right) {
      throw sam::local::InternalFault("matrixized norm bond is inconsistent");
    }
    for (std::size_t column = 0; column < right; ++column) {
      for (std::size_t row = 0; row < right; ++row) {
        (*next)[row + column * right] *=
            (*lambda)[row] * (*lambda)[column];
      }
    }
  }
  if (!std::all_of(next->begin(), next->begin() + next_elements, Finite)) {
    throw sam::local::NumericalFailure(
        "matrixized norm produced a nonfinite environment");
  }
}

} // namespace sam::local
