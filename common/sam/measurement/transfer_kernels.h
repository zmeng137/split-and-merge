#ifndef SAM_MEASUREMENT_TRANSFER_KERNELS_H_
#define SAM_MEASUREMENT_TRANSFER_KERNELS_H_

#include "contracts/sam_types.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <complex>
#include <cstddef>
#include <vector>

namespace sam::measurement::detail {

// Forms (L^T A)[k,j], then contracts its rows with the conjugated bra.
// All matrices are row-major. The caller owns the accumulated output.
inline void AccumulateExpectation(
    std::size_t l, std::size_t r, const std::vector<sam::Complex> &left,
    const std::vector<sam::Complex> &a, const std::vector<sam::Complex> &b,
    const std::vector<double> *schmidt, sam::Complex coefficient,
    std::vector<sam::Complex> *scratch, std::vector<sam::Complex> *next) {
  if (l == 0 || r == 0 || (schmidt != nullptr && schmidt->size() != r)) {
    throw local::LocalInputError("measurement expectation shape is invalid");
  }
  const std::size_t square_l = local::CheckedMultiply({l, l});
  const std::size_t square_r = local::CheckedMultiply({r, r});
  const std::size_t elements = local::CheckedMultiply({l, r});
  if (scratch == nullptr || next == nullptr || scratch == next ||
      scratch == &left || scratch == &a || scratch == &b ||
      next == &left || next == &a || next == &b ||
      left.size() != square_l || a.size() != elements ||
      b.size() != elements || next->size() != square_r) {
    throw local::InternalFault("measurement expectation owner state is invalid");
  }

  scratch->resize(elements);
  std::fill(scratch->begin(), scratch->end(), sam::Complex{0.0, 0.0});
  for (std::size_t k = 0; k < l; ++k) {
    sam::Complex *row = scratch->data() + k * r;
    for (std::size_t i = 0; i < l; ++i) {
      const sam::Complex weight = coefficient * left[i * l + k];
      const sam::Complex *a_row = a.data() + i * r;
      if (schmidt == nullptr) {
        for (std::size_t j = 0; j < r; ++j) row[j] += weight * a_row[j];
      } else {
        for (std::size_t j = 0; j < r; ++j)
          row[j] += weight * a_row[j] * (*schmidt)[j];
      }
    }
  }
  for (std::size_t k = 0; k < l; ++k) {
    const sam::Complex *bra = b.data() + k * r;
    const sam::Complex *middle = scratch->data() + k * r;
    for (std::size_t j = 0; j < r; ++j) {
      sam::Complex *output = next->data() + j * r;
      const sam::Complex value = middle[j];
      if (schmidt == nullptr) {
        for (std::size_t q = 0; q < r; ++q)
          output[q] += value * std::conj(bra[q]);
      } else {
        for (std::size_t q = 0; q < r; ++q)
          output[q] += value * std::conj(bra[q]) * (*schmidt)[q];
      }
    }
  }
}

// Forms (A R)[i,q], then contracts it with the conjugated ket row.
inline void AccumulateRight(
    std::size_t l, std::size_t r, const std::vector<sam::Complex> &right,
    const std::vector<sam::Complex> &a, const std::vector<double> *schmidt,
    std::vector<sam::Complex> *scratch, std::vector<sam::Complex> *next) {
  if (l == 0 || r == 0 || (schmidt != nullptr && schmidt->size() != r)) {
    throw local::LocalInputError("measurement right contraction shape is invalid");
  }
  const std::size_t square_l = local::CheckedMultiply({l, l});
  const std::size_t square_r = local::CheckedMultiply({r, r});
  const std::size_t elements = local::CheckedMultiply({l, r});
  if (scratch == nullptr || next == nullptr || scratch == next ||
      scratch == &right || scratch == &a || next == &right || next == &a ||
      right.size() != square_r || a.size() != elements ||
      next->size() != square_l) {
    throw local::InternalFault("measurement right owner state is invalid");
  }

  scratch->resize(elements);
  std::fill(scratch->begin(), scratch->end(), sam::Complex{0.0, 0.0});
  for (std::size_t i = 0; i < l; ++i) {
    sam::Complex *row = scratch->data() + i * r;
    const sam::Complex *a_row = a.data() + i * r;
    for (std::size_t j = 0; j < r; ++j) {
      const sam::Complex value =
          schmidt == nullptr ? a_row[j] : a_row[j] * (*schmidt)[j];
      const sam::Complex *right_row = right.data() + j * r;
      for (std::size_t q = 0; q < r; ++q)
        row[q] += value * right_row[q];
    }
  }
  for (std::size_t i = 0; i < l; ++i) {
    const sam::Complex *middle = scratch->data() + i * r;
    for (std::size_t k = 0; k < l; ++k) {
      const sam::Complex *a_row = a.data() + k * r;
      sam::Complex value{0.0, 0.0};
      if (schmidt == nullptr) {
        for (std::size_t q = 0; q < r; ++q)
          value += middle[q] * std::conj(a_row[q]);
      } else {
        for (std::size_t q = 0; q < r; ++q)
          value += middle[q] * std::conj(a_row[q]) * (*schmidt)[q];
      }
      (*next)[i * l + k] += value;
    }
  }
}

}  // namespace sam::measurement::detail

#endif  // SAM_MEASUREMENT_TRANSFER_KERNELS_H_
