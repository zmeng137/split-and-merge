#include "linalg/dense_matrix.h"

#include "core/local_errors.h"
#include "linalg/memory_budget.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace sam::local {
namespace {

bool IsFinite(const Complex &value) {
  return std::isfinite(value.real()) && std::isfinite(value.imag());
}

double ScaledNorm(const std::vector<Complex> &values) {
  double scale = 0.0;
  double sum_squares = 1.0;
  bool nonzero = false;
  for (const Complex &value : values) {
    const double components[2] = {std::abs(value.real()),
                                  std::abs(value.imag())};
    for (const double component : components) {
      if (component == 0.0) {
        continue;
      }
      nonzero = true;
      if (scale < component) {
        const double ratio = scale / component;
        sum_squares = 1.0 + sum_squares * ratio * ratio;
        scale = component;
      } else {
        const double ratio = component / scale;
        sum_squares += ratio * ratio;
      }
    }
  }
  if (!nonzero) {
    return 0.0;
  }
  const double result = scale * std::sqrt(sum_squares);
  if (!std::isfinite(result)) {
    throw NumericalFailure("dense matrix norm is not finite");
  }
  return result;
}

}  // namespace

DenseMatrix::DenseMatrix(std::size_t rows, std::size_t columns,
                         std::vector<Complex> values)
    : rows_(rows), columns_(columns), values_(std::move(values)) {
  if (rows_ == 0 || columns_ == 0) {
    throw LocalInputError("dense matrix dimensions must be positive");
  }
  const std::size_t expected = CheckedMultiply({rows_, columns_});
  if (values_.size() != expected) {
    throw LocalInputError("dense matrix payload does not match its shape");
  }
  for (const Complex &value : values_) {
    if (!IsFinite(value)) {
      throw NumericalFailure("dense matrix values must be finite");
    }
  }
}

DenseMatrix DenseMatrix::Zeros(std::size_t rows, std::size_t columns) {
  const std::size_t elements = CheckedMultiply({rows, columns});
  return DenseMatrix(rows, columns, std::vector<Complex>(elements, Complex{}));
}

std::size_t DenseMatrix::rows() const { return rows_; }

std::size_t DenseMatrix::columns() const { return columns_; }

std::size_t DenseMatrix::elements() const { return values_.size(); }

Complex &DenseMatrix::operator()(std::size_t row, std::size_t column) {
  return values_[Offset(row, column)];
}

const Complex &DenseMatrix::operator()(std::size_t row,
                                       std::size_t column) const {
  return values_[Offset(row, column)];
}

const std::vector<Complex> &DenseMatrix::values() const { return values_; }

std::size_t DenseMatrix::Offset(std::size_t row, std::size_t column) const {
  if (row >= rows_ || column >= columns_) {
    throw LocalInputError("dense matrix index is outside its shape");
  }
  return row * columns_ + column;
}

DenseMatrix Adjoint(const DenseMatrix &matrix) {
  DenseMatrix result = DenseMatrix::Zeros(matrix.columns(), matrix.rows());
  for (std::size_t row = 0; row < matrix.rows(); ++row) {
    for (std::size_t column = 0; column < matrix.columns(); ++column) {
      result(column, row) = std::conj(matrix(row, column));
    }
  }
  return result;
}

DenseMatrix Multiply(const DenseMatrix &left, const DenseMatrix &right) {
  if (left.columns() != right.rows()) {
    throw LocalInputError("dense matrix multiplication shape mismatch");
  }
  DenseMatrix result = DenseMatrix::Zeros(left.rows(), right.columns());
  for (std::size_t row = 0; row < left.rows(); ++row) {
    for (std::size_t column = 0; column < right.columns(); ++column) {
      Complex value{};
      for (std::size_t inner = 0; inner < left.columns(); ++inner) {
        value += left(row, inner) * right(inner, column);
      }
      if (!IsFinite(value)) {
        throw NumericalFailure("dense matrix multiplication is not finite");
      }
      result(row, column) = value;
    }
  }
  return result;
}

DenseMatrix IdentityMatrix(std::size_t dimension) {
  DenseMatrix result = DenseMatrix::Zeros(dimension, dimension);
  for (std::size_t index = 0; index < dimension; ++index) {
    result(index, index) = Complex{1.0, 0.0};
  }
  return result;
}

double FrobeniusNorm(const DenseMatrix &matrix) {
  return ScaledNorm(matrix.values());
}

double RelativeResidual(const DenseMatrix &expected,
                        const DenseMatrix &actual) {
  if (expected.rows() != actual.rows() ||
      expected.columns() != actual.columns()) {
    throw LocalInputError("matrix residual requires identical shapes");
  }
  const double denominator = FrobeniusNorm(expected);
  if (!(denominator > 0.0)) {
    throw NumericalFailure("relative residual requires a nonzero reference");
  }
  std::vector<Complex> difference(expected.elements());
  for (std::size_t index = 0; index < difference.size(); ++index) {
    difference[index] = expected.values()[index] - actual.values()[index];
  }
  return ScaledNorm(difference) / denominator;
}

}  // namespace sam::local
