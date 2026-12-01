#include "contracts/gate_matrix.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace sam {
namespace {

bool IsFinite(Complex value) {
  return std::isfinite(value.real()) && std::isfinite(value.imag());
}

template <typename Matrix>
void ValidateFiniteImpl(const Matrix &matrix, std::string_view context) {
  for (Complex value : matrix) {
    if (!IsFinite(value)) {
      throw std::invalid_argument(std::string(context) +
                                  " contains a non-finite entry");
    }
  }
}

template <std::size_t Dimension, typename Matrix, typename Index>
void ValidateUnitaryImpl(const Matrix &matrix, double tolerance,
                         std::string_view context, Index index) {
  if (!std::isfinite(tolerance) || tolerance <= 0.0) {
    throw std::invalid_argument(std::string(context) +
                                " requires a positive finite tolerance");
  }
  ValidateFiniteImpl(matrix, context);

  double max_residual = 0.0;
  for (std::size_t input = 0; input < Dimension; ++input) {
    for (std::size_t other_input = 0; other_input < Dimension;
         ++other_input) {
      Complex product{};
      for (std::size_t output = 0; output < Dimension; ++output) {
        product += std::conj(matrix[index(input, output)]) *
                   matrix[index(other_input, output)];
      }
      const Complex expected = input == other_input ? Complex{1.0, 0.0}
                                                      : Complex{};
      max_residual = std::max(max_residual, std::abs(product - expected));
    }
  }
  if (max_residual > tolerance) {
    throw std::invalid_argument(std::string(context) +
                                " is not unitary; max residual=" +
                                std::to_string(max_residual));
  }
}

}  // namespace

Matrix2 MakeIdentity2() {
  Matrix2 gate{};
  gate[Matrix2Index(0, 0)] = Complex{1.0, 0.0};
  gate[Matrix2Index(1, 1)] = Complex{1.0, 0.0};
  return gate;
}

Matrix2 MakeX() {
  Matrix2 gate{};
  gate[Matrix2Index(0, 1)] = Complex{1.0, 0.0};
  gate[Matrix2Index(1, 0)] = Complex{1.0, 0.0};
  return gate;
}

Matrix2 MakeY() {
  Matrix2 gate{};
  gate[Matrix2Index(0, 1)] = Complex{0.0, 1.0};
  gate[Matrix2Index(1, 0)] = Complex{0.0, -1.0};
  return gate;
}

Matrix2 MakeZ() {
  Matrix2 gate{};
  gate[Matrix2Index(0, 0)] = Complex{1.0, 0.0};
  gate[Matrix2Index(1, 1)] = Complex{-1.0, 0.0};
  return gate;
}

Matrix2 MakeH() {
  const double scale = 1.0 / std::sqrt(2.0);
  Matrix2 gate{};
  gate[Matrix2Index(0, 0)] = Complex{scale, 0.0};
  gate[Matrix2Index(0, 1)] = Complex{scale, 0.0};
  gate[Matrix2Index(1, 0)] = Complex{scale, 0.0};
  gate[Matrix2Index(1, 1)] = Complex{-scale, 0.0};
  return gate;
}

Matrix2 MakeS() {
  Matrix2 gate = MakeIdentity2();
  gate[Matrix2Index(1, 1)] = Complex{0.0, 1.0};
  return gate;
}

Matrix2 MakeT() {
  Matrix2 gate = MakeIdentity2();
  gate[Matrix2Index(1, 1)] = std::polar(1.0, std::acos(-1.0) / 4.0);
  return gate;
}

Matrix2 MakeSqrtX() {
  const double scale = 1.0 / std::sqrt(2.0);
  Matrix2 gate{};
  gate[Matrix2Index(0, 0)] = Complex{scale, 0.0};
  gate[Matrix2Index(0, 1)] = Complex{0.0, -scale};
  gate[Matrix2Index(1, 0)] = Complex{0.0, -scale};
  gate[Matrix2Index(1, 1)] = Complex{scale, 0.0};
  return gate;
}

Matrix2 MakeSqrtY() {
  const double scale = 1.0 / std::sqrt(2.0);
  Matrix2 gate{};
  gate[Matrix2Index(0, 0)] = Complex{scale, 0.0};
  gate[Matrix2Index(0, 1)] = Complex{scale, 0.0};
  gate[Matrix2Index(1, 0)] = Complex{-scale, 0.0};
  gate[Matrix2Index(1, 1)] = Complex{scale, 0.0};
  return gate;
}

Matrix2 MakeSqrtW() {
  const double diagonal = 1.0 / std::sqrt(2.0);
  Matrix2 gate{};
  gate[Matrix2Index(0, 0)] = Complex{diagonal, 0.0};
  gate[Matrix2Index(0, 1)] = Complex{0.5, -0.5};
  gate[Matrix2Index(1, 0)] = Complex{-0.5, -0.5};
  gate[Matrix2Index(1, 1)] = Complex{diagonal, 0.0};
  return gate;
}

Matrix2 MakeRotation(std::array<double, 3> axis, double theta) {
  if (!std::isfinite(theta)) {
    throw std::invalid_argument("rotation theta must be finite");
  }
  for (double component : axis) {
    if (!std::isfinite(component)) {
      throw std::invalid_argument("rotation axis must be finite");
    }
  }
  const double norm = std::hypot(std::hypot(axis[0], axis[1]), axis[2]);
  if (!std::isfinite(norm) || norm == 0.0) {
    throw std::invalid_argument("rotation axis must be nonzero");
  }
  for (double &component : axis) component /= norm;

  const double cosine = std::cos(theta / 2.0);
  const double sine = std::sin(theta / 2.0);
  Matrix2 gate{};
  gate[Matrix2Index(0, 0)] = Complex{cosine, -sine * axis[2]};
  gate[Matrix2Index(0, 1)] = Complex{sine * axis[1], -sine * axis[0]};
  gate[Matrix2Index(1, 0)] = Complex{-sine * axis[1], -sine * axis[0]};
  gate[Matrix2Index(1, 1)] = Complex{cosine, sine * axis[2]};
  return gate;
}

Matrix4 MakeIdentity4() {
  Matrix4 gate{};
  for (std::size_t first = 0; first < 2; ++first) {
    for (std::size_t second = 0; second < 2; ++second) {
      gate[Matrix4Index(first, second, first, second)] = Complex{1.0, 0.0};
    }
  }
  return gate;
}

Matrix4 MakeCZ() {
  Matrix4 gate = MakeIdentity4();
  gate[Matrix4Index(1, 1, 1, 1)] = Complex{-1.0, 0.0};
  return gate;
}

Matrix4 MakeCNOT() {
  Matrix4 gate{};
  gate[Matrix4Index(0, 0, 0, 0)] = Complex{1.0, 0.0};
  gate[Matrix4Index(0, 1, 0, 1)] = Complex{1.0, 0.0};
  gate[Matrix4Index(1, 0, 1, 1)] = Complex{1.0, 0.0};
  gate[Matrix4Index(1, 1, 1, 0)] = Complex{1.0, 0.0};
  return gate;
}

Matrix4 MakeSWAP() {
  Matrix4 gate{};
  gate[Matrix4Index(0, 0, 0, 0)] = Complex{1.0, 0.0};
  gate[Matrix4Index(0, 1, 1, 0)] = Complex{1.0, 0.0};
  gate[Matrix4Index(1, 0, 0, 1)] = Complex{1.0, 0.0};
  gate[Matrix4Index(1, 1, 1, 1)] = Complex{1.0, 0.0};
  return gate;
}

Matrix4 MakeISwap() {
  Matrix4 gate{};
  gate[Matrix4Index(0, 0, 0, 0)] = Complex{1.0, 0.0};
  gate[Matrix4Index(0, 1, 1, 0)] = Complex{0.0, 1.0};
  gate[Matrix4Index(1, 0, 0, 1)] = Complex{0.0, 1.0};
  gate[Matrix4Index(1, 1, 1, 1)] = Complex{1.0, 0.0};
  return gate;
}

Matrix4 MakeFSim(double theta, double phi) {
  const double cosine = std::cos(theta);
  const double sine = std::sin(theta);
  Matrix4 gate{};
  gate[Matrix4Index(0, 0, 0, 0)] = Complex{1.0, 0.0};
  gate[Matrix4Index(0, 1, 0, 1)] = Complex{cosine, 0.0};
  gate[Matrix4Index(0, 1, 1, 0)] = Complex{0.0, -sine};
  gate[Matrix4Index(1, 0, 0, 1)] = Complex{0.0, -sine};
  gate[Matrix4Index(1, 0, 1, 0)] = Complex{cosine, 0.0};
  gate[Matrix4Index(1, 1, 1, 1)] = std::polar(1.0, -phi);
  return gate;
}

Matrix4 FuseSingleSiteThenTwoSite(const Matrix2 &left, const Matrix2 &right,
                                  const Matrix4 &two_site) {
  Matrix4 fused{};
  for (std::size_t ii = 0; ii < 2; ++ii) {
    for (std::size_t ij = 0; ij < 2; ++ij) {
      for (std::size_t oi = 0; oi < 2; ++oi) {
        for (std::size_t oj = 0; oj < 2; ++oj) {
          for (std::size_t mi = 0; mi < 2; ++mi) {
            for (std::size_t mj = 0; mj < 2; ++mj) {
              fused[Matrix4Index(ii, ij, oi, oj)] +=
                  left[Matrix2Index(ii, mi)] * right[Matrix2Index(ij, mj)] *
                  two_site[Matrix4Index(mi, mj, oi, oj)];
            }
          }
        }
      }
    }
  }
  return fused;
}

double MaxAbsDifference(const Matrix4 &left, const Matrix4 &right) {
  double result = 0.0;
  for (std::size_t index = 0; index < left.size(); ++index) {
    result = std::max(result, std::abs(left[index] - right[index]));
  }
  return result;
}

void ValidateFinite(const Matrix2 &matrix, std::string_view context) {
  ValidateFiniteImpl(matrix, context);
}

void ValidateFinite(const Matrix4 &matrix, std::string_view context) {
  ValidateFiniteImpl(matrix, context);
}

void ValidateUnitary(const Matrix2 &matrix, double tolerance) {
  ValidateUnitaryImpl<2>(matrix, tolerance, "Matrix2", Matrix2Index);
}

void ValidateUnitary(const Matrix4 &matrix, double tolerance) {
  const auto index = [](std::size_t input, std::size_t output) {
    return Matrix4Index(input / 2, input % 2, output / 2, output % 2);
  };
  ValidateUnitaryImpl<4>(matrix, tolerance, "Matrix4", index);
}

}  // namespace sam
