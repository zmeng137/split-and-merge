#include "platforms/x86/qualification/reference_distributed_occurrence_dense.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <vector>

namespace sam::test_reference {
namespace {

std::size_t CheckedProduct(const std::initializer_list<std::size_t> values) {
  std::size_t product = 1;
  for (const std::size_t value : values) {
    if (value == 0 || product > std::numeric_limits<std::size_t>::max() / value) {
      throw std::invalid_argument("independent dense oracle shape is invalid");
    }
    product *= value;
  }
  return product;
}

long double SquaredNorm(const std::vector<sam::Complex> &state) {
  long double value = 0.0L;
  for (const auto amplitude : state) {
    if (!std::isfinite(amplitude.real()) || !std::isfinite(amplitude.imag())) {
      throw std::runtime_error("independent dense oracle received NaN/Inf");
    }
    value += static_cast<long double>(std::norm(amplitude));
  }
  if (!std::isfinite(value) || value <= 0.0L) {
    throw std::runtime_error("independent dense oracle state has zero norm");
  }
  return value;
}

std::size_t GateIndex(const std::size_t input_left,
                      const std::size_t input_right,
                      const std::size_t output_left,
                      const std::size_t output_right) {
  return ((input_left * 2 + input_right) * 2 + output_left) * 2 +
         output_right;
}

}  // namespace

std::vector<sam::Complex> EvolveDenseOccurrence(
    const DenseOccurrenceInput &input) {
  if (input.physical_left != 2 || input.physical_right != 2 ||
      input.left.size() !=
          CheckedProduct({input.chi_left, input.physical_left,
                          input.chi_middle}) ||
      input.middle.size() != input.chi_middle ||
      input.right.size() !=
          CheckedProduct({input.chi_middle, input.physical_right,
                          input.chi_right})) {
    throw std::invalid_argument("independent dense occurrence input mismatch");
  }
  std::vector<sam::Complex> result(CheckedProduct(
      {input.chi_left, input.physical_left, input.physical_right,
       input.chi_right}));
  for (std::size_t outer_left = 0; outer_left < input.chi_left; ++outer_left) {
    for (std::size_t output_left = 0; output_left < 2; ++output_left) {
      for (std::size_t output_right = 0; output_right < 2; ++output_right) {
        for (std::size_t outer_right = 0; outer_right < input.chi_right;
             ++outer_right) {
          sam::Complex amplitude{};
          for (std::size_t middle = 0; middle < input.chi_middle; ++middle) {
            for (std::size_t input_left = 0; input_left < 2; ++input_left) {
              for (std::size_t input_right = 0; input_right < 2;
                   ++input_right) {
                const std::size_t left_offset =
                    (outer_left * 2 + input_left) * input.chi_middle + middle;
                const std::size_t right_offset =
                    (middle * 2 + input_right) * input.chi_right + outer_right;
                amplitude +=
                    input.left[left_offset] * input.middle[middle] *
                    input.gate[GateIndex(input_left, input_right, output_left,
                                         output_right)] *
                    input.right[right_offset];
              }
            }
          }
          result[((outer_left * 2 + output_left) * 2 + output_right) *
                     input.chi_right +
                 outer_right] = amplitude;
        }
      }
    }
  }
  return result;
}

std::vector<sam::Complex> ReconstructDenseOccurrence(
    const std::size_t chi_left, const std::size_t physical_left,
    const std::vector<sam::Complex> &left,
    const std::vector<double> &spectrum, const std::size_t physical_right,
    const std::size_t chi_right, const std::vector<sam::Complex> &right) {
  const std::size_t retained = spectrum.size();
  if (physical_left != 2 || physical_right != 2 || retained == 0 ||
      left.size() != CheckedProduct({chi_left, physical_left, retained}) ||
      right.size() != CheckedProduct({retained, physical_right, chi_right})) {
    throw std::invalid_argument("independent successor reconstruction mismatch");
  }
  std::vector<sam::Complex> result(
      CheckedProduct({chi_left, physical_left, physical_right, chi_right}));
  for (std::size_t outer_left = 0; outer_left < chi_left; ++outer_left) {
    for (std::size_t left_physical = 0; left_physical < 2; ++left_physical) {
      for (std::size_t right_physical = 0; right_physical < 2;
           ++right_physical) {
        for (std::size_t outer_right = 0; outer_right < chi_right;
             ++outer_right) {
          sam::Complex amplitude{};
          for (std::size_t bond = 0; bond < retained; ++bond) {
            amplitude +=
                left[(outer_left * 2 + left_physical) * retained + bond] *
                spectrum[bond] *
                right[(bond * 2 + right_physical) * chi_right + outer_right];
          }
          result[((outer_left * 2 + left_physical) * 2 + right_physical) *
                     chi_right +
                 outer_right] = amplitude;
        }
      }
    }
  }
  return result;
}

std::vector<sam::Complex> CanonicalNormalizedState(
    const std::vector<sam::Complex> &state) {
  const long double norm2 = SquaredNorm(state);
  const double inverse_norm = 1.0 / std::sqrt(static_cast<double>(norm2));
  std::vector<sam::Complex> result(state.size());
  std::transform(state.begin(), state.end(), result.begin(),
                 [inverse_norm](const sam::Complex value) {
                   return value * inverse_norm;
                 });
  constexpr double kPhaseFloor = 64.0 * std::numeric_limits<double>::epsilon();
  const auto pivot = std::find_if(result.begin(), result.end(),
                                  [](const sam::Complex value) {
                                    return std::abs(value) > kPhaseFloor;
                                  });
  if (pivot == result.end()) {
    throw std::runtime_error("independent normalized state has no phase pivot");
  }
  const sam::Complex phase = std::conj(*pivot) / std::abs(*pivot);
  for (auto &value : result) value *= phase;
  return result;
}

NormalizedOverlapComparison CompareNormalizedStates(
    const std::vector<sam::Complex> &expected,
    const std::vector<sam::Complex> &actual) {
  if (expected.size() != actual.size() || expected.empty()) {
    throw std::invalid_argument("independent overlap state sizes disagree");
  }
  const auto expected_normalized = CanonicalNormalizedState(expected);
  const auto actual_normalized = CanonicalNormalizedState(actual);
  sam::Complex overlap{};
  double maximum = 0.0;
  for (std::size_t index = 0; index < expected_normalized.size(); ++index) {
    overlap += std::conj(expected_normalized[index]) * actual_normalized[index];
    maximum = std::max(
        maximum, std::abs(expected_normalized[index] - actual_normalized[index]));
  }
  const double fidelity = std::min(1.0, std::norm(overlap));
  return {fidelity, std::max(0.0, 1.0 - fidelity), maximum};
}

}  // namespace sam::test_reference
