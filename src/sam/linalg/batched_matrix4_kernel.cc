#include "linalg/batched_matrix4_kernel.h"
#include "profiling/performance_profile.h"

#include "core/local_errors.h"
#include "linalg/memory_budget.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

extern "C" void zgemm_(
    const char *transpose_a, const char *transpose_b, const int *rows,
    const int *columns, const int *inner, const sam::Complex *alpha,
    const sam::Complex *matrix_a, const int *leading_a,
    const sam::Complex *matrix_b, const int *leading_b,
    const sam::Complex *beta, sam::Complex *matrix_c, const int *leading_c);

namespace sam::local {
namespace {

bool IsFinite(const Complex &value) {
  return std::isfinite(value.real()) && std::isfinite(value.imag());
}

void ApplyContiguousImpl(
    const Matrix4 &gate, const Complex *group_inputs,
    const std::size_t group_count, Complex *group_outputs, bool serial) {
  if (group_count == 0) return;
  if (group_inputs == nullptr || group_outputs == nullptr ||
      group_inputs == group_outputs) {
    throw LocalInputError(
        "contiguous matrix4 kernel requires distinct input and output");
  }
  if (group_count >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw ResourceLimit("contiguous matrix4 group count exceeds BLAS LP64");
  }
  const auto scalar_count = CheckedMultiply({group_count, std::size_t{4}});
  if (!std::all_of(gate.begin(), gate.end(), IsFinite) ||
      !std::all_of(group_inputs, group_inputs + scalar_count, IsFinite)) {
    throw NumericalFailure("contiguous matrix4 input must be finite");
  }

  constexpr char kNoTranspose = 'N';
  constexpr int kFour = 4;
  const auto columns = static_cast<int>(group_count);
  const Complex alpha{1.0, 0.0};
  const Complex beta{0.0, 0.0};
  {
  sam::benchmark::ScopedExclusiveActivity arithmetic(
      sam::benchmark::ActivePerformanceProfileRecorder(),
      sam::benchmark::ExclusiveActivityCategory::kCoreNumerical,
      sam::benchmark::ProfileSourceSite::kBatchedMatrix4Kernel);
  if (serial) {
    for (std::size_t group = 0; group < group_count; ++group) {
      FourAmplitudes output{};
      for (std::size_t input = 0; input < 4; ++input) {
        for (std::size_t index = 0; index < 4; ++index) {
          output[index] += group_inputs[4 * group + input] * gate[4 * input + index];
        }
      }
      std::copy(output.begin(), output.end(), group_outputs + 4 * group);
    }
  } else {
    zgemm_(&kNoTranspose, &kNoTranspose, &kFour, &columns, &kFour, &alpha,
         gate.data(), &kFour, group_inputs, &kFour, &beta, group_outputs,
         &kFour);
  }
  }
  if (!std::all_of(group_outputs, group_outputs + scalar_count, IsFinite)) {
    throw NumericalFailure("contiguous matrix4 output must be finite");
  }
}

}  // namespace

void ApplyInputMajorMatrix4Contiguous(
    const Matrix4 &gate, const Complex *group_inputs,
    const std::size_t group_count, Complex *group_outputs) {
  ApplyContiguousImpl(gate, group_inputs, group_count, group_outputs, false);
}

void ApplyInputMajorMatrix4ContiguousSerial(
    const Matrix4 &gate, const Complex *group_inputs,
    const std::size_t group_count, Complex *group_outputs) {
  ApplyContiguousImpl(gate, group_inputs, group_count, group_outputs, true);
}

}  // namespace sam::local
