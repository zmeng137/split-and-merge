#include "core/sam_types.h"
#include "symmetry/zn_tensor_layout.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using S = std::size_t;
using sam::Complex;
namespace symmetry = sam::symmetry;
using ReferenceValue = std::complex<long double>;

void Require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

S gemm_calls = 0;
long double gemm_shape_work = 0;

// Portable substitute for the BLAS ABI. The independent reference below
// evaluates every bilinear entry directly and never calls this routine.
void zgemm_(const char* trans_a, const char* trans_b, const int* rows,
    const int* cols, const int* depth, const Complex* alpha, const Complex* a,
    const int* lda, const Complex* b, const int* ldb, const Complex* beta,
    Complex* c, const int* ldc) {
  Require((*trans_a == 'C' || *trans_a == 'N') && *trans_b == 'N',
          "unexpected BLAS operation");
  ++gemm_calls;
  gemm_shape_work += static_cast<long double>(*rows) * *cols * *depth;
  for (int j = 0; j < *cols; ++j) {
    for (int i = 0; i < *rows; ++i) {
      Complex product{};
      for (int k = 0; k < *depth; ++k) {
        const Complex value = *trans_a == 'N' ? a[i + k * *lda] : std::conj(a[k + i * *lda]);
        product += value * b[k + j * *ldb];
      }
      c[i + j * *ldc] = *alpha * product + *beta * c[i + j * *ldc];
    }
  }
}

#ifdef SAM_CONTROL_BASELINE
#include "baseline_kernel.inc"
#else
#include "symmetry/distributed/scalapack_zn_moment_kernel.inc"
#endif

void CheckShape(S l, S r, bool canonical, S lanes=1, int nonfinite=0) {
  const S lda = 3 * l, left_square = l * l, right_square = r * r;
  const symmetry::ZnTensorBlock block{0, 0, 0, l, 3, r, 0, lda * r};
  std::vector<Complex> environments(3 * left_square);
  for (S i = 0; i < l; ++i) environments[i + i * l] = 1;
  if (!canonical) for (S i = 0; i < l; ++i) environments[i + i * l] = 1.7 + double(i) / 9;
  for (S channel = 1; channel <= 2; ++channel) {
    for (S j = 0; j < l; ++j) {
      for (S i = 0; i <= j; ++i) {
        const Complex value{double(2 * i + j + channel) / 13,
                            i == j ? 0 : double(j - i) * double(channel) / 11};
        environments[channel * left_square + i + j * l] = value;
        environments[channel * left_square + j + i * l] = std::conj(value);
      }
    }
  }
  std::vector<Complex> tensor(lda * r);
  for (S j = 0; j < r; ++j)
    for (S i = 0; i < lda; ++i)
      tensor[i + j * lda] = {double(i + 3 * j + 1) / 17,
                            double(int((2 * i + j) % 9) - 4) / 7};
  std::vector<Complex> accum(3 * right_square), temporary(l * r);
#ifndef SAM_CONTROL_BASELINE
  std::vector<Complex> second(canonical ? l * r : right_square);
#else
  std::vector<Complex> second(right_square);
#endif
  std::vector<ReferenceValue> expected(3 * right_square);
  constexpr std::array<double, 3> weights{-1.25, 0, 0.75};
  gemm_calls = 0;gemm_shape_work=0;
  for (S p = 0; p < weights.size(); ++p) {
    const Complex* a = tensor.data() + p * l;
    const long double m = weights[p];
#if defined(SAM_ZN_MOMENT_COLUMN_INTERVAL)
    for (S lane=0; lane<lanes; ++lane) {
      const S first=lane*r/lanes,last=(lane+1)*r/lanes,width=last-first;
      if (!width) continue;
      std::vector<Complex> stripe(3*r*width);
      if (lanes==1 && canonical) AccumulateCanonicalPhysicalMoment(block,lda,weights[p],a,
          environments.data(),stripe.data(),temporary.data(),second.data());
      else if(lanes==1) AccumulatePhysicalMoment(block,lda,weights[p],a,
          environments.data(),stripe.data(),temporary.data(),second.data());
      else if (canonical) AccumulateCanonicalPhysicalMomentColumns(block,lda,first,last,weights[p],a,
          environments.data(),stripe.data(),temporary.data(),second.data());
      else AccumulatePhysicalMomentColumns(block,lda,first,last,weights[p],a,
          environments.data(),stripe.data(),temporary.data(),second.data());
      for (S c=0;c<3;++c) for(S j=0;j<width;++j) for(S i=0;i<r;++i)
        accum[c*right_square+i+(first+j)*r]+=stripe[c*r*width+i+j*r];
    }
#else
    Require(lanes==1,"missing column-interval kernel capability (not a numerical failure)");
#ifndef SAM_CONTROL_BASELINE
    if (canonical) {
      AccumulateCanonicalPhysicalMoment(block, lda, weights[p], a,
          environments.data(), accum.data(), temporary.data(), second.data());
    } else
#endif
    {
      AccumulatePhysicalMoment(block, lda, weights[p], a,
          environments.data(), accum.data(), temporary.data(), second.data());
    }
#endif
    for (S j = 0; j < r; ++j) {
      for (S i = 0; i < r; ++i) {
        for (S v = 0; v < l; ++v) {
          for (S u = 0; u < l; ++u) {
            const auto inner = u + v * l;
            const ReferenceValue norm = environments[inner];
            const ReferenceValue first = environments[left_square + inner];
            const ReferenceValue second_moment = environments[2 * left_square + inner];
            const auto pair = std::conj(ReferenceValue(a[u + i * lda])) * ReferenceValue(a[v + j * lda]);
            const auto output = i + j * r;
            expected[output] += pair * norm;
            expected[right_square + output] += pair * (first + m * norm);
            expected[2 * right_square + output] += pair * (second_moment + 2 * m * first + m * m * norm);
          }
        }
      }
    }
  }
  const S checked = canonical ? right_square : 0;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  if (nonfinite == 1) accum[checked] = Complex(nan, 0);
  if (nonfinite == 2) accum[checked] = Complex(0, inf);
  if (nonfinite == 3) expected[checked] = ReferenceValue(0, nan);
  if (nonfinite == 4) expected[checked] = ReferenceValue(inf, 0);
  long double error = 0;
  for (S i = checked; i < accum.size(); ++i) {
    Require(std::isfinite(accum[i].real()) && std::isfinite(accum[i].imag()) &&
            std::isfinite(expected[i].real()) && std::isfinite(expected[i].imag()),
            "non-finite moment or reference value");
    const auto scaled = std::abs(ReferenceValue(accum[i]) - expected[i]) /
                        (1 + std::abs(expected[i]));
    Require(std::isfinite(scaled), "non-finite scaled moment error");
    error = std::max(error, scaled);
  }
  std::cout << std::setprecision(8) << "KERNEL L=" << l << " R=" << r
            << " canonical_request=" << canonical << " gemm_per_term=" << gemm_calls / weights.size()
            << " max_scaled_error=" << error << std::endl;
  Require(error <= 1e-10L, "kernel disagrees with independent bilinear reference");
  Require(gemm_shape_work == static_cast<long double>(weights.size())*(canonical?2:3)*l*r*(l+r),
          "column intervals changed the sum of GEMM shape work");
  Require(gemm_calls == weights.size() * std::min(lanes,r) * (canonical ? 4 : 6),
          "certified prefix expected four GEMMs per term; general contraction issued six");
}
}  // namespace

int main() {
  try {
    for (int fault = 1; fault <= 4; ++fault) {
      bool rejected = false;
      try { CheckShape(2, 5, true, 1, fault); }
      catch (const std::runtime_error&) { rejected = true; }
      Require(rejected, "non-finite moment comparison was accepted");
    }
    CheckShape(2, 5, false);
    CheckShape(5, 2, false);
    CheckShape(2, 5, true);
    CheckShape(5, 2, true);
    for (S lanes : {S(1),S(2),S(3),S(4)}) for (bool canonical : {false,true}) {
      CheckShape(2,7,canonical,lanes);
      CheckShape(7,5,canonical,lanes);
      CheckShape(5,1,canonical,lanes);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
  }
}
