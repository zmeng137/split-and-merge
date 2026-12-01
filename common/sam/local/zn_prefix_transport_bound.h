#pragma once
// Conditional transport of a matching proof-prefix complement bound.
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <limits>

#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0)
#error "prefix transport requires finite checks and strict floating-point arithmetic"
#endif

namespace sam::local::prefix_transport {

struct FullPrefixEvidence {
  long double left_residual = 0, right_residual = 0;
  long double left_gram = 0, right_gram = 0;
  long double left_weighted_gram = 0, right_weighted_gram = 0;
  long double tail_upper = 0;
};
enum class PrefixExtent { kCropped, kFull };
enum class FullTailModel {
  kUnspecified,
  kExactLeftComplementSameCandidate,
  kBilateralComplementOnly
};
enum class Status {
  kUsable, kWrongTailModel, kInvalidPrefixExtent, kInvalidEvidence,
  kInvalidSigma, kInvalidNormUpper, kNonorthogonalPrefix,
  kUnsupportedArithmetic, kArithmeticFailure
};
struct Result {
  bool usable = false;
  long double tail_upper = std::numeric_limits<long double>::infinity();
  Status status = Status::kInvalidEvidence;
};
inline const char* Reason(Status status) noexcept {
  switch (status) {
    case Status::kUsable: return "usable conditional transport bound";
    case Status::kWrongTailModel: return "same-candidate exact left-complement bound required";
    case Status::kInvalidPrefixExtent: return "invalid prefix extent";
    case Status::kInvalidEvidence: return "nonfinite or negative full-prefix evidence";
    case Status::kInvalidSigma: return "nonfinite or negative next sigma";
    case Status::kInvalidNormUpper: return "nonfinite or negative matrix norm upper";
    case Status::kNonorthogonalPrefix: return "full-prefix Gram bound must be below one";
    case Status::kUnsupportedArithmetic: return "binary IEEE nearest arithmetic required";
    case Status::kArithmeticFailure: return "nonpositive denominator or unsupported arithmetic range";
  }
  return "unknown transport status";
}

namespace detail {
inline bool NonnegativeFinite(long double value) noexcept {
  return std::isfinite(value) && value >= 0;
}
inline Result Refuse(Status status) noexcept {
  return {false, std::numeric_limits<long double>::infinity(), status};
}
inline Status Validate(const FullPrefixEvidence& full, long double sigma_next,
    long double matrix_norm_upper, PrefixExtent extent, FullTailModel model) noexcept {
  if (model != FullTailModel::kExactLeftComplementSameCandidate) return Status::kWrongTailModel;
  if (extent != PrefixExtent::kCropped && extent != PrefixExtent::kFull) return Status::kInvalidPrefixExtent;
  const long double fields[]{full.left_residual, full.right_residual,
      full.left_gram, full.right_gram, full.left_weighted_gram,
      full.right_weighted_gram, full.tail_upper};
  for (const auto value : fields)
    if (!NonnegativeFinite(value)) return Status::kInvalidEvidence;
  if (!NonnegativeFinite(sigma_next)) return Status::kInvalidSigma;
  if (!NonnegativeFinite(matrix_norm_upper)) return Status::kInvalidNormUpper;
  if (full.left_gram >= 1 || full.right_gram >= 1) return Status::kNonorthogonalPrefix;
  if (!std::numeric_limits<long double>::is_iec559 ||
      std::numeric_limits<long double>::radix != 2 ||
      std::numeric_limits<long double>::round_style != std::round_to_nearest ||
      std::fegetround() != FE_TONEAREST) return Status::kUnsupportedArithmetic;
  return Status::kUsable;
}

// Each non-exact basic operation is extended by one representable value in
// the needed direction. We require strict, correctly rounded basic arithmetic
// and reject subnormal intermediates instead of relying on an FTZ/DAZ mode.
// sqrt is checked by directed quotient brackets; no libm ulp promise is used.
class Outward {
 public:
  bool good() const noexcept { return good_; }
  long double AddUp(long double a, long double b) noexcept {
    if (!Ready(a) || !Ready(b)) return Fail();
    if (a == 0) return b;
    if (b == 0) return a;
    return StepUp(a + b);
  }
  long double AddDown(long double a, long double b) noexcept {
    if (!Ready(a) || !Ready(b)) return Fail();
    if (a == 0) return b;
    if (b == 0) return a;
    return StepDown(a + b);
  }
  long double MultiplyUp(long double a, long double b) noexcept {
    if (!Ready(a) || !Ready(b)) return Fail();
    if (a == 0 || b == 0) return 0;
    if (a == 1) return b;
    if (b == 1) return a;
    return StepUp(a * b);
  }
  long double DivideUp(long double a, long double b) noexcept {
    if (!Ready(a) || !Ready(b) || b <= 0) return Fail();
    if (a == 0) return 0;
    if (a == b) return 1;
    return StepUp(a / b);
  }
  long double OneMinusDown(long double g) noexcept {
    if (!Ready(g) || g >= 1) return Fail();
    if (g == 0) return 1;
    return StepDown(1 - g);
  }
  long double SqrtUp(long double x) noexcept {
    if (!Ready(x)) return Fail();
    if (x == 0) return 0;
    long double candidate = std::sqrt(x);
    for (int step = 0; step < 16; ++step) {
      if (!Ready(candidate) || candidate <= 0) return Fail();
      const auto quotient = DivideUp(x, candidate);
      if (!good_) return 0;
      if (candidate >= quotient) return candidate;  // candidate^2 >= x.
      candidate = StepUp(candidate);
    }
    return Fail();
  }
  long double SqrtDown(long double x) noexcept {
    if (!Ready(x) || x <= 0) return Fail();
    long double candidate = std::sqrt(x);
    for (int step = 0; step < 16; ++step) {
      if (!Ready(candidate) || candidate <= 0) return Fail();
      const auto quotient = DivideDown(x, candidate);
      if (!good_) return 0;
      if (candidate <= quotient) return candidate;  // candidate^2 <= x.
      candidate = StepDown(candidate);
    }
    return Fail();
  }
  long double HypotUp(long double a, long double b) noexcept {
    if (!Ready(a) || !Ready(b)) return Fail();
    const auto scale = std::max(a, b), small = std::min(a, b);
    if (small == 0) return scale;
    const auto ratio = DivideUp(small, scale);
    const auto square = MultiplyUp(ratio, ratio);
    const auto sum = AddUp(1, square);
    const auto root = SqrtUp(sum);
    return MultiplyUp(scale, root);
  }

 private:
  bool good_ = true;
  bool Ready(long double x) noexcept {
    if (!good_) return false;
    if (!NonnegativeFinite(x) || (x != 0 && std::fpclassify(x) != FP_NORMAL)) {
      good_ = false; return false;
    }
    return true;
  }
  long double Fail() noexcept { good_ = false; return 0; }
  long double StepUp(long double rounded) noexcept {
    if (!Ready(rounded) || rounded <= 0) return Fail();
    const auto up = std::nextafter(rounded, std::numeric_limits<long double>::infinity());
    return Ready(up) ? up : Fail();
  }
  long double StepDown(long double rounded) noexcept {
    if (!Ready(rounded) || rounded <= 0) return Fail();
    const auto down = std::nextafter(rounded, 0.L);
    if (!Ready(down) || down <= 0) return Fail();
    return down;
  }
  long double DivideDown(long double a, long double b) noexcept {
    if (!Ready(a) || !Ready(b) || b <= 0) return Fail();
    if (a == 0) return 0;
    if (a == b) return 1;
    return StepDown(a / b);
  }
};
}  // namespace detail

// Caller obligations, not facts recoverable from seven scalar numbers:
// * U_p,V_p,Sigma_p,A and ALL bounds belong to the SAME immutable candidate.
// * 0<h<=p; cropped factors are its leading raw columns; sigma_next is the
//   first omitted singular value (descending, nonnegative spectrum).
// * full.tail_upper >= ||(I-P_p)A||2, P_p the EXACT range projector of raw U_p.
//   A bilateral-only complement bound is insufficient for this theorem.
// * right_residual >= ||A*U_p-V_p Sigma_p||F; Gram/weighted-Gram bounds cover
//   every materialized column; matrix_norm_upper >= ||A||2 (NormUpper(A) works).
// * Existing floating-error envelopes and the original Gaussian event remain
//   assumptions. The same event supports all h; this function draws no probes.
// For k<=h the returned unilateral tail also bounds the scalar certificate's
// bilateral complement. It is NOT itself a distance/acceptance certificate.
// k=0 nonzero sectors still need h>=1; the caller must check geometry and k.
// For kFull pass a finite nonnegative sigma placeholder (normally zero). No
// sigma_{p+1} is read; after validation the original tail is returned exactly.
inline Result Transport(const FullPrefixEvidence& full,
    long double sigma_next, long double matrix_norm_upper,
    PrefixExtent extent, FullTailModel model) noexcept {
  const auto status = detail::Validate(full, sigma_next, matrix_norm_upper, extent, model);
  if (status != Status::kUsable) return detail::Refuse(status);
  if (extent == PrefixExtent::kFull) return {true, full.tail_upper, Status::kUsable};

  detail::Outward arithmetic;
  const auto one_minus = arithmetic.OneMinusDown(full.left_gram);
  const auto denominator = arithmetic.SqrtDown(one_minus);
  const auto sqrt_u = arithmetic.SqrtUp(arithmetic.AddUp(1, full.left_gram));
  const auto sqrt_v = arithmetic.SqrtUp(arithmetic.AddUp(1, full.right_gram));
  const auto gram_ratio = arithmetic.DivideUp(full.left_gram, one_minus);
  const auto correction = arithmetic.MultiplyUp(
      arithmetic.MultiplyUp(gram_ratio, sqrt_u), matrix_norm_upper);
  const auto spectral = arithmetic.MultiplyUp(sigma_next, sqrt_v);
  const auto numerator = arithmetic.AddUp(
      arithmetic.AddUp(spectral, full.right_residual), correction);
  const auto component = arithmetic.DivideUp(numerator, denominator);
  const auto tail = arithmetic.HypotUp(full.tail_upper, component);
  if (!arithmetic.good() || !detail::NonnegativeFinite(tail))
    return detail::Refuse(Status::kArithmeticFailure);
  return {true, tail, Status::kUsable};
}

// Alternative on the SAME full-prefix event and model. Write
// A0=Ubar_p Sigma_p Vbar_p*+(I-P_p)A(I-Pv_p), with full raw-factor polar
// bases. The original sector residual/weighted-Gram formula bounds
// ||A-A0||2 <= ||A-A0||F <= eta_p. For d=g_u/(1+sqrt(1-g_u)),
// ||P(raw U_h)-P(Ubar_p[:,0:h])||2 <= d. The latter model's two omitted
// blocks are orthogonal on BOTH sides, so its tail is <=max(tau_p,sigma_next).
// Consequently max(tau_p,sigma_next)+eta_p+d*(||A||2+eta_p) is valid.
// This is NOT a replacement of hypot by max without compensating errors.
// Every input and caller obligation of Transport applies unchanged. The
// original 64*long-double-epsilon inflations are retained and extended up.
inline Result TransportPolar(const FullPrefixEvidence& full,
    long double sigma_next, long double matrix_norm_upper,
    PrefixExtent extent, FullTailModel model) noexcept {
  const auto status = detail::Validate(full, sigma_next, matrix_norm_upper, extent, model);
  if (status != Status::kUsable) return detail::Refuse(status);
  if (extent == PrefixExtent::kFull) return {true, full.tail_upper, Status::kUsable};

  detail::Outward a;
  const auto su = a.SqrtDown(a.OneMinusDown(full.left_gram));
  const auto sv = a.SqrtDown(a.OneMinusDown(full.right_gram));
  const auto denominator_u = a.AddDown(1, su), denominator_v = a.AddDown(1, sv);
  const auto cu = a.DivideUp(1, denominator_u), cv = a.DivideUp(1, denominator_v);
  const auto du = a.DivideUp(cu, su), dv = a.DivideUp(cv, sv);
  const auto inflate = a.AddUp(1, a.MultiplyUp(64, std::numeric_limits<long double>::epsilon()));
  const auto left = a.MultiplyUp(a.AddUp(
      a.DivideUp(a.AddUp(full.left_residual, a.MultiplyUp(cu, full.left_weighted_gram)), sv),
      a.MultiplyUp(dv, full.right_weighted_gram)), inflate);
  const auto right = a.MultiplyUp(a.AddUp(
      a.DivideUp(a.AddUp(full.right_residual, a.MultiplyUp(cv, full.right_weighted_gram)), su),
      a.MultiplyUp(du, full.left_weighted_gram)), inflate);
  const auto eta = a.MultiplyUp(a.HypotUp(left, right), inflate);
  const auto distance = a.DivideUp(full.left_gram, denominator_u);
  const auto correction = a.MultiplyUp(distance, a.AddUp(matrix_norm_upper, eta));
  const auto tail = a.AddUp(a.AddUp(std::max(full.tail_upper, sigma_next), eta), correction);
  if (!a.good() || !detail::NonnegativeFinite(tail)) return detail::Refuse(Status::kArithmeticFailure);
  return {true, tail, Status::kUsable};
}
}  // namespace sam::local::prefix_transport
