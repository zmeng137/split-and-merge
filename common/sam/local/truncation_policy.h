#ifndef SAM_LOCAL_TRUNCATION_POLICY_H_
#define SAM_LOCAL_TRUNCATION_POLICY_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace sam::distributed {
class CanonicalDistributedCheckpointDecoder;
}

namespace sam::local {

/// User-visible limits for one SVD truncation decision.
struct TruncationConfig {
  std::size_t dmax;
  double trunc_tol;
  /// Retain min(dmax, full rank), including zero singular values.
  bool fixed_rank = false;
};

enum class RetentionDecisionKind {
  kTruncatedNormalized,
  kExactFullRank,
};

/// Identifies whether the decision binds a full spectrum or only its prefix.
enum class SpectrumEvidenceKind : std::uint8_t {
  kComplete = 0,
  kLeadingPartial = 1,
};

/// Immutable, internally consistent decision for one descending SVD spectrum.
class TruncationDecision {
 public:
  TruncationDecision(const TruncationDecision &) = default;
  TruncationDecision &operator=(const TruncationDecision &) = default;
  TruncationDecision(TruncationDecision &&) noexcept = default;
  TruncationDecision &operator=(TruncationDecision &&) noexcept = default;

  std::size_t full_rank() const;
  SpectrumEvidenceKind evidence_kind() const noexcept;
  std::size_t evaluated_rank() const noexcept;
  std::size_t retained_rank() const;
  long double total_weight() const;
  long double kept_weight() const;
  long double discarded_weight() const;
  double relative_discarded_weight() const;
  long double renormalization_factor() const;
  double minimum_retained_singular_value() const;
  bool tolerance_satisfied() const;
  bool hit_dmax() const;
  RetentionDecisionKind kind() const noexcept;
  const std::optional<TruncationConfig> &recorded_config() const noexcept;
  const std::vector<std::uint64_t> &source_spectrum_bits() const noexcept;

 private:
  friend TruncationDecision SelectTruncation(
      const std::vector<double> &, const TruncationConfig &);
  friend TruncationDecision SelectPartialTruncation(
      const std::vector<double> &, std::size_t, long double,
      const TruncationConfig &);
  friend TruncationDecision MakeExactRetentionDecision(
      const std::vector<double> &);
  friend class sam::distributed::CanonicalDistributedCheckpointDecoder;

  TruncationDecision(RetentionDecisionKind kind, std::size_t full_rank,
                     std::size_t retained_rank,
                     long double total_weight, long double kept_weight,
                     long double discarded_weight,
                     double relative_discarded_weight,
                     long double renormalization_factor,
                     double minimum_retained_singular_value,
                     bool tolerance_satisfied, bool hit_dmax,
                     std::vector<std::uint64_t> source_spectrum_bits);
  TruncationDecision(RetentionDecisionKind kind,
                     SpectrumEvidenceKind evidence_kind,
                     std::size_t full_rank, std::size_t evaluated_rank,
                     std::size_t retained_rank, long double total_weight,
                     long double kept_weight, long double discarded_weight,
                     double relative_discarded_weight,
                     long double renormalization_factor,
                     double minimum_retained_singular_value,
                     bool tolerance_satisfied, bool hit_dmax,
                     std::vector<std::uint64_t> source_spectrum_bits,
                     std::optional<TruncationConfig> recorded_config);

  RetentionDecisionKind kind_;
  SpectrumEvidenceKind evidence_kind_;
  std::size_t full_rank_;
  std::size_t evaluated_rank_;
  std::size_t retained_rank_;
  long double total_weight_;
  long double kept_weight_;
  long double discarded_weight_;
  double relative_discarded_weight_;
  long double renormalization_factor_;
  double minimum_retained_singular_value_;
  bool tolerance_satisfied_;
  bool hit_dmax_;
  std::vector<std::uint64_t> source_spectrum_bits_;
  std::optional<TruncationConfig> recorded_config_;
};

/// Selects the smallest retained rank meeting the relative discarded-weight
/// target, capped by dmax. A binding dmax is reported, not thrown.
TruncationDecision SelectTruncation(
    const std::vector<double> &singular_values,
    const TruncationConfig &config);

/// Selects a normalized retained prefix from leading-only spectrum evidence.
/// The supplied total weight authenticates the unevaluated tail without
/// inventing singular values for it.
TruncationDecision SelectPartialTruncation(
    const std::vector<double> &leading_singular_values,
    std::size_t full_rank, long double total_weight,
    const TruncationConfig &config);

/// Builds the full-rank, scale-preserving retention decision used by the
/// formal two-stage SVD interface.
TruncationDecision MakeExactRetentionDecision(
    const std::vector<double> &singular_values);

}  // namespace sam::local

#endif  // SAM_LOCAL_TRUNCATION_POLICY_H_
