#ifndef SAM_RESOURCE_THREAD_MAPPING_H_
#define SAM_RESOURCE_THREAD_MAPPING_H_

#include "linalg/exact_factorization.h"
#include "runtime/resource_inventory.h"

#include <cstddef>
#include <vector>

namespace sam::resource {

/// One phase in an exact local factorization path.
enum class FactorizationPhase {
  /// Direct singular-value decomposition.
  kDirectSvd,
  /// Thin QR preprocessing.
  kQr,
  /// Thin LQ preprocessing.
  kLq,
  /// Singular-value decomposition of the reduced core.
  kCoreSvd,
  /// Multiplication of retained factors back into the original basis.
  kBackTransform,
};

/// Raw thread counts for one factorization phase.
struct RawPhaseThreadSpec {
  /// Phase described by this record.
  FactorizationPhase phase;
  /// Threads used by the phase executor; Stage 2B3A requires exactly one.
  std::size_t executor_threads;
  /// Positive thread count delegated to the BLAS implementation.
  std::size_t blas_threads;
};

/// Immutable, phase-ordered thread plan for one exact factorization method.
class FactorizationThreadPlan {
 public:
  /// Returns the factorization method described by this plan.
  sam::local::ExactFactorizationMethod method() const noexcept;

  /// Returns the exact ordered phase specifications.
  const std::vector<RawPhaseThreadSpec> &phases() const noexcept;

 private:
  friend FactorizationThreadPlan BuildFactorizationThreadPlan(
      sam::local::ExactFactorizationMethod,
      std::vector<RawPhaseThreadSpec>);

  FactorizationThreadPlan(sam::local::ExactFactorizationMethod method,
                          std::vector<RawPhaseThreadSpec> phases);

  sam::local::ExactFactorizationMethod method_;
  std::vector<RawPhaseThreadSpec> phases_;
};

/// Validates an exact phase sequence and constructs an immutable thread plan.
///
/// @throws sam::local::LocalInputError for unknown enums, a non-exact phase
/// sequence, executor thread counts other than one, or zero BLAS threads.
FactorizationThreadPlan BuildFactorizationThreadPlan(
    sam::local::ExactFactorizationMethod method,
    std::vector<RawPhaseThreadSpec> phases);

/// Revalidates the complete structural contract of an existing thread plan.
///
/// This fail-closed boundary is required when a certified object is accepted
/// as nested input after it may have been moved from.
///
/// @throws sam::local::LocalInputError for an empty or non-exact phase
/// sequence, unknown enums, executor thread counts other than one, or zero
/// BLAS threads.
void ValidateFactorizationThreadPlanStructure(
    const FactorizationThreadPlan &plan);

/// Verifies every phase against an already-resolved per-rank resource quota.
///
/// This function performs no thread creation, affinity change, or backend
/// configuration. A resolved envelope reserves progress threads in its compute
/// and BLAS caps; the final combined-core check therefore guards that invariant
/// defensively after both explicit cap checks pass.
///
/// @throws sam::local::ResourceLimit when a phase exceeds a thread cap or the
/// exclusive physical-core quota after progress-thread reservation.
void ValidateThreadPlanFits(const FactorizationThreadPlan &plan,
                            const ResourceEnvelope &resources);

}  // namespace sam::resource

#endif  // SAM_RESOURCE_THREAD_MAPPING_H_
