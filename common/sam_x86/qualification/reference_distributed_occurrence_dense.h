#ifndef SAM_TEST_REFERENCE_DISTRIBUTED_OCCURRENCE_DENSE_H_
#define SAM_TEST_REFERENCE_DISTRIBUTED_OCCURRENCE_DENSE_H_

#include "contracts/gate_matrix.h"
#include "local/dense_matrix.h"

#include <cstddef>
#include <vector>

namespace sam::test_reference {

/// Complete bounded two-block input used by the independent occurrence oracle.
struct DenseOccurrenceInput {
  std::size_t chi_left;
  std::size_t physical_left;
  std::size_t chi_middle;
  std::size_t physical_right;
  std::size_t chi_right;
  std::vector<sam::Complex> left;
  std::vector<double> middle;
  std::vector<sam::Complex> right;
  sam::Matrix4 gate;
};

/// Dense output ordered as [left_outer, left_physical, right_physical,
/// right_outer]. This implementation uses only explicit test-side loops.
std::vector<sam::Complex> EvolveDenseOccurrence(
    const DenseOccurrenceInput &input);

/// Reconstructs the same dense ordering from two successor tensors and their
/// Schmidt spectrum. Tensor orders are [left_outer,left_physical,bond] and
/// [bond,right_physical,right_outer].
std::vector<sam::Complex> ReconstructDenseOccurrence(
    std::size_t chi_left, std::size_t physical_left,
    const std::vector<sam::Complex> &left, const std::vector<double> &spectrum,
    std::size_t physical_right, std::size_t chi_right,
    const std::vector<sam::Complex> &right);

struct NormalizedOverlapComparison {
  double fidelity;
  double infidelity;
  double phase_aligned_max_error;
};

/// Compares nonzero states after independent normalization and removal of one
/// global phase. It never calls production tensor/SVD/retention helpers.
NormalizedOverlapComparison CompareNormalizedStates(
    const std::vector<sam::Complex> &expected,
    const std::vector<sam::Complex> &actual);

/// Returns a normalized copy with a deterministic first-significant-entry
/// phase convention, suitable for cross-rank-count artifacts.
std::vector<sam::Complex> CanonicalNormalizedState(
    const std::vector<sam::Complex> &state);

}  // namespace sam::test_reference

#endif  // SAM_TEST_REFERENCE_DISTRIBUTED_OCCURRENCE_DENSE_H_
