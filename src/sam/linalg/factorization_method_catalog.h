#ifndef SAM_LOCAL_FACTORIZATION_METHOD_CATALOG_H_
#define SAM_LOCAL_FACTORIZATION_METHOD_CATALOG_H_

#include "linalg/exact_factorization.h"

#include <cstddef>
#include <vector>

namespace sam::local {

/// Immutable matrix-shape contract for resource-planning method discovery.
///
/// The object owns only dimensions and a conservative retained-rank upper
/// bound. It does not certify backend support, memory, cost, or executability.
class FactorizationProblem {
 public:
  /// Returns the matrix row count.
  std::size_t rows() const noexcept;

  /// Returns the matrix column count.
  std::size_t columns() const noexcept;

  /// Returns the validated maximum retained rank supplied by the caller.
  std::size_t dmax() const noexcept;

  /// Returns min(rows, columns, dmax), a hard retained-rank upper bound.
  std::size_t rank_upper_bound() const noexcept;

 private:
  friend FactorizationProblem BuildFactorizationProblem(
      std::size_t, std::size_t, std::size_t);

  FactorizationProblem(std::size_t rows, std::size_t columns,
                       std::size_t dmax, std::size_t rank_upper_bound);

  std::size_t rows_;
  std::size_t columns_;
  std::size_t dmax_;
  std::size_t rank_upper_bound_;
};

/// Validates positive dimensions and constructs an immutable shape contract.
///
/// @throws LocalInputError if rows, columns, or dmax is zero.
FactorizationProblem BuildFactorizationProblem(
    std::size_t rows, std::size_t columns, std::size_t dmax);

/// Enumerates mathematically shape-legal exact factorization methods.
///
/// Ordering is deterministic: direct SVD, then QR for tall/square matrices,
/// then LQ for wide/square matrices. Shape legality is not an execution
/// guarantee and does not inspect backend capabilities or resource limits.
std::vector<ExactFactorizationMethod> EnumerateShapeLegalMethods(
    const FactorizationProblem &problem);

}  // namespace sam::local

#endif  // SAM_LOCAL_FACTORIZATION_METHOD_CATALOG_H_
