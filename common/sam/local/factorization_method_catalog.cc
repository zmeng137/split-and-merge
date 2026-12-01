#include "local/factorization_method_catalog.h"

#include "local/local_errors.h"

#include <algorithm>

namespace sam::local {

FactorizationProblem::FactorizationProblem(
    std::size_t rows, std::size_t columns, std::size_t dmax,
    std::size_t rank_upper_bound)
    : rows_(rows),
      columns_(columns),
      dmax_(dmax),
      rank_upper_bound_(rank_upper_bound) {}

std::size_t FactorizationProblem::rows() const noexcept { return rows_; }

std::size_t FactorizationProblem::columns() const noexcept {
  return columns_;
}

std::size_t FactorizationProblem::dmax() const noexcept { return dmax_; }

std::size_t FactorizationProblem::rank_upper_bound() const noexcept {
  return rank_upper_bound_;
}

FactorizationProblem BuildFactorizationProblem(
    std::size_t rows, std::size_t columns, std::size_t dmax) {
  if (rows == 0 || columns == 0 || dmax == 0) {
    throw LocalInputError(
        "factorization problem dimensions and dmax must be positive");
  }
  return FactorizationProblem(rows, columns, dmax,
                              std::min(std::min(rows, columns), dmax));
}

std::vector<ExactFactorizationMethod> EnumerateShapeLegalMethods(
    const FactorizationProblem &problem) {
  std::vector<ExactFactorizationMethod> methods{
      ExactFactorizationMethod::kDirectSvd};
  if (problem.rows() >= problem.columns()) {
    methods.push_back(ExactFactorizationMethod::kQrCoreSvd);
  }
  if (problem.columns() >= problem.rows()) {
    methods.push_back(ExactFactorizationMethod::kLqCoreSvd);
  }
  return methods;
}

}  // namespace sam::local
