#include "local/factorization_planner.h"

#include "local/factorization_method_catalog.h"
#include "local/factorization_memory.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <tuple>
#include <utility>

namespace sam::local {
namespace {

std::size_t MatrixBytes(std::size_t rows, std::size_t columns) {
  return CheckedMultiply({rows, columns, sizeof(Complex)});
}

std::size_t SingularBytes(std::size_t rank) {
  return CheckedMultiply({rank, sizeof(double)});
}

std::size_t EstimateWorkspace(ExactFactorizationMethod method,
                              std::size_t rows, std::size_t columns,
                              std::size_t retained_rank) {
  const std::size_t rank = std::min(rows, columns);
  if (method == ExactFactorizationMethod::kDirectSvd) {
    return CheckedAdd({MatrixBytes(rows, columns), MatrixBytes(rows, rank),
                       MatrixBytes(rank, columns), SingularBytes(rank)});
  }
  if (method == ExactFactorizationMethod::kQrCoreSvd) {
    return CheckedAdd(
        {MatrixBytes(rows, columns), MatrixBytes(rows, rank),
         MatrixBytes(rank, columns), MatrixBytes(rank, rank),
         MatrixBytes(rows, retained_rank),
         MatrixBytes(retained_rank, columns), SingularBytes(rank)});
  }
  return CheckedAdd(
      {MatrixBytes(rows, columns), MatrixBytes(rows, rank),
       MatrixBytes(rank, columns), MatrixBytes(rank, rank),
       MatrixBytes(rows, retained_rank),
       MatrixBytes(retained_rank, columns), SingularBytes(rank)});
}

long double Cube(long double value) { return value * value * value; }

long double EstimateCost(ExactFactorizationMethod method,
                         std::size_t rows, std::size_t columns,
                         std::size_t retained_rank,
                         const AnalyticalMachineProfile &profile) {
  const long double m = static_cast<long double>(rows);
  const long double n = static_cast<long double>(columns);
  const long double rank = std::min(m, n);
  const long double retained = static_cast<long double>(retained_rank);
  if (method == ExactFactorizationMethod::kDirectSvd) {
    return static_cast<long double>(profile.direct_svd_cost) * m * n * rank;
  }
  if (method == ExactFactorizationMethod::kQrCoreSvd) {
    return static_cast<long double>(profile.qr_cost) * m * n * n +
           static_cast<long double>(profile.core_svd_cost) * Cube(n) +
           static_cast<long double>(profile.back_transform_cost) * m * n *
               retained;
  }
  return static_cast<long double>(profile.lq_cost) * n * m * m +
         static_cast<long double>(profile.core_svd_cost) * Cube(m) +
         static_cast<long double>(profile.back_transform_cost) * n * m *
             retained;
}

void ValidateProfile(const AnalyticalMachineProfile &profile) {
  const double values[] = {profile.direct_svd_cost, profile.qr_cost,
                           profile.lq_cost, profile.core_svd_cost,
                           profile.back_transform_cost};
  if (profile.version.empty()) {
    throw LocalInputError("factorization profile version must not be empty");
  }
  for (const double value : values) {
    if (!std::isfinite(value) || value <= 0.0) {
      throw LocalInputError(
          "factorization profile costs must be positive and finite");
    }
  }
}

int MethodOrder(ExactFactorizationMethod method) {
  if (method == ExactFactorizationMethod::kDirectSvd) {
    return 0;
  }
  if (method == ExactFactorizationMethod::kQrCoreSvd) {
    return 1;
  }
  return 2;
}

const char *MethodName(ExactFactorizationMethod method) {
  if (method == ExactFactorizationMethod::kDirectSvd) {
    return "direct";
  }
  if (method == ExactFactorizationMethod::kQrCoreSvd) {
    return "qr-core";
  }
  return "lq-core";
}

}  // namespace

FactorizationCandidate::FactorizationCandidate(
    ExactFactorizationMethod method, bool feasible,
    std::size_t peak_workspace_bytes, long double estimated_cost,
    std::string rejection_reason)
    : method_(method),
      feasible_(feasible),
      peak_workspace_bytes_(peak_workspace_bytes),
      estimated_cost_(estimated_cost),
      rejection_reason_(std::move(rejection_reason)) {}

ExactFactorizationMethod FactorizationCandidate::method() const {
  return method_;
}

bool FactorizationCandidate::feasible() const { return feasible_; }

std::size_t FactorizationCandidate::peak_workspace_bytes() const {
  return peak_workspace_bytes_;
}

long double FactorizationCandidate::estimated_cost() const {
  return estimated_cost_;
}

const std::string &FactorizationCandidate::rejection_reason() const {
  return rejection_reason_;
}

FactorizationPlan::FactorizationPlan(
    std::size_t rows, std::size_t columns, std::size_t retained_rank,
    ExactFactorizationMethod selected,
    std::vector<FactorizationCandidate> candidates,
    std::string profile_version)
    : rows_(rows),
      columns_(columns),
      retained_rank_(retained_rank),
      selected_(selected),
      candidates_(std::move(candidates)),
      profile_version_(std::move(profile_version)) {}

SvdFactorizationCandidate::SvdFactorizationCandidate(
    const ExactFactorizationMethod method, const bool feasible,
    const std::size_t temporary_workspace_bytes,
    const std::size_t raw_resident_bytes,
    const std::size_t retained_resident_upper_bound_bytes,
    const std::size_t backend_peak_live_bytes,
    const std::size_t retention_peak_resident_bytes,
    const long double estimated_cost, std::string rejection_reason)
    : method_(method),
      feasible_(feasible),
      temporary_workspace_bytes_(temporary_workspace_bytes),
      raw_resident_bytes_(raw_resident_bytes),
      retained_resident_upper_bound_bytes_(
          retained_resident_upper_bound_bytes),
      backend_peak_live_bytes_(backend_peak_live_bytes),
      retention_peak_resident_bytes_(retention_peak_resident_bytes),
      estimated_cost_(estimated_cost),
      rejection_reason_(std::move(rejection_reason)) {}

ExactFactorizationMethod SvdFactorizationCandidate::method() const {
  return method_;
}

bool SvdFactorizationCandidate::feasible() const { return feasible_; }

std::size_t SvdFactorizationCandidate::temporary_workspace_bytes() const {
  return temporary_workspace_bytes_;
}

std::size_t SvdFactorizationCandidate::raw_resident_bytes() const {
  return raw_resident_bytes_;
}

std::size_t
SvdFactorizationCandidate::retained_resident_upper_bound_bytes() const {
  return retained_resident_upper_bound_bytes_;
}

std::size_t SvdFactorizationCandidate::backend_peak_live_bytes() const {
  return backend_peak_live_bytes_;
}

std::size_t SvdFactorizationCandidate::retention_peak_resident_bytes() const {
  return retention_peak_resident_bytes_;
}

long double SvdFactorizationCandidate::estimated_cost() const {
  return estimated_cost_;
}

const std::string &SvdFactorizationCandidate::rejection_reason() const {
  return rejection_reason_;
}

SvdFactorizationPlan::SvdFactorizationPlan(
    const std::size_t rows, const std::size_t columns,
    const std::size_t full_svd_rank,
    const std::size_t retained_rank_upper_bound,
    const ExactFactorizationMethod selected,
    std::vector<SvdFactorizationCandidate> candidates,
    std::string profile_version)
    : rows_(rows),
      columns_(columns),
      full_svd_rank_(full_svd_rank),
      retained_rank_upper_bound_(retained_rank_upper_bound),
      selected_(selected),
      candidates_(std::move(candidates)),
      profile_version_(std::move(profile_version)) {}

ExactFactorizationMethod SvdFactorizationPlan::method() const {
  return selected_;
}

std::size_t SvdFactorizationPlan::rows() const { return rows_; }

std::size_t SvdFactorizationPlan::columns() const { return columns_; }

std::size_t SvdFactorizationPlan::full_svd_rank() const {
  return full_svd_rank_;
}

std::size_t SvdFactorizationPlan::retained_rank_upper_bound() const {
  return retained_rank_upper_bound_;
}

const std::vector<SvdFactorizationCandidate> &
SvdFactorizationPlan::candidates() const {
  return candidates_;
}

const std::string &SvdFactorizationPlan::profile_version() const {
  return profile_version_;
}

bool SvdFactorizationPlan::HasMethod(
    const ExactFactorizationMethod method) const {
  return std::any_of(
      candidates_.begin(), candidates_.end(),
      [method](const SvdFactorizationCandidate &candidate) {
        return candidate.method() == method;
      });
}

const SvdFactorizationCandidate &SvdFactorizationPlan::Find(
    const ExactFactorizationMethod method) const {
  const auto found = std::find_if(
      candidates_.begin(), candidates_.end(),
      [method](const SvdFactorizationCandidate &candidate) {
        return candidate.method() == method;
      });
  if (found == candidates_.end()) {
    throw LocalInputError("SVD factorization method is not a legal candidate");
  }
  return *found;
}

ExactFactorizationMethod FactorizationPlan::method() const { return selected_; }

std::size_t FactorizationPlan::rows() const { return rows_; }

std::size_t FactorizationPlan::columns() const { return columns_; }

std::size_t FactorizationPlan::retained_rank() const { return retained_rank_; }

const std::vector<FactorizationCandidate> &FactorizationPlan::candidates()
    const {
  return candidates_;
}

const std::string &FactorizationPlan::profile_version() const {
  return profile_version_;
}

bool FactorizationPlan::HasMethod(ExactFactorizationMethod method) const {
  return std::any_of(candidates_.begin(), candidates_.end(),
                     [method](const FactorizationCandidate &candidate) {
                       return candidate.method() == method;
                     });
}

const FactorizationCandidate &FactorizationPlan::Find(
    ExactFactorizationMethod method) const {
  const auto found = std::find_if(
      candidates_.begin(), candidates_.end(),
      [method](const FactorizationCandidate &candidate) {
        return candidate.method() == method;
      });
  if (found == candidates_.end()) {
    throw LocalInputError("factorization method is not a legal candidate");
  }
  return *found;
}

FactorizationCapabilities AllReferenceCapabilities() {
  return {true, true, true, false};
}

AnalyticalMachineProfile ReferenceAnalyticalProfile() {
  return {"stage2b1.reference-analytical.v1", 1.0, 0.25, 0.25, 1.0,
          0.25};
}

FactorizationPlan PlanExactFactorization(
    std::size_t rows, std::size_t columns, std::size_t retained_rank,
    std::size_t workspace_limit,
    const FactorizationCapabilities &capabilities,
    const AnalyticalMachineProfile &profile) {
  if (rows == 0 || columns == 0 || retained_rank == 0 ||
      retained_rank > std::min(rows, columns)) {
    throw LocalInputError("factorization shape or retained rank is invalid");
  }
  if (retained_rank != std::min(rows, columns)) {
    throw LocalInputError(
        "Stage 2B1 exact factorization requires the full economy rank");
  }
  ValidateProfile(profile);

  const FactorizationProblem problem =
      BuildFactorizationProblem(rows, columns, retained_rank);
  const std::vector<ExactFactorizationMethod> methods =
      EnumerateShapeLegalMethods(problem);

  std::vector<FactorizationCandidate> candidates;
  candidates.reserve(methods.size());
  for (const ExactFactorizationMethod method : methods) {
    const std::size_t workspace =
        EstimateWorkspace(method, rows, columns, retained_rank);
    const long double cost =
        EstimateCost(method, rows, columns, retained_rank, profile);
    bool feasible = true;
    std::string reason;
    if (method == ExactFactorizationMethod::kDirectSvd &&
        !capabilities.direct_svd) {
      feasible = false;
      reason = "backend does not support direct SVD";
    } else if (method == ExactFactorizationMethod::kQrCoreSvd &&
               !capabilities.qr) {
      feasible = false;
      reason = "backend does not support QR";
    } else if (method == ExactFactorizationMethod::kLqCoreSvd &&
               !capabilities.lq) {
      feasible = false;
      reason = "backend does not support LQ";
    } else if (method != ExactFactorizationMethod::kDirectSvd &&
               capabilities.direct_has_native_rectangular_preconditioning) {
      feasible = false;
      reason = "direct backend already preconditions rectangular matrices";
    } else if (workspace > workspace_limit) {
      feasible = false;
      reason = "candidate exceeds workspace limit";
    } else if (!std::isfinite(cost) || cost < 0.0L) {
      feasible = false;
      reason = "candidate cost is not finite";
    }
    candidates.push_back(
        FactorizationCandidate(method, feasible, workspace, cost, reason));
  }

  const FactorizationCandidate *selected = nullptr;
  for (const FactorizationCandidate &candidate : candidates) {
    if (!candidate.feasible()) {
      continue;
    }
    if (selected == nullptr ||
        std::make_tuple(candidate.estimated_cost(),
                        candidate.peak_workspace_bytes()) <
            std::make_tuple(selected->estimated_cost(),
                            selected->peak_workspace_bytes()) ||
        (candidate.estimated_cost() == selected->estimated_cost() &&
         candidate.peak_workspace_bytes() ==
             selected->peak_workspace_bytes() &&
         MethodOrder(candidate.method()) < MethodOrder(selected->method()))) {
      selected = &candidate;
    }
  }
  if (selected == nullptr) {
    throw ResourceLimit("no exact factorization candidate is feasible");
  }
  return FactorizationPlan(rows, columns, retained_rank, selected->method(),
                           std::move(candidates), profile.version);
}

SvdFactorizationPlan PlanSvdFactorization(
    const std::size_t rows, const std::size_t columns,
    const std::size_t full_svd_rank,
    const std::size_t retained_rank_upper_bound,
    const FactorizationMemoryHeadroom headroom,
    const FactorizationCapabilities &capabilities,
    const AnalyticalMachineProfile &profile,
    const ExactFactorizationBackend &backend) {
  if (rows == 0 || columns == 0 ||
      full_svd_rank != std::min(rows, columns) ||
      retained_rank_upper_bound == 0 ||
      retained_rank_upper_bound > full_svd_rank) {
    throw LocalInputError("SVD factorization shape or rank is invalid");
  }
  ValidateProfile(profile);

  const FactorizationProblem problem =
      BuildFactorizationProblem(rows, columns, full_svd_rank);
  const std::vector<ExactFactorizationMethod> methods =
      EnumerateShapeLegalMethods(problem);
  const SvdPayloadFootprint footprint = ComputeSvdPayloadFootprint(
      rows, columns, full_svd_rank, retained_rank_upper_bound);

  std::vector<SvdFactorizationCandidate> candidates;
  candidates.reserve(methods.size());
  for (const ExactFactorizationMethod method : methods) {
    bool feasible = true;
    std::string reason;
    std::size_t temporary_workspace_bytes = 0;
    std::size_t backend_peak_live_bytes = footprint.raw_resident_bytes;
    const long double cost =
        EstimateCost(method, rows, columns, full_svd_rank, profile);

    if (method == ExactFactorizationMethod::kDirectSvd &&
        !capabilities.direct_svd) {
      feasible = false;
      reason = "backend does not support direct SVD";
    } else if (method == ExactFactorizationMethod::kQrCoreSvd &&
               !capabilities.qr) {
      feasible = false;
      reason = "backend does not support QR";
    } else if (method == ExactFactorizationMethod::kLqCoreSvd &&
               !capabilities.lq) {
      feasible = false;
      reason = "backend does not support LQ";
    } else if (method != ExactFactorizationMethod::kDirectSvd &&
               capabilities.direct_has_native_rectangular_preconditioning) {
      feasible = false;
      reason = "direct backend already preconditions rectangular matrices";
    }

    if (feasible) {
      try {
        temporary_workspace_bytes =
            backend.TemporaryWorkspaceBytes(method, rows, columns);
        backend_peak_live_bytes = CheckedAdd(
            {temporary_workspace_bytes, footprint.raw_resident_bytes});
      } catch (const ResourceLimit &error) {
        feasible = false;
        reason = std::string("backend temporary workspace unavailable: ") +
                 error.what();
      } catch (const NumericalFailure &error) {
        feasible = false;
        reason = std::string("backend temporary workspace query failed: ") +
                 error.what();
      }
    }
    if (feasible && temporary_workspace_bytes >
                        headroom.available_workspace_bytes) {
      feasible = false;
      reason = "candidate exceeds available workspace headroom";
    } else if (feasible &&
               footprint.retention_peak_resident_bytes >
                   headroom.available_resident_bytes) {
      feasible = false;
      reason = "candidate exceeds available resident headroom";
    } else if (feasible && (!std::isfinite(cost) || cost < 0.0L)) {
      feasible = false;
      reason = "candidate cost is not finite";
    }

    const SvdFactorizationCandidate candidate(
        method, feasible, temporary_workspace_bytes,
        footprint.raw_resident_bytes, footprint.final_resident_bytes,
        backend_peak_live_bytes, footprint.retention_peak_resident_bytes,
        cost, std::move(reason));
    candidates.push_back(candidate);
  }

  const SvdFactorizationCandidate *selected = nullptr;
  for (const SvdFactorizationCandidate &candidate : candidates) {
    if (!candidate.feasible()) {
      continue;
    }
    if (selected == nullptr ||
        std::make_tuple(candidate.estimated_cost(),
                        candidate.backend_peak_live_bytes(),
                        candidate.retention_peak_resident_bytes(),
                        MethodOrder(candidate.method())) <
            std::make_tuple(selected->estimated_cost(),
                            selected->backend_peak_live_bytes(),
                            selected->retention_peak_resident_bytes(),
                            MethodOrder(selected->method()))) {
      selected = &candidate;
    }
  }
  if (selected == nullptr) {
    throw ResourceLimit("no SVD factorization candidate is feasible");
  }
  return SvdFactorizationPlan(
      rows, columns, full_svd_rank, retained_rank_upper_bound,
      selected->method(), std::move(candidates), profile.version);
}

FactorizationPlan PlanExactFactorization(
    std::size_t rows, std::size_t columns, std::size_t retained_rank,
    std::size_t workspace_limit,
    const FactorizationCapabilities &capabilities,
    const AnalyticalMachineProfile &profile,
    const ExactFactorizationBackend &backend) {
  const FactorizationPlan analytical = PlanExactFactorization(
      rows, columns, retained_rank, std::numeric_limits<std::size_t>::max(),
      capabilities, profile);
  std::vector<FactorizationCandidate> candidates;
  candidates.reserve(analytical.candidates().size());
  const std::size_t reconstruction_bytes =
      CheckedAdd({MatrixBytes(rows, retained_rank),
                  MatrixBytes(rows, columns)});
  for (const FactorizationCandidate &candidate : analytical.candidates()) {
    bool feasible = candidate.feasible();
    std::string reason = candidate.rejection_reason();
    std::size_t workspace = candidate.peak_workspace_bytes();
    if (feasible) {
      try {
        workspace = CheckedAdd(
            {backend.PeakWorkspaceBytes(candidate.method(), rows, columns),
             reconstruction_bytes});
      } catch (const ResourceLimit &error) {
        feasible = false;
        reason = std::string("backend workspace query unavailable: ") +
                 error.what();
      } catch (const NumericalFailure &error) {
        feasible = false;
        reason = std::string("backend workspace query failed: ") +
                 error.what();
      }
      if (feasible && workspace > workspace_limit) {
        feasible = false;
        reason = "candidate exceeds workspace limit";
      }
    }
    candidates.push_back(FactorizationCandidate(
        candidate.method(), feasible, workspace, candidate.estimated_cost(),
        std::move(reason)));
  }

  const FactorizationCandidate *selected = nullptr;
  for (const FactorizationCandidate &candidate : candidates) {
    if (!candidate.feasible()) {
      continue;
    }
    if (selected == nullptr ||
        std::make_tuple(candidate.estimated_cost(),
                        candidate.peak_workspace_bytes(),
                        MethodOrder(candidate.method())) <
            std::make_tuple(selected->estimated_cost(),
                            selected->peak_workspace_bytes(),
                            MethodOrder(selected->method()))) {
      selected = &candidate;
    }
  }
  if (selected == nullptr) {
    throw ResourceLimit(
        "no exact factorization method fits backend workspace limit");
  }
  return FactorizationPlan(rows, columns, retained_rank, selected->method(),
                           std::move(candidates), profile.version);
}

ExactSvdResult ExecuteExactFactorization(
    const DenseMatrix &matrix, const FactorizationPlan &plan,
    ExactFactorizationBackend &backend) {
  if (matrix.rows() != plan.rows() || matrix.columns() != plan.columns()) {
    throw LocalInputError(
        "factorization plan does not match the input matrix shape");
  }
  return ExecuteExactFactorization(matrix, plan.method(), backend);
}

std::string DescribeFactorizationPlan(const FactorizationPlan &plan) {
  std::ostringstream output;
  output.imbue(std::locale::classic());
  output << "profile=" << plan.profile_version() << ";shape=" << plan.rows()
         << 'x' << plan.columns() << ";rank=" << plan.retained_rank()
         << ";selected=" << MethodName(plan.method());
  output << std::setprecision(20) << std::scientific;
  for (const FactorizationCandidate &candidate : plan.candidates()) {
    output << ";candidate=" << MethodName(candidate.method())
           << ",feasible=" << (candidate.feasible() ? 1 : 0)
           << ",workspace=" << candidate.peak_workspace_bytes()
           << ",cost=" << candidate.estimated_cost()
           << ",reason=" << candidate.rejection_reason();
  }
  return output.str();
}

}  // namespace sam::local
