#ifndef SAM_LOCAL_FACTORIZATION_PLANNER_H_
#define SAM_LOCAL_FACTORIZATION_PLANNER_H_

#include "local/exact_factorization.h"
#include "local/memory_budget.h"

#include <cstddef>
#include <string>
#include <vector>

namespace sam::local {

struct FactorizationCapabilities {
  bool direct_svd;
  bool qr;
  bool lq;
  bool direct_has_native_rectangular_preconditioning;
};

struct AnalyticalMachineProfile {
  std::string version;
  double direct_svd_cost;
  double qr_cost;
  double lq_cost;
  double core_svd_cost;
  double back_transform_cost;
};

class FactorizationPlan;
class SvdFactorizationPlan;

using FactorizationMemoryHeadroom = MemoryHeadroom;

class FactorizationCandidate {
 public:
  ExactFactorizationMethod method() const;
  bool feasible() const;
  std::size_t peak_workspace_bytes() const;
  long double estimated_cost() const;
  const std::string &rejection_reason() const;

 private:
  friend class FactorizationPlan;
  friend FactorizationPlan PlanExactFactorization(
      std::size_t, std::size_t, std::size_t, std::size_t,
      const FactorizationCapabilities &, const AnalyticalMachineProfile &);
  friend FactorizationPlan PlanExactFactorization(
      std::size_t, std::size_t, std::size_t, std::size_t,
      const FactorizationCapabilities &, const AnalyticalMachineProfile &,
      const ExactFactorizationBackend &);

  FactorizationCandidate(ExactFactorizationMethod method, bool feasible,
                         std::size_t peak_workspace_bytes,
                         long double estimated_cost,
                         std::string rejection_reason);

  ExactFactorizationMethod method_;
  bool feasible_;
  std::size_t peak_workspace_bytes_;
  long double estimated_cost_;
  std::string rejection_reason_;
};

class FactorizationPlan {
 public:
  ExactFactorizationMethod method() const;
  std::size_t rows() const;
  std::size_t columns() const;
  std::size_t retained_rank() const;
  const std::vector<FactorizationCandidate> &candidates() const;
  const std::string &profile_version() const;
  bool HasMethod(ExactFactorizationMethod method) const;
  const FactorizationCandidate &Find(ExactFactorizationMethod method) const;

 private:
  friend FactorizationPlan PlanExactFactorization(
      std::size_t, std::size_t, std::size_t, std::size_t,
      const FactorizationCapabilities &, const AnalyticalMachineProfile &);
  friend FactorizationPlan PlanExactFactorization(
      std::size_t, std::size_t, std::size_t, std::size_t,
      const FactorizationCapabilities &, const AnalyticalMachineProfile &,
      const ExactFactorizationBackend &);

  FactorizationPlan(std::size_t rows, std::size_t columns,
                    std::size_t retained_rank,
                    ExactFactorizationMethod selected,
                    std::vector<FactorizationCandidate> candidates,
                    std::string profile_version);

  std::size_t rows_;
  std::size_t columns_;
  std::size_t retained_rank_;
  ExactFactorizationMethod selected_;
  std::vector<FactorizationCandidate> candidates_;
  std::string profile_version_;
};

class SvdFactorizationCandidate {
 public:
  SvdFactorizationCandidate(const SvdFactorizationCandidate &) = default;
  SvdFactorizationCandidate &operator=(
      const SvdFactorizationCandidate &) = default;
  SvdFactorizationCandidate(SvdFactorizationCandidate &&) = delete;
  SvdFactorizationCandidate &operator=(SvdFactorizationCandidate &&) = delete;

  ExactFactorizationMethod method() const;
  bool feasible() const;
  std::size_t temporary_workspace_bytes() const;
  std::size_t raw_resident_bytes() const;
  std::size_t retained_resident_upper_bound_bytes() const;
  std::size_t backend_peak_live_bytes() const;
  std::size_t retention_peak_resident_bytes() const;
  long double estimated_cost() const;
  const std::string &rejection_reason() const;

 private:
  friend class SvdFactorizationPlan;
  friend SvdFactorizationPlan PlanSvdFactorization(
      std::size_t, std::size_t, std::size_t, std::size_t,
      FactorizationMemoryHeadroom, const FactorizationCapabilities &,
      const AnalyticalMachineProfile &, const ExactFactorizationBackend &);

  SvdFactorizationCandidate(
      ExactFactorizationMethod method, bool feasible,
      std::size_t temporary_workspace_bytes,
      std::size_t raw_resident_bytes,
      std::size_t retained_resident_upper_bound_bytes,
      std::size_t backend_peak_live_bytes,
      std::size_t retention_peak_resident_bytes, long double estimated_cost,
      std::string rejection_reason);

  ExactFactorizationMethod method_;
  bool feasible_;
  std::size_t temporary_workspace_bytes_;
  std::size_t raw_resident_bytes_;
  std::size_t retained_resident_upper_bound_bytes_;
  std::size_t backend_peak_live_bytes_;
  std::size_t retention_peak_resident_bytes_;
  long double estimated_cost_;
  std::string rejection_reason_;
};

class SvdFactorizationPlan {
 public:
  SvdFactorizationPlan(const SvdFactorizationPlan &) = default;
  SvdFactorizationPlan &operator=(const SvdFactorizationPlan &) = default;
  SvdFactorizationPlan(SvdFactorizationPlan &&) = delete;
  SvdFactorizationPlan &operator=(SvdFactorizationPlan &&) = delete;

  ExactFactorizationMethod method() const;
  std::size_t rows() const;
  std::size_t columns() const;
  std::size_t full_svd_rank() const;
  std::size_t retained_rank_upper_bound() const;
  const std::vector<SvdFactorizationCandidate> &candidates() const;
  const std::string &profile_version() const;
  bool HasMethod(ExactFactorizationMethod method) const;
  const SvdFactorizationCandidate &Find(
      ExactFactorizationMethod method) const;

 private:
  friend SvdFactorizationPlan PlanSvdFactorization(
      std::size_t, std::size_t, std::size_t, std::size_t,
      FactorizationMemoryHeadroom, const FactorizationCapabilities &,
      const AnalyticalMachineProfile &, const ExactFactorizationBackend &);

  SvdFactorizationPlan(
      std::size_t rows, std::size_t columns, std::size_t full_svd_rank,
      std::size_t retained_rank_upper_bound,
      ExactFactorizationMethod selected,
      std::vector<SvdFactorizationCandidate> candidates,
      std::string profile_version);

  std::size_t rows_;
  std::size_t columns_;
  std::size_t full_svd_rank_;
  std::size_t retained_rank_upper_bound_;
  ExactFactorizationMethod selected_;
  std::vector<SvdFactorizationCandidate> candidates_;
  std::string profile_version_;
};

FactorizationCapabilities AllReferenceCapabilities();
AnalyticalMachineProfile ReferenceAnalyticalProfile();

FactorizationPlan PlanExactFactorization(
    std::size_t rows, std::size_t columns, std::size_t retained_rank,
    std::size_t workspace_limit,
    const FactorizationCapabilities &capabilities,
    const AnalyticalMachineProfile &profile);

FactorizationPlan PlanExactFactorization(
    std::size_t rows, std::size_t columns, std::size_t retained_rank,
    std::size_t workspace_limit,
    const FactorizationCapabilities &capabilities,
    const AnalyticalMachineProfile &profile,
    const ExactFactorizationBackend &backend);

SvdFactorizationPlan PlanSvdFactorization(
    std::size_t rows, std::size_t columns, std::size_t full_svd_rank,
    std::size_t retained_rank_upper_bound,
    FactorizationMemoryHeadroom headroom,
    const FactorizationCapabilities &capabilities,
    const AnalyticalMachineProfile &profile,
    const ExactFactorizationBackend &backend);

ExactSvdResult ExecuteExactFactorization(
    const DenseMatrix &matrix, const FactorizationPlan &plan,
    ExactFactorizationBackend &backend);

std::string DescribeFactorizationPlan(const FactorizationPlan &plan);

}  // namespace sam::local

#endif  // SAM_LOCAL_FACTORIZATION_PLANNER_H_
