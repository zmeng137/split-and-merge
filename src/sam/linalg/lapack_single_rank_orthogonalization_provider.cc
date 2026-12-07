#include "linalg/lapack_single_rank_orthogonalization_provider.h"

#include "linalg/dense_matrix.h"
#include "linalg/lapack_factorization_backend.h"
#include "core/local_errors.h"
#include "linalg/memory_budget.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace sam::platform {
namespace {

using sam::Complex;
using sam::distributed::BuildDistributedOrthogonalizationBackend;
using sam::distributed::BuildDistributedOrthogonalizationResult;
using sam::distributed::BuildRankLocalBackTransformResult;
using sam::distributed::DistributedOrthogonalizationResult;
using sam::distributed::FactorizationSide;
using sam::distributed::OrthogonalizationEstimateRequest;
using sam::distributed::OrthogonalizationPlan;
using sam::distributed::OrthogonalizationResourceEstimate;
using sam::distributed::RankLocalBackTransformInput;
using sam::distributed::RankLocalBackTransformResult;
using sam::local::CheckedAdd;
using sam::local::CheckedMultiply;
using sam::local::DenseMatrix;
using sam::local::InternalFault;
using sam::local::LapackExactFactorizationBackend;
using sam::local::LocalInputError;
using sam::local::LocalMathBackend;
using sam::local::NumericalFailure;
using sam::local::ResourceLimit;

struct ProviderState {
  explicit ProviderState(LocalMathBackend backend)
      : math(std::move(backend)) {}
  LocalMathBackend math;
};

int ToLapackInt(std::size_t value, const char *name) {
  if (value == 0 ||
      value > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw ResourceLimit(std::string(name) + " is outside LAPACK int range");
  }
  return static_cast<int>(value);
}

std::size_t WorkspaceLength(const Complex &query, const char *routine) {
  if (!std::isfinite(query.real()) || query.real() < 1.0 ||
      query.real() > static_cast<double>(std::numeric_limits<int>::max())) {
    throw ResourceLimit(std::string(routine) +
                        " returned an invalid workspace query");
  }
  return static_cast<std::size_t>(std::ceil(query.real()));
}

void CheckInfo(int info, const char *routine) {
  if (info < 0) {
    throw InternalFault(std::string(routine) + " rejected argument " +
                        std::to_string(-info));
  }
  if (info > 0) {
    throw NumericalFailure(std::string(routine) + " failed with info=" +
                           std::to_string(info));
  }
}

std::size_t QueryQrTemporaryBytes(const LocalMathBackend &backend,
                                  std::size_t rows,
                                  std::size_t columns) {
  int m = ToLapackInt(rows, "QR rows");
  int n = ToLapackInt(columns, "QR columns");
  int leading_dimension = m;
  int thin_rank = std::min(m, n);
  int lwork = -1;
  int info = 0;
  Complex dummy_a{};
  Complex dummy_tau{};
  Complex geqrf_query{};
  backend.Geqrf(&m, &n, &dummy_a, &leading_dimension, &dummy_tau,
                &geqrf_query, &lwork, &info);
  CheckInfo(info, "zgeqrf workspace query");
  lwork = -1;
  info = 0;
  Complex ungqr_query{};
  backend.Ungqr(&m, &thin_rank, &thin_rank, &dummy_a,
                &leading_dimension, &dummy_tau, &ungqr_query, &lwork, &info);
  CheckInfo(info, "zungqr workspace query");
  const std::size_t work_elements = std::max(
      WorkspaceLength(geqrf_query, "zgeqrf"),
      WorkspaceLength(ungqr_query, "zungqr"));
  return CheckedAdd(
      {CheckedMultiply({rows, columns, sizeof(Complex)}),
       CheckedMultiply(
           {static_cast<std::size_t>(thin_rank), sizeof(Complex)}),
       CheckedMultiply({work_elements, sizeof(Complex)})});
}

void RequireSingleRankRequest(const OrthogonalizationEstimateRequest &request) {
  if (request.world_size != 1 ||
      request.process_grid != std::array<std::size_t, 2>{1, 1} ||
      request.input_elements_per_rank.size() != 1 ||
      request.implicit_elements_per_rank.size() != 1 ||
      request.triangular_elements_per_rank.size() != 1) {
    throw LocalInputError(
        "single-rank LAPACK provider requires a one-rank 1x1 layout");
  }
}

void RequireSingleRankPlan(const OrthogonalizationPlan &plan) {
  if (plan.process_grid() != std::array<std::size_t, 2>{1, 1} ||
      plan.rank_order() != std::vector<std::size_t>{0}) {
    throw LocalInputError(
        "single-rank LAPACK provider received a multi-rank plan");
  }
}

std::vector<OrthogonalizationResourceEstimate> BuildRankMemory(
    const ProviderState &state,
    const OrthogonalizationEstimateRequest &request) {
  RequireSingleRankRequest(request);
  std::size_t factor_rows = request.global_shape[0];
  std::size_t factor_columns = request.global_shape[1];
  std::size_t temporary = 0;
  if (request.side == FactorizationSide::kLeftBoundaryQr) {
    temporary = QueryQrTemporaryBytes(
        state.math, factor_rows, factor_columns);
  } else if (request.side == FactorizationSide::kRightBoundaryLq) {
    temporary = CheckedAdd(
        {CheckedMultiply({factor_rows, factor_columns, sizeof(Complex)}),
         QueryQrTemporaryBytes(state.math, factor_columns, factor_rows),
         CheckedMultiply(
             {request.maximum_implicit_elements_per_rank, sizeof(Complex)}),
         CheckedMultiply(
             {request.maximum_triangular_elements_per_rank,
              sizeof(Complex)})});
  } else {
    throw LocalInputError("single-rank LAPACK provider received unknown side");
  }
  const std::size_t resident = CheckedMultiply(
      {request.input_elements_per_rank[0], sizeof(Complex)});
  const std::size_t implicit = CheckedMultiply(
      {request.implicit_elements_per_rank[0], sizeof(Complex)});
  const std::size_t triangular = CheckedMultiply(
      {request.triangular_elements_per_rank[0], sizeof(Complex)});
  const std::size_t back_transform = implicit;
  const std::size_t total = CheckedAdd(
      {resident, temporary, std::size_t{0}, implicit, triangular,
       back_transform, std::size_t{0}});
  return {{resident, temporary, 0, implicit, triangular, back_transform, 0,
           total}};
}

DistributedOrthogonalizationResult Factorize(
    const ProviderState &state,
    const sam::distributed::DistributedMatrixShardView &view,
    const OrthogonalizationPlan &plan) {
  RequireSingleRankPlan(plan);
  if (view.logical_rank() != 0) {
    throw LocalInputError("single-rank LAPACK provider requires rank zero");
  }
  try {
    LapackExactFactorizationBackend backend(state.math);
    DenseMatrix matrix(plan.global_shape()[0], plan.global_shape()[1],
                       view.local_payload());
    if (plan.side() == FactorizationSide::kLeftBoundaryQr) {
      auto qr = backend.Qr(matrix);
      return BuildDistributedOrthogonalizationResult(
          plan, 0, qr.q().values(), qr.r().values());
    }
    if (plan.side() == FactorizationSide::kRightBoundaryLq) {
      auto lq = backend.Lq(matrix);
      return BuildDistributedOrthogonalizationResult(
          plan, 0, lq.q().values(), lq.l().values());
    }
    throw LocalInputError("single-rank LAPACK provider received unknown side");
  } catch (const std::bad_alloc &) {
    throw ResourceLimit("single-rank LAPACK factorization allocation failed");
  }
}

RankLocalBackTransformResult Apply(
    const sam::distributed::DistributedImplicitOrthogonalFactor &factor,
    const RankLocalBackTransformInput &request,
    const OrthogonalizationPlan &plan) {
  RequireSingleRankPlan(plan);
  if (factor.logical_rank() != 0 || request.logical_rank() != 0) {
    throw LocalInputError("single-rank LAPACK Apply requires rank zero");
  }
  try {
    DenseMatrix implicit(plan.implicit_shape()[0], plan.implicit_shape()[1],
                         factor.local_payload());
    DenseMatrix input(request.input_global_shape()[0],
                      request.input_global_shape()[1],
                      request.local_payload());
    DenseMatrix output =
        plan.side() == FactorizationSide::kLeftBoundaryQr
            ? sam::local::Multiply(implicit, input)
            : sam::local::Multiply(input, implicit);
    if (std::array<std::size_t, 2>{output.rows(), output.columns()} !=
        request.output_global_shape()) {
      throw InternalFault(
          "single-rank LAPACK Apply produced an unexpected shape");
    }
    return BuildRankLocalBackTransformResult(
        plan, 0, output.values(), request.expected_output_elements());
  } catch (const std::bad_alloc &) {
    throw ResourceLimit("single-rank LAPACK Apply allocation failed");
  }
}

}  // namespace

sam::distributed::DistributedOrthogonalizationBackend
BuildLapackSingleRankOrthogonalizationProvider(
    LocalMathBackend backend,
    const VerifiedSingleRankQualification &qualification) {
  const std::string backend_name = backend.descriptor().name;
  const auto evidence = qualification.evidence();
  const std::string validation_manifest =
      qualification.validation_manifest();
  auto state = std::make_shared<ProviderState>(std::move(backend));
  return BuildDistributedOrthogonalizationBackend(
      {"single-rank-lapack-orthogonalization:" + backend_name,
       evidence.provider_version, evidence.build_manifest,
       validation_manifest,
       sam::distributed::OrthogonalizationReadiness::kPlatformVerified,
       true, true, true, true},
      {[state](const OrthogonalizationEstimateRequest &request) {
         return BuildRankMemory(*state, request).front();
       },
       [state](const sam::distributed::DistributedMatrixShardView &view,
               const OrthogonalizationPlan &plan) {
         return Factorize(*state, view, plan);
       },
       [](const sam::distributed::DistributedImplicitOrthogonalFactor &factor,
          const RankLocalBackTransformInput &request,
          const OrthogonalizationPlan &plan) {
         return Apply(factor, request, plan);
       },
       [state](const OrthogonalizationEstimateRequest &request) {
         return BuildRankMemory(*state, request);
       }});
}

}  // namespace sam::platform
