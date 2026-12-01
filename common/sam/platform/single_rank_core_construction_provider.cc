#include "platform/single_rank_core_construction_provider.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace sam::platform {
namespace {

using sam::Complex;
using sam::Matrix4;
using sam::distributed::BuildDistributedCoreConstructionBackend;
using sam::distributed::BuildDistributedCoreShard;
using sam::distributed::CoreConstructionEstimateRequest;
using sam::distributed::CoreConstructionPlan;
using sam::distributed::CoreConstructionResourceEstimate;
using sam::distributed::DistributedCoreShard;
using sam::local::CheckedAdd;
using sam::local::CheckedMultiply;
using sam::local::LocalInputError;
using sam::local::LocalMathBackend;
using sam::local::ResourceLimit;

struct ProviderState {
  explicit ProviderState(LocalMathBackend backend)
      : math(std::move(backend)) {}
  LocalMathBackend math;
};

void RequireSingleRankRequest(const CoreConstructionEstimateRequest &request) {
  if (request.world_size != 1 ||
      request.process_grid != std::array<std::size_t, 2>{1, 1} ||
      request.left_elements_per_rank.size() != 1 ||
      request.right_elements_per_rank.size() != 1 ||
      request.core_elements_per_rank.size() != 1) {
    throw LocalInputError(
        "single-rank core provider requires a one-rank 1x1 layout");
  }
}

std::vector<CoreConstructionResourceEstimate> BuildRankMemory(
    const CoreConstructionEstimateRequest &request) {
  RequireSingleRankRequest(request);
  const std::size_t resident = CheckedAdd(
      {CheckedMultiply({request.left_elements_per_rank[0], sizeof(Complex)}),
       CheckedMultiply({request.right_elements_per_rank[0], sizeof(Complex)}),
       CheckedMultiply({request.chi_middle, sizeof(double)}),
       CheckedMultiply({std::size_t{16}, sizeof(Complex)})});
  const std::size_t output = CheckedMultiply(
      {request.core_elements_per_rank[0], sizeof(Complex)});
  return {{resident, 0, 0, output, 0,
           CheckedAdd({resident, output})}};
}

DistributedCoreShard Construct(
    const sam::distributed::DistributedTriangularFactor &left,
    const std::vector<double> &middle_lambda, const Matrix4 &gate,
    const sam::distributed::DistributedTriangularFactor &right,
    const CoreConstructionPlan &plan, std::size_t logical_rank) {
  if (logical_rank != 0 ||
      plan.process_grid() != std::array<std::size_t, 2>{1, 1} ||
      plan.rank_order() != std::vector<std::size_t>{0}) {
    throw LocalInputError("single-rank core provider requires rank zero");
  }
  const auto finite = [](const std::vector<Complex> &values) {
    return std::all_of(values.begin(), values.end(), [](const Complex &value) {
      return std::isfinite(value.real()) && std::isfinite(value.imag());
    });
  };
  if (!finite(left.local_payload()) || !finite(right.local_payload())) {
    throw sam::local::NumericalFailure(
        "single-rank core factor is nonfinite");
  }
  try {
    const std::size_t left_rank = left.global_shape()[0];
    const std::size_t right_rank = right.global_shape()[1];
    const std::size_t chi = middle_lambda.size();
    std::vector<Complex> output(plan.core_elements_per_rank()[0]);
    for (std::size_t a = 0; a < left_rank; ++a) {
      for (std::size_t p_left = 0; p_left < 2; ++p_left) {
        for (std::size_t p_right = 0; p_right < 2; ++p_right) {
          for (std::size_t b = 0; b < right_rank; ++b) {
            Complex value{};
            for (std::size_t q_left = 0; q_left < 2; ++q_left) {
              for (std::size_t q_right = 0; q_right < 2; ++q_right) {
                for (std::size_t middle = 0; middle < chi; ++middle) {
                  value += left.local_payload()[
                               a * (2 * chi) + q_left * chi + middle] *
                           middle_lambda[middle] *
                           gate[sam::Matrix4Index(q_left, q_right, p_left,
                                                  p_right)] *
                           right.local_payload()[
                               (middle * 2 + q_right) * right_rank + b];
                }
              }
            }
            output[(a * 2 + p_left) * plan.core_shape()[1] +
                   p_right * right_rank + b] = value;
          }
        }
      }
    }
    return BuildDistributedCoreShard(plan, 0, std::move(output));
  } catch (const std::bad_alloc &) {
    throw ResourceLimit("single-rank core allocation failed");
  }
}

}  // namespace

sam::distributed::DistributedCoreConstructionBackend
BuildSingleRankCoreConstructionProvider(
    LocalMathBackend backend,
    const VerifiedSingleRankQualification &qualification) {
  const std::string backend_name = backend.descriptor().name;
  const auto evidence = qualification.evidence();
  const std::string validation_manifest =
      qualification.validation_manifest();
  auto state = std::make_shared<ProviderState>(std::move(backend));
  return BuildDistributedCoreConstructionBackend(
      {"single-rank-core:" + backend_name, evidence.provider_version,
       evidence.build_manifest, validation_manifest,
       sam::distributed::CoreConstructionReadiness::kPlatformVerified,
       true, true},
      {[state](const CoreConstructionEstimateRequest &request) {
         (void)state;
         return BuildRankMemory(request).front();
       },
       [state](const sam::distributed::DistributedTriangularFactor &left,
               const std::vector<double> &middle_lambda,
               const Matrix4 &gate,
               const sam::distributed::DistributedTriangularFactor &right,
               const CoreConstructionPlan &plan, std::size_t logical_rank) {
         (void)state;
         return Construct(left, middle_lambda, gate, right, plan,
                          logical_rank);
       },
       [state](const CoreConstructionEstimateRequest &request) {
         (void)state;
         return BuildRankMemory(request);
       }});
}

}  // namespace sam::platform
