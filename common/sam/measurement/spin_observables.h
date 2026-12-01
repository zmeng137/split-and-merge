#ifndef SAM_MEASUREMENT_SPIN_OBSERVABLES_H_
#define SAM_MEASUREMENT_SPIN_OBSERVABLES_H_

#include "local/local_errors.h"
#include "measurement/distributed_transfer.h"
#include "measurement/measurement_contracts.h"
#include "measurement/connected_correlators.h"

#include <cstddef>
#include <functional>
#include <vector>

namespace sam::measurement {

struct OneSiteObservableRecord final {
  std::size_t site_id;
  ComplexValue value;
};

struct CorrelatorRecord final {
  std::size_t target_site_id;
  std::size_t reference_site_id;
  ComplexValue value;
};

struct ObservableResult final {
  ObservableKind kind;
  std::vector<OneSiteObservableRecord> one_site;
  std::vector<CorrelatorRecord> correlators;
  bool connected = false;
};

struct SpinObservableEntry final {
  std::size_t target_site_id;
  std::size_t reference_site_id;
  std::vector<std::size_t> slots;
  bool hermitian;
  std::vector<ConnectedQueryDependencies> connected_dependencies = {};
};
struct SpinObservableQueryPlan final {
  std::vector<ObservableKind> kinds;
  std::vector<std::vector<SpinObservableEntry>> entries;
  std::vector<bool> connected;
};
SpinObservableQueryPlan AppendSpinObservableQueries(
    const std::vector<ObservableKind> &kinds,
    const std::vector<std::size_t> &site_ids,
    std::vector<ContractionQuery> *queries,
    const std::vector<bool> &connected = {});
std::vector<ObservableResult> DecodeSpinObservableQueries(
    const SpinObservableQueryPlan &plan,
    const std::vector<sam::Complex> &values, double norm2,
    const std::function<sam::Complex(sam::Complex)> &require_hermitian);

std::vector<ObservableResult> EvaluateSpinObservables(
    const std::vector<ObservableKind> &kinds, DistributedTransfer &transfer,
    double norm2);

inline std::vector<ObservableResult> EvaluateSpinObservables(
    const std::vector<ObservableKind> &kinds,
    const MeasurementSnapshot &snapshot, DistributedTransfer &transfer,
    const double norm2) {
  if (snapshot.bit_order_site_ids() != transfer.bit_order_site_ids()) {
    throw local::LocalInputError(
        "spin evaluator snapshot and transfer do not match");
  }
  return EvaluateSpinObservables(kinds, transfer, norm2);
}

}  // namespace sam::measurement

#endif  // SAM_MEASUREMENT_SPIN_OBSERVABLES_H_
