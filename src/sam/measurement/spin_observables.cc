#include "measurement/spin_observables.h"

#include <cmath>
#include <utility>

namespace sam::measurement {
namespace {

bool IsOneSite(const ObservableKind kind) noexcept {
  return kind == ObservableKind::kSx || kind == ObservableKind::kSy ||
         kind == ObservableKind::kSz;
}

LocalSpinOp OneSiteComponent(const ObservableKind kind) {
  switch (kind) {
    case ObservableKind::kSx: return LocalSpinOp::kSx;
    case ObservableKind::kSy: return LocalSpinOp::kSy;
    case ObservableKind::kSz: return LocalSpinOp::kSz;
    default:
      throw local::LocalInputError("observable is not a one-site spin");
  }
}

std::pair<LocalSpinOp, LocalSpinOp> PairComponents(
    const ObservableKind kind) {
  switch (kind) {
    case ObservableKind::kSxx:
      return {LocalSpinOp::kSx, LocalSpinOp::kSx};
    case ObservableKind::kSxy:
      return {LocalSpinOp::kSx, LocalSpinOp::kSy};
    case ObservableKind::kSxz:
      return {LocalSpinOp::kSx, LocalSpinOp::kSz};
    case ObservableKind::kSyx:
      return {LocalSpinOp::kSy, LocalSpinOp::kSx};
    case ObservableKind::kSyy:
      return {LocalSpinOp::kSy, LocalSpinOp::kSy};
    case ObservableKind::kSyz:
      return {LocalSpinOp::kSy, LocalSpinOp::kSz};
    case ObservableKind::kSzx:
      return {LocalSpinOp::kSz, LocalSpinOp::kSx};
    case ObservableKind::kSzy:
      return {LocalSpinOp::kSz, LocalSpinOp::kSy};
    case ObservableKind::kSzz:
      return {LocalSpinOp::kSz, LocalSpinOp::kSz};
    default:
      throw local::LocalInputError("observable is not a spin correlator");
  }
}

ComplexValue Value(const sam::Complex value) {
  if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
    throw local::NumericalFailure("normalized spin observable is nonfinite");
  }
  return {value.real(), value.imag()};
}

}  // namespace

SpinObservableQueryPlan AppendSpinObservableQueries(
    const std::vector<ObservableKind> &kinds,
    const std::vector<std::size_t> &sites,
    std::vector<ContractionQuery> *queries,
    const std::vector<bool> &connected) {
  if (queries == nullptr) throw local::LocalInputError("spin query list is null");
  if (!connected.empty() && connected.size() != kinds.size())
    throw local::LocalInputError("spin connected flags differ from observable count");
  SpinObservableQueryPlan plan;
  plan.kinds = kinds;
  plan.connected = connected.empty() ? std::vector<bool>(kinds.size(), false) : connected;
  plan.entries.reserve(kinds.size());
  ExpectationQueryAppender appender(queries);
  const auto append = [&](const std::vector<SiteOperator> &operators) {
    return appender.Append(operators);
  };
  for (std::size_t ordinal = 0; ordinal < kinds.size(); ++ordinal) {
    const auto kind = kinds[ordinal];
    const bool is_connected = plan.connected[ordinal];
    std::vector<SpinObservableEntry> entries;
    if (IsOneSite(kind)) {
      if (is_connected) throw local::LocalInputError("connected requires a spin correlator");
      entries.reserve(sites.size());
      for (const auto site : sites) {
        entries.push_back({site, site,
                           {append({{site, OneSiteComponent(kind)}})}, true});
      }
    } else {
      entries.reserve(local::CheckedMultiply({sites.size(), sites.size()}));
      for (const auto reference : sites) {
        for (const auto target : sites) {
          std::vector<std::size_t> slots;
          std::vector<ConnectedQueryDependencies> dependencies;
          bool hermitian = true;
          const auto append_pair = [&](LocalSpinOp first, LocalSpinOp second) {
            slots.push_back(append({{reference, second}, {target, first}}));
            if (is_connected) dependencies.push_back({
                append({{target, first}}), append({{reference, second}})});
          };
          if (kind == ObservableKind::kSDotS) {
            for (const auto component : {LocalSpinOp::kSx, LocalSpinOp::kSy,
                                         LocalSpinOp::kSz}) {
              append_pair(component, component);
            }
          } else {
            const auto components = PairComponents(kind);
            append_pair(components.first, components.second);
            hermitian = target != reference ||
                        components.first == components.second;
          }
          entries.push_back({target, reference, std::move(slots), hermitian,
                             std::move(dependencies)});
        }
      }
    }
    plan.entries.push_back(std::move(entries));
  }
  return plan;
}

std::vector<ObservableResult> DecodeSpinObservableQueries(
    const SpinObservableQueryPlan &plan,
    const std::vector<sam::Complex> &values, const double norm2,
    const std::function<sam::Complex(sam::Complex)> &require_hermitian) {
  if (!std::isfinite(norm2) || norm2 <= 0.0) {
    throw local::NumericalFailure(
        "spin normalization requires a finite positive norm");
  }
  if (plan.kinds.size() != plan.entries.size() ||
      (!plan.connected.empty() && plan.connected.size() != plan.kinds.size())) {
    throw local::InternalFault("spin query plan is inconsistent");
  }
  std::vector<ObservableResult> results;
  results.reserve(plan.kinds.size());
  for (std::size_t i = 0; i < plan.kinds.size(); ++i) {
    ObservableResult result{plan.kinds[i], {}, {}};
    result.connected = !plan.connected.empty() && plan.connected[i];
    for (const auto &entry : plan.entries[i]) {
      sam::Complex normalized{0.0, 0.0};
      if (result.connected) {
        if (entry.connected_dependencies.size() != entry.slots.size())
          throw local::InternalFault("connected spin dependencies are inconsistent");
        for (std::size_t term = 0; term < entry.slots.size(); ++term) {
          const auto dependency = entry.connected_dependencies[term];
          normalized += ConnectedExpectation(values.at(entry.slots[term]),
              values.at(dependency.first), values.at(dependency.second), norm2);
        }
      } else {
        for (const auto slot : entry.slots) normalized += values.at(slot);
        normalized /= norm2;
      }
      if (entry.hermitian) normalized = require_hermitian(normalized);
      if (IsOneSite(plan.kinds[i])) {
        result.one_site.push_back({entry.target_site_id, Value(normalized)});
      } else {
        result.correlators.push_back({entry.target_site_id,
                                      entry.reference_site_id,
                                      Value(normalized)});
      }
    }
    results.push_back(std::move(result));
  }
  return results;
}

std::vector<ObservableResult> EvaluateSpinObservables(
    const std::vector<ObservableKind> &kinds, DistributedTransfer &transfer,
    const double norm2) {
  std::vector<ContractionQuery> queries;
  const auto plan = AppendSpinObservableQueries(
      kinds, transfer.bit_order_site_ids(), &queries);
  std::vector<sam::Complex> values;
  values.reserve(queries.size());
  for (const auto &query : queries) {
    values.push_back(transfer.ContractExpectation(query.operators));
  }
  return DecodeSpinObservableQueries(plan, values, norm2,
      [&](const sam::Complex value) { return transfer.RequireHermitian(value); });
}

}  // namespace sam::measurement
