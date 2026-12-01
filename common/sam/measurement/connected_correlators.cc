#include "measurement/connected_correlators.h"
#include "local/local_errors.h"
#include <cmath>
#include <algorithm>
#include <set>

namespace sam::measurement {

ExpectationQueryAppender::Key ExpectationQueryAppender::OperatorKey(
    const std::vector<SiteOperator> &operators) {
  Key key;
  key.reserve(operators.size());
  for (const auto &op : operators) key.emplace_back(op.site_id, op.op);
  return key;
}

ExpectationQueryAppender::ExpectationQueryAppender(
    std::vector<ContractionQuery> *queries) : queries_(queries) {
  if (queries == nullptr) throw local::LocalInputError("expectation query list is null");
  for (std::size_t i = 0; i < queries->size(); ++i) {
    if ((*queries)[i].kind == ContractionQuery::Kind::kExpectation)
      slots_.emplace(OperatorKey((*queries)[i].operators), i);
  }
}

std::size_t ExpectationQueryAppender::Append(
    const std::vector<SiteOperator> &operators) {
  const auto key = OperatorKey(operators);
  const auto found = slots_.find(key);
  if (found != slots_.end()) return found->second;
  const auto slot = queries_->size();
  queries_->push_back({ContractionQuery::Kind::kExpectation, {}, operators});
  slots_.emplace(key, slot);
  return slot;
}

std::vector<std::optional<ConnectedQueryDependencies>> AppendConnectedQueries(
    const std::vector<bool> &connected, std::vector<ContractionQuery> *queries) {
  if (queries == nullptr || connected.size() != queries->size())
    throw local::LocalInputError("connected query flags differ from query count");
  const auto count = queries->size();
  std::vector<std::optional<ConnectedQueryDependencies>> dependencies(count);
  if (std::none_of(connected.begin(), connected.end(), [](bool flag) { return flag; }))
    return dependencies;
  ExpectationQueryAppender appender(queries);
  for (std::size_t i = 0; i < count; ++i) {
    if (!connected[i]) continue;
    const auto query = (*queries)[i];
    if (query.kind != ContractionQuery::Kind::kExpectation || query.operators.size() != 2)
      throw local::LocalInputError("connected expectation requires exactly two operators");
    dependencies[i] = ConnectedQueryDependencies{
        appender.Append({query.operators[0]}), appender.Append({query.operators[1]})};
  }
  return dependencies;
}

sam::Complex ConnectedExpectation(const sam::Complex pair,
                                 const sam::Complex first,
                                 const sam::Complex second, const double norm2) {
  if (!std::isfinite(norm2) || norm2 <= 0)
    throw local::NumericalFailure("connected expectation requires finite positive norm");
  const auto finite = [](const sam::Complex value) {
    return std::isfinite(value.real()) && std::isfinite(value.imag());
  };
  if (!finite(pair) || !finite(first) || !finite(second))
    throw local::NumericalFailure("connected contraction is nonfinite");
  const auto result = pair / norm2 - (first / norm2) * (second / norm2);
  if (!finite(result)) throw local::NumericalFailure("connected expectation is nonfinite");
  return result;
}

ConnectedQueryCompletion::ConnectedQueryCompletion(
    const std::vector<std::optional<ConnectedQueryDependencies>> &dependencies,
    const std::size_t contraction_count)
    : dependencies_(dependencies), values_(contraction_count),
      consumers_(contraction_count), pending_(dependencies.size()) {
  if (dependencies.size() > contraction_count)
    throw local::LocalInputError("connected outputs exceed contraction count");
  for (std::size_t i = 0; i < dependencies.size(); ++i) {
    std::set<std::size_t> inputs{i};
    if (dependencies[i]) {
      inputs.insert(0); // Independent measurement contract fixes slot zero=NORM.
      inputs.insert(dependencies[i]->first);
      inputs.insert(dependencies[i]->second);
    }
    pending_[i] = inputs.size();
    for (const auto input : inputs) {
      if (input >= contraction_count)
        throw local::LocalInputError("connected dependency outside contraction count");
      consumers_[input].push_back(i);
    }
  }
}

std::vector<std::size_t> ConnectedQueryCompletion::Record(
    const std::size_t slot, const sam::Complex value) {
  if (slot >= values_.size() || values_[slot])
    throw local::InternalFault("contraction completion slot invalid or duplicated");
  if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
    throw local::NumericalFailure("completed contraction is nonfinite");
  values_[slot] = value;
  std::vector<std::size_t> ready;
  for (const auto id : consumers_[slot]) {
    if (--pending_[id] == 0) ready.push_back(id);
  }
  return ready;
}

sam::Complex ConnectedQueryCompletion::Raw(const std::size_t slot) const {
  if (slot >= values_.size() || !values_[slot])
    throw local::InternalFault("connected contraction is incomplete");
  return *values_[slot];
}

sam::Complex ConnectedQueryCompletion::Connected(
    const std::size_t query_id, const double norm2) const {
  if (query_id >= dependencies_.size() || !dependencies_[query_id] || pending_[query_id])
    throw local::InternalFault("connected query is invalid or incomplete");
  const auto dependency = *dependencies_[query_id];
  return ConnectedExpectation(Raw(query_id), Raw(dependency.first),
                              Raw(dependency.second), norm2);
}

}  // namespace sam::measurement
