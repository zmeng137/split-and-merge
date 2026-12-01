#ifndef SAM_MEASUREMENT_CONNECTED_CORRELATORS_H_
#define SAM_MEASUREMENT_CONNECTED_CORRELATORS_H_

#include "measurement/distributed_transfer.h"
#include <map>
#include <utility>

namespace sam::measurement {

// Exact ordered operator keys preserve equal-site noncommutative products.
class ExpectationQueryAppender final {
 public:
  explicit ExpectationQueryAppender(std::vector<ContractionQuery> *queries);
  std::size_t Append(const std::vector<SiteOperator> &operators);
 private:
  using Key = std::vector<std::pair<std::size_t, LocalSpinOp>>;
  static Key OperatorKey(const std::vector<SiteOperator> &operators);
  std::vector<ContractionQuery> *queries_;
  std::map<Key, std::size_t> slots_;
};

struct ConnectedQueryDependencies final {
  std::size_t first;
  std::size_t second;
};

// Original queries remain in-place (including duplicates); dependencies append.
std::vector<std::optional<ConnectedQueryDependencies>> AppendConnectedQueries(
    const std::vector<bool> &connected, std::vector<ContractionQuery> *queries);

sam::Complex ConnectedExpectation(sam::Complex pair, sam::Complex first,
                                 sam::Complex second, double norm2);

// Publishes logical results only when their original and auxiliary contractions
// are complete. Dependencies may finish in any order in the shared batch graph.
class ConnectedQueryCompletion final {
 public:
  ConnectedQueryCompletion(
      const std::vector<std::optional<ConnectedQueryDependencies>> &dependencies,
      std::size_t contraction_count);
  std::vector<std::size_t> Record(std::size_t slot, sam::Complex value);
  sam::Complex Raw(std::size_t slot) const;
  sam::Complex Connected(std::size_t query_id, double norm2) const;
 private:
  std::vector<std::optional<ConnectedQueryDependencies>> dependencies_;
  std::vector<std::optional<sam::Complex>> values_;
  std::vector<std::vector<std::size_t>> consumers_;
  std::vector<std::size_t> pending_;
};

}  // namespace sam::measurement
#endif
