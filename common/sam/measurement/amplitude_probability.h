#ifndef SAM_MEASUREMENT_AMPLITUDE_PROBABILITY_H_
#define SAM_MEASUREMENT_AMPLITUDE_PROBABILITY_H_

#include "measurement/distributed_transfer.h"
#include "measurement/measurement_contracts.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace sam::measurement {

struct AmplitudeProbabilityRecord final {
  std::string bitstring;
  ComplexValue amplitude;
  double probability;
};

struct AmplitudeQueryPlan final {
  std::vector<std::string> bitstrings;
  std::vector<std::size_t> slots;
};

AmplitudeQueryPlan AppendAmplitudeQueries(
    const std::vector<std::string> &bitstrings,
    const std::vector<std::size_t> &bit_order_site_ids,
    const std::vector<std::vector<std::size_t>> &block_site_ids,
    std::vector<ContractionQuery> *queries);
AmplitudeQueryPlan AppendAmplitudeQueries(
    const std::vector<std::string> &bitstrings,
    const DistributedTransfer &transfer,
    std::vector<ContractionQuery> *queries);
std::vector<AmplitudeProbabilityRecord> DecodeAmplitudeQueries(
    const AmplitudeQueryPlan &plan, const std::vector<sam::Complex> &values,
    double norm2);

std::vector<std::size_t> DecodeBitstringToBlockPhysicalIndices(
    std::string_view bitstring,
    const std::vector<std::size_t> &bit_order_site_ids,
    const std::vector<std::vector<std::size_t>> &block_site_ids);

std::vector<std::size_t> DecodeBitstringToBlockPhysicalIndices(
    std::string_view bitstring, const DistributedTransfer &transfer);

inline std::vector<std::size_t> DecodeBitstringToBlockPhysicalIndices(
    const std::string_view bitstring, const MeasurementSnapshot &snapshot) {
  std::vector<std::vector<std::size_t>> block_sites;
  const auto *partition = snapshot.state().partition_identity();
  if (partition != nullptr) {
    for (const auto &block : partition->ordered_blocks()) {
      block_sites.push_back(block.physical_site_ids);
    }
  }
  return DecodeBitstringToBlockPhysicalIndices(
      bitstring, snapshot.bit_order_site_ids(), block_sites);
}

std::vector<AmplitudeProbabilityRecord> EvaluateAmplitudeProbabilities(
    const std::vector<std::string> &bitstrings, DistributedTransfer &transfer,
    double norm2);

inline std::vector<AmplitudeProbabilityRecord>
EvaluateAmplitudeProbabilities(const std::vector<std::string> &bitstrings,
                               const MeasurementSnapshot &snapshot,
                               DistributedTransfer &transfer,
                               const double norm2) {
  if (snapshot.bit_order_site_ids() != transfer.bit_order_site_ids()) {
    throw local::LocalInputError(
        "amplitude evaluator snapshot and transfer do not match");
  }
  return EvaluateAmplitudeProbabilities(bitstrings, transfer, norm2);
}

}  // namespace sam::measurement

#endif  // SAM_MEASUREMENT_AMPLITUDE_PROBABILITY_H_
