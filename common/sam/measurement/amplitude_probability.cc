#include "measurement/amplitude_probability.h"

#include "local/local_errors.h"

#include <cmath>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace sam::measurement {

std::vector<std::size_t> DecodeBitstringToBlockPhysicalIndices(
    const std::string_view bitstring,
    const std::vector<std::size_t> &bit_order_site_ids,
    const std::vector<std::vector<std::size_t>> &block_site_ids) {
  if (bitstring.size() != bit_order_site_ids.size() ||
      bit_order_site_ids.empty() || block_site_ids.empty()) {
    throw local::LocalInputError(
        "bitstring length must equal the active-site count");
  }
  std::unordered_map<std::size_t, std::size_t> positions;
  positions.reserve(bit_order_site_ids.size());
  for (std::size_t position = 0; position < bit_order_site_ids.size();
       ++position) {
    if (!positions.emplace(bit_order_site_ids[position], position).second) {
      throw local::LocalInputError("bit order contains a duplicate site");
    }
    if (bitstring[position] != '0' && bitstring[position] != '1') {
      throw local::LocalInputError("bitstring must contain only zero and one");
    }
  }

  std::vector<std::size_t> result;
  result.reserve(block_site_ids.size());
  std::size_t covered_sites = 0;
  std::unordered_set<std::size_t> covered;
  for (const auto &sites : block_site_ids) {
    if (sites.empty()) {
      throw local::LocalInputError("amplitude block has no physical site");
    }
    std::size_t physical = 0;
    for (std::size_t local_site = 0; local_site < sites.size(); ++local_site) {
      const auto found = positions.find(sites[local_site]);
      if (found == positions.end()) {
        throw local::LocalInputError(
            "amplitude block site is absent from the bit order");
      }
      if (!covered.insert(sites[local_site]).second) {
        throw local::LocalInputError(
            "amplitude block sites contain a duplicate");
      }
      physical |= static_cast<std::size_t>(bitstring[found->second] - '0')
                  << local_site;
      ++covered_sites;
    }
    result.push_back(physical);
  }
  if (covered_sites != bit_order_site_ids.size() ||
      covered.size() != bit_order_site_ids.size()) {
    throw local::LocalInputError(
        "amplitude block sites do not cover the bit order exactly");
  }
  return result;
}

std::vector<std::size_t> DecodeBitstringToBlockPhysicalIndices(
    const std::string_view bitstring, const DistributedTransfer &transfer) {
  std::vector<std::vector<std::size_t>> block_sites;
  block_sites.reserve(transfer.block_count());
  for (std::size_t ordinal = 0; ordinal < transfer.block_count(); ++ordinal) {
    block_sites.push_back(transfer.block_site_ids(ordinal));
  }
  return DecodeBitstringToBlockPhysicalIndices(
      bitstring, transfer.bit_order_site_ids(), block_sites);
}

AmplitudeQueryPlan AppendAmplitudeQueries(
    const std::vector<std::string> &bitstrings,
    const std::vector<std::size_t> &bit_order_site_ids,
    const std::vector<std::vector<std::size_t>> &block_site_ids,
    std::vector<ContractionQuery> *queries) {
  if (queries == nullptr) throw local::LocalInputError("amplitude query list is null");
  AmplitudeQueryPlan plan;
  plan.bitstrings = bitstrings;
  plan.slots.reserve(bitstrings.size());
  std::map<std::vector<std::size_t>, std::size_t> slots;
  for (const auto &bitstring : bitstrings) {
    auto indices = DecodeBitstringToBlockPhysicalIndices(
        bitstring, bit_order_site_ids, block_site_ids);
    const auto found = slots.find(indices);
    if (found != slots.end()) {
      plan.slots.push_back(found->second);
    } else {
      const auto slot = queries->size();
      slots.emplace(indices, slot);
      queries->push_back({ContractionQuery::Kind::kAmplitude,
                          std::move(indices), {}});
      plan.slots.push_back(slot);
    }
  }
  return plan;
}

AmplitudeQueryPlan AppendAmplitudeQueries(
    const std::vector<std::string> &bitstrings,
    const DistributedTransfer &transfer,
    std::vector<ContractionQuery> *queries) {
  std::vector<std::vector<std::size_t>> blocks;
  blocks.reserve(transfer.block_count());
  for (std::size_t i = 0; i < transfer.block_count(); ++i) {
    blocks.push_back(transfer.block_site_ids(i));
  }
  return AppendAmplitudeQueries(bitstrings, transfer.bit_order_site_ids(),
                                blocks, queries);
}

std::vector<AmplitudeProbabilityRecord> DecodeAmplitudeQueries(
    const AmplitudeQueryPlan &plan, const std::vector<sam::Complex> &values,
    const double norm2) {
  if (!std::isfinite(norm2) || norm2 <= 0.0) {
    throw local::NumericalFailure(
        "amplitude normalization requires a finite positive norm");
  }
  if (plan.slots.size() != plan.bitstrings.size()) {
    throw local::InternalFault("amplitude query plan is inconsistent");
  }
  const double scale = std::sqrt(norm2);
  std::vector<AmplitudeProbabilityRecord> result;
  result.reserve(plan.bitstrings.size());
  for (std::size_t i = 0; i < plan.bitstrings.size(); ++i) {
    const auto amplitude = values.at(plan.slots[i]) / scale;
    if (!std::isfinite(amplitude.real()) ||
        !std::isfinite(amplitude.imag())) {
      throw local::NumericalFailure("normalized amplitude is nonfinite");
    }
    const double probability = std::norm(amplitude);
    if (!std::isfinite(probability)) {
      throw local::NumericalFailure("Born probability is nonfinite");
    }
    result.push_back({plan.bitstrings[i],
                      {amplitude.real(), amplitude.imag()}, probability});
  }
  return result;
}

std::vector<AmplitudeProbabilityRecord> EvaluateAmplitudeProbabilities(
    const std::vector<std::string> &bitstrings, DistributedTransfer &transfer,
    const double norm2) {
  std::vector<ContractionQuery> queries;
  const auto plan = AppendAmplitudeQueries(bitstrings, transfer, &queries);
  std::vector<sam::Complex> values;
  values.reserve(queries.size());
  for (const auto &query : queries) {
    values.push_back(transfer.ContractAmplitude(query.physical_indices));
  }
  return DecodeAmplitudeQueries(plan, values, norm2);
}

}  // namespace sam::measurement
