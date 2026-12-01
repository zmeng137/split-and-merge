#include "measurement/truncation_diagnostics.h"

#include "local/local_errors.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace sam::measurement {
namespace {

[[noreturn]] void Invalid(const char *message) {
  throw sam::local::LocalInputError(message);
}

std::size_t BlockOrdinalForSite(
    const std::vector<distributed::LogicalBlockRecord> &blocks,
    const std::size_t site) {
  std::optional<std::size_t> result;
  for (std::size_t ordinal = 0; ordinal < blocks.size(); ++ordinal) {
    const auto &sites = blocks[ordinal].physical_site_ids;
    if (std::find(sites.begin(), sites.end(), site) == sites.end()) continue;
    if (result.has_value()) Invalid("Stage 7 site belongs to multiple blocks");
    result = ordinal;
  }
  if (!result.has_value()) Invalid("Stage 7 gate site is absent from checkpoint");
  return *result;
}

const distributed::CompiledOperationReceipt &OperationForEvent(
    const distributed::CompiledLayerReceipt &layer,
    const std::size_t occurrence) {
  const distributed::CompiledOperationReceipt *result = nullptr;
  for (const auto &operation : layer.operations) {
    if (!operation.task_ordinal.has_value() ||
        *operation.task_ordinal != occurrence) {
      continue;
    }
    if (result != nullptr) {
      Invalid("Stage 7 truncation occurrence maps to multiple operations");
    }
    result = &operation;
  }
  if (result == nullptr ||
      result->kind != distributed::CompiledOperationKind::kCrossBlockTwoSite ||
      result->ordered_sites.size() != 2) {
    Invalid("Stage 7 truncation occurrence lacks one cross-block operation");
  }
  return *result;
}

double ProductFromLog(const long double log_product) {
  if (std::isinf(log_product) && log_product < 0.0L) return 0.0;
  const long double value = std::exp(log_product);
  if (!std::isfinite(value) || value < 0.0L || value > 1.0L) {
    throw sam::local::NumericalFailure(
        "Stage 7 retained-weight product is invalid");
  }
  return static_cast<double>(value);
}

}  // namespace

const char *TruncationEventKindName(
    const TruncationEventKind kind) noexcept {
  switch (kind) {
    case TruncationEventKind::kCrossBlockGate:
      return "cross_block_gate";
    case TruncationEventKind::kPartitionRegroup:
      return "partition_regroup";
  }
  return "unknown";
}

TruncationDiagnostics BuildTruncationDiagnostics(
    const distributed::CanonicalDistributedCheckpointV2Header &header,
    const std::vector<distributed::CompiledLayerReceipt> &compiled) {
  const std::size_t layer_count = header.identity.completed_layer_count;
  if (compiled.size() != layer_count || header.logical_blocks.empty()) {
    Invalid("Stage 7 compiled execution is detached from checkpoint");
  }
  for (std::size_t layer = 0; layer < layer_count; ++layer) {
    if (compiled[layer].layer_ordinal != layer) {
      Invalid("Stage 7 compiled layer order is invalid");
    }
  }

  TruncationDiagnostics result;
  result.semantic_label = "product_of_local_retained_weights";
  result.layers.reserve(layer_count);
  long double cumulative_log = 0.0L;

  for (std::size_t layer = 0; layer < layer_count; ++layer) {
    LayerTruncationDiagnostic layer_result{};
    layer_result.layer_ordinal = layer;
    long double layer_log = 0.0L;
    std::size_t expected_regroup_bond = 0;
    for (const auto &event : header.truncation_journal) {
      if (event.layer_ordinal != layer) continue;
      if (event.full_rank == 0 || event.retained_rank == 0 ||
          event.retained_rank > event.full_rank ||
          !std::isfinite(event.relative_discarded_weight) ||
          event.relative_discarded_weight < 0.0 ||
          event.relative_discarded_weight > 1.0 ||
          event.evidence_fingerprint == 0) {
        Invalid("Stage 7 truncation evidence is invalid");
      }
      const double retained = 1.0 - event.relative_discarded_weight;
      if (distributed::IsRegroupTruncationOccurrence(
              event.occurrence_ordinal)) {
        const std::size_t bond =
            event.occurrence_ordinal -
            distributed::kRegroupTruncationOccurrenceBase;
        if (bond != expected_regroup_bond++) {
          Invalid("Stage 7 regroup SVD bonds are not canonically ordered");
        }
        layer_result.events.push_back(
            {TruncationEventKind::kPartitionRegroup,
             event.layer_ordinal,
             bond,
             std::nullopt,
             std::nullopt,
             std::nullopt,
             bond,
             event.full_rank,
             event.retained_rank,
             event.relative_discarded_weight,
             retained,
             event.tolerance_satisfied,
             event.hit_rank_cap,
             event.evidence_fingerprint});
      } else {
        const auto &operation =
            OperationForEvent(compiled[layer], event.occurrence_ordinal);
        const auto first = BlockOrdinalForSite(
            header.logical_blocks, operation.ordered_sites[0]);
        const auto second = BlockOrdinalForSite(
            header.logical_blocks, operation.ordered_sites[1]);
        const auto left = std::min(first, second);
        const auto right = std::max(first, second);
        if (right != left + 1) {
          Invalid("Stage 7 truncated gate does not identify one MPS bond");
        }
        layer_result.events.push_back(
            {TruncationEventKind::kCrossBlockGate,
             event.layer_ordinal,
             event.occurrence_ordinal,
             std::array<std::size_t, 2>{operation.ordered_sites[0],
                                        operation.ordered_sites[1]},
             header.logical_blocks[left].block_id,
             header.logical_blocks[right].block_id,
             std::nullopt,
             event.full_rank,
             event.retained_rank,
             event.relative_discarded_weight,
             retained,
             event.tolerance_satisfied,
             event.hit_rank_cap,
             event.evidence_fingerprint});
      }
      ++layer_result.svd_count;
      if (event.retained_rank < event.full_rank) {
        ++layer_result.truncated_bond_count;
      }
      if (retained == 0.0) {
        layer_log = -std::numeric_limits<long double>::infinity();
      } else if (!std::isinf(layer_log)) {
        layer_log += std::log1p(
            -static_cast<long double>(event.relative_discarded_weight));
      }
    }
    layer_result.retained_weight = ProductFromLog(layer_log);
    if (layer_result.retained_weight == 0.0 || std::isinf(cumulative_log)) {
      cumulative_log = -std::numeric_limits<long double>::infinity();
    } else {
      cumulative_log += layer_log;
    }
    layer_result.cumulative_retained_weight = ProductFromLog(cumulative_log);
    result.layers.push_back(std::move(layer_result));
  }

  for (const auto &event : header.truncation_journal) {
    if (event.layer_ordinal >= layer_count) {
      Invalid("Stage 7 truncation event is outside compiled execution");
    }
  }
  result.final_retained_weight = ProductFromLog(cumulative_log);
  result.final_estimated_error =
      std::max(0.0, 1.0 - result.final_retained_weight);
  return result;
}

}  // namespace sam::measurement
