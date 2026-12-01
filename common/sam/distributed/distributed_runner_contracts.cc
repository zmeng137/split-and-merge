#include "distributed/distributed_runner_contracts.h"

#include "distributed/canonical_distributed_checkpoint_v2.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <type_traits>
#include <utility>

namespace sam::distributed::runner {
namespace {

void ValidateTolerance(double tolerance) {
  if (!std::isfinite(tolerance) || tolerance <= 0.0 || tolerance >= 1.0) {
    throw sam::local::LocalInputError(
        "truncation tolerance must be finite, positive, and less than one");
  }
}

struct TruncationProductAccumulator final {
  std::size_t event_count = 0;
  long double log_fidelity = 0.0L;
};

LayerTruncationProductSummary FinalizeTruncationProduct(
    const std::size_t layer_ordinal,
    const TruncationProductAccumulator &accumulator) {
  const long double fidelity = std::exp(accumulator.log_fidelity);
  const long double amplitude = std::exp(0.5L * accumulator.log_fidelity);
  const double log_product = static_cast<double>(accumulator.log_fidelity);
  const double log10_product = static_cast<double>(
      accumulator.log_fidelity / std::log(10.0L));
  if (!std::isfinite(log_product) || !std::isfinite(log10_product) ||
      !std::isfinite(fidelity) || !std::isfinite(amplitude) ||
      fidelity < 0.0L || fidelity > 1.0L || amplitude < 0.0L ||
      amplitude > 1.0L) {
    throw sam::local::NumericalFailure(
        "truncation product summary is nonfinite");
  }
  return {layer_ordinal, accumulator.event_count,
          static_cast<double>(amplitude), static_cast<double>(fidelity),
          static_cast<double>(fidelity), log_product, log10_product,
          static_cast<double>(fidelity) == 0.0};
}

}  // namespace

RetentionPolicy ValidateRetentionPolicy(RetentionPolicy policy) {
  std::visit(
      [](const auto &value) {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, ToleranceOnlyRetention>) {
          ValidateTolerance(value.trunc_tol);
        } else if constexpr (std::is_same_v<T,
                                            ToleranceWithCapRetention>) {
          if (!value.fixed_rank) ValidateTolerance(value.trunc_tol);
          else if (value.trunc_tol != 0.0) throw sam::local::LocalInputError("fixed rank rejects tolerance");
          if (value.chi_max == 0) {
            throw sam::local::LocalInputError(
                "retention rank cap must be positive");
          }
        }
      },
      policy);
  return policy;
}

std::size_t ResolveMaximumRetainedRank(const RetentionPolicy &policy,
                                       std::size_t spectrum_size) {
  if (spectrum_size == 0) {
    throw sam::local::LocalInputError("SVD spectrum must not be empty");
  }
  const RetentionPolicy validated = ValidateRetentionPolicy(policy);
  return std::visit(
      [spectrum_size](const auto &value) {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, ToleranceWithCapRetention>) {
          return std::min(spectrum_size, value.chi_max);
        }
        return spectrum_size;
      },
      validated);
}

TruncationProductSummary SummarizeTruncationJournal(
    const std::vector<TruncationJournalRecord> &journal) {
  std::map<std::size_t, TruncationProductAccumulator> layer_accumulators;
  TruncationProductAccumulator total;
  for (const auto &record : journal) {
    const double epsilon = record.relative_discarded_weight;
    if (!std::isfinite(epsilon) || epsilon < 0.0 || epsilon >= 1.0) {
      throw sam::local::NumericalFailure(
          "truncation journal weight is outside [0, 1)");
    }
    const long double contribution =
        std::log1p(-static_cast<long double>(epsilon));
    auto &layer = layer_accumulators[record.layer_ordinal];
    ++layer.event_count;
    layer.log_fidelity += contribution;
    ++total.event_count;
    total.log_fidelity += contribution;
  }

  std::vector<LayerTruncationProductSummary> layers;
  layers.reserve(layer_accumulators.size());
  for (const auto &[layer_ordinal, accumulator] : layer_accumulators) {
    layers.push_back(FinalizeTruncationProduct(layer_ordinal, accumulator));
  }
  const auto overall = FinalizeTruncationProduct(0, total);
  return {std::move(layers), total.event_count,
          overall.survival_amplitude_product,
          overall.estimated_truncation_fidelity,
          overall.retained_weight_product, overall.log_retained_weight_product,
          overall.log10_retained_weight_product,
          overall.retained_weight_product_underflow};
}

NormSchedule CanonicalizeNormSchedule(NormSchedule schedule,
                                      std::size_t layer_count) {
  std::visit(
      [layer_count](auto &value) {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, SelectedLayers>) {
          std::sort(value.layer_ordinals.begin(), value.layer_ordinals.end());
          value.layer_ordinals.erase(
              std::unique(value.layer_ordinals.begin(),
                          value.layer_ordinals.end()),
              value.layer_ordinals.end());
          if (!value.layer_ordinals.empty() &&
              value.layer_ordinals.back() >= layer_count) {
            throw sam::local::LocalInputError(
                "selected norm layer is outside the circuit");
          }
        } else if constexpr (std::is_same_v<T, EveryKLayers>) {
          if (value.k == 0) {
            throw sam::local::LocalInputError(
                "norm observation interval must be positive");
          }
        }
      },
      schedule);
  return schedule;
}

bool IsNormObservationLayer(const NormSchedule &schedule,
                            std::size_t layer_ordinal,
                            std::size_t layer_count) {
  if (layer_ordinal >= layer_count) {
    throw sam::local::LocalInputError(
        "norm observation layer is outside the circuit");
  }
  const NormSchedule canonical =
      CanonicalizeNormSchedule(schedule, layer_count);
  if (layer_ordinal + 1 == layer_count) {
    return true;
  }
  return std::visit(
      [layer_ordinal](const auto &value) {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, FinalOnly>) {
          return false;
        } else if constexpr (std::is_same_v<T, SelectedLayers>) {
          return std::binary_search(value.layer_ordinals.begin(),
                                    value.layer_ordinals.end(), layer_ordinal);
        } else if constexpr (std::is_same_v<T, EveryKLayers>) {
          return value.k != 0 && (layer_ordinal + 1) % value.k == 0;
        }
        return true;
      },
      canonical);
}

ReplanRequired::ReplanRequired(const char *message,
                               std::size_t layer_ordinal,
                               std::size_t wave_ordinal,
                               std::uint64_t failure_phase,
                               std::uint64_t plan_fingerprint,
                               std::uint64_t feedback_fingerprint)
    : sam::local::ResourceLimit(message),
      layer_ordinal_(layer_ordinal),
      wave_ordinal_(wave_ordinal),
      failure_phase_(failure_phase),
      plan_fingerprint_(plan_fingerprint),
      feedback_fingerprint_(feedback_fingerprint) {}

std::size_t ReplanRequired::layer_ordinal() const noexcept {
  return layer_ordinal_;
}

std::size_t ReplanRequired::wave_ordinal() const noexcept {
  return wave_ordinal_;
}

std::uint64_t ReplanRequired::failure_phase() const noexcept {
  return failure_phase_;
}

std::uint64_t ReplanRequired::plan_fingerprint() const noexcept {
  return plan_fingerprint_;
}

std::uint64_t ReplanRequired::feedback_fingerprint() const noexcept {
  return feedback_fingerprint_;
}

RecoveryRequired::RecoveryRequired(
    const char *message, std::size_t source_layer_ordinal,
    std::uint64_t source_generation,
    std::uint64_t source_checkpoint_fingerprint)
    : std::runtime_error(message),
      source_layer_ordinal_(source_layer_ordinal),
      source_generation_(source_generation),
      source_checkpoint_fingerprint_(source_checkpoint_fingerprint) {}

std::size_t RecoveryRequired::source_layer_ordinal() const noexcept {
  return source_layer_ordinal_;
}

std::uint64_t RecoveryRequired::source_generation() const noexcept {
  return source_generation_;
}

std::uint64_t RecoveryRequired::source_checkpoint_fingerprint()
    const noexcept {
  return source_checkpoint_fingerprint_;
}

}  // namespace sam::distributed::runner

namespace sam::distributed {
namespace {

bool IsFiniteNonnegative(double value) noexcept {
  return std::isfinite(value) && value >= 0.0;
}

bool IsFinitePositive(double value) noexcept {
  return std::isfinite(value) && value > 0.0;
}

void Require(bool condition, const char *message) {
  if (!condition) {
    throw sam::local::InternalFault(message);
  }
}

std::uint64_t CheckedProduct(std::size_t first, std::size_t second,
                             std::size_t third) {
  const auto maximum = std::numeric_limits<std::uint64_t>::max();
  Require(first == 0 || second <= maximum / first,
          "checkpoint-v2 block extent product overflows");
  const auto pair = static_cast<std::uint64_t>(first) * second;
  Require(pair == 0 || third <= maximum / pair,
          "checkpoint-v2 block extent product overflows");
  return pair * third;
}

std::uint64_t CheckedPayloadAdvance(std::uint64_t offset,
                                    std::uint64_t count,
                                    std::uint64_t bytes_per_element) {
  const auto maximum = std::numeric_limits<std::uint64_t>::max();
  Require(count == 0 || bytes_per_element <= maximum / count,
          "checkpoint-v2 payload byte count overflows");
  const auto bytes = count * bytes_per_element;
  Require(bytes <= maximum - offset,
          "checkpoint-v2 payload offset overflows");
  return offset + bytes;
}

}  // namespace

std::uint64_t NormEvidenceGeneration(const NormEvidence &evidence) noexcept {
  return std::visit(
      [](const auto &value) -> std::uint64_t {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, DerivedNormalizedEvidence>) {
          return value.normalized_generation;
        } else {
          return value.generation;
        }
      },
      evidence);
}

void ValidateCanonicalDistributedCheckpointV2Header(
    const CanonicalDistributedCheckpointV2Header &header) {
  Require(header.version == kSamDistributedCheckpointV2Version,
           "checkpoint-v2 version is invalid");
  Require(header.identity.circuit_fingerprint != 0 &&
              !header.identity.source_circuit_fingerprint.empty() &&
              header.identity.runner_configuration_fingerprint != 0,
          "checkpoint-v2 identity is incomplete");
  Require(header.provenance.layer_plan_fingerprint != 0 &&
              header.provenance.capability_snapshot_fingerprint != 0 &&
              header.provenance.partition_fingerprint != 0 &&
              header.provenance.runtime_fingerprint != 0 &&
              header.provenance.writer_world_size != 0,
          "checkpoint-v2 provenance is incomplete");
  Require(NormEvidenceGeneration(header.norm_evidence) == header.generation,
          "checkpoint-v2 norm evidence is stale");

  Require(!header.logical_blocks.empty(),
          "checkpoint-v2 logical block list is empty");
  std::vector<std::size_t> physical_sites;
  std::size_t previous_block = 0;
  bool have_previous_block = false;
  for (const LogicalBlockRecord &block : header.logical_blocks) {
    Require(!have_previous_block || block.block_id > previous_block,
            "checkpoint-v2 logical blocks are not canonically ordered");
    Require(!block.physical_site_ids.empty() && block.extents[0] != 0 &&
                block.extents[1] != 0 && block.extents[2] != 0,
            "checkpoint-v2 logical block is empty");
    Require(block.physical_site_ids.size() <
                std::numeric_limits<std::size_t>::digits &&
                block.extents[1] ==
                    (std::size_t{1} << block.physical_site_ids.size()),
            "checkpoint-v2 physical extent disagrees with block sites");
    for (const auto site : block.physical_site_ids) {
      Require(std::find(physical_sites.begin(), physical_sites.end(), site) ==
                  physical_sites.end(),
              "checkpoint-v2 physical site is duplicated");
      physical_sites.push_back(site);
    }
    previous_block = block.block_id;
    have_previous_block = true;
  }

  Require(!header.logical_chunks.empty(),
          "checkpoint-v2 logical chunk list is empty");
  std::size_t block_ordinal = 0;
  std::uint64_t expected_begin = 0;
  std::uint64_t expected_payload_offset = 0;
  for (const LogicalChunkRecord &chunk : header.logical_chunks) {
    Require(chunk.logical_count != 0 &&
                chunk.logical_count <=
                    kSamDistributedCheckpointV2ChunkElements &&
                chunk.payload_bytes != 0 && chunk.payload_checksum != 0,
            "checkpoint-v2 logical chunk is empty");
    while (block_ordinal < header.logical_blocks.size() &&
           header.logical_blocks[block_ordinal].block_id < chunk.block_id) {
      const auto &block = header.logical_blocks[block_ordinal];
      const auto elements = CheckedProduct(
          block.extents[0], block.extents[1], block.extents[2]);
      Require(expected_begin == elements,
              "checkpoint-v2 logical chunks do not cover a block");
      ++block_ordinal;
      expected_begin = 0;
    }
    Require(block_ordinal < header.logical_blocks.size() &&
                chunk.block_id == header.logical_blocks[block_ordinal].block_id,
            "checkpoint-v2 logical chunk names an unknown block");
    Require(chunk.logical_begin == expected_begin,
            "checkpoint-v2 logical chunks are not contiguous");
    Require(chunk.logical_count <=
                std::numeric_limits<std::uint64_t>::max() - expected_begin,
            "checkpoint-v2 logical range overflows");
    const auto next_payload_offset = CheckedPayloadAdvance(
        expected_payload_offset, chunk.logical_count, 16);
    Require(chunk.payload_bytes ==
                next_payload_offset - expected_payload_offset &&
                chunk.payload_offset == expected_payload_offset,
            "checkpoint-v2 logical payload layout is invalid");
    expected_begin += chunk.logical_count;
    expected_payload_offset = next_payload_offset;
  }
  while (block_ordinal < header.logical_blocks.size()) {
    const auto &block = header.logical_blocks[block_ordinal];
    const auto elements = CheckedProduct(
        block.extents[0], block.extents[1], block.extents[2]);
    Require(expected_begin == elements,
            "checkpoint-v2 logical chunks do not cover a block");
    ++block_ordinal;
    expected_begin = 0;
  }

  Require(header.schmidt_bonds.size() + 1 == header.logical_blocks.size(),
          "checkpoint-v2 Schmidt bond count is invalid");
  for (std::size_t ordinal = 0; ordinal < header.schmidt_bonds.size();
       ++ordinal) {
    const auto &bond = header.schmidt_bonds[ordinal];
    Require(bond.left_block_id == header.logical_blocks[ordinal].block_id &&
                bond.right_block_id ==
                    header.logical_blocks[ordinal + 1].block_id &&
                bond.bond_dimension != 0 &&
                bond.spectrum_count == bond.bond_dimension &&
                bond.bond_dimension ==
                    header.logical_blocks[ordinal].extents[2] &&
                bond.bond_dimension ==
                    header.logical_blocks[ordinal + 1].extents[0] &&
                bond.payload_offset == expected_payload_offset &&
                bond.spectrum_checksum != 0,
            "checkpoint-v2 Schmidt bond is invalid");
    expected_payload_offset = CheckedPayloadAdvance(
        expected_payload_offset, bond.spectrum_count, 8);
  }

  const TruncationJournalRecord *first_tolerance_cap_miss = nullptr;
  const TruncationJournalRecord *previous_journal_entry = nullptr;
  for (const TruncationJournalRecord &entry : header.truncation_journal) {
    Require(entry.full_rank != 0 && entry.retained_rank != 0 &&
                entry.retained_rank <= entry.full_rank &&
                IsFiniteNonnegative(entry.relative_discarded_weight) &&
                entry.relative_discarded_weight < 1.0 &&
                entry.evidence_fingerprint != 0 &&
                entry.layer_ordinal < header.identity.completed_layer_count,
            "checkpoint-v2 truncation evidence is invalid");
    if (previous_journal_entry != nullptr) {
      Require(entry.layer_ordinal > previous_journal_entry->layer_ordinal ||
                  (entry.layer_ordinal == previous_journal_entry->layer_ordinal &&
                   entry.occurrence_ordinal >
                       previous_journal_entry->occurrence_ordinal),
              "checkpoint-v2 truncation journal is not canonically ordered");
    }
    if (first_tolerance_cap_miss == nullptr && entry.hit_rank_cap &&
        !entry.tolerance_satisfied) {
      first_tolerance_cap_miss = &entry;
    }
    previous_journal_entry = &entry;
  }

  std::visit(
      [](const auto &evidence) {
        using T = std::decay_t<decltype(evidence)>;
        if constexpr (std::is_same_v<T, VerifiedNormEvidence>) {
          Require(evidence.snapshot_fingerprint != 0 &&
                      evidence.arithmetic_fingerprint != 0 &&
                      IsFinitePositive(evidence.norm2) &&
                      IsFiniteNonnegative(evidence.imaginary_residual),
                  "checkpoint-v2 verified norm is invalid");
        } else if constexpr (std::is_same_v<T,
                                            DerivedNormalizedEvidence>) {
          Require(evidence.source_generation <
                          evidence.normalized_generation &&
                      IsFinitePositive(
                          evidence.measured_pre_normalization_norm2) &&
                      IsFinitePositive(evidence.scale) &&
                      evidence.normalization_fingerprint != 0,
                  "checkpoint-v2 derived norm is invalid");
        }
      },
      header.norm_evidence);

  std::visit(
      [&header](const auto &normalization) {
        using T = std::decay_t<decltype(normalization)>;
        if constexpr (std::is_same_v<T, NotNormalizedForGeneration>) {
          Require(normalization.generation == header.generation &&
                      !std::holds_alternative<DerivedNormalizedEvidence>(
                          header.norm_evidence),
                  "checkpoint-v2 unnormalized record is inconsistent");
        } else {
          const auto *derived =
              std::get_if<DerivedNormalizedEvidence>(&header.norm_evidence);
          Require(
              derived != nullptr &&
                  normalization.source_generation ==
                      derived->source_generation &&
                  normalization.normalized_generation ==
                      derived->normalized_generation &&
                  normalization.normalized_generation == header.generation &&
                  normalization.measured_pre_normalization_norm2 ==
                      derived->measured_pre_normalization_norm2 &&
                  normalization.scale == derived->scale &&
                  normalization.anchor_block_id == derived->anchor_block_id &&
                  normalization.normalization_fingerprint ==
                      derived->normalization_fingerprint,
              "checkpoint-v2 normalization record disagrees with norm "
              "evidence");
        }
      },
      header.normalization);

  if (first_tolerance_cap_miss == nullptr) {
    Require(std::holds_alternative<NoToleranceWarningAnchor>(
                header.warning_anchor),
            "checkpoint-v2 warning anchor has no tolerance-cap miss");
  } else {
    const auto *warning =
        std::get_if<ToleranceWarningAnchorRecord>(&header.warning_anchor);
    Require(warning != nullptr &&
                warning->rollback_layer_ordinal ==
                    first_tolerance_cap_miss->layer_ordinal &&
                warning->first_warning_layer_ordinal ==
                    first_tolerance_cap_miss->layer_ordinal + 1 &&
                warning->first_warning_evidence_fingerprint ==
                    first_tolerance_cap_miss->evidence_fingerprint,
            "checkpoint-v2 warning anchor disagrees with the first "
            "tolerance-cap miss");
  }
  Require(std::any_of(header.checksums.header_sha256.begin(),
                      header.checksums.header_sha256.end(),
                      [](std::uint8_t byte) { return byte != 0; }) &&
              std::any_of(header.checksums.payload_sha256.begin(),
                          header.checksums.payload_sha256.end(),
                          [](std::uint8_t byte) { return byte != 0; }),
          "checkpoint-v2 checksums are empty");
}

}  // namespace sam::distributed
