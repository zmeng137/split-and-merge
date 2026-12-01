#include "local/regrouping_transaction.h"

#include "local/block_mps_norm.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"
#include "local/regrouping_tensor_ops.h"
#include "local/split_factor_assembly.h"
#include "local/truncated_factorization.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sam::local {
namespace {

void RequireSource(const DenseBlockMps &source,
                   const RegroupingPlan &plan) {
  if (source.status() != StateStatus::kValid) {
    throw LocalInputError("truncated regrouping requires a valid source");
  }
  if (source.layout_identity().size() != plan.source_partition().size()) {
    throw LocalInputError("source MPS does not match regrouping partition");
  }
  for (std::size_t block = 0; block < plan.source_partition().size(); ++block) {
    if (source.block(block).physical_sites().size() !=
        plan.source_partition()[block]) {
      throw LocalInputError("source block size does not match regrouping plan");
    }
  }
}

void RequireMetadata(const RegroupingEventMetadata &metadata) {
  if (metadata.pattern < 'A' || metadata.pattern > 'D') {
    throw LocalInputError("regrouping pattern must be A, B, C, or D");
  }
}

void RequireTruncationConfig(const TruncationConfig &config) {
  if (config.dmax == 0 || !std::isfinite(config.trunc_tol) ||
      config.trunc_tol < 0.0 || config.trunc_tol >= 1.0) {
    throw LocalInputError("regrouping truncation config is invalid");
  }
}

std::size_t PartitionTotal(const std::vector<std::size_t> &partition) {
  std::size_t total = 0;
  for (const std::size_t part : partition) {
    total = CheckedAdd({total, part});
  }
  return total;
}

std::vector<std::size_t> FlattenSourceSites(const DenseBlockMps &source) {
  std::vector<std::size_t> sites;
  for (std::size_t block = 0; block < source.layout_identity().size(); ++block) {
    const auto &local = source.block(block).physical_sites();
    sites.insert(sites.end(), local.begin(), local.end());
  }
  return sites;
}

void RequireNormalizedBond(const SchmidtBond &bond) {
  long double norm2 = 0.0L;
  for (const double value : bond.values()) {
    if (!std::isfinite(value) || !(value > 0.0)) {
      throw NumericalFailure("regrouping produced invalid Schmidt support");
    }
    const long double term = static_cast<long double>(value);
    norm2 += term * term;
  }
  if (!std::isfinite(norm2) ||
      std::fabs(norm2 - 1.0L) > 1.0e-10L) {
    throw NumericalFailure("regrouping Schmidt bond is not normalized");
  }
}

void ValidateTarget(const DenseBlockMps &target,
                    const RegroupingPlan &plan,
                    const std::vector<std::size_t> &expected_sites) {
  if (target.status() != StateStatus::kValid ||
      target.layout_identity().size() != plan.target_partition().size()) {
    throw InternalFault("truncated regrouping target layout is invalid");
  }
  std::size_t site_offset = 0;
  for (std::size_t block = 0; block < plan.target_partition().size(); ++block) {
    const DenseBlockTensor &tensor = target.block(block);
    const std::size_t site_count = plan.target_partition()[block];
    if (site_offset > expected_sites.size() ||
        tensor.physical_sites().size() != site_count ||
        site_count > expected_sites.size() - site_offset) {
      throw InternalFault("truncated regrouping target partition is invalid");
    }
    for (std::size_t local = 0; local < site_count; ++local) {
      if (tensor.physical_sites()[local] != expected_sites[site_offset + local]) {
        throw InternalFault("truncated regrouping changed physical-site order");
      }
    }
    for (const Complex &value : tensor.data()) {
      if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
        throw NumericalFailure("truncated regrouping produced non-finite data");
      }
    }
    if (block + 1 < plan.target_partition().size()) {
      RequireNormalizedBond(target.bond(block));
    }
    site_offset = CheckedAdd({site_offset, site_count});
  }
  if (site_offset != expected_sites.size()) {
    throw InternalFault("truncated regrouping target dropped physical sites");
  }
  const NormResult norm =
      ComputeNorm2(target, NumericalPolicy{}, KernelExecutionPolicy{1});
  if (!std::isfinite(norm.norm2) || !(norm.norm2 > 0.0)) {
    throw NumericalFailure("truncated regrouping target norm is invalid");
  }
}

std::vector<std::size_t> CutSites(const DenseBlockTensor &block,
                                  const std::size_t cut) {
  if (cut == 0 || cut >= block.physical_sites().size()) {
    throw InternalFault("transaction split cut is invalid");
  }
  return {block.physical_sites()[cut - 1], block.physical_sites()[cut]};
}

void RecordDiagnosticsNoThrow(
    TruncationLedger *ledger, const std::size_t transaction_id,
    const std::vector<SvdErrorRecord> &completed,
    const std::optional<SvdErrorRecord> &failed) noexcept {
  if (ledger == nullptr) {
    return;
  }
  try {
    if (!completed.empty()) {
      ledger->RecordAbortedTransaction(transaction_id, completed);
    }
    if (failed.has_value()) {
      ledger->RecordFailedAttempt(*failed);
    }
  } catch (...) {
    // Preserve the primary numerical failure. Diagnostics are best effort and
    // never enter the committed scientific record set.
  }
}

std::string FailureMessage(const std::exception &error) {
  return error.what();
}

}  // namespace

RegroupingTransactionResult::RegroupingTransactionResult(
    DenseBlockMps state, const std::size_t transaction_id,
    std::vector<SvdErrorRecord> records,
    std::vector<TruncationWarning> warnings)
    : state_(std::move(state)),
      transaction_id_(transaction_id),
      records_(std::move(records)),
      warnings_(std::move(warnings)) {}

DenseBlockMps RegroupingTransactionResult::TakeState() {
  if (!state_.has_value()) {
    throw InternalFault("regrouping transaction state was already consumed");
  }
  DenseBlockMps result = std::move(*state_);
  state_.reset();
  return result;
}

const std::vector<SvdErrorRecord> &
RegroupingTransactionResult::records() const {
  return records_;
}

const std::vector<TruncationWarning> &
RegroupingTransactionResult::warnings() const {
  return warnings_;
}

RegroupingTransactionResult RegroupTruncated(
    const DenseBlockMps &source, const RegroupingPlan &plan,
    const ExactPlannerContext &planner_context,
    const TruncationConfig &truncation,
    const RegroupingEventMetadata &metadata,
    ExactFactorizationBackend &backend,
    const std::shared_ptr<MemoryLedger> &output_ledger,
    TruncationLedger *diagnostic_ledger) {
  if (output_ledger == nullptr) {
    throw LocalInputError("truncated regrouping requires an output ledger");
  }
  RequireSource(source, plan);
  RequireMetadata(metadata);
  RequireTruncationConfig(truncation);

  std::vector<SvdErrorRecord> records;
  std::vector<TruncationWarning> warnings;
  bool active_svd = false;
  SvdEventContext active_context{};
  ExactFactorizationMethod active_method =
      ExactFactorizationMethod::kDirectSvd;
  std::size_t active_rows = 0;
  std::size_t active_columns = 0;
  std::size_t actual_svd_count = 0;

  try {
    std::vector<DenseBlockTensor> fragments;
    std::vector<SchmidtBond> refinement_bonds;
    fragments.reserve(plan.refinement_partition().size());
    if (plan.refinement_partition().size() > 1) {
      refinement_bonds.reserve(plan.refinement_partition().size() - 1);
    }
    std::size_t operation_index = 0;

    for (const SourceSplit &source_split : plan.source_splits()) {
      const DenseBlockTensor &source_block =
          source.block(source_split.source_block_index);
      DenseBlockTensor current =
          CopyRegroupBlock(source_block, fragments.size(), output_ledger);
      for (std::size_t segment = 0;
           segment + 1 < source_split.refinement_segments.size(); ++segment) {
        const std::size_t cut = source_split.refinement_segments[segment];
        const SchmidtBond *left_schmidt = nullptr;
        std::optional<DenseBlockTensor> centered;
        if (!fragments.empty()) {
          if (refinement_bonds.empty()) {
            throw InternalFault(
                "split tensor has no matching left Schmidt bond");
          }
          left_schmidt = &refinement_bonds.back();
          centered.emplace(
              AbsorbLeftSchmidtForRegroup(current, *left_schmidt,
                                          output_ledger, truncation.fixed_rank));
        }
        const DenseBlockTensor &split_source =
            centered.has_value() ? *centered : current;
        const DenseMatrix matrix = BlockToSplitMatrix(split_source, cut);
        const std::size_t full_rank =
            std::min(matrix.rows(), matrix.columns());
        const FactorizationPlan factorization_plan = PlanExactFactorization(
            matrix.rows(), matrix.columns(), full_rank,
            planner_context.workspace_limit, planner_context.capabilities,
            planner_context.profile, backend);
        const std::vector<std::size_t> cut_sites = CutSites(current, cut);
        active_context = SvdEventContext{
            metadata.transaction_id,
            records.size(),
            metadata.cycle_index,
            metadata.layer_index,
            metadata.pattern,
            operation_index,
            {current.block_id()},
            {fragments.size(), fragments.size() + 1},
            cut_sites};
        active_method = factorization_plan.method();
        active_rows = matrix.rows();
        active_columns = matrix.columns();
        active_svd = true;

        MemoryReservation workspace = output_ledger->ReserveWorkspace(
            factorization_plan.Find(factorization_plan.method())
                .peak_workspace_bytes());
        TruncatedSvdResult truncated = ExecuteTruncatedFactorization(
            matrix, factorization_plan, truncation, backend);
        ++actual_svd_count;
        const double input_norm = FrobeniusNorm(matrix);
        records.push_back(MakeCompletedSvdRecord(
            active_context, truncated.method(), matrix.rows(),
            matrix.columns(), truncation, input_norm, truncated.decision(),
            truncated.raw_reconstruction_residual(),
            truncated.left_orthogonality_residual(),
            truncated.right_orthogonality_residual()));
        if (truncated.decision().hit_dmax() &&
            !truncated.decision().tolerance_satisfied()) {
          warnings.push_back(TruncationWarning{
              metadata.transaction_id,
              active_context.event_index,
              metadata.layer_index,
              current.block_id(),
              cut_sites,
              truncated.decision().relative_discarded_weight(),
              truncation.dmax,
              truncation.trunc_tol});
        }
        active_svd = false;

        SplitFactorAssembly split = AssembleSplitFactors(
            split_source, cut, fragments.size(), fragments.size() + 1,
            truncated.factors(), output_ledger);
        DenseBlockTensor left = split.TakeLeft();
        if (left_schmidt != nullptr) {
          RemoveLeftSchmidtForRegroup(&left, *left_schmidt, truncation.fixed_rank);
        }
        fragments.push_back(std::move(left));
        refinement_bonds.push_back(split.TakeBond());
        current = split.TakeRight();
        ++operation_index;
      }
      fragments.push_back(std::move(current));
      ++operation_index;
      if (source_split.source_block_index + 1 <
          plan.source_partition().size()) {
        refinement_bonds.push_back(CopyRegroupBond(
            source.bond(source_split.source_block_index), output_ledger));
      }
    }

    if (fragments.size() != plan.refinement_partition().size() ||
        (fragments.size() > 1 &&
         refinement_bonds.size() + 1 != fragments.size())) {
      throw InternalFault("truncated regrouping refinement is inconsistent");
    }

    std::vector<DenseBlockTensor> target_blocks;
    std::vector<SchmidtBond> target_bonds;
    target_blocks.reserve(plan.target_partition().size());
    if (plan.target_partition().size() > 1) {
      target_bonds.reserve(plan.target_partition().size() - 1);
    }
    for (std::size_t target = 0; target < plan.target_merges().size();
         ++target) {
      const TargetMerge &merge = plan.target_merges()[target];
      if (merge.refinement_count == 0 ||
          merge.refinement_begin >= fragments.size() ||
          merge.refinement_count >
              fragments.size() - merge.refinement_begin) {
        throw InternalFault("truncated target merge is outside refinement");
      }
      DenseBlockTensor current = CopyRegroupBlock(
          fragments[merge.refinement_begin], target, output_ledger);
      for (std::size_t offset = 1; offset < merge.refinement_count; ++offset) {
        const std::size_t right_index = merge.refinement_begin + offset;
        current = MergeBlocksExact(current,
                                   refinement_bonds[right_index - 1],
                                   fragments[right_index], target,
                                   output_ledger);
        ++operation_index;
      }
      target_blocks.push_back(std::move(current));
      if (target + 1 < plan.target_partition().size()) {
        const std::size_t boundary =
            merge.refinement_begin + merge.refinement_count - 1;
        target_bonds.push_back(
            CopyRegroupBond(refinement_bonds[boundary], output_ledger));
      }
    }

    DenseBlockMps target = DenseBlockMps::Create(
        PartitionTotal(plan.target_partition()),
        source.source_circuit_fingerprint(), std::move(target_blocks),
        std::move(target_bonds));
    ValidateTarget(target, plan, FlattenSourceSites(source));
    if (records.size() != actual_svd_count) {
      throw InternalFault("truncated regrouping SVD record count is invalid");
    }
    for (std::size_t index = 0; index < records.size(); ++index) {
      if (records[index].context().event_index != index) {
        throw InternalFault("truncated regrouping event indexes are invalid");
      }
    }
    return RegroupingTransactionResult(
        std::move(target), metadata.transaction_id, std::move(records),
        std::move(warnings));
  } catch (const std::exception &error) {
    std::optional<SvdErrorRecord> failed;
    if (active_svd) {
      try {
        failed = MakeFailedSvdRecord(
            active_context, active_method, active_rows, active_columns,
            truncation, FailureMessage(error));
      } catch (...) {
      }
    }
    RecordDiagnosticsNoThrow(diagnostic_ledger, metadata.transaction_id,
                             records, failed);
    throw;
  } catch (...) {
    RecordDiagnosticsNoThrow(diagnostic_ledger, metadata.transaction_id,
                             records, std::nullopt);
    throw;
  }
}

void CommitRegroupingTransaction(DenseBlockMps *state,
                                 TruncationLedger *ledger,
                                 RegroupingTransactionResult result) {
  if (state == nullptr || ledger == nullptr) {
    throw LocalInputError(
        "regrouping transaction commit requires state and ledger");
  }
  std::optional<PreparedLedgerCommit> prepared;
  if (!result.records_.empty()) {
    prepared.emplace(
        ledger->PrepareCommit(result.transaction_id_, result.records_));
  }
  DenseBlockMps next_state = result.TakeState();
  *state = std::move(next_state);
  if (prepared.has_value()) {
    std::move(*prepared).Commit();
  }
}

}  // namespace sam::local
