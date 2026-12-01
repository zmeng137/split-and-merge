#include "local/exact_regrouping.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"
#include "local/split_factor_assembly.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sam::local {
namespace {

void RequireLedger(const std::shared_ptr<MemoryLedger> &ledger) {
  if (ledger == nullptr) {
    throw LocalInputError("exact regrouping requires an output memory ledger");
  }
}

std::size_t BlockBytes(std::size_t chi_left, std::size_t physical_dimension,
                       std::size_t chi_right) {
  return CheckedMultiply(
      {chi_left, physical_dimension, chi_right, sizeof(Complex)});
}

double ExactResidualLimit(std::size_t rows, std::size_t columns) {
  return 512.0 * std::numeric_limits<double>::epsilon() *
         static_cast<double>(std::max(rows, columns));
}

DenseBlockTensor CopyBlock(const DenseBlockTensor &block,
                           std::size_t block_id,
                           const std::shared_ptr<MemoryLedger> &ledger) {
  return DenseBlockTensor::FromData(
      BlockDescriptor{block_id, block.physical_sites(), block.chi_left(),
                      block.chi_right()},
      block.data(), ledger);
}

SchmidtBond CopyBond(const SchmidtBond &bond,
                     const std::shared_ptr<MemoryLedger> &ledger) {
  return SchmidtBond::Create(bond.values(), ledger);
}

std::size_t PartitionTotal(const std::vector<std::size_t> &partition) {
  std::size_t total = 0;
  for (const std::size_t part : partition) {
    total = CheckedAdd({total, part});
  }
  return total;
}

void ValidateSourceForPlan(const DenseBlockMps &source,
                           const RegroupingPlan &plan) {
  if (source.status() != StateStatus::kValid) {
    throw LocalInputError("exact regrouping requires a valid source state");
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

struct SplitMatrixShape {
  std::size_t left_dimension;
  std::size_t right_dimension;
  std::size_t rows;
  std::size_t columns;
};

SplitMatrixShape CheckedSplitMatrixShape(const DenseBlockTensor &block,
                                         std::size_t cut) {
  const std::size_t site_count = block.physical_sites().size();
  if (cut == 0 || cut >= site_count) {
    throw LocalInputError("exact block split cut must be internal");
  }
  const std::size_t left_dimension = CheckedPowerOfTwo(cut);
  const std::size_t right_dimension = CheckedPowerOfTwo(site_count - cut);
  return {left_dimension, right_dimension,
          CheckedMultiply({block.chi_left(), left_dimension}),
          CheckedMultiply({right_dimension, block.chi_right()})};
}

std::vector<std::size_t> TargetOwners(const RegroupingPlan &plan,
                                      std::size_t refinement_begin,
                                      std::size_t refinement_count) {
  const std::size_t refinement_end =
      CheckedAdd({refinement_begin, refinement_count});
  if (refinement_count == 0 ||
      refinement_end > plan.refinement_partition().size()) {
    throw InternalFault("trace refinement range is invalid");
  }
  std::vector<std::size_t> owners;
  for (std::size_t target = 0; target < plan.target_merges().size(); ++target) {
    const TargetMerge &merge = plan.target_merges()[target];
    const std::size_t target_end =
        CheckedAdd({merge.refinement_begin, merge.refinement_count});
    if (refinement_begin < target_end &&
        merge.refinement_begin < refinement_end) {
      owners.push_back(target);
    }
  }
  if (owners.empty()) {
    throw InternalFault("trace refinement range has no target owner");
  }
  return owners;
}

std::vector<std::size_t> FlattenSites(
    const std::vector<RegroupingTensorShape> &shapes) {
  std::size_t site_count = 0;
  for (const RegroupingTensorShape &shape : shapes) {
    site_count = CheckedAdd({site_count, shape.physical_sites.size()});
  }
  std::vector<std::size_t> sites;
  sites.reserve(site_count);
  for (const RegroupingTensorShape &shape : shapes) {
    sites.insert(sites.end(), shape.physical_sites.begin(),
                 shape.physical_sites.end());
  }
  return sites;
}

const std::vector<RegroupingTensorShape> &RequireTraceOutputs(
    const RegroupingTraceEntry &entry) {
  if (entry.outputs.empty()) {
    throw LocalInputError("regrouping trace entry has no output shape");
  }
  return entry.outputs;
}

RegroupingTraceEntry CopyTrace(std::size_t operation_index,
                               const DenseBlockTensor &block,
                               std::vector<std::size_t> target_block_ids,
                               std::optional<std::size_t> target_block_id) {
  const RegroupingTensorShape shape{
      block.physical_sites(), block.chi_left(), block.chi_right(),
      block.block_id(), std::move(target_block_ids)};
  return RegroupingTraceEntry{
      operation_index,
      ExactRegroupingOperation::kCopy,
      0,
      0,
      0,
      ExactFactorizationMethod::kDirectSvd,
      "copy",
      {},
      0.0,
      {shape},
      {shape},
      0,
      target_block_id};
}

}  // namespace

std::vector<std::size_t> RegroupingTraceEntry::InputSites() const {
  return FlattenSites(inputs);
}

std::vector<std::size_t> RegroupingTraceEntry::ResultSites() const {
  return FlattenSites(RequireTraceOutputs(*this));
}

std::size_t RegroupingTraceEntry::ResultChiLeft() const {
  return RequireTraceOutputs(*this).front().chi_left;
}

std::size_t RegroupingTraceEntry::ResultChiRight() const {
  return RequireTraceOutputs(*this).back().chi_right;
}

DenseMatrix BlockToSplitMatrix(const DenseBlockTensor &block,
                               std::size_t cut) {
  const SplitMatrixShape shape = CheckedSplitMatrixShape(block, cut);
  std::vector<Complex> values(
      CheckedMultiply({shape.rows, shape.columns}));
  for (std::size_t mu = 0; mu < block.chi_left(); ++mu) {
    for (std::size_t right_bits = 0; right_bits < shape.right_dimension;
         ++right_bits) {
      for (std::size_t left_bits = 0; left_bits < shape.left_dimension;
           ++left_bits) {
        const std::size_t full_bits =
            left_bits + shape.left_dimension * right_bits;
        const std::size_t row = mu * shape.left_dimension + left_bits;
        for (std::size_t nu = 0; nu < block.chi_right(); ++nu) {
          const std::size_t column = right_bits * block.chi_right() + nu;
          values[row * shape.columns + column] = block.At(mu, full_bits, nu);
        }
      }
    }
  }
  return DenseMatrix(shape.rows, shape.columns, std::move(values));
}

ExactSplitResult::ExactSplitResult(DenseBlockTensor left, SchmidtBond bond,
                                   DenseBlockTensor right,
                                   ExactFactorizationMethod method,
                                   double reconstruction_residual)
    : left_(std::move(left)),
      bond_(std::move(bond)),
      right_(std::move(right)),
      method_(method),
      reconstruction_residual_(reconstruction_residual) {}

const DenseBlockTensor &ExactSplitResult::left() const {
  if (!left_.has_value()) {
    throw InternalFault("exact split left factor was already consumed");
  }
  return *left_;
}

const SchmidtBond &ExactSplitResult::bond() const {
  if (!bond_.has_value()) {
    throw InternalFault("exact split bond was already consumed");
  }
  return *bond_;
}

const DenseBlockTensor &ExactSplitResult::right() const {
  if (!right_.has_value()) {
    throw InternalFault("exact split right factor was already consumed");
  }
  return *right_;
}

DenseBlockTensor ExactSplitResult::TakeLeft() {
  if (!left_.has_value()) {
    throw InternalFault("exact split left factor was already consumed");
  }
  DenseBlockTensor result = std::move(*left_);
  left_.reset();
  return result;
}

SchmidtBond ExactSplitResult::TakeBond() {
  if (!bond_.has_value()) {
    throw InternalFault("exact split bond was already consumed");
  }
  SchmidtBond result = std::move(*bond_);
  bond_.reset();
  return result;
}

DenseBlockTensor ExactSplitResult::TakeRight() {
  if (!right_.has_value()) {
    throw InternalFault("exact split right factor was already consumed");
  }
  DenseBlockTensor result = std::move(*right_);
  right_.reset();
  return result;
}

ExactFactorizationMethod ExactSplitResult::method() const { return method_; }

double ExactSplitResult::reconstruction_residual() const {
  return reconstruction_residual_;
}

ExactSplitResult SplitBlockExact(
    const DenseBlockTensor &block, std::size_t cut,
    std::size_t left_block_id, std::size_t right_block_id,
    const ExactPlannerContext &planner_context,
    ExactFactorizationBackend &backend,
    const std::shared_ptr<MemoryLedger> &output_ledger) {
  RequireLedger(output_ledger);
  const SplitMatrixShape shape = CheckedSplitMatrixShape(block, cut);
  const std::size_t rank = std::min(shape.rows, shape.columns);
  const FactorizationPlan plan = PlanExactFactorization(
      shape.rows, shape.columns, rank, planner_context.workspace_limit,
      planner_context.capabilities, planner_context.profile, backend);
  MemoryReservation workspace = output_ledger->ReserveWorkspace(
      plan.Find(plan.method()).peak_workspace_bytes());
  const DenseMatrix matrix = BlockToSplitMatrix(block, cut);
  const ExactSvdResult factorization =
      ExecuteExactFactorization(matrix, plan, backend);
  const double residual =
      RelativeResidual(matrix, Reconstruct(factorization));
  if (!std::isfinite(residual) ||
      residual > ExactResidualLimit(matrix.rows(), matrix.columns())) {
    throw NumericalFailure(
        "exact block split reconstruction residual exceeds tolerance");
  }

  SplitFactorAssembly assembled = AssembleSplitFactors(
      block, cut, left_block_id, right_block_id, factorization,
      output_ledger);
  return ExactSplitResult(assembled.TakeLeft(), assembled.TakeBond(),
                          assembled.TakeRight(), plan.method(), residual);
}

DenseBlockTensor MergeBlocksExact(
    const DenseBlockTensor &left, const SchmidtBond &bond,
    const DenseBlockTensor &right, std::size_t output_block_id,
    const std::shared_ptr<MemoryLedger> &output_ledger) {
  RequireLedger(output_ledger);
  if (left.chi_right() != bond.size() ||
      right.chi_left() != bond.size()) {
    throw LocalInputError(
        "exact merge bond dimension does not match adjacent blocks");
  }
  std::unordered_set<std::size_t> sites(left.physical_sites().begin(),
                                        left.physical_sites().end());
  for (const std::size_t site : right.physical_sites()) {
    if (!sites.insert(site).second) {
      throw LocalInputError("exact merge blocks contain overlapping sites");
    }
  }
  const std::size_t site_count = CheckedAdd(
      {left.physical_sites().size(), right.physical_sites().size()});
  const std::size_t output_dimension = CheckedPowerOfTwo(site_count);
  const std::size_t output_bytes =
      BlockBytes(left.chi_left(), output_dimension, right.chi_right());
  {
    MemoryReservation preflight =
        output_ledger->ReserveResident(output_bytes);
  }

  std::vector<Complex> output(CheckedMultiply(
      {left.chi_left(), output_dimension, right.chi_right()}));
  for (std::size_t mu = 0; mu < left.chi_left(); ++mu) {
    for (std::size_t right_bits = 0;
         right_bits < right.physical_dimension(); ++right_bits) {
      for (std::size_t left_bits = 0;
           left_bits < left.physical_dimension(); ++left_bits) {
        const std::size_t bits =
            left_bits + left.physical_dimension() * right_bits;
        for (std::size_t nu = 0; nu < right.chi_right(); ++nu) {
          Complex value{};
          for (std::size_t index = 0; index < bond.size(); ++index) {
            value += left.At(mu, left_bits, index) * bond.values()[index] *
                     right.At(index, right_bits, nu);
          }
          if (!std::isfinite(value.real()) ||
              !std::isfinite(value.imag())) {
            throw NumericalFailure("exact merge produced a non-finite value");
          }
          output[(mu * output_dimension + bits) * right.chi_right() + nu] =
              value;
        }
      }
    }
  }

  std::vector<std::size_t> output_sites = left.physical_sites();
  output_sites.insert(output_sites.end(), right.physical_sites().begin(),
                      right.physical_sites().end());
  return DenseBlockTensor::FromData(
      BlockDescriptor{output_block_id, std::move(output_sites),
                      left.chi_left(), right.chi_right()},
      std::move(output), output_ledger);
}

DenseBlockMps RegroupExact(
    const DenseBlockMps &source, const RegroupingPlan &plan,
    const ExactPlannerContext &planner_context,
    ExactFactorizationBackend &backend,
    const std::shared_ptr<MemoryLedger> &output_ledger,
    RegroupingTrace *trace) {
  RequireLedger(output_ledger);
  ValidateSourceForPlan(source, plan);

  RegroupingTrace local_trace;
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
        CopyBlock(source_block, fragments.size(), output_ledger);
    std::size_t consumed_sites = 0;
    for (std::size_t segment = 0;
         segment + 1 < source_split.refinement_segments.size(); ++segment) {
      const std::size_t refinement_begin = fragments.size();
      const std::size_t remaining_refinements =
          source_split.refinement_segments.size() - segment;
      const std::size_t cut = source_split.refinement_segments[segment];
      const SplitMatrixShape matrix_shape =
          CheckedSplitMatrixShape(current, cut);
      const std::vector<std::size_t> input_sites = current.physical_sites();
      ExactSplitResult split = SplitBlockExact(
          current, cut, fragments.size(), fragments.size() + 1,
          planner_context, backend, output_ledger);
      const std::vector<double> singular_values = split.bond().values();
      RegroupingTraceEntry entry{
          operation_index++, ExactRegroupingOperation::kSplit, cut,
          matrix_shape.rows, matrix_shape.columns, split.method(),
          planner_context.profile.version, singular_values,
          split.reconstruction_residual(),
          {{input_sites, current.chi_left(), current.chi_right(),
            current.block_id(),
            TargetOwners(plan, refinement_begin, remaining_refinements)}},
          {{split.left().physical_sites(), split.left().chi_left(),
            split.left().chi_right(), split.left().block_id(),
            TargetOwners(plan, refinement_begin, 1)},
           {split.right().physical_sites(), split.right().chi_left(),
            split.right().chi_right(), split.right().block_id(),
            TargetOwners(plan, CheckedAdd({refinement_begin, 1}),
                         remaining_refinements - 1)}},
          split.bond().size(), std::nullopt};
      local_trace.push_back(std::move(entry));
      fragments.push_back(split.TakeLeft());
      refinement_bonds.push_back(split.TakeBond());
      current = split.TakeRight();
      consumed_sites = CheckedAdd({consumed_sites, cut});
    }
    const std::size_t final_segment =
        source_split.refinement_segments.back();
    if (CheckedAdd({consumed_sites, final_segment}) !=
        source_block.physical_sites().size()) {
      throw InternalFault("regrouping refinement segments do not cover block");
    }
    if (source_split.refinement_segments.size() == 1) {
      local_trace.push_back(CopyTrace(
          operation_index++, current,
          TargetOwners(plan, fragments.size(), 1), std::nullopt));
    }
    fragments.push_back(std::move(current));
    if (source_split.source_block_index + 1 <
        plan.source_partition().size()) {
      refinement_bonds.push_back(
          CopyBond(source.bond(source_split.source_block_index),
                   output_ledger));
    }
  }
  if (fragments.size() != plan.refinement_partition().size() ||
      refinement_bonds.size() + 1 != fragments.size()) {
    throw InternalFault("regrouping refinement cardinality is inconsistent");
  }

  std::vector<DenseBlockTensor> target_blocks;
  std::vector<SchmidtBond> target_bonds;
  target_blocks.reserve(plan.target_partition().size());
  if (plan.target_partition().size() > 1) {
    target_bonds.reserve(plan.target_partition().size() - 1);
  }
  for (std::size_t target = 0; target < plan.target_merges().size(); ++target) {
    const TargetMerge &merge = plan.target_merges()[target];
    if (merge.refinement_count == 0 ||
        merge.refinement_begin >= fragments.size() ||
        merge.refinement_count > fragments.size() - merge.refinement_begin) {
      throw InternalFault("target merge is outside refinement range");
    }
    DenseBlockTensor current = CopyBlock(
        fragments[merge.refinement_begin], target, output_ledger);
    if (merge.refinement_count == 1) {
      local_trace.push_back(
          CopyTrace(operation_index++, current, {target}, target));
    }
    for (std::size_t offset = 1; offset < merge.refinement_count; ++offset) {
      const std::size_t right_index = merge.refinement_begin + offset;
      const DenseBlockTensor &right = fragments[right_index];
      const SchmidtBond &bond = refinement_bonds[right_index - 1];
      DenseBlockTensor merged = MergeBlocksExact(
          current, bond, right, target, output_ledger);
      RegroupingTraceEntry entry{
          operation_index++, ExactRegroupingOperation::kMerge, 0, 0, 0,
          ExactFactorizationMethod::kDirectSvd, "merge", {}, 0.0,
          {{current.physical_sites(), current.chi_left(), current.chi_right(),
            current.block_id(), {target}},
           {right.physical_sites(), right.chi_left(), right.chi_right(),
            right.block_id(), {target}}},
          {{merged.physical_sites(), merged.chi_left(), merged.chi_right(),
            merged.block_id(), {target}}},
          bond.size(), target};
      local_trace.push_back(std::move(entry));
      current = std::move(merged);
    }
    target_blocks.push_back(std::move(current));
    if (target + 1 < plan.target_partition().size()) {
      const std::size_t boundary =
          merge.refinement_begin + merge.refinement_count - 1;
      target_bonds.push_back(
          CopyBond(refinement_bonds[boundary], output_ledger));
    }
  }

  DenseBlockMps result = DenseBlockMps::Create(
      PartitionTotal(plan.target_partition()),
      source.source_circuit_fingerprint(), std::move(target_blocks),
      std::move(target_bonds));
  if (trace != nullptr) {
    *trace = std::move(local_trace);
  }
  return result;
}

}  // namespace sam::local
