#include "symmetry/zn_swap_plan.h"
#include "symmetry/zn_column_basis.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>

namespace sam::symmetry {
namespace {
using Size = std::size_t;
using Key = std::pair<Size, Size>;
using Kind = distributed::SwapOperationKind;

[[noreturn]] void Fail(Size operation, const std::string& reason) {
  throw std::invalid_argument("zn swap plan: operation " + std::to_string(operation) + ": " + reason);
}

bool Singletons(const distributed::SwapLayout& layout) {
  return std::all_of(layout.columns.begin(), layout.columns.end(),
                     [](const auto& columns) { return columns.size() == 1; });
}

Size Owner(const distributed::SwapLayout& layout, Size column, Size operation) {
  for (Size i = 0; i < layout.columns.size(); ++i)
    if (std::find(layout.columns[i].begin(), layout.columns[i].end(), column) != layout.columns[i].end()) return i;
  Fail(operation, "missing logical column " + std::to_string(column));
}

struct PendingOrbit {
  std::vector<double> angles;
  std::vector<Size> counts;
  std::vector<Size> sources;
  Size edges{};
  explicit PendingOrbit(Size rows) : angles(rows, 0.0), counts(rows, 0) {}
  bool Complete() const {
    // Exact equality is intentional. An almost invariant gate is not admitted
    // by weakening the symmetry correctness threshold.
    return counts.front() != 0 && std::all_of(counts.begin(), counts.end(), [](Size x) { return x != 0; }) &&
           std::all_of(angles.begin(), angles.end(), [&](double x) { return x == angles.front(); });
  }
};

std::pair<Key, Size> OrbitEdge(distributed::SwapEdge edge, Size rows, Size columns, Size operation) {
  const auto a = edge.first, b = edge.second;
  if (a >= rows * columns || b >= rows * columns || a == b) Fail(operation, "invalid ZZ sites");
  const auto ca = a / rows + 1, cb = b / rows + 1, ra = a % rows, rb = b % rows;
  if (ca == cb) {
    if ((ra + 1) % rows == rb) return {{ca, ca}, ra};
    if ((rb + 1) % rows == ra) return {{ca, ca}, rb};
    Fail(operation, "vertical ZZ edge is not nearest neighbor");
  }
  if (ra != rb || !((ca % columns + 1 == cb) || (cb % columns + 1 == ca)))
    Fail(operation, "horizontal ZZ edge is not a same-row torus nearest neighbor");
  return {{std::min(ca, cb), std::max(ca, cb)}, ra};
}
}  // namespace

ZnSwapExecutionPlan BuildZnSwapExecutionPlan(const distributed::SwapProgram& program) {
  // This rebuilds only to authenticate the supplied plan. Execution always
  // consumes the original operations, with their original order and identity.
  distributed::ValidateSwapProgram(program);
  const auto rows = program.spec.grid.rows, columns = program.spec.grid.columns;
  if (rows < 3 || rows > 10 || columns < 3)
    Fail(0, "unsupported physical grid");
  if (program.spec.initial.kind != "uniform_ry") Fail(0, "runtime requires uniform_ry initial state");
  const bool grouped = ZnSwapUsesGroupedColumns(program.spec);
  for(const auto& partition:program.spec.partitions)
    for(const auto& block:partition.columns)
      if(block.size()>2)Fail(0,"stable P/Q block exceeds two-column limit");
  ZnSwapExecutionPlan result;
  result.program_fingerprint = program.fingerprint;
  result.closed_zz.resize(program.operations.size());
  std::map<Key, PendingOrbit> pending;
  for (Size oi = 0; oi < program.operations.size(); ++oi) {
    const auto& op = program.operations[oi];
    const auto i = op.index;
    for (const auto& block : op.after.columns) {
      result.max_live_block_columns = std::max(result.max_live_block_columns, block.size());
      if (block.empty() || block.size() > (grouped ? 3U : 2U)) Fail(oi, "unsupported live block width");
    }
    const bool barrier = op.kind == Kind::kInitialize || op.kind == Kind::kMoveCenter ||
                         op.kind == Kind::kSplit || op.kind == Kind::kRX || op.kind == Kind::kMeasurement;
    if (barrier && !pending.empty()) {
      const auto& first = *pending.begin();
      Fail(oi, "incomplete ZZ orbit (columns " + std::to_string(first.first.first) + "," +
           std::to_string(first.first.second) + ") at factor/RX/measurement boundary; first contribution operation " +
           std::to_string(first.second.sources.front()));
    }
    switch (op.kind) {
      case Kind::kInitialize:
      case Kind::kRX:
      case Kind::kMeasurement:
        if (!grouped && !Singletons(op.after)) Fail(oi, "singleton route initialize/RX/measurement requires singleton blocks");
        for (const auto& block : op.after.columns)
          if (block.size()>2) Fail(oi, "initialize/RX/measurement exceeds two-column limit");
        break;
      case Kind::kMoveCenter:
        if (!grouped && (op.before.columns.at(i).size() != 1 || op.before.columns.at(op.target_center).size() != 1))
          Fail(oi, "center QR/LQ requires singleton source and target");
        break;
      case Kind::kMerge:
        if (!grouped && (op.before.columns.at(i).size() != 1 || op.before.columns.at(i + 1).size() != 1))
          Fail(oi, "merge requires 1+1 physical columns");
        break;
      case Kind::kPermute: {
        const auto& before = op.before.columns.at(i);
        if (!std::is_permutation(before.begin(),before.end(),op.columns.begin(),op.columns.end()) ||
            (!grouped && (before.size() != 2 || op.columns != distributed::SwapColumns{before[1], before[0]})))
          Fail(oi, "permute has unsupported width or column order");
        break;
      }
      case Kind::kSplit: {
        auto order=op.left_columns;
        order.insert(order.end(),op.right_columns.begin(),op.right_columns.end());
        if (op.left_columns.empty() || op.right_columns.empty() || order!=op.before.columns.at(i) ||
            (!grouped && (op.left_columns.size()!=1 || op.right_columns.size()!=1)))
          Fail(oi, "unsupported split width or physical column order");
        break;
      }
      case Kind::kZZ: {
        ++result.original_zz_operation_count;
        for (const auto& edge : op.edges) {
          const auto decoded = OrbitEdge(edge, rows, columns, oi);
          const auto& key = decoded.first;
          auto inserted = pending.try_emplace(key, rows);
          auto& orbit = inserted.first->second;
          orbit.angles[decoded.second] += op.angle;
          if (!std::isfinite(orbit.angles[decoded.second])) Fail(oi, "ZZ angle accumulation overflow");
          ++orbit.counts[decoded.second];
          ++orbit.edges;
          if (orbit.sources.empty() || orbit.sources.back() != oi) orbit.sources.push_back(oi);
          ++result.original_zz_edge_count;
        }
        // Distinct completed groups may share this original operation. Their
        // gates commute; deterministic column order makes the adapter auditable.
        for (auto it = pending.begin(); it != pending.end();) {
          if (!it->second.Complete()) { ++it; continue; }
          const auto& key = it->first;
          const auto first_owner = Owner(op.after, key.first, oi);
          if (first_owner != Owner(op.after, key.second, oi))
            Fail(oi, "completed ZZ group does not fit one live physical block");
          result.closed_zz[oi].push_back({key.first, key.second, it->second.angles.front(),
                                         it->second.sources, it->second.edges});
          ++result.closed_zz_group_count;
          if (key.first == key.second) ++result.vertical_group_count;
          else ++result.horizontal_group_count;
          it = pending.erase(it);
        }
        break;
      }
      default:
        Fail(oi, "unsupported operation");
    }
  }
  if (!pending.empty()) Fail(program.operations.size(), "incomplete ZZ orbit at program end");
  if (result.original_zz_operation_count != program.zz_batch_count)
    Fail(program.operations.size(), "ZZ operation accounting mismatch");
  Size emitted_edges = 0;
  for (const auto& groups : result.closed_zz)
    for (const auto& group : groups) emitted_edges += group.source_edge_count;
  if (emitted_edges != result.original_zz_edge_count)
    Fail(program.operations.size(), "ZZ edge accounting mismatch");
  return result;
}
}  // namespace sam::symmetry
