#include "harness.h"

#include <climits>
#include <cstring>
#include <numeric>

namespace center_bench {
namespace {
using native::NativeZnTensor;
using native::ScalapackComplex128;
using sam::symmetry::ZnChargeSpace;
using sam::symmetry::ZnTensorLayout;
using Value = std::complex<double>;

Size Global(Size local, Size tile, Size slot, Size slots) {
  return (local / tile * slots + slot) * tile + local % tile;
}

template <class Function>
void EachOwned(const Session& session, const NativeZnTensor& tensor, Size block, Function function) {
  const auto& matrix = tensor.blocks.at(block).matrix;
  const auto local = session.LocalLayout(matrix.shape, matrix.tile);
  Check(matrix.leading_dimension >= local.leading_dimension &&
        matrix.storage_elements >= matrix.leading_dimension * local.local_columns &&
        (!local.local_elements || matrix.data), "local matrix shard is too small");
  for (Size j = 0; j < local.local_columns; ++j) {
    const Size col = Global(j, matrix.tile, local.process_column, session.grid()[1]);
    for (Size i = 0; i < local.local_rows; ++i) {
      const Size row = Global(i, matrix.tile, local.process_row, session.grid()[0]);
      Check(row < matrix.shape[0] && col < matrix.shape[1], "block-cyclic coordinate outside test block");
      function(row, col, matrix.data[i + matrix.leading_dimension * j]);
    }
  }
}

NativeZnTensor Generate(const Session& session, const Sizes& left, const Sizes& physical,
                        const Sizes& right, Size tile, Size seed, bool first) {
  const ZnTensorLayout layout{ZnChargeSpace(left), ZnChargeSpace(physical), ZnChargeSpace(right)};
  Check(layout.elements() <= kMaximumTensorElements, "fixture exceeds per-tensor element cap");
  auto tensor = native::AllocateScalapackZnTensor(session, layout, tile);
  for (Size b = 0; b < layout.blocks().size(); ++b) {
    const auto& shape = layout.blocks()[b];
    const auto& matrix = tensor.blocks[b].matrix;
    if (matrix.storage_elements) std::fill_n(matrix.data, matrix.storage_elements, ScalapackComplex128{});
    EachOwned(session, tensor, b, [&](Size row, Size col, ScalapackComplex128& dst) {
      const auto z = Generated(seed, first, shape.left_charge, shape.physical_charge,
                               row % shape.left_size, row / shape.left_size, col);
      dst = {double(z.real()), double(z.imag())};
    });
  }
  return tensor;
}

// Independent block lookup and validation. Do not ask ZnTensorLayout to
// predict the output block list or offsets: that would share its failure mode.
struct DenseBlock {
  Size left = 0, physical = 0, right = 0;
  std::vector<Value> values;
};

class DenseTensor {
 public:
  DenseTensor(const Session& session, const NativeZnTensor& tensor,
              const Sizes& left, const Sizes& physical, const Sizes& right)
      : order_(left.size()), blocks_(order_ * order_) {
    Check(tensor.layout && tensor.layout->left().multiplicities() == left &&
          tensor.layout->physical().multiplicities() == physical &&
          tensor.layout->right().multiplicities() == right, "output bond or physical multiplicities differ");
    const auto& layout = tensor.layout->blocks();
    Check(tensor.blocks.size() == layout.size(), "output block payload count differs");
    Size total = 0;
    for (Size b = 0; b < layout.size(); ++b) {
      const auto& block = layout[b];
      Check(block.left_charge < order_ && block.physical_charge < order_, "output block charge out of range");
      const Size q = block.left_charge, p = block.physical_charge, r = (q + p) % order_;
      auto& out = blocks_[q * order_ + p];
      Check(out.values.empty(), "duplicate output block");
      const Size rows = left[q] * physical[p], count = rows * right[r];
      Check(count > 0 && count <= kMaximumTensorElements - total && count <= INT_MAX / 2,
            "output block empty or dense oracle bound exceeded");
      Check(block.right_charge == r && block.left_size == left[q] &&
            block.physical_size == physical[p] && block.right_size == right[r],
            "output block charge or dimensions differ");
      const auto& payload = tensor.blocks[b];
      Check(payload.matrix.shape == std::array<Size, 2>{rows, right[r]} &&
            payload.matrix.global_shape == payload.matrix.shape &&
            payload.matrix.origin == std::array<Size, 2>{0, 0} &&
            payload.layout.extents == Sizes{left[q], physical[p], right[r]} &&
            payload.layout.row_axes == Sizes{1, 0} && payload.layout.column_axes == Sizes{2},
            "output payload layout differs");
      total += count;
      std::vector<double> parts(2 * count);
      std::vector<int> owners(count);
      EachOwned(session, tensor, b, [&](Size row, Size col, const ScalapackComplex128& z) {
        const Size i = row + rows * col;
        parts[2 * i] = z.real;
        parts[2 * i + 1] = z.imag;
        ++owners[i];
      });
      const auto comm = session.borrowed_communicator();
      Mpi(MPI_Allreduce(MPI_IN_PLACE, parts.data(), int(parts.size()), MPI_DOUBLE, MPI_SUM, comm));
      Mpi(MPI_Allreduce(MPI_IN_PLACE, owners.data(), int(owners.size()), MPI_INT, MPI_SUM, comm));
      out.left = left[q];
      out.physical = physical[p];
      out.right = right[r];
      out.values.resize(count);
      for (Size i = 0; i < count; ++i) {
        Check(owners[i] == 1 && std::isfinite(parts[2 * i]) && std::isfinite(parts[2 * i + 1]),
              "output element does not have exactly one finite owner");
        out.values[i] = {parts[2 * i], parts[2 * i + 1]};
      }
    }
    for (Size q = 0; q < order_; ++q) {
      for (Size p = 0; p < order_; ++p) {
        const bool present = left[q] && physical[p] && right[(q + p) % order_];
        Check(present == !blocks_[q * order_ + p].values.empty(), "output block membership differs");
      }
    }
  }

  Wide At(Size q, Size p, Size i, Size j, Size k) const {
    const auto& block = blocks_.at(q * order_ + p);
    Check(i < block.left && j < block.physical && k < block.right, "oracle lookup outside dense block");
    const auto z = block.values[i + block.left * (j + block.physical * k)];
    return {z.real(), z.imag()};
  }

 private:
  Size order_;
  std::vector<DenseBlock> blocks_;
};

Sizes Indices(Size size, Size maximum) {
  Sizes result(std::min(size, maximum));
  if (result.size() == size) std::iota(result.begin(), result.end(), 0);
  else {
    for (Size i = 0; i < result.size(); ++i) result[i] = i * (size - 1) / (result.size() - 1);
  }
  return result;
}

double Relative(long double error, long double weight) {
  if (weight == 0.L) return error == 0.L ? 0. : std::numeric_limits<double>::infinity();
  return double(std::sqrt(error / weight));
}

void CheckIndependentStorage(const Pair& input, const Pair& result) {
  for (const auto* a : {&input.left, &input.right}) {
    for (const auto& source : a->blocks) {
      for (const auto* b : {&result.left, &result.right}) {
        for (const auto& target : b->blocks) {
          Check(!source.matrix.data || source.matrix.data != target.matrix.data,
                "returned output aliases original storage");
        }
      }
    }
  }
}
}  // namespace

Pair MakeInput(const Session& session, const Dimensions& spec, Size tile, Size seed) {
  return {Generate(session, spec.left, spec.first, spec.middle, tile, seed, true),
          Generate(session, spec.middle, spec.second, spec.right, tile, seed, false)};
}

InputBytes::InputBytes(const Pair& input) {
  for (const auto* tensor : {&input.left, &input.right}) {
    for (const auto& block : tensor->blocks) {
      const auto& matrix = block.matrix;
      blocks_.push_back({matrix.data, std::vector<unsigned char>(matrix.storage_elements * sizeof(*matrix.data))});
      auto& bytes = blocks_.back().bytes;
      if (!bytes.empty()) std::memcpy(bytes.data(), matrix.data, bytes.size());
    }
  }
}

void InputBytes::CheckUnchanged(const Pair& input) const {
  Size i = 0;
  for (const auto* tensor : {&input.left, &input.right}) {
    for (const auto& block : tensor->blocks) {
      const auto& previous = blocks_.at(i++);
      const auto& current = block.matrix;
      Check(current.data == previous.data &&
            current.storage_elements * sizeof(*current.data) == previous.bytes.size(),
            "original input storage changed");
      Check(previous.bytes.empty() ||
            std::memcmp(previous.bytes.data(), current.data, previous.bytes.size()) == 0,
            "original input bytes changed");
    }
  }
  Check(i == blocks_.size(), "original input block count changed");
}

Errors Verify(const Session& session, const Dimensions& spec, Size seed, const Pair& input,
              const Pair& result, const Sizes& expected_middle, bool move_right, bool full,
              std::vector<Wide>& coefficients) {
  CheckIndependentStorage(input, result);
  const DenseTensor left(session, result.left, spec.left, spec.first, expected_middle);
  const DenseTensor right(session, result.right, expected_middle, spec.second, spec.right);
  const auto actual = [&](bool first, Size q, Size p, Size i, Size j, Size k) {
    return (first ? left : right).At(q, p, i, j, k);
  };
  const auto expected = [&](bool first, Size q, Size p, Size i, Size j, Size k) {
    return Generated(seed, first, q, p, i, j, k);
  };
  long double total_error = 0.L, total_weight = 0.L;
  Errors report{};
  for (Size q = 0; q < spec.order(); ++q) {
    const auto rows = Coordinates(spec, q, true);
    const auto columns = Coordinates(spec, q, false);
    const Size unlimited = std::numeric_limits<Size>::max();
    long double error = 0.L, weight = 0.L, gram_error = 0.L;
    for (Size i : Indices(rows.size(), full ? unlimited : 11)) {
      for (Size j : Indices(columns.size(), full ? unlimited : 13)) {
        const auto ref = Coefficient(q, rows[i], columns[j], spec.middle[q], expected);
        const auto got = Coefficient(q, rows[i], columns[j], expected_middle[q], actual);
        coefficients.push_back(got);
        error += std::norm(got - ref);
        weight += std::norm(ref);
        ++report.checked_coefficients;
      }
    }
    const auto modes = Indices(expected_middle[q], full ? unlimited : 9);
    for (Size i : modes) {
      for (Size j : modes) {
        const auto gram = GramElement(q, move_right ? rows : columns, move_right, i, j, actual);
        gram_error += std::norm(gram - Wide(i == j ? 1 : 0));
        ++report.checked_gram_entries;
      }
    }
    if (!modes.empty()) {
      report.canonical_error = std::max(report.canonical_error, Relative(gram_error, modes.size()));
    }
    report.maximum_sector_relative_frobenius =
        std::max(report.maximum_sector_relative_frobenius, Relative(error, weight));
    total_error += error;
    total_weight += weight;
  }
  const bool kept = std::any_of(expected_middle.begin(), expected_middle.end(), [](Size value) { return value > 0; });
  Check((report.checked_gram_entries != 0) == kept, "oracle canonical coverage disagrees with the structural bond");
  if (kept) Check(report.checked_coefficients && total_weight > 0.L, "oracle covered no nonzero state");
  report.merged_relative_frobenius = Relative(total_error, total_weight);
  Check(report.merged_relative_frobenius <= kTolerance &&
        report.maximum_sector_relative_frobenius <= kTolerance, "merged state disagrees with long-double oracle");
  Check(report.canonical_error <= kTolerance, "canonical Gram error exceeds tolerance");
  return report;
}
}  // namespace center_bench
