#include "distributed/matrix_view_plan.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <string_view>
#include <utility>
#include <vector>

namespace sam::distributed {
namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void HashByte(unsigned char value, std::uint64_t *hash) noexcept {
  *hash ^= static_cast<std::uint64_t>(value);
  *hash *= kFnvPrime;
}

void HashWord(std::uint64_t value, std::uint64_t *hash) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    HashByte(static_cast<unsigned char>((value >> shift) & UINT64_C(0xff)),
             hash);
  }
}

void HashText(std::string_view value, std::uint64_t *hash) noexcept {
  HashWord(static_cast<std::uint64_t>(value.size()), hash);
  for (const unsigned char byte : value) HashByte(byte, hash);
}

void HashComponents(const std::vector<MatrixIndexComponent> &components,
                    std::uint64_t *hash) noexcept {
  HashWord(static_cast<std::uint64_t>(components.size()), hash);
  for (const auto &component : components) {
    HashWord(static_cast<std::uint64_t>(component.kind), hash);
    HashWord(static_cast<std::uint64_t>(component.physical_bit_begin), hash);
    HashWord(static_cast<std::uint64_t>(component.physical_bit_count), hash);
  }
}

std::uint64_t Nonzero(std::uint64_t value) noexcept {
  return value == 0 ? UINT64_C(1) : value;
}

std::uint64_t MatrixViewFingerprint(
    const PersistentTensorLayoutV1 &source,
    const MatrixViewPlanV1Input &input,
    const std::array<std::size_t, 2> matrix_shape) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashText("matrix-view-plan-v1", &hash);
  HashWord(input.source_layout_fingerprint, &hash);
  HashWord(input.source_generation, &hash);
  HashWord(input.source_identity_fingerprint, &hash);
  HashWord(static_cast<std::uint64_t>(source.identity().block_id()), &hash);
  HashWord(static_cast<std::uint64_t>(source.global_shape().scalar_type()),
           &hash);
  for (const auto extent : source.global_shape().extents()) {
    HashWord(static_cast<std::uint64_t>(extent), &hash);
  }
  HashText(source.process_group_id(), &hash);
  const auto &site_to_bit = source.identity().local_site_to_physical_bit();
  HashWord(static_cast<std::uint64_t>(site_to_bit.size()), &hash);
  for (const auto bit : site_to_bit) {
    HashWord(static_cast<std::uint64_t>(bit), &hash);
  }
  HashComponents(input.row_components, &hash);
  HashComponents(input.column_components, &hash);
  for (const auto extent : matrix_shape) HashWord(extent, &hash);
  for (const auto extent : input.process_grid) HashWord(extent, &hash);
  for (const auto extent : input.matrix_tile_shape) HashWord(extent, &hash);
  HashWord(static_cast<std::uint64_t>(input.rank_order.size()), &hash);
  for (const auto rank : input.rank_order) HashWord(rank, &hash);
  return Nonzero(hash);
}

std::uint64_t DirectionFingerprint(std::uint64_t plan_fingerprint,
                                   std::string_view direction) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashText("matrix-view-route-v1", &hash);
  HashWord(plan_fingerprint, &hash);
  HashText(direction, &hash);
  return Nonzero(hash);
}

std::size_t ComponentExtent(const MatrixIndexComponent &component,
                            const TensorShape &shape) {
  switch (component.kind) {
    case MatrixIndexComponentKind::kLeftBond:
      return shape.extents()[0];
    case MatrixIndexComponentKind::kRightBond:
      return shape.extents()[2];
    case MatrixIndexComponentKind::kPhysicalBitRange:
      return sam::local::CheckedPowerOfTwo(component.physical_bit_count);
  }
  throw sam::local::LocalInputError(
      "matrix coordinate uses an unknown component kind");
}

std::size_t ComponentValue(
    const MatrixIndexComponent &component,
    const std::array<std::size_t, 3> tensor_coordinate) {
  switch (component.kind) {
    case MatrixIndexComponentKind::kLeftBond:
      return tensor_coordinate[0];
    case MatrixIndexComponentKind::kRightBond:
      return tensor_coordinate[2];
    case MatrixIndexComponentKind::kPhysicalBitRange: {
      const auto extent =
          sam::local::CheckedPowerOfTwo(component.physical_bit_count);
      return (tensor_coordinate[1] >> component.physical_bit_begin) &
             (extent - 1);
    }
  }
  throw sam::local::LocalInputError(
      "matrix coordinate uses an unknown component kind");
}

std::size_t FlattenAxis(
    const std::vector<MatrixIndexComponent> &components,
    const TensorShape &shape,
    const std::array<std::size_t, 3> tensor_coordinate) {
  std::size_t result = 0;
  for (const auto &component : components) {
    result = sam::local::CheckedAdd(
        {sam::local::CheckedMultiply(
             {result, ComponentExtent(component, shape)}),
         ComponentValue(component, tensor_coordinate)});
  }
  return result;
}

void UnflattenAxis(const std::vector<MatrixIndexComponent> &components,
                   const TensorShape &shape, std::size_t coordinate,
                   std::array<std::size_t, 3> *tensor_coordinate) {
  for (std::size_t index = components.size(); index-- > 0;) {
    const auto &component = components[index];
    const auto extent = ComponentExtent(component, shape);
    const auto value = coordinate % extent;
    coordinate /= extent;
    switch (component.kind) {
      case MatrixIndexComponentKind::kLeftBond:
        (*tensor_coordinate)[0] = value;
        break;
      case MatrixIndexComponentKind::kRightBond:
        (*tensor_coordinate)[2] = value;
        break;
      case MatrixIndexComponentKind::kPhysicalBitRange:
        (*tensor_coordinate)[1] |= value << component.physical_bit_begin;
        break;
      default:
        throw sam::local::LocalInputError(
            "matrix coordinate uses an unknown component kind");
    }
  }
  if (coordinate != 0) {
    throw sam::local::InternalFault(
        "validated matrix coordinate did not unflatten completely");
  }
}

bool ContainsKind(const std::vector<MatrixIndexComponent> &components,
                  MatrixIndexComponentKind kind) {
  return std::any_of(components.begin(), components.end(),
                     [kind](const MatrixIndexComponent &component) {
                       return component.kind == kind;
                     });
}

bool MatchesSplit(const MatrixViewPlanV1 &plan, std::size_t cut) {
  const auto &site_to_bit = plan.local_site_to_physical_bit();
  const auto &shape = plan.source_tensor_shape();
  if (cut > site_to_bit.size() ||
      !ContainsKind(plan.row_components(),
                    MatrixIndexComponentKind::kLeftBond) ||
      !ContainsKind(plan.column_components(),
                    MatrixIndexComponentKind::kRightBond)) {
    return false;
  }
  const auto row_physical_extent = sam::local::CheckedPowerOfTwo(cut);
  const auto column_physical_extent =
      sam::local::CheckedPowerOfTwo(site_to_bit.size() - cut);
  if (plan.global_matrix_shape() !=
      std::array<std::size_t, 2>{
          sam::local::CheckedMultiply(
              {shape.extents()[0], row_physical_extent}),
          sam::local::CheckedMultiply(
              {column_physical_extent, shape.extents()[2]})}) {
    return false;
  }

  if (shape.extents()[0] > 1) {
    const std::array<std::size_t, 3> left_unit{1, 0, 0};
    if (FlattenAxis(plan.row_components(), shape, left_unit) !=
            row_physical_extent ||
        FlattenAxis(plan.column_components(), shape, left_unit) != 0) {
      return false;
    }
  }
  if (shape.extents()[2] > 1) {
    const std::array<std::size_t, 3> right_unit{0, 0, 1};
    if (FlattenAxis(plan.row_components(), shape, right_unit) != 0 ||
        FlattenAxis(plan.column_components(), shape, right_unit) != 1) {
      return false;
    }
  }

  for (std::size_t site = 0; site < site_to_bit.size(); ++site) {
    const std::array<std::size_t, 3> physical_unit{
        0, sam::local::CheckedPowerOfTwo(site_to_bit[site]), 0};
    const auto row =
        FlattenAxis(plan.row_components(), shape, physical_unit);
    const auto column =
        FlattenAxis(plan.column_components(), shape, physical_unit);
    if (site < cut) {
      if (row != sam::local::CheckedPowerOfTwo(site) || column != 0) {
        return false;
      }
    } else {
      const auto expected_column = sam::local::CheckedMultiply(
          {sam::local::CheckedPowerOfTwo(site - cut), shape.extents()[2]});
      if (row != 0 || column != expected_column) return false;
    }
  }
  return true;
}

std::size_t PhysicalBitCount(
    const std::vector<MatrixIndexComponent> &components) {
  std::size_t count = 0;
  for (const auto &component : components) {
    if (component.kind == MatrixIndexComponentKind::kPhysicalBitRange) {
      count = sam::local::CheckedAdd({count, component.physical_bit_count});
    }
  }
  return count;
}

bool MatchesArbitraryRegroupSplit(const MatrixViewPlanV1 &plan) {
  const auto row_bits = PhysicalBitCount(plan.row_components());
  const auto column_bits = PhysicalBitCount(plan.column_components());
  return row_bits != 0 && column_bits != 0 &&
         sam::local::CheckedAdd({row_bits, column_bits}) ==
             plan.local_site_to_physical_bit().size() &&
         ContainsKind(plan.row_components(),
                      MatrixIndexComponentKind::kLeftBond) &&
         !ContainsKind(plan.row_components(),
                       MatrixIndexComponentKind::kRightBond) &&
         ContainsKind(plan.column_components(),
                      MatrixIndexComponentKind::kRightBond) &&
         !ContainsKind(plan.column_components(),
                       MatrixIndexComponentKind::kLeftBond);
}

void ValidateSemanticSide(const MatrixViewPlanV1 &plan,
                          FactorizationSide side) {
  const auto site_count = plan.local_site_to_physical_bit().size();
  bool matches = false;
  switch (side) {
    case FactorizationSide::kLeftBoundaryQr:
      matches = MatchesSplit(plan, site_count - 1);
      break;
    case FactorizationSide::kRightBoundaryLq:
      matches = MatchesSplit(plan, 1);
      break;
    case FactorizationSide::kRegroupSplit:
      matches = MatchesArbitraryRegroupSplit(plan);
      break;
    default:
      throw sam::local::LocalInputError(
          "factorization layout has an unknown semantic side");
  }
  if (!matches) {
    throw sam::local::LocalInputError(
        "matrix view does not match the requested factorization side");
  }
}

}  // namespace

MatrixViewPlanV1::MatrixViewPlanV1(
    const std::uint64_t source_layout_fingerprint,
    const std::uint64_t source_generation,
    const std::uint64_t source_identity_fingerprint,
    const std::size_t source_block_id,
    const TensorShape &source_tensor_shape, std::string process_group_id,
    std::vector<std::size_t> local_site_to_physical_bit,
    std::vector<MatrixIndexComponent> row_components,
    std::vector<MatrixIndexComponent> column_components,
    const std::array<std::size_t, 2> global_matrix_shape,
    const std::array<std::size_t, 2> process_grid,
    const std::array<std::size_t, 2> matrix_tile_shape,
    std::vector<std::size_t> rank_order,
    const std::uint64_t forward_mapping_fingerprint,
    const std::uint64_t inverse_mapping_fingerprint,
    const std::uint64_t fingerprint)
    : version_("matrix-view-plan-v1"),
      source_layout_fingerprint_(source_layout_fingerprint),
      source_generation_(source_generation),
      source_identity_fingerprint_(source_identity_fingerprint),
      source_block_id_(source_block_id),
      source_tensor_shape_(source_tensor_shape),
      process_group_id_(std::move(process_group_id)),
      local_site_to_physical_bit_(std::move(local_site_to_physical_bit)),
      row_components_(std::move(row_components)),
      column_components_(std::move(column_components)),
      global_matrix_shape_(global_matrix_shape),
      process_grid_(process_grid),
      matrix_tile_shape_(matrix_tile_shape),
      rank_order_(std::move(rank_order)),
      forward_mapping_fingerprint_(forward_mapping_fingerprint),
      inverse_mapping_fingerprint_(inverse_mapping_fingerprint),
      fingerprint_(fingerprint) {}

MatrixViewPlanV1 BuildMatrixViewPlanV1(
    const PersistentTensorLayoutV1 &source, MatrixViewPlanV1Input input) {
  if (input.source_layout_fingerprint != source.fingerprint() ||
      input.source_generation != source.identity().generation() ||
      input.source_identity_fingerprint != source.identity().fingerprint()) {
    throw sam::local::LocalInputError(
        "matrix view source identity does not match its authenticated layout");
  }
  const auto bit_count =
      source.identity().local_site_to_physical_bit().size();
  const auto matrix_shape = detail::BuildMatrixConventionShape(
      source.global_shape(), bit_count, input.row_components,
      input.column_components);
  detail::ValidateFactorizationTopology(
      input.process_grid, input.matrix_tile_shape, input.rank_order);
  const auto fingerprint = MatrixViewFingerprint(source, input, matrix_shape);
  const auto forward = DirectionFingerprint(fingerprint, "tensor-to-matrix");
  const auto inverse = DirectionFingerprint(fingerprint, "matrix-to-tensor");
  return MatrixViewPlanV1(
      input.source_layout_fingerprint, input.source_generation,
      input.source_identity_fingerprint, source.identity().block_id(),
      source.global_shape(), source.process_group_id(),
      source.identity().local_site_to_physical_bit(),
      std::move(input.row_components), std::move(input.column_components),
      matrix_shape, input.process_grid, input.matrix_tile_shape,
      std::move(input.rank_order), forward, inverse, fingerprint);
}

MatrixViewPlanV1 BuildGateEndpointMatrixViewPlanV1(
    const PersistentTensorLayoutV1 &source,
    const FactorizationLayout &factorization,
    std::size_t target_local_position) {
  const auto &bits = source.identity().local_site_to_physical_bit();
  if (source.identity().block_id() != factorization.source_block_id() ||
      source.process_group_id() != factorization.process_group_id() ||
      source.global_shape().extents() !=
          factorization.source_tensor_shape().extents() ||
      source.global_shape().scalar_type() !=
          factorization.source_tensor_shape().scalar_type() ||
      target_local_position >= bits.size() ||
      source.rank_order().size() != factorization.rank_order().size() ||
      !std::is_permutation(source.rank_order().begin(), source.rank_order().end(),
                           factorization.rank_order().begin())) {
    throw sam::local::LocalInputError("gate endpoint view source mismatch");
  }
  const auto bit = bits[target_local_position];
  std::vector<MatrixIndexComponent> spectators;
  if (bit + 1 < bits.size()) {
    spectators.push_back({MatrixIndexComponentKind::kPhysicalBitRange,
                           bit + 1, bits.size() - bit - 1});
  }
  if (bit != 0) {
    spectators.push_back({MatrixIndexComponentKind::kPhysicalBitRange, 0, bit});
  }
  std::vector<MatrixIndexComponent> rows{{MatrixIndexComponentKind::kLeftBond, 0, 0}};
  std::vector<MatrixIndexComponent> columns;
  if (factorization.side() == FactorizationSide::kLeftBoundaryQr) {
    rows.insert(rows.end(), spectators.begin(), spectators.end());
    columns.push_back({MatrixIndexComponentKind::kPhysicalBitRange, bit, 1});
  } else if (factorization.side() == FactorizationSide::kRightBoundaryLq) {
    rows.push_back({MatrixIndexComponentKind::kPhysicalBitRange, bit, 1});
    columns = std::move(spectators);
  } else {
    throw sam::local::LocalInputError("gate endpoint requires left QR or right LQ");
  }
  columns.push_back({MatrixIndexComponentKind::kRightBond, 0, 0});
  const auto view = BuildMatrixViewPlanV1(source,
      {source.fingerprint(), source.identity().generation(),
       source.identity().fingerprint(), std::move(rows), std::move(columns),
       factorization.process_grid(), factorization.tile_shape(),
       factorization.rank_order()});
  if (view.global_matrix_shape() != factorization.global_matrix_shape()) {
    throw sam::local::LocalInputError("gate endpoint matrix shape mismatch");
  }
  return view;
}

MatrixViewPlanV1 BuildBoundaryMatrixViewPlanV1(
    const PersistentTensorLayoutV1 &source,
    const FactorizationLayout &factorization) {
  if (source.identity().block_id() != factorization.source_block_id() ||
      source.process_group_id() != factorization.process_group_id() ||
      source.global_shape().scalar_type() !=
          factorization.source_tensor_shape().scalar_type() ||
      source.global_shape().extents() !=
          factorization.source_tensor_shape().extents() ||
      source.rank_order() != factorization.rank_order()) {
    throw sam::local::LocalInputError(
        "boundary matrix view source does not match factorization layout");
  }

  const auto bit_count =
      source.identity().local_site_to_physical_bit().size();
  std::vector<MatrixIndexComponent> rows;
  std::vector<MatrixIndexComponent> columns;
  switch (factorization.side()) {
    case FactorizationSide::kLeftBoundaryQr:
      rows = {{MatrixIndexComponentKind::kLeftBond, 0, 0}};
      if (bit_count > 1) {
        rows.push_back({MatrixIndexComponentKind::kPhysicalBitRange, 0,
                        bit_count - 1});
      }
      columns = {{MatrixIndexComponentKind::kPhysicalBitRange,
                  bit_count - 1, 1},
                 {MatrixIndexComponentKind::kRightBond, 0, 0}};
      break;
    case FactorizationSide::kRightBoundaryLq:
      rows = {{MatrixIndexComponentKind::kLeftBond, 0, 0},
              {MatrixIndexComponentKind::kPhysicalBitRange, 0, 1}};
      if (bit_count > 1) {
        columns.push_back({MatrixIndexComponentKind::kPhysicalBitRange, 1,
                           bit_count - 1});
      }
      columns.push_back({MatrixIndexComponentKind::kRightBond, 0, 0});
      break;
    default:
      throw sam::local::LocalInputError(
          "boundary matrix view requires left QR or right LQ");
  }

  const auto view = BuildMatrixViewPlanV1(
      source,
      {source.fingerprint(), source.identity().generation(),
       source.identity().fingerprint(), std::move(rows), std::move(columns),
       factorization.process_grid(), factorization.tile_shape(),
       factorization.rank_order()});
  if (view.source_block_id() != factorization.source_block_id() ||
      view.process_group_id() != factorization.process_group_id() ||
      view.source_tensor_shape().scalar_type() !=
          factorization.source_tensor_shape().scalar_type() ||
      view.source_tensor_shape().extents() !=
          factorization.source_tensor_shape().extents() ||
      view.global_matrix_shape() != factorization.global_matrix_shape() ||
      view.process_grid() != factorization.process_grid() ||
      view.matrix_tile_shape() != factorization.tile_shape() ||
      view.rank_order() != factorization.rank_order()) {
    throw sam::local::LocalInputError(
        "canonical boundary view does not match factorization layout");
  }
  return view;
}

std::array<std::size_t, 2> TensorCoordinateToMatrixCoordinate(
    const MatrixViewPlanV1 &plan,
    const std::array<std::size_t, 3> tensor_coordinate) {
  const auto &shape = plan.source_tensor_shape().extents();
  if (tensor_coordinate[0] >= shape[0] ||
      tensor_coordinate[1] >= shape[1] ||
      tensor_coordinate[2] >= shape[2]) {
    throw sam::local::LocalInputError(
        "tensor coordinate lies outside the matrix-view source");
  }
  return {FlattenAxis(plan.row_components(), plan.source_tensor_shape(),
                      tensor_coordinate),
          FlattenAxis(plan.column_components(), plan.source_tensor_shape(),
                      tensor_coordinate)};
}

PreparedMatrixCoordinateMapperV1::PreparedMatrixCoordinateMapperV1(
    const MatrixViewPlanV1 &plan)
    : source_extents_{plan.source_tensor_shape().extents()[0],
                      plan.source_tensor_shape().extents()[1],
                      plan.source_tensor_shape().extents()[2]} {
  const auto prepare_axis = [&](const std::vector<MatrixIndexComponent> &components,
                                auto *terms, std::size_t *term_count) {
    if (components.size() > terms->size()) {
      throw sam::local::ResourceLimit("matrix view has too many prepared terms");
    }
    std::size_t stride = 1;
    for (std::size_t index = components.size(); index-- > 0;) {
      const auto &component = components[index];
      const auto extent = ComponentExtent(component, plan.source_tensor_shape());
      (*terms)[index] =
          {component.kind, component.physical_bit_begin,
           component.kind == MatrixIndexComponentKind::kPhysicalBitRange
               ? extent - 1
               : 0,
           stride};
      stride = sam::local::CheckedMultiply({stride, extent});
    }
    *term_count = components.size();
  };
  prepare_axis(plan.row_components(), &row_terms_, &row_term_count_);
  prepare_axis(plan.column_components(), &column_terms_, &column_term_count_);
}

std::array<std::size_t, 2> PreparedMatrixCoordinateMapperV1::Map(
    const std::array<std::size_t, 3> tensor_coordinate) const {
  if (tensor_coordinate[0] >= source_extents_[0] ||
      tensor_coordinate[1] >= source_extents_[1] ||
      tensor_coordinate[2] >= source_extents_[2]) {
    throw sam::local::LocalInputError(
        "tensor coordinate lies outside the matrix-view source");
  }
  const auto flatten = [&](const auto &terms, const std::size_t count) {
    std::size_t result = 0;
    for (std::size_t index = 0; index < count; ++index) {
      const auto &term = terms[index];
      std::size_t value = 0;
      switch (term.kind) {
        case MatrixIndexComponentKind::kLeftBond:
          value = tensor_coordinate[0];
          break;
        case MatrixIndexComponentKind::kRightBond:
          value = tensor_coordinate[2];
          break;
        case MatrixIndexComponentKind::kPhysicalBitRange:
          value = (tensor_coordinate[1] >> term.physical_bit_begin) &
                  term.physical_mask;
          break;
      }
      result = sam::local::CheckedAdd(
          {result, sam::local::CheckedMultiply({value, term.stride})});
    }
    return result;
  };
  return {flatten(row_terms_, row_term_count_),
          flatten(column_terms_, column_term_count_)};
}

std::array<std::size_t, 3> MatrixCoordinateToTensorCoordinate(
    const MatrixViewPlanV1 &plan,
    const std::array<std::size_t, 2> matrix_coordinate) {
  const auto matrix_shape = plan.global_matrix_shape();
  if (matrix_coordinate[0] >= matrix_shape[0] ||
      matrix_coordinate[1] >= matrix_shape[1]) {
    throw sam::local::LocalInputError(
        "matrix coordinate lies outside the authenticated view");
  }
  std::array<std::size_t, 3> tensor_coordinate{0, 0, 0};
  UnflattenAxis(plan.row_components(), plan.source_tensor_shape(),
                matrix_coordinate[0], &tensor_coordinate);
  UnflattenAxis(plan.column_components(), plan.source_tensor_shape(),
                matrix_coordinate[1], &tensor_coordinate);
  return tensor_coordinate;
}

FactorizationLayout BuildFactorizationLayout(
    const MatrixViewPlanV1 &plan, const std::size_t source_block_id,
    const FactorizationSide side) {
  if (source_block_id != plan.source_block_id()) {
    throw sam::local::LocalInputError(
        "factorization block does not match the matrix-view source");
  }
  ValidateSemanticSide(plan, side);
  return detail::FinalizeFactorizationLayout(
      "matrix-view-factorization-v1", plan.process_group_id(),
      source_block_id, plan.source_tensor_shape(), side,
      plan.global_matrix_shape(), plan.process_grid(),
      plan.matrix_tile_shape(), plan.rank_order(), plan.fingerprint(), false);
}

}  // namespace sam::distributed
