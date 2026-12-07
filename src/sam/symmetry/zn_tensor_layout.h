#ifndef SAM_SYMMETRY_ZN_TENSOR_LAYOUT_H_
#define SAM_SYMMETRY_ZN_TENSOR_LAYOUT_H_
#include "symmetry/zn_column_basis.h"
#include <cstddef>
#include <vector>

namespace sam::symmetry {

// Structural descriptions only: no virtual-bond-sized numeric array is
// allocated. All sizes, element offsets and byte counts use checked arithmetic.
class ZnChargeSpace {
 public:
  explicit ZnChargeSpace(std::vector<std::size_t> multiplicities);
  static ZnChargeSpace Physical(const ZnColumnBasis&);
  std::size_t order() const { return multiplicities_.size(); }
  std::size_t dimension() const { return offsets_.back(); }
  std::size_t multiplicity(std::size_t charge) const;
  std::size_t offset(std::size_t charge) const;
  std::size_t index(std::size_t charge, std::size_t local) const;
  const std::vector<std::size_t>& multiplicities() const { return multiplicities_; }
  bool operator==(const ZnChargeSpace&) const;
 private:
  std::vector<std::size_t> multiplicities_, offsets_;
};

struct ZnTensorBlock {
  std::size_t left_charge{}, physical_charge{}, right_charge{};
  std::size_t left_size{}, physical_size{}, right_size{};
  std::size_t offset{}, elements{};
};

// Charge rule qR=(qL+k) mod n. Nonempty blocks ordered by (qL,k).
// Inside a block: left + left_size*(physical + physical_size*right).
// This is column-major under the fusion (left,physical) | right.
class ZnTensorLayout {
 public:
  ZnTensorLayout(ZnChargeSpace left, ZnChargeSpace physical, ZnChargeSpace right);
  ZnTensorLayout(const ZnColumnBasis&, ZnChargeSpace left, ZnChargeSpace right);
  std::size_t order() const { return left_.order(); }
  const ZnChargeSpace& left() const { return left_; }
  const ZnChargeSpace& physical() const { return physical_; }
  const ZnChargeSpace& right() const { return right_; }
  const std::vector<ZnTensorBlock>& blocks() const { return blocks_; }
  std::size_t elements() const { return elements_; }
  std::size_t bytes(std::size_t element_bytes) const;
  // Returns null for a structurally empty block; invalid charges throw.
  const ZnTensorBlock* block(std::size_t left_charge, std::size_t physical_charge) const;
  std::size_t element_offset(std::size_t left_charge, std::size_t left_index,
                            std::size_t physical_charge, std::size_t physical_index,
                            std::size_t right_index) const;
 private:
  ZnChargeSpace left_, physical_, right_;
  std::vector<ZnTensorBlock> blocks_;
  std::size_t elements_{};
};

struct ZnRowFusion {
  std::size_t left_charge{}, physical_charge{};
  std::size_t left_size{}, physical_size{}, offset{}, size{};
};
struct ZnColumnFusion {
  std::size_t physical_charge{}, right_charge{};
  std::size_t physical_size{}, right_size{}, offset{}, size{};
};
struct ZnTwoColumnSector {
  std::size_t charge{}, rows{}, columns{}, offset{}, elements{};
  std::vector<ZnRowFusion> row_fusions;
  std::vector<ZnColumnFusion> column_fusions;
};
struct ZnTwoColumnLocation {
  std::size_t charge{}, row{}, column{}, offset{};
};
struct ZnTwoColumnCoordinates {
  std::size_t left_charge{}, left_index{};
  std::size_t first_charge{}, first_index{};
  std::size_t second_charge{}, second_index{};
  std::size_t right_charge{}, right_index{};
};

// A two-column state is represented as n independent matrices. At q_mid:
// row fuses (qL,left; k1,first), q_mid=qL+k1;
// column fuses (k2,second; qR,right), qR=q_mid+k2.
// Segment-local row=left+left_size*first;
// segment-local column=second+second_size*right.
// Matrices are column-major, charge-major in the logical packed storage.
// All sectors, including empty sectors, retain a stable charge index.
// q_mid labels the decomposition cut, not the conserved total physical charge
// of a two-column gate. A horizontal gate can transfer entries between these
// sector matrices while preserving k1+k2 and the external qL/qR.
class ZnTwoColumnLayout {
 public:
  ZnTwoColumnLayout(ZnChargeSpace left, ZnChargeSpace first_physical,
                    ZnChargeSpace second_physical, ZnChargeSpace right);
  static ZnTwoColumnLayout Adjacent(const ZnTensorLayout&, const ZnTensorLayout&);
  std::size_t order() const { return left_.order(); }
  const ZnChargeSpace& left() const { return left_; }
  const ZnChargeSpace& first_physical() const { return first_; }
  const ZnChargeSpace& second_physical() const { return second_; }
  const ZnChargeSpace& right() const { return right_; }
  const std::vector<ZnTwoColumnSector>& sectors() const { return sectors_; }
  const ZnTwoColumnSector& sector(std::size_t charge) const;
  std::size_t elements() const { return elements_; }
  std::size_t bytes(std::size_t element_bytes) const;
  ZnTwoColumnLocation locate(const ZnTwoColumnCoordinates&) const;
  ZnTwoColumnCoordinates expand(std::size_t charge, std::size_t row,
                                std::size_t column) const;
 private:
  ZnChargeSpace left_, first_, second_, right_;
  std::vector<ZnTwoColumnSector> sectors_;
  std::size_t elements_{};
};

// Logical column-major GEMM tiles for A(left,p1,mid)*B(mid,p2,right).
// Input blocks are contiguous. Output tiles may be submatrices of a larger
// charge sector and use destination_ld. Empty inner charges produce no tile;
// callers initialize those output sectors to zero. No numeric data is moved.
struct ZnMergeTile {
  std::size_t charge{}, rows{}, columns{}, inner{};
  std::size_t left_offset{}, right_offset{}, destination_offset{};
  std::size_t left_ld{}, right_ld{}, destination_ld{};
  std::size_t destination_row{}, destination_column{};
};
std::vector<ZnMergeTile> ZnMergeTiles(const ZnTensorLayout& left,
                                    const ZnTensorLayout& right,
                                    const ZnTwoColumnLayout& merged);

// Transfer descriptors from per-sector thin U and Vh factors to one-site
// tensor blocks. Source offsets are 2-D coordinates in the charge matrix;
// destination offsets are logical packed one-site offsets.
struct ZnFactorTransfer {
  std::size_t charge{}, source_row{}, source_column{};
  std::size_t rows{}, columns{}, source_ld{};
  std::size_t destination_offset{}, destination_ld{};
};
struct ZnSplitPlan {
  ZnTensorLayout left, right;
  std::vector<ZnFactorTransfer> left_transfers, right_transfers;
};
// kept multiplicities are GLOBAL ranks per sector, not a per-sector chi cap.
// Positive ranks must not exceed min(sector.rows,sector.columns).
ZnSplitPlan ZnSplitLayouts(const ZnTwoColumnLayout&, ZnChargeSpace kept);

// Total column Z and (total column Z)^2 in charge-major momentum basis.
// The diagonal weights include self terms; Z^2 here is not sum_r Z_r^2.
std::vector<double> ZnColumnTotalZWeights(const ZnColumnBasis&);
std::vector<double> ZnColumnTotalZSquaredWeights(const ZnColumnBasis&);
}  // namespace sam::symmetry
#endif