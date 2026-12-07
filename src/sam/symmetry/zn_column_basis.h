#ifndef SAM_SYMMETRY_ZN_COLUMN_BASIS_H_
#define SAM_SYMMETRY_ZN_COLUMN_BASIS_H_
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sam::symmetry {
using ZnComplex = std::complex<double>;
using ZnVector = std::vector<ZnComplex>;

// Row r is bit r (SAM low-bit-first). T sends row r to (r+1) mod rows.
// |orbit,k> = period^(-1/2) sum_t exp(-2*pi*i*k*t/rows)|T^t rep>,
// so T has eigenvalue exp(+2*pi*i*k/rows). Allowed k obey
// k*period = 0 mod rows. Ordering: charge, then ascending representative.
// This changes basis only; it is not a truncation or projection.
class ZnColumnBasis {
 public:
  static constexpr std::size_t kMaxRows = 12;
  struct Orbit { std::uint64_t representative{}; std::vector<std::uint64_t> words; };
  struct Entry { std::size_t orbit{}, charge{}, multiplicity{}; };
  struct ReflectionImage { std::size_t index{}; ZnComplex coefficient{}; };
  explicit ZnColumnBasis(std::size_t rows);
  std::size_t rows() const { return rows_; }
  std::size_t dimension() const { return dimension_; }
  const std::vector<Orbit>& orbits() const { return orbits_; }
  const std::vector<Entry>& entries() const { return entries_; }
  std::size_t charge_size(std::size_t charge) const;
  std::size_t charge_offset(std::size_t charge) const;
  std::uint64_t translate(std::uint64_t word) const;
  std::uint64_t reflect(std::uint64_t word) const;
  ZnComplex amplitude(std::size_t index, std::uint64_t word) const;
  ReflectionImage reflection_image(std::size_t index) const;
  ZnVector to_computational(const ZnVector&) const;
  ZnVector to_momentum(const ZnVector&) const;
  // Exact uniform product state, analytically in charge zero.
  ZnVector uniform_ry(double theta) const;
 private:
  friend class ZnHorizontalOrbitGate;
  std::size_t rows_{}, dimension_{};
  std::vector<Orbit> orbits_;
  std::vector<Entry> entries_;
  std::vector<std::size_t> offsets_, word_orbit_, word_position_;
  std::vector<std::vector<std::size_t>> orbit_charge_index_;
};

// Small physical-block matrix, row-major.
struct ZnDenseMatrix {
  std::size_t rows{}, columns{};
  ZnVector values;
  ZnComplex& operator()(std::size_t row, std::size_t column);
  const ZnComplex& operator()(std::size_t row, std::size_t column) const;
};

// Whole-column RX(angle)=exp(-i angle X/2) on every row. No projection
// occurs between individual spin gates, which do not preserve charge.
ZnVector ApplyZnColumnRX(const ZnColumnBasis&, double angle, const ZnVector&);
ZnVector ApplyZnColumnRXBlock(const ZnColumnBasis&, std::size_t charge,
                             double angle, const ZnVector&);
ZnDenseMatrix ZnColumnRXMatrix(const ZnColumnBasis&, std::size_t charge, double angle);
// Complete vertical circle exp(-i coupling_dt sum_r Z_r Z_(r+1)).
ZnVector ApplyZnColumnZZ(const ZnColumnBasis&, double coupling_dt, const ZnVector&);
ZnVector ApplyZnColumnZZBlock(const ZnColumnBasis&, std::size_t charge,
                             double coupling_dt, const ZnVector&);
ZnDenseMatrix ZnColumnZZMatrix(const ZnColumnBasis&, std::size_t charge, double coupling_dt);

// Pair ordering: left + dimension*right, in both bases. Horizontal gates
// conserve (k_left+k_right) mod rows, not individual column charges.
std::vector<std::size_t> ZnPairChargeIndices(const ZnColumnBasis&, std::size_t total_charge);

// Two bounded physical scratch vectors, independent of virtual bonds.
// max_pair_elements bounds EACH vector, in addition to input/output storage.
// The default allows at most ten rows. No MPI/BLAS or bond-sized allocation.
struct ZnPairWorkspace {
  static constexpr std::size_t kDefaultMaxPairElements = std::size_t{1} << 20;
  explicit ZnPairWorkspace(const ZnColumnBasis&,
      std::size_t max_pair_elements = kDefaultMaxPairElements);
  std::size_t dimension{};
  ZnVector first, second;
};
// Prepare the orbit Fourier coefficients and XOR phases once for multiple
// virtual-bond frames at this angle. The caller owns the basis and the
// exclusive workspace for the lifetime of this kernel. All tables fit inside
// workspace.second; the first vector carries the intermediate amplitudes.
class ZnHorizontalZZKernel {
 public:
  ZnHorizontalZZKernel(const ZnColumnBasis&, double coupling_dt, ZnPairWorkspace&);
  void Apply(ZnVector& momentum_pair) const;
 private:
  const ZnColumnBasis& basis_;
  ZnPairWorkspace& workspace_;
};
// Complete horizontal ZZ in a fixed total physical charge, in native packed
// frame order: right charge, right multiplicity, left multiplicity (fastest).
// Distinct orbit pairs never mix. Each pair contributes a circulant block of
// gcd(left period,right period) compatible momentum pairs. No bond data or MPI.
class ZnHorizontalOrbitGate {
 public:
  static constexpr std::size_t kMaxRows=7;
  ZnHorizontalOrbitGate(const ZnColumnBasis&, double coupling_dt);
  // Bounds all owned tables; the caller additionally supplies one packed frame.
  static std::size_t TableBytesBound(const ZnColumnBasis&);
  std::size_t frame_size(std::size_t total_charge) const;
  // True only after checking every computational pair's phase, including all
  // simultaneous translations, against its relative-orbit representative.
  bool invariant_phases() const {return invariant_phases_;}
  void Apply(std::size_t total_charge, ZnComplex* frame, std::size_t size) const;
 private:
  struct Block {
    std::array<std::uint16_t,kMaxRows> packed{};
    std::uint16_t coefficients{};
    std::uint8_t size{};
  };
  std::vector<Block> blocks_;
  ZnVector coefficients_;
  std::array<std::size_t,kMaxRows+1> starts_{};
  std::array<std::size_t,kMaxRows> sizes_{};
  std::size_t rows_{};
  bool invariant_phases_=true;
};
// Entire horizontal group exp(-i coupling_dt sum_r Z_left,r Z_right,r).
// The full physical pair is transformed with bounded scratch. Intermediate
// individual gates are never projected into charge sectors.
void ApplyZnHorizontalZZ(const ZnColumnBasis&, double coupling_dt,
                         ZnVector& momentum_pair, ZnPairWorkspace&);
ZnVector ApplyZnHorizontalZZBlock(const ZnColumnBasis&, std::size_t total_charge,
                                 double coupling_dt, const ZnVector&, ZnPairWorkspace&);
}  // namespace sam::symmetry
#endif
