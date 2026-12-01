#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace center_bench {
using Size = std::size_t;
using Sizes = std::vector<Size>;
using Wide = std::complex<long double>;

inline void Check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct Dimensions {
  Sizes left, first, middle, second, right;
  Size order() const { return middle.size(); }
};

// A fused coordinate is used only inside this oracle. It never calls the
// production tensor merge, layout mapper, GEMM, or factorization planners.
struct Coordinate {
  Size outer_charge, physical_charge, outer_index, physical_index;
};

inline std::vector<Coordinate> Coordinates(const Dimensions& spec, Size middle, bool left) {
  const auto& outer = left ? spec.left : spec.right;
  const auto& physical = left ? spec.first : spec.second;
  std::vector<Coordinate> coordinates;
  for (Size p = 0; p < spec.order(); ++p) {
    const Size q = left ? (middle + spec.order() - p) % spec.order()
                        : (middle + p) % spec.order();
    for (Size i = 0; i < outer[q]; ++i) {
      for (Size j = 0; j < physical[p]; ++j) coordinates.push_back({q, p, i, j});
    }
  }
  return coordinates;
}

inline Sizes Kept(const Dimensions& spec, bool move_right) {
  Sizes kept;
  for (Size q = 0; q < spec.order(); ++q) {
    kept.push_back(std::min(spec.middle[q], Coordinates(spec, q, move_right).size()));
  }
  return kept;
}

template <class Value>
Wide Coefficient(Size charge, const Coordinate& a, const Coordinate& b, Size inner, Value value) {
  Wide result{};
  for (Size k = 0; k < inner; ++k) {
    result += value(true, a.outer_charge, a.physical_charge, a.outer_index, a.physical_index, k) *
              value(false, charge, b.physical_charge, k, b.physical_index, b.outer_index);
  }
  return result;
}

template <class Value>
Wide GramElement(Size charge, const std::vector<Coordinate>& coordinates,
                 bool move_right, Size i, Size j, Value value) {
  Wide result{};
  for (const auto& x : coordinates) {
    if (move_right) {
      const Wide a = value(true, x.outer_charge, x.physical_charge, x.outer_index, x.physical_index, i);
      const Wide b = value(true, x.outer_charge, x.physical_charge, x.outer_index, x.physical_index, j);
      result += std::conj(a) * b;
    } else {
      const Wide a = value(false, charge, x.physical_charge, i, x.physical_index, x.outer_index);
      const Wide b = value(false, charge, x.physical_charge, j, x.physical_index, x.outer_index);
      result += a * std::conj(b);
    }
  }
  return result;
}

// SplitMix64's bijective finalizer gives reproducible, nonseparable complex
// data. Scaling by a power of two makes conversion to binary64 exact.
inline std::uint64_t Mix(std::uint64_t x) {
  x += UINT64_C(0x9e3779b97f4a7c15);
  x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
  return x ^ (x >> 31);
}

inline Wide Generated(Size seed, bool left, Size q, Size p, Size i, Size j, Size k) {
  auto key = Mix(seed * 2 + Size(left));
  for (Size x : {q, p, i, j, k}) key = Mix(key ^ x);
  const auto part = [](std::uint64_t x) {
    return (static_cast<long double>(x & 0xffffU) - 32768.L) / 32768.L;
  };
  return {part(key), part(key >> 16)};
}
}  // namespace center_bench
