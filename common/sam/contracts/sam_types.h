#ifndef SAM_CONTRACTS_SAM_TYPES_H_
#define SAM_CONTRACTS_SAM_TYPES_H_

#include <array>
#include <complex>
#include <cstddef>
#include <utility>

namespace sam {

using Complex = std::complex<double>;
using Matrix2 = std::array<Complex, 4>;
using Matrix4 = std::array<Complex, 16>;

enum class Pattern { A, B, C, D };

struct OrderedEdge {
  std::size_t first;
  std::size_t second;

  constexpr bool operator==(const OrderedEdge &other) const {
    return first == other.first && second == other.second;
  }
};

// A site ID is paired with its physical grid coordinate.
struct SiteCoordinate {
  std::size_t site;
  std::size_t column;
  std::size_t row;
};

// Returns an order-independent key without changing an OrderedEdge's meaning.
constexpr std::pair<std::size_t, std::size_t> UndirectedEdgeKey(
    const OrderedEdge &edge) {
  return edge.first < edge.second
             ? std::pair<std::size_t, std::size_t>{edge.first, edge.second}
             : std::pair<std::size_t, std::size_t>{edge.second, edge.first};
}

constexpr std::size_t Matrix2Index(std::size_t input,
                                   std::size_t output) {
  return input * 2 + output;
}

constexpr std::size_t Matrix4Index(std::size_t input_i, std::size_t input_j,
                                   std::size_t output_i,
                                   std::size_t output_j) {
  return ((input_i * 2 + input_j) * 2 + output_i) * 2 + output_j;
}

}  // namespace sam

#endif  // SAM_CONTRACTS_SAM_TYPES_H_
