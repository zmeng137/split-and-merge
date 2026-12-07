// Standalone check of the development oracle. No native backend or MPI.
#include "oracle.h"
#include <iostream>

int main() {
  using namespace center_bench;
  try {
    const Dimensions spec{{1, 0, 0}, {1, 0, 1}, {2, 0, 3}, {1, 1, 0}, {1, 0, 2}};
    Check(Kept(spec, true) == Sizes({1, 0, 1}), "QR structural ranks differ");
    Check(Kept(spec, false) == Sizes({1, 0, 3}), "LQ structural ranks differ");
    const auto constant = [](bool left, Size, Size, Size i, Size, Size k) {
      return left ? Wide(1, k + 2) : Wide(i + 3, -1);
    };
    const auto actual = Coefficient(2, {0, 2, 0, 0}, {0, 2, 0, 1}, 3, constant);
    Check(actual == Wide(21, 35), "complex contraction conjugated or dropped a term");
    const auto columns = [](bool, Size, Size, Size l, Size, Size r) {
      return Wide(0, l == r ? 1 : 0);
    };
    Check(GramElement(0, {{0, 0, 0, 0}, {0, 0, 1, 0}}, true, 0, 1, columns) == Wide{},
          "orthogonal columns have nonzero overlap");
    Check(GramElement(0, {{0, 0, 0, 0}, {0, 0, 1, 0}}, true, 1, 1, columns) == Wide(1, 0),
          "Gram diagonal must be a squared norm");
    std::cout << "PASS structural, complex coefficient, and Gram oracle controls\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
