#include "optimization_compatibility.h"
#include <algorithm>

namespace optimization_compatibility {
namespace {
using Operation = native::NativeGemmOperation;
Wide Value(Size salt, Size i, Size j) {
  // Binary-exact inputs; the reference accumulates complex products in long double.
  const auto re = int((i * 7 + j * 3 + salt) % 29) - 14;
  const auto im = int((i * 11 + j * 5 + salt * 3) % 31) - 15;
  return {static_cast<long double>(re) / 16, static_cast<long double>(im) / 32};
}
Json Product(const Session& s, Shape output, Size inner, Shape tiles, Size output_tile,
             Operation aop, Operation bop, const char* interface) {
  const bool ac = aop == Operation::kConjugateTranspose, bc = bop == Operation::kConjugateTranspose;
  const Shape ashape = ac ? Shape{inner, output[0]} : Shape{output[0], inner};
  const Shape bshape = bc ? Shape{output[1], inner} : Shape{inner, output[1]};
  const auto a = Allocate(s, ashape, tiles[0], [](Size i, Size j) { return Value(1, i, j); });
  const auto b = Allocate(s, bshape, tiles[1], [](Size i, Size j) { return Value(2, i, j); });
  const auto c = Allocate(s, output, output_tile, [](Size i, Size j) { return Value(3, i, j); });
  const std::string route(interface);
  const Wide alpha = route == "Multiply" ? Wide(.5L, -.25L) : Wide(1);
  const Wide beta = route == "Multiply" ? Wide(-.125L, .25L) : Wide(0);
  native::NativeGemmStatistics stats;
  {
    native::ScopedNativeGemmStatisticsCapture capture(&stats);
    if (route == "Multiply") s.Multiply(aop, bop, {double(alpha.real()), double(alpha.imag())}, a, b,
                                       {double(beta.real()), double(beta.imag())}, c);
    else if (route == "MultiplyBoundedNoTranspose") s.MultiplyBoundedNoTranspose(a, b, c);
    else {
      // Three output-column panels share one descriptor preparation, including a tail panel.
      auto bv = b, cv = c;
      bv.shape[1] = cv.shape[1] = 3;
      native::NativeGemmPanelSequence sequence;
      sequence.count = (output[1] + 2) / 3;
      sequence.origin_steps[1] = {0, 3}; sequence.origin_steps[2] = {0, 3};
      sequence.final_shapes[1] = {inner, output[1] - 3 * (sequence.count - 1)};
      sequence.final_shapes[2] = {output[0], sequence.final_shapes[1][1]};
      s.MultiplyRegularPanels(aop, bop, {1, 0}, a, bv, {0, 0}, cv, sequence);
      Check(stats.calls == sequence.count && stats.preparations == 1, "prepared panel sequence did not amortize descriptor preparation");
    }
  }
  long double error = 0, scale = 0; std::uint64_t checked = 0;
  LocalEntries(s, c, [&](Size i, Size j, const auto& z) {
    Wide expected{};
    for (Size k = 0; k < inner; ++k)
      expected += (ac ? std::conj(Value(1, k, i)) : Value(1, i, k)) *
                  (bc ? std::conj(Value(2, j, k)) : Value(2, k, j));
    expected = alpha * expected + beta * Value(3, i, j);
    Check(std::isfinite(z.real) && std::isfinite(z.imag), "nonfinite native GEMM output");
    error += std::norm(Wide(z.real, z.imag) - expected); scale += std::norm(expected); ++checked;
  });
  const auto local = s.LocalLayout(output, output_tile);
  std::uint64_t empty = !local.local_rows || !local.local_columns;
  Mpi(MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_LONG_DOUBLE, MPI_SUM, s.borrowed_communicator()));
  Mpi(MPI_Allreduce(MPI_IN_PLACE, &scale, 1, MPI_LONG_DOUBLE, MPI_SUM, s.borrowed_communicator()));
  Mpi(MPI_Allreduce(MPI_IN_PLACE, &checked, 1, MPI_UINT64_T, MPI_SUM, s.borrowed_communicator()));
  Mpi(MPI_Allreduce(MPI_IN_PLACE, &empty, 1, MPI_UINT64_T, MPI_SUM, s.borrowed_communicator()));
  Check(scale > 0 && checked == output[0] * output[1] && std::sqrt(error / scale) < kTolerance,
        "native GEMM differs from complete long-double direct sum");
  return {{"interface", route}, {"output_shape", output}, {"inner", inner}, {"checked_elements", checked},
          {"empty_output_shards", empty}, {"relative_error", double(std::sqrt(error / scale))},
          {"observed", GemmEvidence(s, stats)}};
}
}  // namespace
Json Gemm() {
  return OnWorld([](const Session& s) {
    Json cases = Json::array();
    cases.push_back(Product(s, {13, 11}, 7, {3, 3}, 3, Operation::kNoTranspose, Operation::kNoTranspose, "Multiply"));
    cases.push_back(Product(s, {11, 7}, 13, {4, 4}, 4, Operation::kConjugateTranspose, Operation::kNoTranspose, "Multiply"));
    cases.push_back(Product(s, {7, 11}, 13, {4, 4}, 4, Operation::kNoTranspose, Operation::kConjugateTranspose, "Multiply"));
    cases.push_back(Product(s, {7, 11}, 13, {3, 3}, 3, Operation::kConjugateTranspose, Operation::kConjugateTranspose, "Multiply"));
    cases.push_back(Product(s, {2, 1}, 3, {8, 8}, 8, Operation::kNoTranspose, Operation::kNoTranspose, "MultiplyBoundedNoTranspose"));
    Check(cases.back().at("empty_output_shards").get<Size>() > 0, "empty-shard GEMM fixture did not cover empty local output");
    cases.push_back(Product(s, {17, 8}, 9, {4, 4}, 4, Operation::kNoTranspose, Operation::kNoTranspose, "MultiplyRegularPanels"));
    // Mixed tiles are supported by the public adapter and exercised with a
    // one-element contraction, avoiding unsupported PBLAS block alignments.
    cases.push_back(Product(s, {1, 1}, 1, {3, 5}, 7, Operation::kNoTranspose, Operation::kNoTranspose, "Multiply"));
    return Json{{"coverage", {{"distributed_gemm", true}, {"complex_reference", true},
        {"conjugate_transpose", true}, {"bounded_multiply", true}, {"prepared_panels", true},
        {"empty_local_shards", true}, {"mixed_tiles", true}}}, {"expected_subcases", 7},
        {"observed_subcases", cases.size()}, {"results", std::move(cases)}};
  });
}
}  // namespace optimization_compatibility
