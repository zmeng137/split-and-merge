#include "symmetry/distributed/scalapack_zn_columns.h"
#if defined(__linux__)
#include "runtime/worker_cpu_affinity.h"
#endif
#include "symmetry/distributed/zn_randomized_svd.h"
#include "platforms/lingsheng/thread_policy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
namespace native = sam::platform;
namespace zn = sam::symmetry;
using Size = std::size_t;
using Sizes = std::vector<Size>;
using Session = native::ScalapackNativeGemm;
using Value = native::ScalapackComplex128;
using Column = std::pair<Size, Size>;
using Tuple = std::array<Column, 3>;
using Groups = std::vector<std::vector<Tuple>>;

void Check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void Mpi(int status) {
  Check(status == MPI_SUCCESS, "native threading control MPI call failed");
}

[[noreturn]] void Abort(int rank, const char* message) {
  std::fprintf(stderr, "NATIVE_LOCAL_THREADING_FAIL rank=%d reason=%s\n", rank, message);
  std::fflush(stderr);
  (void)MPI_Abort(MPI_COMM_WORLD, 2);
  std::abort();
}

bool Equal(Value a, Value b) {
  return a.real == b.real && a.imag == b.imag;
}

// Visit owned global coordinates from the public block-cyclic descriptor.
template <class Function>
Size EachOwned(const Session& s, const native::NativeGemmMatrixView& view, Function function) {
  const auto local = s.LocalLayout(view.global_shape, view.tile);
  Check(view.leading_dimension >= local.local_rows &&
        view.storage_elements >= view.leading_dimension * local.local_columns,
        "invalid test shard storage");
  const auto global = [&](Size index, Size axis, Size process) {
    return (index / view.tile * s.grid()[axis] + process) * view.tile + index % view.tile;
  };
  for (Size j = 0; j < local.local_columns; ++j) {
    const Size column = global(j, 1, local.process_column);
    for (Size i = 0; i < local.local_rows; ++i) {
      const Size row = global(i, 0, local.process_row);
      Check(row < view.shape[0] && column < view.shape[1], "owned matrix coordinate out of bounds");
      function(row, column, view.data[j * view.leading_dimension + i]);
    }
  }
  return local.local_elements;
}

void CheckLongDoubleAbi(int rank, int world) {
  int mpi_bytes = 0;
  Mpi(MPI_Type_size(MPI_LONG_DOUBLE, &mpi_bytes));
  std::printf("NATIVE_MPI_ABI rank=%d mpi_long_double_bytes=%d cpp_long_double_bytes=%zu mantissa_bits=%d\n",
              rank, mpi_bytes, sizeof(long double), std::numeric_limits<long double>::digits);
  std::fflush(stdout);
  Check(mpi_bytes == static_cast<int>(sizeof(long double)), "MPI_LONG_DOUBLE size differs from C++");
  // Preserve a fractional contribution below double precision. All terms
  // and their sum are exact on the target long-double ABI.
  Check(std::numeric_limits<long double>::digits >= 64, "long double has fewer than 64 significand bits");
  const long double input = 1.L + std::ldexp(static_cast<long double>(rank + 1), -60);
  const long double expected = world + std::ldexp(static_cast<long double>(world * (world + 1) / 2), -60);
  long double reduced = 0;
  Mpi(MPI_Allreduce(&input, &reduced, 1, MPI_LONG_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
  Check(reduced == expected, "MPI_LONG_DOUBLE reduction lost a sub-double term");
}

long double NormCase(const Session& s, int threads, std::array<Size, 2> shape,
                     int expected_empty_rows, int expected_empty_columns, bool parallel) {
  constexpr Size tile = 13;
  const auto local = s.LocalLayout(shape, tile);
  native::NativeGemmMatrixView view;
  view.shape = view.global_shape = shape;
  view.tile = tile;
  view.leading_dimension = local.local_rows + 3;
  view.storage_elements = view.leading_dimension * local.local_columns;
  view.grid_identity = s.grid_identity();
  view.lease = std::make_shared<sam::local::MemoryReservation>(
      s.ledger()->ReserveResident(view.storage_elements * sizeof(Value)));
  const Value poison{std::numeric_limits<double>::quiet_NaN(), 9001.};
  auto data = std::make_shared<std::vector<Value>>(view.storage_elements, poison);
  view.data = data->data();
  view.lifetime = data;
  constexpr double scale = 0x1p-10;
  EachOwned(s, view, [&](Size row, Size column, Value& value) {
    value = {static_cast<double>(row + 1) * scale, -static_cast<double>(column + 1) * scale};
  });

  // Independent closed form for sum((r+1)^2 + (c+1)^2) * 2^-20.
  // All unscaled intermediates fit uint64_t, and the sum is below 2^53.
  const auto square_sum = [](std::uint64_t n) { return n * (n + 1) * (2 * n + 1) / 6; };
  const auto numerator = shape[1] * square_sum(shape[0]) + shape[0] * square_sum(shape[1]);
  Check(numerator < (std::uint64_t{1} << 53), "norm oracle exceeds exact range");
  const auto exact = std::ldexp(static_cast<long double>(numerator), -20);
  long double old_local = 0.L;
  for (Size j = 0; j < local.local_columns; ++j) for (Size i = 0; i < local.local_rows; ++i) {
    const auto value = view.data[j * view.leading_dimension + i];
    old_local += static_cast<long double>(value.real) * value.real +
                 static_cast<long double>(value.imag) * value.imag;
  }
  long double old = 0.L;
  Mpi(MPI_Allreduce(&old_local, &old, 1, MPI_LONG_DOUBLE, MPI_SUM, s.borrowed_communicator()));
  const auto actual = native::experimental::NormSquared(s, view);
  Check(actual == exact && old == exact, "distributed randomized-SVD norm differs from exact or legacy sum");
  for (Size j = 0; j < local.local_columns; ++j) {
    for (Size i = local.local_rows; i < view.leading_dimension; ++i) {
      const auto z = view.data[j * view.leading_dimension + i];
      Check(std::isnan(z.real) && z.imag == poison.imag, "norm changed shard padding");
    }
  }
  const std::array<int, 3> evidence{local.local_rows == 0, local.local_columns == 0,
                                    local.local_elements >= 4 * native::detail::kLocalScanGrain};
  std::array<int, evidence.size()> counts{};
  Mpi(MPI_Allreduce(evidence.data(), counts.data(), static_cast<int>(counts.size()), MPI_INT,
                    MPI_SUM, s.borrowed_communicator()));
  Check(counts[0] == expected_empty_rows && counts[1] == expected_empty_columns &&
        (counts[2] > 0) == parallel, "norm did not cover the intended owner geometry");
  if (s.logical_rank() == 0) {
    std::printf("NATIVE_NORM threads=%d rows=%zu columns=%zu tile=%zu empty_row_ranks=%d "
                "empty_column_ranks=%d four_chunk_ranks=%d actual=%La legacy=%La exact=%La\n",
                threads, shape[0], shape[1], tile, counts[0], counts[1], counts[2], actual, old, exact);
    std::fflush(stdout);
  }
  return actual;
}

// Expand explicit physical tuples in the documented order by prefix charge.
// The oracle does not use production coordinate or fused-sector lookups.
Groups PhysicalTuples(const Sizes& one, Size width) {
  const Size order = one.size();
  Groups groups(order);
  groups[0].push_back({});
  for (Size i = 0; i < width; ++i) {
    Groups next(order);
    for (Size prefix = 0; prefix < order; ++prefix) {
      for (Size q = 0; q < order; ++q) for (Size p = 0; p < one[q]; ++p) {
        for (auto tuple : groups[prefix]) {
          tuple[i] = {q, p};
          next[(prefix + q) % order].push_back(tuple);
        }
      }
    }
    groups = std::move(next);
  }
  return groups;
}

zn::ZnChargeSpace Space(const Groups& groups) {
  Sizes counts;
  for (const auto& tuples : groups) counts.push_back(tuples.size());
  return zn::ZnChargeSpace(std::move(counts));
}

Size TupleCharge(const Tuple& tuple, Size width, Size order) {
  Size charge = 0;
  for (Size i = 0; i < width; ++i) charge += tuple[i].first;
  return charge % order;
}

Value Factor(Size seed, Size charge, Size row, const Tuple& tuple, Size width, Size column) {
  Size code = seed + 13 * charge + 37 * row + 17 * column;
  for (Size i = 0; i < width; ++i) code = 29 * code + 7 * tuple[i].first + tuple[i].second + 1;
  return {static_cast<double>(static_cast<int>(code % 31) - 15) * 0x1p-4,
          static_cast<double>(static_cast<int>((code / 11) % 29) - 14) * 0x1p-4};
}

template <class Function>
Size SiteValues(const Session& s, const native::NativeZnTensor& tensor, const Sizes& left,
                const Groups& physical, const Sizes& right, Function function) {
  Check(tensor.layout && tensor.layout->left() == zn::ZnChargeSpace(left) &&
        tensor.layout->physical() == Space(physical) && tensor.layout->right() == zn::ZnChargeSpace(right),
        "grouped site charge spaces differ from tuple oracle");
  Size block = 0, active = 0, expected = 0;
  for (Size q = 0; q < left.size(); ++q) for (Size k = 0; k < physical.size(); ++k) {
    const Size dr = right[(q + k) % left.size()];
    const Size rows = left[q] * physical[k].size();
    if (!rows || !dr) continue;
    const auto& label = tensor.layout->blocks().at(block);
    Check(label.left_charge == q && label.physical_charge == k &&
          label.right_charge == (q + k) % left.size(), "grouped site block labels differ from oracle");
    const auto& view = tensor.blocks.at(block++).matrix;
    Check(view.shape == std::array<Size, 2>{rows, dr}, "grouped site block shape differs from oracle");
    expected += rows * dr;
    active += EachOwned(s, view, [&](Size row, Size column, Value& value) {
      function(q, row % left[q], physical[k][row / left[q]], column, value);
    });
  }
  Check(block == tensor.blocks.size() && block == tensor.layout->blocks().size() &&
        expected == tensor.layout->elements(), "grouped site block coverage differs from oracle");
  return active;
}

native::NativeZnTensor BuildFactor(const Session& s, const Sizes& left, const Groups& physical,
                                   const Sizes& right, Size width, Size tile, Size seed) {
  auto result = native::AllocateScalapackZnTensor(
      s, zn::ZnTensorLayout(zn::ZnChargeSpace(left), Space(physical), zn::ZnChargeSpace(right)), tile);
  SiteValues(s, result, left, physical, right, [&](Size q, Size l, const Tuple& p, Size r, Value& z) {
    z = Factor(seed, q, l, p, width, r);
  });
  return result;
}

Tuple Join(const Tuple& first, Size lw, const Tuple& second, Size rw) {
  Tuple result = first;
  std::copy_n(second.begin(), rw, result.begin() + lw);
  return result;
}

struct Edge {
  Size charge, bond;
  Tuple physical;
};

template <class Oracle>
Size VerifyCut(const Session& s, const native::NativeZnTwoColumn& cut, const Sizes& left,
               const Groups& first, const Groups& second, const Sizes& right, Size lw, Size rw,
               Oracle oracle) {
  const Size order = left.size();
  Check(cut.sectors.size() == order, "cut sector count differs from tuple oracle");
  Size active = 0;
  for (Size mid = 0; mid < order; ++mid) {
    std::vector<Edge> rows, columns;
    for (Size q = 0; q < order; ++q) {
      for (const auto& p : first[(mid + order - q) % order]) {
        for (Size i = 0; i < left[q]; ++i) rows.push_back({q, i, p});
      }
    }
    for (Size k = 0; k < order; ++k) {
      const Size q = (mid + k) % order;
      for (Size j = 0; j < right[q]; ++j) {
        for (const auto& p : second[k]) columns.push_back({q, j, p});
      }
    }
    const auto& view = cut.sectors[mid].matrix;
    if (rows.empty() || columns.empty()) {
      Check(!view.data && view.shape == std::array<Size, 2>{0, 0}, "cut empty sector has payload");
      continue;
    }
    Check(view.shape == std::array<Size, 2>{rows.size(), columns.size()}, "cut sector shape differs from oracle");
    active += EachOwned(s, view, [&](Size i, Size j, const Value& value) {
      const auto& a = rows[i];
      const auto& b = columns[j];
      Check(Equal(value, oracle(a.charge, a.bond, Join(a.physical, lw, b.physical, rw), b.bond)),
            "cut coefficient differs from physical tuple oracle");
    });
  }
  return active;
}

struct RouteEvidence {
  std::array<std::uint64_t, 3> counts;
};

RouteEvidence ReportRoute(const Session& s, int threads, Size order, const char* operation,
                          const native::NativeZnColumnStatistics& stats, double seconds, Size checked) {
  const auto& route = stats.route;
  const std::array<std::uint64_t, 4> local{checked, route.redistribution_coordinate_decodes,
                                         route.remote_sent_values, route.remote_received_values};
  std::array<std::uint64_t, local.size()> totals{};
  const auto comm = s.borrowed_communicator();
  Mpi(MPI_Allreduce(local.data(), totals.data(), static_cast<int>(local.size()), MPI_UINT64_T, MPI_SUM, comm));
  Check(route.owner_exchange_detail_available && route.redistribution_passes == 1 &&
        local[0] == local[1] + local[3] - local[2] &&
        totals[0] == totals[1] && totals[2] > 0 && totals[2] == totals[3],
        "grouped route did not check exact owner coverage and remote transport");
  std::uint64_t max_source = 0;
  Mpi(MPI_Allreduce(&local[1], &max_source, 1, MPI_UINT64_T, MPI_MAX, comm));
  Check(max_source >= 4096, "grouped fixture did not reach a four-chunk route frame");
  const std::array<double, 5> times{seconds, stats.route_prepare_seconds,
                                    route.redistribution_mapping_seconds, stats.route_validation_seconds,
                                    route.redistribution_seconds};
  std::array<double, times.size()> maxima{};
  Mpi(MPI_Allreduce(times.data(), maxima.data(), static_cast<int>(times.size()), MPI_DOUBLE, MPI_MAX, comm));
  if (s.logical_rank() == 0) {
    std::printf("NATIVE_GROUPED order=%zu threads=%d operation=%s checked=%llu remote=%llu "
                "max_source=%llu total_s=%.9g prepare_s=%.9g map_s=%.9g validation_s=%.9g "
                "redistribution_s=%.9g merge_route=%d\n", order, threads, operation,
                static_cast<unsigned long long>(totals[0]), static_cast<unsigned long long>(totals[2]),
                static_cast<unsigned long long>(max_source), maxima[0], maxima[1], maxima[2], maxima[3],
                maxima[4], static_cast<int>(stats.merge_route));
    std::fflush(stdout);
  }
  return {{totals[0], totals[2], max_source}};
}

std::array<RouteEvidence, 5> GroupedCase(const Session& s, int threads, const Sizes& one,
                                        const Sizes& left, const Sizes& middle, const Sizes& right,
                                        Size lw, Size rw, const Sizes& permutation) {
  const Size order = one.size(), width = lw + rw;
  const auto first = PhysicalTuples(one, lw), second = PhysicalTuples(one, rw), whole = PhysicalTuples(one, width);
  const auto a = BuildFactor(s, left, first, middle, lw, 7, 17);
  const auto b = BuildFactor(s, middle, second, right, rw, 11, 73);
  const auto direct = [&](Size q, Size l, const Tuple& physical, Size r) {
    Tuple tail{};
    std::copy_n(physical.begin() + lw, rw, tail.begin());
    const Size mid = (q + TupleCharge(physical, lw, order)) % order;
    Value value{};
    // Every term is a small integer multiple of 2^-8. The exact complex
    // contraction is representable regardless of the library's sum order.
    for (Size k = 0; k < middle[mid]; ++k) {
      const auto x = Factor(17, q, l, physical, lw, k), y = Factor(73, mid, k, tail, rw, r);
      value.real += x.real * y.real - x.imag * y.imag;
      value.imag += x.real * y.imag + x.imag * y.real;
    }
    return value;
  };
  const auto permuted = [&](Size q, Size l, const Tuple& physical, Size r) {
    Tuple source{};
    for (Size i = 0; i < width; ++i) source[permutation[i]] = physical[i];
    return direct(q, l, source, r);
  };
  const auto verify_site = [&](const native::NativeZnTensor& tensor, const auto& oracle) {
    return SiteValues(s, tensor, left, whole, right, [&](Size q, Size l, const Tuple& p, Size r, Value& z) {
      Check(Equal(z, oracle(q, l, p, r)), "grouped site coefficient differs from physical tuple oracle");
    });
  };

  std::array<RouteEvidence, 5> evidence{};
  native::NativeZnTensorOptions options;
  options.tile = 5;
  options.frame_elements = 4096;
  const auto comm = s.borrowed_communicator();
  native::NativeZnColumnStatistics stats;
  Mpi(MPI_Barrier(comm));
  double start = MPI_Wtime();
  const auto merged = native::MergeScalapackZnColumns(s, zn::ZnChargeSpace(one), a, lw, b, rw, options, &stats);
  double elapsed = MPI_Wtime() - start;
  Check(stats.merge_route != native::NativeZnMergeRoute::kNone, "grouped merge did not report its numerical route");
  evidence[0] = ReportRoute(s, threads, order, "merge", stats, elapsed, verify_site(merged, direct));

  options.tile = 7;
  stats = {};
  Mpi(MPI_Barrier(comm));
  start = MPI_Wtime();
  const auto cut = native::CutScalapackZnColumns(s, zn::ZnChargeSpace(one), merged, width, lw, options, &stats);
  elapsed = MPI_Wtime() - start;
  evidence[1] = ReportRoute(s, threads, order, "cut", stats, elapsed,
                            VerifyCut(s, cut, left, first, second, right, lw, rw, direct));

  stats = {};
  Mpi(MPI_Barrier(comm));
  start = MPI_Wtime();
  const auto fused = native::CutPermutedScalapackZnColumns(s, zn::ZnChargeSpace(one), merged,
                                                         width, rw, permutation, options, &stats);
  elapsed = MPI_Wtime() - start;
  evidence[2] = ReportRoute(s, threads, order, "permuted_cut", stats, elapsed,
                            VerifyCut(s, fused, left, second, first, right, rw, lw, permuted));

  options.tile = 9;
  stats = {};
  Mpi(MPI_Barrier(comm));
  start = MPI_Wtime();
  const auto rotated = native::PermuteScalapackZnColumns(s, zn::ZnChargeSpace(one), merged, permutation, options, &stats);
  elapsed = MPI_Wtime() - start;
  evidence[3] = ReportRoute(s, threads, order, "permute", stats, elapsed, verify_site(rotated, permuted));

  Sizes inverse(width);
  for (Size i = 0; i < width; ++i) inverse[permutation[i]] = i;
  options.tile = 5;
  stats = {};
  Mpi(MPI_Barrier(comm));
  start = MPI_Wtime();
  const auto recovered = native::PermuteScalapackZnColumns(s, zn::ZnChargeSpace(one), rotated, inverse, options, &stats);
  elapsed = MPI_Wtime() - start;
  evidence[4] = ReportRoute(s, threads, order, "inverse", stats, elapsed, verify_site(recovered, direct));
  Check(verify_site(merged, direct) == verify_site(recovered, direct), "grouped input coverage changed");
  return evidence;
}

void ThreadEvidence(int rank, int threads) {
#if defined(__linux__)
  const auto masks = native::ObserveOpenmpCpuMasks(static_cast<Size>(threads));
  Sizes cpus;
  std::ostringstream record;
  record << "NATIVE_THREADS rank=" << rank << " kml_threads=" << threads << " omp_masks=";
  for (const auto& mask : masks) {
    record << '[';
    for (const auto cpu : mask) record << cpu << ',';
    record << ']';
    cpus.insert(cpus.end(), mask.begin(), mask.end());
  }
  std::sort(cpus.begin(), cpus.end());
  cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
  Check(masks.size() == static_cast<Size>(threads) && cpus.size() >= static_cast<Size>(threads),
        "OpenMP team is smaller than requested or confined to too few CPUs");
  std::puts(record.str().c_str());
  std::fflush(stdout);
#else
  int actual = 0;
#pragma omp parallel num_threads(threads)
  {
#pragma omp single
    actual = omp_get_num_threads();
  }
  Check(actual == threads, "OpenMP team is smaller than requested");
  std::printf("NATIVE_THREADS rank=%d kml_threads=%d omp_affinity=unavailable\n", rank, threads);
  std::fflush(stdout);
#endif
}

void Run(const Session& session, int rank, int world) {
  std::array<long double, 3> norms_t1{};
  std::array<RouteEvidence, 10> routes_t1{};
  for (const int threads : {1, 4}) {
    const auto policy = sam::lingsheng::ApplyThreadPolicy(sam::lingsheng::BlasThreadApi::kKml, threads);
    Check(policy->applied_threads() == static_cast<Size>(threads), "KML/OpenMP thread policy did not apply");
    ThreadEvidence(rank, threads);
    const std::array<long double, 3> norms{
        NormCase(session, threads, {751, 731}, 0, 0, true),
        NormCase(session, threads, {262147, 1}, 0, world / 2, true),
        NormCase(session, threads, {1, 131}, world == 4 ? 2 : 0, 0, false)};
    const auto z3 = GroupedCase(session, threads, {3, 0, 2}, {35, 0, 37}, {4, 0, 3},
                                {0, 39, 27}, 1, 1, {1, 0});
    const auto z4 = GroupedCase(session, threads, {3, 0, 2, 1}, {17, 0, 23, 4}, {3, 0, 4, 2},
                                {0, 29, 3, 11}, 2, 1, {2, 0, 1});
    std::array<RouteEvidence, 10> routes{};
    std::copy(z3.begin(), z3.end(), routes.begin());
    std::copy(z4.begin(), z4.end(), routes.begin() + z3.size());
    Check(policy->applied_threads() == static_cast<Size>(threads), "KML/OpenMP thread policy changed");
    if (threads == 1) {
      norms_t1 = norms;
      routes_t1 = routes;
    } else {
      Check(norms_t1 == norms, "distributed norm differs between T1 and T4");
      for (Size i = 0; i < routes.size(); ++i) {
        Check(routes_t1[i].counts == routes[i].counts, "grouped route evidence differs between T1 and T4");
      }
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  int provided = 0;
  if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS) {
    std::fputs("NATIVE_LOCAL_THREADING_FAIL MPI_Init_thread\n", stderr);
    return 2;
  }
  int rank = -1, world = 0;
  try {
    Mpi(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    Mpi(MPI_Comm_size(MPI_COMM_WORLD, &world));
    Check(argc == 1 && (world == 2 || world == 4) && provided >= MPI_THREAD_FUNNELED,
          "requires no arguments and MPI FUNNELED with WORLD 2 or 4");
    CheckLongDoubleAbi(rank, world);
    auto ledger = sam::local::MemoryLedger::Create({64U << 20, 64U << 20, 128U << 20});
    {
      Sizes order(static_cast<Size>(world));
      std::iota(order.begin(), order.end(), Size{0});
      std::rotate(order.begin(), order.begin() + 1, order.end());
      auto assembly = native::BuildScalapackNativeGemmForAssembly(
          MPI_COMM_WORLD, {static_cast<Size>(world / 2), 2}, order, ledger, 1U << 20);
      auto session = assembly.TakeBackend();
      try {
        Run(session, rank, world);
      } catch (const std::exception& error) {
        Abort(rank, error.what());
      } catch (...) {
        Abort(rank, "unknown session exception");
      }
    }
    Check(ledger->resident_bytes() == 0 && ledger->workspace_bytes() == 0, "native session leaked ledger charges");
    Mpi(MPI_Finalize());
    if (rank == 0) {
      std::printf("NATIVE_LOCAL_THREADING_PASS world=%d\n", world);
      std::fflush(stdout);
    }
    return 0;
  } catch (const std::exception& error) {
    Abort(rank, error.what());
  } catch (...) {
    Abort(rank, "unknown exception");
  }
}
