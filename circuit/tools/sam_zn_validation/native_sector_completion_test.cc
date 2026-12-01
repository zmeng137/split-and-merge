#include "platform/scalapack_zn_tensor.h"
#include "platform/sector_parallel/sector_parallel_support.h"
#if defined(__linux__)
#include "platform/worker_cpu_affinity.h"
#endif
#include "sam_lingsheng/thread_policy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include <omp.h>

namespace {
namespace native = sam::platform;
namespace zn = sam::symmetry;
using Size = std::size_t;
using Complex = std::complex<double>;
using Shape = std::array<Size, 2>;
using Session = native::ScalapackNativeGemm;
using Matrix = native::NativeGemmMatrixView;
using Result = native::NativeZnSvdResult;
using Context = native::detail::NativeZnSectorExecutionContext;
using Placement = native::detail::NativeZnFactorPlacement;

constexpr int kRanks = 8;
constexpr int kRanksPerNode = 4;
constexpr int kThreads = 4;
constexpr Size kMiB = Size{1} << 20;
constexpr Size kRankLimit = 1024 * kMiB;
constexpr Size kNodeLimit = kRanksPerNode * kRankLimit;
constexpr Size kWorkspace = 384 * kMiB;
constexpr double kTolerance = 1e-10;
constexpr sam::local::ZnTruncationConfig kTruncation{2, 0, false};

[[noreturn]] void Abort(const char* message) {
  int rank = -1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  std::fprintf(stderr, "FAIL native_sector_completion rank=%d %s\n", rank, message);
  std::fflush(stderr);
  MPI_Abort(MPI_COMM_WORLD, 2);
  std::abort();
}

void Check(bool ok, const char* message) {
  if (!ok) Abort(message);
}

void Mpi(int status) { Check(status == MPI_SUCCESS, "MPI call failed"); }

void Setting(const char* name, const char* value) {
#if defined(_WIN32)
  Check(_putenv_s(name, value ? value : "") == 0, "environment update failed");
#else
  Check((value ? setenv(name, value, 1) : unsetenv(name)) == 0, "environment update failed");
#endif
}

struct Sector {
  Shape shape;
  Size tile;
  std::array<double, 2> singular;
  std::array<Complex, 2> phase;
  bool retained;
};

struct Fixture {
  const char* name;
  zn::ZnTwoColumnLayout layout;
  std::vector<Sector> sectors;
  double total, kept;
  bool partial;
};

Fixture FullFixture() {
  const zn::ZnChargeSpace physical({1, 1, 0, 0, 0});
  const zn::ZnTwoColumnLayout layout{zn::ZnChargeSpace({33, 0, 33, 0, 0}), physical,
                                    physical, zn::ZnChargeSpace({0, 33, 0, 33, 0})};
  std::vector<Sector> sectors;
  for (Size q = 0; q < 4; ++q) {
    sectors.push_back({{33, 33}, 8, {11. + 2. * static_cast<double>(q), 1.},
                       {Complex{0.6, 0.8}, Complex{0., -1.}}, q >= 2});
  }
  sectors.push_back({});
  return {"full", layout, std::move(sectors), 808., 514., false};
}

Fixture PartialFixture() {
  const zn::ZnChargeSpace physical({1, 0, 0});
  const zn::ZnTwoColumnLayout layout{zn::ZnChargeSpace({2048, 0, 17}), physical,
                                    physical, zn::ZnChargeSpace({2048, 0, 15})};
  return {"partial", layout,
          {{{2048, 2048}, 32, {7., 2.}, {Complex{0.6, -0.8}, Complex{0., 1.}}, true},
           {}, {{17, 15}, 4, {4., 0.}, {Complex{0., -1.}, Complex{}}, true}},
          69., 65., true};
}

Complex InputValue(const Sector& sector, Size i, Size j) {
  return i == j && i < sector.singular.size() ? sector.phase[i] * sector.singular[i] : Complex{};
}

Size Global(Size local, Size tile, Size coordinate, Size processes) {
  return ((local / tile) * processes + coordinate) * tile + local % tile;
}

template <class Visit>
void LocalEntries(const Session& session, const Matrix& matrix, Visit visit) {
  if (matrix.shape == Shape{}) return;
  Check(matrix.grid_identity == session.grid_identity() && matrix.origin == Shape{} &&
        matrix.global_shape == matrix.shape && matrix.lease && matrix.lease->BelongsTo(session.ledger()),
        "matrix backing does not belong to its advertised native session");
  const auto local = session.LocalLayout(matrix.shape, matrix.tile);
  for (Size j = 0; j < local.local_columns; ++j) {
    for (Size i = 0; i < local.local_rows; ++i) {
      const Size row = Global(i, matrix.tile, local.process_row, session.grid()[0]);
      const Size column = Global(j, matrix.tile, local.process_column, session.grid()[1]);
      const Size offset = i + matrix.leading_dimension * j;
      Check(row < matrix.shape[0] && column < matrix.shape[1] && offset < matrix.storage_elements &&
            matrix.data, "block-cyclic entry exceeds matrix backing");
      visit(row, column, matrix.data[offset]);
    }
  }
}

std::vector<Matrix> Inputs(const Session& world, const Fixture& fixture) {
  std::vector<Matrix> input(fixture.sectors.size());
  for (Size q = 0; q < input.size(); ++q) {
    const auto& sector = fixture.sectors[q];
    const auto& geometry = fixture.layout.sector(q);
    Check(sector.shape == Shape{geometry.rows, geometry.columns}, "analytic fixture shape changed");
    if (sector.shape == Shape{}) continue;
    input[q] = native::experimental::AllocateCollective(world, sector.shape, sector.tile);
    LocalEntries(world, input[q], [&](Size i, Size j, native::ScalapackComplex128& entry) {
      const auto value = InputValue(sector, i, j);
      entry = {value.real(), value.imag()};
    });
  }
  return input;
}

std::array<int, kRanks> SharedNodes(const Session& world) {
  const auto comm = world.borrowed_communicator();
  const int rank = static_cast<int>(world.logical_rank());
  MPI_Comm shared = MPI_COMM_NULL;
  Mpi(MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &shared));
  int leader = -1;
  Mpi(MPI_Allreduce(&rank, &leader, 1, MPI_INT, MPI_MIN, shared));
  Mpi(MPI_Comm_free(&shared));
  std::array<int, kRanks> nodes{};
  Mpi(MPI_Allgather(&leader, 1, MPI_INT, nodes.data(), 1, MPI_INT, comm));
  for (int peer = 0; peer < kRanks; ++peer) {
    Check(nodes[peer] == peer / kRanksPerNode * kRanksPerNode,
          "requires two actual nodes with four contiguous parent ranks per node");
  }
  return nodes;
}

void VerifyGroups(const Session& world, const Fixture& fixture, const Context& context,
                  const Placement& placement, const std::array<int, kRanks>& nodes,
                  const char* policy, const char* sample, Size count) {
  const auto* groups = static_cast<const sector_parallel::Groups*>(context.implementation.get());
  Check(groups && groups->local && groups->count == count && context.groups == count &&
        placement.lifetime.get() == groups, "configured SVD did not use the expected live group session");
  Check(groups->starts.size() == count && groups->sizes.size() == count &&
        groups->grids.size() == count && groups->id < count &&
        groups->assignment.size() == fixture.sectors.size(), "invalid group metadata");
  const bool completion = std::string(policy) == "completion";
  Size start = 0;
  for (Size g = 0; g < count; ++g) {
    Check(groups->starts[g] == start && groups->sizes[g] &&
          groups->sizes[g] <= world.logical_size() - start, "group ranges overlap or leave a gap");
    if (!completion || (!fixture.partial && count == 4)) {
      const Size expected = completion ? 2 : kRanksPerNode;
      Check(groups->sizes[g] == expected && nodes[start] == nodes[start + expected - 1],
            "equal sectors did not yield the expected whole-node or same-node rank ranges");
    }
    start += groups->sizes[g];
  }
  Check(start == world.logical_size(), "group ranges omit parent ranks");

  const auto& child = *groups->local;
  const auto parent_rank = static_cast<int>(world.logical_rank());
  int child_size = 0;
  const auto child_comm = child.borrowed_communicator();
  Mpi(MPI_Comm_size(child_comm, &child_size));
  Check(static_cast<Size>(child_size) == groups->sizes[groups->id] &&
        child.grid() == groups->grids[groups->id], "live BLACS session differs from admitted group");
  std::array<int, kRanks> actual{};
  Mpi(MPI_Allgather(&parent_rank, 1, MPI_INT, actual.data(), 1, MPI_INT, child_comm));
  for (int i = 0; i < child_size; ++i) {
    Check(actual[i] == static_cast<int>(groups->starts[groups->id]) + i,
          "live child MPI membership differs from its disjoint parent rank range");
  }
  Check(placement.sources.size() == fixture.sectors.size(), "factor sources omit a charge");
  std::vector<Size> active(count, 0);
  std::vector<Size> cyclic_active(count, 0);
  bool matches_cyclic = true;
  for (Size q = 0; q < placement.sources.size(); ++q) {
    const Size group = groups->assignment[q];
    Check(group < count, "sector assignment exceeds group count");
    matches_cyclic = matches_cyclic && group == q % count;
    if (fixture.sectors[q].shape != Shape{}) {
      ++active[group];
      ++cyclic_active[q % count];
    }
    const auto* expected = fixture.sectors[q].retained && group == groups->id ? &child : nullptr;
    Check(placement.sources[q] == expected, "retained factors have incorrect subgroup ownership");
  }
  if (!completion) {
    // The whole-node baseline sends Z3 charges 0 and 2 to the same group.
    Check(matches_cyclic && active == cyclic_active, "legacy charge-to-group assignment is not cyclic");
  } else {
    // The skewed case can also retain the admitted whole-node baseline.
    const bool whole_node_baseline = fixture.partial && matches_cyclic &&
        groups->sizes == std::vector<Size>(count, kRanksPerNode) && active == cyclic_active;
    const std::vector<Size> balanced(count, fixture.partial ? 1 : 4 / count);
    Check(active == balanced || whole_node_baseline, "completion active sector assignment differs from fixture");
  }
  if (world.logical_rank() == 0) {
    for (Size g = 0; g < count; ++g) {
      const auto first = groups->starts[g], last = first + groups->sizes[g] - 1;
      const auto grid = groups->grids[g];
      std::printf("SECTOR_COMPLETION_GROUP case=%s policy=%s sample=%s group=%zu first=%zu last=%zu "
                  "first_node_leader=%d last_node_leader=%d grid=%zux%zu\n", fixture.name, policy,
                  sample, g, first, last, nodes[first], nodes[last], grid[0], grid[1]);
    }
    std::fflush(stdout);
  }
}

// Retained charges have one column of U and one row of Vh. Each element
// carries an independent ownership count alongside its real and imaginary parts.
std::vector<Complex> GatherVector(const Session& world, const Session* owner,
                                  const Matrix& matrix, Shape shape) {
  const Size length = shape[0] * shape[1];
  std::vector<double> packed(3 * length);
  if (owner) {
    Check(matrix.shape == shape, "wrong retained factor dimensions");
    LocalEntries(*owner, matrix, [&](Size i, Size j, const native::ScalapackComplex128& entry) {
      const Size offset = 3 * (i + j);
      packed[offset] += entry.real;
      packed[offset + 1] += entry.imag;
      packed[offset + 2] += 1.;
    });
  } else {
    Check(matrix.shape == Shape{} && !matrix.lifetime && !matrix.data,
          "nonowner retained a factor allocation");
  }
  Mpi(MPI_Allreduce(MPI_IN_PLACE, packed.data(), static_cast<int>(packed.size()), MPI_DOUBLE,
                    MPI_SUM, world.borrowed_communicator()));
  std::vector<Complex> values(length);
  for (Size i = 0; i < length; ++i) {
    Check(packed[3 * i + 2] == 1., "missing or duplicated global factor element");
    values[i] = {packed[3 * i], packed[3 * i + 1]};
  }
  return values;
}

void VerifySpectrum(const Fixture& fixture, const Result& result, bool normalized) {
  Check(result.sectors.size() == fixture.sectors.size() &&
        result.truncation.retained_by_charge.size() == fixture.sectors.size(), "result omits a charge");
  const auto& truncation = result.truncation;
  Check(result.partial_svd_used == fixture.partial && result.partial_fallback_reason.empty() &&
        result.lambda_normalized == normalized && truncation.retained_rank == 2 &&
        std::abs(truncation.total_weight / fixture.total - 1.) < kTolerance &&
        std::abs(truncation.kept_weight / fixture.kept - 1.) < kTolerance &&
        std::abs(truncation.discarded_weight / (fixture.total - fixture.kept) - 1.) < kTolerance &&
        std::abs(truncation.relative_discarded_weight - (1. - fixture.kept / fixture.total)) < kTolerance,
        "global chi, weights, normalization or requested solver differ");
  Size full_rank = 0;
  for (Size q = 0; q < fixture.sectors.size(); ++q) {
    const auto& sector = fixture.sectors[q];
    const auto& factors = result.sectors[q];
    const Size rank = std::min(sector.shape[0], sector.shape[1]);
    full_rank += rank;
    const Size kept = static_cast<Size>(sector.retained);
    Check(factors.full_rank == rank && factors.retained_rank == kept &&
          truncation.retained_by_charge[q] == kept && factors.lambda.size() == kept,
          "charge truncation or structural full rank differs");
    const bool projected = fixture.partial && q == 0;
    Check(factors.spectrum_complete != projected, "complete/projected spectrum classification differs");
    if (projected) {
      Check(factors.partial_attempts == 1 && factors.partial_subspace == 64 &&
            factors.complete_spectrum.empty() && factors.projected_spectrum.size() == 64,
            "large sector did not complete its initial randomized solve");
    } else {
      Check(factors.complete_spectrum.size() == rank && factors.projected_spectrum.empty(),
            "complete spectrum size differs");
    }
    const auto& spectrum = projected ? factors.projected_spectrum : factors.complete_spectrum;
    for (Size i = 0; i < spectrum.size(); ++i) {
      const double sigma = i < sector.singular.size() ? sector.singular[i] : 0.;
      Check(std::abs(spectrum[i] - sigma) < kTolerance, "analytic singular spectrum differs");
    }
    if (kept) {
      const double sigma = sector.singular[0] / (normalized ? std::sqrt(fixture.kept) : 1.);
      Check(std::abs(factors.lambda[0] - sigma) < kTolerance, "retained lambda differs");
    }
  }
  Check(truncation.full_rank == full_rank, "global structural rank differs");
}

void VerifyFactors(const Session& world, const Fixture& fixture, const Result& result,
                   const Placement& placement) {
  const double scale = result.lambda_normalized ? std::sqrt(fixture.kept) : 1.;
  double local_errors[2]{};
  for (Size q = 0; q < fixture.sectors.size(); ++q) {
    const auto& sector = fixture.sectors[q];
    const auto& factors = result.sectors[q];
    if (!sector.retained) {
      Check(factors.u.shape == Shape{} && factors.vh.shape == Shape{} &&
            !factors.u.lifetime && !factors.vh.lifetime, "discarded charge retains factor storage");
      if (world.logical_rank() == 0) {
        for (const double singular : sector.singular) local_errors[1] += singular * singular;
      }
      continue;
    }
    const auto* owner = placement.sources[q];
    const auto u = GatherVector(world, owner, factors.u, {sector.shape[0], 1});
    const auto vh = GatherVector(world, owner, factors.vh, {1, sector.shape[1]});
    for (const auto* vector : {&u, &vh}) {
      double norm = 0.;
      for (const auto value : *vector) norm += std::norm(value);
      Check(std::abs(norm - 1.) < kTolerance, "retained U/Vh is not orthonormal");
    }
    for (Size i = world.logical_rank(); i < u.size(); i += world.logical_size()) {
      for (Size j = 0; j < vh.size(); ++j) {
        const auto reconstructed = u[i] * (factors.lambda[0] * scale) * vh[j];
        const auto best = i == 0 && j == 0 ? InputValue(sector, 0, 0) : Complex{};
        local_errors[0] += std::norm(reconstructed - best);
        local_errors[1] += std::norm(reconstructed - InputValue(sector, i, j));
      }
    }
  }
  double errors[2]{};
  Mpi(MPI_Allreduce(local_errors, errors, 2, MPI_DOUBLE, MPI_SUM, world.borrowed_communicator()));
  Check(std::sqrt(errors[0] / fixture.kept) < kTolerance &&
        std::abs(errors[1] / (fixture.total - fixture.kept) - 1.) < kTolerance,
        "complex factor reconstruction or independently measured discarded weight differs");
}

void VerifyFullSplit(const Session& world, const Fixture& fixture, const Result& result,
                     const Placement& placement) {
  native::NativeZnTensorOptions options;
  options.tile = 8;
  options.frame_elements = 53;
  options.factor_workspace_limit_bytes = kWorkspace;
  const auto pair = native::detail::SplitScalapackZnSvdFromSources(
      world, fixture.layout, result, native::NativeZnLambdaSide::kRight, options, placement);
  const auto merged = native::MergeScalapackZnTensors(world, pair.left, pair.right, options);
  double error = 0.;
  Size count = 0;
  for (Size q = 0; q < fixture.sectors.size(); ++q) {
    const auto& sector = fixture.sectors[q];
    const auto& matrix = merged.sectors[q].matrix;
    Check(matrix.shape == sector.shape, "split/merge output sector shape differs");
    LocalEntries(world, matrix, [&](Size i, Size j, const native::ScalapackComplex128& entry) {
      const auto expected = sector.retained && i == 0 && j == 0 ?
          InputValue(sector, 0, 0) / std::sqrt(fixture.kept) : Complex{};
      error += std::norm(Complex{entry.real, entry.imag} - expected);
      ++count;
    });
  }
  double local[2]{error, static_cast<double>(count)}, global[2]{};
  Mpi(MPI_Allreduce(local, global, 2, MPI_DOUBLE, MPI_SUM, world.borrowed_communicator()));
  Check(std::sqrt(global[0]) < kTolerance && global[1] == 4 * 33 * 33,
        "group-to-parent split reconstruction or output ownership differs");
}

void RunSample(const Session& world, const Fixture& fixture, const std::array<int, kRanks>& nodes,
               Context& context, const char* policy, const char* sample, Size groups) {
  const auto comm = world.borrowed_communicator();
  Placement placement;
  auto input = Inputs(world, fixture);
  Mpi(MPI_Barrier(comm));
  const double begin = MPI_Wtime();
  const auto result = native::detail::FactorizeScalapackZnSvdToConsumer(
      world, input, fixture.layout, kTruncation, kWorkspace, !fixture.partial,
      true, false, placement, &context);
  const double local_elapsed = MPI_Wtime() - begin;
  double elapsed = 0.;
  Mpi(MPI_Allreduce(&local_elapsed, &elapsed, 1, MPI_DOUBLE, MPI_MAX, comm));
  input.clear();
  VerifyGroups(world, fixture, context, placement, nodes, policy, sample, groups);
  VerifySpectrum(fixture, result, !fixture.partial);
  VerifyFactors(world, fixture, result, placement);
  if (!fixture.partial) VerifyFullSplit(world, fixture, result, placement);
  if (world.logical_rank() == 0) {
    std::printf("SECTOR_COMPLETION_OPERATION case=%s policy=%s sample=%s max_seconds=%.12g\n",
                fixture.name, policy, sample, elapsed);
    std::fflush(stdout);
  }
}

void ExpectRejection(const Session& world, const Fixture& fixture, Context& context,
                     Size groups, bool mismatched_policy) {
  Setting("SAM_ZN_SECTOR_GROUPS", std::to_string(groups).c_str());
  Setting("SAM_ZN_SECTOR_GRID", "auto");
  const bool legacy = mismatched_policy && world.logical_rank() == 0;
  Setting("SAM_ZN_SECTOR_BALANCE", legacy ? "legacy" : "completion");
  const Size allowance = mismatched_policy ? kNodeLimit : kNodeLimit - 1;
  Setting("SAM_ZN_SECTOR_NODE_MAX_BYTES", legacy ? nullptr : std::to_string(allowance).c_str());
  const auto builds = context.session_builds;
  const auto hits = context.session_hits;
  const auto old_session = context.implementation.get();
  const auto old_topology = context.completion_topology.get();
  const Size resident = world.ledger()->resident_bytes(), workspace = world.ledger()->workspace_bytes();
  int rejected = 0;
  {
    const auto input = Inputs(world, fixture);
    Placement placement;
    try {
      (void)native::detail::FactorizeScalapackZnSvdToConsumer(world, input, fixture.layout,
          kTruncation, kWorkspace, true, true, false, placement, &context);
    } catch (const std::exception& error) {
      const std::string message(error.what());
      const bool expected = mismatched_policy ? message.find("settings differ") != std::string::npos :
          message.find("node") != std::string::npos && (message.find("allowance") != std::string::npos ||
              message.find("budget") != std::string::npos || message.find("limit") != std::string::npos);
      if (!expected) Abort(error.what());
      rejected = 1;
    }
  }
  int all_rejected = 0;
  Mpi(MPI_Allreduce(&rejected, &all_rejected, 1, MPI_INT, MPI_SUM, world.borrowed_communicator()));
  Check(all_rejected == kRanks && context.session_builds == builds && context.session_hits == hits &&
        context.implementation.get() == old_session && context.completion_topology.get() == old_topology &&
        world.ledger()->resident_bytes() == resident && world.ledger()->workspace_bytes() == workspace,
        "rejection was uncoordinated or changed the live cached session");
  if (world.logical_rank() == 0) {
    std::printf("SECTOR_COMPLETION_%s case=full groups=%zu rejected_ranks=%d\n",
                mismatched_policy ? "POLICY_AGREEMENT" : "BUDGET", groups, all_rejected);
    std::fflush(stdout);
  }
}

void Run(const Session& world, const Fixture& fixture, const std::array<int, kRanks>& nodes) {
  for (const auto* flag : {"SAM_ZN_OWNER_SVD", "SAM_ZN_SELECTIVE_SVD", "SAM_ZN_SVD_COMPACT_WIDTH",
                           "SAM_ZN_SVD_BOUNDARY_REFINE", "SAM_ZN_SVD_REUSE", "SAM_ZN_SVD_BOUNDED_RETRY",
                           "SAM_ZN_SVD_CHECKED_NO_FALLBACK", "SAM_ZN_SVD_CUTOFF_MILLI",
                           "SAM_ZN_BOUNDARY_CERT", "SAM_LOCAL_CORE_SVD"}) {
    Setting(flag, "0");
  }
  for (const auto* flag : {"SAM_ZN_SVD_EARLY_EXIT", "SAM_ZN_SVD_ROW_CACHE", "SAM_ZN_SVD_ADJOINT_CACHE",
                           "SAM_ZN_COMM_PROFILE", "SAM_ZN_GROUP_TRACE"}) {
    Setting(flag, "1");
  }
  Setting("SAM_ZN_SECTOR_GRID_MAX_BYTES", nullptr);
  Setting("SAM_ZN_COMPLETE_CORE_GRID", "inherit");
  Setting("SAM_ZN_SECTOR_GRID", "auto");
  Setting("SAM_ZN_PARTIAL_SVD", fixture.partial ? "1" : "0");
  Setting("SAM_ZN_SECTOR_GROUPS", "2");
  Setting("SAM_ZN_SECTOR_BALANCE", "legacy");
  Setting("SAM_ZN_SECTOR_NODE_RANKS", "4");
  Setting("SAM_ZN_SECTOR_NODE_MAX_BYTES", nullptr);

  const Size resident = world.ledger()->resident_bytes(), workspace = world.ledger()->workspace_bytes();
  {
    Context legacy;
    RunSample(world, fixture, nodes, legacy, "legacy", "cold", 2);
    if (!fixture.partial) RunSample(world, fixture, nodes, legacy, "legacy", "warm", 2);
    Check(legacy.session_builds == 1 && legacy.session_hits == static_cast<Size>(!fixture.partial) &&
          !legacy.completion_topology, "legacy session or topology reuse differs");
  }
  Check(world.ledger()->resident_bytes() == resident && world.ledger()->workspace_bytes() == workspace,
        "legacy solve leaked ledger charges");

  const Size count = fixture.partial ? 2 : 4;
  Setting("SAM_ZN_SECTOR_GROUPS", std::to_string(count).c_str());
  Setting("SAM_ZN_SECTOR_BALANCE", "completion");
  Setting("SAM_ZN_SECTOR_NODE_RANKS", nullptr);
  Setting("SAM_ZN_SECTOR_NODE_MAX_BYTES", std::to_string(kNodeLimit).c_str());
  {
    Context completion;
    RunSample(world, fixture, nodes, completion, "completion", "cold", count);
    const void* topology = completion.completion_topology.get();
    Check(topology && completion.session_builds == 1 && completion.session_hits == 0,
          "completion did not create topology and its first session");
    if (!fixture.partial) {
      RunSample(world, fixture, nodes, completion, "completion", "warm", count);
      Check(completion.completion_topology.get() == topology &&
            completion.session_builds == 1 && completion.session_hits == 1,
            "unchanged completion geometry did not reuse topology and session");
      const auto& current = static_cast<const sector_parallel::Groups*>(completion.implementation.get())->grids;
      const bool first_grid_tall = current.front()[0] == 2;
      Setting("SAM_ZN_SECTOR_GRID", first_grid_tall ? "rows:1" : "rows:2");
      RunSample(world, fixture, nodes, completion, "completion", "grid-change", count);
      const auto& changed = static_cast<const sector_parallel::Groups*>(completion.implementation.get())->grids;
      const Size rows = first_grid_tall ? 1 : 2;
      for (const auto& grid : changed) Check(grid == Shape{rows, 2 / rows}, "forced grid change was ignored");
      Check(completion.completion_topology.get() == topology &&
            completion.session_builds == 2 && completion.session_hits == 1,
            "grid change did not replace the subgroup while retaining discovered topology");
      Setting("SAM_ZN_SECTOR_GRID", "auto");
      Setting("SAM_ZN_SECTOR_GROUPS", "2");
      RunSample(world, fixture, nodes, completion, "completion", "members-change", 2);
      Check(completion.completion_topology.get() == topology &&
            completion.session_builds == 3 && completion.session_hits == 1,
            "membership change did not replace the subgroup while retaining discovered topology");
      ExpectRejection(world, fixture, completion, count, true);
      ExpectRejection(world, fixture, completion, count, false);
      ExpectRejection(world, fixture, completion, 1, false);
    }
  }
  Check(world.ledger()->resident_bytes() == resident && world.ledger()->workspace_bytes() == workspace &&
        world.ledger()->peak_total_bytes() <= kRankLimit, "completion solve leaked or exceeded its finite ledger");
}

void CheckThreads(int rank) {
  Check(omp_get_max_threads() == kThreads && !omp_get_dynamic(),
        "requires OMP_NUM_THREADS=4 with dynamic teams disabled");
#if defined(__linux__)
  const auto masks = native::ObserveOpenmpCpuMasks(kThreads);
  std::array<Size, kThreads> cpus{};
  for (Size i = 0; i < masks.size(); ++i) {
    Check(masks[i].size() == 1, "OpenMP worker does not have a singleton CPU mask");
    cpus[i] = masks[i][0];
  }
  auto unique = cpus;
  std::sort(unique.begin(), unique.end());
  Check(std::adjacent_find(unique.begin(), unique.end()) == unique.end(), "OpenMP workers share a CPU");
  std::printf("SECTOR_COMPLETION_THREADS rank=%d kml_threads=%d omp_cpus=%zu,%zu,%zu,%zu\n",
              rank, kThreads, cpus[0], cpus[1], cpus[2], cpus[3]);
  std::fflush(stdout);
#else
  (void)rank;
  Abort("native affinity validation requires Linux");
#endif
}
}  // namespace

int main(int argc, char** argv) {
  int provided = 0;
  if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS) return 2;
  int rank = -1, ranks = 0, real_bytes = 0;
  Mpi(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
  Mpi(MPI_Comm_size(MPI_COMM_WORLD, &ranks));
  Mpi(MPI_Type_size(MPI_LONG_DOUBLE, &real_bytes));
  const std::string mode = argc == 2 ? argv[1] : "";
  Check(ranks == kRanks && provided >= MPI_THREAD_FUNNELED && (mode == "--full" || mode == "--partial"),
        "requires WORLD8 with MPI_THREAD_FUNNELED and --full or --partial");
  Check(real_bytes == static_cast<int>(sizeof(long double)), "MPI_LONG_DOUBLE differs from the C++ long double ABI");
  try {
    const auto fixture = mode == "--full" ? FullFixture() : PartialFixture();
    const auto policy = sam::lingsheng::ApplyThreadPolicy(sam::lingsheng::BlasThreadApi::kKml, kThreads);
    Check(policy->applied_threads() == kThreads, "KML/OpenMP thread policy did not apply");
    CheckThreads(rank);
    auto ledger = sam::local::MemoryLedger::Create({512 * kMiB, 512 * kMiB, kRankLimit});
    {
      std::vector<Size> order(kRanks);
      std::iota(order.rbegin(), order.rend(), Size{0});
      auto assembly = native::BuildScalapackNativeGemmForAssembly(MPI_COMM_WORLD, {2, 4}, order,
                                                                  ledger, kMiB);
      auto world = assembly.TakeBackend();
      const auto nodes = SharedNodes(world);
      Run(world, fixture, nodes);
    }
    Check(!ledger->resident_bytes() && !ledger->workspace_bytes(), "parent session leaked ledger charges");
    Check(policy->applied_threads() == kThreads, "KML/OpenMP thread policy changed");
    if (rank == 0) {
      std::printf("PASS native_sector_completion case=%s\n", fixture.name);
      std::fflush(stdout);
    }
  } catch (const std::exception& error) {
    Abort(error.what());
  } catch (...) {
    Abort("unexpected exception");
  }
  return MPI_Finalize() == MPI_SUCCESS ? 0 : 2;
}
