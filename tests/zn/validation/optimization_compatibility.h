#pragma once

// Developer-only native compatibility harness. No production entry point
// includes this file, and none of its dense references is a production oracle.
#include "symmetry/distributed/scalapack_zn_tensor.h"
#include "symmetry/distributed/zn_projected_owner_svd.h"
#include "third_party/json.hpp"
#include <complex>
#include <cstdio>
#include <functional>
#include <string>

namespace optimization_compatibility {
namespace native = sam::platform;
namespace zn = sam::symmetry;
using Size = std::size_t;
using Shape = std::array<Size, 2>;
using Sizes = std::vector<Size>;
using Wide = std::complex<long double>;
using Json = nlohmann::json;
using Session = native::ScalapackNativeGemm;
using Matrix = native::NativeGemmMatrixView;
using Context = native::detail::NativeZnSectorExecutionContext;
constexpr Size kMiB = Size{1} << 20;
constexpr Size kRankLimit = 1024 * kMiB;
constexpr Size kNodeLimit = 4 * kRankLimit;
constexpr Size kWorkspace = 384 * kMiB;
constexpr int kRanks = 8, kThreads = 4;
constexpr double kTolerance = 1e-10;

[[noreturn]] void Abort(const char* message) noexcept;
void Check(bool condition, const char* message);
void Mpi(int status);
void Setting(const char* name, const char* value);
Json Configure();
Json GatherJson(const Json& local, MPI_Comm comm = MPI_COMM_WORLD);
Json OnWorld(const std::function<Json(const Session&)>& run);
Json Gemm();
Json Center(int rank, int ranks);
Json Svd();
Json Chain();
Json Retry();
Json Orientation();
Json OrientationRetry();

inline Size Global(Size i, Size tile, Size coordinate, Size processes) {
  return (i / tile * processes + coordinate) * tile + i % tile;
}
template <class Visit>
void LocalEntries(const Session& session, const Matrix& matrix, Visit visit) {
  if (matrix.shape == Shape{}) return;
  Check(matrix.grid_identity == session.grid_identity() && matrix.origin == Shape{} &&
        matrix.global_shape == matrix.shape && matrix.lease &&
        matrix.lease->BelongsTo(session.ledger()), "matrix does not belong to its native session");
  const auto local = session.LocalLayout(matrix.shape, matrix.tile);
  for (Size j = 0; j < local.local_columns; ++j) {
    for (Size i = 0; i < local.local_rows; ++i) {
      const Size row = Global(i, matrix.tile, local.process_row, session.grid()[0]);
      const Size column = Global(j, matrix.tile, local.process_column, session.grid()[1]);
      Check(row < matrix.shape[0] && column < matrix.shape[1] && matrix.data &&
            i + matrix.leading_dimension * j < matrix.storage_elements,
            "block-cyclic entry outside owned backing");
      visit(row, column, matrix.data[i + matrix.leading_dimension * j]);
    }
  }
}
Matrix Allocate(const Session&, Shape, Size, const std::function<Wide(Size, Size)>&);
// Small independent factor/tensor oracle only; never gathers a large input.
std::vector<Wide> Dense(const Session& parent, const Session* owner, const Matrix&, Shape);
Json GemmEvidence(const Session&, const native::NativeGemmStatistics&);

// Capture existing production diagnostics; no hooks or changed production
// behavior. Restores stderr even while unwinding, then replays bounded logs.
class TraceCapture final {
 public:
  TraceCapture();
  ~TraceCapture() noexcept;
  TraceCapture(const TraceCapture&) = delete;
  TraceCapture& operator=(const TraceCapture&) = delete;
  Json Finish();
 private:
  void Restore() noexcept;
  FILE* file_ = nullptr;
  int saved_ = -1;
};
Size FieldSize(const Json& event, const char* field);
std::vector<Json> Events(const Json& traces, const char* name);
}  // namespace optimization_compatibility
