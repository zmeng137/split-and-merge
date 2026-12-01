#include "optimization_compatibility.h"
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <numeric>
#include <sstream>
#if defined(_WIN32)
#include <io.h>
#define SAM_COMPAT_DUP _dup
#define SAM_COMPAT_DUP2 _dup2
#define SAM_COMPAT_CLOSE _close
#define SAM_COMPAT_FILENO _fileno
#else
#include <unistd.h>
#define SAM_COMPAT_DUP dup
#define SAM_COMPAT_DUP2 dup2
#define SAM_COMPAT_CLOSE close
#define SAM_COMPAT_FILENO fileno
#endif

namespace optimization_compatibility {
[[noreturn]] void Abort(const char* message) noexcept {
  int rank = -1;
  (void)MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  std::fprintf(stderr, "SAM_OPT_COMPAT_FAILED rank=%d reason=%s\n", rank, message);
  std::fflush(stderr);
  (void)MPI_Abort(MPI_COMM_WORLD, 2);
  std::abort();
}
void Check(bool ok, const char* message) { if (!ok) Abort(message); }
void Mpi(int status) { Check(status == MPI_SUCCESS, "MPI operation failed"); }
void Setting(const char* name, const char* value) {
#if defined(_WIN32)
  Check(_putenv_s(name, value ? value : "") == 0, "environment update failed");
#else
  Check((value ? setenv(name, value, 1) : unsetenv(name)) == 0, "environment update failed");
#endif
}
Json Configure() {
  Json flags;
  for (const auto* key : {"SAM_ZN_OWNER_SVD", "SAM_ZN_SELECTIVE_SVD", "SAM_LOCAL_CORE_SVD",
       "SAM_ZN_SVD_COMPACT_WIDTH", "SAM_ZN_SVD_BOUNDARY_REFINE", "SAM_ZN_SVD_CHECKED_NO_FALLBACK"}) {
    Setting(key, "0"); flags[key] = "0";
  }
  for (const auto* key : {"SAM_ZN_PARTIAL_SVD", "SAM_ZN_SVD_EARLY_EXIT", "SAM_ZN_SVD_REUSE",
       "SAM_ZN_SVD_BOUNDED_RETRY", "SAM_ZN_SVD_CUTOFF_MILLI", "SAM_ZN_BOUNDARY_CERT",
       "SAM_ZN_SVD_ROW_CACHE", "SAM_ZN_SVD_ADJOINT_CACHE", "SAM_ZN_SPLIT_FROM_GROUP",
       "SAM_ZN_PARTIAL_TRACE", "SAM_ZN_COMM_PROFILE", "SAM_ZN_GROUP_TRACE"}) {
    Setting(key, "1"); flags[key] = "1";
  }
  for (const auto& item : std::vector<std::pair<const char*, std::string>>{
       {"SAM_ZN_SECTOR_BALANCE", "completion"}, {"SAM_ZN_SECTOR_GROUPS", "2"},
       {"SAM_ZN_COMPLETE_CORE_GRID", "inherit"}, {"SAM_ZN_SECTOR_GRID", "auto"},
       {"SAM_ZN_SECTOR_NODE_MAX_BYTES", std::to_string(kNodeLimit)}}) {
    Setting(item.first, item.second.c_str()); flags[item.first] = item.second;
  }
  Setting("SAM_ZN_SECTOR_NODE_RANKS", nullptr);
  Setting("SAM_ZN_SECTOR_GRID_MAX_BYTES", nullptr);
  return flags;
}
Json GatherJson(const Json& local, MPI_Comm comm) {
  const auto encoded = local.dump();
  constexpr int bound = 16 * 1024 * 1024;
  Check(encoded.size() < Size(bound), "encoded evidence exceeds bounded transport");
  int ranks = 0; Mpi(MPI_Comm_size(comm, &ranks));
  const int length = static_cast<int>(encoded.size());
  std::vector<int> lengths(ranks), offsets(ranks);
  Mpi(MPI_Allgather(&length, 1, MPI_INT, lengths.data(), 1, MPI_INT, comm));
  int total = 0;
  for (int i = 0; i < ranks; ++i) {
    Check(lengths[i] > 0 && lengths[i] < bound && total <= INT_MAX - lengths[i], "invalid evidence extent");
    offsets[i] = total; total += lengths[i];
  }
  std::string all(static_cast<Size>(total), '\0');
  Mpi(MPI_Allgatherv(encoded.data(), length, MPI_CHAR, all.data(), lengths.data(), offsets.data(), MPI_CHAR, comm));
  Json result = Json::array();
  for (int i = 0; i < ranks; ++i) result.push_back(Json::parse(all.substr(offsets[i], lengths[i])));
  return result;
}
Json OnWorld(const std::function<Json(const Session&)>& run) {
  auto ledger = sam::local::MemoryLedger::Create({512 * kMiB, 512 * kMiB, kRankLimit});
  Json result;
  {
    Sizes order(kRanks); std::iota(order.rbegin(), order.rend(), Size{0});
    auto assembly = native::BuildScalapackNativeGemmForAssembly(MPI_COMM_WORLD, {2, 4}, order, ledger, kMiB);
    auto session = assembly.TakeBackend();
    try { result = run(session); }
    catch (const std::exception& error) { Abort(error.what()); }
    catch (...) { Abort("unknown native session failure"); }
    result["parent_grid"] = session.grid();
    result["parent_owner_order"] = session.rank_order();
  }
  Check(!ledger->resident_bytes() && !ledger->workspace_bytes(), "native session leaked ledger charges");
  std::uint64_t peak = ledger->peak_total_bytes();
  Mpi(MPI_Allreduce(MPI_IN_PLACE, &peak, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD));
  Check(peak <= kRankLimit, "native ledger exceeded 1 GiB per rank");
  result["maximum_rank_ledger_peak_bytes"] = peak;
  result["ledger_empty_after_session"] = true;
  return result;
}
Matrix Allocate(const Session& s, Shape shape, Size tile, const std::function<Wide(Size, Size)>& value) {
  auto out = native::experimental::AllocateCollective(s, shape, tile);
  if (out.storage_elements) std::fill_n(out.data, out.storage_elements, native::ScalapackComplex128{});
  LocalEntries(s, out, [&](Size i, Size j, auto& z) {
    const auto v = value(i, j); z = {double(v.real()), double(v.imag())};
  });
  return out;
}
std::vector<Wide> Dense(const Session& parent, const Session* owner, const Matrix& matrix, Shape shape) {
  Check(shape[0] && shape[1] && shape[0] <= 2'000'000 / shape[1], "dense oracle exceeds two million entries");
  const Size count = shape[0] * shape[1];
  std::vector<double> packed(3 * count);
  if (owner) {
    Check(matrix.shape == shape, "factor dimensions disagree with analytic reference");
    LocalEntries(*owner, matrix, [&](Size i, Size j, const auto& z) {
      const auto at = 3 * (i + shape[0] * j);
      packed[at] = z.real; packed[at + 1] = z.imag; packed[at + 2] = 1.;
    });
  } else Check(matrix.shape == Shape{} && !matrix.lifetime && !matrix.data, "nonowner retained factor storage");
  Mpi(MPI_Allreduce(MPI_IN_PLACE, packed.data(), int(packed.size()), MPI_DOUBLE, MPI_SUM, parent.borrowed_communicator()));
  std::vector<Wide> values(count);
  for (Size i = 0; i < count; ++i) {
    Check(packed[3 * i + 2] == 1. && std::isfinite(packed[3 * i]) && std::isfinite(packed[3 * i + 1]),
          "dense oracle element has missing/duplicate/nonfinite ownership");
    values[i] = {packed[3 * i], packed[3 * i + 1]};
  }
  return values;
}
Json GemmEvidence(const Session& s, const native::NativeGemmStatistics& g) {
  for (const auto t : {g.preparation_seconds, g.protocol_seconds, g.finite_seconds, g.library_seconds})
    Check(std::isfinite(t) && t >= 0., "invalid observed GEMM time");
  Check(g.calls && g.preparations && g.batches, "real native GEMM path not observed");
  return {{"calls", g.calls}, {"preparations", g.preparations}, {"batches", g.batches},
          {"left_operation", std::string(1, g.left_operation)}, {"right_operation", std::string(1, g.right_operation)},
          {"tiles", {g.left_tile, g.right_tile, g.output_tile}}, {"grid", s.grid()},
          {"rank_local_library_seconds", g.library_seconds}, {"rank_local_finite_seconds", g.finite_seconds}};
}
TraceCapture::TraceCapture() {
  file_ = std::tmpfile();
  if (!file_) throw std::runtime_error("cannot create bounded trace backing");
  std::fflush(stderr);
  saved_ = SAM_COMPAT_DUP(SAM_COMPAT_FILENO(stderr));
  if (saved_ < 0 || SAM_COMPAT_DUP2(SAM_COMPAT_FILENO(file_), SAM_COMPAT_FILENO(stderr)) < 0) {
    Restore(); std::fclose(file_); file_ = nullptr;
    throw std::runtime_error("cannot capture native diagnostic stream");
  }
}
void TraceCapture::Restore() noexcept {
  if (saved_ >= 0) {
    std::fflush(stderr);
    if (SAM_COMPAT_DUP2(saved_, SAM_COMPAT_FILENO(stderr)) < 0) std::abort();
    (void)SAM_COMPAT_CLOSE(saved_); saved_ = -1;
  }
}
TraceCapture::~TraceCapture() noexcept { Restore(); if (file_) std::fclose(file_); }
Json TraceCapture::Finish() {
  Restore();
  Check(file_ && std::fseek(file_, 0, SEEK_END) == 0, "trace backing is not seekable");
  const auto length = std::ftell(file_);
  Check(length >= 0 && length <= 4 * 1024 * 1024, "production diagnostic capture exceeds 4 MiB per rank");
  Check(std::fseek(file_, 0, SEEK_SET) == 0, "cannot rewind trace");
  std::string text(static_cast<Size>(length), '\0');
  Check(std::fread(text.data(), 1, text.size(), file_) == text.size(), "cannot read trace");
  Check(std::fwrite(text.data(), 1, text.size(), stderr) == text.size(), "cannot replay original native trace");
  std::fflush(stderr);
  std::fclose(file_); file_ = nullptr;
  Json events = Json::array();
  std::istringstream lines(text); std::string line;
  while (std::getline(lines, line)) {
    const auto close = line.find(']');
    if (line.rfind("[sam.", 0) || close == std::string::npos) continue;
    Json record{{"event", line.substr(1, close - 1)}, {"raw", line}};
    std::istringstream fields(line.substr(close + 1)); std::string token;
    while (fields >> token) {
      const auto equal = token.find('=');
      if (equal != std::string::npos) record[token.substr(0, equal)] = token.substr(equal + 1);
    }
    events.push_back(std::move(record));
  }
  int rank = 0; Mpi(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
  return GatherJson({{"rank", rank}, {"events", std::move(events)}});
}
Size FieldSize(const Json& event, const char* key) {
  const auto value = event.at(key).get<std::string>();
  Check(!value.empty() && std::all_of(value.begin(), value.end(), [](char c) { return c >= '0' && c <= '9'; }),
        "noninteger native diagnostic field");
  return static_cast<Size>(std::stoull(value));
}
std::vector<Json> Events(const Json& traces, const char* name) {
  std::vector<Json> result;
  for (const auto& rank : traces) for (const auto& event : rank.at("events"))
    if (event.at("event") == name) result.push_back(event);
  return result;
}
}  // namespace optimization_compatibility
