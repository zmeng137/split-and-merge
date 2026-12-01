#include "app/sam_collective_file_io.h"

#include "benchmark/profiled_external_call.h"
#include "local/local_errors.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <new>
#include <stdexcept>

namespace sam::app {
namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void RequireMpi(const int status, const char *message) {
  if (status != MPI_SUCCESS) throw sam::local::InternalFault(message);
}

std::uint64_t PathIdentity(const std::string &path) noexcept {
  std::uint64_t hash = kFnvOffset;
  for (const unsigned char byte : path) hash = (hash ^ byte) * kFnvPrime;
  return hash;
}

std::vector<std::uint8_t> ReadFileOnRoot(const std::string &path,
                                         const int rank, std::size_t maximum_bytes) {
  if (rank != 0) return {};
  std::ifstream input(path, std::ios::binary);
  if (!input) throw sam::local::LocalInputError("product input file is missing");
  input.seekg(0, std::ios::end);
  const auto end = input.tellg();
  if (end < 0 || static_cast<unsigned long long>(end) >
                     std::numeric_limits<std::size_t>::max() ||
      static_cast<unsigned long long>(end) > maximum_bytes) {
    throw sam::local::ResourceLimit("product input file is too large");
  }
  std::vector<std::uint8_t> result(static_cast<std::size_t>(end));
  input.seekg(0, std::ios::beg);
  if (!result.empty()) {
    input.read(reinterpret_cast<char *>(result.data()),
               static_cast<std::streamsize>(result.size()));
  }
  if (!input) throw sam::local::LocalInputError("product input file read failed");
  return result;
}

}  // namespace

std::vector<std::uint8_t> ReadAgreedProductBytes(MPI_Comm world,
    const std::string &path,
    sam::benchmark::PerformanceProfileRecorder *performance_profile,
    std::size_t maximum_bytes) {
  int rank = 0;
  auto invoke = [&](const sam::benchmark::NativeMpiOperation operation,
                    const sam::benchmark::LogicalPayloadBytes bytes,
                    auto &&call) {
    return sam::benchmark::InvokeSamMpiCall(
        performance_profile, operation,
        sam::benchmark::ProfileSourceSite::kCollectiveFileIo, bytes,
        std::forward<decltype(call)>(call));
  };
  const auto no_payload = sam::benchmark::LogicalPayloadBytes{
      sam::benchmark::LogicalPayloadState::kObserved, 0, 0,
      sam::benchmark::UnavailableReason::kNotApplicable};
  RequireMpi(invoke(sam::benchmark::NativeMpiOperation::kCommRank, no_payload,
                    [&] { return MPI_Comm_rank(world, &rank); }),
             "MPI_Comm_rank(product input) failed");
  const std::uint64_t local_path_identity = PathIdentity(path);
  std::uint64_t minimum_path_identity = 0;
  std::uint64_t maximum_path_identity = 0;
  const auto word_payload = sam::benchmark::LogicalPayloadBytes{
      sam::benchmark::LogicalPayloadState::kObserved, sizeof(std::uint64_t),
      sizeof(std::uint64_t), sam::benchmark::UnavailableReason::kNotApplicable};
  RequireMpi(invoke(sam::benchmark::NativeMpiOperation::kAllreduce, word_payload,
                    [&] { return MPI_Allreduce(&local_path_identity, &minimum_path_identity, 1,
                           MPI_UINT64_T, MPI_MIN, world); }),
             "MPI_Allreduce(product path minimum) failed");
  RequireMpi(invoke(sam::benchmark::NativeMpiOperation::kAllreduce, word_payload,
                    [&] { return MPI_Allreduce(&local_path_identity, &maximum_path_identity, 1,
                           MPI_UINT64_T, MPI_MAX, world); }),
             "MPI_Allreduce(product path maximum) failed");
  if (minimum_path_identity != maximum_path_identity) {
    throw sam::local::LocalInputError(
        "product input path differs across ranks");
  }
  std::vector<std::uint8_t> bytes;
  int local_status = 0;
  try {
    bytes = ReadFileOnRoot(path, rank, maximum_bytes);
  } catch (const std::bad_alloc &) {
    local_status = 1;
  } catch (const sam::local::ResourceLimit &) {
    local_status = 1;
  } catch (...) {
    local_status = 2;
  }
  int global_status = 0;
  const auto status_payload = sam::benchmark::LogicalPayloadBytes{
      sam::benchmark::LogicalPayloadState::kObserved, sizeof(int), sizeof(int),
      sam::benchmark::UnavailableReason::kNotApplicable};
  RequireMpi(invoke(sam::benchmark::NativeMpiOperation::kAllreduce, status_payload,
                    [&] { return MPI_Allreduce(&local_status, &global_status, 1, MPI_INT, MPI_MAX,
                           world); }),
             "MPI_Allreduce(product input read) failed");
  if (global_status == 1) {
    throw sam::local::ResourceLimit("product input allocation failed");
  }
  if (global_status != 0) {
    throw sam::local::LocalInputError("product input could not be read");
  }

  std::uint64_t size = rank == 0 ? bytes.size() : 0;
  RequireMpi(invoke(sam::benchmark::NativeMpiOperation::kBcast, word_payload,
                    [&] { return MPI_Bcast(&size, 1, MPI_UINT64_T, 0, world); }),
             "MPI_Bcast(product input size) failed");
  local_status = 0;
  if (rank != 0) {
    try {
      if (size > std::numeric_limits<std::size_t>::max() || size > maximum_bytes) {
        throw sam::local::ResourceLimit("product input exceeds native size");
      }
      bytes.resize(static_cast<std::size_t>(size));
    } catch (...) {
      local_status = 1;
    }
  }
  RequireMpi(invoke(sam::benchmark::NativeMpiOperation::kAllreduce, status_payload,
                    [&] { return MPI_Allreduce(&local_status, &global_status, 1, MPI_INT, MPI_MAX,
                           world); }),
             "MPI_Allreduce(product input allocation) failed");
  if (global_status != 0) {
    throw sam::local::ResourceLimit("product input allocation failed");
  }
  std::size_t offset = 0;
  while (offset < bytes.size()) {
    const auto count = static_cast<int>(std::min<std::size_t>(
        bytes.size() - offset,
        static_cast<std::size_t>(std::numeric_limits<int>::max())));
    const auto byte_payload = sam::benchmark::LogicalPayloadBytes{
        sam::benchmark::LogicalPayloadState::kObserved,
        static_cast<std::uint64_t>(count), static_cast<std::uint64_t>(count),
        sam::benchmark::UnavailableReason::kNotApplicable};
    RequireMpi(invoke(sam::benchmark::NativeMpiOperation::kBcast, byte_payload,
                      [&] { return MPI_Bcast(bytes.data() + offset, count, MPI_BYTE, 0, world); }),
               "MPI_Bcast(product input bytes) failed");
    offset += static_cast<std::size_t>(count);
  }
  return bytes;
}

std::string ReadAgreedProductTextFile(MPI_Comm world,
    const std::string &path,
    sam::benchmark::PerformanceProfileRecorder *performance_profile,
    std::size_t maximum_bytes) {
  const auto bytes = ReadAgreedProductBytes(world, path, performance_profile, maximum_bytes);
  std::string text;
  int local_status = 0;
  try {
    text.assign(bytes.begin(), bytes.end());
  } catch (...) {
    local_status = 1;
  }
  int global_status = 0;
  RequireMpi(sam::benchmark::InvokeSamMpiCall(
                 performance_profile,
                 sam::benchmark::NativeMpiOperation::kAllreduce,
                 sam::benchmark::ProfileSourceSite::kCollectiveFileIo,
                 {sam::benchmark::LogicalPayloadState::kObserved, sizeof(int),
                  sizeof(int), sam::benchmark::UnavailableReason::kNotApplicable},
                 [&] { return MPI_Allreduce(&local_status, &global_status, 1,
                                            MPI_INT, MPI_MAX, world); }),
             "MPI_Allreduce(product text allocation) failed");
  if (global_status != 0) {
    throw sam::local::ResourceLimit("product text allocation failed");
  }
  return text;
}

}  // namespace sam::app
