#include "benchmark/profiled_external_call.h"
#include "platform/shared_filesystem_qualification.h"

#include "contracts/sha256.h"
#include "local/local_errors.h"
#include "platform/mpi_distributed_checkpoint_io.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sam::platform {
namespace {


constexpr std::size_t kQualifiedNodeCount = 2;
constexpr std::size_t kBytesPerRank = 8;


void RequireMpi(int result, const char *site) {
  if (result == MPI_SUCCESS) return;
  char text[MPI_MAX_ERROR_STRING]{};
  int length = 0;
  sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kErrorString,
        sam::benchmark::ProfileSourceSite::kSharedFilesystemQualification,
        [&]() noexcept { return MPI_Error_string(result, text, &length); });
  throw std::runtime_error(std::string(site) + ": " +
                           std::string(text, static_cast<std::size_t>(length)));
}

bool IsExactPlacement(
    const sam::distributed::ProcessGroupPlacement &placement,
    int world_size, SharedFilesystemQualificationTopology topology) {
  const auto rank_count = static_cast<std::size_t>(world_size);
  if (world_size <= 0 || topology.node_count == 0 || topology.ranks_per_node == 0 ||
      rank_count / topology.ranks_per_node != topology.node_count ||
      rank_count % topology.ranks_per_node != 0 ||
      placement.ranks().size() != rank_count) {
    return false;
  }
  std::vector<bool> seen(rank_count, false);
  std::map<std::string, std::size_t> ranks_by_node;
  for (std::size_t logical_rank = 0; logical_rank < placement.ranks().size();
       ++logical_rank) {
    const auto &rank = placement.ranks()[logical_rank];
    if (rank.logical_rank() != logical_rank ||
        rank.world_rank() >= rank_count ||
        seen[rank.world_rank()] || rank.node_id().empty()) {
      return false;
    }
    seen[rank.world_rank()] = true;
    ++ranks_by_node[rank.node_id()];
  }
  return std::all_of(seen.begin(), seen.end(), [](bool value) {
           return value;
         }) &&
         ranks_by_node.size() == topology.node_count &&
         std::all_of(ranks_by_node.begin(), ranks_by_node.end(),
                     [&](const auto &entry) { return entry.second == topology.ranks_per_node; });
}

void RequireCollectiveAgreement(MPI_Comm world, bool local_condition,
                                const char *message) {
  int local = local_condition ? 1 : 0;
  int all = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kSharedFilesystemQualification,
        [&]() noexcept { return MPI_Allreduce(&local, &all, 1, MPI_INT, MPI_MIN, world); }),
             "MPI_Allreduce(shared filesystem qualification)");
  if (all != 1) throw sam::local::LocalInputError(message);
}

template <typename Step>
void RunAllRankPhase(MPI_Comm world, Step step, const char *message) {
  bool local_succeeded = true;
  try {
    step();
  } catch (const std::exception &) {
    local_succeeded = false;
  }
  RequireCollectiveAgreement(world, local_succeeded, message);
}

template <typename Step>
void RunRootStep(MPI_Comm world, int world_rank, int root_world_rank,
                 Step step, const char *message) {
  int succeeded = 1;
  if (world_rank == root_world_rank) {
    try {
      step();
    } catch (const std::exception &) {
      succeeded = 0;
    }
  }
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBcast,
        sam::benchmark::ProfileSourceSite::kSharedFilesystemQualification,
        [&]() noexcept { return MPI_Bcast(&succeeded, 1, MPI_INT, root_world_rank, world); }),
             "MPI_Bcast(shared filesystem qualification)");
  if (succeeded != 1) throw std::runtime_error(message);
}

std::string RequireExactFinalPath(MPI_Comm world, int world_rank,
                                  int root_world_rank,
                                  const std::filesystem::path &final_path) {
  std::string local_path;
  bool local_valid = false;
  try {
    local_path = final_path.lexically_normal().string();
    local_valid = !local_path.empty();
  } catch (const std::exception &) {
    local_valid = false;
  }
  RequireCollectiveAgreement(world, local_valid,
                             "shared filesystem final path is invalid");

  const auto local_size = static_cast<std::uint64_t>(local_path.size());
  std::uint64_t minimum_size = 0;
  std::uint64_t maximum_size = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kSharedFilesystemQualification,
        [&]() noexcept { return MPI_Allreduce(&local_size, &minimum_size, 1, MPI_UINT64_T,
                           MPI_MIN, world); }),
             "MPI_Allreduce(shared filesystem path size minimum)");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kSharedFilesystemQualification,
        [&]() noexcept { return MPI_Allreduce(&local_size, &maximum_size, 1, MPI_UINT64_T,
                           MPI_MAX, world); }),
             "MPI_Allreduce(shared filesystem path size maximum)");
  if (minimum_size != maximum_size ||
      maximum_size > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
    throw sam::local::LocalInputError(
        "shared filesystem final paths disagree across ranks");
  }
  std::vector<char> root_path(static_cast<std::size_t>(maximum_size));
  if (world_rank == root_world_rank) {
    std::memcpy(root_path.data(), local_path.data(), root_path.size());
  }
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBcast,
        sam::benchmark::ProfileSourceSite::kSharedFilesystemQualification,
        [&]() noexcept { return MPI_Bcast(root_path.data(), static_cast<int>(root_path.size()),
                       MPI_CHAR, root_world_rank, world); }),
             "MPI_Bcast(shared filesystem final path)");
  const std::string agreed_path(root_path.begin(), root_path.end());
  RequireCollectiveAgreement(world, local_path == agreed_path,
                             "shared filesystem final paths disagree across ranks");
  return agreed_path;
}

std::array<std::byte, kBytesPerRank> PayloadFor(std::size_t logical_rank) {
  std::array<std::byte, kBytesPerRank> payload{};
  for (std::size_t index = 0; index < payload.size(); ++index) {
    payload[index] =
        static_cast<std::byte>(logical_rank * kBytesPerRank + index);
  }
  return payload;
}

std::vector<std::byte> ExpectedPayload(std::size_t rank_count) {
  std::vector<std::byte> payload(rank_count * kBytesPerRank);
  for (std::size_t logical_rank = 0; logical_rank < rank_count;
       ++logical_rank) {
    const auto local = PayloadFor(logical_rank);
    std::copy(local.begin(), local.end(),
              payload.begin() + logical_rank * kBytesPerRank);
  }
  return payload;
}

std::string CanonicalEvidenceDocument(std::uint64_t request_identity,
                                      std::uint64_t placement_fingerprint,
                                      const std::string &payload_sha256,
                                      std::uint64_t published_length,
                                      bool all_rank_readback,
                                      bool checkpoint_publish_resume,
                                      CheckpointPayloadBackend payload_backend) {
  std::ostringstream document;
  document.imbue(std::locale::classic());
  const bool posix = payload_backend == CheckpointPayloadBackend::kPosix;
  document << "schema=sam.platform.shared_filesystem_qualification."
           << (posix ? "v2" : "v1") << ";\n";
  document << "request_identity=" << request_identity << ";\n";
  document << "placement_fingerprint=" << placement_fingerprint << ";\n";
  document << "payload_sha256=" << payload_sha256 << ";\n";
  document << "published_length=" << published_length << ";\n";
  document << "mpi_file_sync=" << (posix ? "false" : "true") << ";\n";
  if (posix) {
    document << "payload_backend=posix;\n";
    document << "posix_payload_fsync=true;\n";
  }
  document << "rename_noreplace=true;\n";
  document << "file_fsync=true;\n";
  document << "directory_fsync=true;\n";
  document << "all_rank_readback="
           << (all_rank_readback ? "true" : "false") << ";\n";
  document << "checkpoint_publish_resume="
           << (checkpoint_publish_resume ? "true" : "false") << ";\n";
  return document.str();
}

}  // namespace

CompleteProductPlatformSharedFilesystemInput QualifySharedFilesystem(
    MPI_Comm world, const sam::distributed::ProcessGroupPlacement &placement,
    const std::filesystem::path &final_path,
    std::size_t maximum_mpi_byte_count) {
  return QualifySharedFilesystem(world, placement, final_path,
      maximum_mpi_byte_count, {kQualifiedNodeCount, 2});
}

CompleteProductPlatformSharedFilesystemInput QualifySharedFilesystem(
    MPI_Comm world, const sam::distributed::ProcessGroupPlacement &placement,
    const std::filesystem::path &final_path,
    std::size_t maximum_mpi_byte_count,
    SharedFilesystemQualificationTopology topology,
    CheckpointPayloadBackend payload_backend) {
  int world_rank = 0;
  int world_size = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommRank,
        sam::benchmark::ProfileSourceSite::kSharedFilesystemQualification,
        [&]() noexcept { return MPI_Comm_rank(world, &world_rank); }),
             "MPI_Comm_rank(shared filesystem qualification)");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSize,
        sam::benchmark::ProfileSourceSite::kSharedFilesystemQualification,
        [&]() noexcept { return MPI_Comm_size(world, &world_size); }),
             "MPI_Comm_size(shared filesystem qualification)");
  RequireCollectiveAgreement(
      world,
      IsExactPlacement(placement, world_size, topology) &&
          static_cast<std::size_t>(world_size) <=
              std::numeric_limits<std::size_t>::max() / kBytesPerRank &&
          maximum_mpi_byte_count != 0 &&
          maximum_mpi_byte_count <=
              static_cast<std::size_t>(std::numeric_limits<int>::max()),
      "shared filesystem qualification requires the exact requested topology "
      "communicator and placement");

  const int root_world_rank =
      static_cast<int>(placement.ranks().front().world_rank());
  const std::string agreed_final_path =
      RequireExactFinalPath(world, world_rank, root_world_rank, final_path);
  const auto rank_count = static_cast<std::size_t>(world_size);
  const auto payload_bytes = rank_count * kBytesPerRank;
  std::size_t logical_rank = rank_count;
  for (const auto &rank : placement.ranks()) {
    if (rank.world_rank() == static_cast<std::size_t>(world_rank)) {
      logical_rank = rank.logical_rank();
      break;
    }
  }
  RequireCollectiveAgreement(
      world, logical_rank != rank_count,
      "shared filesystem placement omits a world rank");

  std::unique_ptr<sam::distributed::DistributedCheckpointIo> io;
  try {
    io = BuildMpiDistributedCheckpointIo(world, placement, agreed_final_path,
                                         maximum_mpi_byte_count, nullptr, payload_backend);
    RequireCollectiveAgreement(
        world, io != nullptr &&
                   io->SupportsExclusiveTempNoReplaceAndDirectorySync(),
        "shared filesystem checkpoint durability is unavailable");

    const auto expected = ExpectedPayload(rank_count);
    const auto local = PayloadFor(logical_rank);
    const auto request_identity = io->request_identity();
    RunRootStep(world, world_rank, root_world_rank,
                [&] {
                  io->CreateExclusiveTemporary(request_identity,
                                                payload_bytes);
                },
                "shared filesystem temporary creation failed");
    RunAllRankPhase(world, [&] { io->OpenTemporaryForPayloadWrites(); },
                    "shared filesystem temporary payload open failed");
    RunAllRankPhase(
        world,
        [&] {
          io->WriteExactAt(kBytesPerRank * logical_rank, local.data(),
                           local.size());
        },
        "shared filesystem temporary payload write failed");
    RunAllRankPhase(world, [&] { io->SyncAndClosePayloadWrites(); },
                    "shared filesystem payload sync failed");

    RunAllRankPhase(
        world,
        [&] {
          std::vector<std::byte> readback(payload_bytes);
          io->OpenTemporaryForReadback();
          bool matches = false;
          try {
            io->ReadExactAt(0, readback.data(), readback.size());
            matches = io->TemporaryLength() == payload_bytes &&
                      readback == expected;
          } catch (...) {
            io->CloseReadback();
            throw;
          }
          io->CloseReadback();
          if (!matches) {
            throw std::runtime_error("temporary checkpoint readback mismatch");
          }
        },
        "shared filesystem all-rank temporary readback failed");
    const bool all_rank_readback = true;

    RunRootStep(world, world_rank, root_world_rank,
                [&] {
                  io->OpenTemporaryForTrailerWrite();
                  io->SyncAndCloseTrailerWrite();
                },
                "shared filesystem file fsync failed");
    RunRootStep(world, world_rank, root_world_rank,
                [&] { io->PublishNoReplace(); },
                "shared filesystem no-replace publication failed");
    RunRootStep(world, world_rank, root_world_rank,
                [&] { io->SyncParentDirectory(); },
                "shared filesystem directory fsync failed");

    std::uint64_t published_length = 0;
    RunAllRankPhase(
        world,
        [&] {
          std::vector<std::byte> published(payload_bytes);
          io->OpenPublishedForReadback();
          bool matches = false;
          try {
            io->ReadPublishedExactAt(0, published.data(), published.size());
            published_length = io->PublishedLength();
            matches = published_length == payload_bytes &&
                      published == expected;
          } catch (...) {
            io->ClosePublishedReadback();
            throw;
          }
          io->ClosePublishedReadback();
          if (!matches) {
            throw std::runtime_error("published checkpoint readback mismatch");
          }
        },
        "shared filesystem all-rank published readback failed");
    const bool checkpoint_publish_resume = true;

    const auto payload_sha256 = sam::Sha256Hex(sam::ComputeSha256(
        reinterpret_cast<const std::uint8_t *>(expected.data()), expected.size()));
    const auto canonical = CanonicalEvidenceDocument(
        request_identity, placement.fingerprint(), payload_sha256,
        published_length, all_rank_readback, checkpoint_publish_resume, payload_backend);
    const auto evidence_sha256 = sam::Sha256Hex(sam::ComputeSha256(
        reinterpret_cast<const std::uint8_t *>(canonical.data()), canonical.size()));
    return {rank_count,
            topology.node_count,
            payload_backend == CheckpointPayloadBackend::kMpiIo,
            true,
            true,
            true,
            all_rank_readback,
            checkpoint_publish_resume,
            evidence_sha256,
            payload_backend == CheckpointPayloadBackend::kPosix ? "posix" : "mpi-io",
            payload_backend == CheckpointPayloadBackend::kPosix};
  } catch (...) {
    if (io != nullptr) io->CleanupTemporaryNoThrow();
    throw;
  }
}

}  // namespace sam::platform
