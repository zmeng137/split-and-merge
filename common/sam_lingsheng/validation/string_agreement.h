#pragma once

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string_view>

namespace sam::lingsheng::validation {

// Compare exact bytes with rank zero without gathering a world-sized buffer.
inline bool AllRanksEqualStrings(MPI_Comm world, std::string_view local) {
  constexpr std::size_t kChunkBytes = 64U * 1024U;
  int rank = -1;
  if (MPI_Comm_rank(world, &rank) != MPI_SUCCESS)
    throw std::runtime_error("MPI_Comm_rank(string agreement) failed");
  std::uint64_t root_size = rank == 0 ? static_cast<std::uint64_t>(local.size()) : 0;
  if (MPI_Bcast(&root_size, 1, MPI_UINT64_T, 0, world) != MPI_SUCCESS)
    throw std::runtime_error("MPI_Bcast(string agreement length) failed");

  bool equal = root_size == static_cast<std::uint64_t>(local.size());
  std::array<char, kChunkBytes> chunk{};
  for (std::uint64_t offset = 0; offset < root_size;) {
    const auto count = static_cast<int>(std::min<std::uint64_t>(kChunkBytes, root_size - offset));
    if (rank == 0)
      std::memcpy(chunk.data(), local.data() + static_cast<std::size_t>(offset),
                  static_cast<std::size_t>(count));
    if (MPI_Bcast(chunk.data(), count, MPI_BYTE, 0, world) != MPI_SUCCESS)
      throw std::runtime_error("MPI_Bcast(string agreement bytes) failed");
    if (equal && std::memcmp(chunk.data(), local.data() + static_cast<std::size_t>(offset),
                             static_cast<std::size_t>(count)) != 0)
      equal = false;
    offset += static_cast<std::uint64_t>(count);
  }
  const int local_equal = equal ? 1 : 0;
  int all_equal = 0;
  if (MPI_Allreduce(&local_equal, &all_equal, 1, MPI_INT, MPI_MIN, world) != MPI_SUCCESS)
    throw std::runtime_error("MPI_Allreduce(string agreement) failed");
  return all_equal != 0;
}

}  // namespace sam::lingsheng::validation
