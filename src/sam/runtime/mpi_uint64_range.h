#ifndef SAM_PLATFORM_MPI_UINT64_RANGE_H_
#define SAM_PLATFORM_MPI_UINT64_RANGE_H_

#include <mpi.h>

#include <array>
#include <cstdint>

namespace sam::platform {

/** Compute an exact unsigned range with one native collective and 16 bytes.
 * Bitwise complement reverses uint64 ordering, including zero and UINT64_MAX.
 * Callers retain their existing MPI error policy and profiling scope. Outputs
 * are written only on success; no allocation or numerical tensor data is used.
 */
inline int AllreduceUint64Range(MPI_Comm communicator, std::uint64_t value,
                                std::uint64_t *minimum,
                                std::uint64_t *maximum) noexcept {
  const std::array<std::uint64_t, 2> local{value, ~value};
  std::array<std::uint64_t, 2> reduced{};
  const int status = MPI_Allreduce(local.data(), reduced.data(), 2,
                                   MPI_UINT64_T, MPI_MIN, communicator);
  if (status == MPI_SUCCESS) {
    *minimum = reduced[0];
    *maximum = ~reduced[1];
  }
  return status;
}

}  // namespace sam::platform

#endif  // SAM_PLATFORM_MPI_UINT64_RANGE_H_
