#ifndef SAM_APP_SAM_COLLECTIVE_FILE_IO_H_
#define SAM_APP_SAM_COLLECTIVE_FILE_IO_H_

#include <mpi.h>

#include <cstdint>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

namespace sam::app {

/// Reads one small binary authority on rank 0 and broadcasts identical bytes.
/// All ranks either return the same content or fail at the same collective phase.
/// The optional byte limit is checked before root and receiver allocations.
std::vector<std::uint8_t> ReadAgreedProductBytes(MPI_Comm world,
    const std::string &path,
    sam::benchmark::PerformanceProfileRecorder *performance_profile = nullptr,
    std::size_t maximum_bytes = std::numeric_limits<std::size_t>::max());

/// Text convenience wrapper for ReadAgreedProductBytes.
std::string ReadAgreedProductTextFile(MPI_Comm world,
    const std::string &path,
    sam::benchmark::PerformanceProfileRecorder *performance_profile = nullptr,
    std::size_t maximum_bytes = std::numeric_limits<std::size_t>::max());

}  // namespace sam::app

#endif  // SAM_APP_SAM_COLLECTIVE_FILE_IO_H_
