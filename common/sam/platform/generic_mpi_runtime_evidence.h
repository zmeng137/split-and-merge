#ifndef SAM_PLATFORM_GENERIC_MPI_RUNTIME_EVIDENCE_H_
#define SAM_PLATFORM_GENERIC_MPI_RUNTIME_EVIDENCE_H_

#include "contracts/sam_types.h"

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace sam::platform {

/// Runtime ABI facts that must agree with one generic MPI qualification proof.
struct GenericMpiRuntimeEvidence {
  std::string compiler_id;
  std::string mpi_library;
  std::string blas_lapack;
  std::string scalapack_abi;
  std::size_t complex128_bytes;
  std::size_t complex128_alignment;
};

/// Reads the compiler/MPI/math/scalar ABI facts of this exact process image.
GenericMpiRuntimeEvidence ReadGenericMpiRuntimeEvidence(
    sam::benchmark::PerformanceProfileRecorder *performance_profile = nullptr);

/// Deterministic byte digest used to bind the complete occurrence proof file.
std::uint64_t DigestGenericQualificationBytes(std::string_view bytes) noexcept;

}  // namespace sam::platform

#endif  // SAM_PLATFORM_GENERIC_MPI_RUNTIME_EVIDENCE_H_
