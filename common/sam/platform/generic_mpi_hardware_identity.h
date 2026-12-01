#ifndef SAM_PLATFORM_GENERIC_MPI_HARDWARE_IDENTITY_H_
#define SAM_PLATFORM_GENERIC_MPI_HARDWARE_IDENTITY_H_

#include <string>
#include <string_view>

namespace sam::platform {

/// Computes one architecture-neutral identity from stable first-CPU facts.
/// Dynamic frequency/BogoMIPS fields and repeated per-core rows are excluded.
std::string ComputeGenericMpiHardwareIdentity(
    std::string_view machine, std::string_view cpuinfo);

/// Reads the current Linux machine/cpuinfo using the canonical algorithm.
std::string DiscoverGenericMpiHardwareIdentity();

}  // namespace sam::platform

#endif  // SAM_PLATFORM_GENERIC_MPI_HARDWARE_IDENTITY_H_
