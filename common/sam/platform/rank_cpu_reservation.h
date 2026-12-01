#ifndef SAM_PLATFORM_RANK_CPU_RESERVATION_H_
#define SAM_PLATFORM_RANK_CPU_RESERVATION_H_

#include <algorithm>
#include <cstddef>
#include <optional>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#if defined(_OPENMP)
#include <omp.h>
#endif
#endif

namespace sam::platform {

/// Read the rank CPU reservation, distinct from one bound OpenMP thread.
/// With binding active, the runtime's places retain the CPU set inherited at
/// OpenMP startup even when the caller is pinned to one place. Read that live
/// runtime state, never an environment string. The caller mask must remain a
/// subset; launch/context validation still checks the exact rank allocation.
/// Without active places, preserve the ordinary sched_getaffinity behavior.
inline std::optional<std::vector<std::size_t>> DiscoverRankCpuReservation() {
#if defined(__linux__)
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
    return std::nullopt;
  }
  std::vector<std::size_t> current;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (CPU_ISSET(cpu, &allowed)) current.push_back(static_cast<std::size_t>(cpu));
  }
  if (current.empty()) return std::nullopt;
#if defined(_OPENMP)
  if (omp_get_proc_bind() == omp_proc_bind_false) return current;
  const int places = omp_get_num_places();
  if (places <= 0) return current;
  std::vector<std::size_t> reservation;
  for (int place = 0; place < places; ++place) {
    const int count = omp_get_place_num_procs(place);
    if (count <= 0 || count > CPU_SETSIZE) return std::nullopt;
    std::vector<int> cpus(static_cast<std::size_t>(count));
    omp_get_place_proc_ids(place, cpus.data());
    for (const int cpu : cpus) {
      if (cpu < 0 || cpu >= CPU_SETSIZE) return std::nullopt;
      reservation.push_back(static_cast<std::size_t>(cpu));
    }
  }
  std::sort(reservation.begin(), reservation.end());
  reservation.erase(std::unique(reservation.begin(), reservation.end()),
                    reservation.end());
  if (reservation.empty() ||
      !std::includes(reservation.begin(), reservation.end(),
                     current.begin(), current.end())) {
    return std::nullopt;
  }
  return reservation;
#else
  return current;
#endif
#else
  return std::nullopt;
#endif
}

}  // namespace sam::platform

#endif
