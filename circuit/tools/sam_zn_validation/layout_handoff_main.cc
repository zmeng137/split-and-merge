#include "layout_handoff.h"
#include "contracts/sha256.h"
#include "sam_lingsheng/thread_policy.h"
#if defined(__linux__)
#include "platform/worker_cpu_affinity.h"
#endif
#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <omp.h>

namespace layout_handoff {
namespace {
// Preserve the accepted native compatibility affinity proof unchanged.
Json Threads(int rank, const sam::lingsheng::ScopedThreadPolicy& policy) {
  Check(omp_get_max_threads() == kThreads && !omp_get_dynamic() && policy.applied_threads() == kThreads,
        "requires actual KML/OpenMP T4 without dynamic teams");
  Sizes cpus;
  std::vector<std::string> cores;
#if defined(__linux__)
  for (const auto& mask : native::ObserveOpenmpCpuMasks(kThreads)) {
    Check(mask.size() == 1, "each OpenMP worker requires an actual singleton CPU affinity mask");
    cpus.push_back(mask.front());
    std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(mask.front()) + "/topology/thread_siblings_list");
    std::string siblings;
    Check(bool(file >> siblings) && !siblings.empty(), "physical core identity unavailable");
    cores.push_back(siblings);
  }
#else
  Abort("native CPU affinity verification requires Linux; host build is compile-only");
#endif
  Check(cpus.size() == kThreads && std::set<Size>(cpus.begin(), cpus.end()).size() == kThreads &&
        std::set<std::string>(cores.begin(), cores.end()).size() == kThreads, "rank workers share a CPU/core");
  MPI_Comm node = MPI_COMM_NULL;
  Mpi(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node));
  int node_ranks = 0, leader = rank;
  Mpi(MPI_Comm_size(node, &node_ranks));
  Mpi(MPI_Allreduce(MPI_IN_PLACE, &leader, 1, MPI_INT, MPI_MIN, node));
  Mpi(MPI_Comm_free(&node));
  Check(node_ranks == 4 && leader == rank / 4 * 4, "requires two actual nodes with four contiguous ranks each");
  char hostname[MPI_MAX_PROCESSOR_NAME]{}; int length = 0;
  Mpi(MPI_Get_processor_name(hostname, &length));
  auto evidence = GatherJson({{"rank", rank}, {"hostname", std::string(hostname, length)},
      {"node_leader", leader}, {"node_ranks", node_ranks}, {"omp_cpus", cpus},
      {"physical_cores", cores}, {"applied_threads", policy.applied_threads()}});
  std::map<int, std::set<std::string>> node_cores;
  std::set<std::string> hosts;
  for (Size i = 0; i < evidence.size(); ++i) {
    const auto& e = evidence[i];
    Check(e.at("rank") == i && e.at("applied_threads") == kThreads, "missing/mismatched rank thread evidence");
    hosts.insert(e.at("hostname").get<std::string>());
    auto& owned = node_cores[e.at("node_leader").get<int>()];
    for (const auto& core : e.at("physical_cores"))
      Check(owned.insert(core.get<std::string>()).second, "rank CPU allocations overlap on a node");
  }
  Check(hosts.size() == 2 && node_cores.size() == 2, "requires two distinct physical hostnames");
  for (const auto& node_entry : node_cores) Check(node_entry.second.size() == 16, "node does not use exactly 16 physical CPUs");
  std::printf("SAM_OPT_COMPAT_THREADS rank=%d kml_threads=%d omp_cpus=%zu,%zu,%zu,%zu\n",
              rank, kThreads, cpus[0], cpus[1], cpus[2], cpus[3]);
  std::fflush(stdout);
  return evidence;
}
}  // namespace
}  // namespace layout_handoff


int main(int argc, char** argv) {
  using namespace layout_handoff;
  int provided = 0;
  if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS) return 2;
  try {
    int rank = 0, ranks = 0, wide_bytes = 0;
    Mpi(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    Mpi(MPI_Comm_size(MPI_COMM_WORLD, &ranks));
    Mpi(MPI_Type_size(MPI_LONG_DOUBLE, &wide_bytes));
    Check(provided >= MPI_THREAD_FUNNELED && ranks == kRanks && wide_bytes == int(sizeof(long double)),
          "requires WORLD8 MPI_THREAD_FUNNELED and matching long-double MPI ABI");
    Check(argc >= 3 && std::string(argv[1]) == "--case", "usage: --case columns|runtime");
    const std::string selected(argv[2]);
    ExportIdentity identity;
    if (selected == "runtime") {
      Check(argc == 11 && std::string(argv[3]) == "--output-dir" && std::string(argv[5]) == "--source-commit" &&
            std::string(argv[7]) == "--source-sha256" && std::string(argv[9]) == "--executable-sha256",
            "runtime requires --output-dir DIR --source-commit HASH --source-sha256 SHA --executable-sha256 SHA");
      identity = {argv[4], argv[6], sam::Sha256Hex(sam::ParseSha256Hex(argv[8])),
                  sam::Sha256Hex(sam::ParseSha256Hex(argv[10]))};
      Check(!identity.root.empty() && !identity.source_commit.empty() && identity.source_commit.size() <= 256,
            "missing output directory or source identity");
    } else Check(selected == "columns" && argc == 3, "usage: --case columns|runtime");
    const Json request = {selected, identity.root.string(), identity.source_commit, identity.source_sha256,
                          identity.executable_sha256};
    for (const auto& value : GatherJson(request)) Check(value == request, "selected case or identity differs across ranks");
    {
      const auto policy = sam::lingsheng::ApplyThreadPolicy(sam::lingsheng::BlasThreadApi::kKml, kThreads);
      auto threads = Threads(rank, *policy);
      auto flags = Configure();
      Setting("SAM_ZN_MERGE_CUT_HANDOFF", "0");
      flags["SAM_ZN_MERGE_CUT_HANDOFF"] = "0";
      Setting("SAM_ZN_CENTER_PARALLEL", "1");
      flags["SAM_ZN_CENTER_PARALLEL"] = "1";
      auto result = selected == "columns" ? Columns() : Runtime(identity);
      Check(policy->applied_threads() == kThreads && omp_get_max_threads() == kThreads && !omp_get_dynamic(),
            "actual KML/OpenMP setting changed during handoff case");
      result["case"] = selected; result["status"] = "PASS"; result["ranks"] = ranks; result["threads"] = kThreads;
      result["mpi_thread_level"] = provided; result["thread_evidence"] = std::move(threads);
      result["flags"] = std::move(flags); result["tolerance"] = kTolerance;
      result["flags_scope"] = "case defaults; explicit case/subcase flag_overrides take precedence";
      result["rank_ledger_limit_bytes"] = kRankLimit; result["node_ledger_allowance_bytes"] = kNodeLimit;
      result["memory_status"] = "NOT_VERIFIED";
      if (!rank) std::cout << "SAM_OPT_COMPAT_RESULT " << result.dump() << '\n' << std::flush;
      Check(bool(std::cout), "cannot write unique handoff result");
    }
    Mpi(MPI_Finalize());
    return 0;
  } catch (const std::exception& error) { Abort(error.what()); }
  catch (...) { Abort("unknown layout handoff failure"); }
}
