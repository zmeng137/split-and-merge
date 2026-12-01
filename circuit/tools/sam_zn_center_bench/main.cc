#include "harness.h"
#include "sam_lingsheng/thread_policy.h"
#if defined(__linux__)
#include "platform/worker_cpu_affinity.h"
#endif

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <set>

namespace center_bench {
namespace {
Size Positive(const std::string& text, Size max) {
  Check(!text.empty() && text.size() <= 3 &&
        std::all_of(text.begin(), text.end(), [](char c) { return c >= '0' && c <= '9'; }),
        "expected a positive decimal option");
  const auto value = static_cast<Size>(std::stoul(text));
  Check(value && value <= max, "option outside benchmark bound");
  return value;
}

Arguments Parse(int argc, char** argv) {
  Check(argc >= 5 && argc % 2, "usage: --case correctness|performance --threads N [--bond N --outer-left N --outer-right N --tile N]");
  Arguments args;
  std::set<std::string> used;
  for (int i = 1; i < argc; i += 2) {
    const std::string option(argv[i]), value(argv[i + 1]);
    Check(used.insert(option).second, "option supplied twice");
    if (option == "--case") args.mode = value;
    else if (option == "--threads") args.threads = Positive(value, 8);
    else if (option == "--bond") args.bond = Positive(value, 256);
    else if (option == "--outer-left") args.outer_left = Positive(value, 256);
    else if (option == "--outer-right") args.outer_right = Positive(value, 256);
    else if (option == "--tile") args.tile = Positive(value, 64);
    else throw std::invalid_argument("unknown option " + option);
  }
  Check(args.threads && (args.mode == "correctness" || args.mode == "performance"), "required case or thread option missing");
  Check(args.mode != "correctness" || used.size() == 2, "shape options are only valid in performance mode");
  const std::array<std::uint64_t, 6> values{args.mode == "performance", args.threads, args.bond,
      args.outer_left, args.outer_right, args.tile};
  std::array<std::uint64_t, values.size()> minimum{}, maximum{};
  Mpi(MPI_Allreduce(values.data(), minimum.data(), int(values.size()), MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD));
  Mpi(MPI_Allreduce(values.data(), maximum.data(), int(values.size()), MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD));
  Check(minimum == maximum, "benchmark command-line arguments differ across ranks");
  return args;
}

std::string PhysicalCore(Size cpu) {
  std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
  std::string siblings;
  Check(bool(file >> siblings) && !siblings.empty(), "physical CPU sibling topology unavailable");
  return siblings;
}

using CoreMask = std::set<std::string>;

bool AssignCore(Size thread, const std::vector<CoreMask>& masks, CoreMask& visited,
                std::map<std::string, Size>& owners) {
  for (const auto& core : masks[thread]) {
    if (!visited.insert(core).second) continue;
    const auto existing = owners.find(core);
    if (existing == owners.end() || AssignCore(existing->second, masks, visited, owners)) {
      owners[core] = thread;
      return true;
    }
  }
  return false;
}

Json RankEvidence(int rank, int size, Size threads, const sam::lingsheng::ScopedThreadPolicy& policy) {
  Check(policy.applied_threads() == threads, "actual KML/OpenMP thread count differs");
#if defined(__linux__)
  const auto team = native::ObserveOpenmpCpuMasks(threads);
  const auto caller = native::ReadCurrentThreadCpuMask();
#else
  const std::vector<Sizes> team;
  const Sizes caller;
  throw std::runtime_error("center benchmark physical CPU verification requires Linux");
#endif
  std::map<Size, std::string> topology;
  const auto mask = [&](const Sizes& cpus) {
    CoreMask result;
    for (const auto cpu : cpus) {
      auto found = topology.find(cpu);
      if (found == topology.end()) found = topology.emplace(cpu, PhysicalCore(cpu)).first;
      result.insert(found->second);
    }
    return result;
  };
  auto all_cores = mask(caller);
  std::vector<CoreMask> worker_cores;
  for (const auto& worker : team) {
    worker_cores.push_back(mask(worker));
    all_cores.insert(worker_cores.back().begin(), worker_cores.back().end());
  }
  std::map<std::string, Size> owners;
  for (Size t = 0; t < threads; ++t) {
    CoreMask visited;
    Check(AssignCore(t, worker_cores, visited, owners), "OpenMP workers cannot occupy distinct physical cores");
  }
  MPI_Comm node = MPI_COMM_NULL;
  Mpi(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node));
  int node_size = 0, node_leader = rank;
  Mpi(MPI_Comm_size(node, &node_size));
  Mpi(MPI_Allreduce(MPI_IN_PLACE, &node_leader, 1, MPI_INT, MPI_MIN, node));
  Mpi(MPI_Comm_free(&node));
  Check(Size(node_size) * threads <= 32, "requested workers exceed 32 physical CPUs on one node");
  char host[MPI_MAX_PROCESSOR_NAME]{};
  int host_length = 0;
  Mpi(MPI_Get_processor_name(host, &host_length));
  const Json mine{{"rank", rank}, {"hostname", std::string(host, host_length)}, {"node_leader", node_leader},
                  {"node_ranks", node_size}, {"applied_threads", policy.applied_threads()},
                  {"rank_cpus", caller}, {"openmp_thread_cpus", team}, {"available_physical_cores", all_cores}};
  const auto encoded = mine.dump();
  Check(encoded.size() <= 65536, "rank evidence exceeds bound");
  const int length = static_cast<int>(encoded.size());
  std::vector<int> lengths(size), offsets(size);
  Mpi(MPI_Allgather(&length, 1, MPI_INT, lengths.data(), 1, MPI_INT, MPI_COMM_WORLD));
  int total = 0;
  for (int i = 0; i < size; ++i) {
    Check(lengths[i] > 0 && lengths[i] <= 65536, "received oversized rank evidence");
    offsets[i] = total;
    total += lengths[i];
  }
  std::string all(static_cast<Size>(total), '\0');
  Mpi(MPI_Allgatherv(encoded.data(), length, MPI_CHAR, all.data(), lengths.data(), offsets.data(), MPI_CHAR,
                    MPI_COMM_WORLD));
  Json records = Json::array();
  std::map<int, CoreMask> node_cores;
  for (int i = 0; i < size; ++i) {
    auto record = Json::parse(all.substr(offsets[i], lengths[i]));
    Check(record.at("rank") == i && record.at("applied_threads") == threads, "rank thread evidence differs");
    auto& cores = node_cores[record.at("node_leader").get<int>()];
    for (const auto& core : record.at("available_physical_cores")) {
      Check(cores.insert(core.get<std::string>()).second, "physical CPU masks overlap on a node");
    }
    Check(cores.size() <= 32, "rank bindings cover more than 32 physical cores on a node");
    records.push_back(std::move(record));
  }
  Check(node_cores.size() <= 2, "benchmark exceeds two nodes");
  return records;
}
}  // namespace

void Mpi(int status) {
  Check(status == MPI_SUCCESS, "development benchmark MPI call failed");
}

[[noreturn]] void Abort(const char* scope, const char* message) noexcept {
  int rank = -1;
  (void)MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  std::fprintf(stderr, "CENTER_BENCH_FAILED rank=%d scope=%s reason=%s\n", rank, scope, message);
  std::fflush(stderr);
  (void)MPI_Abort(MPI_COMM_WORLD, 2);
  std::abort();
}
}  // namespace center_bench

int main(int argc, char** argv) {
  using namespace center_bench;
  int provided = 0;
  if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS) {
    std::cerr << "CENTER_BENCH_FAILED MPI_Init_thread\n";
    return 2;
  }
  try {
    int rank = 0, size = 0;
    Mpi(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    Mpi(MPI_Comm_size(MPI_COMM_WORLD, &size));
    Check(provided >= MPI_THREAD_FUNNELED && size >= 2 && size <= 8, "requires MPI FUNNELED with WORLD 2..8");
    const auto args = Parse(argc, argv);
    {
      const auto policy = sam::lingsheng::ApplyThreadPolicy(sam::lingsheng::BlasThreadApi::kKml, args.threads);
      auto ranks = RankEvidence(rank, size, args.threads, *policy);
      auto results = args.mode == "correctness" ? Correctness(rank, size) : Performance(args, size);
      Check(policy->applied_threads() == args.threads, "math-library thread settings changed during benchmark");
      if (rank == 0) {
        const Json summary{{"status", "PASS"}, {"case", args.mode}, {"world", size}, {"threads", args.threads},
                           {"tolerance", double(kTolerance)}, {"ranks", std::move(ranks)},
                           {"results", std::move(results)}};
        std::cout << summary.dump() << '\n' << std::flush;
        Check(bool(std::cout), "rank zero could not write benchmark JSON");
      }
    }
    Mpi(MPI_Finalize());
    return 0;
  } catch (const std::exception& error) {
    Abort("main", error.what());
  } catch (...) {
    Abort("main", "unknown exception");
  }
}
