#ifndef SAM_BENCHMARK_COMPUTE_PROBE_H_
#define SAM_BENCHMARK_COMPUTE_PROBE_H_

#include <array>
#include <algorithm>
#include <atomic>
#include <optional>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "json.hpp"
#include "profiling/compute_probe_resources.h"

namespace sam::benchmark {

enum class ComputeProbeRegion : std::size_t {
  kPlanningIndices,
  kPlanningOwnership,
  kPlanningSpectatorGrouping,
  kPlanningRoutingFingerprint,
  kPackingLocate,
  kPackingCopy,
  kRegroupFactorGather,
  kRegroupReconstruction,
  kRegroupResidual,
  kRegroupOrthogonality,
  kRegroupAssembly,
  kPersistentTransaction,
  kPersistentSplit,
  kPersistentMerge,
  kPersistentPlacement,
  kPersistentMetadataCommit,
  kPersistentRoutePlanning,
  kPersistentFrameTraversalDigest,
  kPersistentLocalMovement,
  kPersistentMergeExecution,
  kPersistentCoordinates,
  kPersistentOwnership,
  kPersistentRouteGrouping,
  kPersistentRedistribution,
  kGroupingCoordinates,
  kGroupingOwnership,
  kGroupingRoutes,
  kPackingCoordinates,
  kPackingOwnership,
  kPackingRoutes,
  kPackingMovement,
  kCount,
};

inline const char *ComputeProbeRegionName(ComputeProbeRegion region) noexcept {
  static constexpr std::array<const char *, static_cast<std::size_t>(
                                                 ComputeProbeRegion::kCount)>
      names{{"planning_indices", "planning_ownership",
             "planning_spectator_grouping", "planning_routing_fingerprint",
             "packing_locate", "packing_copy", "regroup_factor_gather",
             "regroup_reconstruction", "regroup_residual",
             "regroup_orthogonality", "regroup_assembly",
             "persistent_transaction", "persistent_split", "persistent_merge",
             "persistent_placement", "persistent_metadata_commit",
             "persistent_route_planning", "persistent_frame_traversal_digest",
             "persistent_local_movement", "persistent_merge_execution",
             "persistent_coordinates", "persistent_ownership",
             "persistent_route_grouping", "persistent_redistribution",
             "grouping_coordinates", "grouping_ownership", "grouping_routes",
             "packing_coordinates", "packing_ownership", "packing_routes",
             "packing_movement"}};
  const auto index = static_cast<std::size_t>(region);
  return index < names.size() ? names[index] : "invalid";
}

struct ComputeProbeMetadata final {
  int rank = -1;
  int size = 0;
  int configured_threads = 0;
  std::string hostname;
  std::uint64_t process_group_identity = 0;
  std::size_t source_layer = 0;
  std::size_t target_layer = 0;
  std::string profile_level = "full";
  std::string worker_affinity = "original";
  std::vector<int> entry_reservation_cpus;
  std::vector<int> entry_thread_cpus;
  std::string reservation_provenance = "sched_affinity";
};

class DiagnosticStop final : public std::exception {
 public:
  DiagnosticStop(std::size_t source_layer, std::size_t target_layer) noexcept
      : source_layer_(source_layer), target_layer_(target_layer) {}
  const char *what() const noexcept override {
    return "diagnostic stop before checkpoint";
  }
  std::size_t source_layer() const noexcept { return source_layer_; }
  std::size_t target_layer() const noexcept { return target_layer_; }

 private:
  std::size_t source_layer_;
  std::size_t target_layer_;
};

class ComputeProbe;
inline std::atomic<ComputeProbe *> g_active_compute_probe{nullptr};

inline ComputeProbe *ActiveComputeProbe() noexcept {
  return g_active_compute_probe.load(std::memory_order_acquire);
}

class ComputeProbe final {
 public:
  static constexpr std::size_t kMaximumWorkerObservations = 64;

  ComputeProbe(std::filesystem::path root, ComputeProbeMetadata metadata,
               std::uint64_t snapshot_interval_ns = UINT64_C(5000000000))
      : root_(std::move(root)),
        metadata_(std::move(metadata)),
        snapshot_interval_ns_(snapshot_interval_ns),
        last_snapshot_ns_(MonotonicNow()) {
    if ((metadata_.profile_level != "full" && metadata_.profile_level != "minimal") ||
        (metadata_.worker_affinity != "original" && metadata_.worker_affinity != "separate"))
      throw std::invalid_argument("invalid compute probe policy");
    phase_begin_ns_ = last_snapshot_ns_;
    phase_resources_ = ComputeProbeReadResources();
    std::filesystem::create_directories(root_);
    const auto stem = RankStem();
    events_ = std::fopen((root_ / (stem + ".compute.jsonl")).string().c_str(),
                         "wx");
    if (events_ == nullptr) {
      throw std::runtime_error("compute probe event file creation failed");
    }
    WriteEvent({{"schema", "sam.compute-probe.rank.v2"},
                {"event", "startup"},
                {"rank", metadata_.rank},
                {"source_layer", metadata_.source_layer},
                {"target_layer", metadata_.target_layer}});
  }

  ComputeProbe(const ComputeProbe &) = delete;
  ComputeProbe &operator=(const ComputeProbe &) = delete;

  ~ComputeProbe() noexcept {
    if (events_ != nullptr) std::fclose(events_);
  }

  void Record(ComputeProbeRegion region, std::uint64_t begin,
              std::uint64_t end, std::size_t items) noexcept {
    if (!fine_enabled()) return;
    try {
    if (end < begin) return Error();
    const auto index = static_cast<std::size_t>(region);
    if (index >= aggregates_.size()) return Error();
    std::lock_guard<std::mutex> lock(mutex_);
    auto &aggregate = aggregates_[index];
    Add(1, &aggregate.calls);
    Add(end - begin, &aggregate.nanoseconds);
    Add(items, &aggregate.items);
    if (end >= last_snapshot_ns_ &&
        end - last_snapshot_ns_ >= snapshot_interval_ns_) {
      last_snapshot_ns_ = end;
      WriteEvent(AggregateSnapshotLocked(end));
    }
    } catch (...) { Error(); }
  }

  bool fine_enabled() const noexcept { return metadata_.profile_level == "full"; }
  bool ValidateRankReservation(const std::vector<std::size_t> &actual) noexcept {
    reservation_checked_ = true;
    const auto &entry = metadata_.entry_reservation_cpus;
    reservation_validated_ = !entry.empty() && entry.size() == actual.size() &&
        std::equal(entry.begin(), entry.end(), actual.begin(),
                   [](int left, std::size_t right) { return left >= 0 && static_cast<std::size_t>(left) == right; });
    if (!reservation_validated_) RecordError("entry reservation differs from validated runtime reservation");
    return reservation_validated_;
  }
  bool HasOrdinaryWorkers() const noexcept {
    return panel_worker_executions_ != 0 || fully_local_worker_executions_ != 0;
  }
  void RecordSamples(ComputeProbeRegion region, std::uint64_t ns,
                     std::uint64_t visited, std::uint64_t sampled) noexcept {
    if (visited == 0 || !fine_enabled()) return;
    Record(region, 0, ns, visited);
    try {
      std::lock_guard<std::mutex> lock(mutex_);
      auto &value = aggregates_.at(static_cast<std::size_t>(region));
      Add(sampled, &value.sampled_scopes);
      value.sampled = true;
    } catch (...) { Error(); }
  }
  std::size_t errors() const noexcept { return errors_.load(); }
  bool HasPersistentCoverage() const noexcept {
    return aggregates_[static_cast<std::size_t>(ComputeProbeRegion::kPersistentTransaction)].calls > 0;
  }

  /** Called on the main execution thread after OpenMP preflight. */
  void RefreshMainMask() noexcept {
    try {
      std::lock_guard<std::mutex> lock(mutex_);
      main_cpus_ = ComputeProbeCpuMask();
    } catch (...) { Error(); }
  }

  struct WorkerToken final {
    nlohmann::ordered_json observation;
    ComputeProbeResources resources;
    std::uint64_t begin_ns = 0;
    bool ready = false;
  };

  WorkerToken EnterWorker(const char *role, std::optional<std::size_t> managed_cpu = std::nullopt) noexcept {
    WorkerToken token;
    try {
      token.begin_ns = MonotonicNow();
      token.resources = ComputeProbeReadResources();
      auto before = ComputeProbeCpuMask();
      std::vector<int> main;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        main = main_cpus_;
      }
      token.observation = WorkerObservation(role);
      token.observation["before_cpus"] = before;
      token.observation["main_cpus"] = main;
      if (managed_cpu.has_value()) {
        // The executor already applied its immutable role. Diagnostics must
        // observe that policy, never broaden it into another numerical slot.
        token.ready = reservation_validated_ && before.size() == 1 &&
            before.front() >= 0 && static_cast<std::size_t>(before.front()) == *managed_cpu &&
            std::binary_search(metadata_.entry_reservation_cpus.begin(),
                               metadata_.entry_reservation_cpus.end(), before.front());
        token.observation["binding_state"] = token.ready ? "MANAGED" : "FAILED";
        if (!token.ready) RecordError("managed worker CPU role verification failed");
      } else if (metadata_.worker_affinity == "separate") {
        std::vector<int> allowed;
        std::set_difference(metadata_.entry_reservation_cpus.begin(), metadata_.entry_reservation_cpus.end(),
                            main.begin(), main.end(), std::back_inserter(allowed));
        if (!reservation_validated_ || main.empty() || allowed.empty() || !ComputeProbeBind(allowed)) {
          RecordError("worker separate affinity has no safe reserved CPU or binding failed");
          token.observation["binding_state"] = "FAILED";
        } else {
          token.ready = ComputeProbeCpuMask() == allowed;
          token.observation["binding_state"] = token.ready ? "APPLIED" : "FAILED";
          if (!token.ready) RecordError("worker separate affinity verification failed");
        }
      } else {
        token.ready = !before.empty();
        token.observation["binding_state"] = "UNCHANGED";
        if (!token.ready) RecordError("worker affinity is unavailable");
      }
      token.observation["after_cpus"] = ComputeProbeCpuMask();
    } catch (...) { Error(); }
    return token;
  }

  void ExitWorker(WorkerToken token) noexcept {
    try {
      const auto end = MonotonicNow();
      token.observation["resources"] = ComputeProbeResourceDelta(token.resources, ComputeProbeReadResources());
      token.observation["wall_nanoseconds"] = end >= token.begin_ns ? end - token.begin_ns : 0;
      token.observation["exit_cpus"] = ComputeProbeCpuMask();
      if (token.observation["resources"]["state"] != "MEASURED") Error();
      std::lock_guard<std::mutex> lock(mutex_);
      const auto role = token.observation.value("role", "unknown");
      if (role == "panel_worker") Add(1, &panel_worker_executions_);
      if (role == "fully_local_worker") Add(1, &fully_local_worker_executions_);
      auto &totals = worker_totals_[role];
      if (totals.is_null()) totals = {{"executions", 0ULL}, {"binding_failures", 0ULL},
          {"wall_nanoseconds", 0ULL}, {"thread_cpu_nanoseconds", 0ULL},
          {"voluntary_context_switches", 0ULL}, {"involuntary_context_switches", 0ULL}};
      const auto add_total = [&](const char *key, std::uint64_t amount) {
        auto value = totals.at(key).get<std::uint64_t>(); Add(amount, &value); totals[key] = value;
      };
      add_total("executions", 1);
      add_total("binding_failures", token.ready ? 0 : 1);
      add_total("wall_nanoseconds", end - token.begin_ns);
      for (const char *key : {"thread_cpu_nanoseconds", "voluntary_context_switches", "involuntary_context_switches"})
        if (token.observation["resources"].contains(key))
          add_total(key, token.observation["resources"][key].get<std::uint64_t>());
      if (workers_.size() < kMaximumWorkerObservations) workers_.push_back(std::move(token.observation));
      else Add(1, &dropped_worker_observations_);
    } catch (...) { Error(); }
  }

  void ObserveWorker(const char *role) noexcept {
    try {
      const auto observation = WorkerObservation(role);
      std::lock_guard<std::mutex> lock(mutex_);
      const std::string role_name = observation.at("role").get<std::string>();
      if (role_name == "panel_worker") Add(1, &panel_worker_executions_);
      if (role_name == "fully_local_worker") Add(1, &fully_local_worker_executions_);
      const std::string key = observation.at("role").get<std::string>() + ":" +
                              std::to_string(observation.at("tid").get<long>());
      if (worker_keys_.count(key) != 0) return;
      if (workers_.size() == kMaximumWorkerObservations) {
        Add(1, &dropped_worker_observations_);
        return;
      }
      worker_keys_.insert(key);
      workers_.push_back(observation);
    } catch (...) {
      Error();
    }
  }

  void RecordError(const std::string &message) noexcept {
    Error();
    try {
      std::lock_guard<std::mutex> lock(mutex_);
      if (error_messages_.size() < 16) error_messages_.push_back(message);
    } catch (...) {
    }
  }

  void Milestone(const char *name, std::size_t layer) noexcept {
    try {
    const auto now = MonotonicNow();
    const auto resources = ComputeProbeReadResources();
    auto phase = ComputeProbeResourceDelta(phase_resources_, resources);
    phase["from"] = last_milestone_;
    phase["to"] = name;
    phase["wall_nanoseconds"] = now - phase_begin_ns_;
    phase["layer"] = layer;
    if (phase["state"] != "MEASURED") Error();
    phases_.push_back(phase);
    phase_begin_ns_ = now;
    phase_resources_ = resources;
    last_milestone_ = name;
    RefreshMainMask();
    if (fine_enabled()) EmitAggregateSnapshot();
    WriteEvent({{"schema", "sam.compute-probe.rank.v2"},
                {"event", "milestone"},
                {"name", name},
                {"layer", layer},
                {"phase", phase},
                {"rank", metadata_.rank}});
    } catch (...) { Error(); }
  }

  bool ShouldStopAfterExecution(
      std::size_t completed_layer_count) const noexcept {
    return metadata_.target_layer == completed_layer_count &&
           metadata_.source_layer + 1 == metadata_.target_layer;
  }

  const ComputeProbeMetadata &metadata() const noexcept { return metadata_; }

  void SetProcessGroupIdentity(std::uint64_t identity) noexcept {
    metadata_.process_group_identity = identity;
  }

  void Finalize(const std::string &status, std::size_t external_errors) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (finalized_) throw std::logic_error("compute probe finalized twice");
    finalized_ = true;
    auto errors = static_cast<std::uint64_t>(errors_.load());
    Add(external_errors, &errors);
    nlohmann::ordered_json regions = nlohmann::ordered_json::object();
    for (std::size_t index = 0; index < aggregates_.size(); ++index) {
      const auto &value = aggregates_[index];
      regions[ComputeProbeRegionName(static_cast<ComputeProbeRegion>(index))] =
          {{"calls", value.calls},
           {"nanoseconds", value.nanoseconds},
           {"items", value.items},
           {"inclusive", true}};
      auto &region = regions[ComputeProbeRegionName(static_cast<ComputeProbeRegion>(index))];
      region["state"] = !fine_enabled() ? "DISABLED" : value.calls == 0 ? "UNEXECUTED" : "MEASURED";
      region["sampling"] = value.sampled ? "first_64_scopes_per_batch_no_extrapolation" : "whole_scope";
      region["items_unit"] = value.sampled ? "visited_scopes" : "caller_items";
      region["sampled_scopes"] = fine_enabled() ? nlohmann::ordered_json(value.sampled_scopes) : nlohmann::ordered_json(nullptr);
      if (!fine_enabled()) {
        region["calls"] = nullptr; region["nanoseconds"] = nullptr; region["items"] = nullptr;
      }
    }
    const nlohmann::ordered_json metadata = {
        {"caller_layer", metadata_.target_layer},
        {"rank", metadata_.rank},
        {"size", metadata_.size},
        {"hostname", metadata_.hostname},
        {"configured_threads", metadata_.configured_threads},
        {"process_group_identity", metadata_.process_group_identity},
        {"source_layer", metadata_.source_layer},
        {"target_layer", metadata_.target_layer}};
    const nlohmann::ordered_json document = {
        {"schema", "sam.compute-probe.rank.v2"},
        {"metadata", metadata},
        {"profile_level", metadata_.profile_level},
        {"worker_affinity", metadata_.worker_affinity},
        {"entry_reservation_cpus", metadata_.entry_reservation_cpus},
        {"entry_thread_cpus", metadata_.entry_thread_cpus},
        {"reservation_provenance", metadata_.reservation_provenance},
        {"reservation_validation", reservation_validated_ ? "MATCHED" : reservation_checked_ ? "FAILED" : "UNAVAILABLE"},
        {"main_cpus", main_cpus_},
        {"fine_measurement_state", fine_enabled() ? "ENABLED" : "DISABLED"},
        {"coverage", {{"persistent_transaction", regions.at("persistent_transaction")}}},
        {"phases", phases_},
        {"timing_semantics", "nested_inclusive_do_not_sum_as_exclusive"},
        {"regions", regions},
        {"workers", workers_},
        {"worker_totals", worker_totals_},
        {"worker_execution_counts", {{"panel_worker", panel_worker_executions_},
                                     {"fully_local_worker", fully_local_worker_executions_}}},
        {"worker_sample_cap", kMaximumWorkerObservations},
        {"dropped_worker_observations", dropped_worker_observations_},
        {"worker_sampling", "first_64_observations_all_execution_totals_retained"},
        {"status", status},
        {"errors", errors},
        {"error_messages", error_messages_}};
    WriteDurableJson(root_ / (RankStem() + ".compute.json"), document);
    const nlohmann::ordered_json summary = {
        {"schema", "sam.compute-probe.rank.v2"},
        {"profile_level", metadata_.profile_level},
        {"worker_affinity", metadata_.worker_affinity},
        {"process_group_identity", metadata_.process_group_identity},
        {"status", status},
        {"source_layer", metadata_.source_layer},
        {"target_layer", metadata_.target_layer},
        {"rank", metadata_.rank},
        {"size", metadata_.size},
        {"threads", metadata_.configured_threads},
        {"hostname", metadata_.hostname},
        {"errors", errors}};
    WriteDurableJson(root_ / (RankStem() + ".summary.json"), summary);
  }

 private:
  void Add(std::uint64_t value, std::uint64_t *total) noexcept {
    if (value > UINT64_MAX - *total) { *total = UINT64_MAX; Error(); }
    else *total += value;
  }
  struct Aggregate final {
    std::uint64_t calls = 0;
    std::uint64_t nanoseconds = 0;
    std::uint64_t items = 0;
    std::uint64_t sampled_scopes = 0;
    bool sampled = false;
  };

  static std::uint64_t MonotonicNow() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
  }

  nlohmann::ordered_json AggregateSnapshotLocked(
      std::uint64_t timestamp) const {
    nlohmann::ordered_json regions = nlohmann::ordered_json::object();
    for (std::size_t index = 0; index < aggregates_.size(); ++index) {
      const auto &value = aggregates_[index];
      regions[ComputeProbeRegionName(static_cast<ComputeProbeRegion>(index))] =
          {{"calls", value.calls},
           {"nanoseconds", value.nanoseconds},
           {"items", value.items},
           {"inclusive", true}};
    }
    return {{"schema", "sam.compute-probe.rank.v2"},
            {"event", "aggregate_snapshot"},
            {"monotonic_nanoseconds", timestamp},
            {"rank", metadata_.rank},
            {"regions", std::move(regions)},
            {"limitation", "in_progress_batches_are_not_yet_included"}};
  }

  void EmitAggregateSnapshot() noexcept {
    try {
      const auto now = MonotonicNow();
      std::lock_guard<std::mutex> lock(mutex_);
      if (now > last_snapshot_ns_) last_snapshot_ns_ = now;
      WriteEvent(AggregateSnapshotLocked(last_snapshot_ns_));
    } catch (...) {
      Error();
    }
  }

  std::string RankStem() const {
    char value[32];
    std::snprintf(value, sizeof(value), "rank-%05d", metadata_.rank);
    return value;
  }

  static nlohmann::ordered_json WorkerObservation(const char *role) {
    long tid = 0;
    int cpu = -1;
    std::string affinity;
#if defined(__linux__)
    tid = static_cast<long>(::syscall(SYS_gettid));
    cpu = ::sched_getcpu();
    cpu_set_t set;
    CPU_ZERO(&set);
    if (::sched_getaffinity(0, sizeof(set), &set) == 0) {
      bool first = true;
      for (int index = 0; index < CPU_SETSIZE; ++index) {
        if (!CPU_ISSET(index, &set)) continue;
        if (!first) affinity += ',';
        affinity += std::to_string(index);
        first = false;
      }
    }
#else
    tid = static_cast<long>(
        std::hash<std::thread::id>{}(std::this_thread::get_id()));
#endif
    return {{"role", role == nullptr ? "unknown" : role},
            {"tid", tid},
            {"observed_cpu", cpu},
            {"affinity_cpulist", affinity}};
  }

  void WriteEvent(const nlohmann::ordered_json &event) noexcept {
    try {
      std::lock_guard<std::mutex> lock(event_mutex_);
      if (events_ == nullptr) return Error();
      const std::string line = event.dump() + "\n";
      if (std::fwrite(line.data(), 1, line.size(), events_) != line.size() ||
          std::fflush(events_) != 0) {
        Error();
      }
#if defined(__linux__)
      else if (::fsync(::fileno(events_)) != 0) {
        Error();
      }
#endif
    } catch (...) {
      Error();
    }
  }

  static void WriteDurableJson(const std::filesystem::path &path,
                               const nlohmann::ordered_json &document) {
    FILE *file = std::fopen(path.string().c_str(), "wx");
    if (file == nullptr) throw std::runtime_error("compute probe output exists");
    const std::string payload = document.dump(2) + "\n";
    const bool wrote =
        std::fwrite(payload.data(), 1, payload.size(), file) == payload.size();
    const bool flushed = std::fflush(file) == 0;
#if defined(__linux__)
    const bool synced = flushed && ::fsync(::fileno(file)) == 0;
#else
    const bool synced = flushed;
#endif
    const bool closed = std::fclose(file) == 0;
    if (!wrote || !synced || !closed) {
      throw std::runtime_error("compute probe durable write failed");
    }
  }

  void Error() noexcept {
    auto previous = errors_.load(std::memory_order_relaxed);
    while (previous != SIZE_MAX &&
           !errors_.compare_exchange_weak(previous, previous + 1, std::memory_order_relaxed)) {}
  }

  std::filesystem::path root_;
  ComputeProbeMetadata metadata_;
  FILE *events_ = nullptr;
  std::mutex mutex_;
  std::mutex event_mutex_;
  std::array<Aggregate,
             static_cast<std::size_t>(ComputeProbeRegion::kCount)>
      aggregates_{};
  std::unordered_set<std::string> worker_keys_;
  std::vector<nlohmann::ordered_json> workers_;
  nlohmann::ordered_json worker_totals_ = nlohmann::ordered_json::object();
  std::size_t dropped_worker_observations_ = 0;
  std::size_t panel_worker_executions_ = 0;
  std::size_t fully_local_worker_executions_ = 0;
  std::vector<std::string> error_messages_;
  std::atomic<std::size_t> errors_{0};
  bool finalized_ = false;
  std::uint64_t snapshot_interval_ns_;
  std::uint64_t last_snapshot_ns_;
  std::uint64_t phase_begin_ns_ = 0;
  ComputeProbeResources phase_resources_;
  std::string last_milestone_ = "probe_start";
  std::vector<nlohmann::ordered_json> phases_;
  std::vector<int> main_cpus_;
  bool reservation_validated_ = false;
  bool reservation_checked_ = false;
};

class ScopedActiveComputeProbe final {
 public:
  explicit ScopedActiveComputeProbe(ComputeProbe *probe) noexcept
      : previous_(g_active_compute_probe.exchange(probe,
                                                  std::memory_order_acq_rel)) {}
  ~ScopedActiveComputeProbe() noexcept {
    g_active_compute_probe.store(previous_, std::memory_order_release);
  }
  ScopedActiveComputeProbe(const ScopedActiveComputeProbe &) = delete;
  ScopedActiveComputeProbe &operator=(const ScopedActiveComputeProbe &) = delete;

 private:
  ComputeProbe *previous_;
};

inline std::uint64_t ComputeProbeNow() noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

class ScopedComputeProbeRegion final {
 public:
  explicit ScopedComputeProbeRegion(ComputeProbeRegion region,
                                    std::size_t items = 0) noexcept
      : probe_(ActiveComputeProbe()), region_(region), items_(items) {
    if (probe_ != nullptr && !probe_->fine_enabled()) probe_ = nullptr;
    if (probe_ != nullptr) begin_ = ComputeProbeNow();
  }
  ~ScopedComputeProbeRegion() noexcept {
    if (probe_ != nullptr) {
      probe_->Record(region_, begin_, ComputeProbeNow(), items_);
    }
  }
  ScopedComputeProbeRegion(const ScopedComputeProbeRegion &) = delete;
  ScopedComputeProbeRegion &operator=(const ScopedComputeProbeRegion &) = delete;

 private:
  ComputeProbe *probe_;
  ComputeProbeRegion region_;
  std::size_t items_;
  std::uint64_t begin_ = 0;
};

/** Counts all visited scopes, clocks at most 64 per region, flushes once. */
class ComputeProbeSampleBatch final {
 public:
  ComputeProbeSampleBatch() noexcept : probe_(ActiveComputeProbe()) {
    if (probe_ != nullptr && !probe_->fine_enabled()) probe_ = nullptr;
    if (probe_ != nullptr) entries_.fill({0, 0, 0});
  }
  ~ComputeProbeSampleBatch() noexcept {
    if (probe_ == nullptr) return;
    for (std::size_t i = 0; i < entries_.size(); ++i)
      probe_->RecordSamples(static_cast<ComputeProbeRegion>(i), entries_[i].ns,
                            entries_[i].visited, entries_[i].sampled);
  }
  std::uint64_t Begin(ComputeProbeRegion region) noexcept {
    if (probe_ == nullptr) return 0;
    auto &entry = entries_[static_cast<std::size_t>(region)];
    if (entry.visited == UINT64_MAX) { probe_->RecordError("sample visit counter overflow"); return 0; }
    ++entry.visited;
    if (entry.sampled == 64) return 0;
    ++entry.sampled;
    return ComputeProbeNow();
  }
  void End(ComputeProbeRegion region, std::uint64_t begin) noexcept {
    if (begin == 0) return;
    const auto end = ComputeProbeNow();
    auto &entry = entries_[static_cast<std::size_t>(region)];
    if (end < begin || end - begin > UINT64_MAX - entry.ns) {
      probe_->RecordError("sample timing overflow or regression"); return;
    }
    entry.ns += end - begin;
  }
 private:
  struct Entry { std::uint64_t visited, sampled, ns; };
  ComputeProbe *probe_;
  std::array<Entry, static_cast<std::size_t>(ComputeProbeRegion::kCount)> entries_;
};

class ScopedSampledComputeProbeRegion final {
 public:
  ScopedSampledComputeProbeRegion(ComputeProbeSampleBatch &batch, ComputeProbeRegion region,
                                  std::size_t = 0) noexcept
      : batch_(batch), region_(region), begin_(batch.Begin(region)) {}
  ~ScopedSampledComputeProbeRegion() noexcept { batch_.End(region_, begin_); }
 private:
  ComputeProbeSampleBatch &batch_;
  ComputeProbeRegion region_;
  std::uint64_t begin_;
};

inline void ObserveComputeProbeWorker(const char *role) noexcept {
  if (auto *probe = ActiveComputeProbe(); probe != nullptr) {
    probe->ObserveWorker(role);
  }
}

/** Worker RAII never throws across the std::thread entry boundary. */
class ScopedComputeProbeWorker final {
 public:
  explicit ScopedComputeProbeWorker(const char *role, std::optional<std::size_t> managed_cpu = std::nullopt) noexcept : probe_(ActiveComputeProbe()) {
    if (probe_ != nullptr) token_ = probe_->EnterWorker(role, managed_cpu);
  }
  ~ScopedComputeProbeWorker() noexcept {
    if (probe_ != nullptr) probe_->ExitWorker(std::move(token_));
  }
  bool ready() const noexcept { return probe_ == nullptr || token_.ready; }
 private:
  ComputeProbe *probe_;
  ComputeProbe::WorkerToken token_;
};

}  // namespace sam::benchmark

#endif  // SAM_BENCHMARK_COMPUTE_PROBE_H_
