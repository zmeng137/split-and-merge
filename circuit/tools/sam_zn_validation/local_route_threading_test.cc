#include "platform/mpi_native_tensor_runtime.h"

#include <atomic>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
namespace rt = sam::platform::native_runtime;
namespace local = sam::local;
using rt::N;
using rt::S;
using rt::U;
using sam::platform::NativeTensorRoutePlan;
using sam::platform::NativeTensorStatistics;

constexpr S frame = 2048, batch = 2 * frame, stride = 2 * batch + 13;
constexpr N guard{-1., 2.};
int rank = 0, ranks = 1, threads = 1;
const auto caller = std::this_thread::get_id();

void Check(bool ok, const char* error) {
  if (!ok) throw std::runtime_error(error);
}
bool Equal(N a, N b) { return a.real == b.real && a.imag == b.imag; }
N Value(S id) { return {double(id + 1), -double(id + 3)}; }

struct Workers {
  std::atomic<unsigned> mask{0};
  std::atomic<unsigned> active{0};
  void Visit() {
#ifdef _OPENMP
    const auto slot = omp_get_thread_num();
    Check((slot == 0) == (std::this_thread::get_id() == caller),
          "mapping worker is inconsistent with the MPI caller");
    mask.fetch_or(1u << slot, std::memory_order_relaxed);
#else
    mask.store(1, std::memory_order_relaxed);
#endif
  }
  struct Scope {
    Workers& workers;
    explicit Scope(Workers& w) : workers(w) {
      w.Visit();
      ++w.active;
    }
    ~Scope() { --workers.active; }
  };
  void Caller() const {
    Check(std::this_thread::get_id() == caller && active.load() == 0,
          "writer did not execute after workers joined on the MPI caller");
  }
  void Confirm(bool parallel, const char* message) const {
    const auto observed = mask.load();
    const auto other_slots = observed & ~1u;
    Check(bool(other_slots) == (parallel && threads > 1), message);
  }
};

template<class Read, class Map, class Write, class Prepare>
U Route(const std::shared_ptr<local::MemoryLedger>& ledger, S count, S chunk,
        Read read, Map map, Write write, Prepare prepare, NativeTensorStatistics& stats,
        bool independent, NativeTensorRoutePlan plan = {}) {
#ifndef SAM_TEST_ROUTE_BASELINE
  if (independent) {
    return rt::Route(MPI_COMM_WORLD, ledger, count, chunk, read, map, write, &stats,
                     true, 0, prepare, plan, rt::RouteMapping::kIndependent);
  }
#else
  (void)independent;
#endif
  return rt::Route(MPI_COMM_WORLD, ledger, count, chunk, read, map, write, &stats,
                   true, 0, prepare, plan);
}

enum class Pattern { kUneven, kBalanced, kPartial, kImmediate };
S SourceCount(Pattern p, S source) {
  if (p != Pattern::kUneven) return 2 * batch;
  if (ranks > 1 && source + 1 == S(ranks)) return 0;
  return batch + 19 + source * 7;
}
S TargetRank(Pattern p, S source, S at) {
  if (p == Pattern::kUneven) return (source + 1 + at % 3) % S(ranks);
  if (p == Pattern::kImmediate || (p == Pattern::kPartial && at >= batch)) return 0;
  return at % 8 == 0 ? (source + 1) % S(ranks) : source;
}
S Address(S id) {
  // Reverse the full address space, including source-rank order, and leave
  // padding on both sides. The oracle below assigns by physical source ID.
  return stride * S(ranks) - id;
}
struct RouteCase {
  Pattern pattern;
  NativeTensorRoutePlan plan;
  S payload_calls;
  S counts_calls;
  S agreement_calls;
  S first_batch_visits;
  S suffix_batch_visits;
};

void CheckRouting(const RouteCase& fixture, bool independent) {
  const auto p = fixture.pattern;
  const auto count = SourceCount(p, rank);
  const auto ledger_limit = std::max(
      S(ranks) * 7 * sizeof(int) + std::min(fixture.plan.frame, count) * 56 +
          fixture.plan.receive_capacity * sizeof(rt::Entry),
      S(ranks) * 5 * sizeof(int) + frame * (sizeof(rt::Entry) + sizeof(S)) +
          frame * (S(ranks) + 1) * sizeof(rt::Entry));
  const auto ledger = local::MemoryLedger::Create({1, ledger_limit, ledger_limit});
  Workers reads, maps;
  std::vector<N> source(count), output(stride * S(ranks) + 2, guard);
  for (S i = 0; i < count; ++i) source[i] = Value(S(rank) * stride + i);
  const auto original = source;
  // Each index has one worker in each pass, and all passes join before reuse.
  std::vector<S> visits(count);
  std::vector<N> expected(output.size(), guard);
  std::vector<S> write_order;
  U sent = 0, received = 0, local_writes = 0;
  for (S from = 0; from < S(ranks); ++from) {
    for (S i = 0; i < SourceCount(p, from); ++i) {
      // Express the same distribution as a source-oriented oracle without
      // going through the route's entry/index decoding or its map function.
      S to = from;
      if (p == Pattern::kUneven) to = (from + 1 + i % 3) % S(ranks);
      else if (p == Pattern::kImmediate || (p == Pattern::kPartial && i >= batch)) to = 0;
      else if (i % 8 == 0) to = (from + 1) % S(ranks);
      if (to == S(rank)) {
        const auto id = from * stride + i;
        expected[S(ranks) * stride - id] = Value(id);
        if (from == S(rank)) ++local_writes; else ++received;
      } else if (from == S(rank)) {
        ++sent;
      }
    }
  }
  S prepared = 0;
  NativeTensorStatistics stats;
  const auto bytes = Route(ledger, count, frame,
      [&](S i) {
        Workers::Scope scope(reads);
        ++visits.at(i);
        return rt::Entry{S(rank) * stride + i, source.at(i)};
      }, [&](S id) {
        Workers::Scope scope(maps);
        return std::pair<S,S>{TargetRank(p, id / stride, id % stride), Address(id)};
      }, [&](S at, N z) {
        reads.Caller();
        maps.Caller();
        Check(Equal(output.at(at), guard), "duplicate destination");
        output[at] = z;
        write_order.push_back(at);
      }, [&] {
        reads.Caller();
        ++prepared;
      }, stats, independent, fixture.plan);
  Check(std::equal(output.begin(), output.end(), expected.begin(), Equal),
        "route output differs from exact permutation or corrupted guards");
  Check(std::equal(source.begin(), source.end(), original.begin(), Equal),
        "route mutated immutable source");
  const bool remote = ranks > 1;
  Check(prepared == S(remote), "route preparation repeated or ran on local fast path");
  Check(bytes == sent * sizeof(N) && stats.remote_sent_values == sent &&
            stats.remote_received_values == received && stats.local_repacked_values == local_writes &&
            stats.redistribution_wire_sent_bytes == sent * sizeof(rt::Entry) &&
            stats.redistribution_wire_received_bytes == received * sizeof(rt::Entry),
        "unexpected route return/stat byte totals");
  Check(stats.redistribution_payload_exchange_calls == (remote ? fixture.payload_calls : 0) &&
            stats.redistribution_counts_exchange_calls == (remote ? fixture.counts_calls : 0) &&
            stats.redistribution_agreement_calls == (remote ? fixture.agreement_calls : 3),
        "unexpected agreement/counts/payload schedule (fresh acceptance or fallback)");
  if (p == Pattern::kUneven && remote) {
    std::vector<S> ordered;
    for (S first = 0; first < batch + 19 + S(ranks - 2) * 7; first += frame) {
      for (S source_slot = 0; source_slot <= S(ranks); ++source_slot) {
        const S from = source_slot == 0 ? S(rank) : source_slot - 1;
        if (source_slot && from == S(rank)) continue;
        for (S i = first; i < std::min(first + frame, SourceCount(p, from)); ++i) {
          if ((from + 1 + i % 3) % S(ranks) == S(rank)) {
            ordered.push_back(S(ranks) * stride - (from * stride + i));
          }
        }
      }
    }
    Check(write_order == ordered, "per-frame writer or per-peer wire order changed");
  }
  S probes = 0;
  for (; probes < count;) {
    const auto at = probes++;
    if (TargetRank(p, rank, at) != S(rank)) break;
  }
  for (S i = 0; i < count; ++i) {
    const S expected_visits = remote ?
        (i < batch ? fixture.first_batch_visits : fixture.suffix_batch_visits) : 1;
    Check(visits[i] == expected_visits + S(i < probes), "unexpected source range replay");
  }
  Check(ledger->workspace_bytes() == 0 && ledger->peak_total_bytes() <= ledger_limit,
        "workspace budget leaked or was exceeded");
  reads.Confirm(independent && remote && count, "independent reader did not use worker threads");
  maps.Confirm(independent && remote && count, "independent mapper did not use worker threads");
  if (rank == 0) {
    std::printf("route pattern=%d fresh=%d opt_in=%d worker_mask=%u/%u agreement=%llu counts=%llu payload=%llu\n",
        int(p), int(fixture.plan.optimized), int(independent), reads.mask.load(), maps.mask.load(),
        static_cast<unsigned long long>(stats.redistribution_agreement_calls),
        static_cast<unsigned long long>(stats.redistribution_counts_exchange_calls),
        static_cast<unsigned long long>(stats.redistribution_payload_exchange_calls));
  }
}

void CheckDefaultAlias() {
  const auto ledger = local::MemoryLedger::Create({1, 8192});
  Workers callbacks;
  const S predecessor = (S(rank) + S(ranks) - 1) % S(ranks);
  const S before_predecessor = (predecessor + S(ranks) - 1) % S(ranks);
  std::vector<N> state{Value(rank), guard, guard, guard, guard};
  std::vector<int> events;
  NativeTensorStatistics stats;
  Route(ledger, 4, 2, [&](S at) {
    callbacks.Visit();
    events.push_back(10 + int(at));
    return rt::Entry{at,state.at(at)};
  }, [&](S at) {
    callbacks.Visit();
    events.push_back(20 + int(at));
    const S owner = at % 2 ? (S(rank) + 1) % S(ranks) : S(rank);
    return std::pair<S,S>{owner,at + 1};
  }, [&](S at,N value) {
    callbacks.Caller();
    events.push_back(30 + int(at));
    state.at(at) = value;
  }, rt::EmptyRoutePreparation{}, stats, false);
  const std::vector<int> expected = ranks == 1 ?
      std::vector<int>{10,20,11,21,12,22,13,23,10,20,31,11,21,32,12,22,33,13,23,34} :
      std::vector<int>{10,20,11,21,10,20,31,11,21,32,12,22,33,13,23,34};
  Check(events == expected, "default route callback order changed");
  Check(Equal(state[0], Value(rank)) && Equal(state[1], Value(rank)) &&
        Equal(state[2], Value(predecessor)) && Equal(state[3], Value(predecessor)) &&
        Equal(state[4], Value(before_predecessor)),
        "default route lost same-frame or previous-frame source aliases");
  callbacks.Confirm(false, "default callback ran on a worker thread");
}

enum class Fault { kRead, kMap, kInvalidRank, kDuplicateLocal, kDuplicateRemote };

void CheckFailure(Fault fault, bool fresh) {
  if (ranks < 2) return;
  const NativeTensorRoutePlan plan = fresh ? NativeTensorRoutePlan{batch, 300, 0, true} :
      NativeTensorRoutePlan{};
  const auto ledger = local::MemoryLedger::Create({1, 1024 * 1024});
  NativeTensorStatistics stats;
  Workers reads, maps;
  std::atomic<bool> injected_on_worker{false};
  const S failing_rank = fault == Fault::kDuplicateRemote ? 1 : 0;
  std::vector<bool> seen(stride);
  bool caught = false;
  try {
    Route(ledger, batch, frame, [&](S i) {
      Workers::Scope scope(reads);
      // i=0 already revealed a remote entry; faults occur after the probe.
      if (!rank && fault == Fault::kRead && i == 3) {
        throw local::LocalInputError("first source failure");
      }
      if (!rank && fault == Fault::kRead && i == (fresh ? batch : frame) - 1) {
        if (std::this_thread::get_id() != caller) injected_on_worker = true;
        throw local::LocalInputError("later source failure");
      }
      return rt::Entry{i, Value(S(rank) * stride + i)};
    }, [&](S i) {
      Workers::Scope scope(maps);
      const S next = (S(rank) + 1) % S(ranks);
      S target = i % 8 == 0 ? next : S(rank);
      S index = i;
      if (!rank && i == (fresh ? batch : frame) - 8) {
        if (fault == Fault::kMap || fault == Fault::kInvalidRank) {
          if (std::this_thread::get_id() != caller) injected_on_worker = true;
        }
        if (fault == Fault::kMap) throw local::LocalInputError("destination failure");
        if (fault == Fault::kInvalidRank) target = ranks;
      }
      if (!rank && fault == Fault::kDuplicateLocal && i == 3) index = 1;
      if (!rank && fault == Fault::kDuplicateRemote && i == batch - 8) index = 0;
      return std::pair<S,S>{target, index};
    }, [&](S i, N) {
      reads.Caller();
      maps.Caller();
      if (seen.at(i)) throw local::LocalInputError("duplicate route write");
      seen[i] = true;
    }, rt::EmptyRoutePreparation{}, stats, true, plan);
  } catch (const local::LocalInputError& error) {
    caught = true;
    const std::string message = error.what();
    if (S(rank) != failing_rank) {
      Check(fresh && message == "native batch receive count invalid",
            "unexpected peer input error");
    } else switch (fault) {
      case Fault::kRead: Check(message == "first source failure", "wrong deterministic read error"); break;
      case Fault::kMap: Check(message == "destination failure", "map error not preserved"); break;
      case Fault::kInvalidRank:
        Check(message == (fresh ? "native batch destination rank invalid" :
                                 "native route destination rank invalid"), "invalid-rank error changed");
        break;
      default: Check(message == "duplicate route write", "duplicate error not preserved"); break;
    }
  } catch (const local::InternalFault&) {
    caught = true;
    Check(S(rank) != failing_rank, "originating exception category was lost");
  }
  Check(caught, "collective route escaped after peer failure");
  reads.Caller();
  maps.Caller();
  const bool duplicate = fault == Fault::kDuplicateLocal || fault == Fault::kDuplicateRemote;
  const S payloads = duplicate && (fresh || fault == Fault::kDuplicateRemote) ? 2 : 0;
  Check(stats.redistribution_payload_exchange_calls == payloads,
        "failed route did not retain its payload drain schedule");
  if (!rank && threads > 1 && (fault == Fault::kRead || fault == Fault::kMap ||
                               fault == Fault::kInvalidRank)) {
    Check(injected_on_worker, "mapping failure was not raised by a worker");
  }
  Check(ledger->workspace_bytes() == 0, "failed route leaked workspace charge");
}
}  // namespace

int main() {
  int provided = MPI_THREAD_SINGLE;
  if (MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS) return 2;
  try {
    Check(provided >= MPI_THREAD_FUNNELED, "MPI did not provide FUNNELED");
    rt::Mpi(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    rt::Mpi(MPI_Comm_size(MPI_COMM_WORLD, &ranks));
#ifdef _OPENMP
    omp_set_dynamic(0);
    threads = omp_get_max_threads();
    Check(threads >= 1 && threads < 8, "use between one and seven OpenMP threads");
#endif
    CheckDefaultAlias();
    CheckRouting({Pattern::kUneven, {}, 3, 3, 8, 1, 1}, false);
    CheckRouting({Pattern::kUneven, {}, 3, 3, 8, 1, 1}, true);
    CheckRouting({Pattern::kBalanced, {batch, 300, 0, true}, 4, 2, 7, 1, 1}, false);
    CheckRouting({Pattern::kBalanced, {batch, 300, 0, true}, 4, 2, 7, 1, 1}, true);
    CheckRouting({Pattern::kPartial, {batch, 1024, 0, true}, 3, 4, 10, 1, 2}, true);
    CheckRouting({Pattern::kImmediate, {batch, 1024, 0, true}, 4, 5, 11, 2, 1}, true);
    for (const auto fault : {Fault::kRead, Fault::kMap, Fault::kInvalidRank,
                             Fault::kDuplicateLocal, Fault::kDuplicateRemote}) {
      CheckFailure(fault, false);
      CheckFailure(fault, true);
    }
    if (!rank) {
      std::printf("local_route_threading_test PASS ranks=%d threads=%d MPI_thread_level=%d\n",
                  ranks, threads, provided);
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "rank %d: %s\n", rank, error.what());
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  return MPI_Finalize() == MPI_SUCCESS ? 0 : 2;
}
