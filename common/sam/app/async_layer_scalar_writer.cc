#include "app/async_layer_scalar_writer.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <type_traits>
#include <utility>

#if !defined(_WIN32)
#include <pthread.h>
#include <signal.h>
#endif

namespace sam::app {
namespace {

constexpr std::size_t kBatchRecords = 64;
static_assert(std::is_trivially_copyable_v<distributed::TruncationJournalRecord>,
              "Canonical truncation events must remain allocation-free values");

/** @brief Let broken pipes reach Sink as EPIPE without changing process policy. */
void BlockWorkerBrokenPipeSignal() {
#if !defined(_WIN32)
  sigset_t signals;
  if (sigemptyset(&signals) != 0 || sigaddset(&signals, SIGPIPE) != 0) {
    throw std::system_error(errno, std::generic_category(),
                            "cannot prepare scalar writer signal mask");
  }
  const int error = pthread_sigmask(SIG_BLOCK, &signals, nullptr);
  if (error != 0) {
    throw std::system_error(error, std::generic_category(),
                            "cannot block scalar writer SIGPIPE");
  }
  // This dedicated thread never restores the mask: any write-generated pending
  // SIGPIPE is discarded when the thread exits, including the failure path.
#endif
}

/** @brief Format finite diagnostics with locale-independent exact round trips. */
void FormatRecord(const distributed::LayerScalarRecord& record,
                  const distributed::TruncationJournalRecord* events,
                  const std::size_t count, std::ostream& output) {
  output << "{\"schema\":\"sam.layer_scalars.v1\""
         << ",\"completed_layer_count\":" << record.completed_layer_count
         << ",\"actual_max_chi\":" << record.actual_max_chi
         << ",\"peak_retained_chi\":" << record.peak_retained_chi
         << ",\"truncation_count\":" << record.truncation_count
         << ",\"discarded_weight_sum\":" << record.discarded_weight_sum
         << ",\"discarded_weight_max\":" << record.discarded_weight_max
         << ",\"cumulative_discarded_weight_sum\":"
         << record.cumulative_discarded_weight_sum
         << ",\"hit_rank_cap\":" << record.hit_rank_cap
         << ",\"tolerance_satisfied\":" << record.tolerance_satisfied
         << ",\"layer_compute_nanoseconds\":" << record.layer_compute_nanoseconds
         << ",\"elapsed_nanoseconds\":" << record.elapsed_nanoseconds
         << ",\"truncations\":";
  if (count == 0 && record.truncation_count != 0) {
    output << "null}\n";
    return;
  }
  output << '[';
  for (std::size_t index = 0; index < count; ++index) {
    if (index != 0) output << ',';
    const auto& event = events[index];
    output << "{\"layer_ordinal\":" << event.layer_ordinal
           << ",\"occurrence_ordinal\":" << event.occurrence_ordinal
           << ",\"full_rank\":" << event.full_rank
           << ",\"retained_rank\":" << event.retained_rank
           << ",\"relative_discarded_weight\":" << event.relative_discarded_weight
           << ",\"tolerance_satisfied\":" << event.tolerance_satisfied
           << ",\"hit_rank_cap\":" << event.hit_rank_cap
           << ",\"evidence_fingerprint\":" << event.evidence_fingerprint << '}';
  }
  output << "]}\n";
}

}  // namespace

AsyncLayerScalarWriter::AsyncLayerScalarWriter(const std::size_t capacity,
                                               Sink sink,
                                               const std::size_t truncation_capacity)
    : capacity_(capacity),
      records_(std::make_unique<distributed::LayerScalarRecord[]>(capacity)),
      truncation_capacity_(truncation_capacity),
      events_(std::make_unique<distributed::TruncationJournalRecord[]>(truncation_capacity)),
      event_ranges_(std::make_unique<EventRange[]>(capacity)),
      sink_(std::move(sink)) {
  if (!sink_) throw std::invalid_argument("layer scalar writer requires a sink");
  worker_ = std::thread(&AsyncLayerScalarWriter::Run, this);
}

AsyncLayerScalarWriter::~AsyncLayerScalarWriter() noexcept {
  try {
    Finish();
  } catch (...) {
    // Finish joins before reporting output failures. The owner must call Finish
    // explicitly when the output success or failure affects the run outcome.
  }
}

void AsyncLayerScalarWriter::RecordFailure(const Failure failure) noexcept {
  Failure expected = Failure::kNone;
  failure_.compare_exchange_strong(expected, failure, std::memory_order_release,
                                   std::memory_order_relaxed);
  wake_.notify_one();
}

bool AsyncLayerScalarWriter::Append(
    const distributed::LayerScalarRecord& record,
    const distributed::TruncationJournalRecord* events,
    const std::size_t count) noexcept {
  if (!healthy()) return false;
  if (finished_.load(std::memory_order_relaxed)) {
    RecordFailure(Failure::kClosed);
    return false;
  }
  if (!std::isfinite(record.discarded_weight_sum) ||
      !std::isfinite(record.discarded_weight_max) ||
      !std::isfinite(record.cumulative_discarded_weight_sum)) {
    RecordFailure(Failure::kNonfinite);
    return false;
  }
  const std::size_t position = published_.load(std::memory_order_relaxed);
  if (position == capacity_) {
    RecordFailure(Failure::kCapacity);
    return false;
  }
  if ((count != 0 && events == nullptr) ||
      (events != nullptr && count != record.truncation_count)) {
    RecordFailure(Failure::kEventInput);
    return false;
  }
  if (count > truncation_capacity_ - events_written_) {
    RecordFailure(Failure::kEventCapacity);
    return false;
  }
  for (std::size_t index = 0; index < count; ++index) {
    if (!std::isfinite(events[index].relative_discarded_weight)) {
      RecordFailure(Failure::kNonfinite);
      return false;
    }
  }
  // Validate the complete range before publishing any part of the new layer.
  if (count != 0) std::copy_n(events, count, events_.get() + events_written_);
  event_ranges_[position] = EventRange{events_written_, count};
  events_written_ += count;
  records_[position] = record;
  published_.store(position + 1, std::memory_order_release);
  wake_.notify_one();
  return true;
}

bool AsyncLayerScalarWriter::healthy() const noexcept {
  return failure_.load(std::memory_order_acquire) == Failure::kNone;
}

void AsyncLayerScalarWriter::Finish() {
  finished_.store(true, std::memory_order_release);
  wake_.notify_one();
  if (worker_.joinable()) worker_.join();
  switch (failure_.load(std::memory_order_acquire)) {
    case Failure::kNone:
      return;
    case Failure::kWorker:
      std::rethrow_exception(worker_exception_);
    case Failure::kCapacity:
      throw std::length_error("layer scalar writer capacity exceeded");
    case Failure::kEventCapacity:
      throw std::length_error("layer scalar writer truncation capacity exceeded");
    case Failure::kEventInput:
      throw std::invalid_argument("layer scalar writer invalid truncation event range");
    case Failure::kNonfinite:
      throw std::invalid_argument("layer scalar writer received nonfinite diagnostic");
    case Failure::kClosed:
      throw std::logic_error("layer scalar writer append after Finish");
  }
}

void AsyncLayerScalarWriter::Run() noexcept {
  try {
    BlockWorkerBrokenPipeSignal();
    std::size_t consumed = 0;
    for (;;) {
      // Read completion before publication: seeing Finish must also expose its
      // preceding final Append, so a tail record cannot be skipped on shutdown.
      const bool finishing = finished_.load(std::memory_order_acquire);
      const std::size_t available = published_.load(std::memory_order_acquire);
      if (consumed < available) {
        const std::size_t end = consumed + std::min(kBatchRecords, available - consumed);
        std::ostringstream batch;
        batch.imbue(std::locale::classic());
        batch.exceptions(std::ios::badbit | std::ios::failbit);
        batch << std::setprecision(std::numeric_limits<double>::max_digits10)
              << std::boolalpha;
        for (; consumed < end; ++consumed) {
          const auto& range = event_ranges_[consumed];
          const auto* events = range.count == 0 ? nullptr : events_.get() + range.offset;
          FormatRecord(records_[consumed], events, range.count, batch);
        }
        const std::string text = batch.str();
        sink_(text);  // No shared lock is held during formatting or output.
        continue;
      }
      if (finishing) return;
      std::unique_lock<std::mutex> lock(wake_mutex_);
      // The producer never takes wake_mutex_. A timed predicate wait bounds a
      // possible lost notification between checking the predicate and sleeping.
      wake_.wait_for(lock, std::chrono::milliseconds(10), [&] {
        return finished_.load(std::memory_order_acquire) ||
               published_.load(std::memory_order_acquire) != consumed;
      });
    }
  } catch (...) {
    worker_exception_ = std::current_exception();
    RecordFailure(Failure::kWorker);
  }
}

}  // namespace sam::app
