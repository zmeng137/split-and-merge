#ifndef SAM_APP_ASYNC_LAYER_SCALAR_WRITER_H_
#define SAM_APP_ASYNC_LAYER_SCALAR_WRITER_H_

#include "distributed/canonical_distributed_checkpoint_v2.h"
#include "distributed/layer_scalar_record.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string_view>
#include <thread>

namespace sam::app {

/** @brief Lossless, bounded, single-producer asynchronous layer diagnostics.
 *
 * Construction preallocates immutable layer values and canonical truncation
 * events. Reserve the whole run to allow the worker to lag every layer. Append
 * copies O(count) event values and performs no allocation,
 * lock acquisition, formatting, or output wait. Only the worker invokes Sink;
 * the view is valid only during that invocation. Sink must consume the entire
 * view or throw; a partial write followed by an exception is never retried.
 *
 * Append, Finish and destruction belong to one producer/owner and must not run
 * concurrently. healthy() may be queried concurrently. Sink must not reenter
 * the writer. No MPI calls or tensor references are used. Finish/destruction can
 * block until the sink returns; successful Finish is required to report output
 * success. This is an in-memory buffer, not crash-durable checkpoint storage.
 */
class AsyncLayerScalarWriter {
 public:
  using Sink = std::function<void(std::string_view)>;

  /** @brief Preallocate layer and event capacities and start one worker.
   * Both capacities may be zero. truncation_capacity bounds the sum of event
   * counts over the entire run, not the largest layer. No slots are recycled.
   * @throws std::invalid_argument for an empty sink; allocation/thread startup
   * failures propagate before construction succeeds.
   */
  AsyncLayerScalarWriter(std::size_t capacity, Sink sink,
                         std::size_t truncation_capacity = 0);

  /** @brief Drain and join; suppress failures, which must be checked via Finish. */
  ~AsyncLayerScalarWriter() noexcept;

  AsyncLayerScalarWriter(const AsyncLayerScalarWriter&) = delete;
  AsyncLayerScalarWriter& operator=(const AsyncLayerScalarWriter&) = delete;

  /** @brief Copy and publish a layer and its events without waiting on Sink.
   * Nonzero count requires a valid contiguous events array. When events is
   * nonnull, count must equal record.truncation_count. Copies are owned before
   * publication, so the input can be changed or freed when Append returns.
   * Legacy nullptr/zero calls are allowed: omitted nonempty event details are
   * serialized as truncations:null, whereas a true zero-event layer emits [].
   * @return False on overflow, nonfinite weight, append after Finish or an
   * observed previous failure. Accepted records remain immutable. A concurrent
   * sink failure may be detected later by healthy() or Finish().
   */
  bool Append(const distributed::LayerScalarRecord& record,
              const distributed::TruncationJournalRecord* events = nullptr,
              std::size_t count = 0) noexcept;

  /** @brief Whether no failure has yet been observed; not a durability receipt. */
  bool healthy() const noexcept;

  /** @brief Stop appending, drain accepted records and join; safely repeatable.
   * @throws The first saved failure: original worker exception, length_error for
   * capacity overflow, invalid_argument for invalid/nonfinite diagnostics, or
   * logic_error for append after Finish. A sink failure prevents further writes. Producer
   * validation failures still drain the previously accepted prefix.
   */
  void Finish();

 private:
  enum class Failure {
    kNone, kWorker, kCapacity, kEventCapacity, kNonfinite, kEventInput, kClosed
  };

  struct EventRange {
    std::size_t offset = 0;
    std::size_t count = 0;
  };

  void RecordFailure(Failure failure) noexcept;
  void Run() noexcept;

  const std::size_t capacity_;
  std::unique_ptr<distributed::LayerScalarRecord[]> records_;
  const std::size_t truncation_capacity_;
  std::unique_ptr<distributed::TruncationJournalRecord[]> events_;
  std::unique_ptr<EventRange[]> event_ranges_;
  std::size_t events_written_ = 0;  // Producer only; ranges publish worker offsets.
  Sink sink_;
  std::atomic<std::size_t> published_{0};
  std::atomic<bool> finished_{false};
  std::atomic<Failure> failure_{Failure::kNone};
  std::exception_ptr worker_exception_;  // Read by owner only after join.
  std::mutex wake_mutex_;  // Used only by the consumer while idle.
  std::condition_variable wake_;
  std::thread worker_;  // Last: every worker dependency is initialized first.
};

}  // namespace sam::app
#endif  // SAM_APP_ASYNC_LAYER_SCALAR_WRITER_H_
