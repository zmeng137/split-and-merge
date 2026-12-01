#ifndef SAM_DISTRIBUTED_CHECKPOINT_INTEGRITY_BATCH_H_
#define SAM_DISTRIBUTED_CHECKPOINT_INTEGRITY_BATCH_H_

#include "distributed/checkpoint_recovery_sha256.h"
#include "local/memory_budget.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace sam::distributed::detail {

struct CheckpointIntegrityRecord {
  std::size_t offset, bytes;
  std::uint64_t expected_fnv;
  bool complex;
};

// One caller-owned contiguous read buffer is immutable until Hash returns.
// The two stream contexts advance in file order between calls; each record is
// independently checked with one persistent SHA context per admitted worker.
// This object is single-caller and cannot be used by concurrent Hash calls.
class CheckpointIntegrityBatchHasher final {
 public:
  static constexpr std::size_t kMaxRecords = 256;

  CheckpointIntegrityBatchHasher(
      std::size_t workers,
      const std::shared_ptr<sam::local::MemoryLedger> &ledger)
      : workers_(ValidateWorkers(workers)),
        reservation_(Reserve(ledger, workers_)),
        worker_state_(new Worker[workers_]) {}
  CheckpointIntegrityBatchHasher(const CheckpointIntegrityBatchHasher &) = delete;
  CheckpointIntegrityBatchHasher &operator=(
      const CheckpointIntegrityBatchHasher &) = delete;

  // Input records and output capacity are admitted by the caller. On failure,
  // output is unchanged, but both stream contexts must be discarded or reset:
  // a worker failure can occur after their successful Update operations.
  void Hash(const std::uint8_t *data, std::size_t bytes,
            const std::vector<CheckpointIntegrityRecord> &records,
            CheckpointRecoverySha256 &payload,
            CheckpointRecoverySha256 &document,
            std::vector<sam::Sha256Digest> &output) {
    Require(!records.empty() && records.size() <= kMaxRecords,
            "checkpoint integrity batch record count invalid");
    Require(data != nullptr, "checkpoint integrity batch buffer is null");
    Require(&payload != &document,
            "checkpoint integrity batch streams must be distinct");
    Require(output.capacity() >= records.size(),
            "checkpoint integrity batch output capacity is not admitted");
    std::size_t cursor = 0;
    for (const auto &record : records) {
      Require(record.offset == cursor && record.bytes != 0 &&
                  record.bytes % (record.complex ? 16 : 8) == 0 &&
                  cursor <= bytes && record.bytes <= bytes - cursor,
              "checkpoint integrity record coverage invalid");
      cursor += record.bytes;
    }
    Require(cursor == bytes, "checkpoint integrity record coverage invalid");

    errors_.fill(nullptr);
    for (std::size_t worker = 0; worker < workers_; ++worker)
      worker_state_[worker].used = false;
    const int jobs = static_cast<int>(records.size()) + 2;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(static_cast<int>(workers_))
#endif
    for (int job = 0; job < jobs; ++job) {
      std::size_t worker = 0;
#ifdef _OPENMP
      worker = static_cast<std::size_t>(omp_get_thread_num());
#endif
      worker_state_[worker].used = true;
      // Exceptions must never leave an OpenMP structured block. Each job owns
      // one error/result slot; the implicit loop barrier precedes inspection.
      try {
        if (job == 0) payload.Update(data, bytes);
        else if (job == 1) document.Update(data, bytes);
        else {
          const auto ordinal = static_cast<std::size_t>(job - 2);
          const auto &record = records[ordinal];
          auto &sha = worker_state_[worker].sha;
          sha.Reset();
          sha.Update(data + record.offset, record.bytes);
          CheckRecord(data + record.offset, record);
          pending_[ordinal] = sha.Final();
        }
      } catch (...) {
        errors_[static_cast<std::size_t>(job)] = std::current_exception();
      }
    }
    std::size_t observed = 0;
    for (std::size_t worker = 0; worker < workers_; ++worker)
      if (worker_state_[worker].used) ++observed;
    observed_threads_ = std::max(observed_threads_, observed);
    for (int job = 0; job < jobs; ++job)
      if (errors_[static_cast<std::size_t>(job)])
        std::rethrow_exception(errors_[static_cast<std::size_t>(job)]);
    // resize cannot allocate: the capacity guard runs before the first job.
    output.resize(records.size());
    std::copy_n(pending_.begin(), records.size(), output.begin());
  }

  // Maximum number of workers which actually executed jobs in one batch.
  std::size_t observed_threads() const noexcept { return observed_threads_; }

 private:
  struct Worker {
    CheckpointRecoverySha256 sha;
    bool used = false;
  };
  static void Require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
  }
  static std::size_t ValidateWorkers(std::size_t workers) {
    Require(workers != 0 &&
                workers <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
            "checkpoint integrity batch worker count invalid");
#ifndef _OPENMP
    Require(workers == 1,
            "checkpoint integrity parallel workers require OpenMP support");
#endif
    return workers;
  }
  static sam::local::MemoryReservation Reserve(
      const std::shared_ptr<sam::local::MemoryLedger> &ledger,
      std::size_t workers) {
    Require(static_cast<bool>(ledger),
            "checkpoint integrity batch requires memory ledger");
    // EVP contexts have opaque storage: preserve the established conservative
    // 8192-byte allowance, in addition to visible worker and fixed job storage.
    constexpr std::size_t per_worker = 8192 + sizeof(Worker);
    constexpr std::size_t fixed =
        sizeof(std::array<sam::Sha256Digest, kMaxRecords>) +
        sizeof(std::array<std::exception_ptr, kMaxRecords + 2>) + 256;
    Require(workers <= (std::numeric_limits<std::size_t>::max() - fixed) / per_worker,
            "checkpoint integrity batch worker memory overflow");
    return ledger->ReserveWorkspace(fixed + workers * per_worker);
  }
  static std::uint64_t LittleEndianBits(const std::uint8_t *data) noexcept {
#if defined(_WIN32) || (defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    std::uint64_t bits;
    std::memcpy(&bits, data, sizeof(bits));
    return bits;
#else
    std::uint64_t bits = 0;
    for (unsigned byte = 0; byte < 8; ++byte)
      bits |= static_cast<std::uint64_t>(data[byte]) << (8 * byte);
    return bits;
#endif
  }
  static void CheckRecord(const std::uint8_t *data,
                          const CheckpointIntegrityRecord &record) {
    std::uint64_t fnv = 1469598103934665603ULL;
    for (std::size_t offset = 0; offset < record.bytes; offset += 8) {
      const auto bits = LittleEndianBits(data + offset);
      // The checkpoint encodes IEEE binary64, regardless of host endian.
      // Exponent-all-ones rejects either infinity and every NaN encoding.
      const bool finite = (bits & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
      const bool nonnegative = (bits & 0x8000000000000000ULL) == 0 ||
                               (bits & 0x7fffffffffffffffULL) == 0;
      Require(finite && (record.complex || nonnegative),
              "checkpoint integrity source contains invalid values");
      for (unsigned byte = 0; byte < 8; ++byte) {
        fnv ^= data[offset + byte];
        fnv *= 1099511628211ULL;
      }
    }
    Require(fnv == record.expected_fnv,
            "checkpoint integrity source FNV mismatch");
  }

  std::size_t workers_;
  sam::local::MemoryReservation reservation_;
  std::unique_ptr<Worker[]> worker_state_;
  std::array<sam::Sha256Digest, kMaxRecords> pending_{};
  std::array<std::exception_ptr, kMaxRecords + 2> errors_{};
  std::size_t observed_threads_ = 0;
};

}  // namespace sam::distributed::detail
#endif
