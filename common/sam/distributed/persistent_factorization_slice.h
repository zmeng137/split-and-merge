#ifndef SAM_DISTRIBUTED_PERSISTENT_FACTORIZATION_SLICE_H_
#define SAM_DISTRIBUTED_PERSISTENT_FACTORIZATION_SLICE_H_

#include "distributed/collective_safe_factorization.h"
#include "distributed/collective_transport.h"
#include "distributed/matrix_view_plan.h"
#include "distributed/persistent_tensor_layout.h"
#include "distributed/persistent_matrix_redistribution.h"
#include "local/memory_budget.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

namespace sam::distributed {

enum class LambdaAbsorptionMode { kNone, kLeft, kRight };

struct PersistentFactorizationRequest {
  std::shared_ptr<const MatrixViewPlanV1> matrix_view;
  FactorizationSide side;
  LambdaAbsorptionMode lambda_absorption;
  double tolerance;
  std::optional<std::size_t> chi_max;
  std::uint64_t successor_generation;
  /// Required only for kLeft. The replicated vector is authenticated across
  /// the process group before any numerical provider is entered.
  std::shared_ptr<const std::vector<double>> absorbed_lambda = nullptr;
  /// Maximum complex values carried by one external redistribution frame.
  std::size_t maximum_redistribution_message_elements = 64;
  bool fixed_rank = false;
};

struct PersistentSvdSuccessor;
struct PersistentSvdMatrixSuccessor;

class PersistentSchmidtStorage final {
 public:
  bool replicated() const noexcept;
  std::size_t global_size() const noexcept;
  std::size_t local_begin() const noexcept;
  const std::vector<double> &local_values() const noexcept;
  std::uint64_t checksum() const noexcept;

 private:
  PersistentSchmidtStorage(bool replicated, std::size_t global_size,
                           std::size_t local_begin,
                           LeasedBuffer<double> local_values,
                           std::uint64_t checksum) noexcept;
  friend struct PersistentSvdSuccessor;
  friend PersistentSvdSuccessor ExecutePersistentSvdSlice(
      const PersistentDistributedTensor &,
      const PersistentFactorizationRequest &, const DistributedSvdBackend &,
      CollectiveTransport &,
      const std::shared_ptr<sam::local::MemoryLedger> &,
      sam::benchmark::PerformanceProfileRecorder *);
  friend PersistentSvdSuccessor ExecutePersistentSvdSlice(
      const PersistentDistributedTensorView &,
      const PersistentFactorizationRequest &, const DistributedSvdBackend &,
      CollectiveTransport &,
      const std::shared_ptr<sam::local::MemoryLedger> &,
      sam::benchmark::PerformanceProfileRecorder *);
  friend class detail::PersistentFactorizationMatrixAccess;
  bool replicated_;
  std::size_t global_size_;
  std::size_t local_begin_;
  LeasedBuffer<double> local_values_;
  std::uint64_t checksum_;
};

struct PersistentSvdSuccessor {
  PersistentDistributedTensor left_gamma;
  PersistentSchmidtStorage lambda;
  PersistentDistributedTensor right_gamma;
  std::size_t retained_rank;
  double discarded_weight;
};

/// Unpublished Gamma factors retained in their provider matrix packing.
struct PersistentSvdMatrixSuccessor {
  PersistentDistributedMatrix left_gamma;
  PersistentSchmidtStorage lambda;
  PersistentDistributedMatrix right_gamma;
  std::size_t retained_rank;
  double discarded_weight;
};

PersistentSvdMatrixSuccessor ExecutePersistentSvdMatrixSlice(
    const PersistentDistributedTensorView &source,
    const PersistentFactorizationRequest &request,
    const DistributedSvdBackend &backend, CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile = nullptr);

/// Consumes unpublished matrix storage, including on failure.
PersistentSvdMatrixSuccessor ExecutePersistentSvdMatrixSlice(
    PersistentDistributedMatrix &&source,
    const PersistentFactorizationRequest &request,
    const DistributedSvdBackend &backend, CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile = nullptr);
struct PersistentQrLqSuccessor {
  PersistentDistributedTensor boundary_factor;
  LeasedBuffer<sam::Complex> local_triangular_factor;
  std::array<std::size_t, 2> triangular_global_shape;
  FactorizationSide side;
};

PersistentSvdSuccessor ExecutePersistentSvdSlice(
    const PersistentDistributedTensor &source,
    const PersistentFactorizationRequest &request,
    const DistributedSvdBackend &backend, CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile = nullptr);

PersistentSvdSuccessor ExecutePersistentSvdSlice(
    const PersistentDistributedTensorView &source,
    const PersistentFactorizationRequest &request,
    const DistributedSvdBackend &backend, CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile = nullptr);

PersistentQrLqSuccessor ExecutePersistentQrOrLqSlice(
    const PersistentDistributedTensor &source,
    const PersistentFactorizationRequest &request,
    DistributedOrthogonalizationBackend &backend,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile =
        nullptr);

PersistentQrLqSuccessor ExecutePersistentQrOrLqSlice(
    const PersistentDistributedTensorView &source,
    const PersistentFactorizationRequest &request,
    DistributedOrthogonalizationBackend &backend,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile =
        nullptr);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_PERSISTENT_FACTORIZATION_SLICE_H_
