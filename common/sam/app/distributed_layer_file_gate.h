#ifndef SAM_APP_DISTRIBUTED_LAYER_FILE_GATE_H_
#define SAM_APP_DISTRIBUTED_LAYER_FILE_GATE_H_

#include "distributed/distributed_circuit_runner.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>

namespace sam::app {

/// Immutable authority for one rank in a shared file-based validation gate.
struct DistributedLayerFileGateOptions final {
  std::filesystem::path root;
  std::size_t logical_rank;
  std::size_t logical_size;
  std::uint64_t run_identity;
};

/// Publishes post-checkpoint readiness and waits for an authenticated external
/// release token. Methods are no-throw and never call MPI.
class DistributedLayerFileGate final
    : public sam::distributed::DistributedRunGate {
 public:
  explicit DistributedLayerFileGate(DistributedLayerFileGateOptions options);

  std::uint64_t configuration_fingerprint() const noexcept override;
  bool PublishReady(const sam::distributed::DistributedRunObservation
                        &observation) noexcept override;
  bool WaitForRelease(const sam::distributed::DistributedRunObservation
                          &observation) noexcept override;

 private:
  DistributedLayerFileGateOptions options_;
  std::uint64_t configuration_fingerprint_;
};

}  // namespace sam::app

#endif  // SAM_APP_DISTRIBUTED_LAYER_FILE_GATE_H_
