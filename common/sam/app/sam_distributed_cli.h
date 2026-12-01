#ifndef SAM_APP_SAM_DISTRIBUTED_CLI_H_
#define SAM_APP_SAM_DISTRIBUTED_CLI_H_

#include "app/sam_stage6_product_options.h"
#include "distributed/mps_output_policy.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace sam::app {

enum class SamDistributedCliCommandKind : std::uint8_t {
  kRun = 0,
  kResume = 1,
  kInspect = 2,
  kValidateOverlap = 3,
};

/// Parsed command paths and explicit user controls.
///
/// Circuit and partition JSON validation belongs to their existing schemas;
/// this boundary only authenticates command shape and numeric controls.
struct SamDistributedCliCommand final {
  SamDistributedCliCommandKind kind = SamDistributedCliCommandKind::kInspect;
  std::string circuit_path;
  std::string partition_path;
  std::string checkpoint_path;
  std::string checkpoint_root;
  std::string platform_validation_path;
  std::string dynamic_partition_schedule_path;
  std::string retention_kind;
  std::optional<double> truncation_tolerance;
  std::optional<std::size_t> maximum_bond_dimension;
  std::optional<std::size_t> memory_bytes_per_rank = std::nullopt;
  std::optional<std::size_t> scheduler_allocation_limit_bytes = std::nullopt;
  std::size_t norm_every_layers = 0;
  std::size_t max_sites = 0;
  std::optional<double> max_fidelity_error;
  bool performance_profile_enabled = false;
  distributed::MpsOutputPolicy mps_output =
      distributed::MpsOutputPolicy::kFull;
  std::size_t mps_every_layers = 0;
};

struct SamDistributedCliOutcome final {
  int exit_code;
  std::string rank_zero_summary;
};

/// Product-specific runtime behind one shared command parser.
class SamDistributedCliRuntime {
 public:
  virtual ~SamDistributedCliRuntime() = default;
  virtual std::size_t logical_rank() const noexcept = 0;
  virtual std::size_t logical_size() const noexcept = 0;
  virtual void AgreeCommand(std::uint64_t fingerprint) = 0;
  virtual SamDistributedCliOutcome Execute(
      const SamDistributedCliCommand &command) = 0;
};

/// Deterministic identity agreed before output creation.
std::uint64_t SamDistributedCliCommandFingerprint(
    const SamDistributedCliCommand &command) noexcept;

/// Shared local/MPI command semantics. Rank zero alone prints summaries.
int RunSamDistributedCli(int argc, char **argv,
                         SamDistributedCliRuntime *runtime) noexcept;

}  // namespace sam::app

#endif  // SAM_APP_SAM_DISTRIBUTED_CLI_H_
