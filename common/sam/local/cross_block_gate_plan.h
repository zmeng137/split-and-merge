#ifndef SAM_LOCAL_CROSS_BLOCK_GATE_PLAN_H_
#define SAM_LOCAL_CROSS_BLOCK_GATE_PLAN_H_

#include "contracts/sam_types.h"
#include "local/fixed_partition_state.h"

#include <cstddef>
#include <string>
#include <vector>

namespace sam::distributed {
class DistributedLayerCompiler;
}

namespace sam::local {

class FixedPartitionTaskFactory;

/// Side of the canonical block pair bound to an ordered gate endpoint.
enum class BlockSide { kLeft, kRight };

/// Immutable physical-site binding authenticated against one partition state.
class EndpointBinding {
 public:
  EndpointBinding(const EndpointBinding &) = default;
  EndpointBinding(EndpointBinding &&) = default;
  EndpointBinding &operator=(const EndpointBinding &) = default;
  EndpointBinding &operator=(EndpointBinding &&) = default;

  std::size_t site() const noexcept;
  BlockSide side() const noexcept;
  std::size_t local_position() const noexcept;

 private:
  friend class FixedPartitionTaskFactory;
  friend class sam::distributed::DistributedLayerCompiler;
  EndpointBinding(std::size_t site, BlockSide side,
                  std::size_t local_position);

  std::size_t site_;
  BlockSide side_;
  std::size_t local_position_;
};

/// Immutable authenticated one-site task local to one fixed block.
class AuthenticatedLocalOneSiteTask {
 public:
  AuthenticatedLocalOneSiteTask(const AuthenticatedLocalOneSiteTask &) =
      default;
  AuthenticatedLocalOneSiteTask(AuthenticatedLocalOneSiteTask &&) = default;
  AuthenticatedLocalOneSiteTask &operator=(
      const AuthenticatedLocalOneSiteTask &) = default;
  AuthenticatedLocalOneSiteTask &operator=(AuthenticatedLocalOneSiteTask &&) =
      default;

  std::size_t layer_index() const noexcept;
  std::size_t gate_ordinal() const noexcept;
  std::size_t block_index() const noexcept;
  std::size_t block_id() const noexcept;
  const EndpointBinding &endpoint() const noexcept;
  const Matrix2 &matrix() const noexcept;

 private:
  friend class FixedPartitionTaskFactory;
  friend class sam::distributed::DistributedLayerCompiler;
  AuthenticatedLocalOneSiteTask(
      std::size_t layer_index, std::size_t gate_ordinal,
      std::size_t block_index, std::size_t block_id, EndpointBinding endpoint,
      Matrix2 matrix);

  std::size_t layer_index_;
  std::size_t gate_ordinal_;
  std::size_t block_index_;
  std::size_t block_id_;
  EndpointBinding endpoint_;
  Matrix2 matrix_;
};

/// Immutable authenticated two-site task local to one fixed block.
class AuthenticatedLocalTwoSiteTask {
 public:
  AuthenticatedLocalTwoSiteTask(const AuthenticatedLocalTwoSiteTask &) =
      default;
  AuthenticatedLocalTwoSiteTask(AuthenticatedLocalTwoSiteTask &&) = default;
  AuthenticatedLocalTwoSiteTask &operator=(
      const AuthenticatedLocalTwoSiteTask &) = default;
  AuthenticatedLocalTwoSiteTask &operator=(AuthenticatedLocalTwoSiteTask &&) =
      default;

  std::size_t layer_index() const noexcept;
  std::size_t gate_ordinal() const noexcept;
  std::size_t block_index() const noexcept;
  std::size_t block_id() const noexcept;
  const EndpointBinding &first_endpoint() const noexcept;
  const EndpointBinding &second_endpoint() const noexcept;
  const Matrix4 &matrix() const noexcept;

 private:
  friend class FixedPartitionTaskFactory;
  friend class sam::distributed::DistributedLayerCompiler;
  AuthenticatedLocalTwoSiteTask(
      std::size_t layer_index, std::size_t gate_ordinal,
      std::size_t block_index, std::size_t block_id,
      EndpointBinding first_endpoint, EndpointBinding second_endpoint,
      Matrix4 matrix);

  std::size_t layer_index_;
  std::size_t gate_ordinal_;
  std::size_t block_index_;
  std::size_t block_id_;
  EndpointBinding first_endpoint_;
  EndpointBinding second_endpoint_;
  Matrix4 matrix_;
};

/// Immutable authenticated task whose endpoints span adjacent fixed blocks.
class CrossBlockGateTask {
 public:
  CrossBlockGateTask(const CrossBlockGateTask &) = default;
  CrossBlockGateTask(CrossBlockGateTask &&) = default;
  CrossBlockGateTask &operator=(const CrossBlockGateTask &) = default;
  CrossBlockGateTask &operator=(CrossBlockGateTask &&) = default;

  std::size_t layer_index() const noexcept;
  std::size_t gate_ordinal() const noexcept;
  std::size_t left_block_index() const noexcept;
  std::size_t right_block_index() const noexcept;
  std::size_t left_block_id() const noexcept;
  std::size_t right_block_id() const noexcept;
  const EndpointBinding &first_endpoint() const noexcept;
  const EndpointBinding &second_endpoint() const noexcept;
  const Matrix4 &matrix() const noexcept;

 private:
  friend class FixedPartitionTaskFactory;
  friend class sam::distributed::DistributedLayerCompiler;
  CrossBlockGateTask(
      std::size_t layer_index, std::size_t gate_ordinal,
      std::size_t left_block_index, std::size_t right_block_index,
      std::size_t left_block_id, std::size_t right_block_id,
      EndpointBinding first_endpoint, EndpointBinding second_endpoint,
      Matrix4 matrix);

  std::size_t layer_index_;
  std::size_t gate_ordinal_;
  std::size_t left_block_index_;
  std::size_t right_block_index_;
  std::size_t left_block_id_;
  std::size_t right_block_id_;
  EndpointBinding first_endpoint_;
  EndpointBinding second_endpoint_;
  Matrix4 matrix_;
};

/// Cross-block projection of one authenticated fixed-partition layer.
class CrossBlockGatePlan {
 public:
  CrossBlockGatePlan(const CrossBlockGatePlan &) = default;
  CrossBlockGatePlan(CrossBlockGatePlan &&) = delete;
  CrossBlockGatePlan &operator=(const CrossBlockGatePlan &) = default;
  CrossBlockGatePlan &operator=(CrossBlockGatePlan &&) = delete;

  const std::string &circuit_fingerprint() const noexcept;
  std::size_t layer_index() const noexcept;
  const PartitionIdentity &partition_identity() const noexcept;
  const std::vector<CrossBlockGateTask> &tasks() const noexcept;

 private:
  friend class FixedPartitionTaskFactory;
  CrossBlockGatePlan(std::string circuit_fingerprint,
                     std::size_t layer_index,
                     PartitionIdentity partition_identity,
                     std::vector<CrossBlockGateTask> tasks);

  std::string circuit_fingerprint_;
  std::size_t layer_index_;
  PartitionIdentity partition_identity_;
  std::vector<CrossBlockGateTask> tasks_;
};

}  // namespace sam::local

#endif  // SAM_LOCAL_CROSS_BLOCK_GATE_PLAN_H_
