#include "mps/local/cross_block_gate_plan.h"

#include <utility>

namespace sam::local {

EndpointBinding::EndpointBinding(std::size_t site, BlockSide side,
                                 std::size_t local_position)
    : site_(site), side_(side), local_position_(local_position) {}

std::size_t EndpointBinding::site() const noexcept { return site_; }
BlockSide EndpointBinding::side() const noexcept { return side_; }
std::size_t EndpointBinding::local_position() const noexcept {
  return local_position_;
}

AuthenticatedLocalOneSiteTask::AuthenticatedLocalOneSiteTask(
    std::size_t layer_index, std::size_t gate_ordinal,
    std::size_t block_index, std::size_t block_id, EndpointBinding endpoint,
    Matrix2 matrix)
    : layer_index_(layer_index),
      gate_ordinal_(gate_ordinal),
      block_index_(block_index),
      block_id_(block_id),
      endpoint_(std::move(endpoint)),
      matrix_(std::move(matrix)) {}

std::size_t AuthenticatedLocalOneSiteTask::layer_index() const noexcept {
  return layer_index_;
}
std::size_t AuthenticatedLocalOneSiteTask::gate_ordinal() const noexcept {
  return gate_ordinal_;
}
std::size_t AuthenticatedLocalOneSiteTask::block_index() const noexcept {
  return block_index_;
}
std::size_t AuthenticatedLocalOneSiteTask::block_id() const noexcept {
  return block_id_;
}
const EndpointBinding &AuthenticatedLocalOneSiteTask::endpoint() const noexcept {
  return endpoint_;
}
const Matrix2 &AuthenticatedLocalOneSiteTask::matrix() const noexcept {
  return matrix_;
}

AuthenticatedLocalTwoSiteTask::AuthenticatedLocalTwoSiteTask(
    std::size_t layer_index, std::size_t gate_ordinal,
    std::size_t block_index, std::size_t block_id,
    EndpointBinding first_endpoint, EndpointBinding second_endpoint,
    Matrix4 matrix)
    : layer_index_(layer_index),
      gate_ordinal_(gate_ordinal),
      block_index_(block_index),
      block_id_(block_id),
      first_endpoint_(std::move(first_endpoint)),
      second_endpoint_(std::move(second_endpoint)),
      matrix_(std::move(matrix)) {}

std::size_t AuthenticatedLocalTwoSiteTask::layer_index() const noexcept {
  return layer_index_;
}
std::size_t AuthenticatedLocalTwoSiteTask::gate_ordinal() const noexcept {
  return gate_ordinal_;
}
std::size_t AuthenticatedLocalTwoSiteTask::block_index() const noexcept {
  return block_index_;
}
std::size_t AuthenticatedLocalTwoSiteTask::block_id() const noexcept {
  return block_id_;
}
const EndpointBinding &
AuthenticatedLocalTwoSiteTask::first_endpoint() const noexcept {
  return first_endpoint_;
}
const EndpointBinding &
AuthenticatedLocalTwoSiteTask::second_endpoint() const noexcept {
  return second_endpoint_;
}
const Matrix4 &AuthenticatedLocalTwoSiteTask::matrix() const noexcept {
  return matrix_;
}

CrossBlockGateTask::CrossBlockGateTask(
    std::size_t layer_index, std::size_t gate_ordinal,
    std::size_t left_block_index, std::size_t right_block_index,
    std::size_t left_block_id, std::size_t right_block_id,
    EndpointBinding first_endpoint, EndpointBinding second_endpoint,
    Matrix4 matrix)
    : layer_index_(layer_index),
      gate_ordinal_(gate_ordinal),
      left_block_index_(left_block_index),
      right_block_index_(right_block_index),
      left_block_id_(left_block_id),
      right_block_id_(right_block_id),
      first_endpoint_(std::move(first_endpoint)),
      second_endpoint_(std::move(second_endpoint)),
      matrix_(std::move(matrix)) {}

std::size_t CrossBlockGateTask::layer_index() const noexcept {
  return layer_index_;
}
std::size_t CrossBlockGateTask::gate_ordinal() const noexcept {
  return gate_ordinal_;
}
std::size_t CrossBlockGateTask::left_block_index() const noexcept {
  return left_block_index_;
}
std::size_t CrossBlockGateTask::right_block_index() const noexcept {
  return right_block_index_;
}
std::size_t CrossBlockGateTask::left_block_id() const noexcept {
  return left_block_id_;
}
std::size_t CrossBlockGateTask::right_block_id() const noexcept {
  return right_block_id_;
}
const EndpointBinding &CrossBlockGateTask::first_endpoint() const noexcept {
  return first_endpoint_;
}
const EndpointBinding &CrossBlockGateTask::second_endpoint() const noexcept {
  return second_endpoint_;
}
const Matrix4 &CrossBlockGateTask::matrix() const noexcept { return matrix_; }

CrossBlockGatePlan::CrossBlockGatePlan(
    std::string circuit_fingerprint, std::size_t layer_index,
    PartitionIdentity partition_identity, std::vector<CrossBlockGateTask> tasks)
    : circuit_fingerprint_(std::move(circuit_fingerprint)),
      layer_index_(layer_index),
      partition_identity_(partition_identity),
      tasks_(std::move(tasks)) {}

const std::string &CrossBlockGatePlan::circuit_fingerprint() const noexcept {
  return circuit_fingerprint_;
}
std::size_t CrossBlockGatePlan::layer_index() const noexcept {
  return layer_index_;
}
const PartitionIdentity &CrossBlockGatePlan::partition_identity() const noexcept {
  return partition_identity_;
}
const std::vector<CrossBlockGateTask> &CrossBlockGatePlan::tasks() const noexcept {
  return tasks_;
}

}  // namespace sam::local
