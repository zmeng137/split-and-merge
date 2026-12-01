#include "contracts/circuit_ir.h"
#include "contracts/gate_matrix.h"
#include "contracts/topology.h"
#include "distributed/adaptive_core_svd_orchestrator.h"
#include "distributed/distributed_block_mps.h"
#include "distributed/fixed_partition_backend_factory.h"
#include "distributed/process_group_placement.h"
#include "local/authenticated_gate_factory.h"
#include "local/dense_block_state.h"
#include "local/fixed_partition_layer_schedule.h"
#include "local/lapack_factorization_backend.h"
#include "platform/generic_fixed_partition_backend_factory.h"
#include "platform/generic_mpi_qualification.h"
#include "platform/generic_mpi_runtime_evidence.h"
#include "platform/mpi_collective_transport.h"
#include "platform/mpi_distributed_core_construction_provider.h"
#include "platform/scalapack_block_cyclic_layout.h"
#include "platform/scalapack_distributed_orthogonalization_provider.h"
#include "platform/scalapack_distributed_svd_provider.h"
#include "resource/adaptive_core_svd_policy.h"
#include "resource/core_svd_backend_registry.h"
#include "resource/factorization_mapping_estimator.h"
#include "resource/resource_inventory.h"
#include "resource/thread_mapping.h"
#include "sam_x86/qualification/reference_distributed_occurrence_dense.h"
#include "sam_lingsheng/validation/collective_prepare.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace {

using sam::Complex;
using sam::Matrix2;
using sam::Matrix4;
using namespace sam::distributed;
using namespace sam::resource;

constexpr std::size_t kBudget = std::size_t{1} << 30U;
constexpr double kTruncationTolerance = 0.05;
constexpr double kFullRankInfidelityBound = 1.0e-10;
constexpr double kPairwiseInfidelityBound = 1.0e-11;
constexpr double kTruncatedInfidelityBound = 0.05;
constexpr const char *kGroupId = "stage4-product.group";
constexpr const char *kProviderVersion = "generic-product-v1";
constexpr const char *kBuildManifest = "generic-netlib-complex128-lp64";
constexpr const char *kQualificationWorkload =
    "generic-stage4-bounded-qualification-v5";

std::uint64_t g_assertions = 0;

/// Agree every local preparation before the next fixture collective.
template<class F> void PrepareQualificationFixture(MPI_Comm comm,const char* phase,F body) {
  sam::lingsheng::validation::CollectivePrepare(comm,phase,std::move(body));
}

struct CheckState {
  int world_rank = 0;
  int failures = 0;
  std::string scenario;

  void Check(const bool condition, const std::string_view message) {
    ++g_assertions;
    if (condition) return;
    std::cerr << "rank " << world_rank << " scenario " << scenario << ": "
              << message << '\n';
    ++failures;
  }
};

struct OccurrenceArtifact {
  std::size_t rank_count = 0;
  sam::platform::GenericMpiQualificationShape shape{};
  std::size_t truncated_rank = 0;
  std::vector<Complex> full_rank_state;
  std::vector<Complex> truncated_state;
};

struct QualificationFixture {
  sam::platform::GenericMpiQualificationShape shape;
  std::vector<Complex> left;
  std::vector<Complex> right;
  std::vector<double> spectrum;
};

Complex QualificationValue(const std::size_t index,
                           const std::size_t salt) {
  const auto real_word = (37 * index + 17 * salt + 11) % 101;
  const auto imag_word = (29 * index + 23 * salt + 7) % 97;
  return {static_cast<double>(real_word + 1) / 113.0,
          static_cast<double>(imag_word) / 127.0};
}

QualificationFixture BuildQualificationFixture(const std::size_t ranks) {
  const auto shape =
      sam::platform::BuildGenericMpiQualificationShape(ranks);
  std::vector<Complex> left(
      2 * shape.exterior_rank * shape.middle_rank);
  std::vector<Complex> right(
      2 * shape.middle_rank * shape.exterior_rank);
  for (std::size_t index = 0; index < left.size(); ++index) {
    left[index] = QualificationValue(index, 1);
  }
  for (std::size_t index = 0; index < right.size(); ++index) {
    right[index] = QualificationValue(index, 2);
  }
  return {shape, std::move(left), std::move(right), {1.0, 0.37}};
}

enum class HostileMutation {
  kNone,
  kOwner,
  kBlockCyclicOffset,
  kCollectivePhase,
  kFoldedCoordinate,
  kRetentionDecision,
};

[[maybe_unused]] HostileMutation ParseHostile(const std::string_view value) {
  if (value == "owner") return HostileMutation::kOwner;
  if (value == "block-cyclic") return HostileMutation::kBlockCyclicOffset;
  if (value == "phase") return HostileMutation::kCollectivePhase;
  if (value == "folded") return HostileMutation::kFoldedCoordinate;
  if (value == "retention") return HostileMutation::kRetentionDecision;
  throw std::invalid_argument("unknown Stage 4 hostile mutation");
}

std::vector<std::size_t> NonidentityWorldOrder(const std::size_t count) {
  std::vector<std::size_t> result(count);
  std::iota(result.begin(), result.end(), std::size_t{0});
  if (count > 1) std::rotate(result.begin(), result.begin() + 1, result.end());
  return result;
}

std::vector<std::size_t> LogicalRanks(const std::size_t count) {
  std::vector<std::size_t> result(count);
  std::iota(result.begin(), result.end(), std::size_t{0});
  return result;
}

ResourceInventory MakeInventory(const std::size_t ranks) {
  std::vector<std::size_t> cpus(ranks);
  std::iota(cpus.begin(), cpus.end(), std::size_t{0});
  return BuildResourceInventory(
      "stage4-product.inventory", ResourceFactSource::kVersionedProfile,
      {{"node", std::move(cpus), 0, ranks * kBudget}});
}

ExclusiveRankQuota MakeQuota(const ResourceInventory &inventory,
                             const std::size_t ranks) {
  std::vector<ExclusiveRankAllocationInput> allocations;
  for (std::size_t rank = 0; rank < ranks; ++rank) {
    allocations.push_back({rank, "node", rank, {rank}, 0, kBudget});
  }
  return BuildExclusiveRankQuota(inventory, "stage4-product.allocation",
                                 std::move(allocations));
}

[[maybe_unused]] sam::platform::GenericMpiQualificationInput Qualification(
    const std::size_t ranks, const std::string &proof_digest) {
  const auto runtime = sam::platform::ReadGenericMpiRuntimeEvidence();
  return {kProviderVersion,
          kBuildManifest,
          runtime.compiler_id,
          runtime.mpi_library,
          runtime.blas_lapack,
          runtime.scalapack_abi,
          runtime.complex128_bytes,
          runtime.complex128_alignment,
          ranks,
          sam::platform::DefaultGenericMpiQualificationGrid(ranks),
          proof_digest,
          true,
          true,
          true,
          true,
          true,
          true};
}

[[maybe_unused]] sam::platform::GenericMpiQualificationExpectation Expectation(
    const sam::platform::GenericMpiQualificationInput &input) {
  return {input.provider_version,
          input.build_manifest,
          input.compiler_id,
          input.mpi_library,
          input.blas_lapack,
          input.scalapack_abi,
          input.complex128_bytes,
          input.complex128_alignment,
          input.rank_count,
          input.process_grid,
          input.qualification_test_digest};
}

[[maybe_unused]] std::string DisableFoldedRow(std::string manifest) {
  const std::string old_value = "\"folded_back_transform\":true";
  const std::string new_value = "\"folded_back_transform\":false";
  const std::size_t offset = manifest.find(old_value);
  if (offset == std::string::npos) return {};
  manifest.replace(offset, old_value.size(), new_value);
  return manifest;
}

constexpr std::size_t Matrix2Index(const std::size_t input,
                                   const std::size_t output) {
  return input * 2 + output;
}

constexpr std::size_t Matrix4Index(const std::size_t input_left,
                                   const std::size_t input_right,
                                   const std::size_t output_left,
                                   const std::size_t output_right) {
  return ((input_left * 2 + input_right) * 2 + output_left) * 2 +
         output_right;
}

Matrix2 Identity2() {
  return {Complex{1.0, 0.0}, Complex{}, Complex{}, Complex{1.0, 0.0}};
}

Matrix4 Identity4() {
  Matrix4 result{};
  for (std::size_t left = 0; left < 2; ++left) {
    for (std::size_t right = 0; right < 2; ++right) {
      result[Matrix4Index(left, right, left, right)] = 1.0;
    }
  }
  return result;
}

Matrix4 Multiply4(const Matrix4 &left, const Matrix4 &right) {
  Matrix4 result{};
  for (std::size_t input = 0; input < 4; ++input) {
    for (std::size_t output = 0; output < 4; ++output) {
      for (std::size_t inner = 0; inner < 4; ++inner) {
        result[input * 4 + output] +=
            left[input * 4 + inner] * right[inner * 4 + output];
      }
    }
  }
  return result;
}

Matrix4 Adjoint4(const Matrix4 &value) {
  Matrix4 result{};
  for (std::size_t row = 0; row < 4; ++row) {
    for (std::size_t column = 0; column < 4; ++column) {
      result[row * 4 + column] = std::conj(value[column * 4 + row]);
    }
  }
  return result;
}

Matrix4 Kronecker(const Matrix2 &left, const Matrix2 &right) {
  Matrix4 result{};
  for (std::size_t input_left = 0; input_left < 2; ++input_left) {
    for (std::size_t input_right = 0; input_right < 2; ++input_right) {
      for (std::size_t output_left = 0; output_left < 2; ++output_left) {
        for (std::size_t output_right = 0; output_right < 2; ++output_right) {
          result[Matrix4Index(input_left, input_right, output_left,
                              output_right)] =
              left[Matrix2Index(input_left, output_left)] *
              right[Matrix2Index(input_right, output_right)];
        }
      }
    }
  }
  return result;
}

std::array<Matrix2, 4> PauliMatrices() {
  return {Identity2(),
          Matrix2{Complex{}, Complex{1.0, 0.0}, Complex{1.0, 0.0}, Complex{}},
          Matrix2{Complex{}, Complex{0.0, -1.0}, Complex{0.0, 1.0}, Complex{}},
          Matrix2{Complex{1.0, 0.0}, Complex{}, Complex{}, Complex{-1.0, 0.0}}};
}

Matrix4 PauliEvolution(const Matrix2 &pauli, const double angle) {
  const auto product = Kronecker(pauli, pauli);
  auto result = Identity4();
  for (std::size_t i = 0; i < result.size(); ++i) {
    result[i] = std::cos(angle) * result[i] -
                Complex{0.0, std::sin(angle)} * product[i];
  }
  return result;
}

Matrix4 TestGate() {
  const auto pauli = PauliMatrices();
  return Multiply4(Multiply4(PauliEvolution(pauli[1], 0.31),
                             PauliEvolution(pauli[2], 0.19)),
                   PauliEvolution(pauli[3], 0.07));
}

sam::CircuitIR MakeCircuit() {
  sam::CircuitIR ir;
  ir.schema = sam::kCircuitIrSchema;
  ir.num_sites = 2;
  ir.initial_bitstring = "00";
  ir.topology.num_sites = 2;
  ir.topology.coordinates = {{0, 0, 0}, {1, 0, 1}};
  ir.topology.physical_edges = {{0, 1}};
  ir.topology.matchings[0] = {{0, 1}};
  sam::EntanglingLayer layer;
  layer.layer_index = 0;
  layer.pattern = sam::Pattern::A;
  const auto selected = sam::MakeSqrtX();
  const auto gate = TestGate();
  const auto source = Multiply4(Adjoint4(Kronecker(selected, selected)), gate);
  layer.one_site_gates.push_back({0, "sqrtX", selected});
  layer.one_site_gates.push_back({1, "sqrtX", selected});
  layer.fused_two_site_gates.push_back(
      {{0, 1}, "explicit_4x4", std::nullopt, std::nullopt, source, gate});
  ir.layers.push_back(std::move(layer));
  ir.provenance = {{"data_version", "stage4-product-occurrence-v1"},
                   {"generator_version", "splitmix64-counter-v1"},
                   {"master_seed", std::uint64_t{0}},
                   {"circuit_instance", std::uint64_t{0}}};
  ir.fingerprint_algorithm = sam::kCircuitFingerprintAlgorithm;
  ir.fingerprint = sam::ComputePhysicalFingerprint(ir);
  return sam::ValidateCircuitIRObject(ir);
}

sam::local::CrossBlockGateTask MakeTask(
    const sam::CircuitIR &circuit, const QualificationFixture &fixture) {
  auto ledger = sam::local::MemoryLedger::Create({kBudget, kBudget});
  std::vector<sam::local::DenseBlockTensor> blocks;
  blocks.push_back(sam::local::DenseBlockTensor::FromData(
      {7, {0}, fixture.shape.exterior_rank, fixture.shape.middle_rank},
      fixture.left, ledger));
  blocks.push_back(sam::local::DenseBlockTensor::FromData(
      {8, {1}, fixture.shape.middle_rank, fixture.shape.exterior_rank},
      fixture.right, ledger));
  std::vector<sam::local::SchmidtBond> bonds;
  bonds.push_back(
      sam::local::SchmidtBond::Create(fixture.spectrum, ledger));
  const auto state = sam::local::DenseBlockMps::Create(
      2, circuit.fingerprint, std::move(blocks), std::move(bonds));
  const auto schedule =
      sam::local::FixedPartitionTaskFactory::BuildSchedule(circuit, 0, state);
  for (const auto &entry : schedule.tasks()) {
    if (const auto *task = std::get_if<sam::local::CrossBlockGateTask>(&entry)) {
      return *task;
    }
  }
  throw std::runtime_error("product fixture has no cross-block task");
}

std::vector<Complex> ExtractRange(const std::vector<Complex> &dense,
                                  const std::vector<std::size_t> &shape,
                                  const std::vector<std::size_t> &begin,
                                  const std::vector<std::size_t> &extent) {
  std::vector<Complex> result;
  for (std::size_t i = 0; i < extent[0]; ++i) {
    for (std::size_t j = 0; j < extent[1]; ++j) {
      for (std::size_t k = 0; k < extent[2]; ++k) {
        result.push_back(dense[((begin[0] + i) * shape[1] + begin[1] + j) *
                                   shape[2] +
                               begin[2] + k]);
      }
    }
  }
  return result;
}

LogicalTensorShard MakeShard(const std::size_t shard_id,
                             const std::size_t block_id,
                             const TensorShape &shape,
                             std::vector<std::size_t> begin,
                             std::vector<std::size_t> extent,
                             const std::size_t owner,
                             const std::vector<Complex> &payload,
                             const std::uint64_t generation) {
  return BuildLogicalTensorShard(
      {shard_id, block_id, generation, shape,
       BuildTensorIndexRange(shape, std::move(begin), std::move(extent)),
       kGroupId, owner, ComputeComplex128Checksum(payload)});
}

std::vector<LogicalTensorShard> InputManifest(
    const std::size_t ranks, const QualificationFixture &fixture) {
  const auto left_shape =
      BuildTensorShape({fixture.shape.exterior_rank, 2,
                        fixture.shape.middle_rank},
                       DistributedScalarType::kComplex128);
  const auto right_shape =
      BuildTensorShape({fixture.shape.middle_rank, 2,
                        fixture.shape.exterior_rank},
                       DistributedScalarType::kComplex128);
  const auto &left = fixture.left;
  const auto &right = fixture.right;
  if (ranks == 1) {
    return {MakeShard(700, 7, left_shape, {0, 0, 0},
                      left_shape.extents(), 0, left, 1),
            MakeShard(800, 8, right_shape, {0, 0, 0},
                      right_shape.extents(), 0, right, 1)};
  }
  std::vector<LogicalTensorShard> result;
  for (std::size_t outer = 0; outer < fixture.shape.exterior_rank; ++outer) {
    // Interleave block identities; a fixed 100-ID gap overlaps at large ranks.
    const auto left_shard = MakeShard(
        700 + 2 * outer, 7, left_shape, {outer, 0, 0},
        {1, 2, fixture.shape.middle_rank}, outer % ranks,
        ExtractRange(left, left_shape.extents(), {outer, 0, 0},
                     {1, 2, fixture.shape.middle_rank}),
        1);
    result.push_back(left_shard);
    const auto right_shard = MakeShard(
        701 + 2 * outer, 8, right_shape, {0, 0, outer},
        {fixture.shape.middle_rank, 2, 1}, outer % ranks,
        ExtractRange(right, right_shape.extents(), {0, 0, outer},
                     {fixture.shape.middle_rank, 2, 1}),
        1);
    result.push_back(right_shard);
  }
  return result;
}

DistributedBlockMps MakeState(
    const std::string &fingerprint, const std::size_t logical_rank,
    const std::size_t ranks, const QualificationFixture &fixture,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  auto manifest = InputManifest(ranks, fixture);
  std::vector<LocalTensorShardInput> local;
  for (const auto &shard : manifest) {
    if (shard.owner_rank() != logical_rank) continue;
    const auto &dense =
        shard.block_id() == 7 ? fixture.left : fixture.right;
    local.push_back({shard.shard_id(),
                     ExtractRange(dense, shard.global_shape().extents(),
                                  shard.logical_range().begin(),
                                  shard.logical_range().extent())});
  }
  return DistributedBlockMps::CreateFormal(
      {99, 1, fingerprint, {{7, {0}}, {8, {1}}}}, 1, logical_rank, ranks,
      std::move(manifest), std::move(local),
      {{7, 8, fixture.spectrum}}, ledger);
}

GateLayout GateLayoutForBlock(const DistributedBlockMps &state,
                              const std::size_t block_id) {
  std::vector<LogicalTensorShard> shards;
  for (const auto &shard : state.manifest()) {
    if (shard.block_id() == block_id) shards.push_back(shard);
  }
  return BuildGateLayout("stage4-product.gate.v1", kGroupId,
                         state.world_size(), std::move(shards));
}

GateLayout SuccessorPrototype(const bool left, const std::size_t ranks,
                              const QualificationFixture &fixture,
                              const HostileMutation mutation) {
  const auto shape = BuildTensorShape(
      left ? std::vector<std::size_t>{fixture.shape.exterior_rank, 2,
                                      fixture.shape.full_rank}
           : std::vector<std::size_t>{fixture.shape.full_rank, 2,
                                      fixture.shape.exterior_rank},
      DistributedScalarType::kComplex128);
  if (ranks == 1) {
    const auto shard = BuildLogicalTensorShard(
        {left ? 1700U : 1800U, left ? 7U : 8U, 2, shape,
         BuildTensorIndexRange(shape, {0, 0, 0}, shape.extents()), kGroupId, 0,
         0});
    return BuildGateLayout("stage4-product.gate.v2", kGroupId, ranks,
                           {shard});
  }
  std::vector<LogicalTensorShard> shards;
  for (std::size_t outer = 0; outer < fixture.shape.exterior_rank; ++outer) {
    const auto begin = left ? std::vector<std::size_t>{outer, 0, 0}
                            : std::vector<std::size_t>{0, 0, outer};
    const auto extent =
        left ? std::vector<std::size_t>{1, 2, fixture.shape.full_rank}
             : std::vector<std::size_t>{fixture.shape.full_rank, 2, 1};
    const std::size_t owner =
        mutation == HostileMutation::kOwner
            ? (outer + 1) % ranks
            : outer % ranks;
    const auto shard = BuildLogicalTensorShard(
        {1700U + 2 * outer + (left ? 0U : 1U), left ? 7U : 8U, 2, shape,
         BuildTensorIndexRange(shape, begin, extent), kGroupId, owner, 0});
    shards.push_back(shard);
  }
  return BuildGateLayout("stage4-product.gate.v2", kGroupId, ranks,
                         std::move(shards));
}

const TensorShape &ShapeForBlock(const DistributedBlockMps &state,
                                 const std::size_t block_id) {
  for (const auto &shard : state.manifest()) {
    if (shard.block_id() == block_id) return shard.global_shape();
  }
  throw std::runtime_error("product fixture block shape is missing");
}

class PlanProvider final : public AdaptiveOccurrencePlanProvider {
 public:
  PlanProvider(const DistributedBlockMps &state,
               const QualificationFixture &fixture,
               const std::array<std::size_t, 2> grid,
               std::vector<std::size_t> rank_order,
               const bool tolerance_mode, const HostileMutation mutation,
               const std::size_t logical_rank)
      : fixture_(fixture),
        shape_(BuildCrossBlockFactorizationShape(
            1, 1, fixture.shape.exterior_rank, fixture.shape.middle_rank,
            fixture.shape.exterior_rank)),
        left_gate_(GateLayoutForBlock(state, 7)),
        right_gate_(GateLayoutForBlock(state, 8)),
        left_factor_(BuildFactorizationLayout(
            "stage4-product.factor.v1", kGroupId, 7, ShapeForBlock(state, 7),
            FactorizationSide::kLeftBoundaryQr, grid, {1, 1}, rank_order)),
        right_factor_(BuildFactorizationLayout(
            "stage4-product.factor.v1", kGroupId, 8, ShapeForBlock(state, 8),
            FactorizationSide::kRightBoundaryLq, grid, {1, 1}, rank_order)),
        core_layout_(BuildFactorizationLayout(
            "stage4-product.core.v1", kGroupId, 9,
            BuildTensorShape({fixture.shape.full_rank, 2,
                              fixture.shape.full_rank / 2},
                             DistributedScalarType::kComplex128),
            FactorizationSide::kLeftBoundaryQr, grid, {1, 1},
            std::move(rank_order))),
        left_successor_(
            SuccessorPrototype(true, state.world_size(), fixture, mutation)),
        right_successor_(
            SuccessorPrototype(false, state.world_size(), fixture, mutation)),
        tolerance_mode_(tolerance_mode), mutation_(mutation),
        logical_rank_(logical_rank) {}

  AdaptiveOccurrencePlanInput Build(const sam::local::CrossBlockGateTask &,
                                    const DistributedBlockMps &) override {
    ++calls;
    FixedPartitionScheduleEvents events{101, 102, 103, 104, 105,
                                        std::nullopt, 107, 108, 109, 110,
                                        111, 112, 113, 114, 115};
    if (mutation_ == HostileMutation::kCollectivePhase &&
        logical_rank_ == 0) {
      events.left_redistribution += 1000;
    }
    return BuildAdaptiveOccurrencePlanInput(AdaptiveOccurrencePlanInputSource{
        "stage4-product.schedule.v1", 99, 0, 3, 0, 0, 106, events, &shape_,
        &left_gate_, &right_gate_, &left_factor_, &right_factor_,
        &core_layout_, &left_successor_, &right_successor_,
        fixture_.spectrum,
        tolerance_mode_
            ? std::optional<sam::local::TruncationConfig>{
                  sam::local::TruncationConfig{fixture_.shape.full_rank,
                                               kTruncationTolerance}}
            : std::optional<sam::local::TruncationConfig>{},
        512,
        tolerance_mode_
            ? DistributedPublicationClass::kCertifiedTruncatedPublishable
            : DistributedPublicationClass::kExactPublishable});
  }

  std::size_t calls = 0;

 private:
  const QualificationFixture &fixture_;
  CrossBlockFactorizationShape shape_;
  GateLayout left_gate_;
  GateLayout right_gate_;
  FactorizationLayout left_factor_;
  FactorizationLayout right_factor_;
  FactorizationLayout core_layout_;
  GateLayout left_successor_;
  GateLayout right_successor_;
  bool tolerance_mode_;
  HostileMutation mutation_;
  std::size_t logical_rank_;
};

FactorizationThreadPlan ThreadPlan() {
  return BuildFactorizationThreadPlan(
      sam::local::ExactFactorizationMethod::kDirectSvd,
      {{FactorizationPhase::kDirectSvd, 1, 1}});
}

MappingRecordInput Mapping(const sam::local::FactorizationProblem &problem,
                           std::string mapping_id,
                           std::string layout_version,
                           const std::size_t cost,
                           const std::size_t active_ranks,
                           const std::array<std::size_t, 2> grid) {
  std::vector<PerRankMemoryBreakdownInput> memory(
      active_ranks, {256, 512, 4096, 64, 128, 128, 1024});
  return {BuildFactorizationMappingRequest(
              problem, sam::local::ExactFactorizationMethod::kDirectSvd,
              active_ranks, grid, MemoryTier::kDdr, ThreadPlan(),
              std::move(mapping_id), std::move(layout_version)),
          MappingSupport::kCertified, MappingRejectionCode::kNone, "",
          MappingEstimateProvenance::kTestFixture, std::move(memory),
          IntegerCostBreakdownInput{cost, 1, 1, 1}, 1, 256};
}

CoreSvdBackendRegistry Registry(const bool distributed) {
  std::vector<CoreSvdBackendCapabilityInput> values;
  values.push_back({"local-lapack", "local-map", "local-layout",
                    CoreSvdPlacement::kLocalNode,
                    CoreSvdBackendReadiness::kPlatformVerified});
  if (distributed) {
    values.push_back({"netlib-scalapack-pzgesvd", "distributed-map",
                      "block-cyclic.v1", CoreSvdPlacement::kDistributed,
                      CoreSvdBackendReadiness::kPlatformVerified});
  }
  return BuildCoreSvdBackendRegistry("stage4-product.registry.v1",
                                     std::move(values));
}

AdaptiveCoreSvdPolicyConfig Policy(const bool distributed) {
  AdaptiveCoreSvdPolicyConfigInput input{};
  input.version = distributed ? "stage4-product.policy.distributed.v1"
                              : "stage4-product.policy.local.v1";
  input.local_exit_watermark =
      distributed ? AdaptiveMemoryFraction{1, 1'000'000}
                  : AdaptiveMemoryFraction{9, 10};
  input.local_reentry_watermark =
      distributed ? AdaptiveMemoryFraction{1, 2'000'000}
                  : AdaptiveMemoryFraction{7, 10};
  input.required_low_water_decisions = 2;
  input.forced_distributed_decisions = 2;
  input.absolute_safety_reserve_bytes = 128;
  input.fractional_safety_reserve = {1, 20};
  input.accepted_telemetry_scopes = {
      AdaptiveMemoryTelemetryScope::kProcessPeak};
  input.maximum_family_entries = 8;
  input.serious_underprediction_ratio = {3, 2};
  return BuildAdaptiveCoreSvdPolicyConfig(std::move(input));
}

class LogicalRankTelemetry final : public ProcessPeakMemoryTelemetry {
 public:
  explicit LogicalRankTelemetry(const std::size_t logical_rank)
      : logical_rank_(logical_rank) {}

  ProcessPeakMemorySample Sample() const noexcept override {
    ++calls;
    return {ProcessPeakMemoryAdapterId("stage4-product.telemetry.v1"),
            AdaptiveMemoryTelemetryScope::kProcessPeak,
            (5 + 7 * logical_rank_) * 1024};
  }

  mutable std::size_t calls = 0;

 private:
  std::size_t logical_rank_;
};

struct IndependentLocation {
  std::size_t logical_rank;
  std::size_t local_offset;
};

std::size_t IndependentAxisCount(const std::size_t global,
                                 const std::size_t tile,
                                 const std::size_t process_coordinate,
                                 const std::size_t process_extent) {
  std::size_t count = 0;
  for (std::size_t index = 0; index < global; ++index) {
    if ((index / tile) % process_extent == process_coordinate) ++count;
  }
  return count;
}

IndependentLocation IndependentLocate(
    const std::array<std::size_t, 2> shape,
    const std::array<std::size_t, 2> grid,
    const std::array<std::size_t, 2> tile,
    const std::vector<std::size_t> &rank_order, const std::size_t row,
    const std::size_t column) {
  const std::size_t tile_row = row / tile[0];
  const std::size_t tile_column = column / tile[1];
  const std::size_t process_row = tile_row % grid[0];
  const std::size_t process_column = tile_column % grid[1];
  const std::size_t local_row =
      (tile_row / grid[0]) * tile[0] + row % tile[0];
  const std::size_t local_column =
      (tile_column / grid[1]) * tile[1] + column % tile[1];
  const std::size_t local_columns = IndependentAxisCount(
      shape[1], tile[1], process_column, grid[1]);
  return {rank_order.at(process_row * grid[1] + process_column),
          local_row * local_columns + local_column};
}

void CheckBlockCyclicOracle(const std::size_t ranks,
                            const HostileMutation mutation,
                            CheckState *checks) {
  const auto grid = sam::platform::DefaultGenericMpiQualificationGrid(ranks);
  const auto order = LogicalRanks(ranks);
  constexpr std::array<std::size_t, 2> shape{4, 4};
  constexpr std::array<std::size_t, 2> tile{1, 1};
  for (std::size_t row = 0; row < shape[0]; ++row) {
    for (std::size_t column = 0; column < shape[1]; ++column) {
      const auto expected =
          IndependentLocate(shape, grid, tile, order, row, column);
      const auto production = sam::distributed::LocateBlockCyclicElement(
          shape, grid, tile, order, row, column);
      const std::size_t observed_offset =
          mutation == HostileMutation::kBlockCyclicOffset && row == 0 &&
                  column == 0
              ? production.local_element_offset + 1
              : production.local_element_offset;
      checks->Check(production.logical_rank == expected.logical_rank,
                    "block-cyclic owner matches independent formula");
      checks->Check(observed_offset == expected.local_offset,
                    "block-cyclic local offset matches independent formula");
    }
  }
}

void CheckExpectedSuccessorOwners(const DistributedBlockMps &state,
                                  CheckState *checks) {
  for (const auto &shard : state.manifest()) {
    const std::size_t expected =
        state.world_size() == 1
            ? 0
            : (shard.block_id() == 7 ? shard.logical_range().begin().at(0)
                                     : shard.logical_range().begin().at(2)) %
                  state.world_size();
    checks->Check(shard.owner_rank() == expected,
                  "successor owner follows its outer-index shard");
  }
}

std::vector<Complex> GatherBlock(const DistributedBlockMps &state,
                                 const std::size_t block_id, MPI_Comm world,
                                 CheckState *checks) {
  std::vector<std::size_t> shape;
  std::size_t elements=0;
  std::vector<double> local,global;
  std::vector<int> local_owners,owners;
  std::vector<Complex> result;
  PrepareQualificationFixture(world,"readback",[&] {
  for (const auto &shard : state.manifest()) {
    if (shard.block_id() == block_id) {
      shape = shard.global_shape().extents();
      break;
    }
  }
  if (shape.size() != 3) throw std::runtime_error("successor shape missing");
  elements = shape[0] * shape[1] * shape[2];
  local.assign(2 * elements, 0.0);
  local_owners.assign(elements, 0);
  for (const auto &shard : state.local_shards()) {
    if (shard.logical().block_id() != block_id) continue;
    const auto begin = shard.logical().logical_range().begin();
    const auto extent = shard.logical().logical_range().extent();
    std::size_t cursor = 0;
    for (std::size_t i = 0; i < extent[0]; ++i) {
      for (std::size_t j = 0; j < extent[1]; ++j) {
        for (std::size_t k = 0; k < extent[2]; ++k) {
          const std::size_t offset =
              ((begin[0] + i) * shape[1] + begin[1] + j) * shape[2] +
              begin[2] + k;
          local[2 * offset] = shard.payload().at(cursor).real();
          local[2 * offset + 1] = shard.payload().at(cursor).imag();
          local_owners[offset] = 1;
          ++cursor;
        }
      }
    }
  }
  global.resize(local.size()); owners.resize(elements); result.resize(elements);
  });
  MPI_Allreduce(local.data(), global.data(), static_cast<int>(global.size()),
                MPI_DOUBLE, MPI_SUM, world);
  MPI_Allreduce(local_owners.data(), owners.data(), static_cast<int>(elements),
                MPI_INT, MPI_SUM, world);
  PrepareQualificationFixture(world,"readback-result",[&] {
  for (const int owner_count : owners) {
    checks->Check(owner_count == 1, "successor element has exactly one owner");
  }
  for (std::size_t i = 0; i < elements; ++i) {
    result[i] = {global[2 * i], global[2 * i + 1]};
  }
  });
  return result;
}

void CheckUniform(const std::uint64_t value, MPI_Comm world,
                  CheckState *checks, const std::string_view label) {
  std::uint64_t minimum = 0;
  std::uint64_t maximum = 0;
  MPI_Allreduce(&value, &minimum, 1, MPI_UINT64_T, MPI_MIN, world);
  MPI_Allreduce(&value, &maximum, 1, MPI_UINT64_T, MPI_MAX, world);
  checks->Check(minimum == maximum, label);
}

std::vector<Complex> ExecuteOccurrence(
    const bool tolerance_mode, const std::size_t ranks,
    const QualificationFixture &fixture, const sam::CircuitIR &circuit,
    const sam::local::CrossBlockGateTask &task,
    const ResourceInventory &inventory, const ExclusiveRankQuota &quota,
    const ResourceEnvelope &resources, const ProcessGroupPlacement &placement,
    const FixedPartitionBackendFactory &backends,
    sam::platform::MpiCollectiveTransport &transport, CheckState *checks,
    std::size_t *retained_rank, const HostileMutation mutation,
    MPI_Comm communicator = MPI_COMM_WORLD, bool force_local_core = false) {
  const bool distributed = ranks > 1 && !force_local_core;
  std::unique_ptr<CertifiedMappingTable> mappings_storage;
  std::unique_ptr<CoreSvdBackendRegistry> registry_storage;
  std::optional<AdaptiveCoreSvdPolicyConfig> policy_storage;
  std::unique_ptr<RuntimeCapabilitySnapshot> snapshot_storage;
  std::optional<AdaptiveCoreSvdExecutionSession> session_storage;
  std::optional<DistributedBlockMps> state_storage;
  std::optional<PlanProvider> provider_storage;
  std::optional<AdaptiveDistributedOccurrenceExecutor> executor_storage;
  std::optional<LogicalRankTelemetry> telemetry_storage;
  std::shared_ptr<sam::local::MemoryLedger> ledger;
  PrepareQualificationFixture(communicator,"executor-prepare",[&] {
  checks->scenario = tolerance_mode ? "tolerance-occurrence"
                                    : "full-rank-occurrence";
  const auto grid = sam::platform::DefaultGenericMpiQualificationGrid(ranks);
  const auto rank_order = LogicalRanks(ranks);
  const auto shape = BuildCrossBlockFactorizationShape(
      1, 1, fixture.shape.exterior_rank, fixture.shape.middle_rank,
      fixture.shape.exterior_rank);
  const auto problem = sam::local::BuildFactorizationProblem(
      shape.core_rows(), shape.core_columns(),
      std::min(shape.core_rows(), shape.core_columns()));
  std::vector<MappingRecordInput> mapping_values;
  mapping_values.push_back(
      Mapping(problem, "local-map", "local-layout", 1, 1, {1, 1}));
  if (ranks > 1) {
    mapping_values.push_back(Mapping(problem, "distributed-map",
                                     "block-cyclic.v1", 2, ranks, grid));
  }
  mappings_storage.reset(new CertifiedMappingTable(BuildCertifiedMappingTable(
      "stage4-product.mapping.v1", "ticks", std::move(mapping_values))));
  registry_storage.reset(new CoreSvdBackendRegistry(Registry(distributed)));
  policy_storage.emplace(Policy(distributed));
  telemetry_storage.emplace(transport.logical_rank());
  const ProcessPeakMemorySample snapshot_sample{
      ProcessPeakMemoryAdapterId("stage4-product.telemetry.v1"),
      AdaptiveMemoryTelemetryScope::kProcessPeak, 32U << 20U};
  snapshot_storage.reset(new RuntimeCapabilitySnapshot(BuildRuntimeCapabilitySnapshot(
      RuntimeCapabilitySnapshotInput{
          "stage4-product.capability.v1", &inventory, &quota, &resources,
          &*mappings_storage, &*registry_storage, &backends, &placement, &*policy_storage,
          snapshot_sample, placement.fingerprint()})));
  session_storage.emplace(BeginAdaptiveCoreSvdExecutionSession(*snapshot_storage));
  ledger = sam::local::MemoryLedger::Create({kBudget, kBudget});
  state_storage.emplace(MakeState(circuit.fingerprint, transport.logical_rank(), ranks,
                         fixture, ledger));
  provider_storage.emplace(*state_storage, fixture, grid, rank_order, tolerance_mode,
                        mutation, transport.logical_rank());
  executor_storage.emplace(
      *snapshot_storage, resources, *mappings_storage, *registry_storage, backends, placement, *policy_storage,
      *provider_storage, &*session_storage, transport, *telemetry_storage, ledger);
  });
  auto& state=*state_storage; auto& session=*session_storage;
  auto& executor=*executor_storage; auto& provider=*provider_storage;
  const auto& snapshot=*snapshot_storage; const auto& telemetry=*telemetry_storage;

  const auto receipt = executor.ExecuteAndCommit(task, &state);
  const auto &diagnostics = executor.last_diagnostics();
  PrepareQualificationFixture(communicator,"diagnostics",[&] {
  checks->Check(receipt.canonical_record().source_generation() == 1,
                "receipt source generation");
  checks->Check(receipt.canonical_record().successor_generation() == 2,
                "receipt successor generation");
  checks->Check(state.state_generation() == 2,
                "state generation increments exactly once");
  checks->Check(provider.calls == 1, "plan provider has no hidden retry");
  checks->Check(diagnostics.planner_call_count == 1,
                "planner has no hidden retry");
  checks->Check(diagnostics.commit_call_count == 1,
                "successor commits exactly once");
  checks->Check(diagnostics.local_backend_call_count == (distributed ? 0U : 1U),
                "selected local backend count");
  checks->Check(
      diagnostics.distributed_backend_call_count == (distributed ? 1U : 0U),
      "selected distributed backend count");
  checks->Check(session.operation_ordinal() == 2,
                "adaptive operation ordinal advances once");
  checks->Check(telemetry.calls == 1, "terminal telemetry samples once");
  checks->Check(diagnostics.post_retention.has_value(),
                "post-retention identity is recorded");
  if(!diagnostics.post_retention)throw std::runtime_error("post-retention identity missing");
  });

  CheckUniform(state.state_generation(), communicator, checks,
               "uniform generation");
  CheckUniform(session.operation_ordinal(), communicator, checks,
               "uniform operation ordinal");
  CheckUniform(snapshot.fingerprint(), communicator, checks,
               "uniform capability fingerprint");
  if (diagnostics.post_retention) {
    *retained_rank = diagnostics.post_retention->retained_rank;
    CheckUniform(diagnostics.post_retention->left_layout_fingerprint,
                 communicator, checks, "uniform left successor layout");
    CheckUniform(diagnostics.post_retention->right_layout_fingerprint,
                 communicator, checks, "uniform right successor layout");
  }

  PrepareQualificationFixture(communicator,"ownership",[&] { CheckExpectedSuccessorOwners(state, checks); });
  auto left = GatherBlock(state, 7, communicator, checks);
  const auto right = GatherBlock(state, 8, communicator, checks);
  std::vector<Complex> output;
  PrepareQualificationFixture(communicator,"dense-oracle",[&] {
  if (mutation == HostileMutation::kFoldedCoordinate &&
      left.size() > *retained_rank) {
    std::swap(left[0], left[*retained_rank]);
  }
  checks->Check(state.bonds().size() == 1, "successor has one Schmidt bond");
  if (state.bonds().size() != 1) {
    throw std::runtime_error("successor Schmidt bond is missing");
  }
  auto spectrum = state.bonds().front().singular_values();
  if (mutation == HostileMutation::kRetentionDecision && tolerance_mode &&
      !spectrum.empty()) {
    spectrum.front() = 0.0;
  }
  checks->Check(spectrum.size() == *retained_rank,
                "retained spectrum matches diagnostics");
  const auto actual = sam::test_reference::ReconstructDenseOccurrence(
      fixture.shape.exterior_rank, 2, left, spectrum, 2,
      fixture.shape.exterior_rank, right);
  const auto independent_gate = TestGate();
  for (std::size_t index = 0; index < independent_gate.size(); ++index) {
    checks->Check(std::abs(task.matrix()[index] - independent_gate[index]) <=
                      1.0e-12,
                  "task matrix matches independently constructed gate");
  }
  const auto expected = sam::test_reference::EvolveDenseOccurrence(
      {fixture.shape.exterior_rank, 2, fixture.shape.middle_rank, 2,
       fixture.shape.exterior_rank, fixture.left, fixture.spectrum,
       fixture.right, independent_gate});
  const auto comparison =
      sam::test_reference::CompareNormalizedStates(expected, actual);
  if (tolerance_mode) {
    checks->Check(*retained_rank < fixture.shape.full_rank,
                  "tolerance mode exercises real retention");
    checks->Check(comparison.infidelity <= kTruncatedInfidelityBound,
                  "tolerance mode obeys independent overlap error bound");
  } else {
    checks->Check(*retained_rank == fixture.shape.full_rank,
                  "full-rank mode retains the complete spectrum");
    checks->Check(comparison.infidelity <= kFullRankInfidelityBound,
                  "full-rank product occurrence matches dense oracle");
    checks->Check(comparison.phase_aligned_max_error <= 1.0e-10,
                  "full-rank phase-aligned amplitudes match dense oracle");
  }
  output=sam::test_reference::CanonicalNormalizedState(actual);
  });
  return output;
}

FixedPartitionBackendFactory BuildQualificationCandidateFactory(
    sam::platform::MpiCollectiveTransport &transport) {
  constexpr std::size_t reserve = 4096;
  constexpr const char *candidate =
      "qualification-candidate-not-product-v1";
  std::optional<sam::local::LocalMathBackend> local_math;
  std::optional<sam::platform::ScalapackOrthogonalizationOptions> orthogonal_options;
  std::optional<sam::platform::MpiCoreConstructionOptions> core_options;
  std::optional<sam::platform::ScalapackDistributedSvdOptions> svd_options;
  constexpr std::uint64_t kPreparationEvent = UINT64_C(0x53414d5134434150);
  const auto preparation_key = BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(),transport.process_group_fingerprint(),
       kPreparationEvent,0,0});
  auto preparation_failure=NoDistributedFailure();
  try {
#if defined(SAM_VALIDATION_FAILURE_TEST_HOOKS)
    const char* injected=std::getenv("SAM_VALIDATION_FAIL_PHASE");
    if(transport.logical_rank()==1 && injected && std::string_view(injected)=="factory-prepare")
      throw std::bad_alloc();
#endif
    local_math.emplace(sam::local::BuildCompileTimeLocalMathBackend());
    orthogonal_options.emplace(sam::platform::ScalapackOrthogonalizationOptions{
        kProviderVersion,kBuildManifest,candidate,reserve});
    core_options.emplace(sam::platform::MpiCoreConstructionOptions{
        kProviderVersion,kBuildManifest,candidate,256,reserve});
    svd_options.emplace(sam::platform::ScalapackDistributedSvdOptions{
        kProviderVersion,kBuildManifest,candidate,reserve});
  } catch(...) {
    preparation_failure=BuildDistributedFailure(DistributedFailureCode::kResource,
        transport.logical_rank(),kPreparationEvent,0);
  }
  if(!transport.Agree(preparation_key,preparation_failure).ok())
    throw sam::local::ResourceLimit("qualification provider configuration failed");
  auto orthogonalization = sam::platform::
      BuildNetlibScalapackDistributedOrthogonalizationBackendForAssembly(
          transport, std::move(*orthogonal_options));
  auto core = sam::platform::
      BuildMpiDistributedCoreConstructionProviderForAssembly(
          transport,
          std::move(*core_options));
  auto distributed_svd = sam::platform::
      BuildNetlibScalapackDistributedSvdBackendForAssembly(
          transport, std::move(*svd_options));
  constexpr std::uint64_t kAssemblyEvent = UINT64_C(0x53414d513443414e);
  const auto key = BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(),
       transport.process_group_fingerprint(), kAssemblyEvent, 0, 0});
  std::optional<FixedPartitionBackendFactory> result;
  auto local_failure = NoDistributedFailure();
  try {
    std::vector<std::unique_ptr<sam::distributed::DistributedSvdBackend>>
        distributed;
    distributed.push_back(
        std::make_unique<sam::distributed::DistributedSvdBackend>(
            distributed_svd.TakeBackend()));
    result.emplace(sam::distributed::BuildFixedPartitionBackendFactory(
        {{"local-lapack", std::move(*local_math)}},
        sam::distributed::BuildDistributedSvdBackendSet(
            std::move(distributed)),
        orthogonalization.TakeBackend(), core.TakeBackend()));
  } catch (const std::bad_alloc &) {
    local_failure = BuildDistributedFailure(
        DistributedFailureCode::kResource, transport.logical_rank(),
        kAssemblyEvent, 0);
  } catch (...) {
    local_failure = BuildDistributedFailure(
        DistributedFailureCode::kBackend, transport.logical_rank(),
        kAssemblyEvent, 0);
  }
  const auto agreed = transport.Agree(key, local_failure);
  if (!agreed.ok()) {
    if (agreed.code() == DistributedFailureCode::kResource) {
      throw sam::local::ResourceLimit(
          "qualification candidate factory allocation failed");
    }
    throw sam::local::InternalFault(
        "qualification candidate factory construction failed");
  }
  return std::move(*result);
}


}  // namespace
