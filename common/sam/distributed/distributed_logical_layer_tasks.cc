#include "distributed/distributed_layer_compiler.h"

#include "contracts/gate_matrix.h"
#include "contracts/sha256.h"
#include "local/local_errors.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "distributed/distributed_logical_layer_tasks.h"
#include "contracts/json_no_allocation_teardown.h"
namespace sam::distributed {
namespace {
constexpr std::uint64_t kFnvOffset = UINT64_C(1469598103934665603);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void HashByte(std::uint64_t *hash, std::uint8_t value) noexcept {
  *hash ^= value;
  *hash *= kFnvPrime;
}

void HashWord(std::uint64_t *hash, std::uint64_t value) noexcept {
  for (unsigned int shift = 0; shift < 64; shift += 8) {
    HashByte(hash,
             static_cast<std::uint8_t>((value >> shift) & UINT64_C(0xff)));
  }
}

void HashString(std::uint64_t *hash, const std::string &value) noexcept {
  HashWord(hash, value.size());
  for (const unsigned char byte : value) {
    HashByte(hash, byte);
  }
}

void HashDouble(std::uint64_t *hash, double value) noexcept {
  std::uint64_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  HashWord(hash, bits);
}

template <std::size_t N>
nlohmann::ordered_json MatrixJson(
    const std::array<sam::Complex, N> &matrix) {
  using nlohmann::ordered_json;
  ordered_json entries = ordered_json::array();
  for (const sam::Complex value : matrix) {
    entries.push_back(ordered_json::array({value.real(), value.imag()}));
  }
  constexpr std::size_t dimension = N == 4 ? 2 : 4;
  return {{"dimension", dimension},
          {"storage", "input-major-flat"},
          {"basis_order",
           dimension == 2 ? ordered_json::array({"|0>", "|1>"})
                          : ordered_json::array(
                                {"|00>", "|01>", "|10>", "|11>"})},
          {"entries", std::move(entries)}};
}

std::string MatrixSha256(const nlohmann::ordered_json &matrix) {
  const std::string bytes = matrix.dump();
  return sam::Sha256Hex(sam::ComputeSha256(
      reinterpret_cast<const std::uint8_t *>(bytes.data()), bytes.size()));
}

std::string OperationId(const std::string &circuit_fingerprint,
                        std::size_t layer_ordinal,
                        std::size_t operation_ordinal) {
  return "transport:" + circuit_fingerprint + "/layer:" +
         std::to_string(layer_ordinal) + "/operation:" +
         std::to_string(operation_ordinal);
}

template <std::size_t N>
CompiledOperationReceipt MakeCompiledOperation(
    const std::string &circuit_fingerprint, std::size_t layer_ordinal,
    CompiledOperationKind kind, std::vector<std::string> source_gate_ids,
    std::vector<std::size_t> ordered_sites,
    const std::array<sam::Complex, N> &matrix,
    std::optional<std::size_t> task_ordinal, std::string fusion_order,
    std::optional<std::string> skip_reason,
    std::size_t operation_ordinal) {
  auto matrix_json = MatrixJson(matrix);
  sam::ScopedOwnedJsonTeardown teardown(matrix_json);
  const std::string matrix_sha256 = MatrixSha256(matrix_json);
  // Complete fallible metadata before adopting matrix JSON. On failure the
  // local guard and fully constructed receipt both clear without allocation.
  CompiledOperationReceipt result;
  result.operation_id=OperationId(circuit_fingerprint,layer_ordinal,operation_ordinal);
  result.kind=kind;result.source_gate_ids=std::move(source_gate_ids);
  result.ordered_sites=std::move(ordered_sites);result.matrix_sha256=matrix_sha256;
  result.task_ordinal=task_ordinal;result.fusion_order=std::move(fusion_order);
  result.skip_reason=std::move(skip_reason);result.matrix=std::move(matrix_json);
  return result;
}

template <std::size_t N>
std::uint64_t MatrixChecksum(const std::array<sam::Complex, N> &matrix) {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.stage5.gate-matrix.v1");
  HashWord(&hash, N);
  for (const auto &value : matrix) {
    HashDouble(&hash, value.real());
    HashDouble(&hash, value.imag());
  }
  return hash;
}

struct SiteBinding final {
  std::size_t block_index;
  std::size_t block_id;
  std::size_t local_position;
};

std::vector<SiteBinding> BuildSiteBindings(
    std::size_t num_sites,
    const std::vector<DistributedPartitionBlockInput> &blocks) {
  const std::size_t missing = std::numeric_limits<std::size_t>::max();
  std::vector<SiteBinding> bindings(
      num_sites, SiteBinding{missing, missing, missing});
  for (std::size_t block_index = 0; block_index < blocks.size(); ++block_index) {
    const auto &block = blocks[block_index];
    for (std::size_t local = 0; local < block.physical_site_ids.size();
         ++local) {
      const std::size_t site = block.physical_site_ids[local];
      if (site >= num_sites || bindings[site].block_index != missing) {
        throw sam::local::InternalFault(
            "distributed layer partition site map is invalid");
      }
      bindings[site] = SiteBinding{block_index, block.block_id, local};
    }
  }
  for (const auto &binding : bindings) {
    if (binding.block_index == missing) {
      throw sam::local::InternalFault(
          "distributed layer partition does not cover every site");
    }
  }
  return bindings;
}

std::uint64_t PlannedTaskFingerprint(
    const std::string &circuit_fingerprint, std::size_t layer_ordinal,
    std::uint64_t source_generation, std::uint64_t partition_fingerprint,
    DistributedLayerTaskKind kind, std::size_t occurrence_ordinal,
    std::uint64_t gate_checksum,
    const std::vector<std::size_t> &touched_blocks) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.distributed-layer-task.v1");
  HashString(&hash, circuit_fingerprint);
  HashWord(&hash, layer_ordinal);
  HashWord(&hash, source_generation);
  HashWord(&hash, partition_fingerprint);
  HashWord(&hash, static_cast<std::uint8_t>(kind));
  HashWord(&hash, occurrence_ordinal);
  HashWord(&hash, gate_checksum);
  HashWord(&hash, touched_blocks.size());
  for (const std::size_t block : touched_blocks) {
    HashWord(&hash, block);
  }
  return hash;
}

bool Intersects(const std::vector<std::size_t> &left,
                const std::vector<std::size_t> &right) {
  for (const std::size_t first : left) {
    if (std::find(right.begin(), right.end(), first) != right.end()) {
      return true;
    }
  }
  return false;
}

struct WaveBuild final {
  std::vector<std::size_t> task_ordinals;
  std::vector<std::size_t> touched_blocks;
  bool cross = false;
};

std::vector<WaveBuild> AssignWaves(
    const std::vector<DistributedPlannedTask> &tasks) {
  std::vector<WaveBuild> waves;
  std::size_t local_segment_begin = 0;
  for (const auto &task : tasks) {
    if (task.kind() == DistributedLayerTaskKind::kCrossBlockTwoSite) {
      WaveBuild wave;
      wave.task_ordinals.push_back(task.occurrence_ordinal());
      wave.touched_blocks = task.touched_block_indices();
      wave.cross = true;
      waves.push_back(std::move(wave));
      local_segment_begin = waves.size();
      continue;
    }
    std::size_t selected = waves.size();
    for (std::size_t wave = local_segment_begin; wave < waves.size(); ++wave) {
      if (!waves[wave].cross &&
          !Intersects(waves[wave].touched_blocks,
                      task.touched_block_indices())) {
        selected = wave;
        break;
      }
    }
    if (selected == waves.size()) {
      waves.push_back(WaveBuild{});
    }
    waves[selected].task_ordinals.push_back(task.occurrence_ordinal());
    waves[selected].touched_blocks.insert(
        waves[selected].touched_blocks.end(),
        task.touched_block_indices().begin(),
        task.touched_block_indices().end());
  }
  return waves;
}

std::uint64_t WaveFingerprint(
    std::size_t ordinal, const WaveBuild &wave,
    const std::vector<DistributedPlannedTask> &tasks) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.distributed-execution-wave.v1");
  HashWord(&hash, ordinal);
  HashWord(&hash, wave.task_ordinals.size());
  for (const std::size_t task : wave.task_ordinals) {
    HashWord(&hash, tasks[task].fingerprint());
  }
  return hash;
}

const OneSiteGate &OneSiteAt(const EntanglingLayer &layer,
                             std::size_t site) {
  const auto found = std::find_if(
      layer.one_site_gates.begin(), layer.one_site_gates.end(),
      [site](const OneSiteGate &gate) { return gate.site == site; });
  if (found == layer.one_site_gates.end()) {
    throw sam::local::InternalFault(
        "authenticated layer lost its one-site exact cover");
  }
  return *found;
}

const OneSiteLoweringLineage *OneSiteLineageAt(
    const TransportLayerLoweringLineage *lineage, std::size_t site) {
  if (lineage == nullptr) return nullptr;
  const auto found = std::find_if(
      lineage->one_site_sources.begin(), lineage->one_site_sources.end(),
      [site](const OneSiteLoweringLineage &source) {
        return source.site == site;
      });
  return found == lineage->one_site_sources.end() ? nullptr : &*found;
}

std::vector<std::string> OneSiteSourceIds(
    const TransportLayerLoweringLineage *lineage,
    const std::string &circuit_fingerprint, std::size_t layer_ordinal,
    std::size_t site, bool require_carrier_id) {
  const auto *source = OneSiteLineageAt(lineage, site);
  if (source != nullptr && !source->source_gate_ids.empty()) {
    return source->source_gate_ids;
  }
  if (!require_carrier_id) return {};
  return {"transport:" + circuit_fingerprint + "/layer:" +
          std::to_string(layer_ordinal) + "/one-site:" +
          std::to_string(site)};
}

std::string TwoSiteSourceId(
    const TransportLayerLoweringLineage *lineage,
    const std::string &circuit_fingerprint, std::size_t layer_ordinal,
    std::size_t gate_ordinal) {
  if (lineage != nullptr) {
    return lineage->two_site_sources.at(gate_ordinal).source_gate_id;
  }
  return "transport:" + circuit_fingerprint + "/layer:" +
         std::to_string(layer_ordinal) + "/two-site:" +
         std::to_string(gate_ordinal);
}

void AssignReceiptWaves(
    const std::vector<DistributedExecutionWave> &waves,
    std::vector<CompiledOperationReceipt> *operations) {
  for (auto &operation : *operations) {
    if (!operation.task_ordinal.has_value()) continue;
    for (const auto &wave : waves) {
      if (std::find(wave.task_ordinals().begin(), wave.task_ordinals().end(),
                    *operation.task_ordinal) != wave.task_ordinals().end()) {
        operation.wave_ordinal = wave.ordinal();
        break;
      }
    }
    if (!operation.wave_ordinal.has_value()) {
      throw sam::local::InternalFault(
          "compiled receipt task is absent from execution waves");
    }
  }
}

} // namespace

detail::LoweredLogicalLayer DistributedLayerCompiler::LowerMetadata(
    const CircuitIR& authenticated,std::size_t layer_ordinal,
    const std::vector<DistributedPartitionBlockInput>& blocks,
    std::uint64_t source_generation,std::uint64_t partition_fingerprint,
    const TransportLayerLoweringLineage* layer_lineage) {
  const auto bindings=BuildSiteBindings(authenticated.num_sites,blocks);
  const auto& layer=authenticated.layers.at(layer_ordinal);
  std::vector<DistributedPlannedTask> tasks;
  tasks.reserve(layer.fused_two_site_gates.size() +
                layer.unfused_one_site_gates.size());
  std::vector<CompiledOperationReceipt> compiled_operations;
  compiled_operations.reserve(layer.fused_two_site_gates.size() * 3 +
                              layer.unfused_one_site_gates.size());

  const auto add_one_site =
      [&](const OneSiteGate &gate, std::vector<std::string> source_ids,
          std::size_t authenticated_gate_ordinal) {
        const auto &binding = bindings.at(gate.site);
        if (gate.matrix == MakeIdentity2()) {
          compiled_operations.push_back(MakeCompiledOperation(
              authenticated.fingerprint, layer_ordinal,
              CompiledOperationKind::kSkippedIdentity,
              std::move(source_ids), {gate.site}, gate.matrix, std::nullopt,
              "none", std::string("exact-I2"),
              compiled_operations.size()));
          return;
        }
        const std::size_t occurrence = tasks.size();
        const std::uint64_t gate_checksum = MatrixChecksum(gate.matrix);
        std::vector<std::size_t> touched{binding.block_index};
        sam::local::FixedPartitionTask authenticated_task{
            sam::local::AuthenticatedLocalOneSiteTask(
                layer_ordinal, authenticated_gate_ordinal, binding.block_index,
                binding.block_id,
                sam::local::EndpointBinding(gate.site,
                                            sam::local::BlockSide::kLeft,
                                            binding.local_position),
                gate.matrix)};
        const std::uint64_t fingerprint = PlannedTaskFingerprint(
            authenticated.fingerprint, layer_ordinal,
            source_generation, partition_fingerprint,
            DistributedLayerTaskKind::kWithinBlockOneSite, occurrence,
            gate_checksum, touched);
        tasks.push_back(DistributedPlannedTask(
            DistributedLayerTaskKind::kWithinBlockOneSite, occurrence,
            source_generation, gate_checksum, std::move(touched),
            std::move(authenticated_task), fingerprint));
        compiled_operations.push_back(MakeCompiledOperation(
            authenticated.fingerprint, layer_ordinal,
            CompiledOperationKind::kOneSite, std::move(source_ids),
            {gate.site}, gate.matrix, occurrence, "U_acc", std::nullopt,
            compiled_operations.size()));
      };

  for (std::size_t ordinal = 0;
       ordinal < layer.fused_two_site_gates.size(); ++ordinal) {
    const auto &gate = layer.fused_two_site_gates[ordinal];
    if (gate.source_matrix == MakeIdentity4()) {
      for (const std::size_t site : {gate.sites.first, gate.sites.second}) {
        const auto &one_site = OneSiteAt(layer, site);
        add_one_site(
            one_site,
            OneSiteSourceIds(layer_lineage, authenticated.fingerprint,
                             layer_ordinal, site, true),
            tasks.size());
      }
      compiled_operations.push_back(MakeCompiledOperation(
          authenticated.fingerprint, layer_ordinal,
          CompiledOperationKind::kSkippedIdentity,
          {TwoSiteSourceId(layer_lineage, authenticated.fingerprint,
                           layer_ordinal, ordinal)},
          {gate.sites.first, gate.sites.second}, gate.source_matrix,
          std::nullopt, "none", std::string("exact-I4"),
          compiled_operations.size()));
      continue;
    }
    const auto &first = bindings.at(gate.sites.first);
    const auto &second = bindings.at(gate.sites.second);
    const std::uint64_t gate_checksum = MatrixChecksum(gate.fused_matrix);
    DistributedLayerTaskKind kind;
    std::vector<std::size_t> touched;
    sam::local::FixedPartitionTask authenticated_task = [&]() {
      if (first.block_index == second.block_index) {
        kind = DistributedLayerTaskKind::kWithinBlockTwoSite;
        touched = {first.block_index};
        return sam::local::FixedPartitionTask{
            sam::local::AuthenticatedLocalTwoSiteTask(
                layer_ordinal, ordinal, first.block_index, first.block_id,
                sam::local::EndpointBinding(
                    gate.sites.first, sam::local::BlockSide::kLeft,
                    first.local_position),
                sam::local::EndpointBinding(
                    gate.sites.second, sam::local::BlockSide::kLeft,
                    second.local_position),
                gate.fused_matrix)};
      }
      const std::size_t left = std::min(first.block_index, second.block_index);
      const std::size_t right = std::max(first.block_index, second.block_index);
      if (right - left != 1) {
        throw sam::local::LocalInputError(
            "cross-block gate endpoints must occupy adjacent blocks");
      }
      kind = DistributedLayerTaskKind::kCrossBlockTwoSite;
      touched = {left, right};
      return sam::local::FixedPartitionTask{sam::local::CrossBlockGateTask(
          layer_ordinal, ordinal, left, right,
          blocks[left].block_id,
          blocks[right].block_id,
          sam::local::EndpointBinding(
              gate.sites.first,
              first.block_index == left ? sam::local::BlockSide::kLeft
                                        : sam::local::BlockSide::kRight,
              first.local_position),
          sam::local::EndpointBinding(
              gate.sites.second,
              second.block_index == left ? sam::local::BlockSide::kLeft
                                         : sam::local::BlockSide::kRight,
              second.local_position),
          gate.fused_matrix)};
    }();
    const std::size_t occurrence = tasks.size();
    const std::uint64_t fingerprint = PlannedTaskFingerprint(
        authenticated.fingerprint, layer_ordinal, source_generation,
        partition_fingerprint, kind, occurrence, gate_checksum, touched);
    tasks.push_back(DistributedPlannedTask(
        kind, occurrence, source_generation, gate_checksum,
        std::move(touched), std::move(authenticated_task), fingerprint));
    std::vector<std::string> source_ids = OneSiteSourceIds(
        layer_lineage, authenticated.fingerprint, layer_ordinal,
        gate.sites.first, false);
    auto right_source_ids = OneSiteSourceIds(
        layer_lineage, authenticated.fingerprint, layer_ordinal,
        gate.sites.second, false);
    source_ids.insert(source_ids.end(), right_source_ids.begin(),
                      right_source_ids.end());
    source_ids.push_back(TwoSiteSourceId(
        layer_lineage, authenticated.fingerprint, layer_ordinal, ordinal));
    compiled_operations.push_back(MakeCompiledOperation(
        authenticated.fingerprint, layer_ordinal,
        kind == DistributedLayerTaskKind::kCrossBlockTwoSite
            ? CompiledOperationKind::kCrossBlockTwoSite
            : CompiledOperationKind::kWithinBlockTwoSite,
        std::move(source_ids), {gate.sites.first, gate.sites.second},
        gate.fused_matrix, occurrence,
        "G_ij*(U_i_acc tensor U_j_acc)", std::nullopt,
        compiled_operations.size()));
  }

  for (std::size_t local_ordinal = 0;
       local_ordinal < layer.unfused_one_site_gates.size(); ++local_ordinal) {
    const auto &gate = layer.unfused_one_site_gates[local_ordinal];
    add_one_site(
        gate, OneSiteSourceIds(layer_lineage, authenticated.fingerprint,
                               layer_ordinal, gate.site, true),
        local_ordinal);
  }

  const auto built_waves = AssignWaves(tasks);
  std::vector<DistributedExecutionWave> waves;
  waves.reserve(built_waves.size());
  for (std::size_t ordinal = 0; ordinal < built_waves.size(); ++ordinal) {
    waves.push_back(DistributedExecutionWave(
        ordinal, built_waves[ordinal].task_ordinals,
        WaveFingerprint(ordinal, built_waves[ordinal], tasks)));
  }
  AssignReceiptWaves(waves, &compiled_operations);
  return {std::move(tasks),std::move(waves),std::move(compiled_operations)};
}
} // namespace sam::distributed

namespace sam::distributed::detail {
namespace {
std::size_t AddBytes(std::size_t a,std::size_t b){return sam::local::CheckedAdd({a,b});}
std::size_t MulBytes(std::size_t a,std::size_t b){return sam::local::CheckedMultiply({a,b});}
std::size_t TextBytes(const std::string& s){return AddBytes(sizeof(std::string),AddBytes(s.capacity(),1));}
std::size_t JsonStorageBytes(const nlohmann::ordered_json& j,std::size_t depth=0) {
  if(depth>=64)throw sam::local::LocalInputError("logical layer metadata nesting exceeds bound");
  std::size_t n=sizeof(j);
  if(j.is_string())n=AddBytes(n,TextBytes(j.get_ref<const std::string&>()));
  else if(j.is_array()) {
    const auto& a=j.get_ref<const nlohmann::ordered_json::array_t&>();n=AddBytes(n,AddBytes(sizeof(a),MulBytes(a.capacity(),sizeof(a[0]))));
    for(const auto& v:a)n=AddBytes(n,JsonStorageBytes(v,depth+1));
  } else if(j.is_object()) {
    const auto& a=j.get_ref<const nlohmann::ordered_json::object_t&>();n=AddBytes(n,AddBytes(sizeof(a),MulBytes(a.capacity(),sizeof(nlohmann::ordered_json::object_t::value_type))));
    for(const auto& v:a)n=AddBytes(n,AddBytes(TextBytes(v.first),JsonStorageBytes(v.second,depth+1)));
  }
  return n;
}
}
std::size_t CircuitMetadataStorageBytes(const CircuitIR& c) {
  auto n=AddBytes(sizeof(c),JsonStorageBytes(c.provenance));
  for(const auto* text:{&c.schema,&c.initial_bitstring,&c.fingerprint_algorithm,&c.fingerprint})n=AddBytes(n,TextBytes(*text));
  n=AddBytes(n,MulBytes(c.topology.coordinates.capacity(),sizeof(SiteCoordinate)));
  n=AddBytes(n,MulBytes(c.topology.physical_edges.capacity(),sizeof(OrderedEdge)));
  for(const auto& m:c.topology.matchings)n=AddBytes(n,MulBytes(m.capacity(),sizeof(OrderedEdge)));
  n=AddBytes(n,MulBytes(c.layers.capacity(),sizeof(EntanglingLayer)));
  for(const auto& layer:c.layers) {
    for(const auto* gates:{&layer.one_site_gates,&layer.unfused_one_site_gates}) {
      n=AddBytes(n,MulBytes(gates->capacity(),sizeof(OneSiteGate)));
      for(const auto& g:*gates)n=AddBytes(n,TextBytes(g.name));
    }
    n=AddBytes(n,MulBytes(layer.fused_two_site_gates.capacity(),sizeof(TwoSiteGate)));
    for(const auto& g:layer.fused_two_site_gates)n=AddBytes(n,TextBytes(g.source_kind));
  }
  return n;
}
std::size_t LogicalLayerScratchMetadataBytes(const CircuitIR& c,std::size_t layer,
    const std::vector<DistributedPartitionBlockInput>& blocks,const CircuitLoweringLineage* lineage) {
  const auto& current=c.layers.at(layer);auto n=AddBytes(16384,MulBytes(CircuitMetadataStorageBytes(c),32));
  n=AddBytes(n,MulBytes(c.num_sites,128));
  n=AddBytes(n,MulBytes(AddBytes(MulBytes(current.fused_two_site_gates.size(),3),current.unfused_one_site_gates.size()),8192));
  for(const auto& b:blocks)n=AddBytes(n,AddBytes(256,MulBytes(b.physical_site_ids.size(),32)));
  if(lineage) {
    auto bytes=AddBytes(4096,AddBytes(TextBytes(lineage->source_resolved_fingerprint),TextBytes(lineage->transport_circuit_fingerprint)));
    bytes=AddBytes(bytes,MulBytes(lineage->layers.capacity(),sizeof(TransportLayerLoweringLineage)));
    for(const auto& l:lineage->layers) {
      if(l.logical_entangling_layer_id)bytes=AddBytes(bytes,TextBytes(*l.logical_entangling_layer_id));
      bytes=AddBytes(bytes,MulBytes(l.one_site_sources.capacity(),sizeof(OneSiteLoweringLineage)));
      for(const auto& source:l.one_site_sources){bytes=AddBytes(bytes,MulBytes(source.source_gate_ids.capacity(),sizeof(std::string)));for(const auto& id:source.source_gate_ids)bytes=AddBytes(bytes,TextBytes(id));}
      bytes=AddBytes(bytes,MulBytes(l.two_site_sources.capacity(),sizeof(TwoSiteLoweringLineage)));
      for(const auto& source:l.two_site_sources)bytes=AddBytes(bytes,AddBytes(TextBytes(source.source_gate_id),TextBytes(source.source_name)));
    }
    n=AddBytes(n,MulBytes(bytes,8));
  }
  return n;
}
std::size_t LogicalLayerStorageBytes(const std::vector<DistributedPlannedTask>& tasks,
    const std::vector<DistributedExecutionWave>& waves,const std::vector<CompiledOperationReceipt>& operations) {
  auto n=AddBytes(MulBytes(tasks.capacity(),sizeof(DistributedPlannedTask)),MulBytes(waves.capacity(),sizeof(DistributedExecutionWave)));
  n=AddBytes(n,MulBytes(operations.capacity(),sizeof(CompiledOperationReceipt)));
  for(const auto& task:tasks)n=AddBytes(n,MulBytes(task.touched_block_indices().capacity(),sizeof(std::size_t)));
  for(const auto& wave:waves)n=AddBytes(n,MulBytes(wave.task_ordinals().capacity(),sizeof(std::size_t)));
  for(const auto& op:operations) {
    for(const auto* text:{&op.operation_id,&op.matrix_sha256,&op.fusion_order})n=AddBytes(n,TextBytes(*text));
    if(op.skip_reason)n=AddBytes(n,TextBytes(*op.skip_reason));
    n=AddBytes(n,MulBytes(op.source_gate_ids.capacity(),sizeof(std::string)));for(const auto& id:op.source_gate_ids)n=AddBytes(n,TextBytes(id));
    n=AddBytes(n,AddBytes(MulBytes(op.ordered_sites.capacity(),sizeof(std::size_t)),JsonStorageBytes(op.matrix)));
  }
  return n;
}
} // namespace sam::distributed::detail
