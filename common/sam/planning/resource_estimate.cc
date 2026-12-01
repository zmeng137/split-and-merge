#include "planning/resource_estimate.h"
#include "local/local_errors.h"
#include "platform/scalapack_svd_route.h"
#include "resource/checked_arithmetic.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>

namespace sam::planning {
namespace {
using U = std::uint64_t;
using Json = nlohmann::ordered_json;
using resource::CheckedAddU64;
using resource::CheckedMultiplyU64;
struct ReferenceProfile { U upper, ranks, threads; };
// Frozen ADVISORY snapshot of planning.default_svd_core_profiles() after
// binary-grid normalization and the selected 120k override (2026-10-09).
// First row is the small-SVD default. Below 40k the existing fallback is
// R32/T16. These candidates are not all measured/qualified configurations.
// A regression check compares this snapshot to the unchanged platform table.
constexpr ReferenceProfile kReferenceProfiles[] = {
  {2048, 4, 16},
  {40000, 32, 16}, {44899, 64, 16}, {50397, 64, 16},
  {56569, 64, 16}, {63497, 128, 16}, {71272, 128, 16},
  {80000, 128, 16}, {89797, 256, 16}, {100794, 256, 16},
  {113138, 256, 16}, {126993, 128, 32}, {142544, 256, 32},
  {160000, 256, 32}
};

std::optional<U> ReferenceCores(U m, U n, bool reduce=true) {
  if (m > std::numeric_limits<std::size_t>::max() ||
      n > std::numeric_limits<std::size_t>::max()) return std::nullopt;
  const auto shape=std::array<std::size_t,2>{static_cast<std::size_t>(m),static_cast<std::size_t>(n)};
  const auto core = reduce ? platform::ScalapackSvdCoreShape(shape) : shape;
  // Test against the largest covered area before multiplication, without
  // overflowing even when scientific upper dimensions are very large.
  constexpr U maximum_area = U{160000} * 160000;
  if (!core[0] || !core[1] || core[0] > maximum_area / core[1])
    return std::nullopt;
  const U area = CheckedMultiplyU64({core[0], core[1]});
  for (const auto& profile : kReferenceProfiles)
    if (area <= profile.upper * profile.upper)
      return CheckedMultiplyU64({profile.ranks, profile.threads});
  return std::nullopt;
}

U MpsPayload(const Json& scientific) {
  std::map<U, U> partitions;
  for (const auto& tensor : scientific.at("logical_tensor_bounds")) {
    const U bytes = CheckedMultiplyU64({16, tensor.at("left").get<U>(),
        tensor.at("physical").get<U>(), tensor.at("right").get<U>()});
    auto& total = partitions[tensor.at("partition").get<U>()];
    total = CheckedAddU64({total, bytes});
  }
  U maximum = 0;
  for (const auto& partition : partitions) maximum = std::max(maximum, partition.second);
  return maximum;
}

std::optional<U> PeakSvdCores(const Json& scientific) {
  std::map<U, std::map<U, U>> transitions;
  for (const auto& operation : scientific.at("operations")) {
    if (operation.at("operation") != "svd") continue;
    const auto cores = ReferenceCores(operation.at("m").get<U>(), operation.at("n").get<U>());
    if (!cores) return std::nullopt;
    auto& block = transitions[operation.at("transition").get<U>()][operation.at("block").get<U>()];
    block = std::max(block, *cores);
  }
  U maximum = 0;
  for (const auto& transition : transitions) {
    U total = 0;
    for (const auto& block : transition.second) total = CheckedAddU64({total, block.second});
    maximum = std::max(maximum, total);
  }
  return maximum;
}

Json SwapEstimate(const Json& scientific) {
  Json result={{"estimated_memory_bytes",nullptr},{"reference_peak_svd_cores",nullptr},
    {"reference_peak_factor_cores",nullptr},{"basis",{
      {"status","PROVISIONAL"},{"allocation_authority",false},
      {"memory_scope","max-single-compiled-live-layout-complex128-MPS-payload"},
      {"memory_status","LOGICAL_STORAGE_ONLY"},
      {"memory_assumptions",{"16-bytes-per-stored-complex128-element","stored-bond-upper-bounds-including-unit-open-ends","temporary-merged-layouts-included","one-live-layout-at-a-time"}},
      {"memory_exclusions",{"simultaneous-source-and-NEXT-storage","QR-LQ-SVD-factors-and-workspaces","gate-and-moment-workspaces","MPI-runtime-routing-and-grid-padding","allocator-and-library-overhead"}},
      {"core_reference","lingsheng-default-core-table-20261009"},
      {"core_scope","max-sequential-reduced-SVD-kernel-RxT"},
      {"factor_core_scope","max-sequential-full-parent-QR-LQ-or-SVD-area-reference-RxT"},
      {"core_status","PROVISIONAL"},{"factor_core_status","PROVISIONAL"},
      {"core_exclusions",{"reserved-independent-resident-regions","storage-only-ranks","auxiliary-threads"}}}}};
  try {result["estimated_memory_bytes"]=CheckedMultiplyU64({16,scientific.at("max_total_elements_bound").get<U>()});}
  catch(const local::ResourceLimit&){result["basis"]["memory_status"]="INTEGER_OVERFLOW";}
  U svd=0,factor=0;bool svd_known=true,factor_known=true;
  for(const auto& op:scientific.at("operations")) {
    const auto kind=op.at("operation").get<std::string>();
    if(kind!="svd"&&kind!="qr"&&kind!="lq")continue;
    const auto m=op.at("m").get<U>(),n=op.at("n").get<U>();
    if(kind=="svd") {const auto cores=ReferenceCores(m,n);if(cores)svd=std::max(svd,*cores);else svd_known=false;}
    const auto cores=ReferenceCores(m,n,false);if(cores)factor=std::max(factor,*cores);else factor_known=false;
  }
  if(svd_known) {result["reference_peak_svd_cores"]=svd;if(!svd)result["basis"]["core_status"]="NO_SVD_OPERATIONS";}
  else result["basis"]["core_status"]="OUT_OF_REFERENCE_RANGE";
  if(factor_known) {result["reference_peak_factor_cores"]=factor;if(!factor)result["basis"]["factor_core_status"]="NO_FACTOR_OPERATIONS";}
  else result["basis"]["factor_core_status"]="OUT_OF_REFERENCE_RANGE";
  return result;
}

U PowerOfTwoCeiling(U value) {
  U out=1;
  while(out<value)out=CheckedMultiplyU64({out,2});
  return out;
}

// Advisory snapshot of circuit/tools/sam_resources_catalog.json. The separate
// world count includes resident owners; it must not be confused with the child
// SVD communicator. Tests compare all anchors with the source catalogue.
struct SerialReference { U dimension, ranks, world_ranks; };
constexpr SerialReference kSerialReferences[]={{4096,1,32},{8192,16,64},{16384,32,128}};
SerialReference SerialCores(U dimension) {
  for(const auto& profile:kSerialReferences)if(dimension<=profile.dimension) {
    auto result=profile;
    if(dimension<4096) {
      // Below the smallest full-world measurement, use its per-rank area as
      // an estimate, retaining at least one rank. This is not a new timing.
      const U area=CheckedMultiplyU64({dimension,dimension,32});
      constexpr U denominator=U{4096}*4096;
      result.world_ranks=PowerOfTwoCeiling(area/denominator+(area%denominator!=0));
    }
    return result;
  }
  const U area=CheckedMultiplyU64({dimension,dimension});
  constexpr U per_rank=U{16384}*16384/32;
  const U ranks=PowerOfTwoCeiling(area/per_rank+(area%per_rank!=0));
  return {dimension,ranks,CheckedMultiplyU64({ranks,4})};
}

Json SerialEstimate(const Json& scientific) {
  Json result={{"estimated_memory_bytes",nullptr},{"reference_peak_svd_cores",nullptr},
    {"reference_peak_factor_cores",nullptr},{"reference_total_cores",nullptr},
    {"reference_threads_per_rank",16},{"basis",{
      {"status","PROVISIONAL"},{"allocation_authority",false},
      {"memory_status","PROVISIONAL"},
      {"memory_scope","aggregate-serial-source-refinement-merge-center-and-factor-envelope"},
      {"memory_formula","9*max_layout_bytes + 2*max_layout_connector_bytes + max_operation_scratch_bytes"},
      {"memory_assumptions",{"complex128","source-and-refinement-coexist","four-working-copies-per-layout",
        "center-connectors-on-both-owners","merged-blocks-and-full-parent-matrices-included",
        "factor-scratch=16*(4*m*n+4*min(m,n)^2)","merge-scratch=16*(m*k+k*n+m*n)"}},
      {"memory_exclusions",{"MPI-grid-padding-and-runtime","library-query-workspace-and-allocator-overhead",
        "measurement-and-export-workspaces"}},
      {"core_reference","circuit/tools/sam_resources_catalog.json:serial_incremental_qr"},
      {"factor_core_reference","lingsheng-default-core-table-20261009"},
      {"core_scope","max-sequential-core-SVD-RxT"},
      {"total_core_scope","max-catalogue-world-area-estimate-and-parent-factor-reference"},
      {"core_status","REFERENCE_CONFIGURATION_NOT_BENCHMARKED"},
      {"factor_core_status","PROVISIONAL"},
      {"core_extrapolation","above-k16384:pow2ceil(32*(k/16384)^2)-SVD-ranks;world-ranks=4*SVD-ranks;T16"},
      {"core_exclusions",{"auxiliary-threads","additional-storage-ranks-required-by-target-memory-admission"}},
      {"target_execution","separate-deployment-plan-required;x86-remains-8R1T"}}}};
  try {
    const U payload=MpsPayload(scientific);
    std::map<U,U> connectors;
    for(const auto& t:scientific.at("logical_tensor_bounds")) {
      const auto left=t.at("left").get<U>(),right=t.at("right").get<U>();
      auto& value=connectors[t.at("partition").get<U>()];
      value=CheckedAddU64({value,CheckedMultiplyU64({16,left,left}),CheckedMultiplyU64({16,right,right})});
    }
    U connector=0,scratch=0,parent=0;
    for(const auto& pair:connectors)connector=std::max(connector,pair.second);
    for(const auto& op:scientific.at("operations")) {
      const U m=op.at("m").get<U>(),n=op.at("n").get<U>(),k=std::min(m,n);
      const U matrix=CheckedMultiplyU64({m,n});
      parent=std::max(parent,CheckedMultiplyU64({16,matrix}));
      U elements=0;
      if(op.at("operation")=="gemm") {
        const auto inner=op.at("k").get<U>();
        elements=CheckedAddU64({CheckedMultiplyU64({m,inner}),CheckedMultiplyU64({inner,n}),matrix});
      } else elements=CheckedAddU64({CheckedMultiplyU64({4,matrix}),CheckedMultiplyU64({4,k,k})});
      scratch=std::max(scratch,CheckedMultiplyU64({16,elements}));
    }
    result["estimated_memory_bytes"]=CheckedAddU64({CheckedMultiplyU64({9,payload}),
      CheckedMultiplyU64({2,connector}),scratch});
    result["memory_components"]={{"max_layout_bytes",payload},{"max_layout_connector_bytes",connector},
      {"max_matrix_bytes",parent},{"max_operation_scratch_bytes",scratch}};
  } catch(const local::ResourceLimit&) {result["basis"]["memory_status"]="INTEGER_OVERFLOW";}
  try {
    U dimension=0,factor=0;bool known=true;
    for(const auto& op:scientific.at("operations")) {
      const auto kind=op.at("operation").get<std::string>();
      if(kind!="svd"&&kind!="qr"&&kind!="lq")continue;
      const U m=op.at("m").get<U>(),n=op.at("n").get<U>();
      if(kind=="svd")dimension=std::max(dimension,std::min(m,n));
      // Include a wide/tall parent's QR/LQ footprint separately from its core.
      const auto cores=ReferenceCores(m,n,false);
      if(cores)factor=std::max(factor,*cores);else known=false;
    }
    const auto profile=SerialCores(dimension);
    result["reference_peak_svd_cores"]=dimension?CheckedMultiplyU64({profile.ranks,16}):0;
    result["reference_max_svd_dimension"]=dimension;
    if(known) {
      result["reference_peak_factor_cores"]=factor;
      result["reference_total_cores"]=std::max(factor,dimension?CheckedMultiplyU64({profile.world_ranks,16}):U{16});
    } else result["basis"]["factor_core_status"]="OUT_OF_REFERENCE_RANGE";
    if(!dimension)result["basis"]["core_status"]="NO_SVD_OPERATIONS";
    else if(dimension>16384||dimension<4096)result["basis"]["core_status"]="EXTRAPOLATED_NOT_BENCHMARKED";
  } catch(const local::ResourceLimit&) {
    result["reference_peak_svd_cores"]=nullptr;result["reference_total_cores"]=nullptr;
    result["basis"]["core_status"]="INTEGER_OVERFLOW";
  }
  return result;
}
}

Json BuildResourceEstimate(const Json& scientific) {
  if(scientific.at("job_kind")=="swap")return SwapEstimate(scientific);
  if(scientific.value("regroup_mode",std::string{})=="serial_incremental_qr")return SerialEstimate(scientific);
  const U memory_multiplier = 3;
  Json result = {{"estimated_memory_bytes", nullptr}, {"reference_peak_svd_cores", nullptr},
    {"basis", {{"status", "PROVISIONAL"}, {"allocation_authority", false},
      {"memory_multiplier", memory_multiplier},
      {"memory_scope", "max-candidate-partition-sum-complex128-MPS-payload"},
      {"memory_status", "PROVISIONAL"},
      {"core_reference", "lingsheng-default-core-table-20261009"},
      {"core_shape_rule", "QR-LQ-direct-route-of-paired-upper-shape-area-equivalent"},
      {"core_scope", "max-transition-sum-parallel-block-max-sequential-SVD-RxT"},
      {"core_multiplier_numerator", 1},
      {"core_multiplier_denominator", 1},
      {"core_status", "PROVISIONAL"}}}};
  try {
    result["estimated_memory_bytes"] = CheckedMultiplyU64({MpsPayload(scientific), memory_multiplier});
  } catch (const local::ResourceLimit&) {
    result["basis"]["memory_status"] = "INTEGER_OVERFLOW";
  }
  try {
    const auto baseline = PeakSvdCores(scientific);
    if (baseline) {
      result["reference_peak_svd_cores"] = *baseline;
      if (!*baseline) result["basis"]["core_status"] = "NO_SVD_OPERATIONS";
    } else {
      result["basis"]["core_status"] = "OUT_OF_REFERENCE_RANGE";
    }
  } catch (const local::ResourceLimit&) {
    result["basis"]["core_status"] = "INTEGER_OVERFLOW";
  }
  return result;
}
}
