#include "local/zn_resource_plan.h"
#include "contracts/strict_json.h"
#include <iostream>
#include <set>
#include <string>

namespace {
using Json=nlohmann::json;
using sam::resource::Size;
void Keys(const Json& j,std::initializer_list<const char*> allowed){
  if(!j.is_object())throw std::invalid_argument("expected a JSON object");
  const std::set<std::string> keys(allowed.begin(),allowed.end());
  for(auto it=j.begin();it!=j.end();++it)if(!keys.count(it.key()))throw std::invalid_argument("unknown planning key: "+it.key());
}
Size Unsigned(const Json& value){
  if(!value.is_number_unsigned())throw std::invalid_argument("resource sizes must be nonnegative JSON integers");
  const auto n=value.get<std::uint64_t>();
  if(n>std::numeric_limits<Size>::max())throw std::overflow_error("resource size overflow");
  return Size(n);
}
}
int main(){
  try{
    std::string bytes;char c;
    while(std::cin.get(c)){
      if(bytes.size()>=262144)throw std::invalid_argument("planning JSON exceeds 256 KiB");
      bytes.push_back(c);
    }
    const auto request=sam::ParseStrictJson(bytes);
    Keys(request,{"schema","lattice","hardware","physical_tolerance","state_distance_tolerance","effort"});
    if(request.at("schema")!="sam.zn-resource-request.v1")throw std::invalid_argument("unsupported planning schema");
    const auto& lattice=request.at("lattice");Keys(lattice,{"height","columns","chi","order"});
    const sam::resource::Lattice model{Unsigned(lattice.at("height")),Unsigned(lattice.at("columns")),
        Unsigned(lattice.at("chi")),Unsigned(lattice.at("order"))};
    const auto& hardware=request.at("hardware");
    Keys(hardware,{"max_nodes","fixed_nodes","cores_per_node","memory_per_node_bytes","reserve_per_node_bytes","rt_pairs","tiles","profile","automatic_core"});
    sam::resource::Hardware hw;
    hw.max_nodes=Unsigned(hardware.at("max_nodes"));hw.cores_per_node=Unsigned(hardware.at("cores_per_node"));
    if(hardware.contains("fixed_nodes")){hw.fixed_nodes=Unsigned(hardware.at("fixed_nodes"));
      if(!hw.fixed_nodes)throw std::invalid_argument("fixed_nodes must be positive when specified");}
    hw.memory_per_node=Unsigned(hardware.at("memory_per_node_bytes"));hw.reserve_per_node=Unsigned(hardware.at("reserve_per_node_bytes"));
    const auto profile=hardware.at("profile").get<std::string>();
    if(profile!="analytic"&&profile!="lingsheng-202611")throw std::invalid_argument("unknown hardware profile");
    hw.profile=profile=="analytic"?sam::resource::Profile::kAnalytic:sam::resource::Profile::kLingSheng202611;
    hw.automatic_core=hardware.value("automatic_core",true);
    const auto& rt=hardware.at("rt_pairs");
    if(!rt.is_array()||rt.size()>64)throw std::invalid_argument("RT pairs must be a bounded array");
    for(const auto& pair:rt){
      if(!pair.is_array()||pair.size()!=2)throw std::invalid_argument("RT pair must have two integers");
      hw.ranks_per_node.push_back(Unsigned(pair[0]));hw.threads.push_back(Unsigned(pair[1]));
    }
    if(hardware.contains("tiles")){
      hw.tiles.clear();
      if(!hardware.at("tiles").is_array()||hardware.at("tiles").size()>16)throw std::invalid_argument("tiles must be a bounded array");
      for(const auto& tile:hardware.at("tiles"))hw.tiles.push_back(Unsigned(tile));
    }
    hw.custom_effort=true;hw.effort=sam::local::ZnDefaultPartialEffort(model.chi);
    if(request.contains("effort")){
      const auto& effort=request.at("effort");Keys(effort,{"early_exit","compact_width","thin_direct","retry_prefix"});
      hw.effort.early_exit=effort.value("early_exit",hw.effort.early_exit);
      hw.effort.compact_width=effort.value("compact_width",hw.effort.compact_width);
      hw.effort.thin_direct=effort.value("thin_direct",hw.effort.thin_direct);
      hw.effort.retry_prefix=effort.value("retry_prefix",hw.effort.retry_prefix);
    }
    const double tolerance=request.at("physical_tolerance").get<double>();
    const double distance=request.at("state_distance_tolerance").get<double>();
    if(!std::isfinite(distance)||distance<=0||distance>=1)throw std::invalid_argument("invalid state distance tolerance");
    const auto plan=sam::resource::PlanSingleColumn(model,hw,tolerance);
    Json cuts=Json::array();
    for(const auto& shape:sam::resource::PredictSingleColumn(model)){
      const auto effort=sam::local::ZnPlanInitialSvdWork(shape.rows,shape.columns,model.chi,model.order,tolerance,hw.effort);
      cuts.push_back({{"rows_per_sector_estimate",shape.rows},{"columns_per_sector_estimate",shape.columns},
          {"prefix",effort.prefix.cap},{"width",effort.prefix.cap+effort.prefix.extra},
          {"q",effort.powers},{"randomized_admitted",effort.partial}});
    }
    // These configure performance only. Numeric/certificate/fallback switches
    // are preserved by the job builder, not silently replaced by this tool.
    Json environment{{"SAM_ZN_RESOURCE_MODEL",profile},{"SAM_ZN_RESOURCE_THREADS",std::to_string(plan.threads)},
      {"SAM_ZN_RESOURCE_RANKS_PER_NODE",std::to_string(plan.ranks_per_node)},{"SAM_ZN_SECTOR_GRID","auto"},
      {"SAM_ZN_SECTOR_GROUPS",std::to_string(plan.groups)},{"SAM_ZN_SECTOR_NODE_RANKS",std::to_string(plan.ranks_per_node)},
      {"SAM_ZN_PROJECTED_CORE",hw.automatic_core?"auto":"owner"}};
    Json result{{"schema","sam.zn-resource-plan.v1"},{"status","LOCAL_MODEL_RECOMMENDATION"},
      {"scope","single-column balanced-charge peak cut; actual runtime shapes override estimates"},
      {"nodes",plan.nodes},{"ranks_per_node",plan.ranks_per_node},{"threads",plan.threads},{"tile",plan.tile},
      {"parent_grid",plan.parent_grid},{"group_sizes",plan.group_sizes},{"group_grids",plan.group_grids},
      {"representative_core_grid",plan.core_grid},{"chi",model.chi},{"physical_tolerance",tolerance},
      {"state_distance_tolerance",distance},{"effort",{{"early_exit",hw.effort.early_exit},
        {"compact_width",hw.effort.compact_width},{"thin_direct",hw.effort.thin_direct},{"retry_prefix",hw.effort.retry_prefix}}},
      {"cuts",cuts},{"memory_estimate_per_node_bytes",plan.peak_estimate_per_node},
      {"memory_status","ESTIMATE_ONLY; not OS peak; retries and library workspace need live admission"},
      {"peak_cut_first_attempt_seconds_estimate",plan.cut_seconds},
      {"kernel_calibration",plan.calibrated?"bounded-neighbour-model":"analytic-extrapolation"},
      {"selection_basis",plan.current_execution_evidence?"current-qualified-execution-neighbour":"cost-model-estimate"},
      {"hardware",hardware},{"lattice",lattice},
      {"runtime_environment",environment},{"remote_validation","NOT_RUN"},
      {"launch_requirements",{"verify actual binding and math-library threads","set config tile and parent grid",
        "match effort and preserve certificate/fallback settings from original job",
        "remove conflicting explicit core subgroup and completion placement overrides",
        "leave dynamic thread resizing disabled; allocation is fixed for the job"}}};
    std::cout<<result.dump(2)<<'\n';
  }catch(const std::exception& e){std::cerr<<"resource planning rejected: "<<e.what()<<'\n';return 2;}
}
