#pragma once
#include "distributed/swap_program.h"
#include "symmetry/zn_swap_plan.h"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace sam::mpo_measurement {
struct SavedMeasurement {
  std::string schema;
  std::size_t next_operation, completed_steps, center;
  std::vector<std::size_t> columns;

  torus::Json Identity() const {
    return {{"state_schema",schema},{"completed_steps",completed_steps},
            {"completed_operation",next_operation-1},{"center",center}};
  }
};

inline SavedMeasurement ValidateSavedMeasurement(const torus::Json& manifest,
    const distributed::SwapProgram& program) {
  using S=std::size_t;
  const auto require=[](bool ok,const char* message){
    if(!ok) throw std::invalid_argument(message);
  };
  const auto count=[&](const torus::Json& value){
    require(value.is_number_unsigned()&&value.get<std::uint64_t>()<=std::numeric_limits<S>::max(),
            "saved measurement integer invalid");
    return value.get<S>();
  };
  const auto schema=manifest.at("schema").get<std::string>();
  const bool checkpoint=schema=="sam.zn_mps.checkpoint.v2";
  require(checkpoint||schema=="sam.zn_mps.final_state.v1","unsupported saved measurement schema");
  require(manifest.at("complete")==true,"saved measurement state is incomplete");
  if(checkpoint)
    require(manifest.at("measurement_completed")==true,"saved checkpoint measurement is pending");
  const auto& state=manifest.at("state");
  const S operation=count(state.at("completed_operation"));
  const S steps=count(state.at("completed_steps"));
  const S center=count(state.at("center"));
  require(operation<program.operations.size(),"saved measurement operation is outside the program");
  if(checkpoint)
    require(operation>0&&count(state.at("completed_evolution_operation"))==operation-1&&steps>0,
            "saved checkpoint evolution boundary differs");
  else
    require(operation+1==program.operations.size()&&steps==program.spec.steps,
            "saved final state does not finish the program");
  const auto& boundary=program.operations[operation];
  require(boundary.kind==distributed::SwapOperationKind::kMeasurement&&boundary.step==steps&&
          boundary.after.center==center,"saved state differs from the completed measurement boundary");
  const S columns=program.spec.grid.columns;
  const auto& groups=boundary.after.columns;
  const bool grouped=checkpoint&&symmetry::ZnSwapUsesGroupedColumns(program.spec);
  require(center<groups.size()&&count(state.at("total_charge"))==0,
          "saved measurement center or total charge differs");
  const auto& order=state.at("physical_column_order");
  require(order.is_array()&&order.size()==columns&&state.contains("column_groups")==grouped,
          "saved measurement physical layout differs");
  if(grouped)require(state.at("column_groups").is_array()&&state.at("column_groups").size()==groups.size(),
                     "saved measurement group count differs");
  SavedMeasurement measurement{schema,operation+1,steps,center,{}};
  measurement.columns.reserve(columns);
  std::vector<bool> seen(columns,false);
  for(S site=0;site<groups.size();++site) {
    const auto& group=groups[site];
    require(group.size()==1||(grouped&&group.size()==2),"saved measurement group width unsupported");
    if(grouped)require(state.at("column_groups").at(site).is_array()&&
                       state.at("column_groups").at(site).size()==group.size(),"saved measurement group width differs");
    for(S offset=0;offset<group.size();++offset){
      const S col=group[offset];
      require(col>0&&col<=columns&&!seen[col-1]&&count(order.at(measurement.columns.size()))==col&&
              (checkpoint||col==site+1),"saved measurement physical column order differs");
      if(grouped)require(count(state.at("column_groups").at(site).at(offset))==col,"saved measurement column group differs");
      seen[col-1]=true;measurement.columns.push_back(col);
    }
  }
  require(measurement.columns.size()==columns,"saved measurement physical column order incomplete");
  const auto& moments=manifest.at("runtime_moments");
  for(const char* key:{"norm2","mz","mz2"}) {
    const auto& moment=moments.at(key);
    require(moment.is_number()&&std::isfinite(moment.get<double>()),"saved measurement moment is invalid");
  }
  require(moments.at("norm2").get<double>()>0,"saved measurement norm is nonpositive");
  return measurement;
}
} // namespace sam::mpo_measurement
