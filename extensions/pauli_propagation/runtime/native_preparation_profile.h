#ifndef SAM_MPO_MEASUREMENT_NATIVE_PREPARATION_PROFILE_H_
#define SAM_MPO_MEASUREMENT_NATIVE_PREPARATION_PROFILE_H_
#include "native_operator_evolution.h"
#include "native_preparation_admission.h"
#include "json.hpp"
#include <string_view>
namespace sam::mpo_measurement::inverse::profile {
using J=nlohmann::json;
// Cut summaries are local SVD tails in the normalized Pauli/Hilbert-Schmidt
// representation. Every cut enters the layer and prefix accumulators once.
struct CutSummary {
  S count=0,max_kept=0;
  double largest_tail=0,tail_rss=0,first_discarded=0,smallest_kept=0;
  void Add(const Cut& cut){
    smallest_kept=count?std::min(smallest_kept,cut.smallest_kept):cut.smallest_kept;
    ++count;max_kept=std::max(max_kept,cut.kept);
    first_discarded=std::max(first_discarded,cut.first_discarded);
    largest_tail=std::max(largest_tail,cut.discarded_l2);tail_rss=std::hypot(tail_rss,cut.discarded_l2);
  }
  J Record()const{return {{"cut_count",count},{"max_kept",max_kept},{"max_discarded_l2",largest_tail},
    {"discarded_l2_rss",tail_rss},{"max_first_discarded",first_discarded},
    {"min_smallest_kept",count?J(smallest_kept):J(nullptr)}};}
};
struct Profile {
  double stage=0,gemm=0,route=0,mpi=0,publication=0;
  double core_svd=0,qr_lq=0,backtransform=0,core_route=0;
  S events=0,peak=0,dmax=1,cuts=0;
  std::uint64_t bytes=0;
  CutSummary layer,prefix;
  void Observe(const Progress& p){
    peak=std::max(peak,p.ledger_peak);
    if(!p.completed)return;
    ++events;stage+=p.seconds;gemm+=p.route.gemm_details.library_seconds;
    route+=p.route.redistribution_seconds;mpi+=p.route.redistribution_communication_seconds;
    bytes+=p.route.redistribution_wire_sent_bytes;
  }
  template<class Sink>void Layer(const OperatorChain& chain,Sink save_gate_cuts){
    layer={};CutSummary current;S step=0,gate=0;
    for(const auto& spin:chain.spins)dmax=std::max(dmax,spin.layout.extents.at(3));
    while(cuts<chain.cut_count){
      const auto& cut=chain.cuts[cuts++];
      if(current.count&&(cut.step!=step||cut.gate!=gate)){save_gate_cuts(step,gate,current);current={};}
      step=cut.step;gate=cut.gate;current.Add(cut);layer.Add(cut);prefix.Add(cut);
      dmax=std::max(dmax,cut.kept);
      core_svd+=1e-9*cut.backend.core_svd_nanoseconds;qr_lq+=1e-9*cut.backend.qr_lq_nanoseconds;
      backtransform+=1e-9*cut.backend.backtransform_nanoseconds;core_route+=1e-9*cut.backend.core_route_nanoseconds;
    }
    if(current.count)save_gate_cuts(step,gate,current);
  }
  J Record()const{return {{"phase_completions",events},{"phase_wall_sum",stage},{"gemm_library_s",gemm},
    {"gemm_library_scope","reported_tensor_operations"},
    {"explicit_route_s",route},{"explicit_route_mpi_s",mpi},{"sent_bytes",bytes},{"ledger_peak",peak},
    {"dmax",dmax},{"publication_s",publication},{"cuts",cuts},{"core_svd_s",core_svd},
    {"cut_qr_lq_s",qr_lq},{"cut_backtransform_s",backtransform},{"cut_core_route_s",core_route},
    {"cut_norm","normalized_pauli_hilbert_schmidt_local_svd"},{"latest_layer_cut_tail",layer.Record()},
    {"prefix_cut_tail",prefix.Record()}};}
};
class Gates {
  struct Phase {S completed=0,max_elements=0,max_rows=0,max_columns=0;double seconds=0.;
    std::array<S,2> last_shape{},max_area_shape{};};
  static constexpr std::array<std::string_view,7> names{"qr","lq","svd","merge","row","column","route"};
  std::array<Phase,names.size()> phases_{};
  S step_=0,gate_=0,peak_=0,bond_=0;
  std::uint64_t calls_=0,bytes_=0;
  double library_=0,mpi_=0;
  bool active_=false;
 public:
  template<class Sink>void Flush(Sink save,bool finished=true){
    if(!active_)return;
    J stages=J::object();
    for(S i=0;i<names.size();++i)if(phases_[i].completed)
      stages[std::string(names[i])]={{"completed",phases_[i].completed},{"wall_s",phases_[i].seconds},
        {"last_shape",phases_[i].last_shape},{"max_area_shape",phases_[i].max_area_shape},
        {"max_elements",phases_[i].max_elements},{"max_rows",phases_[i].max_rows},
        {"max_columns",phases_[i].max_columns}};
    const S center_products=phases_[0].completed+phases_[1].completed;
    save(step_,gate_,{{"completed",finished},{"stages",std::move(stages)},{"reported_tensor_gemm_calls",calls_},
        {"reported_tensor_gemm_library_s",library_},{"completed_center_absorption_products",center_products},
        {"center_product_physical_gemm_calls",nullptr},{"center_product_library_s",nullptr},
        {"explicit_route_mpi_s",mpi_},{"sent_bytes",bytes_},{"ledger_peak",peak_},
        {"max_svd_input_bond",bond_?J(bond_):J(nullptr)}});
    *this=Gates{};
  }
  template<class Sink>void Observe(const Progress& p,Sink save){
    if(active_&&(step_!=p.step||gate_!=p.gate))Flush(save);
    active_=true;step_=p.step;gate_=p.gate;peak_=std::max(peak_,p.ledger_peak);
    if(!p.completed)return;
    const auto it=std::find(names.begin(),names.end(),std::string_view(p.stage));
    if(it==names.end())throw std::logic_error("unclassified completed inverse gate stage");
    auto& phase=phases_[static_cast<S>(it-names.begin())];++phase.completed;
    phase.seconds+=p.seconds;phase.last_shape={p.m,p.n};
    const auto elements=local::CheckedMultiply({p.m,p.n});
    if(elements>phase.max_elements){phase.max_elements=elements;phase.max_area_shape=phase.last_shape;}
    phase.max_rows=std::max(phase.max_rows,p.m);phase.max_columns=std::max(phase.max_columns,p.n);
    if(*it=="svd")bond_=std::max({bond_,p.m/4,p.n/4}); // physical cut is (4L,4R)
    calls_+=p.route.gemm_calls;library_+=p.route.gemm_details.library_seconds;
    mpi_+=p.route.redistribution_communication_seconds;bytes_+=p.route.redistribution_wire_sent_bytes;
  }
  template<class Sink>void Denied(const PhaseLocation& where,Sink save){
    // Metadata and seed admission precede all gates. Publication is after
    // the complete layer, even if its layer visitor has not yet run.
    if(where.stage==PreparationStage::Metadata||where.stage==PreparationStage::Seed)return;
    if(where.stage==PreparationStage::Publication){Flush(save);return;}
    if(active_&&(step_!=where.step||gate_!=where.gate))Flush(save);
    const bool began=active_;
    active_=true;step_=where.step;gate_=where.gate;
    Flush([&](S step,S gate,J row){
      row.update({{"gate_begin_observed",began},{"denied_stage",static_cast<unsigned>(where.stage)},
          {"denied_cut",where.cut},{"denied_shape",where.shape},{"denied_bond",where.bond}});
      save(step,gate,std::move(row));
    },false);
  }
};
}
#endif
