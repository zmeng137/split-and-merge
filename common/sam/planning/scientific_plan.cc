#include "planning/scientific_plan.h"
#include "planning/scientific_geometry.h"
#include "planning/resource_estimate.h"
#include "contracts/sha256.h"
#include "contracts/strict_json.h"
#include "distributed/swap_program.h"
#include "local/regrouping_plan.h"
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <stdexcept>
namespace sam::planning {
namespace {
using Json = nlohmann::ordered_json;
void Require(bool valid, const char* message) { if (!valid) throw std::invalid_argument(message); }
constexpr std::size_t kMaximumJsonBytes=16U<<20;
std::string ReadBounded(const std::filesystem::path& path) {
  Require(std::filesystem::file_size(path)<=kMaximumJsonBytes,"scientific job exceeds 16 MiB");
  std::ifstream input(path,std::ios::binary); Require(bool(input),"cannot open scientific job");
  std::string bytes; char chunk[4096];
  while(input) {
    input.read(chunk,sizeof(chunk)); const auto count=static_cast<std::size_t>(input.gcount());
    Require(count<=kMaximumJsonBytes-bytes.size(),"scientific job exceeds 16 MiB"); bytes.append(chunk,count);
  }
  Require(input.eof(),"cannot read scientific job"); return bytes;
}
void WriteExclusive(const std::filesystem::path& path,const std::string& bytes) {
  const int fd=::open(path.c_str(),O_CREAT|O_EXCL|O_WRONLY,0600);
  Require(fd>=0,"scientific output already exists or cannot be created");
  try {
    std::size_t offset=0;
    while(offset<bytes.size()) {
      const auto written=::write(fd,bytes.data()+offset,bytes.size()-offset);
      if(written<0&&errno==EINTR) continue;
      Require(written>0,"cannot write scientific output"); offset+=static_cast<std::size_t>(written);
    }
    Require(::fsync(fd)==0,"cannot sync scientific output");
  } catch(...) { ::close(fd); throw; }
  Require(::close(fd)==0,"cannot close scientific output");
}
Json Sorted(const Json& input) {
  if (input.is_object()) {
    std::map<std::string,Json> sorted;
    for (auto it=input.begin();it!=input.end();++it) sorted.emplace(it.key(),Sorted(it.value()));
    Json out=Json::object(); for (const auto& item:sorted) out[item.first]=item.second;
    return out;
  }
  if (input.is_array()) { Json out=Json::array(); for(const auto& item:input) out.push_back(Sorted(item)); return out; }
  return input;
}
std::string Identity(const Json& value) {
  const auto bytes=Sorted(value).dump();
  return Sha256Hex(ComputeSha256(reinterpret_cast<const std::uint8_t*>(bytes.data()),bytes.size()));
}
Json Finish(Json report) {
  report["resource_estimate"]=BuildResourceEstimate(report);
  report["scientific_fingerprint"]=Identity(report);
  return report;
}
void Operation(Json& out, const char* kind, PairedShape shape, std::size_t transition,
    std::size_t block, const char* phase) {
  out.push_back({{"operation",kind},{"m",shape.m},{"n",shape.n},{"k",shape.k},
    {"transition",transition},{"block",block},{"phase",phase}});
}
void Tensor(Json& out, std::size_t partition, std::size_t block,
    const std::vector<std::size_t>& physical, Dimension left, Dimension right) {
  out.push_back({{"partition",partition},{"block",block},{"left",left},
    {"physical",PhysicalDimension(physical.size())},{"right",right},{"physical_site_ids",physical}});
}
Json Circuit(const Json& document, const std::filesystem::path& path) {
  auto normalized=document;
  // Adapt only the launch requirements of the full job parser. No hardware,
  // installed library, memory quota or platform context is inspected here.
  auto& execution=normalized.at("execution");
  execution["expected_mpi_ranks"]=1;
  execution.erase("platform_validation"); execution.erase("memory_bytes_per_rank");
  execution.erase("scheduler_allocation_limit_bytes");
  const auto job=app::ParseSamJobRequest(normalized,path);
  ValidateCircuitOperationModel(job);
  const auto topology=ReadCircuitTopology(job);
  const auto sites=job.circuit.num_sites;
  const Dimension chi=job.stage6.retention.maximum_bond_dimension.value_or(0);
  const bool serial=job.stage6.regroup_mode=="serial_incremental_qr";
  const auto bond=[&](std::size_t cut){return BondBound(cut,sites,chi);};
  Json operations=Json::array(),tensors=Json::array(),transitions=Json::array();
  for(std::size_t q=0;q<topology.partitions.size();++q) {
    std::size_t begin=0;
    for(std::size_t b=0;b<topology.partitions[q].size();++b) {
      const auto width=topology.partitions[q][b];
      Tensor(tensors,q,b,{topology.order.begin()+begin,topology.order.begin()+begin+width},bond(begin),bond(begin+width));
      begin+=width;
    }
  }
  for(std::size_t tr=0;tr<topology.transitions.size();++tr) {
    const auto& source=topology.transitions[tr].first; const auto& target=topology.transitions[tr].second;
    transitions.push_back({{"source_widths",source},{"target_widths",target}});
    const auto logical=local::BuildRegroupingPlan(source,target);
    if(serial) {
      // A moving center traverses source/refinement tensors in either
      // direction. These are bounds, not a claim that every QR is executed.
      const auto& refinement=logical.refinement_partition();
      std::size_t cursor=0;
      for(std::size_t b=0;b<refinement.size();++b) {
        const auto width=refinement[b];
        Tensor(tensors,topology.partitions.size()+tr,b,
          {topology.order.begin()+cursor,topology.order.begin()+cursor+width},
          bond(cursor),bond(cursor+width));
        cursor+=width;
      }
      for(const auto* widths:{&source,&refinement}) {
        cursor=0;
        for(std::size_t b=0;b<widths->size();++b) {
          const auto width=widths->at(b);
          Operation(operations,"qr",{resource::CheckedMultiplyU64({bond(cursor),PhysicalDimension(width)}),
            bond(cursor+width),0},tr,b,"incremental-center-bound");
          Operation(operations,"lq",{bond(cursor),
            resource::CheckedMultiplyU64({PhysicalDimension(width),bond(cursor+width)}),0},tr,b,"incremental-center-bound");
          cursor+=width;
        }
      }
    }
    std::size_t begin=0;
    for(const auto& chain:logical.source_splits()) {
      const auto width=source.at(chain.source_block_index); std::size_t cursor=begin;
      for(std::size_t i=0;i+1<chain.refinement_segments.size();++i) {
        const auto part=chain.refinement_segments[i];
        Operation(operations,"svd",SplitShape(bond(cursor),part,begin+width-cursor-part,bond(begin+width)),tr,chain.source_block_index,"regroup-split");
        cursor+=part;
      }
      begin+=width;
    }
    begin=0;
    for(std::size_t b=0;b<logical.target_merges().size();++b) {
      const auto& chain=logical.target_merges()[b]; const auto& parts=logical.refinement_partition();
      std::size_t prefix=parts.at(chain.refinement_begin);
      for(std::size_t i=1;i<chain.refinement_count;++i) {
        const auto part=parts.at(chain.refinement_begin+i);
        Operation(operations,"gemm",MergeShape(bond(begin),prefix,part,bond(begin+prefix+part),bond(begin+prefix)),tr,b,"regroup-merge");
        prefix+=part;
      }
      begin+=target.at(b);
    }
  }
  const Json schedule=job.dynamic_partition_schedule ? distributed::ToCanonicalJson(*job.dynamic_partition_schedule,true) : job.partition_document;
  Json source;std::string source_kind;
  for(const auto* field:{"experiment","qsim","qsim_package","qasm","circuit_ir_v2"})
    if(document.contains(field)) {source_kind=field;source=document.at(field);break;}
  if(source_kind=="experiment") source.erase("resources");
  // Bind gates and seeds through their scientific input representation.
  // Generated trigonometric matrix bits belong to numerical execution and
  // can differ between libm implementations without changing this workload.
  const auto identity=Identity(source);
  Json report={{"schema","sam.scientific_plan.v1"},{"job_kind","circuit"},{"num_sites",sites},
    {"bound_semantics","conservative-logical-dimensions-not-attained-runtime-dimensions"},
    {"circuit_identity",{{"source_kind",source_kind},{"canonical_sha256",identity},
      {"layer_count",job.circuit.layers.size()}}},{"compiled_schedule",schedule},
    {"retention",Sorted(execution.at("retention"))},{"transitions",transitions},
    {"operations",operations},{"logical_tensor_bounds",tensors}};
  // Preserve the legacy parallel report/fingerprint byte-for-byte.
  if(serial)report["regroup_mode"]=job.stage6.regroup_mode;
  return Finish(std::move(report));
}
Json Swap(const Json& document) {
  const auto program=distributed::CompileSwapProgram(distributed::ParseSwapIsingSpec(document));
  Json operations=Json::array(),tensors=Json::array();
  const auto tensor_layout=[&](const distributed::SwapLayout& layout,std::size_t ordinal) {
    for(std::size_t b=0;b<layout.columns.size();++b) {
      std::vector<std::size_t> sites;
      for(const auto column:layout.columns[b])for(std::size_t row=0;row<program.spec.grid.rows;++row)
        sites.push_back((column-1)*program.spec.grid.rows+row);
      Tensor(tensors,ordinal,b,sites,layout.bond_bounds.at(b),layout.bond_bounds.at(b+1));
    }
  };
  tensor_layout(program.initial_layout,0);
  for(std::size_t i=0;i<program.operations.size();++i) {
    const auto& op=program.operations[i];
    tensor_layout(op.after,i+1);
    if(op.kind==distributed::SwapOperationKind::kSplit)
      Operation(operations,"svd",{op.matrix_rows_bound,op.matrix_columns_bound,0},i,op.index,"swap-split");
    else if(op.kind==distributed::SwapOperationKind::kMoveCenter)
      Operation(operations,op.target_center>op.index?"qr":"lq",{op.matrix_rows_bound,op.matrix_columns_bound,0},i,op.index,"swap-center");
  }
  return Finish({{"schema","sam.scientific_plan.v1"},{"job_kind","swap"},
    {"num_sites",resource::CheckedMultiplyU64({program.spec.grid.rows,program.spec.grid.columns})},
    {"bound_semantics","compiled-stored-dimension-upper-bounds-not-attained-runtime-dimensions"},
    {"circuit_identity",{{"source_kind","swap_ising"},{"canonical_sha256",Identity(document)}}},
    {"compiled_schedule",distributed::SwapProgramStructureToJson(program)},
    {"retention",{{"maximum_bond_dimension",program.spec.numerics.chi_max},{"truncation_tolerance",program.spec.numerics.trunc_tol}}},
    {"max_total_elements_bound",program.max_total_elements_bound},
    {"transitions",Json::array()},{"operations",operations},{"logical_tensor_bounds",tensors}});
}
}
Json BuildScientificPlan(const Json& document,const std::filesystem::path& path) {
  if(document.at("schema")=="sam.swap_ising.v1")return Swap(document);
  Require(document.at("schema")=="sam.job.v2","unsupported scientific schema; use sam.swap_ising.v1 for Torus");
  return Circuit(document,path);
}
distributed::SwapProgram PrepareSwapProgramForPlanning(const Json& job,const Json* report) {
  const auto spec=distributed::ParseSwapIsingSpec(job);
  if(!report)return distributed::CompileSwapProgram(spec);
  Require(report->at("schema")=="sam.scientific_plan.v1"&&report->at("job_kind")=="swap"&&report->at("circuit_identity").at("source_kind")=="swap_ising","invalid supplied swap scientific report");
  auto content=*report;content.erase("scientific_fingerprint");
  Require(report->at("scientific_fingerprint")==Identity(content),"scientific report content identity differs");
  Require(report->at("circuit_identity").at("canonical_sha256")==Identity(job),"scientific report job identity differs");
  auto program=distributed::DecodeSwapProgramStructure(report->at("compiled_schedule"));
  Require(distributed::SwapSpecToJson(program.spec)==distributed::SwapSpecToJson(spec),"compiled schedule spec differs from job");
  const auto exact=[](const Json& j){return j.is_number_integer()&&(j.is_number_unsigned()||j.get<std::int64_t>()>=0);};
  const auto& sites=report->at("num_sites");const auto& chi=report->at("retention").at("maximum_bond_dimension");const auto& tol=report->at("retention").at("truncation_tolerance");
  Require(exact(sites)&&sites==resource::CheckedMultiplyU64({spec.grid.rows,spec.grid.columns})&&exact(chi)&&chi==spec.numerics.chi_max&&tol.is_number()&&tol==spec.numerics.trunc_tol,"scientific report dimensions/retention differ");
  return program;
}
void ValidateScientificPlan(const Json& report,const Json& job,const std::filesystem::path& path) {
  Require(Sorted(report)==Sorted(BuildScientificPlan(job,path)),"scientific plan differs from rebuilt job workload");
}
int RunScientificPlanCli(int argc,char** argv,bool allow_swap,std::size_t maximum_sites) {
  Require(argc==6,"science-plan accepts exactly --job FILE --output FILE");
  std::map<std::string,std::filesystem::path> options;
  for(int i=2;i<argc;i+=2) {
    const std::string key=argv[i];
    Require(key=="--job"||key=="--output","science-plan unknown option");
    Require(options.emplace(key,std::filesystem::absolute(argv[i+1]).lexically_normal()).second,"science-plan duplicate option");
  }
  Require(options.size()==2,"science-plan requires job and output");
  const auto& path=options.at("--job");
  const auto bytes=ReadBounded(path);
  const auto document=ParseStrictJson(bytes);
  if(!allow_swap) Require(document.at("schema")=="sam.job.v2","x86 profile requires sam.job.v2");
  const auto report=BuildScientificPlan(document,path);
  Require(report.at("job_kind")=="swap"||!maximum_sites||report.at("num_sites").get<std::size_t>()<=maximum_sites,"x86 circuit test profile supports at most 27 sites");
  const auto& output=options.at("--output");
  const auto report_bytes=report.dump(report.at("job_kind")=="swap"?-1:2)+"\n";
  Require(report_bytes.size()<=kMaximumJsonBytes,"scientific report exceeds 16 MiB");
  WriteExclusive(output,report_bytes);
  std::cout<<output.string()<<'\n'; return 0;
}
}  // namespace sam::planning
