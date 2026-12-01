#include "app/sam_swap_product_service.h"
#include "app/sam_product_stage.h"
#include "contracts/sha256.h"
#include "resource/checked_arithmetic.h"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
namespace sam::app {
namespace {
using Json=nlohmann::ordered_json;
using S=std::size_t;
using Kind=distributed::SwapOperationKind;
using Clock=std::chrono::steady_clock;
double Seconds(Clock::time_point start) {return std::chrono::duration<double>(Clock::now()-start).count();}
void Require(bool condition,const char* message) {if(!condition)throw std::runtime_error(message);}
double Maximum(MPI_Comm world,double local) {
  double result=0;Require(MPI_Allreduce(&local,&result,1,MPI_DOUBLE,MPI_MAX,world)==MPI_SUCCESS,"swap time reduction failed");return result;
}
void Write(const std::filesystem::path& path,const std::string& bytes) {
  Require(!std::filesystem::exists(path),"swap output already exists");
  std::ofstream stream(path,std::ios::binary);stream.exceptions(std::ios::badbit|std::ios::failbit);
  stream.write(bytes.data(),static_cast<std::streamsize>(bytes.size()));stream.flush();stream.close();
}
std::string Digest(const std::string& bytes) {return Sha256Hex(ComputeSha256(reinterpret_cast<const std::uint8_t*>(bytes.data()),bytes.size()));}
Json Layout(const platform::NativeTensorLayout& layout) {
  return {{"extents",layout.extents},{"row_axes",layout.row_axes},{"column_axes",layout.column_axes},{"tile",layout.tile}};
}
void CheckLayout(const platform::MpiSwapMpsRuntime& engine,const distributed::SwapLayout& expected) {
  Require(engine.columns()==expected.columns&&engine.center()==expected.center,"native swap state differs from compiled layout/center");
  const auto& blocks=engine.blocks();Require(blocks.size()==expected.columns.size(),"native swap block count differs");
  for(S i=0;i<blocks.size();++i){const auto& extents=blocks[i].tensor.layout.extents;
    Require(extents.front()<=expected.bond_bounds.at(i)&&extents.back()<=expected.bond_bounds.at(i+1),"native swap bond exceeds compiled stored bound");
    Require(blocks[i].sites.size()<64 && (std::uint64_t{1}<<blocks[i].sites.size())==expected.physical_dimensions.at(i),"native swap physical dimension differs");
  }
}
void Execute(const distributed::SwapProgram& program,const distributed::SwapOperation& op,
    platform::MpiSwapMpsRuntime& engine) {
  switch(op.kind){
    case Kind::kInitialize:engine.Initialize(program.spec.grid.rows,program.spec.grid.columns,op.after.columns,program.spec.initial.kind=="uniform_ry"?program.spec.initial.theta:0);break;
    case Kind::kMoveCenter:engine.MoveCenter(op.target_center);break;
    case Kind::kMerge:engine.Merge(op.index);break;
    case Kind::kPermute:engine.Permute(op.index,op.columns);break;
    case Kind::kSplit:engine.Split(op.index,op.left_columns,op.right_columns,op.absorb==distributed::SwapAbsorbSide::kLeft?platform::SwapCenterSide::kLeft:platform::SwapCenterSide::kRight);break;
    case Kind::kRX:engine.ApplyRX(op.angle);break;
    case Kind::kZZ:{std::vector<std::pair<S,S>> edges;for(const auto& edge:op.edges)edges.emplace_back(edge.first,edge.second);engine.ApplyZZ(edges,op.angle);break;}
    case Kind::kMeasurement:break;
  }
}
Json Shapes(const platform::MpiSwapMpsRuntime& engine) {
  Json result=Json::array();for(const auto& block:engine.blocks())result.push_back({{"sites_low_bit_first",block.sites},{"layout",Layout(block.tensor.layout)},{"owners",block.group->owners},{"grid",block.group->grid},{"threads",block.group->threads}});return result;
}
void Export(MPI_Comm world,int rank,int size,const platform::MpiSwapMpsRuntime& engine,
    const SwapProductOutput& output,const std::string& program_fingerprint) {
  const auto root=output.root/"final-mps";
  AgreeProductStage(world,[&]{if(rank==0)Require(std::filesystem::create_directory(root),"swap final export directory exists");});
  Json shards=Json::array();
  AgreeProductStage(world,[&]{
    for(S b=0;b<engine.blocks().size();++b){const auto& block=engine.blocks()[b];if(!block.group->gemm)continue;
      const auto& matrix=block.tensor.matrix;const auto local=block.group->gemm->LocalLayout(matrix.global_shape,matrix.tile);
      const std::string name="block-"+std::to_string(b)+"-rank-"+std::to_string(rank)+".bin";
      const auto file=root/name;Require(!std::filesystem::exists(file),"swap shard exists");
      std::ofstream stream(file,std::ios::binary);stream.exceptions(std::ios::failbit|std::ios::badbit);
      // Bounded 64KiB writes, never one stream write per complex element.
      // Explicit real/imag pairs avoid compiler-dependent complex ABI bytes.
      std::array<double,8192> packed{};S used=0;
      for(S col=0;col<local.local_columns;++col)for(S row=0;row<local.local_rows;++row){
        const auto value=matrix.data[col*matrix.leading_dimension+row];
        Require(std::isfinite(value.real)&&std::isfinite(value.imag),"nonfinite native swap export");
        packed[used++]=value.real;packed[used++]=value.imag;
        if(used==packed.size()){stream.write(reinterpret_cast<const char*>(packed.data()),sizeof(packed));used=0;}
      }
      if(used)stream.write(reinterpret_cast<const char*>(packed.data()),static_cast<std::streamsize>(used*sizeof(double)));
      stream.flush();stream.close();
      const auto bytes=resource::CheckedMultiplyU64({16,local.local_rows,local.local_columns});
      Require(std::filesystem::file_size(file)==bytes,"swap export byte count differs");
      shards.push_back({{"block",b},{"rank",rank},{"file",name},{"bytes",bytes},
        {"sha256",Sha256Hex(ComputeFileSha256(file))},{"global_shape",matrix.global_shape},
        {"local_rows",local.local_rows},{"local_columns",local.local_columns},
        {"process_row",local.process_row},{"process_column",local.process_column}});
    }
    Write(root/("rank-"+std::to_string(rank)+".json"),shards.dump(2)+"\n");
  });
  AgreeProductStage(world,[&]{if(rank==0){
    Json all=Json::array();for(int r=0;r<size;++r){std::ifstream stream(root/("rank-"+std::to_string(r)+".json"));Json records;stream>>records;for(const auto& record:records)all.push_back(record);}
    const std::uint16_t endian=1;
    const Json document={{"schema","sam.swap.native_mps.v1"},{"complete",true},{"program_fingerprint",program_fingerprint},
      {"plan_sha256",Digest(output.plan_bytes)},{"source_commit",output.source_commit},{"executable_sha256",output.executable_sha256},
      {"provider_identity",output.provider_identity},{"format","complex128-real-imag-pairs-local-column-major"},
      {"byte_order",*reinterpret_cast<const unsigned char*>(&endian)==1?"little":"big"},
      {"center",engine.center()},{"columns",engine.columns()},{"log_amplitude_scale",static_cast<double>(engine.statistics().log_amplitude_scale)},
      {"blocks",Shapes(engine)},{"shards",all}};
    Write(root/"manifest.json",document.dump(2)+"\n");
  }});
}
}
SwapProductResult RunSwapScientificProduct(MPI_Comm world,const distributed::SwapProgram& program,
    platform::MpiSwapMpsRuntime& engine,const SwapProductOutput& output) {
  AgreeProductStage(world,[&]{distributed::ValidateSwapProgram(program);});
  return RunDecodedSwapScientificProduct(world,program,engine,output);
}
SwapProductResult RunDecodedSwapScientificProduct(MPI_Comm world,const distributed::SwapProgram& program,
    platform::MpiSwapMpsRuntime& engine,const SwapProductOutput& output) {
  const auto start=Clock::now();int rank=0,size=0;
  Require(MPI_Comm_rank(world,&rank)==MPI_SUCCESS&&MPI_Comm_size(world,&size)==MPI_SUCCESS,"swap product communicator invalid");
  SwapProductResult result;std::ofstream moments,journal;
  AgreeProductStage(world,[&]{
    Require(engine.blocks().empty(),"swap product requires fresh engine");
    Require(output.root.is_absolute()&&output.root==output.root.lexically_normal(),"swap output must be absolute normalized path");
    if(rank==0){Require(!std::filesystem::exists(output.root),"swap output directory already exists");
      Require(std::filesystem::create_directories(output.root),"swap output directory not created");
      Write(output.root/"input.json",output.input_bytes);Write(output.root/"plan.json",output.plan_bytes);
      Write(output.root/"program.json",distributed::SwapProgramStructureToJson(program).dump(2)+"\n");
      moments.exceptions(std::ios::badbit|std::ios::failbit);moments.open(output.root/"measurements.csv");
      moments<<"step,time,norm2,mz,mz2,measurement_seconds,direction,panels,gemm_calls,packing_seconds,gemm_seconds,reduction_seconds\n"<<std::setprecision(17);moments.flush();
      journal.exceptions(std::ios::badbit|std::ios::failbit);journal.open(output.root/"operations.jsonl");
    }
  });
  try{
    for(S ordinal=0;ordinal<program.operations.size();++ordinal){const auto& op=program.operations[ordinal];
      AgreeProductStage(world,[&]{if(output.before_operation)output.before_operation(ordinal);if(op.kind!=Kind::kInitialize)CheckLayout(engine,op.before);});
      engine.SetOperationProgress(ordinal);
      const auto operation_start=Clock::now();platform::SwapMomentResult measured;
      if(op.kind==Kind::kMeasurement){
        benchmark::NativeOperationMetadata metadata;metadata.kind="swap_measurement";metadata.layer=op.step;metadata.ordinal=ordinal;metadata.participants=S(size);
        const auto& group=output.moments.compute_group?output.moments.compute_group:engine.blocks().at(engine.center()).group;
        metadata.owner_ranks=group->owners.size();metadata.owner_first_rank=group->owners.front();metadata.owner_nodes=group->nodes;metadata.threads=group->threads;metadata.grid=group->grid;metadata.tile=group->tile;
        metadata.memory_context=engine.ledger().get();metadata.read_memory=[](const void* pointer,benchmark::NativeOperationMemory* memory){const auto& ledger=*static_cast<const local::MemoryLedger*>(pointer);memory->resident_bytes=ledger.resident_bytes();memory->workspace_bytes=ledger.workspace_bytes();memory->peak_total_bytes=ledger.peak_total_bytes();};
        benchmark::NativeOperationScope profile(metadata,&measured.statistics);
        auto moment_options=output.moments;moment_options.profile_boundaries=result.moment_rows<2;
        platform::MeasureSwapMoments(engine,engine.blocks(),engine.center(),moment_options,measured);
      }else Execute(program,op,engine);
      const auto seconds=Maximum(world,Seconds(operation_start));
      if(op.kind==Kind::kMeasurement){
        measured.packing_seconds=Maximum(world,measured.packing_seconds);
        measured.gemm_seconds=Maximum(world,measured.gemm_seconds);
        measured.reduction_seconds=Maximum(world,measured.reduction_seconds);
      }
      AgreeProductStage(world,[&]{CheckLayout(engine,op.after);if(output.after_operation)output.after_operation();});
      if(op.kind==Kind::kMeasurement){result.measurement_seconds+=seconds;++result.moment_rows;result.completed_steps=op.step;}
      else result.evolution_seconds+=seconds;
      const auto io_start=Clock::now();
      AgreeProductStage(world,[&]{if(rank==0){
        if(op.kind==Kind::kMeasurement){
          moments<<op.step<<','<<op.step*program.spec.dt<<','<<measured.norm2<<','<<measured.mz<<','<<measured.mz2<<','<<seconds<<','
            <<(measured.direction==platform::SwapMomentDirection::kLeftToRight?"left-to-right":"right-to-left")<<','<<measured.panels<<','<<measured.gemm_calls<<','<<measured.packing_seconds<<','<<measured.gemm_seconds<<','<<measured.reduction_seconds<<'\n';moments.flush();
        }
        const auto& stats=engine.statistics();
        Json record={{"ordinal",ordinal},{"step",op.step},{"kind",static_cast<int>(op.kind)},{"seconds_max_rank",seconds},
          {"center",engine.center()},{"columns",engine.columns()},{"blocks",Shapes(engine)},
          {"splits",stats.splits},{"center_moves",stats.center_moves},{"discarded_weight_sum",stats.discarded_weight_sum},
          {"log_amplitude_scale",static_cast<double>(stats.log_amplitude_scale)}};
        if(op.kind==Kind::kSplit){record["full_rank"]=stats.last_full_rank;record["retained_rank"]=stats.last_retained_rank;record["discarded_weight"]=stats.last_discarded_weight;}
        if(op.kind==Kind::kMeasurement)record["moment_data_path"]={
          {"resident_group_blocks",measured.resident_group_blocks},{"fallback_group_blocks",measured.fallback_group_blocks},
          {"source_values_read_rank0",measured.source_values_read},{"source_index_candidates_rank0",measured.source_index_candidates},
          {"reused_buffers_rank0",measured.statistics.reused_buffers},{"route_passes_rank0",measured.statistics.redistribution_passes},
          {"route_frames_rank0",measured.statistics.redistribution_frames},{"wire_sent_bytes_rank0",measured.statistics.redistribution_wire_sent_bytes},
          {"wire_received_bytes_rank0",measured.statistics.redistribution_wire_received_bytes},{"admitted_local_bytes_rank0",measured.admitted_local_bytes},
          {"library_internal_mpi","NOT_VERIFIED"}};
        if(op.kind==Kind::kMeasurement){auto& geometry=record["moment_data_path"]["blocks"];geometry=Json::array();
          for(const auto& b:measured.blocks)geometry.push_back({{"block",b.block},{"input_bond",b.input_bond},{"output_bond",b.output_bond},{"physical",b.physical},{"panel",b.panel},{"tail",b.tail},
            {"source_group",b.source_group},{"environment_group",b.environment_group},{"selected_group",b.selected_group},{"grid",b.grid},{"tile",b.tile},{"owner_ranks",b.owner_ranks},{"owner_first",b.owner_first},{"reason",b.reason},
            {"opening_mnk",b.load.opening.mnk},{"closing_mnk",b.load.closing.mnk},{"opening_output_tile_owners",b.load.opening.output_owners},{"closing_output_tile_owners",b.load.closing.output_owners},
            {"geometry_heuristic",double(b.load.heuristic)},{"geometry_scope","metadata estimate; output owners not measured compute ranks; library MPI unobserved"},
            {"admitted_bytes_rank0",b.admitted_bytes},{"packing_seconds_rank0",b.packing_seconds},{"gemm_seconds_rank0",b.gemm_seconds},{"activation_seconds_rank0",b.activation_seconds},{"route_seconds_rank0",b.route_seconds},{"route_frames_rank0",b.route_frames},{"wire_sent_bytes_rank0",b.wire_sent_bytes},{"wire_received_bytes_rank0",b.wire_received_bytes},
            {"route_mapping_seconds_rank0",b.route_mapping_seconds},{"route_packing_seconds_rank0",b.route_packing_seconds},{"route_communication_seconds_rank0",b.route_communication_seconds},{"route_agreement_seconds_rank0",b.route_agreement_seconds},{"route_agreement_calls_rank0",b.route_agreement_calls},{ "owner_exchange_detail_available_rank0",b.owner_exchange_detail_available},{"route_counts_exchange_seconds_rank0",b.route_counts_exchange_seconds},{"route_payload_exchange_seconds_rank0",b.route_payload_exchange_seconds},{"route_counts_exchange_calls_rank0",b.route_counts_exchange_calls},{"route_payload_exchange_calls_rank0",b.route_payload_exchange_calls}});
        }
        journal<<record.dump()<<'\n';journal.flush();
      }});
      result.record_io_seconds+=Maximum(world,Seconds(io_start));
    }
    AgreeProductStage(world,[&]{Require(result.completed_steps==program.spec.steps&&result.moment_rows==program.spec.steps+1,"swap measurement cadence incomplete");if(rank==0){moments.close();journal.close();}});
    const auto export_start=Clock::now();Export(world,rank,size,engine,output,program.fingerprint);result.final_export_seconds=Maximum(world,Seconds(export_start));
    result.total_seconds=Maximum(world,Seconds(start));
    AgreeProductStage(world,[&]{if(rank==0){
      const auto& gates=engine.statistics();
      const Json summary={{"schema","sam.swap.product.v1"},{"status","complete"},{"steps",result.completed_steps},{"measurement_rows",result.moment_rows},
        {"gate_execution",{{"scope","logical successful WORLD counters; not rank-summed or sampled"},
          {"gates",gates.gates},{"diagonal_chains",gates.diagonal_chains},{"diagonal_gates",gates.diagonal_gates},
          {"layout_searches",gates.gate_layout_searches},{"layout_cache_hits",gates.gate_layout_cache_hits},{"layout_conversions",gates.gate_layout_conversions}}},
        {"program_fingerprint",program.fingerprint},{"plan_sha256",Digest(output.plan_bytes)},{"source_commit",output.source_commit},
        {"executable_sha256",output.executable_sha256},{"provider_identity",output.provider_identity},
        {"evolution_seconds",result.evolution_seconds},{"measurement_seconds",result.measurement_seconds},
        {"record_io_seconds",result.record_io_seconds},{"final_export_seconds",result.final_export_seconds},{"method_total_seconds",result.total_seconds},
        {"overlap_status","requires-independent-reference-postprocessing"},{"final_mps","final-mps/manifest.json"}};
      Write(output.root/"summary.json",summary.dump(2)+"\n");
    }});
  }catch(const std::exception& error){
    // Preserve the original failure even if the evidence filesystem is full.
    if(rank==0)try{Write(output.root/"failure.json",Json{{"status","failed"},{"completed_steps",result.completed_steps},{"error",error.what()}}.dump(2)+"\n");}catch(...){}
    throw;
  }
  return result;
}
}
