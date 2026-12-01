#pragma once
#include "native_live_forward.h"
#include "native_worker_io.h"
#include "saved_checkpoint.h"
#include "native_saved_reader.h"

namespace sam::mpo_measurement::live {
// Both inputs have passed deterministic program authentication. The operator
// program may be longer than the program which exported the measured state.
inline void ValidateSavedWindow(const distributed::SwapProgram& saved,
    const distributed::SwapProgram& target,const ForwardPlan& plan,const worker_io::J& ref,
    std::size_t depth) {
  using namespace worker_io;
  Require(depth>0&&plan.step<target.spec.steps&&depth<=target.spec.steps-plan.step&&
          Num(ref,"source_step")==plan.step&&Num(ref,"source_operation")==plan.operation,
          "saved measurement and operator window start at different boundaries");
  if(&saved!=&target)
    benchmark::mpo_checkpoint_reader::ValidateZnResumeProgramPrefix(saved,target,CheckedAdd({plan.operation,1}));
  const auto& boundary=target.operations.at(plan.operation);
  Require(boundary.kind==distributed::SwapOperationKind::kMeasurement&&boundary.step==plan.step,
          "operator window does not start at the saved measurement");
  const auto rows=target.spec.grid.rows;
  const auto& order=ref.at("physical_order");
  Require(order.is_array()&&order.size()==CheckedMultiply({rows,target.spec.grid.columns}),
          "saved operator physical-order length differs");
  std::size_t i=0;
  for(const auto& group:boundary.after.columns)for(const auto col:group)for(std::size_t row=0;row<rows;++row)
    Require(Number(order.at(i++))==(col-1)*rows+row,"saved operator physical order differs");
  Require(i==order.size(),"saved operator physical order incomplete");
}

// Load the authenticated state once on the parent allocation. This path executes
// no gates, canonicalization, SVD or ordinary moment sweep.
inline ForwardResult RestoreSource(const platform::ScalapackNativeGemm& s,
    const distributed::SwapProgram& program,const ForwardPlan& plan,const worker_io::J& cfg,
    std::size_t tile,worker_io::J& profile){
  using namespace worker_io;
  benchmark::ZnMatchedResumeRequest request;
  platform::NativeZnStateExportContext provenance;
  torus::Json manifest;std::optional<local::MemoryReservation> metadata;
  std::optional<SavedMeasurement> boundary;
  rt::Phase(s.borrowed_communicator(),[&]{
    request.state_root=Text(cfg,"checkpoint");request.program_path=Text(cfg,"program");
    request.manifest_sha256=Text(cfg,"manifest_sha256");
    request.metadata_budget_bytes=Num(cfg,"metadata_budget_bytes");
    request.io_frame_elements=Num(cfg,"io_frame_elements");
    const auto file=request.state_root/"manifest.json";const S bytes=fs::file_size(file);
    const S cost=JsonCost(bytes);Require(cost<=request.metadata_budget_bytes,"saved manifest metadata cap exceeded");
    metadata.emplace(s.ledger()->ReserveResident(cost));
    // The checkpoint reader compares the producer's ordered numerical contract.
    // Parsing into the worker command JSON first would sort nested object keys.
    const auto raw=Raw(file,bytes);
    Require(a::HashBytes(raw)==a::Digest(request.manifest_sha256),"saved manifest hash differs");
    manifest=torus::Json::parse(raw);
    const auto& p=manifest.at("provenance");const auto& policy=manifest.at("truncation_policy");
    Require(p.at("program_sha256")==Text(cfg,"program_sha256")&&
      p.at("source_sha256")==Text(cfg,"source_sha256")&&p.at("executable_sha256")==Text(cfg,"executable_sha256"),
      "saved source provenance differs");
    boundary.emplace(ValidateSavedMeasurement(manifest,program));
    Require(boundary->completed_steps==plan.step&&boundary->next_operation-1==plan.operation,
            "saved manifest differs from requested source step or operation");
    provenance.source_commit=p.at("source_commit").get<std::string>();
    provenance.source_sha256=p.at("source_sha256").get<std::string>();
    provenance.executable_sha256=p.at("executable_sha256").get<std::string>();
    provenance.reflection_partners=policy.at("reflection_partners");
    provenance.partner_rtol=policy.at("partner_rtol");provenance.partner_atol=policy.at("partner_atol");
    provenance.execution_metadata=p.at("execution_metadata");
  });
  AgreeDigest(s.borrowed_communicator(),a::Digest(request.manifest_sha256));
  benchmark::ZnResumeReadStatistics stats;
  auto loaded=benchmark::ReadZnSavedMeasurement(s,program,provenance,request,tile,&stats);
  ForwardResult result;
  rt::Phase(s.borrowed_communicator(),[&]{
    Require(loaded.next_operation==boundary->next_operation&&loaded.state.columns==boundary->columns&&
      loaded.state.completed_steps==boundary->completed_steps&&loaded.state.center==boundary->center&&
      loaded.state.tensors.size()==program.operations.at(plan.operation).after.columns.size(),
      "restored measurement boundary differs");
    result.state=std::move(loaded.state);
    result.last.norm2=manifest.at("runtime_moments").at("norm2");
    result.last.mz=manifest.at("runtime_moments").at("mz");
    result.last.mz2=manifest.at("runtime_moments").at("mz2");
    profile={{"strategy",stats.strategy},{"source_ranks",stats.source_ranks},{"target_ranks",stats.target_ranks},
      {"shards_opened",stats.shards_opened},{"chunks_verified",stats.chunks_verified},
      {"payload_read_bytes",stats.payload_read_bytes},{"read_seconds",stats.read_seconds},
      {"hash_seconds",stats.hash_seconds},{"decode_seconds",stats.decode_seconds},{"total_seconds",stats.total_seconds},
      {"route_seconds",stats.route.redistribution_seconds},
      {"route_communication_seconds",stats.route.redistribution_communication_seconds}};
  });
  return result;
}
}
