#ifndef SAM_MPO_MEASUREMENT_NATIVE_LIVE_EXPORT_H_
#define SAM_MPO_MEASUREMENT_NATIVE_LIVE_EXPORT_H_
#include "native_live_forward.h"
#include "native_worker_io.h"
namespace sam::mpo_measurement::live {
inline double ExportBoundary(const platform::ScalapackNativeGemm& session,
    const platform::NativeZnSwapState& state,const platform::NativeZnMoments& moments,
    const distributed::SwapProgram& program,const worker_io::J& cfg,
    const std::filesystem::path& root,std::size_t rank){
  using namespace worker_io;
  const auto began=MPI_Wtime();platform::NativeZnStateExportContext context;
  platform::NativeZnStateExportOptions options;
  rt::Phase(session.borrowed_communicator(),[&]{
    const auto json=distributed::ToCanonicalJson(program);const auto raw=json.dump();
    context.program_sha256=Sha256Hex(a::HashBytes(raw+"\n"));
    context.source_commit=Text(cfg,"source_commit");context.source_sha256=Text(cfg,"source_sha256");
    context.executable_sha256=Text(cfg,"executable_sha256");context.input_sha256=Text(cfg,"input_sha256");
    context.final_moments_available=true;context.final_moments=moments;
    options.metadata_budget_bytes=Num(cfg,"metadata_budget_bytes");
    context.execution_metadata={{"scope","live workflow boundary"},{"step",state.completed_steps}};
    if(!rank)WriteSerialized(root/"state-program.json",raw);
  });
  const auto receipt=platform::WriteScalapackZnFinalState(session,state,program,root/"state",context,options);
  const auto seconds=MPI_Wtime()-began;
  rt::Phase(session.borrowed_communicator(),[&]{
    Write(root/("export-"+std::to_string(rank)+".json"),{{"seconds",seconds},{"step",state.completed_steps},
      {"manifest",receipt.manifest_path.string()},{"manifest_sha256",receipt.manifest_sha256},
      {"payload_bytes",receipt.payload_bytes},{"program_sha256",context.program_sha256}});
  });
  return seconds;
}
}
#endif
