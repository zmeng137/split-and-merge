#include "distributed/native_resident_flow.h"
#include "distributed/distributed_layer_session.h"
#include "local/local_errors.h"
#include <optional>
namespace sam::distributed {
void NativeResidentFlowExecutor::BeginLayerNumerical(DistributedLayerSession* session) noexcept {
  if (session) session->NoteNumericalPayloadStarted();
}
void NativeResidentFlowExecutor::FailLayer(DistributedLayerSession* session) noexcept {
  if (session) session->MarkFailed();
}
void NativeResidentFlowExecutor::CommitLayerCandidate(DistributedBlockMps* state,
    const DistributedLayerPlan& plan, DistributedLayerSession* session,
    DistributedNativeStateTransaction&& candidate,
    std::vector<std::uint64_t> receipts, CollectiveTransport& transport,
    std::uint64_t event) {
  std::optional<DistributedLayerSession::PreparedNativeCompletion> prepared;
  auto local=NoDistributedFailure();
  try {
    if(!state || !session) throw sam::local::LocalInputError("native completion source absent");
    prepared.emplace(session->PrepareNativeCompletion(plan,*state,std::move(receipts),candidate));
  } catch(...) {
    local=BuildDistributedFailure(DistributedFailureCode::kProtocolMismatch,
        transport.logical_rank(),event,4);
  }
  const auto agreed=transport.Agree(BuildCollectiveOperationKey({transport.process_group_fingerprint(),
      UINT64_C(0x4e4154495645434d),event,4,candidate.source_generation()}),local);
  if(!local.ok() || !agreed.ok())
    throw sam::local::LocalInputError("native layer completion preparation rejected");
  CommitDistributedNativeStateTransaction(state,std::move(candidate),transport,event);
  session->CompleteNative(std::move(*prepared));
}
}
