#include "platforms/lingsheng/additional_gemm_qualification.h"
#include "core/local_errors.h"
#include <algorithm>
#include <limits>

namespace sam::lingsheng {
namespace {
using namespace distributed;
constexpr std::uint64_t kEvent=UINT64_C(0x41444447454d4d31);
void Word(std::uint64_t value,std::uint64_t* hash) noexcept {
  for(unsigned i=0;i<64;i+=8) { *hash^=(value>>i)&255; *hash*=UINT64_C(1099511628211); }
}
void Text(const std::string& value,std::uint64_t* hash) noexcept {
  Word(value.size(),hash);
  for(unsigned char c:value) { *hash^=c; *hash*=UINT64_C(1099511628211); }
}
std::uint64_t Binding(const DistributedGemmBackend& backend,const ProcessGroupPlacement& placement,
    const CollectiveTransport& transport,std::array<std::size_t,2> grid,
    std::array<std::size_t,2> tile,std::size_t threads,std::uint64_t scope) noexcept {
  std::uint64_t h=UINT64_C(14695981039346656037);
  const auto& c=backend.capabilities();
  for(const auto* text:{&c.backend_id,&c.provider_version,&c.build_manifest,&c.validation_manifest}) Text(*text,&h);
  Word(static_cast<std::uint64_t>(c.readiness),&h);
  Word(static_cast<std::uint64_t>(c.integer_abi),&h);
  Word(c.complex128_bytes,&h); Word(c.complex128_alignment,&h);
  Word(c.supports_block_cyclic_layout,&h); Word(c.supports_exact_workspace_estimate,&h);
  Word(c.collective_failure_safe,&h);
  Word(placement.fingerprint(),&h); Word(transport.process_group_fingerprint(),&h);
  Word(transport.logical_size(),&h);
  for(const auto& rank:placement.ranks()) Word(rank.world_rank(),&h);
  for(auto n:grid) Word(n,&h);
  for(auto n:tile) Word(n,&h);
  Word(threads,&h); Word(scope,&h);
  return h ? h : 1;
}
template<class F> void Agree(CollectiveTransport& transport,std::uint64_t scope,std::size_t phase,F body) {
  auto status=NoDistributedFailure();
  std::exception_ptr caught;
  try { body(); }
  catch(const local::ResourceLimit&) { caught=std::current_exception(); status=BuildDistributedFailure(DistributedFailureCode::kResource,transport.logical_rank(),kEvent,phase); }
  catch(const std::bad_alloc&) { caught=std::current_exception(); status=BuildDistributedFailure(DistributedFailureCode::kResource,transport.logical_rank(),kEvent,phase); }
  catch(const local::LocalInputError&) { caught=std::current_exception(); status=BuildDistributedFailure(DistributedFailureCode::kShape,transport.logical_rank(),kEvent,phase); }
  catch(const local::NumericalFailure&) { caught=std::current_exception(); status=BuildDistributedFailure(DistributedFailureCode::kNonFinite,transport.logical_rank(),kEvent,phase); }
  catch(...) { caught=std::current_exception(); status=BuildDistributedFailure(DistributedFailureCode::kBackend,transport.logical_rank(),kEvent,phase); }
  const auto shared=transport.Agree(BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(),scope?scope:1,kEvent,phase,1}),status);
  if(shared.ok()) return;
  std::string message="additional GEMM runtime binding failed at phase "+std::to_string(phase);
  if(caught) {
    try { std::rethrow_exception(caught); }
    catch(const std::exception& error) { message+=": "; message+=error.what(); }
    catch(...) { message+=": unknown local exception"; }
  }
  if(shared.code()==DistributedFailureCode::kResource) throw local::ResourceLimit(message);
  if(shared.code()==DistributedFailureCode::kShape) throw local::LocalInputError(message);
  if(shared.code()==DistributedFailureCode::kNonFinite) throw local::NumericalFailure(message);
  throw local::InternalFault(message);
}
} // namespace
bool AdditionalGemmRuntimeBinding::Matches(const DistributedGemmBackend& backend,
    const ProcessGroupPlacement& placement,const CollectiveTransport& transport,
    std::array<std::size_t,2> grid,std::array<std::size_t,2> tile,
    std::size_t threads,std::uint64_t scope) const noexcept {
  return backend_==&backend && transport_==&transport && binding_==Binding(backend,placement,transport,grid,tile,threads,scope);
}
std::optional<AdditionalGemmRuntimeBinding> BindAdditionalGemmRuntimeGrid(
    const DistributedGemmBackend& backend,const ProcessGroupPlacement& placement,
    CollectiveTransport& transport,std::array<std::size_t,2> grid,
    std::array<std::size_t,2> tile,std::size_t threads,std::uint64_t scope,
    const std::shared_ptr<local::MemoryLedger>& ledger,std::size_t ceiling) {
  std::uint64_t binding=0;
  Agree(transport,scope,0,[&] {
    const auto& c=backend.capabilities();
    if(!scope || !threads || !ledger || !ceiling || !grid[0] || !grid[1] ||
       transport.logical_size()%grid[0] || grid[1]!=transport.logical_size()/grid[0] ||
       !tile[0] || !tile[1] || placement.ranks().size()!=transport.logical_size() ||
       transport.logical_rank()>=transport.logical_size() ||
       placement.fingerprint()!=transport.process_group_fingerprint() ||
       c.readiness!=DistributedGemmReadiness::kPlatformVerified || c.provider_version.empty() ||
       c.build_manifest.empty() || c.validation_manifest.empty() || c.backend_id.empty() ||
       c.complex128_bytes!=sizeof(sam::Complex) || c.complex128_alignment!=alignof(sam::Complex) ||
       !c.supports_block_cyclic_layout || !c.supports_exact_workspace_estimate || !c.collective_failure_safe ||
       (c.integer_abi!=DistributedGemmIntegerAbi::kLp64 && c.integer_abi!=DistributedGemmIntegerAbi::kIlp64))
      throw local::LocalInputError("additional GEMM requires verified current-group binding");
    binding=Binding(backend,placement,transport,grid,tile,threads,scope);
  });
  // Only small binding metadata is admitted here; actual matrices are admitted
  // by the original GEMM plan/execution path with their true shapes.
  std::optional<local::MemoryReservation> metadata;
  FixedMetadataWords words;
  try {
    Agree(transport,scope,1,[&] {
      const auto bytes=local::CheckedMultiply({sizeof(std::uint64_t),std::size_t{2},
          local::CheckedAdd({transport.logical_size(),std::size_t{1}})});
      if(local::CheckedAdd({ledger->resident_bytes(),ledger->workspace_bytes(),bytes})>ceiling)
        throw local::ResourceLimit("additional GEMM runtime binding exceeds live headroom");
      metadata.emplace(ledger->ReserveWorkspace(bytes));
      words={binding,ceiling};
    });
  } catch(const local::ResourceLimit&) { return std::nullopt; }
  const auto bindings=transport.ExchangeFixedWords(BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(),scope,kEvent,2,1}),words,2);
  Agree(transport,scope,3,[&] {
    if(bindings.size()!=local::CheckedMultiply({transport.logical_size(),std::size_t{2}}))
      throw local::LocalInputError("additional GEMM bindings have invalid width");
    for(std::size_t rank=0;rank<transport.logical_size();++rank)
      if(bindings[2*rank]!=binding || !bindings[2*rank+1])
        throw local::LocalInputError("additional GEMM bindings differ across ranks");
  });
  return AdditionalGemmRuntimeBinding(binding,&backend,&transport);
}
} // namespace sam::lingsheng
