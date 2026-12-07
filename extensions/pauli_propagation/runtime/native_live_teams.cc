#include "native_live_teams.h"
#include <numeric>
namespace sam::mpo_measurement::live {
namespace p=platform;
namespace n=p::native_runtime;
using S=std::size_t;
Teams::Teams(const p::ScalapackNativeGemm& parent,const p::NativeZnSwapState& source,
             const std::vector<Layout>& layouts,S frame,S workspace):
  layouts_(layouts),original_(source),world(parent),count(layouts.size()){
  const auto all=world.borrowed_communicator();
  S local_rank=0,blocks=0;
  bool borrow=false;
  n::Phase(all,[&]{
    for(const auto& site:source.tensors)blocks=n::Add(blocks,site.blocks.size());
    const S meta=local::CheckedAdd({8192,n::Mul(world.logical_size(),64),
        n::Mul(blocks,sizeof(p::NativeGemmMatrixView)+sizeof(p::NativeDistributedTensor*)+64),
        n::Mul(source.tensors.size(),sizeof(p::NativeZnTensor)+sizeof(S))});
    descriptors_.emplace(world.ledger()->ReserveResident(meta));
    const auto slots=ValidateLayouts(layouts,world.logical_size());
    id=slots[world.logical_rank()][0];local_rank=slots[world.logical_rank()][1];grid=layouts[id].grid;
    borrow=count==1&&grid==world.grid()&&layouts[id].rank_order==world.rank_order();
    for(S i=0;borrow&&i<layouts[id].members.size();++i)borrow=layouts[id].members[i]==i;
  });
  if(borrow){comm=all;return;}
  n::Mpi(MPI_Comm_split(all,n::Int(id),n::Int(local_rank),&owned_));comm=owned_;
  try{
    auto assembly=p::BuildScalapackNativeGemmForAssembly(comm,grid,layouts[id].rank_order,world.ledger(),
                                                         world.safety_reserve_bytes());
    child_.emplace(assembly.TakeBackend());
    std::vector<const p::NativeDistributedTensor*> input;
    n::Phase(all,[&]{
      input.reserve(blocks);
      for(const auto& t:source.tensors)for(const auto& b:t.blocks)input.push_back(&b);
    });
    auto copied=lanes::Replicate(*this,input,frame,workspace,distribution);
    n::Phase(all,[&]{
      copy_.emplace();auto& state=*copy_;
      state.metadata_lease=std::make_shared<local::MemoryReservation>(world.ledger()->ReserveResident(
        local::CheckedAdd({n::Mul(source.columns.size(),sizeof(S)),n::Mul(source.tensors.size(),sizeof(p::NativeZnTensor))})));
      state.columns=source.columns;state.center=source.center;state.completed_steps=source.completed_steps;
      state.log_retained_weight_product=source.log_retained_weight_product;state.tensors.reserve(source.tensors.size());
    });
    S offset=0;
    for(const auto& t:source.tensors){
      std::vector<p::NativeGemmMatrixView> views;
      n::Phase(comm,[&]{views.reserve(t.blocks.size());for(S i=0;i<t.blocks.size();++i)views.push_back(copied[offset++].matrix);});
      auto bound=p::BindScalapackZnTensor(local(),*t.layout,views);
      n::Phase(comm,[&]{copy_->tensors.push_back(std::move(bound));});
    }
  }catch(...){
    // A sibling can already be inside parent fan-out. The allocation is terminal.
    MPI_Abort(all,3);throw;
  }
}
Teams::~Teams(){
  copy_.reset();child_.reset();
  if(owned_!=MPI_COMM_NULL)MPI_Comm_free(&owned_);
}
}
