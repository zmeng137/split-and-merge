#ifndef SAM_MPO_MEASUREMENT_NATIVE_SUFFIX_TRANSFER_H_
#define SAM_MPO_MEASUREMENT_NATIVE_SUFFIX_TRANSFER_H_
#include "native_live_teams.h"
#include "native_mpo.h"
#include "native_worker_io.h"
#include "native_operator_source.h"

namespace sam::mpo_measurement::live {
// Pair-local communicator and bounded framed route. No world collective and
// no numerical payload in files. Both teams remain MPI_THREAD_FUNNELED.
class SuffixTransfer {
  using S=std::size_t;using T=platform::NativeDistributedTensor;
  using N=platform::ScalapackComplex128;
  Teams& teams_;S source_,target_,cut_,order_,bond_,frame_=0;
  bool admitted_=false,confirmed_=false,completed_=false;
  std::array<S,2> tiles_{};
  std::optional<local::MemoryReservation> metadata_;
  MPI_Comm pair_=MPI_COMM_NULL;
  const symmetry::ZnChargeSpace& space_;
  S workspace_limit_;
 public:
  platform::NativeTensorStatistics statistics{};
  double setup_seconds=0,exchange_seconds=0;
  S received_sites=0;
  bool donor()const{return teams_.id==source_;}
  bool completed()const{return completed_;}
  SuffixTransfer(Teams& teams,S source,S target,S cut,const MpsSiteMap& map,
      const MpoQuery& query,const Options& options,const std::string& identity):
      teams_(teams),source_(source),target_(target),cut_(cut),
      order_(teams.state().tensors.front().layout->order()),
      bond_(ColumnSpins{query,map.sites.at(cut-1).first_spin}[map.sites.at(cut-1).width()*order_-1].right_dim),
      space_(teams.state().tensors.at(cut-1).layout->right()),workspace_limit_(options.workspace_limit_bytes){
    namespace n=platform::native_runtime;const auto& s=teams.local();
    const double started=MPI_Wtime();
    n::Phase(s.borrowed_communicator(),[&]{
      n::Require(source!=target&&source<teams.count&&target<teams.count&&
        (teams.id==source||teams.id==target)&&cut&&cut<teams.state().tensors.size(),"invalid suffix pair/cut");
    });
    MPI_Comm inter=MPI_COMM_NULL;
    const auto& peer=teams.layout(donor()?target:source);
    n::Mpi(MPI_Intercomm_create(s.borrowed_communicator(),0,teams.world.borrowed_communicator(),
                              n::Int(peer.members.front()),27143,&inter));
    try{n::Mpi(MPI_Intercomm_merge(inter,donor()?0:1,&pair_));n::Mpi(MPI_Comm_free(&inter));}
    catch(...){if(inter!=MPI_COMM_NULL)MPI_Comm_free(&inter);throw;}
    worker_io::AgreeDigest(pair_,artifact::HashBytes(identity));
    n::U shape=0;for(S value:space_.multiplicities())n::Word(shape,value);
    n::Word(shape,cut_);n::Word(shape,bond_);n::Agree(pair_,shape);
    n::Phase(pair_,[&]{
      const S count=n::Add(teams.layout(source).members.size(),teams.layout(target).members.size());
      const S bytes=n::Add(65536,n::Add(n::Mul(order_*order_,1024),n::Mul(count,64)));
      try{metadata_.emplace(s.ledger()->ReserveResident(bytes));admitted_=true;}
      catch(const local::ResourceLimit&){admitted_=false;}
      const auto room=s.ledger()->available_headroom();
      S environment_bytes=0;
      for(S a=0;a<order_;++a)for(S b=0;b<order_;++b)if(space_.multiplicity(a)&&space_.multiplicity(b))
        environment_bytes=n::Add(environment_bytes,n::Mul(sizeof(N),s.LocalLayout(
            {n::Mul(space_.multiplicity(a),bond_),space_.multiplicity(b)},options.tile).storage_elements));
      const S total=room.available_total_bytes.value_or(SIZE_MAX);
      admitted_=admitted_&&environment_bytes<=room.available_resident_bytes&&environment_bytes<=total;
      const S available=std::min({options.workspace_limit_bytes,room.available_workspace_bytes,
                                total-std::min(total,environment_bytes)});
      frame_=options.frame_elements;
      while(frame_&&platform::NativeTensorRouteWorkspaceBytes(frame_,count)>available)frame_/=2;
      admitted_=admitted_&&frame_;
    });
    std::array<std::uint64_t,2> tile{};tile[donor()?0:1]=options.tile;
    n::Reduce(pair_,MPI_IN_PLACE,tile.data(),2,MPI_UINT64_T,MPI_MAX);tiles_={S(tile[0]),S(tile[1])};
    std::uint64_t frame=frame_;n::Reduce(pair_,MPI_IN_PLACE,&frame,1,MPI_UINT64_T,MPI_MIN);frame_=S(frame);
    setup_seconds=MPI_Wtime()-started;
  }
  ~SuffixTransfer(){if(pair_!=MPI_COMM_NULL)MPI_Comm_free(&pair_);}
  SuffixTransfer(const SuffixTransfer&)=delete;
  bool Confirm(bool authenticated){
    namespace n=platform::native_runtime;int ready=authenticated&&admitted_;
    n::Reduce(pair_,MPI_IN_PLACE,&ready,1,MPI_INT,MPI_MIN);confirmed_=bool(ready);
    if(!confirmed_)n::Mpi(MPI_Comm_free(&pair_));
    return confirmed_;
  }
  std::vector<T> Exchange(const std::vector<T>* input){
    namespace p=platform;namespace n=p::native_runtime;
    const double started=MPI_Wtime();const auto& s=teams_.local();
    std::vector<T> output;std::vector<S> global{0},local{0};
    std::vector<p::ScalapackLocalMatrixLayout> layouts;
    const S size=n::Mul(order_,order_);
    n::Phase(pair_,[&]{
      n::Require(confirmed_&&!completed_&&bool(input)==donor(),"unconfirmed or duplicate suffix transfer");
      if(donor())n::Require(input->size()==size,"suffix source charge coverage");
      global.reserve(size+1);local.reserve(size+1);layouts.resize(size);
      if(!donor())output.resize(size);
      for(S a=0;a<order_;++a)for(S b=0;b<order_;++b){
        const S rows=n::Mul(space_.multiplicity(a),bond_),cols=space_.multiplicity(b);
        const S i=a*order_+b;global.push_back(n::Add(global.back(),n::Mul(rows,cols)));
        S count=0;
        if(rows&&cols&&donor()){
          const auto& m=input->at(i).matrix;
          n::Require(m.shape==std::array<S,2>{rows,cols}&&m.tile==tiles_[0],"suffix source matrix differs");
          layouts[i]=s.LocalLayout(m.shape,m.tile);
          count=n::Mul(layouts[i].local_rows,layouts[i].local_columns);
        }
        local.push_back(n::Add(local.back(),count));
      }
    });
    if(!donor())for(S a=0;a<order_;++a)for(S b=0;b<order_;++b)
      if(space_.multiplicity(a)&&space_.multiplicity(b)){
        const p::NativeTensorLayout layout{{space_.multiplicity(a),bond_,space_.multiplicity(b)},{0,1},{2},tiles_[1]};
        output[a*order_+b]=p::AllocateScalapackNativeTensor(s,layout,s.borrowed_communicator());
      }
    // Recheck after the real environment is resident. Future lattice sizes
    // must not reuse a frame admitted before allocation and optional caches.
    n::Phase(pair_,[&]{
      const auto room=s.ledger()->available_headroom();
      const S available=std::min({workspace_limit_,room.available_workspace_bytes,room.available_total_bytes.value_or(SIZE_MAX)});
      const S peers=n::Add(teams_.layout(source_).members.size(),teams_.layout(target_).members.size());
      while(frame_&&p::NativeTensorRouteWorkspaceBytes(frame_,peers)>available)frame_/=2;
    });
    std::uint64_t frame=frame_;n::Reduce(pair_,MPI_IN_PLACE,&frame,1,MPI_UINT64_T,MPI_MIN);frame_=S(frame);
    n::Phase(pair_,[&]{n::Require(frame_>0,"suffix route workspace exhausted after admission");});
    const auto& target=teams_.layout(target_);const S offset=teams_.layout(source_).members.size();
    n::Route(pair_,s.ledger(),local.back(),frame_,[&](S at){
      const S i=lanes::Find(local,at),index=at-local[i];const auto& loc=layouts[i];const auto& matrix=input->at(i).matrix;
      const S lr=index%loc.local_rows,lc=index/loc.local_rows;
      const S row=panel::Global(lr,tiles_[0],s.grid()[0],loc.process_row);
      const S col=panel::Global(lc,tiles_[0],s.grid()[1],loc.process_column);
      return n::Entry{n::Add(global[i],n::Add(row,n::Mul(matrix.shape[0],col))),matrix.data[lr+lc*matrix.leading_dimension]};
    },[&](S encoded){
      const S i=lanes::Find(global,encoded),v=encoded-global[i];
      const S rows=n::Mul(space_.multiplicity(i/order_),bond_),row=v%rows,col=v/rows;
      const S slot=(row/tiles_[1]%target.grid[0])*target.grid[1]+col/tiles_[1]%target.grid[1];
      return std::pair<S,S>{offset+target.rank_order[slot],encoded};
    },[&](S encoded,N value){
      n::Require(!donor(),"suffix payload reached donor");
      const S i=lanes::Find(global,encoded),v=encoded-global[i];auto& matrix=output.at(i).matrix;
      const S row=v%matrix.shape[0],col=v/matrix.shape[0];
      n::Require(target.Owner(row,col,tiles_[1])==teams_.world.logical_rank(),"suffix destination owner differs");
      const S at=lanes::LocalOffset(row,col,tiles_[1],s.grid(),matrix.leading_dimension);
      n::Require(at<matrix.storage_elements&&std::isfinite(value.real)&&std::isfinite(value.imag),"invalid suffix payload");
      matrix.data[at]=value;
    },&statistics,true,teams_.layout(source_).members.size());
    completed_=true;received_sites=donor()?0:cut_;exchange_seconds+=MPI_Wtime()-started;
    n::Mpi(MPI_Comm_free(&pair_)); // independent suffixes must not join on teardown
    return output;
  }
};
}
#endif
