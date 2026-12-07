#ifndef SAM_MPO_MEASUREMENT_NATIVE_PREPARED_ROUTE_H_
#define SAM_MPO_MEASUREMENT_NATIVE_PREPARED_ROUTE_H_

#include "native_mpo.h"
#include "native_panel_geometry.h"
#include "native_local_route.h"
#include "native_parallel_work.h"
#include "mps/native/mpi_native_tensor_runtime.h"
#include <cmath>
#include <list>

namespace sam::mpo_measurement {
// Private to one collective Contract column. Check() has agreed the query,
// options and MPS layout; all route descriptors and loop indices below are
// pure functions of that metadata. This is not a general public MPI entry.
class PreparedRoutes {
  using S=std::size_t;
  using Shape=std::array<S,2>;
  using Session=platform::ScalapackNativeGemm;
  using Tensor=platform::NativeDistributedTensor;
  using Layout=platform::NativeTensorLayout;
  using Local=platform::ScalapackLocalMatrixLayout;
  using View=platform::NativeGemmMatrixView;
  using Value=platform::ScalapackComplex128;
  using Offset=std::uint64_t;
  struct Key {
    const Layout* source;
    const Layout* target;
    Shape source_shape,target_shape,source_origin,target_origin,rectangle;
    S source_tile,target_tile;
  };
  struct Plan {
    Layout source,target;
    Key key{};
    Local sl{},dl{};
    S charge=0,own=0;
    bool remote=false;
    std::vector<int> sends,receives,send_at,receive_at;
    // Ordinals use the compact native leading dimension. Rebind a padded
    // caller view when packing, without retaining any caller pointers.
    std::vector<Offset> gather,scatter;
    std::vector<Value> outgoing,incoming;
  };
 public:
  PreparedRoutes(const Session& session,const Options& options,Statistics& stats)
      :s_(session),comm_(session.borrowed_communicator()),stats_(stats),local_workspace_limit_(options.workspace_limit_bytes) {
    if(!options.enable_prepared_routes)return;
    capacity_=options.prepared_cache_limit_bytes;
    if(!capacity_)return;
    int admitted=0;
    platform::native_runtime::Phase(comm_,[&]{
      const auto available=s_.ledger()->available_headroom();
      const S need=local::CheckedAdd({capacity_,options.workspace_limit_bytes,s_.safety_reserve_bytes()});
      if(available.available_workspace_bytes>=need&&
          (!available.available_total_bytes||*available.available_total_bytes>=need)) {
        try { memory_.emplace(s_.ledger()->ReserveWorkspace(capacity_)); admitted=1; }
        catch(const local::ResourceLimit&) {}
      }
    },&stats_.routes);
    platform::native_runtime::Reduce(comm_,MPI_IN_PLACE,&admitted,1,MPI_INT,MPI_MIN,&stats_.routes);
    if(!admitted){memory_.reset();capacity_=0;return;}
  }

  bool TensorRoute(const Tensor& input,const Layout& target,Tensor& output) {
    namespace n=platform::native_runtime;
    if(s_.logical_size()==1&&local_route::WorkspaceBytes()<=local_workspace_limit_)return LocalTensor(input,target,output);
    if(!capacity_){++stats_.prepared_route_fallbacks;return false;}
    const n::Measure total(&stats_.routes.redistribution_seconds);
    if(platform::NativeTensorMatrixLayoutEquivalent(input.layout,target)) {
      // Input passed Check() or was allocated by the native backend. Aliases
      // retain the original lease; their PZGEMM consumer validates finiteness.
      n::Phase(comm_,[&]{output.matrix=input.matrix;output.layout=target;},&stats_.routes);
      ++stats_.routes.reused_buffers;++stats_.prepared_route_aliases;return true;
    }
    // Matrix shapes are already validated or derived from agreed input.
    const auto target_shape=platform::NativeTensorMatrixShape(target);
    Key key{&input.layout,&target,input.matrix.global_shape,target_shape,{0,0},{0,0},
        input.matrix.global_shape,input.layout.tile,target.tile};
    Plan* plan=Find(key);
    if(!plan)return false;
    // The prepared layout proof replaces the donor allocator's independent
    // layout agreement. Allocate its native resident view inside the same
    // coordinated pre-payload phase as validation and packing.
    Execute(*plan,input.matrix,output.matrix,false,[&]{
      const S count=plan->dl.storage_elements;
      auto lease=std::make_shared<local::MemoryReservation>(
          s_.ledger()->ReserveResident(n::Mul(count,sizeof(Value))));
      auto data=std::make_shared<std::vector<Value>>(count);
      output.layout=target;
      output.matrix={data->data(),count,plan->dl.leading_dimension,target_shape,{0,0},
          target_shape,target.tile,data,lease,s_.grid_identity()};
    });
    return true;
  }

  bool Panel(const View& source,const View& target,Shape source_origin,Shape target_origin,Shape shape) {
    if(!capacity_){++stats_.prepared_route_fallbacks;return false;}
    const platform::native_runtime::Measure total(&stats_.routes.redistribution_seconds);
    const Key key{nullptr,nullptr,source.global_shape,target.global_shape,source_origin,target_origin,
        shape,source.tile,target.tile};
    Plan* plan=Find(key);
    if(!plan)return false;
    Execute(*plan,source,target,true,[]{});
    return true;
  }
 private:
  bool LocalTensor(const Tensor& input,const Layout& target,Tensor& output){
    namespace n=platform::native_runtime;
    const n::Measure total(&stats_.routes.redistribution_seconds);
    if(platform::NativeTensorMatrixLayoutEquivalent(input.layout,target)){
      n::Phase(comm_,[&]{output=input;output.layout=target;},&stats_.routes);
      ++stats_.routes.reused_buffers;++stats_.prepared_route_aliases;return true;
    }
    const auto shape=platform::NativeTensorMatrixShape(target);
    const auto source_shape=platform::NativeTensorMatrixShape(input.layout);
    const auto sl=s_.LocalLayout(source_shape,input.layout.tile),dl=s_.LocalLayout(shape,target.tile);
    n::Phase(comm_,[&]{
      const auto lease=s_.ledger()->ReserveWorkspace(local_route::WorkspaceBytes());
      Validate(input.matrix,sl,source_shape,input.layout.tile);
      auto resident=std::make_shared<local::MemoryReservation>(
          s_.ledger()->ReserveResident(n::Mul(dl.storage_elements,sizeof(Value))));
      auto data=std::make_shared<std::vector<Value>>(dl.storage_elements);
      output.layout=target;
      output.matrix={data->data(),dl.storage_elements,dl.leading_dimension,shape,{0,0},shape,target.tile,
          data,resident,s_.grid_identity()};
      const n::Measure timing(&stats_.routes.redistribution_mapping_seconds);
      const n::Measure apply(&stats_.routes.redistribution_receive_apply_seconds);
      const auto done=local_route::Tensor(input.layout,target,input.matrix.data,input.matrix.leading_dimension,
                                         output.matrix.data,output.matrix.leading_dimension);
      n::Require(!done.nonfinite,"MPO local route source nonfinite");
      stats_.routes.redistribution_coordinate_decodes+=done.decodes;
    },&stats_.routes);
    stats_.routes.route_detail_available=true;
    ++stats_.routes.redistribution_passes;++stats_.routes.redistribution_frames;
    stats_.routes.local_repacked_values+=sl.local_elements;
    return true;
  }
  static bool Same(const Key& a,const Key& b) {
    return bool(a.source)==bool(b.source)&&a.source_shape==b.source_shape&&
        a.target_shape==b.target_shape&&a.source_origin==b.source_origin&&
        a.target_origin==b.target_origin&&a.rectangle==b.rectangle&&
        a.source_tile==b.source_tile&&a.target_tile==b.target_tile&&
        (!a.source||(platform::native_runtime::SameLayout(*a.source,*b.source)&&
                    platform::native_runtime::SameLayout(*a.target,*b.target)));
  }
  S Maximum(Shape matrix,Shape region,S tile) const {
    Shape owned{};
    for(S axis=0;axis<2;++axis)owned[axis]=std::min(region[axis],
        platform::NativeTensorMaximumLocalExtent(matrix[axis],tile,s_.grid()[axis]));
    return platform::native_runtime::Mul(owned[0],owned[1]);
  }
  S Charge(const Key& key) const {
    namespace n=platform::native_runtime;
    const S send=Maximum(key.source_shape,key.rectangle,key.source_tile);
    const S receive=Maximum(key.target_shape,key.source?key.target_shape:key.rectangle,key.target_tile);
    // Alltoallv counts and displacements in *bytes* (LP64). The donor
    // streams bounded frames if this single-transfer plan does not fit.
    if(std::max(send,receive)>S(INT_MAX)/sizeof(Value))return 0;
    // Includes simultaneous cold outgoing ordinal metadata, cursor array,
    // the mapper on the stack, both copied layout keys and list overhead.
    const S fixed=sizeof(Plan)+sizeof(platform::NativeTensorRouteGeometry)+4096+
        (key.source?4*sizeof(S)*key.source->extents.size():0);
    const S scratch=n::Mul(parallel_work::Count(send),n::Add(n::Mul(s_.logical_size(),sizeof(int)),sizeof(S)));
    const S bytes=n::Add(scratch,n::Add(n::Add(fixed,n::Mul(s_.logical_size(),5*sizeof(int))),
        n::Add(n::Mul(send,2*sizeof(Offset)+sizeof(Value)),n::Mul(receive,sizeof(Offset)+sizeof(Value)))));
    return bytes<=capacity_?bytes:0;
  }
  Plan* Find(const Key& key) {
    namespace n=platform::native_runtime;
    for(auto it=plans_.begin();it!=plans_.end();++it)if(Same(it->key,key)) {
      plans_.splice(plans_.begin(),plans_,it);
      ++stats_.prepared_route_hits;return &plans_.front();
    }
    const S charge=Charge(key);
    if(!charge){++stats_.prepared_route_fallbacks;return nullptr;}
    // A common geometry bound (never rank-local bytes) governs eviction.
    while(used_>capacity_-charge){used_-=plans_.back().charge;plans_.pop_back();}
    n::Phase(comm_,[&]{
      plans_.emplace_front();auto& p=plans_.front();p.key=key;p.charge=charge;
      if(key.source){p.source=*key.source;p.target=*key.target;p.key.source=&p.source;p.key.target=&p.target;}
    },&stats_.routes);
    used_+=charge;
    Prepare(plans_.front());
    ++stats_.prepared_route_builds;
    return &plans_.front();
  }

  // Walk local source coordinates exactly once per pass, preserving their
  // order within each peer. Geometry validates both permutations on entry.
  S EnumeratedCount(const Plan& p)const{
    const auto& k=p.key;const auto& g=s_.grid();
    const auto r=panel::OwnedInterval(k.source_origin[0],k.source_origin[0]+k.rectangle[0],k.source_tile,g[0],p.sl.process_row);
    const auto c=panel::OwnedInterval(k.source_origin[1],k.source_origin[1]+k.rectangle[1],k.source_tile,g[1],p.sl.process_column);
    return platform::native_runtime::Mul(r.end-r.begin,c.end-c.begin);
  }
  template<class F> S Enumerate(const Plan& p,S begin,S end,F visit) const {
    namespace n=platform::native_runtime;
    const auto& k=p.key;const auto& grid=s_.grid();
    std::optional<platform::NativeTensorRouteGeometry> mapper;
    if(k.source)mapper.emplace(*k.source,*k.target);
    const auto rows=panel::OwnedInterval(k.source_origin[0],n::Add(k.source_origin[0],k.rectangle[0]),
        k.source_tile,grid[0],p.sl.process_row);
    const auto cols=panel::OwnedInterval(k.source_origin[1],n::Add(k.source_origin[1],k.rectangle[1]),
        k.source_tile,grid[1],p.sl.process_column);
    const S nr=rows.end-rows.begin;
    if(begin==end)return 0;
    const S first_col=cols.begin+begin/nr,last_col=cols.begin+(end-1)/nr;
    for(S j=first_col;j<=last_col;++j) {
      const S col=panel::Global(j,k.source_tile,grid[1],p.sl.process_column);
      const S first_row=rows.begin+(j==first_col?begin%nr:0),last_row=j==last_col?rows.begin+1+(end-1)%nr:rows.end;
      for(S i=first_row;i<last_row;++i) {
        const S row=panel::Global(i,k.source_tile,grid[0],p.sl.process_row);
        const Shape dest=mapper?mapper->Map(row,col):Shape{row-k.source_origin[0]+k.target_origin[0],
            col-k.source_origin[1]+k.target_origin[1]};
        const S tile=k.target_tile,pr=dest[0]/tile%grid[0],pc=dest[1]/tile%grid[1];
        const S owner=s_.rank_order()[pr*grid[1]+pc];
        const S ld=std::max<S>(1,panel::OwnedPrefix(k.target_shape[0],tile,grid[0],pr));
        const S local_row=dest[0]/tile/grid[0]*tile+dest[0]%tile;
        const S local_col=dest[1]/tile/grid[1]*tile+dest[1]%tile;
        visit(owner,i+j*p.sl.leading_dimension,n::Add(local_row,n::Mul(local_col,ld)));
      }
    }
    return mapper?mapper->decodes():end-begin;
  }
  static S Prefix(const std::vector<int>& count,std::vector<int>& offset) {
    namespace n=platform::native_runtime;
    S total=0;
    for(S i=0;i<count.size();++i){
      n::Require(count[i]>=0,"MPO prepared peer count negative");
      offset[i]=n::Int(total);total=n::Add(total,S(count[i]));
    }
    n::Int(n::Mul(total,sizeof(Value)));return total;
  }
  void Prepare(Plan& p) {
    namespace n=platform::native_runtime;
    auto& stats=stats_.routes;const S peers=s_.logical_size();const auto& k=p.key;
    std::vector<Offset> addresses;
    n::Phase(comm_,[&]{
      const n::Measure timing(&stats.redistribution_mapping_seconds);
      p.sl=s_.LocalLayout(k.source_shape,k.source_tile);p.dl=s_.LocalLayout(k.target_shape,k.target_tile);
      for(S a=0;a<2;++a){
        n::Require(k.rectangle[a]&&k.source_origin[a]<=k.source_shape[a]&&
            k.rectangle[a]<=k.source_shape[a]-k.source_origin[a],"MPO prepared source bounds");
        if(!k.source)n::Require(k.target_origin[a]<=k.target_shape[a]&&
            k.rectangle[a]<=k.target_shape[a]-k.target_origin[a],"MPO prepared destination bounds");
      }
      p.sends.resize(peers);p.receives.resize(peers);p.send_at.resize(peers);p.receive_at.resize(peers);
      const S entries=EnumeratedCount(p),chunks=parallel_work::Count(entries);
      std::vector<int> cursors(n::Mul(chunks,peers));
      std::vector<S> decodes(chunks);
      parallel_work::Chunks(chunks,[&](S chunk){
        const auto span=parallel_work::Span(entries,chunk);
        decodes[chunk]=Enumerate(p,span.first,span.second,[&](S peer,S,S){++cursors[chunk*peers+peer];});
      });
      for(S peer=0;peer<peers;++peer)for(S chunk=0;chunk<chunks;++chunk)p.sends[peer]+=cursors[chunk*peers+peer];
      const S count=Prefix(p.sends,p.send_at);
      p.gather.resize(count);p.outgoing.resize(count);addresses.resize(count);
      for(S peer=0;peer<peers;++peer){
        int next=p.send_at[peer];
        for(S chunk=0;chunk<chunks;++chunk){auto& value=cursors[chunk*peers+peer];const int size=value;value=next;next+=size;}
      }
      parallel_work::Chunks(chunks,[&](S chunk){
        const auto span=parallel_work::Span(entries,chunk);
        decodes[chunk]+=Enumerate(p,span.first,span.second,[&](S peer,S source,S target){
          const int entry=cursors[chunk*peers+peer]++;p.gather[entry]=source;addresses[entry]=target;
        });
      });
      for(S value:decodes)stats.redistribution_coordinate_decodes+=value;
    },&stats);
    {
      const n::Measure timing(&stats.redistribution_communication_seconds);
      const n::Measure counts(&stats.redistribution_counts_exchange_seconds);
      n::Mpi(MPI_Alltoall(p.sends.data(),1,MPI_INT,p.receives.data(),1,MPI_INT,comm_));
      ++stats.redistribution_counts_exchange_calls;
    }
    int remote=0;
    n::Phase(comm_,[&]{
      const S received=Prefix(p.receives,p.receive_at);
      const S expected=k.source?p.dl.local_elements:RectangleCount(k,p.dl);
      n::Require(received==expected,"MPO prepared destination count mismatch");
      p.scatter.resize(received);p.incoming.resize(received);p.own=p.sends[s_.logical_rank()];
      remote=p.own!=p.gather.size();
    },&stats);
    n::Reduce(comm_,MPI_IN_PLACE,&remote,1,MPI_INT,MPI_MAX,&stats);p.remote=remote!=0;
    if(p.remote){
      const n::Measure timing(&stats.redistribution_communication_seconds);
      const n::Measure metadata(&stats_.prepared_index_exchange_seconds);
      Offset dummy{};
      n::Mpi(MPI_Alltoallv(addresses.empty()?&dummy:addresses.data(),p.sends.data(),p.send_at.data(),MPI_UINT64_T,
          p.scatter.empty()?&dummy:p.scatter.data(),p.receives.data(),p.receive_at.data(),MPI_UINT64_T,comm_));
      ++stats_.prepared_index_exchange_calls;
      stats_.prepared_index_exchange_bytes+=(p.gather.size()-p.own)*sizeof(Offset);
    } else std::copy(addresses.begin(),addresses.end(),p.scatter.begin());
    n::Phase(comm_,[&]{
      for(auto offset:p.scatter)n::Require(offset<p.dl.storage_elements&&
          offset%p.dl.leading_dimension<p.dl.local_rows,"MPO prepared destination offset invalid");
      for(auto* list:{&p.sends,&p.send_at,&p.receives,&p.receive_at})
        for(auto& x:*list)x=n::Int(n::Mul(S(x),sizeof(Value)));
    },&stats);
  }
  S RectangleCount(const Key& k,const Local& local) const {
    namespace n=platform::native_runtime;
    const auto r=panel::OwnedInterval(k.target_origin[0],n::Add(k.target_origin[0],k.rectangle[0]),
        k.target_tile,s_.grid()[0],local.process_row);
    const auto c=panel::OwnedInterval(k.target_origin[1],n::Add(k.target_origin[1],k.rectangle[1]),
        k.target_tile,s_.grid()[1],local.process_column);
    return n::Mul(r.end-r.begin,c.end-c.begin);
  }
  void Validate(const View& v,const Local& l,Shape shape,S tile) const {
    namespace n=platform::native_runtime;
    n::Require(v.shape==shape&&v.global_shape==shape&&v.tile==tile&&v.origin==Shape{0,0}&&
        v.grid_identity==s_.grid_identity()&&v.lease&&v.lease->BelongsTo(s_.ledger())&&v.lifetime,
        "MPO prepared view binding");
    n::Int(v.leading_dimension);
    n::Require(v.leading_dimension>=l.leading_dimension&&v.storage_elements>=n::Mul(v.leading_dimension,l.local_columns)&&
        (!v.storage_elements||v.data)&&reinterpret_cast<std::uintptr_t>(v.data)%alignof(Value)==0&&
        n::Mul(v.storage_elements,sizeof(Value))<=v.lease->bytes(),"MPO prepared storage bounds");
  }
  static S Rebind(S ordinal,S natural,S actual) {
    return natural==actual?ordinal:ordinal/natural*actual+ordinal%natural;
  }
  template<class Bind>
  void Execute(Plan& p,const View& source,const View& target,bool accumulate,Bind bind) {
    namespace n=platform::native_runtime;
    auto& stats=stats_.routes;
    std::optional<local::MemoryReservation> safety;
    n::Phase(comm_,[&]{
      const n::Measure timing(&stats.redistribution_packing_seconds);
      safety.emplace(s_.ledger()->ReserveWorkspace(s_.safety_reserve_bytes()));
      {const n::Measure setup(&stats.redistribution_setup_seconds);bind();}
      Validate(source,p.sl,p.key.source_shape,p.key.source_tile);
      Validate(target,p.dl,p.key.target_shape,p.key.target_tile);
      const auto a=reinterpret_cast<std::uintptr_t>(source.data),b=reinterpret_cast<std::uintptr_t>(target.data);
      const S a_bytes=n::Mul(source.storage_elements,sizeof(Value)),b_bytes=n::Mul(target.storage_elements,sizeof(Value));
      n::Require(source.lifetime!=target.lifetime&&(!a_bytes||!b_bytes||(a<=b?b-a>=a_bytes:a-b>=b_bytes)),
          "MPO prepared source/destination overlap");
      const n::Measure pack(&stats.redistribution_send_pack_seconds);
      int invalid=0;
#pragma omp parallel for schedule(static) if(p.gather.size()>=65536) reduction(|:invalid)
      for(S i=0;i<p.gather.size();++i){
        const auto z=source.data[Rebind(p.gather[i],p.sl.leading_dimension,source.leading_dimension)];
        invalid|=!(std::isfinite(z.real)&&std::isfinite(z.imag));
        p.outgoing[i]=z;
      }
      n::Require(!invalid,"MPO prepared source nonfinite");
    },&stats);
    if(p.remote) {
      const n::Measure timing(&stats.redistribution_communication_seconds);
      const n::Measure payload(&stats.redistribution_payload_exchange_seconds);
      Value dummy{};
      n::Mpi(MPI_Alltoallv(p.outgoing.empty()?&dummy:p.outgoing.data(),p.sends.data(),p.send_at.data(),MPI_BYTE,
          p.incoming.empty()?&dummy:p.incoming.data(),p.receives.data(),p.receive_at.data(),MPI_BYTE,comm_));
      ++stats.redistribution_payload_exchange_calls;
    }
    n::Phase(comm_,[&]{
      const n::Measure timing(&stats.redistribution_mapping_seconds);
      const n::Measure apply(&stats.redistribution_receive_apply_seconds);
      const auto& payload=p.remote?p.incoming:p.outgoing;
      int invalid=0;
      // The full permutation and rectangular translation each assign every
      // destination once. Accumulation is race-free within one admitted plan.
#pragma omp parallel for schedule(static) if(p.scatter.size()>=65536) reduction(|:invalid)
      for(S i=0;i<p.scatter.size();++i) {
        auto z=payload[i];
        auto& out=target.data[Rebind(p.scatter[i],p.dl.leading_dimension,target.leading_dimension)];
        if(accumulate){z.real+=out.real;z.imag+=out.imag;}
        invalid|=!(std::isfinite(z.real)&&std::isfinite(z.imag));out=z;
      }
      n::Require(!invalid,"MPO prepared destination nonfinite");
    },&stats);
    stats.route_detail_available=true;stats.owner_exchange_detail_available=true;
    ++stats.redistribution_passes;++stats.redistribution_frames;
    const S sent=p.gather.size()-p.own,received=p.scatter.size()-p.own;
    stats.remote_sent_values+=sent;stats.remote_received_values+=received;
    stats.redistribution_wire_sent_bytes+=sent*sizeof(Value);
    stats.redistribution_wire_received_bytes+=received*sizeof(Value);
    stats.local_repacked_values+=p.own;
  }
  const Session& s_;
  MPI_Comm comm_;
  Statistics& stats_;
  S local_workspace_limit_;
  S capacity_=0,used_=0;
  std::optional<local::MemoryReservation> memory_;
  std::list<Plan> plans_;
};
} // namespace sam::mpo_measurement
#endif
