#include "symmetry/distributed/scalapack_zn_state_io.h"
#include "symmetry/distributed/scalapack_zn_swap_runtime.h"
#include "symmetry/zn_column_product.h"
#include "runtime/mpi_uint64_sequence_agreement.h"
#include "core/sha256_stream.h"
#include "core/local_errors.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <iomanip>
#include <limits>
#include <locale>
#include <mutex>
#include <optional>
#include <sstream>
#include <string_view>
#include <system_error>
#if defined(__linux__)
#include "io/native_checkpoint_payload.h"
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sched.h>
#include <unistd.h>
#elif defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#endif

namespace sam::platform {
namespace {
using S=std::size_t;
using U=std::uint64_t;
using Json=torus::Json;
namespace fs=std::filesystem;
void Require(bool ok,const char* why){if(!ok)throw local::LocalInputError(why);}
void Mpi(int code){if(code!=MPI_SUCCESS)throw local::InternalFault("Zn state export MPI failure");}
template<class F>void Phase(MPI_Comm comm,F action){
  std::exception_ptr error;try{action();}catch(...){error=std::current_exception();}
  int own=error?1:0,any=0;Mpi(MPI_Allreduce(&own,&any,1,MPI_INT,MPI_MAX,comm));
  if(any){if(error)std::rethrow_exception(error);throw local::InternalFault("Zn state export failed on another member");}
}
void Agree(MPI_Comm comm,const std::string& value){
  // Agree the length using a fixed-size collective before the chunked byte
  // sequence. Otherwise different strings can issue different MPI counts or
  // collective counts, instead of rejecting the mismatch on every member.
  bool same=false;Mpi(detail::AllreduceUint64SequenceAgreement(comm,1,
      [&](S){return U(value.size());},&same));
  Require(same,"Zn state export metadata or destination length differs across members");
  Mpi(detail::AllreduceUint64SequenceAgreement(comm,value.size(),
      [&](S i){return U(static_cast<unsigned char>(value[i]));},&same));
  Require(same,"Zn state export metadata or destination differ across members");
}
std::string HashText(const std::string& text){
  return sam::Sha256Hex(sam::ComputeSha256(reinterpret_cast<const std::uint8_t*>(text.data()),text.size()));
}
std::string HashFile(const fs::path& path){return sam::Sha256Hex(sam::ComputeFileSha256(path));}
void SyncFile(const fs::path& path){
#if defined(__linux__)
  const int fd=::open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
  if(fd<0)throw std::system_error(errno,std::generic_category(),"Zn state file open for fsync");
  const int status=::fsync(fd),saved=errno;::close(fd);
  if(status)throw std::system_error(saved,std::generic_category(),"Zn state file fsync");
#elif defined(_WIN32)
  const int fd=::_wopen(path.c_str(),_O_RDWR|_O_BINARY);
  if(fd<0)throw std::system_error(errno,std::generic_category(),"Zn state file open for commit");
  const int status=::_commit(fd),saved=errno;::_close(fd);
  if(status)throw std::system_error(saved,std::generic_category(),"Zn state file commit");
#else
  (void)path;
#endif
}
void SyncDirectory(const fs::path& path){
#if defined(__linux__)
  const int fd=::open(path.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);
  if(fd<0)throw std::system_error(errno,std::generic_category(),"Zn state directory open");
  const int status=::fsync(fd),saved=errno;::close(fd);
  if(status)throw std::system_error(saved,std::generic_category(),"Zn state directory fsync");
#else
  (void)path;
#endif
}
void WriteText(const fs::path& path,const std::string& text){
  Require(!fs::exists(path),"Zn state export refuses to replace a file");
  std::ofstream out(path,std::ios::binary|std::ios::out);
  out.exceptions(std::ios::failbit|std::ios::badbit);
  out.write(text.data(),static_cast<std::streamsize>(text.size()));out.close();SyncFile(path);
}
std::string RankName(S rank){std::ostringstream s;s<<"rank-"<<std::setw(6)<<std::setfill('0')<<rank;return s.str();}
std::vector<S> Dimensions(const symmetry::ZnChargeSpace& space){
  std::vector<S> out(space.order());for(S q=0;q<out.size();++q)out[q]=space.multiplicity(q);return out;
}
std::string LongDouble(long double x){std::ostringstream s;s.imbue(std::locale::classic());s<<std::setprecision(std::numeric_limits<long double>::max_digits10)<<x;return s.str();}
S JsonEnvelope(const Json& value,S depth=0){
  Require(depth<64,"Zn export execution metadata nesting too deep");
  S bytes=256;
  if(value.is_string())return local::CheckedAdd({bytes,local::CheckedMultiply({value.get_ref<const std::string&>().size(),8})});
  if(value.is_object())for(auto it=value.begin();it!=value.end();++it)
    bytes=local::CheckedAdd({bytes,local::CheckedMultiply({it.key().size(),8}),JsonEnvelope(it.value(),depth+1)});
  else if(value.is_array())for(const auto& item:value)bytes=local::CheckedAdd({bytes,JsonEnvelope(item,depth+1)});
  return bytes;
}
Json BasisDocument(const symmetry::ZnColumnBasis& basis){
  Json table={{"orbits",Json::array()},{"entries",Json::array()}};
  for(const auto& orbit:basis.orbits())table["orbits"].push_back({{"representative",orbit.representative},
      {"period",orbit.words.size()},{"words",orbit.words}});
  for(const auto& entry:basis.entries())table["entries"].push_back({{"orbit",entry.orbit},
      {"charge",entry.charge},{"multiplicity",entry.multiplicity}});
  std::vector<S> sizes(basis.rows());for(S q=0;q<sizes.size();++q)sizes[q]=basis.charge_size(q);
  return {{"schema","sam.zn_orbit_fourier.v1"},{"rows",basis.rows()},{"dimension",basis.dimension()},
      {"charge_sizes",sizes},{"row_bit_order","row_r_is_bit_r_low_first"},
      {"translation","row_r_to_r_plus_1_mod_rows"},{"fourier_coefficient","exp(-2*pi*i*k*t/rows)/sqrt(period)"},
      {"translation_eigenvalue","exp(+2*pi*i*k/rows)"},{"entry_order","charge_then_ascending_orbit_representative"},
      {"table_sha256",HashText(table.dump())},{"table",std::move(table)}};
}
Json MomentsDocument(const std::optional<NativeZnMoments>& moments){
  if(!moments)return nullptr;
  const auto& m=*moments;
  Require(std::isfinite(m.norm2)&&m.norm2>0&&std::isfinite(m.mz)&&std::isfinite(m.mz2),"Zn state runtime moments invalid");
  for(double x:m.imaginary_relative_residual)Require(std::isfinite(x),"Zn state moment residual nonfinite");
  return {{"norm2",m.norm2},{"mz",m.mz},{"mz2",m.mz2},{"imaginary_relative_residual",m.imaginary_relative_residual}};
}

struct FrozenBlock {
  // Destruction releases the allocation before its separate ledger lease.
  std::shared_ptr<const local::MemoryReservation> lease;
  std::shared_ptr<const void> lifetime;
  const ScalapackComplex128* data;
  S leading_dimension,site,block,tile;
  std::array<S,2> shape;
  ScalapackLocalMatrixLayout local;
};
using TensorAt=std::function<const NativeZnTensor&(S)>;

Json CommonDocument(const ScalapackNativeGemm& session,const distributed::SwapProgram& program,
                    S at,S count,S center,long double retained_weight,const TensorAt& tensor_at,
                    const NativeZnStateExportContext& ctx,const std::vector<S>* existing_columns,
                    std::vector<FrozenBlock>* snapshot,bool defer_buffers=false){
  const S rows=program.spec.grid.rows,columns=program.spec.grid.columns;
  const bool grouped=symmetry::ZnSwapUsesGroupedColumns(program.spec);
  Require(rows>=3&&rows<=10&&count&&at<program.operations.size(),"Zn state export geometry/tensor count invalid");
  const auto& final=program.operations.at(at);
  const auto& boundary=snapshot?final.before:final.after;
  Require(final.kind==distributed::SwapOperationKind::kMeasurement&&boundary.center==center&&
          center<count&&boundary.columns.size()==count,"Zn state center/measurement differs from program");
  std::vector<S> physical_order;physical_order.reserve(columns);
  Require(std::isfinite(retained_weight),"Zn state retained weight diagnostic nonfinite");
  Require(!ctx.source_commit.empty()&&ctx.source_commit.size()<=256&&ctx.execution_metadata.is_object(),"Zn state provenance missing");
  for(const auto* hash:{&ctx.source_sha256,&ctx.executable_sha256,&ctx.input_sha256,&ctx.program_sha256})
    (void)sam::ParseSha256Hex(*hash);
  Require(std::isfinite(ctx.partner_rtol)&&ctx.partner_rtol>=0&&std::isfinite(ctx.partner_atol)&&ctx.partner_atol>=0,
          "Zn state partner policy invalid");
  const symmetry::ZnColumnBasis basis(rows);
  std::vector<S> physical_dimensions(rows);
  for(S q=0;q<rows;++q)physical_dimensions[q]=basis.charge_size(q);
  const symmetry::ZnChargeSpace physical_space(physical_dimensions);
  Json bonds=Json::array(),sites=Json::array();
  S column_offset=0;
  for(S i=0;i<count;++i){
    const auto& tensor=tensor_at(i);
    const auto& group=boundary.columns[i];
    Require(!group.empty()&&group.size()<=columns-column_offset&&
            (grouped||group.size()==1)&&
            tensor.layout&&
            tensor.layout->order()==rows&&tensor.blocks.size()==tensor.layout->blocks().size(),
            "Zn state final site/layout differs from program");
    column_offset+=group.size();
    physical_order.insert(physical_order.end(),group.begin(),group.end());
    const auto& layout=*tensor.layout;
    Require(layout.physical()==symmetry::ZnColumnProduct(physical_space,group.size()).space(),
            "Zn state physical basis dimensions differ");
    if(i)Require(tensor_at(i-1).layout->right()==layout.left(),"Zn state adjacent bond dimensions differ");
    else bonds.push_back(Dimensions(layout.left()));
    bonds.push_back(Dimensions(layout.right()));
    Require(layout.left().dimension()<=boundary.bond_bounds[i]&&layout.right().dimension()<=boundary.bond_bounds[i+1],
            "Zn state exceeds program bond bounds");
    Json blocks=Json::array();
    for(S b=0;b<layout.blocks().size();++b){const auto& block=layout.blocks()[b];
      const auto& view=tensor.blocks[b].matrix;
      const auto& tensor_axes=tensor.blocks[b].layout;
      const std::array<S,2> shape{local::CheckedMultiply({block.left_size,block.physical_size}),block.right_size};
      Require(view.global_shape==shape&&view.shape==shape&&view.origin==std::array<S,2>{0,0}&&view.tile&&
              view.grid_identity==session.grid_identity()&&view.lifetime&&view.lease&&view.lease->BelongsTo(session.ledger()),
              "Zn state block native view invalid");
      Require(tensor_axes.extents==std::vector<S>{block.left_size,block.physical_size,block.right_size}&&
              tensor_axes.row_axes==std::vector<S>{1,0}&&tensor_axes.column_axes==std::vector<S>{2}&&tensor_axes.tile==view.tile,
              "Zn state native tensor axes differ from export convention");
      const auto local=session.LocalLayout(shape,view.tile);
      Require(view.leading_dimension>=local.leading_dimension&&
              view.storage_elements>=local::CheckedMultiply({view.leading_dimension,local.local_columns})&&
              (!view.storage_elements||view.data),"Zn state local native storage invalid");
      Require(view.lease->bytes()>=local::CheckedMultiply({view.storage_elements,sizeof(ScalapackComplex128)}),
              "Zn state native storage exceeds its actual lease");
      if(snapshot)snapshot->push_back({defer_buffers?nullptr:view.lease,defer_buffers?nullptr:view.lifetime,
          defer_buffers?nullptr:view.data,view.leading_dimension,i,b,view.tile,shape,local});
      blocks.push_back({{"block",b},{"charges",{block.left_charge,block.physical_charge,block.right_charge}},
          {"dimensions",{block.left_size,block.physical_size,block.right_size}},
          {"global_shape",shape},{"tile",view.tile}});
    }
    Json site={{"site",i}};
    if(grouped)site["columns"]=group;
    else site["column"]=group.front();
    site["blocks"]=std::move(blocks);
    sites.push_back(std::move(site));
  }
  Require(column_offset==columns&&(!existing_columns||*existing_columns==physical_order),
          "Zn state physical order differs from the program");
  std::vector<S> end_bond(rows,0);end_bond[0]=1;
  Require(bonds.front()==end_bond&&bonds.back()==end_bond,"Zn state export requires charge-zero singleton boundaries");
  const char* schema=snapshot?"sam.zn_mps.checkpoint.v2":
      (grouped?"sam.zn_mps.grouped_final_state.v1":"sam.zn_mps.final_state.v1");
  Json document={{"schema",schema},
    {"encoding",{{"scalar","complex128"},{"byte_order","little"},{"components",{"real","imag"}},
      {"shard_order","local_column_major_without_padding"},{"tensor_row","left+dL*physical"}}},
    {"geometry",{{"rows",rows},{"columns",columns},{"physical_boundaries","periodic_both_axes"},
      {"logical_site_mapping","(column-1)*rows+row"},{"mps_boundaries","open"}}},
    {"state",{{"physical_column_order",physical_order},{"center",center},{"completed_steps",final.step},
      {"completed_operation",at},{"total_charge",0},{"lambda_storage","absorbed_once_in_tensors"},
      {"normalization","stored_without_export_renormalization"},{"physical_global_scale",{1.0,0.0}},
      {"log_retained_weight_product",LongDouble(retained_weight)},
      {"retained_weight_semantics","diagnostic_only_never_fidelity_or_state_scale"}}},
    {"basis",BasisDocument(basis)},{"bonds",std::move(bonds)},{"sites",std::move(sites)},
    {"distribution",{{"grid",session.grid()},{"rank_order",session.rank_order()},
      {"communicator_size",session.logical_size()},{"source_coordinates",{0,0}}}},
    {"provenance",{{"source_commit",ctx.source_commit},{"source_sha256",ctx.source_sha256},
      {"executable_sha256",ctx.executable_sha256},{"input_sha256",ctx.input_sha256},
      {"program_sha256",ctx.program_sha256},{"program_fingerprint",program.fingerprint},
      {"execution_metadata",ctx.execution_metadata}}},
    {"truncation_policy",{{"chi_max",program.spec.numerics.chi_max},{"trunc_tol",program.spec.numerics.trunc_tol},
      {"reflection_partners",ctx.reflection_partners},{"partner_rtol",ctx.partner_rtol},{"partner_atol",ctx.partner_atol}}}};
  if(grouped)document["state"]["column_groups"]=boundary.columns;
  if(snapshot)document["state"]["completed_evolution_operation"]=at-1;
  else document["runtime_moments"]=MomentsDocument(ctx.final_moments_available?
      std::optional<NativeZnMoments>(ctx.final_moments):std::nullopt);
  return document;
}

class PayloadWriter {
 public:
  PayloadWriter(const fs::path& path,S capacity):out_(path,std::ios::binary|std::ios::out),buffer_(capacity){
    out_.exceptions(std::ios::failbit|std::ios::badbit);
  }
  void Value(ScalapackComplex128 value){
    Require(std::isfinite(value.real)&&std::isfinite(value.imag),"Zn export tensor has NaN/Inf");
    for(double x:{value.real,value.imag}){U bits=0;std::memcpy(&bits,&x,sizeof(bits));
      for(S j=0;j<8;++j){buffer_[used_++]=static_cast<unsigned char>(bits>>(8*j));if(used_==buffer_.size())Flush();}}
    bytes_=local::CheckedAdd({bytes_,16});
  }
  void Close(){Flush();out_.close();}
  U bytes()const{return bytes_;}
 private:
  void Flush(){if(used_){out_.write(reinterpret_cast<const char*>(buffer_.data()),static_cast<std::streamsize>(used_));used_=0;}}
  std::ofstream out_;std::vector<unsigned char> buffer_;S used_=0;U bytes_=0;
};
#if defined(__linux__)
namespace payload=distributed::checkpoint_payload;
using Clock=std::chrono::steady_clock;
double Seconds(Clock::duration elapsed){return std::chrono::duration<double>(elapsed).count();}

struct ActiveIo {Clock::time_point start,end;};
double ActiveOverlap(const std::vector<ActiveIo>& intervals,Clock::time_point start,Clock::time_point end){
  double seconds=0;
  for(const auto& active:intervals)
    seconds+=std::max(0.0,Seconds(std::min(end,active.end)-std::max(start,active.start)));
  return seconds;
}
struct LocalShardReceipt {
  std::array<U,2> bytes{}; // shard descriptor, tensor payload
  std::string sha256;
  Clock::time_point started,ended;
  std::vector<ActiveIo> active;
};

Json BindIoWorker(){
  const char* text=std::getenv("SAM_ZN_CHECKPOINT_IO_CPU");
  if(!text)return {{"binding_status","not_independently_bound"},{"requested_cpu",nullptr},{"observed_cpu",nullptr}};
  const auto* end=text+std::strlen(text);
  int cpu=-1;
  const auto parsed=std::from_chars(text,end,cpu);
  Require(parsed.ec==std::errc{}&&parsed.ptr==end&&cpu>=0&&cpu<CPU_SETSIZE,
          "SAM_ZN_CHECKPOINT_IO_CPU must be a decimal CPU index in the affinity mask");
  cpu_set_t requested;
  CPU_ZERO(&requested);
  CPU_SET(cpu,&requested);
  cpu_set_t inherited;
  if(::sched_getaffinity(0,sizeof(inherited),&inherited)!=0)
    throw std::system_error(errno,std::generic_category(),"Zn checkpoint inherited worker affinity");
  const bool cpu_was_inherited=CPU_ISSET(cpu,&inherited);
  if(::sched_setaffinity(0,sizeof(requested),&requested)!=0)
    throw std::system_error(errno,std::generic_category(),"Zn checkpoint worker CPU binding");
  cpu_set_t observed;
  if(::sched_getaffinity(0,sizeof(observed),&observed)!=0)
    throw std::system_error(errno,std::generic_category(),"Zn checkpoint worker CPU affinity check");
  const int actual=::sched_getcpu();
  Require(CPU_COUNT(&observed)==1&&CPU_ISSET(cpu,&observed)&&actual==cpu,
          "Zn checkpoint worker CPU binding differs from its configured CPU");
  return {{"binding_status","explicit_cpu_pinned"},{"requested_cpu",cpu},{"observed_cpu",actual},
          {"inherited_mask_contains_requested_cpu",cpu_was_inherited}};
}

LocalShardReceipt WriteFrozenShard(const fs::path& destination,S rank,std::array<S,2> grid,
    const std::string& common_hash,const std::vector<FrozenBlock>& snapshot,S sites,
    NativeZnStateExportOptions options,const std::function<void(S)>& await_site){
  const auto started=Clock::now();
  const auto worker_affinity=options.async_io?BindIoWorker():
      Json{{"binding_status","synchronous_on_main_thread"},{"requested_cpu",nullptr},{"observed_cpu",nullptr}};
  const auto directory=destination/RankName(rank);
  Require(fs::create_directory(directory),"Zn checkpoint rank directory already exists");
  const auto path=directory/"payload.bin";
  payload::Fd out(::open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600));
  std::vector<std::uint8_t> buffer(options.io_buffer_bytes);
  sam::detail::Sha256State hash;
  S used=0,total=0;
  double write_seconds=0;
  auto flush=[&]{
    if(!used)return;
    hash.Update(buffer.data(),used);
    const auto write_start=Clock::now();
    payload::WriteAll(out.fd,buffer.data(),used);
    write_seconds+=Seconds(Clock::now()-write_start);
    used=0;
  };
  std::array<S,2> process{};
  Json blocks=Json::array();
  std::vector<ActiveIo> intervals;
  intervals.reserve(local::CheckedAdd({sites,1}));
  const auto encode_start=Clock::now();
  auto active_start=started;
  double site_wait_seconds=0;
  S site=std::numeric_limits<S>::max();
  for(const auto& block:snapshot){
    if(await_site&&block.site!=site){
      const auto wait_start=Clock::now();
      intervals.push_back({active_start,wait_start});
      await_site(block.site);
      active_start=Clock::now();
      site_wait_seconds+=Seconds(active_start-wait_start);
      site=block.site;
    }
    const auto& loc=block.local;
    const S offset=total;
    total=local::CheckedAdd({total,local::CheckedMultiply({loc.local_elements,16})});
    Require(total<=std::numeric_limits<U>::max()/8,"Zn checkpoint shard exceeds SHA-256 length");
    process={loc.process_row,loc.process_column};
    for(S c=0;loc.local_rows&&c<loc.local_columns;++c){
      const auto* column=block.data+block.leading_dimension*c;
      for(S r=0;r<loc.local_rows;++r){
        const auto value=column[r];
        Require(std::isfinite(value.real)&&std::isfinite(value.imag),"Zn checkpoint tensor has NaN/Inf");
        if(buffer.size()-used<16)flush();
        payload::PutDouble(value.real,buffer.data()+used);
        payload::PutDouble(value.imag,buffer.data()+used+8);
        used+=16;
      }
    }
    blocks.push_back({{"site",block.site},{"block",block.block},{"global_shape",block.shape},{"tile",block.tile},
        {"local_rows",loc.local_rows},{"local_columns",loc.local_columns},{"byte_offset",offset},{"byte_count",total-offset}});
  }
  flush();
  const auto payload_hash=Sha256Hex(hash.Final());
  const auto sync_start=Clock::now();
  const double encode_hash_seconds=std::max(0.0,Seconds(sync_start-encode_start)-write_seconds-site_wait_seconds);
  out.Sync();
  const double fsync_seconds=Seconds(Clock::now()-sync_start);
  Require(fs::file_size(path)==total,"Zn checkpoint payload size differs");
  const Json shard={{"schema","sam.zn_mps.checkpoint.shard.v2"},{"rank",rank},{"grid",grid},
      {"process_coordinates",process},{"state_metadata_sha256",common_hash},
      {"io_worker_affinity",worker_affinity},
      {"io_timing",{{"scope","rank_local_payload"},{"encode_hash_seconds",encode_hash_seconds},
        {"write_seconds",write_seconds},{"fsync_seconds",fsync_seconds},{"wait_for_sites_seconds",site_wait_seconds}}},
      {"payload",{{"path","payload.bin"},{"bytes",total},{"sha256",payload_hash}}},{"blocks",std::move(blocks)}};
  const std::string text=shard.dump()+"\n";
  Require(local::CheckedMultiply({text.size(),8})<=options.metadata_budget_bytes,"Zn checkpoint shard exceeds metadata admission");
  payload::WriteNew(directory/"shard.json",text);
  payload::SyncDir(directory);
  const auto checksum=HashText(text);
  const auto ended=Clock::now();
  intervals.push_back({active_start,ended});
  return {{text.size(),total},checksum,started,ended,std::move(intervals)};
}
#endif

std::string CheckpointStepName(U step){
  std::ostringstream name;name.imbue(std::locale::classic());name<<"step-"<<std::setw(6)<<std::setfill('0')<<step;
  return name.str();
}
std::optional<std::array<U,2>> GenerationOrder(std::string_view name){
  constexpr std::string_view prefix="step-",suffix="-attempt-";
  if(name.substr(0,prefix.size())!=prefix)return std::nullopt;
  name.remove_prefix(prefix.size());
  const auto split=name.find(suffix);
  const auto step=name.substr(0,split);
  U number=0,attempt=0;
  const auto parsed=std::from_chars(step.data(),step.data()+step.size(),number);
  if(parsed.ec!=std::errc{}||parsed.ptr!=step.data()+step.size()||!number||
     CheckpointStepName(number)!=(std::string(prefix)+std::string(step)))return std::nullopt;
  if(split!=std::string_view::npos){
    const auto index=name.substr(split+suffix.size());
    const auto result=std::from_chars(index.data(),index.data()+index.size(),attempt);
    if(result.ec!=std::errc{}||result.ptr!=index.data()+index.size()||!attempt||
       std::to_string(attempt)!=index)return std::nullopt;
  }
  return std::array<U,2>{number,attempt};
}

#if defined(__linux__)
fs::path CheckpointDestination(const fs::path& root,const std::string& step,U attempt){
  return root/(attempt?step+"-attempt-"+std::to_string(attempt):step);
}

constexpr int kDirectoryFlags=O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC;

std::unique_ptr<payload::Fd> OpenRetentionRoot(const fs::path& root){
  Require(root.is_absolute()&&root.lexically_normal()==root,"Zn checkpoint retention root is not normalized");
  auto current=std::make_unique<payload::Fd>(::open(root.root_path().c_str(),kDirectoryFlags));
  for(const auto& part:root.relative_path()){
    if(part.empty())continue;
    Require(part!="."&&part!="..","Zn checkpoint retention root contains traversal");
    current=std::make_unique<payload::Fd>(::openat(current->fd,part.c_str(),kDirectoryFlags));
  }
  return current;
}

void RequireOnlyManifest(int fd){
  payload::Fd duplicate(::dup(fd));
  auto* raw=::fdopendir(duplicate.fd);
  if(!raw)throw std::system_error(errno,std::generic_category(),"Zn checkpoint inspect generation directory");
  duplicate.fd=-1; // closedir now owns the duplicate
  struct CloseDir {void operator()(DIR* directory)const noexcept{::closedir(directory);}};
  const std::unique_ptr<DIR,CloseDir> directory(raw);
  for(;;){
    errno=0;
    const auto* entry=::readdir(directory.get());
    if(!entry){
      if(errno)throw std::system_error(errno,std::generic_category(),"Zn checkpoint read generation directory");
      break;
    }
    const std::string_view name(entry->d_name);
    Require(name=="."||name==".."||name=="manifest.json","Zn checkpoint retirement found an unowned entry");
  }
}

struct stat FileStatus(int fd){
  struct stat status{};
  if(::fstat(fd,&status)!=0)throw std::system_error(errno,std::generic_category(),"Zn checkpoint fstat");
  return status;
}

bool EntryIsPresent(int fd,const char* name,mode_t type){
  struct stat status{};
  if(::fstatat(fd,name,&status,AT_SYMLINK_NOFOLLOW)!=0){
    if(errno==ENOENT)return false;
    throw std::system_error(errno,std::generic_category(),"Zn checkpoint inspect owned entry");
  }
  Require((status.st_mode&S_IFMT)==type,"Zn checkpoint retirement found an unexpected entry type");
  return true;
}

void UnlinkOwned(int fd,const char* name,mode_t type){
  if(!EntryIsPresent(fd,name,type))return;
  if(::unlinkat(fd,name,type==S_IFDIR?AT_REMOVEDIR:0)!=0&&errno!=ENOENT)
    throw std::system_error(errno,std::generic_category(),"Zn checkpoint retire owned entry");
}

template<class Consume> void ReadOwned(int fd,const char* name,S maximum,Consume consume){
  payload::Fd input(::openat(fd,name,O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC));
  const auto status=FileStatus(input.fd);
  Require(S_ISREG(status.st_mode)&&status.st_size>=0&&U(status.st_size)<=maximum,
          "Zn checkpoint retirement metadata exceeds its bound or is not regular");
  std::array<std::uint8_t,64U<<10> buffer{};
  S remaining=static_cast<S>(status.st_size);
  while(remaining){
    const auto got=::read(input.fd,buffer.data(),std::min(remaining,buffer.size()));
    if(got<0&&errno==EINTR)continue;
    Require(got>0,"Zn checkpoint retirement metadata short read");
    consume(buffer.data(),static_cast<S>(got));remaining-=static_cast<S>(got);
  }
  std::uint8_t end{};
  ssize_t got=0;
  do{got=::read(input.fd,&end,1);}while(got<0&&errno==EINTR);
  Require(got==0,"Zn checkpoint retirement metadata changed during read");
}

// The ownership ticket pins only this writer's generations. No entry is
// discovered by scanning the root. Old rank directories are distributed
// over the current rank count, which may differ after recovery.
enum class Retirement {kAbsent,kRetired,kFailed};
Retirement RetireGeneration(const ScalapackNativeGemm& session,const fs::path& root,
    const NativeZnCheckpointGeneration& prior,S metadata_bound){
  const auto comm=session.borrowed_communicator();
  const auto rank=session.logical_rank(),ranks=session.logical_size();
  std::array<U,2> identity{};
  try{
    Phase(comm,[&]{
      if(rank!=0)return;
      Require(GenerationOrder(prior.name).has_value()&&prior.shard_count&&prior.shard_count<=INT_MAX,
              "Zn checkpoint retirement ticket is invalid");
      const auto parent=OpenRetentionRoot(root);
      if(!EntryIsPresent(parent->fd,prior.name.c_str(),S_IFDIR))return;
      payload::Fd generation(::openat(parent->fd,prior.name.c_str(),kDirectoryFlags));
      const auto status=FileStatus(generation.fd);
      sam::detail::Sha256State hash;
      ReadOwned(generation.fd,"manifest.json",metadata_bound,[&](const std::uint8_t* data,S length){hash.Update(data,length);});
      Require(Sha256Hex(hash.Final())==prior.manifest_sha256,"Zn checkpoint retirement manifest ownership differs");
      if(EntryIsPresent(generation.fd,"COMPLETE.json",S_IFREG)){
        std::string text;
        ReadOwned(generation.fd,"COMPLETE.json",4096,[&](const std::uint8_t* data,S length){
          text.append(reinterpret_cast<const char*>(data),length);
        });
        const auto marker=Json::parse(text);
        Require(marker.at("schema")=="sam.zn_mps.checkpoint.complete.v2"&&
                marker.at("manifest_sha256")==prior.manifest_sha256,"Zn checkpoint retirement marker ownership differs");
      }
      identity={1,U(status.st_ino)};
    });
    Mpi(MPI_Bcast(identity.data(),static_cast<int>(identity.size()),MPI_UINT64_T,0,comm));
    if(!identity[0])return Retirement::kAbsent;
    const auto open_generation=[&](int parent){
      auto directory=std::make_unique<payload::Fd>(::openat(parent,prior.name.c_str(),kDirectoryFlags));
      const auto status=FileStatus(directory->fd);
      Require(U(status.st_ino)==identity[1],
              "Zn checkpoint retirement directory identity changed");
      return directory;
    };
    std::unique_ptr<payload::Fd> generation;
    Phase(comm,[&]{
      if(rank>=prior.shard_count)return;
      const auto parent=OpenRetentionRoot(root);
      generation=open_generation(parent->fd);
    });
    Phase(comm,[&]{
      if(rank!=0)return;
      UnlinkOwned(generation->fd,"COMPLETE.json",S_IFREG);
      // A previous unlink may have failed to sync. Sync the removal even
      // when resuming retirement with an already absent marker.
      generation->Sync();
    });
    Phase(comm,[&]{
      if(rank>=prior.shard_count)return;
      for(S r=rank;r<prior.shard_count;r+=ranks){
        const auto name=RankName(r);
        if(!EntryIsPresent(generation->fd,name.c_str(),S_IFDIR))continue;
        payload::Fd shard(::openat(generation->fd,name.c_str(),kDirectoryFlags));
        UnlinkOwned(shard.fd,"payload.bin",S_IFREG);
        UnlinkOwned(shard.fd,"shard.json",S_IFREG);
        shard.Sync();
        UnlinkOwned(generation->fd,name.c_str(),S_IFDIR);
      }
    });
    Phase(comm,[&]{
      if(rank!=0)return;
      const auto parent=OpenRetentionRoot(root);
      (void)open_generation(parent->fd);
      UnlinkOwned(generation->fd,"COMPLETE.incomplete.json",S_IFREG);
      // Only directory and exact files are removed. Non-checkpoint entries
      // keep the directory for inspection, even after retirement.
      RequireOnlyManifest(generation->fd);
      UnlinkOwned(generation->fd,"manifest.json",S_IFREG);
      generation->Sync();
      UnlinkOwned(parent->fd,prior.name.c_str(),S_IFDIR);
      parent->Sync();
    });
    return Retirement::kRetired;
  }catch(const std::exception& error){
    std::fprintf(stderr,"[sam.zn_checkpoint_retirement] rank=%zu generation=%s status=DEFERRED reason=%.240s\n",
        rank,prior.name.c_str(),error.what());
    std::fflush(stderr);
    return Retirement::kFailed;
  }
}
#endif

S ExportMetadataEstimate(const distributed::SwapProgram& program,S ranks,const NativeZnStateExportContext& context){
  return local::CheckedAdd({local::CheckedMultiply({program.spec.grid.columns,32768}),
      local::CheckedMultiply({local::CheckedPowerOfTwo(program.spec.grid.rows),8192}),
      local::CheckedMultiply({ranks,4096}),JsonEnvelope(context.execution_metadata),65536});
}

void ValidateExportMemory(const ScalapackNativeGemm& session,NativeZnStateExportOptions options){
  Require(options.io_buffer_bytes>=16&&options.io_buffer_bytes<=S(std::numeric_limits<std::streamsize>::max())&&
          options.metadata_budget_bytes>0,"Zn export buffer or metadata budget invalid");
  Require(session.ledger()->available_headroom().available_total_bytes.has_value(),"Zn export requires finite total memory ledger");
}

}  // namespace

void ReadZnCheckpointRetention(const torus::Json& manifest,NativeZnStateExportReceipt& receipt){
  if(!manifest.contains("checkpoint_io")||!manifest.at("checkpoint_io").contains("retention"))return;
  const auto& retention=manifest.at("checkpoint_io").at("retention");
  Require(retention.is_object()&&retention.size()==4,"Zn checkpoint retention metadata shape differs");
  const auto root=fs::path(retention.at("root").get<std::string>());
  Require(root.is_absolute()&&root.lexically_normal()==root&&retention.at("keep_last").is_number_unsigned()&&
          retention.at("keep_last").get<U>()>0,"Zn checkpoint retention authority invalid");
  receipt.retention_root=root;
  receipt.retention_generation=retention.at("generation").get<std::string>();
  const auto current=GenerationOrder(receipt.retention_generation);
  Require(current&&(*current)[0]==manifest.at("state").at("completed_steps").get<U>(),
          "Zn checkpoint retention generation differs from its evolution step");
  const auto self=receipt.manifest_path.parent_path();
  if(root!=self.parent_path()||receipt.retention_generation!=self.filename().string())return;
  const auto& entries=retention.at("owned_predecessors");
  Require(entries.is_array(),"Zn checkpoint predecessor ownership list is invalid");
  std::optional<std::array<U,2>> last;
  for(const auto& item:entries){
    Require(item.is_object()&&item.size()==3,"Zn checkpoint predecessor ticket structure differs");
    NativeZnCheckpointGeneration prior;
    prior.name=item.at("name").get<std::string>();
    const auto order=GenerationOrder(prior.name);
    Require(order&&*order<*current&&(!last||*last<*order),"Zn checkpoint predecessor order invalid");
    prior.manifest_sha256=Sha256Hex(ParseSha256Hex(item.at("manifest_sha256").get<std::string>()));
    Require(item.at("shard_count").is_number_unsigned(),"Zn checkpoint predecessor shard count invalid");
    const auto count=item.at("shard_count").get<U>();
    Require(count&&count<=INT_MAX,"Zn checkpoint predecessor shard count invalid");
    prior.shard_count=static_cast<S>(count);
    receipt.owned_predecessors.push_back(std::move(prior));last=order;
  }
}

NativeZnStateExportReceipt WriteScalapackZnFinalState(const ScalapackNativeGemm& session,
    const NativeZnSwapState& state,const distributed::SwapProgram& program,const fs::path& destination,
    const NativeZnStateExportContext& context,NativeZnStateExportOptions options){
  static_assert(sizeof(double)==8&&std::numeric_limits<double>::is_iec559);
  const auto comm=session.borrowed_communicator();int rank=0,size=0;
  Mpi(MPI_Comm_rank(comm,&rank));Mpi(MPI_Comm_size(comm,&size));
  // The reservation is acquired before CommonDocument/serialization and must
  // outlive every temporary JSON/string allocation, including during failure.
  std::optional<local::MemoryReservation> admission;
  Json common;std::string common_text,common_hash,destination_text,options_text;
  Phase(comm,[&]{
    Require(S(rank)==session.logical_rank()&&S(size)==session.logical_size(),"Zn export communicator identity differs");
    ValidateExportMemory(session,options);
    admission.emplace(session.ledger()->ReserveWorkspace(local::CheckedAdd({options.io_buffer_bytes,options.metadata_budget_bytes})));
    Require(ExportMetadataEstimate(program,S(size),context)<=options.metadata_budget_bytes,
            "Zn export metadata envelope too small");
    Require(state.completed_steps==program.spec.steps&&!program.operations.empty(),"Zn state is not at final step");
    common=CommonDocument(session,program,program.operations.size()-1,state.tensors.size(),state.center,
        state.log_retained_weight_product,[&](S i)->const NativeZnTensor&{return state.tensors[i];},
        context,&state.columns,nullptr);
    common_text=common.dump();common_hash=HashText(common_text);
    Require(local::CheckedMultiply({common_text.size(),8})<=options.metadata_budget_bytes,"Zn export serialized metadata exceeds admission");
    destination_text=destination.generic_string();
    options_text=std::to_string(options.io_buffer_bytes)+":"+std::to_string(options.metadata_budget_bytes);
  });
  Agree(comm,common_text);
  Agree(comm,destination_text);Agree(comm,options_text);
  Phase(comm,[&]{if(rank==0){
    Require(!destination.empty()&&fs::is_directory(destination.parent_path().empty()?fs::path("."):destination.parent_path()),
            "Zn export parent directory does not exist");
    Require(fs::create_directory(destination),"Zn export destination already exists");
    SyncDirectory(destination.parent_path().empty()?fs::path("."):destination.parent_path());
  }});
  std::string rank_name;fs::path rank_dir,payload,shard_path;
  std::array<U,2> local_sizes{};std::string shard_hash;
  Phase(comm,[&]{
    rank_name=RankName(S(rank));rank_dir=destination/rank_name;
    payload=rank_dir/"payload.bin";shard_path=rank_dir/"shard.json";
    Require(fs::create_directory(rank_dir),"Zn export rank directory already exists");
    Json blocks=Json::array();PayloadWriter writer(payload,options.io_buffer_bytes);
    std::array<S,2> process{};
    for(S i=0;i<state.tensors.size();++i)for(S b=0;b<state.tensors[i].blocks.size();++b){
      const auto& v=state.tensors[i].blocks[b].matrix;const auto l=session.LocalLayout(v.global_shape,v.tile);
      process={l.process_row,l.process_column};const U offset=writer.bytes();
      for(S c=0;c<l.local_columns;++c)for(S r=0;r<l.local_rows;++r)writer.Value(v.data[r+v.leading_dimension*c]);
      blocks.push_back({{"site",i},{"block",b},{"global_shape",v.global_shape},{"tile",v.tile},
        {"local_rows",l.local_rows},{"local_columns",l.local_columns},{"byte_offset",offset},
        {"byte_count",writer.bytes()-offset}});
    }
    writer.Close();SyncFile(payload);Require(fs::file_size(payload)==writer.bytes(),"Zn export payload size differs");
    Json shard={{"schema","sam.zn_mps.final_state.shard.v1"},{"rank",rank},{"grid",session.grid()},
      {"rank_order",session.rank_order()},{"process_coordinates",process},{"state_metadata_sha256",common_hash},
      {"payload",{{"path","payload.bin"},{"bytes",writer.bytes()},{"sha256",HashFile(payload)}}},{"blocks",std::move(blocks)}};
    const std::string text=shard.dump(2)+"\n";
    Require(local::CheckedMultiply({text.size(),8})<=options.metadata_budget_bytes,"Zn shard JSON exceeds metadata admission");
    WriteText(shard_path,text);SyncDirectory(rank_dir);
    local_sizes={fs::file_size(shard_path),writer.bytes()};shard_hash=HashFile(shard_path);
  });
  std::vector<U> sizes;std::vector<char> hashes;
  Phase(comm,[&]{if(rank==0){sizes.resize(S(size)*2);hashes.resize(S(size)*64);}});
  Mpi(MPI_Gather(local_sizes.data(),2,MPI_UINT64_T,rank==0?sizes.data():nullptr,2,MPI_UINT64_T,0,comm));
  Mpi(MPI_Gather(shard_hash.data(),64,MPI_CHAR,rank==0?hashes.data():nullptr,64,MPI_CHAR,0,comm));
  NativeZnStateExportReceipt receipt;
  Phase(comm,[&]{receipt.manifest_path=destination/"manifest.json";receipt.shard_count=S(size);if(rank==0){
    Json shards=Json::array();
    for(S r=0;r<S(size);++r){const std::string path=RankName(r)+"/shard.json";
      const std::string hash(hashes.data()+r*64,64);
      Require(fs::file_size(destination/path)==sizes[2*r]&&HashFile(destination/path)==hash,
              "Zn export rank JSON readback differs on publisher");
      shards.push_back({{"rank",r},{"path",path},{"bytes",sizes[2*r]},{"sha256",hash},{"payload_bytes",sizes[2*r+1]}});
      receipt.payload_bytes=local::CheckedAdd({receipt.payload_bytes,sizes[2*r+1]});
    }
    common["state_metadata_sha256"]=common_hash;
    // Preserve the exact bytes hashed across ranks so an independent reader
    // need not emulate this JSON library's floating-point text formatter.
    common["state_metadata_canonical_json"]=common_text;
    common["shards"]=std::move(shards);
    common["payload_bytes"]=receipt.payload_bytes;common["complete"]=true;
    const std::string manifest=common.dump(2)+"\n";
    Require(local::CheckedMultiply({manifest.size(),8})<=options.metadata_budget_bytes,"Zn manifest exceeds metadata admission");
    const fs::path staging=destination/"manifest.incomplete.json";WriteText(staging,manifest);
    SyncDirectory(destination);
    // link creation is atomic and fails if manifest.json already exists. Unlike
    // plain POSIX rename this cannot replace another completed export.
    fs::create_hard_link(staging,receipt.manifest_path);SyncDirectory(destination);
    receipt.manifest_sha256=HashFile(receipt.manifest_path);
    fs::remove(staging);SyncDirectory(destination);
  }});
  std::array<char,64> digest{};if(rank==0)std::copy(receipt.manifest_sha256.begin(),receipt.manifest_sha256.end(),digest.begin());
  Mpi(MPI_Bcast(digest.data(),64,MPI_CHAR,0,comm));
  Mpi(MPI_Bcast(&receipt.payload_bytes,1,MPI_UINT64_T,0,comm));
  Phase(comm,[&]{receipt.manifest_sha256.assign(digest.data(),digest.size());});
  return receipt;
}
struct NativeZnStateCheckpoint::Pending {
  std::optional<local::MemoryReservation> admission;
  std::vector<FrozenBlock> snapshot;
  Json common;
  std::string common_text,common_hash;
  fs::path destination;
#if defined(__linux__)
  Clock::time_point began,rx_start,rx_end,measurement_start,first_site_ready,final_site_ready;
  bool stream_final_rx=false;
  S site_count=0,ready_sites=0,next_block=0;
  std::exception_ptr producer_error;
  std::mutex mutex;
  std::condition_variable site_available;
  bool cancelled=false;
  std::optional<LocalShardReceipt> synchronous;
  std::future<LocalShardReceipt> worker;
  void Cancel()noexcept{
    {
      const std::lock_guard<std::mutex> guard(mutex);
      cancelled=true;
    }
    site_available.notify_all();
  }
  void AwaitSite(S site){
    std::unique_lock<std::mutex> lock(mutex);
    site_available.wait(lock,[&]{return cancelled||site<ready_sites;});
    Require(!cancelled,"Zn final RX checkpoint cancelled");
  }
  // The coordinator wakes and joins any worker before destroying this state.
#endif
};

NativeZnStateCheckpoint::NativeZnStateCheckpoint(fs::path root,const NativeZnStateExportContext& context,
    NativeZnStateExportOptions options,fs::path resumed_generation,const NativeZnStateExportReceipt* authenticated_resume):
    root_(std::move(root)),resumed_generation_(std::move(resumed_generation)),context_(context),options_(options){
  if(!authenticated_resume||resumed_generation_.parent_path()!=root_||
     authenticated_resume->manifest_path!=resumed_generation_/"manifest.json"||
     (!authenticated_resume->retention_root.empty()&&authenticated_resume->retention_root!=root_))return;
  const auto name=resumed_generation_.filename().string();
  if(!GenerationOrder(name)||(!authenticated_resume->retention_generation.empty()&&
      authenticated_resume->retention_generation!=name))return;
  owned_=authenticated_resume->owned_predecessors;
  owned_.push_back({name,authenticated_resume->manifest_sha256,authenticated_resume->shard_count});
}
NativeZnStateCheckpoint::~NativeZnStateCheckpoint(){CancelPending();}

void NativeZnStateCheckpoint::Begin(const ScalapackNativeGemm& session,const distributed::SwapProgram& program,
    S at,S center,long double retained_weight,const TensorAt& tensor_at,bool stream_final_rx){
  const auto comm=session.borrowed_communicator();
#if defined(__linux__)
  const auto began=Clock::now();
  std::string step_name;
  U attempt=0;
  try{
    Phase(comm,[&]{
      Require(!pending_&&root_.is_absolute()&&options_.keep_last&&(!stream_final_rx||options_.async_io),
              "Zn checkpoint root, generation or async policy invalid");
      int provided=0,is_main=0;
      Mpi(MPI_Query_thread(&provided));Mpi(MPI_Is_thread_main(&is_main));
      Require(is_main&&(!options_.async_io||provided>=MPI_THREAD_FUNNELED),
              "Zn checkpoint requires main-thread MPI with FUNNELED support for async I/O");
      ValidateExportMemory(session,options_);
      pending_=std::make_unique<Pending>();
      // Charge an additional finite envelope for the single rank-local worker.
      const S worker_workspace=options_.async_io?(8U<<20):0;
      pending_->admission.emplace(session.ledger()->ReserveWorkspace(
          local::CheckedAdd({options_.io_buffer_bytes,options_.metadata_budget_bytes,worker_workspace})));
      Require(local::CheckedAdd({ExportMetadataEstimate(program,session.logical_size(),context_),
              local::CheckedMultiply({owned_.size(),4096})})<=options_.metadata_budget_bytes,
              "Zn checkpoint metadata envelope too small");
      const auto& measurement=program.operations.at(at);
      Require(at>0&&measurement.step>0&&measurement.kind==distributed::SwapOperationKind::kMeasurement,
              "Zn checkpoint is not at a completed evolution step");
      step_name=CheckpointStepName(measurement.step);
      pending_->stream_final_rx=stream_final_rx;
      pending_->site_count=measurement.before.columns.size();
      pending_->common=CommonDocument(session,program,at,pending_->site_count,center,retained_weight,
            tensor_at,context_,nullptr,&pending_->snapshot,stream_final_rx);
      Json predecessors=Json::array();
      for(const auto& prior:owned_)predecessors.push_back({{"name",prior.name},{"manifest_sha256",prior.manifest_sha256},
          {"shard_count",prior.shard_count}});
      pending_->common["checkpoint_io"]={{"async_io",options_.async_io},{"retention",{{"root",root_.generic_string()},
          {"keep_last",options_.keep_last},{"owned_predecessors",std::move(predecessors)}}}};
    });
    Phase(comm,[&]{if(session.logical_rank()==0){
      if(!fs::exists(root_)){
        const auto parent=OpenRetentionRoot(root_.parent_path());
        const auto name=root_.filename();
        Require(!name.empty(),"Zn checkpoint root needs a directory name");
        if(::mkdirat(parent->fd,name.c_str(),0700)!=0)
          throw std::system_error(errno,std::generic_category(),"Zn checkpoint root creation");
        parent->Sync();
      }
      // The writer and retirement require the same real directory ancestry.
      // Reject an alias before creating or publishing any generation.
      (void)OpenRetentionRoot(root_);
      const auto source_name=resumed_generation_.filename().string();
      const bool same_root_recovery=resumed_generation_.parent_path()==root_;
      const auto source_order=GenerationOrder(source_name);
      const bool replay_here=same_root_recovery&&source_order&&CheckpointStepName((*source_order)[0])==step_name;
      const auto base=CheckpointDestination(root_,step_name,0);
      if(replay_here||!fs::create_directory(base)){
        Require(same_root_recovery&&(replay_here||!fs::exists(base/"COMPLETE.json")),
                "Zn checkpoint generation already exists; use a fresh root for this run");
        if(replay_here)attempt=(*source_order)[1];
        do{
          attempt=local::CheckedAdd({attempt,1});
        }while(!fs::create_directory(CheckpointDestination(root_,step_name,attempt)));
      }
      payload::SyncDir(root_);
    }});
    Mpi(MPI_Bcast(&attempt,1,MPI_UINT64_T,0,comm));
    Phase(comm,[&]{
      pending_->destination=CheckpointDestination(root_,step_name,attempt);
      pending_->common["checkpoint_io"]["retention"]["generation"]=pending_->destination.filename().string();
      pending_->common_text=pending_->common.dump();
      Require(local::CheckedMultiply({pending_->common_text.size(),8})<=options_.metadata_budget_bytes,
              "Zn checkpoint metadata exceeds admission");
      pending_->common_hash=HashText(pending_->common_text);
    });
    Agree(comm,pending_->common_hash);
    Phase(comm,[&]{
      auto* const frozen=pending_.get();
      const auto options=options_;
      const auto rank=session.logical_rank();
      const auto grid=session.grid();
      // The worker touches only local arguments and the frozen snapshot. Its
      // common digest already binds the sole copy of the global rank order.
      auto write=[frozen,options,rank,grid]{
        std::function<void(S)> await_site;
        if(frozen->stream_final_rx)await_site=[frozen](S site){frozen->AwaitSite(site);};
        return WriteFrozenShard(frozen->destination,rank,grid,frozen->common_hash,frozen->snapshot,
                                frozen->site_count,options,await_site);
      };
      if(options.async_io)frozen->worker=std::async(std::launch::async,std::move(write));
      else frozen->synchronous=write();
    });
    pending_->began=began;
    if(stream_final_rx)pending_->rx_start=Clock::now();
    else StartMeasurement();
  }catch(...){CancelPending();throw;}
#else
  (void)program;(void)at;(void)center;(void)retained_weight;(void)tensor_at;(void)stream_final_rx;
  Phase(comm,[]{throw local::LocalInputError("Zn per-step checkpoint requires Linux POSIX file I/O");});
#endif
}

void NativeZnStateCheckpoint::SubmitFinalRxSite(const ScalapackNativeGemm& session,S site,
    const NativeZnTensor& tensor)noexcept{
#if defined(__linux__)
  if(!pending_)return;
  auto& p=*pending_;
  if(p.producer_error)return;
  try{
    Require(p.stream_final_rx&&site==p.ready_sites&&site<p.site_count&&tensor.layout,
            "Zn final RX checkpoint site order differs");
    const auto first=p.next_block;
    for(S b=0;b<tensor.blocks.size();++b){
      auto& frozen=p.snapshot.at(p.next_block++);
      const auto& view=tensor.blocks[b].matrix;
      Require(frozen.site==site&&frozen.block==b&&view.global_shape==frozen.shape&&view.shape==frozen.shape&&
              view.origin==std::array<S,2>{0,0}&&view.tile==frozen.tile&&view.grid_identity==session.grid_identity()&&
              view.lifetime&&view.lease&&view.lease->BelongsTo(session.ledger())&&
              view.leading_dimension>=frozen.local.leading_dimension&&
              view.storage_elements>=local::CheckedMultiply({view.leading_dimension,frozen.local.local_columns})&&
              (!view.storage_elements||view.data)&&view.lease->bytes()>=local::CheckedMultiply(
                  {view.storage_elements,sizeof(ScalapackComplex128)}),
              "Zn final RX checkpoint native storage differs from preflight");
      frozen.lease=view.lease;frozen.lifetime=view.lifetime;frozen.data=view.data;
      frozen.leading_dimension=view.leading_dimension;
    }
    Require(p.next_block>first&&(p.next_block==p.snapshot.size()||p.snapshot[p.next_block].site!=site),
            "Zn final RX checkpoint site blocks are incomplete");
    {
      const std::lock_guard<std::mutex> guard(p.mutex);
      ++p.ready_sites;
      if(site==0)p.first_site_ready=Clock::now();
      if(p.ready_sites==p.site_count)p.final_site_ready=Clock::now();
    }
    p.site_available.notify_one();
  }catch(...){
    p.producer_error=std::current_exception();
    p.Cancel();
  }
#else
  (void)session;(void)site;(void)tensor;
#endif
}

void NativeZnStateCheckpoint::ValidateFinalRx(){
#if defined(__linux__)
  Require(pending_&&pending_->stream_final_rx,"Zn final RX checkpoint is not active");
  if(pending_->producer_error)std::rethrow_exception(pending_->producer_error);
  Require(pending_->ready_sites==pending_->site_count&&pending_->next_block==pending_->snapshot.size(),
          "Zn final RX checkpoint omitted a site");
  pending_->rx_end=Clock::now();
#endif
}

void NativeZnStateCheckpoint::StartMeasurement()noexcept{
#if defined(__linux__)
  if(pending_)pending_->measurement_start=Clock::now();
#endif
}

void NativeZnStateCheckpoint::CancelPending()noexcept{
#if defined(__linux__)
  // A failed producer may leave the worker waiting for a site forever.
  // Wake and join it while all descriptors and locks are still alive.
  if(pending_&&pending_->worker.valid()){
    pending_->Cancel();
    pending_->worker.wait();
  }
#endif
  pending_.reset();
}

void NativeZnStateCheckpoint::Finish(const ScalapackNativeGemm& session,const std::optional<NativeZnMoments>& moments){
  const auto comm=session.borrowed_communicator();
#if defined(__linux__)
  const auto measurement_end=Clock::now();
  struct PendingScope {
    NativeZnStateCheckpoint& checkpoint;
    ~PendingScope(){checkpoint.CancelPending();}
  } cleanup{*this};
  auto* const pending=pending_.get();
  LocalShardReceipt local_receipt;
  std::vector<U> sizes;
  std::vector<char> hashes;
  const auto rank=session.logical_rank(),ranks=session.logical_size();
  Json measurement;
  std::string measurement_identity;
  Phase(comm,[&]{
    Require(pending&&(pending->worker.valid()||pending->synchronous),"Zn checkpoint has no in-flight generation");
    Require(!pending->stream_final_rx||(pending->ready_sites==pending->site_count&&
            pending->rx_end!=Clock::time_point{}&&pending->measurement_start>=pending->rx_end),
            "Zn final RX checkpoint has not reached the measurement boundary");
    local_receipt=pending->synchronous?std::move(*pending->synchronous):pending->worker.get();
    measurement=MomentsDocument(moments);
    measurement_identity=HashText(measurement.dump());
    if(rank==0){sizes.resize(local::CheckedMultiply({ranks,2}));hashes.resize(local::CheckedMultiply({ranks,64}));}
  });
  const auto publication_start=Clock::now();
  // All ranks may publish an evolution state with a failed measurement, but
  // the outcome must be collective. Numerical accumulation stays untouched.
  Agree(comm,measurement_identity);
  Mpi(MPI_Gather(local_receipt.bytes.data(),2,MPI_UINT64_T,rank==0?sizes.data():nullptr,2,MPI_UINT64_T,0,comm));
  Mpi(MPI_Gather(local_receipt.sha256.data(),64,MPI_CHAR,rank==0?hashes.data():nullptr,64,MPI_CHAR,0,comm));

  NativeZnStateExportReceipt receipt;
  NativeZnCheckpointGeneration generation;
  std::array<char,64> digest{};
  Phase(comm,[&]{
    receipt.manifest_path=pending->destination/"manifest.json";
    receipt.shard_count=ranks;
    receipt.retention_root=root_;
    receipt.owned_predecessors=owned_;
    receipt.manifest_sha256.reserve(digest.size());
    generation.name=pending->destination.filename().string();
    receipt.retention_generation=generation.name;
    generation.shard_count=ranks;
    generation.manifest_sha256.reserve(digest.size());
    owned_.reserve(local::CheckedAdd({owned_.size(),1}));
    if(rank!=0)return;
    Json shards=Json::array();
    for(S r=0;r<ranks;++r){
      shards.push_back({{"rank",r},{"path",RankName(r)+"/shard.json"},{"bytes",sizes[2*r]},
          {"sha256",std::string(hashes.data()+r*64,64)},{"payload_bytes",sizes[2*r+1]}});
      receipt.payload_bytes=local::CheckedAdd({receipt.payload_bytes,sizes[2*r+1]});
    }
    auto& manifest=pending->common;
    manifest["state_metadata_sha256"]=pending->common_hash;
    manifest["state_metadata_canonical_json"]=std::move(pending->common_text);
    manifest["shards"]=std::move(shards);
    manifest["payload_bytes"]=receipt.payload_bytes;
    manifest["complete"]=true;
    manifest["measurement_completed"]=moments.has_value();
    manifest["runtime_moments"]=std::move(measurement);
    const std::string text=manifest.dump()+"\n";
    Require(local::CheckedMultiply({text.size(),8})<=options_.metadata_budget_bytes,
            "Zn checkpoint manifest exceeds metadata admission");
    receipt.manifest_sha256=HashText(text);
    const auto staged=pending->destination/"COMPLETE.incomplete.json";
    const Json complete={{"schema","sam.zn_mps.checkpoint.complete.v2"},{"manifest_sha256",receipt.manifest_sha256}};
    payload::WriteNew(receipt.manifest_path,text);
    payload::WriteNew(staged,complete.dump()+"\n");
    payload::SyncDir(pending->destination);
    fs::create_hard_link(staged,pending->destination/"COMPLETE.json");
    std::error_code ignored;
    fs::remove(staged,ignored);
    payload::SyncDir(pending->destination);
    std::copy(receipt.manifest_sha256.begin(),receipt.manifest_sha256.end(),digest.begin());
  });
  Mpi(MPI_Bcast(digest.data(),64,MPI_CHAR,0,comm));
  Mpi(MPI_Bcast(&receipt.payload_bytes,1,MPI_UINT64_T,0,comm));
  Phase(comm,[&]{
    receipt.manifest_sha256.assign(digest.data(),digest.size());
    receipt.checkpoint_timing=NativeZnCheckpointTiming{options_.async_io,
        Seconds(pending->measurement_start-pending->began),Seconds(measurement_end-pending->measurement_start),
        Seconds(local_receipt.ended-local_receipt.started),
        ActiveOverlap(local_receipt.active,pending->measurement_start,measurement_end),
        Seconds(publication_start-measurement_end),Seconds(Clock::now()-publication_start),local_receipt.bytes[1]};
    if(pending->stream_final_rx){
      auto& timing=*receipt.checkpoint_timing;
      timing.streamed_final_rx=true;
      timing.final_rx_seconds=Seconds(pending->rx_end-pending->rx_start);
      timing.final_rx_io_overlap_seconds=ActiveOverlap(local_receipt.active,pending->rx_start,pending->rx_end);
      timing.first_site_ready_seconds=Seconds(pending->first_site_ready-pending->rx_start);
      timing.final_site_ready_seconds=Seconds(pending->final_site_ready-pending->rx_start);
    }
    generation.manifest_sha256.assign(digest.data(),digest.size());
    last_receipt_=std::move(receipt);
  });

  // Publish and fsync the new COMPLETE first. A cleanup error never rolls
  // back the new receipt. Keep failed tickets for the next rotation.
  const auto retirement_start=Clock::now();
  auto& timing=*last_receipt_.checkpoint_timing;
  timing.keep_last=options_.keep_last;
  const S eligible=owned_.size()>=options_.keep_last?owned_.size()-options_.keep_last+1:0;
  S kept=0;
  for(S i=0;i<owned_.size();++i){
    if(i<eligible){
      const auto result=RetireGeneration(session,root_,owned_[i],options_.metadata_budget_bytes);
      if(result==Retirement::kRetired)++timing.retired_generations;
      if(result!=Retirement::kFailed)continue;
      ++timing.retirement_failures;
    }
    if(kept!=i)owned_[kept]=std::move(owned_[i]);
    ++kept;
  }
  owned_.resize(kept);
  owned_.push_back(std::move(generation));
  timing.retirement_seconds=Seconds(Clock::now()-retirement_start);
#else
  (void)moments;
  Phase(comm,[]{throw local::LocalInputError("Zn per-step checkpoint requires Linux POSIX file I/O");});
#endif
}
}  // namespace sam::platform
