#include "zn_matched_resume.h"
#include "zn_resume_program.h"
#include "app/sam_collective_file_io.h"
#include "contracts/sha256_stream.h"
#include "contracts/strict_json.h"
#include "platform/mpi_native_tensor_runtime.h"
#include "platform/mpi_uint64_sequence_agreement.h"
#include "symmetry/zn_column_product.h"
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>

namespace sam::benchmark {
namespace {
using S=std::size_t;
using U=std::uint64_t;
using Shape=std::array<S,2>;
using Json=torus::Json;
using platform::ScalapackLocalMatrixLayout;
namespace fs=std::filesystem;
namespace route=platform::native_runtime;
using route::Add;
using route::Mul;
using route::Mpi;
using route::Phase;
using route::Require;

constexpr S kWordBytes=16;
constexpr S kMaxProgramBytes=16U<<20;
constexpr S kProgramFactor=128;
constexpr S kJsonFactor=32;
constexpr S kFixedMetadata=2U<<20;
static_assert(sizeof(double)==8&&std::numeric_limits<double>::is_iec559);

S Count(const Json& value){
  Require(value.is_number_integer(),"Zn resume integer field invalid");
  if(value.is_number_unsigned()){
    const U n=value.get<U>();
    Require(n<=std::numeric_limits<S>::max(),"Zn resume integer exceeds size_t");
    return static_cast<S>(n);
  }
  const auto n=value.get<std::int64_t>();
  Require(n>=0&&static_cast<U>(n)<=std::numeric_limits<S>::max(),"Zn resume integer out of range");
  return static_cast<S>(n);
}
std::vector<S> Counts(const Json& value,S length){
  Require(value.is_array()&&value.size()==length,"Zn resume integer array length differs");
  std::vector<S> result;result.reserve(length);
  for(const auto& item:value)result.push_back(Count(item));
  return result;
}
Shape Pair(const Json& value){
  Require(value.is_array()&&value.size()==2,"Zn resume integer pair invalid");
  return {Count(value[0]),Count(value[1])};
}
std::string RankName(S rank){
  std::ostringstream out;out.imbue(std::locale::classic());
  out<<"rank-"<<std::setw(6)<<std::setfill('0')<<rank;
  return out.str();
}
Sha256Digest Hash(const std::string& text){
  return ComputeSha256(reinterpret_cast<const std::uint8_t*>(text.data()),text.size());
}
Sha256Digest Digest(const Json& value){return ParseSha256Hex(value.get_ref<const std::string&>());}
Json Decode(const std::string& bytes){
  ParseStrictJson(bytes);
  return Json::parse(bytes);
}
void Agree(MPI_Comm comm,const std::string& value){
  bool same=false;
  Mpi(platform::detail::AllreduceUint64SequenceAgreement(comm,1,[&](S){return U(value.size());},&same));
  Require(same,"Zn resume input length differs across members");
  Mpi(platform::detail::AllreduceUint64SequenceAgreement(comm,value.size(),
      [&](S i){return U(static_cast<unsigned char>(value[i]));},&same));
  Require(same,"Zn resume input differs across members");
}
S RegularSize(const fs::path& path){
  Require(fs::is_regular_file(fs::symlink_status(path)),"Zn resume input file is missing or not regular");
  const auto size=fs::file_size(path);
  Require(size<=std::numeric_limits<S>::max()&&size<=U(std::numeric_limits<std::streamsize>::max()),
          "Zn resume file length is out of range");
  return static_cast<S>(size);
}
std::string ReadLocalText(const fs::path& path,S expected_size){
  Require(RegularSize(path)==expected_size,"Zn resume shard descriptor length differs");
  std::ifstream file(path,std::ios::binary);
  Require(static_cast<bool>(file),"Zn resume shard descriptor open failed");
  std::string text(expected_size,'\0');
  file.read(text.data(),static_cast<std::streamsize>(text.size()));
  Require(file&&file.peek()==std::char_traits<char>::eof()&&!file.bad(),"Zn resume shard descriptor changed during read");
  return text;
}
long double ParseWeight(const Json& value){
  const auto& text=value.get_ref<const std::string&>();
  Require(!text.empty()&&text.size()<=128,"Zn resume log retained weight invalid");
  std::istringstream input(text);input.imbue(std::locale::classic());
  long double result=0;input>>std::noskipws>>result;
  Require(input&&!input.bad()&&input.eof()&&std::isfinite(result),"Zn resume log retained weight invalid");
  return result;
}
void CheckBasis(const Json& doc,const symmetry::ZnColumnBasis& basis){
  Require(doc.at("schema")=="sam.zn_orbit_fourier.v1"&&Count(doc.at("rows"))==basis.rows()&&
      Count(doc.at("dimension"))==basis.dimension()&&doc.at("row_bit_order")=="row_r_is_bit_r_low_first"&&
      doc.at("translation")=="row_r_to_r_plus_1_mod_rows"&&
      doc.at("fourier_coefficient")=="exp(-2*pi*i*k*t/rows)/sqrt(period)"&&
      doc.at("translation_eigenvalue")=="exp(+2*pi*i*k/rows)"&&
      doc.at("entry_order")=="charge_then_ascending_orbit_representative","Zn resume orbit basis convention differs");
  const auto dims=Counts(doc.at("charge_sizes"),basis.rows());
  for(S q=0;q<basis.rows();++q)Require(dims[q]==basis.charge_size(q),"Zn resume physical charge sizes differ");
  const auto& table=doc.at("table");
  Require(Hash(table.dump())==Digest(doc.at("table_sha256")),"Zn resume basis table SHA-256 differs");
  const auto& orbits=table.at("orbits");const auto& entries=table.at("entries");
  Require(orbits.is_array()&&orbits.size()==basis.orbits().size()&&entries.is_array()&&
          entries.size()==basis.entries().size(),"Zn resume basis table shape differs");
  for(S i=0;i<orbits.size();++i){
    const auto& a=orbits[i];const auto& b=basis.orbits()[i];
    Require(a.at("representative")==b.representative&&a.at("period")==b.words.size()&&a.at("words")==b.words,
            "Zn resume translated orbit differs");
  }
  for(S i=0;i<entries.size();++i){
    const auto& a=entries[i];const auto& b=basis.entries()[i];
    Require(a.at("orbit")==b.orbit&&a.at("charge")==b.charge&&a.at("multiplicity")==b.multiplicity,
            "Zn resume basis charge ordering differs");
  }
}

struct Block {
  S site,block,tile;
  Shape shape;
  S received=0;
};
struct Shard {
  S metadata_bytes,payload_bytes;
  Sha256Digest hash;
};
struct Source {
  Shape grid{};
  std::vector<S> order,slot;
  std::vector<Shard> shards;
  bool checkpoint=false;
  Sha256Digest common_hash{};
  std::vector<symmetry::ZnTensorLayout> sites;
  std::vector<Block> blocks;
};

Source DecodeSource(const Json& manifest,const distributed::SwapProgram& target,
    const platform::NativeZnStateExportContext& context,platform::NativeZnSwapContinuation& output,
    S metadata_limit,bool checkpoint){
  const auto& spec=target.spec;
  const S at=output.next_operation-(output.measurement_pending?0:1);
  const auto& measurement=target.operations.at(at);
  const auto& boundary=output.measurement_pending?measurement.before:measurement.after;
  auto& state=output.state;
  Source source;
  source.checkpoint=checkpoint;
  const bool grouped=symmetry::ZnSwapUsesGroupedColumns(spec);
  Require((checkpoint||manifest.at("schema")== (grouped?"sam.zn_mps.grouped_final_state.v1":"sam.zn_mps.final_state.v1"))&&
          manifest.at("complete")==true,"Zn resume state schema differs from the authenticated route");
  source.common_hash=Digest(manifest.at("state_metadata_sha256"));
  const auto& canonical=manifest.at("state_metadata_canonical_json").get_ref<const std::string&>();
  Require(Hash(canonical)==source.common_hash,"Zn resume canonical metadata SHA-256 differs");
  const auto common=Decode(canonical);
  Require(common.is_object()&&common.size()+(checkpoint?7:5)==manifest.size(),"Zn resume manifest structure differs from metadata");
  for(auto it=common.begin();it!=common.end();++it)
    Require(manifest.at(it.key()).dump()==it.value().dump(),"Zn resume manifest disagrees with canonical metadata");
  const Json encoding={{"scalar","complex128"},{"byte_order","little"},{"components",{"real","imag"}},
      {"shard_order","local_column_major_without_padding"},{"tensor_row","left+dL*physical"}};
  const Json geometry={{"rows",spec.grid.rows},{"columns",spec.grid.columns},{"physical_boundaries","periodic_both_axes"},
      {"logical_site_mapping","(column-1)*rows+row"},{"mps_boundaries","open"}};
  Require(manifest.at("encoding")==encoding&&manifest.at("geometry")==geometry,
          "Zn resume encoding or physical geometry differs");
  const auto& policy=manifest.at("truncation_policy");
  Require(Count(policy.at("chi_max"))==spec.numerics.chi_max&&
          policy.at("trunc_tol").dump()==Json(spec.numerics.trunc_tol).dump()&&
          policy.at("reflection_partners")==context.reflection_partners&&
          policy.at("partner_rtol").dump()==Json(context.partner_rtol).dump()&&
          policy.at("partner_atol").dump()==Json(context.partner_atol).dump(),"Zn resume truncation policy differs");
  const auto& identity=manifest.at("provenance");
  if(checkpoint){
    const auto& metadata=identity.at("execution_metadata");
    const auto& commit=identity.at("source_commit").get_ref<const std::string&>();
    const auto& compiled=metadata.at("compiled_source_commit").get_ref<const std::string&>();
    Require(!commit.empty()&&commit.size()<=256&&compiled.size()==40&&
            compiled.find_first_not_of("0123456789abcdef")==std::string::npos&&
            compiled.find_first_not_of('0')!=std::string::npos&&
            Digest(identity.at("executable_sha256"))==Digest(metadata.at("actual_executable_sha256")),
            "Zn checkpoint source or executable provenance invalid");
    (void)Digest(identity.at("source_sha256"));
    Require(metadata.at("checkpoint_numerics")==context.execution_metadata.at("checkpoint_numerics"),
            "Zn checkpoint numerical contract differs");
    const auto& moments=manifest.at("runtime_moments");
    if(output.measurement_pending)Require(moments.is_null(),"Zn pending measurement has moments");
    else{
      Require(moments.is_object()&&moments.size()==4&&moments.at("norm2").is_number()&&
              moments.at("norm2").get<double>()>0,"Zn completed measurement moments invalid");
      for(const char* key:{"norm2","mz","mz2"})
        Require(moments.at(key).is_number()&&std::isfinite(moments.at(key).get<double>()),
                "Zn completed measurement moment nonfinite");
      const auto& residual=moments.at("imaginary_relative_residual");
      Require(residual.is_array()&&residual.size()==3,"Zn completed measurement residual shape invalid");
      for(const auto& value:residual)Require(value.is_number()&&std::isfinite(value.get<double>()),
              "Zn completed measurement residual invalid");
      output.saved_moments.emplace();
      auto& saved_moments=*output.saved_moments;
      saved_moments.norm2=moments.at("norm2").get<double>();saved_moments.mz=moments.at("mz").get<double>();
      saved_moments.mz2=moments.at("mz2").get<double>();
      saved_moments.imaginary_relative_residual=residual.get<std::array<double,3>>();
    }
  }else{
    Require(identity.at("source_commit")==context.source_commit&&
            Digest(identity.at("source_sha256"))==ParseSha256Hex(context.source_sha256)&&
            Digest(identity.at("executable_sha256"))==ParseSha256Hex(context.executable_sha256)&&
            identity.at("execution_metadata").at("matched_state_numerics")==context.execution_metadata.at("matched_state_numerics"),
            "Zn resume source, executable or numerical mode differs");
  }
  (void)Digest(identity.at("input_sha256"));
  const auto& saved=manifest.at("state");
  const bool groups_match=grouped?saved.at("column_groups")==boundary.columns:
      !saved.contains("column_groups")&&std::all_of(boundary.columns.begin(),boundary.columns.end(),
          [](const auto& group){return group.size()==1;});
  state.completed_steps=Count(saved.at("completed_steps"));
  state.center=Count(saved.at("center"));
  state.log_retained_weight_product=ParseWeight(saved.at("log_retained_weight_product"));
  state.columns=Counts(saved.at("physical_column_order"),spec.grid.columns);
  Require(Count(saved.at("completed_operation"))==at&&
          (!checkpoint||(at>0&&Count(saved.at("completed_evolution_operation"))==at-1&&state.completed_steps>0))&&
          state.completed_steps==measurement.step&&
          state.center==boundary.center&&groups_match&&
          Count(saved.at("total_charge"))==0&&saved.at("lambda_storage")=="absorbed_once_in_tensors"&&
          saved.at("normalization")=="stored_without_export_renormalization"&&
          saved.at("physical_global_scale")==Json({1.0,0.0})&&
          saved.at("retained_weight_semantics")=="diagnostic_only_never_fidelity_or_state_scale",
          "Zn resume completed boundary or state convention differs");
  const auto& distribution=manifest.at("distribution");
  source.grid=Pair(distribution.at("grid"));
  const S ranks=Mul(source.grid[0],source.grid[1]);
  Require(ranks&&ranks<=INT_MAX&&ranks==Count(distribution.at("communicator_size"))&&
          Pair(distribution.at("source_coordinates"))==Shape{0,0},"Zn resume source grid invalid");
  source.order=Counts(distribution.at("rank_order"),ranks);
  // Validate/invert the permutation once rather than rematerializing all
  // ranks' local layouts for every block in every source shard.
  source.slot.assign(ranks,ranks);
  for(S slot=0;slot<ranks;++slot){
    const S rank=source.order[slot];
    Require(rank<ranks&&source.slot[rank]==ranks,"Zn resume source rank order is not a permutation");
    source.slot[rank]=slot;
  }

  const symmetry::ZnColumnBasis basis(spec.grid.rows);
  CheckBasis(manifest.at("basis"),basis);
  const auto physical=symmetry::ZnChargeSpace::Physical(basis);
  const auto& bonds=manifest.at("bonds");
  const auto& sites=manifest.at("sites");
  Require(bonds.is_array()&&bonds.size()==boundary.columns.size()+1&&sites.is_array()&&
          sites.size()==boundary.columns.size(),"Zn resume site or bond count differs");
  std::vector<symmetry::ZnChargeSpace> bond_spaces;bond_spaces.reserve(bonds.size());
  for(S i=0;i<bonds.size();++i){
    bond_spaces.emplace_back(Counts(bonds[i],basis.rows()));
    Require(bond_spaces.back().dimension()<=boundary.bond_bounds[i],"Zn resume bond exceeds authenticated bound");
  }
  Require(bond_spaces.front().dimension()==1&&bond_spaces.front().multiplicity(0)==1&&
          bond_spaces.back().dimension()==1&&bond_spaces.back().multiplicity(0)==1,"Zn resume total charge boundary differs");
  S column_offset=0,total=0;
  source.sites.reserve(sites.size());
  for(S i=0;i<sites.size();++i){
    const auto& group=boundary.columns[i];
    const bool columns_match=grouped?!sites[i].contains("column")&&sites[i].at("columns")==group:
        group.size()==1&&!sites[i].contains("columns")&&Count(sites[i].at("column"))==group.front();
    Require(group.size()<=state.columns.size()-column_offset&&Count(sites[i].at("site"))==i&&
            columns_match&&std::equal(group.begin(),group.end(),state.columns.begin()+column_offset),
            "Zn resume physical column order differs");
    column_offset+=group.size();
    source.sites.emplace_back(bond_spaces[i],symmetry::ZnColumnProduct(physical,group.size()).space(),bond_spaces[i+1]);
    const auto& layout=source.sites.back();
    const auto& blocks=sites[i].at("blocks");
    Require(blocks.is_array()&&blocks.size()==layout.blocks().size()&&!blocks.empty(),"Zn resume charge-block count differs");
    for(S j=0;j<blocks.size();++j){
      const auto& block=layout.blocks()[j];const auto& doc=blocks[j];
      const Shape shape{Mul(block.left_size,block.physical_size),block.right_size};
      const S tile=Count(doc.at("tile"));
      Require(Count(doc.at("block"))==j&&tile&&tile<=INT_MAX&&Pair(doc.at("global_shape"))==shape&&
              shape[0]<=INT_MAX&&shape[1]<=INT_MAX&&
              Counts(doc.at("charges"),3)==std::vector<S>{block.left_charge,block.physical_charge,block.right_charge}&&
              Counts(doc.at("dimensions"),3)==std::vector<S>{block.left_size,block.physical_size,block.right_size},
              "Zn resume charge-block geometry differs");
      source.blocks.push_back({i,j,tile,shape});
      total=Add(total,Mul(block.elements,kWordBytes));
    }
  }
  Require(column_offset==state.columns.size(),"Zn resume physical column order is incomplete");
  const auto& shards=manifest.at("shards");
  Require(shards.is_array()&&shards.size()==ranks,"Zn resume source shard count differs");
  source.shards.reserve(ranks);
  S declared=0;
  for(S r=0;r<ranks;++r){
    const auto& doc=shards[r];const S bytes=Count(doc.at("bytes")),payload=Count(doc.at("payload_bytes"));
    Require(Count(doc.at("rank"))==r&&doc.at("path")==RankName(r)+"/shard.json"&&
            bytes&&bytes<=metadata_limit&&payload%kWordBytes==0&&payload<=std::numeric_limits<U>::max()/8,
            "Zn resume shard receipt invalid");
    source.shards.push_back({bytes,payload,Digest(doc.at("sha256"))});
    declared=Add(declared,payload);
  }
  Require(declared==total&&declared==Count(manifest.at("payload_bytes")),"Zn resume manifest payload total differs");
  return source;
}

class ShardReader {
 public:
  ShardReader(const Source& source,S rank,const fs::path& root){
    const auto& receipt=source.shards.at(rank);
    const auto dir=root/RankName(rank);
    Require(fs::is_directory(fs::symlink_status(dir)),"Zn resume shard directory is missing or not regular");
    const auto text=ReadLocalText(dir/"shard.json",receipt.metadata_bytes);
    Require(Hash(text)==receipt.hash,"Zn resume shard descriptor SHA-256 differs");
    const auto doc=Decode(text);
    const auto& payload=doc.at("payload");
    Require(doc.at("schema")== (source.checkpoint?"sam.zn_mps.checkpoint.shard.v2":"sam.zn_mps.final_state.shard.v1")&&
            Count(doc.at("rank"))==rank&&Pair(doc.at("grid"))==source.grid&&
            (source.checkpoint||Counts(doc.at("rank_order"),source.order.size())==source.order)&&
            Digest(doc.at("state_metadata_sha256"))==source.common_hash&&payload.at("path")=="payload.bin"&&
            Count(payload.at("bytes"))==receipt.payload_bytes,"Zn resume shard metadata differs");
    expected_hash_=Digest(payload.at("sha256"));
    const auto& blocks=doc.at("blocks");
    Require(blocks.is_array()&&blocks.size()==source.blocks.size(),"Zn resume shard block list differs");
    layouts.reserve(blocks.size());
    const S slot=source.slot.at(rank);
    Require(Pair(doc.at("process_coordinates"))==Shape{slot/source.grid[1],slot%source.grid[1]},
            "Zn resume shard process coordinates differ");
    S offset=0;
    for(S i=0;i<blocks.size();++i){
      const auto& a=blocks[i];const auto& b=source.blocks[i];
      const auto local=platform::BuildScalapackLocalMatrixLayoutAtSlot(b.shape,source.grid,{b.tile,b.tile},slot);
      const S bytes=Mul(local.local_elements,kWordBytes);
      Require(Count(a.at("site"))==b.site&&Count(a.at("block"))==b.block&&Pair(a.at("global_shape"))==b.shape&&
              Count(a.at("tile"))==b.tile&&Count(a.at("local_rows"))==local.local_rows&&
              Count(a.at("local_columns"))==local.local_columns&&Count(a.at("byte_offset"))==offset&&
              Count(a.at("byte_count"))==bytes,
              "Zn resume shard block coordinates or byte range differ");
      layouts.push_back(local);
      offset=Add(offset,bytes);
    }
    Require(offset==receipt.payload_bytes&&RegularSize(dir/"payload.bin")==offset,"Zn resume shard payload length differs");
    stream_.open(dir/"payload.bin",std::ios::binary);
    Require(static_cast<bool>(stream_),"Zn resume shard payload open failed");
  }
  void Read(std::uint8_t* out,S bytes){
    stream_.read(reinterpret_cast<char*>(out),static_cast<std::streamsize>(bytes));
    Require(static_cast<bool>(stream_),"Zn resume shard payload short read");
    hash_.Update(out,bytes);
  }
  void Finish(){
    Require(stream_.peek()==std::char_traits<char>::eof()&&!stream_.bad(),"Zn resume shard payload changed during read");
    Require(hash_.Final()==expected_hash_,"Zn resume shard payload SHA-256 differs");
  }
  std::vector<ScalapackLocalMatrixLayout> layouts;
 private:
  std::ifstream stream_;
  sam::detail::Sha256State hash_;
  Sha256Digest expected_hash_{};
};

double Double(const std::uint8_t* bytes){
  U bits=0;for(S i=0;i<8;++i)bits|=U(bytes[i])<<(8*i);
  double value=0;std::memcpy(&value,&bits,sizeof(value));
  Require(std::isfinite(value),"Zn resume shard contains a nonfinite tensor value");
  return value;
}
S Global(S local,S tile,S grid,S process){return (local/tile*grid+process)*tile+local%tile;}
S Local(S global,S tile,S grid){return (global/tile/grid)*tile+global%tile;}

void StreamShards(const platform::ScalapackNativeGemm& target,const ZnMatchedResumeRequest& request,
    Source& source,platform::NativeZnSwapState& state){
  const auto comm=target.borrowed_communicator();
  const S ranks=target.logical_size(),rank=target.logical_rank(),frame=request.io_frame_elements;
  std::optional<local::MemoryReservation> frame_lease;
  std::vector<std::uint8_t> bytes;
  Phase(comm,[&]{
    frame_lease.emplace(target.ledger()->ReserveWorkspace(Mul(frame,kWordBytes)));
    bytes.resize(Mul(frame,kWordBytes));
    Require(bytes.capacity()<=frame_lease->bytes(),"Zn resume read frame exceeds its admission");
  });
  for(S first=0;first<source.shards.size();first=Add(first,ranks)){
    std::optional<ShardReader> reader;
    Phase(comm,[&]{if(rank<source.shards.size()-first)reader.emplace(source,first+rank,request.state_root);});
    for(S i=0;i<source.blocks.size();++i){
      auto& block=source.blocks[i];const auto& view=state.tensors[block.site].blocks[block.block].matrix;
      const auto input=reader?reader->layouts[i]:ScalapackLocalMatrixLayout{};
      U maximum=input.local_elements;
      Mpi(MPI_Allreduce(MPI_IN_PLACE,&maximum,1,MPI_UINT64_T,MPI_MAX,comm));
      if(!maximum)continue;
      std::vector<ScalapackLocalMatrixLayout> targets;
      Phase(comm,[&]{
        targets=platform::BuildScalapackLocalMatrixLayouts(block.shape,target.grid(),{view.tile,view.tile},target.rank_order());
        Require(view.leading_dimension==targets[rank].leading_dimension,"Zn resume target layout leading dimension differs");
      });
      for(S offset=0;offset<maximum;offset+=std::min<U>(frame,maximum-offset)){
        const S count=offset<input.local_elements?std::min(frame,input.local_elements-offset):0;
        Phase(comm,[&]{if(count)reader->Read(bytes.data(),Mul(count,kWordBytes));});
        const auto read=[&](S j){
          const S at=offset+j;
          const S row=Global(at%input.local_rows,block.tile,source.grid[0],input.process_row);
          const S col=Global(at/input.local_rows,block.tile,source.grid[1],input.process_column);
          Require(row<block.shape[0]&&col<block.shape[1],"Zn resume source coordinate invalid");
          return route::Entry{row+block.shape[0]*col,{Double(bytes.data()+kWordBytes*j),Double(bytes.data()+kWordBytes*j+8)}};
        };
        const auto destination=[&](S index){
          const S row=index%block.shape[0],col=index/block.shape[0],tile=view.tile;
          const auto grid=target.grid();
          const S slot=(row/tile%grid[0])*grid[1]+col/tile%grid[1];
          const S owner=target.rank_order()[slot];
          return std::pair<S,S>{owner,Local(row,tile,grid[0])+targets[owner].leading_dimension*Local(col,tile,grid[1])};
        };
        const auto write=[&](S index,platform::ScalapackComplex128 value){
          const auto& layout=targets[rank];
          Require(index<view.storage_elements&&index%layout.leading_dimension<layout.local_rows&&
                  block.received<layout.local_elements,"Zn resume target coordinate or coverage invalid");
          view.data[index]=value;
          ++block.received;
        };
        route::Route(comm,target.ledger(),count,frame,read,destination,write);
      }
    }
    Phase(comm,[&]{if(reader)reader->Finish();});
  }
  Phase(comm,[&]{
    for(const auto& block:source.blocks){
      const auto& view=state.tensors[block.site].blocks[block.block].matrix;
      Require(block.received==target.LocalLayout(block.shape,view.tile).local_elements,"Zn resume target coverage incomplete");
    }
  });
}
} // namespace

namespace {
Json EnvironmentValue(const char* key){
  const char* value=std::getenv(key);
  Require(!value||std::char_traits<char>::length(value)<=128,"Zn resume numerical policy value too long");
  return value?Json(value):Json(nullptr);
}
}
torus::Json ZnMatchedNumericsPolicy(){
  Json result=Json::object();
  for(const char* key:{"SAM_ZN_BOUNDARY_CERT","SAM_ZN_OWNER_SVD","SAM_ZN_PARTIAL_SVD",
                       "SAM_ZN_SELECTIVE_SVD","SAM_ZN_SVD_BOUNDARY_REFINE","SAM_ZN_SVD_BOUNDED_RETRY",
                       "SAM_ZN_SVD_CHECKED_NO_FALLBACK","SAM_ZN_SVD_COMPACT_WIDTH","SAM_ZN_SVD_CUTOFF_MILLI",
                       "SAM_ZN_SVD_EARLY_EXIT","SAM_ZN_SVD_REUSE","SAM_LOCAL_CORE_SVD"})
    result[key]=EnvironmentValue(key);
  return result;
}

torus::Json ZnCheckpointNumericsPolicy(){
  auto settings=ZnMatchedNumericsPolicy();
  for(const char* key:{"SAM_ZN_SVD_STATE_DISTANCE_TOL","SAM_ZN_SVD_CLUSTER_GAP_MULTIPLIER",
                       "SAM_ZN_SVD_ORIENTATION","SAM_ZN_SVD_THIN_DIRECT","SAM_ZN_SPLIT_FROM_GROUP",
                       "SAM_ZN_SPLIT_DIRECT","SAM_ZN_FUSE_SWAP_SVD","SAM_ZN_MERGE_CUT_HANDOFF"})
    settings[key]=EnvironmentValue(key);
  return {{"schema","sam.zn_swap.numerical_contract.v1"},{"settings",std::move(settings)}};
}

std::size_t ZnResumeMaxFrameElements(std::size_t target_ranks){
  Require(target_ranks>0,"Zn resume requires a nonempty target communicator");
  return std::size_t(INT_MAX)/Mul(target_ranks,sizeof(route::Entry));
}

platform::NativeZnSwapContinuation ReadZnMatchedState(const platform::ScalapackNativeGemm& target,
    const distributed::SwapProgram& program,const platform::NativeZnStateExportContext& context,
    const ZnMatchedResumeRequest& request,S tile){
  const auto comm=target.borrowed_communicator();
  std::optional<local::MemoryReservation> admission;
  std::string manifest_path,program_path,marker_path,identity;
  Sha256Digest manifest_hash{};
  Phase(comm,[&]{
    Require(!request.state_root.empty()&&!request.program_path.empty()&&tile&&tile<=INT_MAX&&
            request.metadata_budget_bytes>kFixedMetadata&&request.io_frame_elements&&
            target.ledger()->available_headroom().available_total_bytes.has_value(),"Zn resume limits or paths invalid");
    route::Int(Mul(Mul(request.io_frame_elements,target.logical_size()),sizeof(route::Entry)));
    admission.emplace(target.ledger()->ReserveWorkspace(request.metadata_budget_bytes));
    manifest_hash=ParseSha256Hex(request.manifest_sha256);
    manifest_path=(request.state_root/"manifest.json").string();program_path=request.program_path.string();
    marker_path=(request.state_root/"COMPLETE.json").string();
    identity=Json({manifest_path,program_path,Sha256Hex(manifest_hash),request.metadata_budget_bytes,
                  request.io_frame_elements,tile,program.fingerprint,context.source_commit,context.source_sha256,
                  context.executable_sha256,context.reflection_partners,context.partner_rtol,context.partner_atol,
                  context.execution_metadata}).dump();
    if(target.logical_rank()==0){
      Require(fs::is_directory(fs::symlink_status(request.state_root)),"Zn resume state root is missing or not regular");
      (void)RegularSize(manifest_path);(void)RegularSize(program_path);
    }
  });
  Agree(comm,identity);
  platform::NativeZnSwapContinuation result;
  Source source;
  {
    const S budget=request.metadata_budget_bytes-kFixedMetadata;
    const auto manifest_bytes=app::ReadAgreedProductTextFile(comm,manifest_path,nullptr,budget/kJsonFactor);
    const S manifest_charge=Mul(manifest_bytes.size(),kJsonFactor);
    Json manifest;
    bool checkpoint=false;
    Phase(comm,[&]{
      Require(Hash(manifest_bytes)==manifest_hash,"Zn resume manifest SHA-256 differs");
      manifest=Decode(manifest_bytes);
      checkpoint=manifest.at("schema")=="sam.zn_mps.checkpoint.v2";
      if(checkpoint&&target.logical_rank()==0)
        Require(RegularSize(marker_path)<=4096,"Zn checkpoint COMPLETE marker exceeds the admission");
    });
    if(checkpoint){
      const auto marker=app::ReadAgreedProductTextFile(comm,marker_path,nullptr,4096);
      Phase(comm,[&]{
        const auto complete=Decode(marker);
        Require(complete.is_object()&&complete.size()==2&&complete.at("schema")=="sam.zn_mps.checkpoint.complete.v2"&&
                Digest(complete.at("manifest_sha256"))==manifest_hash,"Zn checkpoint COMPLETE marker does not authenticate manifest");
      });
    }
    const auto original_bytes=app::ReadAgreedProductTextFile(comm,program_path,nullptr,
        std::min(kMaxProgramBytes,(budget-manifest_charge)/kProgramFactor));
    Phase(comm,[&]{
      const auto& provenance=manifest.at("provenance");
      Require(Hash(original_bytes)==Digest(provenance.at("program_sha256")),"Zn resume original program SHA-256 differs");
      const auto original=distributed::ParseAuthenticatedSwapProgram(Decode(original_bytes));
      Require(original.fingerprint==provenance.at("program_fingerprint"),"Zn resume original program fingerprint differs");
      if(checkpoint){
        const S prefix=Add(Count(manifest.at("state").at("completed_operation")),1);
        const auto& measured=manifest.at("measurement_completed");
        Require(measured.is_boolean(),"Zn checkpoint measurement completion invalid");
        result.measurement_pending=!measured.get<bool>();
        result.next_operation=ValidateZnResumeProgramPrefix(original,program,prefix)-(result.measurement_pending?1:0);
      }else result.next_operation=ValidateZnResumeProgramPrefix(original,program);
      source=DecodeSource(manifest,program,context,result,budget/kJsonFactor,checkpoint);
      if(checkpoint){
        result.source_checkpoint.emplace();
        auto& receipt=*result.source_checkpoint;
        receipt.manifest_path=manifest_path;receipt.manifest_sha256=Sha256Hex(manifest_hash);
        receipt.shard_count=source.shards.size();receipt.payload_bytes=Count(manifest.at("payload_bytes"));
        platform::ReadZnCheckpointRetention(manifest,receipt);
      }
      const S ranks=std::max(source.order.size(),target.logical_size());
      const S geometry=local::CheckedAdd({Mul(ranks,256),Mul(source.blocks.size(),512),
          Mul(local::CheckedPowerOfTwo(program.spec.grid.rows),4096)});
      const auto largest=std::max_element(source.shards.begin(),source.shards.end(),
          [](const Shard& a,const Shard& b){return a.metadata_bytes<b.metadata_bytes;});
      Require(Add(geometry,Mul(largest->metadata_bytes,kJsonFactor))<=budget,
              "Zn resume shard metadata exceeds workspace admission");
      auto& state=result.state;
      const S columns=program.spec.grid.columns;
      state.metadata_lease=std::make_shared<local::MemoryReservation>(
          target.ledger()->ReserveResident(Mul(columns,sizeof(platform::NativeZnTensor)+sizeof(S))));
      state.tensors.reserve(columns);state.columns.reserve(columns);
    });
  }
  for(const auto& layout:source.sites)
    result.state.tensors.push_back(platform::AllocateScalapackZnTensor(target,layout,tile));
  StreamShards(target,request,source,result.state);
  return result;
}
} // namespace sam::benchmark
