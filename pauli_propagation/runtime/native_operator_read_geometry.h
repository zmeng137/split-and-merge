#ifndef SAM_MPO_MEASUREMENT_NATIVE_OPERATOR_READ_GEOMETRY_H_
#define SAM_MPO_MEASUREMENT_NATIVE_OPERATOR_READ_GEOMETRY_H_
#include "native_operator_directory.h"
#include "native_panel_geometry.h"
#include "local/local_errors.h"
#include <algorithm>
namespace sam::mpo_measurement::artifact {
inline Size ReaderWave(Size remaining,Size consumers){return std::min({remaining,consumers,kEntriesPerPage});}
inline LocalGeometry ProducerGeometry(const NumericalManifest& m,Size i,Size rank){
  const auto& s=m.spins.at(i);
  return {{2*s.right_dim,2*s.left_dim},s.tile,m.grid,m.inverse.at(rank)};
}
inline Size ReaderEntries(const NumericalManifest& m,Size i,Size rank,Size peers){
  Size largest=0;
  for(Size end=m.order.size();end;){
    const Size wave=ReaderWave(end,peers);
    if(rank<wave)largest=std::max(largest,ProducerGeometry(m,i,end-1-rank).Elements());
    end-=wave;
  }
  return std::min(largest,m.chunk_elements);
}
// The flattened index encodes a canonical column-major G position. Allocation,
// shape, tile, both permutations and all shape products are checked before
// Route. Only genuine owned rows have ordinals, even on a padded destination.
struct DestinationMap {
  Shape shape,grid;
  Size tile;
  const std::vector<Size>& order;
  std::pair<Size,Size> operator()(Size index)const {
    const Size row=index%shape[0],col=index/shape[0];
    const Size rb=row/tile,cb=col/tile,pr=rb%grid[0],pc=cb%grid[1];
    const Size i=rb/grid[0]*tile+row%tile,j=cb/grid[1]*tile+col%tile;
    const Size rows=panel::OwnedPrefix(shape[0],tile,grid[0],pr);
    return {order[pr*grid[1]+pc],j*rows+i};
  }
};
struct VerifiedChunk {
  const LocalGeometry* geometry=nullptr;
  const std::uint8_t* bytes=nullptr;
  Size first=0,count=0;
  Shape Coordinate(Size at)const{return geometry->Global(first+at);}
  std::complex<double> Value(Size at)const{return Decode(bytes+16*at);}
};
class ShardReader {
 public:
  ShardReader(int fd,const NumericalManifest& m,Size i,Size producer,Sha256Digest head,ReadStatistics& stats)
      :span_(m.Shard(i,producer)),geometry_(ProducerGeometry(m,i,producer)),
       values_(fd,Kind::Values,producer,Access::Read),index_(fd,Kind::Chunks,producer,Access::Read),
       chunk_(m.chunk_elements),remaining_(ChunkCount(geometry_.Elements(),chunk_)),
       pages_(index_,span_.index_offset,remaining_,head,stats),stats_(stats){}
  Size remaining()const{return remaining_;}
  VerifiedChunk Next(std::vector<std::uint8_t>& scratch){
    if(!remaining_)throw local::LocalInputError("physical MPO file chunk cursor exhausted");
    const auto ordinal=--remaining_;
    const auto count=ReadChunk(values_,span_.payload_offset,geometry_.Elements(),chunk_,ordinal,
                               pages_.Next(),scratch.data(),scratch.size(),stats_);
    return {&geometry_,scratch.data(),local::CheckedMultiply({ordinal,chunk_}),count};
  }
  void Finish(){
    if(remaining_)throw local::LocalInputError("physical MPO shard verification incomplete");
    values_.Finish(span_.payload_length);index_.Finish(span_.index_length);
  }
 private:
  ShardExtent span_;
  LocalGeometry geometry_;
  ShardFile values_,index_;
  Size chunk_,remaining_;
  ReverseIndex pages_;
  ReadStatistics& stats_;
};
}
#endif
