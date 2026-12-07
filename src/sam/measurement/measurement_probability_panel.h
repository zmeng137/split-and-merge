#ifndef SAM_PLATFORM_MEASUREMENT_PROBABILITY_PANEL_H_
#define SAM_PLATFORM_MEASUREMENT_PROBABILITY_PANEL_H_
#include "core/local_errors.h"
#include "linalg/memory_budget.h"
#include <algorithm>
#include <array>
#include <climits>
#include <vector>

namespace sam::platform {
// Reusable, payload-free plan from a block-cyclic GEMM matrix to CDF rows.
// Sender packs columns then increasing rows within each destination. Receiver
// addresses that ordering directly, consuming physical columns in order.
// Counts are doubles, not bytes. No per-element coordinate crosses MPI.
class MeasurementProbabilityPanel {
  using S=std::size_t;
  S world_,rank_,tile_,columns_,source_rows_,source_columns_,target_rows_;
  std::array<S,2> grid_;
  std::vector<S> send_rows_,receive_rows_,send_owner_,send_position_,receive_owner_,receive_position_;
  static S Mul(S a,S b){return local::CheckedMultiply({a,b});}
  static S Add(S a,S b){return local::CheckedAdd({a,b});}
  static void Need(bool ok,const char* message){if(!ok)throw local::LocalInputError(message);}
  static int Int(S n){Need(n<=INT_MAX,"probability panel exceeds MPI count bound");return static_cast<int>(n);}
 public:
  std::vector<int> send_counts,receive_counts,send_offsets,receive_offsets;
  static S Count(S n,S tile,S coordinate,S processes){
    const S blocks=n/tile,tail=n%tile;
    return (blocks/processes+(coordinate<blocks%processes))*tile+(coordinate==blocks%processes?tail:0);
  }
  // Charge before construction. Includes every vector's exact requested size.
  static S MetadataBytes(S rows,S world){
    return Add(sizeof(MeasurementProbabilityPanel),Add(Mul(world,4*sizeof(int)+2*sizeof(S)),Mul(rows,4*sizeof(S))));
  }
  MeasurementProbabilityPanel(S rows,S columns,std::array<S,2> grid,S tile,
                              S target_tile,S rank)
      :world_(Mul(grid[0],grid[1])),rank_(rank),tile_(tile),
       columns_(columns),source_rows_(0),source_columns_(0),target_rows_(0),grid_(grid){
    Need(rows&&columns&&grid[0]&&grid[1]&&tile&&target_tile&&rank<world_,"probability panel geometry invalid");
    // This also bounds all MPI displacements without unchecked intermediate sums.
    Int(Mul(rows,columns));
    Mul(tile,grid[0]);Mul(tile,grid[1]);Mul(target_tile,world_);
    source_rows_=Count(rows,tile,rank/grid[1],grid[0]);
    source_columns_=Count(columns,tile,rank%grid[1],grid[1]);
    target_rows_=Count(rows,target_tile,rank,world_);
    send_rows_.resize(world_);receive_rows_.resize(grid[0]);
    send_owner_.resize(source_rows_);send_position_.resize(source_rows_);
    receive_owner_.resize(target_rows_);receive_position_.resize(target_rows_);
    send_counts.resize(world_);receive_counts.resize(world_);send_offsets.resize(world_);receive_offsets.resize(world_);
    for(S i=0;i<source_rows_;++i){
      const S row=(i/tile*grid[0]+rank/grid[1])*tile+i%tile;
      const S owner=row/target_tile%world_;
      send_owner_[i]=owner;send_position_[i]=send_rows_[owner]++;
    }
    for(S i=0;i<target_rows_;++i){
      const S row=(i/target_tile*world_+rank)*target_tile+i%target_tile;
      const S owner=row/tile%grid[0];
      receive_owner_[i]=owner;receive_position_[i]=receive_rows_[owner]++;
    }
    S sent=0,received=0;
    for(S peer=0;peer<world_;++peer){
      send_offsets[peer]=Int(sent);receive_offsets[peer]=Int(received);
      send_counts[peer]=Int(Mul(send_rows_[peer],source_columns_));
      receive_counts[peer]=Int(Mul(receive_rows_[peer/grid[1]],Count(columns,tile,peer%grid[1],grid[1])));
      sent=Add(sent,S(send_counts[peer]));received=Add(received,S(receive_counts[peer]));
    }
    Need(sent==Mul(source_rows_,source_columns_)&&received==Mul(target_rows_,columns),"probability panel ownership incomplete");
  }
  S send_size()const noexcept{return source_rows_*source_columns_;}
  S receive_size()const noexcept{return target_rows_*columns_;}
  S local_source_rows()const noexcept{return source_rows_;}
  S local_source_columns()const noexcept{return source_columns_;}
  S local_target_rows()const noexcept{return target_rows_;}
  S remote_values()const noexcept{return send_size()-S(send_counts[rank_]);}
  S PackIndex(S row,S column)const noexcept{
    const S owner=send_owner_[row];
    return S(send_offsets[owner])+column*send_rows_[owner]+send_position_[row];
  }
  S ReceiveIndex(S row,S column)const noexcept{
    const S pr=receive_owner_[row],pc=column/tile_%grid_[1];
    const S local_column=column/(tile_*grid_[1])*tile_+column%tile_;
    return S(receive_offsets[pr*grid_[1]+pc])+local_column*receive_rows_[pr]+receive_position_[row];
  }
};
}
#endif
