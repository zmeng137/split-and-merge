#ifndef SAM_PLATFORM_SWAP_MOMENT_GEOMETRY_H_
#define SAM_PLATFORM_SWAP_MOMENT_GEOMETRY_H_
#include "mps/native/mpi_native_tensor_runtime.h"
namespace sam::platform::moment_geometry {
using native_runtime::S;using native_runtime::Add;using native_runtime::Mul;using native_runtime::Require;
// Exact block-cyclic range count, including non-tile-aligned submatrix origins.
inline S Prefix(S n,S tile,S processes,S coordinate){
  Require(tile&&processes&&coordinate<processes,"moment geometry axis invalid");
  const S tiles=n/tile,cycles=tiles/processes,remainder=tiles%processes;
  return Add(Mul(cycles,tile),coordinate<remainder?tile:coordinate==remainder?n%tile:0);
}
inline S Range(S start,S count,S tile,S processes,S coordinate){return Prefix(Add(start,count),tile,processes,coordinate)-Prefix(start,tile,processes,coordinate);}
struct GemmLoad {
  std::array<S,3> mnk{};
  S output_owners=0,max_output_elements=0,max_left_elements=0,max_right_elements=0;
  long double heuristic=0;
};
inline GemmLoad Load(std::array<S,2> grid,S tile,S m,S n,S k,bool adjoint,S input_row_start=0,S output_column_start=0){
  Require(grid[0]&&grid[1]&&tile,"moment geometry grid invalid");GemmLoad result;result.mnk={m,n,k};
  for(S row=0;row<grid[0];++row)for(S col=0;col<grid[1];++col){
    const S c=Mul(Range(0,m,tile,grid[0],row),Range(output_column_start,n,tile,grid[1],col));
    const S a=adjoint?Mul(Range(0,k,tile,grid[0],row),Range(0,m,tile,grid[1],col)):Mul(Range(input_row_start,m,tile,grid[0],row),Range(0,k,tile,grid[1],col));
    const S b=Mul(Range(0,k,tile,grid[0],row),Range(0,n,tile,grid[1],col));
    result.output_owners+=c!=0;result.max_output_elements=std::max(result.max_output_elements,c);result.max_left_elements=std::max(result.max_left_elements,a);result.max_right_elements=std::max(result.max_right_elements,b);
  }
  // A geometry heuristic, NOT an exact ScaLAPACK work/timing model. Include
  // operand distribution (not just C owners), especially CN with long K and
  // small M/N. Vendor MPI, redistribution and kernel scheduling are unobserved.
  result.heuristic=static_cast<long double>(result.max_output_elements)*k+static_cast<long double>(result.max_left_elements)*n+static_cast<long double>(result.max_right_elements)*m;
  return result;
}
struct BlockLoad {GemmLoad opening,closing;long double heuristic=0;};
inline BlockLoad LoadBlock(std::array<S,2> grid,S tile,S in,S out,S physical,S panel,bool first,S input_start,S output_start,bool compact=false){
  Require(in&&out&&physical&&panel&&panel<=physical&&input_start<=1&&output_start<=1,"moment geometry dimensions invalid");
  BlockLoad result;
  const auto one=[&](S p){BlockLoad load;
    // Default retains the established selection heuristic. Explicit compact
    // mode describes realized storage without changing the selected grid.
    if(!first)load.opening=Load(grid,tile,Mul(3-input_start,in),Mul(p,out),in,false,compact?0:Mul(input_start,in));
    load.closing=Load(grid,tile,out,Mul(3-output_start,out),Mul(p,in),true,0,compact?0:Mul(output_start,out));
    load.heuristic=load.opening.heuristic+load.closing.heuristic;return load;};
  result=one(panel);result.heuristic*=physical/panel;if(physical%panel)result.heuristic+=one(physical%panel).heuristic;return result;
}
// Selection-only compatibility with the former three-channel environment.
// No ledger mutation or reservation: actual allocation keeps the saved bytes.
inline bool FitsSelectionHeadroom(const local::MemoryHeadroom& h,S resident,S workspace,S total,S saved){
  return saved<=h.available_resident_bytes&&resident<=h.available_resident_bytes-saved&&workspace<=h.available_workspace_bytes&&
    (!h.available_total_bytes||(saved<=*h.available_total_bytes&&total<=*h.available_total_bytes-saved));
}
}
#endif
