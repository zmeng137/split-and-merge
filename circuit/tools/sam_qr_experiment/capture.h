#pragma once
// Injected only into an isolated benchmark build, immediately before consuming QR.
#include "platform/scalapack_native_gemm.h"
#include "contracts/sha256.h"
#include <json.hpp>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <climits>
#include <cstdlib>

namespace sam_qr_capture {
inline void Check(bool ok,const char* message,MPI_Comm comm){
  if(!ok){std::fprintf(stderr,"QR_CAPTURE: %s\n",message);MPI_Abort(comm,91);std::abort();}
}
inline void Capture(const sam::platform::ScalapackNativeGemm& s,
    const sam::platform::NativeGemmMatrixView& a,std::size_t invocation,
    std::size_t step,std::size_t first,std::size_t last,const char* phase){
  const auto* root=std::getenv("SAM_QR_CAPTURE_ROOT");
  if(!root||!*root||(step!=first&&step+1!=last))return;
  const auto comm=s.borrowed_communicator();
  Check(a.origin[0]==0&&a.origin[1]==0&&a.shape==a.global_shape,"only complete matrices supported",comm);
  auto layout=s.LocalLayout(a.global_shape,a.tile);
  const std::size_t count=layout.local_rows*layout.local_columns;
  Check(count<=INT_MAX&&a.shape[0]<=INT_MAX&&a.shape[1]<=INT_MAX,"LP64 size overflow",comm);
  std::ostringstream name;name<<"inv-"<<std::setw(3)<<std::setfill('0')<<invocation
    <<"-step-"<<std::setw(2)<<step<<'-'<<phase;
  const auto path=std::filesystem::path(root)/(name.str()+".bin");
  std::vector<sam::platform::ScalapackComplex128> packed(std::max<std::size_t>(1,count));
  for(std::size_t j=0;j<layout.local_columns;++j)for(std::size_t i=0;i<layout.local_rows;++i)
    packed[j*layout.local_rows+i]=a.data[j*a.leading_dimension+i];
  const auto mpi=[&](int rc){Check(rc==MPI_SUCCESS,"MPI IO failed",comm);};
  MPI_Datatype scalar,filetype;
  mpi(MPI_Type_contiguous(2,MPI_DOUBLE,&scalar));mpi(MPI_Type_commit(&scalar));
  int sizes[2]{int(a.shape[1]),int(a.shape[0])};
  int dist[2]{MPI_DISTRIBUTE_CYCLIC,MPI_DISTRIBUTE_CYCLIC};
  int blocks[2]{int(a.tile),int(a.tile)},grid[2]{int(s.grid()[1]),int(s.grid()[0])};
  const int virtual_rank=int(layout.process_column*s.grid()[0]+layout.process_row);
  mpi(MPI_Type_create_darray(int(s.logical_size()),virtual_rank,2,sizes,dist,blocks,grid,MPI_ORDER_C,scalar,&filetype));
  mpi(MPI_Type_commit(&filetype));MPI_File file;
  mpi(MPI_File_open(comm,path.c_str(),MPI_MODE_WRONLY|MPI_MODE_CREATE|MPI_MODE_EXCL,MPI_INFO_NULL,&file));
  mpi(MPI_File_set_view(file,0,scalar,filetype,"native",MPI_INFO_NULL));MPI_Status status;
  mpi(MPI_File_write_all(file,packed.data(),int(count),scalar,&status));
  int written=0;mpi(MPI_Get_count(&status,scalar,&written));Check(written==int(count),"short write",comm);
  mpi(MPI_File_close(&file));mpi(MPI_Type_free(&filetype));mpi(MPI_Type_free(&scalar));
  if(!s.logical_rank()){
    Check(std::filesystem::file_size(path)==16*a.shape[0]*a.shape[1],"wrong file size",comm);
    nlohmann::json info{{"schema","sam.qr_input.v1"},{"id",name.str()},
      {"file",path.filename().string()},{"rows",a.shape[0]},{"columns",a.shape[1]},
      {"dtype","complex128"},{"order","column-major"},{"byte_order","little"},
      {"invocation",invocation},{"power_step",step},{"first_power",first},{"last_power",last},
      {"phase",phase},{"source_grid",s.grid()},{"source_tile",a.tile},
      {"sha256",sam::Sha256Hex(sam::ComputeFileSha256(path))},
      {"scope","Unmodified input to subspace-iteration QR; first and last power steps"}};
    std::ofstream out(std::filesystem::path(root)/(name.str()+".json"));out<<info.dump(2)<<'\n';
    Check(bool(out),"metadata write failed",comm);
  }
  mpi(MPI_Barrier(comm));
}
} // namespace sam_qr_capture
