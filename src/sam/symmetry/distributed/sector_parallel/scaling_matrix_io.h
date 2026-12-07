#pragma once
#include "symmetry/distributed/zn_adaptive_partial_svd.h"
#include "symmetry/zn_swap_plan.h"
#include "core/sha256.h"
#include <filesystem>
#include <fstream>
#include <cstring>
#include <climits>
namespace sam_scaling {
using namespace sam::platform;
using S=std::size_t;using J=sam::torus::Json;namespace fs=std::filesystem;
inline void Check(bool b,const char* message){if(!b)throw std::runtime_error(message);}
inline void Mpi(int code){Check(code==MPI_SUCCESS,"scaling MPI operation failed");}
inline J Read(const fs::path& p){std::ifstream f(p);Check(bool(f),"missing scaling JSON");J j;f>>j;return j;}
inline void Write(const fs::path& p,const J& j){Check(!fs::exists(p),"refuse scaling overwrite");std::ofstream f(p);f<<j.dump(2)<<'\n';Check(bool(f),"scaling JSON write failed");}
inline J Fingerprint(const ScalapackNativeGemm& s,const NativeGemmMatrixView& a){
 auto l=s.LocalLayout(a.global_shape,a.tile);std::uint64_t local[2]{},sum=0,xorv=0;
 for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i){
  S row=experimental::GlobalIndex(i,l.process_row,s.grid()[0],a.tile),col=experimental::GlobalIndex(j,l.process_column,s.grid()[1],a.tile);
  const auto z=a.data[j*a.leading_dimension+i];std::uint64_t real=0,imag=0;std::memcpy(&real,&z.real,8);std::memcpy(&imag,&z.imag,8);
  auto h=experimental::Mix(row+a.shape[0]*col)^experimental::Mix(real)^experimental::Mix(imag+0x629ec34a1ULL);
  local[0]^=experimental::Mix(h);local[1]+=experimental::Mix(h+0xa10f16bULL);
 }
 Mpi(MPI_Allreduce(local,&xorv,1,MPI_UINT64_T,MPI_BXOR,s.borrowed_communicator()));
 Mpi(MPI_Allreduce(local+1,&sum,1,MPI_UINT64_T,MPI_SUM,s.borrowed_communicator()));
 return J{{"xor",xorv},{"sum",sum}};
}
inline void Transfer(const ScalapackNativeGemm& s,NativeGemmMatrixView& a,const fs::path& p,bool writing){
 const auto comm=s.borrowed_communicator();auto l=s.LocalLayout(a.global_shape,a.tile);S count=l.local_rows*l.local_columns;
 Check(count<=INT_MAX&&a.shape[0]<=INT_MAX&&a.shape[1]<=INT_MAX,"scaling MPI IO count overflow");
 std::optional<sam::local::MemoryReservation> lease;std::vector<ScalapackComplex128> packed;std::string filename;
 experimental::OwnerPhase(comm,[&]{filename=p.string();lease.emplace(s.ledger()->ReserveWorkspace(std::max<S>(1,count)*sizeof(ScalapackComplex128)));packed.resize(std::max<S>(1,count));
  if(writing)for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i)packed[j*l.local_rows+i]=a.data[j*a.leading_dimension+i];});
 MPI_Datatype scalar,filetype;Mpi(MPI_Type_contiguous(2,MPI_DOUBLE,&scalar));Mpi(MPI_Type_commit(&scalar));
 // The file is column-major. C-order dimensions [column,row] and process
 // dimensions [process_column,process_row] preserve the local packed order.
 int sizes[2]{int(a.shape[1]),int(a.shape[0])},dist[2]{MPI_DISTRIBUTE_CYCLIC,MPI_DISTRIBUTE_CYCLIC};
 int blocks[2]{int(a.tile),int(a.tile)},grid[2]{int(s.grid()[1]),int(s.grid()[0])};
 int virtual_rank=int(l.process_column*s.grid()[0]+l.process_row);
 Mpi(MPI_Type_create_darray(int(s.logical_size()),virtual_rank,2,sizes,dist,blocks,grid,MPI_ORDER_C,scalar,&filetype));
 Mpi(MPI_Type_commit(&filetype));MPI_File file;
 Mpi(MPI_File_open(comm,const_cast<char*>(filename.c_str()),writing?(MPI_MODE_WRONLY|MPI_MODE_CREATE|MPI_MODE_EXCL):MPI_MODE_RDONLY,MPI_INFO_NULL,&file));
 Mpi(MPI_File_set_view(file,0,scalar,filetype,const_cast<char*>("native"),MPI_INFO_NULL));MPI_Status status;
 if(writing)Mpi(MPI_File_write_all(file,packed.data(),int(count),scalar,&status));
 else Mpi(MPI_File_read_all(file,packed.data(),int(count),scalar,&status));
 int actual=0;Mpi(MPI_Get_count(&status,scalar,&actual));Check(actual==int(count),"scaling MPI IO short transfer");
 Mpi(MPI_File_close(&file));Mpi(MPI_Type_free(&filetype));Mpi(MPI_Type_free(&scalar));
 if(!writing)for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i)a.data[j*a.leading_dimension+i]=packed[j*l.local_rows+i];
}
inline void Capture(const ScalapackNativeGemm& s,const NativeGemmMatrixView& input,const fs::path& dir){
 auto a=input;auto comm=s.borrowed_communicator();experimental::OwnerPhase(comm,[&]{if(!s.logical_rank())Check(fs::create_directory(dir),"capture directory exists");});
 auto fingerprint=Fingerprint(s,a);auto weight=experimental::NormSquared(s,a);
 if(!s.logical_rank())std::fprintf(stderr,"SCALING_CAPTURE begin %zu %zu\n",a.shape[0],a.shape[1]);
 Transfer(s,a,dir/"q0.bin",true);
 experimental::OwnerPhase(comm,[&]{if(!s.logical_rank()){
  Check(fs::file_size(dir/"q0.bin")==a.shape[0]*a.shape[1]*sizeof(ScalapackComplex128),"captured matrix size mismatch");
  Write(dir/"capture.json",J{{"status","CAPTURED"},{"shape",a.shape},{"tile",a.tile},{"fingerprint",fingerprint},{"norm_squared",double(weight)},
   {"sha256",sam::Sha256Hex(sam::ComputeFileSha256(dir/"q0.bin"))},{"source_grid",s.grid()},
   {"scope","First q0 matrix with both dimensions >=70000 in actual7x8 chi4096 circuit; capture exits before this split. Test-only binary; production unchanged."}});
 }});
 if(!s.logical_rank())std::fprintf(stderr,"SCALING_CAPTURE complete\n");
}
}
