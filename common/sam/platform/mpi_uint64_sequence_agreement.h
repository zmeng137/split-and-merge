#ifndef SAM_PLATFORM_MPI_UINT64_SEQUENCE_AGREEMENT_H_
#define SAM_PLATFORM_MPI_UINT64_SEQUENCE_AGREEMENT_H_
#include <mpi.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
namespace sam::platform::detail {
// Callers first agree length and coordinate every fallible local preparation.
// value_at is an allocation-free local metadata read. Complemented minima
// compare every unsigned word exactly, including zero and UINT64_MAX.
// At most 2 KiB of stack and one collective per 64 words; no hash weakening.
template<class ValueAt>
int AllreduceUint64SequenceAgreement(MPI_Comm comm,std::size_t length,
                                    ValueAt value_at,bool* agrees){
  constexpr std::size_t chunk=64;
  std::array<std::uint64_t,2*chunk> input{},output{};
  *agrees=true;
  for(std::size_t first=0;first<length;){
    const auto count=std::min(chunk,length-first);
    for(std::size_t j=0;j<count;++j){const std::uint64_t value=value_at(first+j);input[2*j]=value;input[2*j+1]=~value;}
    const int status=MPI_Allreduce(input.data(),output.data(),static_cast<int>(2*count),MPI_UINT64_T,MPI_MIN,comm);
    if(status!=MPI_SUCCESS)return status;
    for(std::size_t j=0;j<count;++j)if(output[2*j]!=~output[2*j+1]){*agrees=false;return MPI_SUCCESS;}
    first+=count;
  }
  return MPI_SUCCESS;
}
}
#endif