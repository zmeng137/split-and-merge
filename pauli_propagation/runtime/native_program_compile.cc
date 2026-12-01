// Metadata-only frontend. Reuse the canonical compiler, never edit fingerprints.
#include "sam/distributed/swap_program.h"
#include <fstream>
#include <iostream>
#include <filesystem>
int main(int argc,char** argv){
  try{
    if(argc!=4)throw std::runtime_error("usage: program-compile ORIGINAL_PROGRAM CHI OUTPUT");
    const auto bytes=std::filesystem::file_size(argv[1]);
    if(!bytes||bytes>(16U<<20)||std::filesystem::exists(argv[3]))throw std::runtime_error("invalid compiler input/output");
    std::ifstream in(argv[1]);sam::torus::Json input;in>>input;
    auto original=sam::distributed::ParseAuthenticatedSwapProgram(input);
    auto spec=original.spec;std::size_t used=0;
    spec.numerics.chi_max=std::stoull(argv[2],&used);
    if(!spec.numerics.chi_max||used!=std::string(argv[2]).size())throw std::runtime_error("invalid chi");
    const auto output=sam::distributed::ToCanonicalJson(sam::distributed::CompileSwapProgram(spec));
    std::ofstream out;out.exceptions(std::ios::badbit|std::ios::failbit);out.open(argv[3]);out<<output.dump()<<'\n';out.close();
    std::cout<<"authenticated program compiled; chi="<<spec.numerics.chi_max<<'\n';return 0;
  }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
