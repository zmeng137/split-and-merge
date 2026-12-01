// Build a genuine checkpoint through the normal Zn swap runner for the native regression.
#include "sam/distributed/swap_program.h"
#include "sam_lingsheng/zn_swap_run.h"
#include <fstream>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
  if (argc == 3 && std::string_view(argv[1]) == "--compile-input") {
    try {
      std::ifstream input(argv[2]);
      const auto spec = sam::distributed::ParseSwapIsingSpec(sam::torus::Json::parse(input));
      std::cout << sam::distributed::ToCanonicalJson(sam::distributed::CompileSwapProgram(spec)).dump() << '\n';
      return 0;
    } catch (const std::exception& error) {
      std::cerr << error.what() << '\n';
      return 1;
    }
  }
  return sam::lingsheng::RunZnSwapMain(argc, argv);
}
