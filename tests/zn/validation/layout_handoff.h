#pragma once

#include "optimization_compatibility.h"
#include <filesystem>

namespace layout_handoff {
using namespace optimization_compatibility;

struct ExportIdentity {
  std::filesystem::path root;
  std::string source_commit, source_sha256, executable_sha256;
};

Json Columns();
Json Runtime(const ExportIdentity&);
}  // namespace layout_handoff
