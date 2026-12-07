#ifndef SAM_MEASUREMENT_PROGRESS_SNAPSHOT_H_
#define SAM_MEASUREMENT_PROGRESS_SNAPSHOT_H_

#include "json.hpp"
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace sam::measurement {
// Single writer in a private run directory. Rename publishes a whole snapshot;
// readers observe either the old count or the new count, never a partial JSON.
// This replaces a progress snapshot only, never a numerical result artifact.
inline void WriteProgressSnapshot(const std::filesystem::path& path,
                                  const nlohmann::ordered_json& value){
  const std::filesystem::path pending=path.string()+".next";
  if(std::filesystem::is_symlink(std::filesystem::symlink_status(pending)))
    throw std::runtime_error("progress staging file is a symlink");
  {
    std::ofstream stream(pending,std::ios::binary|std::ios::trunc);
    stream<<value.dump()<<'\n';stream.flush();
    if(!stream)throw std::runtime_error("progress snapshot write failed");
    stream.close();if(stream.fail())throw std::runtime_error("progress snapshot close failed");
  }
  std::filesystem::rename(pending,path);
}
} // namespace sam::measurement
#endif
