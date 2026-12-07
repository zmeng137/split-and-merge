#pragma once
#include <cstdlib>

namespace sam::platform::detail {
// Logging only: this switch never changes collective ordering or admission.
inline bool ZnCommunicationProfileEnabled() noexcept {
  const char* value=std::getenv("SAM_ZN_COMM_PROFILE");
  return value&&value[0]=='1'&&value[1]=='\0';
}
}
