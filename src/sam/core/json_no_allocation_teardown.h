#ifndef SAM_CONTRACTS_JSON_NO_ALLOCATION_TEARDOWN_H_
#define SAM_CONTRACTS_JSON_NO_ALLOCATION_TEARDOWN_H_
#include "json.hpp"
namespace sam {
// Only for an exclusively owned value being discarded. The bundled JSON
// destructor allocates a flattening stack for nonempty arrays/objects. Remove
// last children first so every nested destructor sees an empty container.
// This walk is iterative, uses constant space, and has no recursion limit.
// Work is O(nodes * depth); compiled matrices and admitted provenance are bounded.
inline void ClearOwnedJsonWithoutAllocation(nlohmann::ordered_json& root) noexcept {
  using Json=nlohmann::ordered_json;
  while(root.is_structured() && !root.empty()) {
    Json* current=&root;Json* parent=nullptr;
    while(current->is_structured() && !current->empty()) {
      parent=current;
      if(auto* array=current->get_ptr<Json::array_t*>())current=&array->back();
      else current=&current->get_ptr<Json::object_t*>()->back().second;
    }
    current->clear();
    if(auto* array=parent->get_ptr<Json::array_t*>())array->pop_back();
    else parent->get_ptr<Json::object_t*>()->pop_back();
  }
  root.clear();
}
class ScopedOwnedJsonTeardown final {
 public:
  explicit ScopedOwnedJsonTeardown(nlohmann::ordered_json& value)noexcept:value_(value){}
  ~ScopedOwnedJsonTeardown()noexcept{ClearOwnedJsonWithoutAllocation(value_);}
  ScopedOwnedJsonTeardown(const ScopedOwnedJsonTeardown&)=delete;
  ScopedOwnedJsonTeardown& operator=(const ScopedOwnedJsonTeardown&)=delete;
 private:nlohmann::ordered_json& value_;
};
}
#endif
