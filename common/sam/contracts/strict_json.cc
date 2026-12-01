#include "contracts/strict_json.h"

#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace sam {

nlohmann::json ParseStrictJson(const std::string_view text) {
  using nlohmann::json;

  std::vector<std::set<std::string>> object_keys;
  const auto callback = [&object_keys](int, json::parse_event_t event,
                                       json &parsed) {
    switch (event) {
      case json::parse_event_t::object_start:
        object_keys.emplace_back();
        break;
      case json::parse_event_t::key: {
        if (object_keys.empty()) {
          throw std::invalid_argument("JSON key outside an object");
        }
        const std::string key = parsed.get<std::string>();
        if (!object_keys.back().insert(key).second) {
          throw std::invalid_argument("duplicate JSON object key: " + key);
        }
        break;
      }
      case json::parse_event_t::object_end:
        if (object_keys.empty()) {
          throw std::invalid_argument("unbalanced JSON object events");
        }
        object_keys.pop_back();
        break;
      default:
        break;
    }
    return true;
  };

  try {
    return json::parse(text.begin(), text.end(), callback);
  } catch (const std::invalid_argument &) {
    throw;
  } catch (const json::exception &error) {
    throw std::invalid_argument(std::string("invalid JSON: ") + error.what());
  }
}

}  // namespace sam
