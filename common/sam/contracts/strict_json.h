#ifndef SAM_CONTRACTS_STRICT_JSON_H_
#define SAM_CONTRACTS_STRICT_JSON_H_

#include <string_view>

#include "json.hpp"

namespace sam {

/**
 * Parses JSON while rejecting duplicate keys in every object scope.
 *
 * @throws std::invalid_argument if the document is malformed or an object
 *     contains the same key more than once.
 */
nlohmann::json ParseStrictJson(std::string_view text);

}  // namespace sam

#endif  // SAM_CONTRACTS_STRICT_JSON_H_
