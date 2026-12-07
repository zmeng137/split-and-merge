#ifndef SAM_LOCAL_LOCAL_ERRORS_H_
#define SAM_LOCAL_LOCAL_ERRORS_H_

#include <stdexcept>

namespace sam::local {

class LocalInputError : public std::invalid_argument {
 public:
  using std::invalid_argument::invalid_argument;
};

class ResourceLimit : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class NumericalFailure : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class InternalFault : public std::logic_error {
 public:
  using std::logic_error::logic_error;
};

}  // namespace sam::local

#endif  // SAM_LOCAL_LOCAL_ERRORS_H_
