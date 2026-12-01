#include "experiment/python_qubit_order.h"
#include "experiment/qsim_text_parser.h"

#include <optional>
#include <stdexcept>
#include <string_view>

namespace sam {
namespace {
[[noreturn]] void Invalid(std::size_t line, const std::string& detail) {
  RejectQsim("QSIM_PACKAGE_PYTHON", line, detail);
}
bool Digit(char c) { return c >= '0' && c <= '9'; }
bool Alpha(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}
struct Token { std::string text; std::size_t line; std::size_t column; };
// A bounded lexical reader, not a Python evaluator. Quoted strings and comments
// elsewhere in the file cannot manufacture a QUBIT_ORDER assignment.
class Lexer {
 public:
  explicit Lexer(const std::string& text) : text_(text) {
    if (text_.substr(0,3) == "\xef\xbb\xbf") at_ = 3;
  }
  Token Take() {
    if (pending_) { auto t = *pending_; pending_.reset(); return t; }
    return Read();
  }
  const Token& Peek() {
    if (!pending_) pending_ = Read();
    return *pending_;
  }
  Token Expect(const std::string& expected) {
    auto t = Take();
    if (t.text != expected) Invalid(t.line, "expected literal '" + expected + "'");
    return t;
  }
 private:
  void Advance() {
    if (text_[at_++] == '\n') { ++line_; column_ = 0; }
    else ++column_;
  }
  Token Read() {
    while (at_ < text_.size()) {
      const char c = text_[at_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f') {
        Advance(); continue;
      }
      if (c == '#') {
        while (at_ < text_.size() && text_[at_] != '\n') Advance();
        continue;
      }
      break;
    }
    Token t{"",line_,column_};
    if (at_ == text_.size()) return t;
    const auto start = at_;
    const char c = text_[at_];
    if (c == '\'' || c == '"') {
      const std::string delimiter(text_.substr(at_,3) == std::string(3,c) ? 3 : 1,c);
      for (std::size_t i = 0; i < delimiter.size(); ++i) Advance();
      while (at_ < text_.size()) {
        if (text_.substr(at_,delimiter.size()) == delimiter) {
          for (std::size_t i = 0; i < delimiter.size(); ++i) Advance();
          t.text = "<string>"; return t;
        }
        if (text_[at_] == '\\') {
          Advance(); if (at_ < text_.size()) Advance();
        } else {
          if (delimiter.size() == 1 && text_[at_] == '\n')
            Invalid(t.line, "unterminated quoted string");
          Advance();
        }
      }
      Invalid(t.line, "unterminated quoted string");
    }
    Advance();
    if (c == '=' && at_ < text_.size() && text_[at_] == '=') Advance();
    if (Alpha(c)) {
      while (at_ < text_.size() && (Alpha(text_[at_]) || Digit(text_[at_]))) Advance();
    } else if (Digit(c)) {
      while (at_ < text_.size() && Digit(text_[at_])) Advance();
    }
    t.text = std::string(text_.substr(start,at_-start));
    return t;
  }
  std::string_view text_;
  std::size_t at_ = 0, line_ = 1, column_ = 0;
  std::optional<Token> pending_;
};
std::int64_t Integer(Lexer& lexer) {
  auto t = lexer.Take();
  const bool negative = t.text == "-";
  if (negative || t.text == "+") t = lexer.Take();
  std::uint64_t value = 0;
  if (t.text.empty()) Invalid(t.line, "missing coordinate integer");
  for (const char c : t.text) {
    if (!Digit(c) || value > (kMaxQsimInteger - static_cast<unsigned>(c-'0'))/10)
      Invalid(t.line, "coordinate must be a signed safe decimal integer");
    value = 10*value + static_cast<unsigned>(c-'0');
  }
  return negative ? -static_cast<std::int64_t>(value) : static_cast<std::int64_t>(value);
}
}  // namespace
std::vector<PythonQubitCoordinate> ParsePythonQubitOrder(
    const std::string& text, std::size_t expected_sites) {
  if (text.size() > kMaxQsimTextBytes) Invalid(0,"Python text exceeds 16 MiB");
  if (!expected_sites || expected_sites > kMaxTopologySites) Invalid(0,"invalid site count");
  Lexer lexer(text);
  std::vector<PythonQubitCoordinate> coordinates;
  bool found = false;
  std::size_t nesting = 0;
  Token previous{"",0,0};
  while (true) {
    const auto token = lexer.Take();
    if (token.text.empty()) break;
    const bool continued = previous.text == "\\" && previous.line < token.line;
    previous = token;
    if (token.text != "QUBIT_ORDER" || lexer.Peek().text != "=") {
      if (token.text == "(" || token.text == "[" || token.text == "{") ++nesting;
      if (token.text == ")" || token.text == "]" || token.text == "}") {
        if (nesting) --nesting;
      }
      continue;
    }
    if (token.column != 0 || nesting != 0 || continued)
      Invalid(token.line,"QUBIT_ORDER must be a standalone top-level literal assignment");
    if (found) Invalid(token.line,"duplicate QUBIT_ORDER assignment");
    found = true;
    lexer.Expect("="); lexer.Expect("[");
    while (lexer.Peek().text != "]") {
      auto constructor = lexer.Take();
      const auto source_line = constructor.line;
      if (constructor.text == "cirq") {
        lexer.Expect("."); constructor = lexer.Take();
      }
      if (constructor.text != "GridQubit")
        Invalid(constructor.line,"QUBIT_ORDER requires literal GridQubit(row,column) entries");
      lexer.Expect("("); const auto row = Integer(lexer);
      lexer.Expect(","); const auto column = Integer(lexer); lexer.Expect(")");
      if (coordinates.size() == expected_sites) Invalid(source_line,"QUBIT_ORDER has too many entries");
      coordinates.push_back({row,column,source_line});
      if (lexer.Peek().text == "]") break;
      lexer.Expect(",");
    }
    const auto close = lexer.Expect("]");
    if (!lexer.Peek().text.empty() && lexer.Peek().line == close.line)
      Invalid(close.line,"QUBIT_ORDER assignment must end after the literal list");
  }
  if (!found || coordinates.size() != expected_sites)
    Invalid(0,"QUBIT_ORDER is missing or has the wrong site count");
  return coordinates;
}
}  // namespace sam
