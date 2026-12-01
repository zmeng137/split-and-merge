#include "qasm_text_parser.h"

#include "qasm_stdlib.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sam {
namespace {

constexpr std::size_t kMaxTextBytes = 16 * 1024 * 1024;
constexpr std::size_t kMaxTokens = 1000000;
constexpr std::size_t kMaxSites = 1000000;
constexpr std::size_t kMaxExpandedCalls = 1000000;
constexpr std::size_t kMaxOutputSiteEntries = 1000000;
constexpr std::size_t kMaxOutputStringBytes = 16 * 1024 * 1024;
constexpr std::size_t kMaxDepth = 128;
constexpr std::size_t kMaxExpressionTokens = 4096;
constexpr std::size_t kMaxArity = 1024;
constexpr double kPi = 3.141592653589793238462643383279502884;

[[noreturn]] void Fail(std::size_t line, const std::string &message) {
  throw std::invalid_argument("OpenQASM line " + std::to_string(line) + ": " + message);
}

bool Digit(char c) { return c >= '0' && c <= '9'; }
bool Letter(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}
bool FunctionName(const std::string &s) {
  return s == "sin" || s == "cos" || s == "tan" || s == "exp" ||
         s == "ln" || s == "sqrt";
}
bool Reserved(const std::string &s) {
  return s == "OPENQASM" || s == "include" || s == "qreg" || s == "creg" ||
         s == "gate" || s == "opaque" || s == "measure" || s == "reset" ||
         s == "if" || s == "barrier" || s == "U" || s == "CX" || s == "pi" ||
         FunctionName(s);
}

enum class TokenKind { Word, Number, String, Symbol, End };
struct Token {
  std::string text;
  std::size_t line;
  TokenKind kind;
};

std::vector<Token> Lex(const std::string &text) {
  if (text.size() > kMaxTextBytes) Fail(1, "text exceeds 16 MiB limit");
  std::vector<Token> tokens;
  std::size_t p = text.compare(0, 3, "\xEF\xBB\xBF") == 0 ? 3 : 0;
  std::size_t line = 1;
  while (p < text.size()) {
    const char c = text[p];
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
      if (c == '\n') ++line;
      ++p;
      continue;
    }
    if (c == '/' && p + 1 < text.size() && text[p + 1] == '/') {
      while (p < text.size() && text[p] != '\n') ++p;
      continue;
    }
    const std::size_t start = p;
    TokenKind kind = TokenKind::Symbol;
    if (Letter(c) || c == '_') {
      kind = TokenKind::Word;
      while (p < text.size() && (Letter(text[p]) || Digit(text[p]) || text[p] == '_')) ++p;
    } else if (Digit(c) || (c == '.' && p + 1 < text.size() && Digit(text[p + 1]))) {
      kind = TokenKind::Number;
      while (p < text.size() && Digit(text[p])) ++p;
      if (p < text.size() && text[p] == '.') {
        ++p;
        while (p < text.size() && Digit(text[p])) ++p;
      }
      if (p < text.size() && (text[p] == 'e' || text[p] == 'E')) {
        ++p;
        if (p < text.size() && (text[p] == '+' || text[p] == '-')) ++p;
        const std::size_t exponent_start = p;
        while (p < text.size() && Digit(text[p])) ++p;
        if (p == exponent_start) Fail(line, "malformed numeric exponent");
      }
    } else if (c == '"') {
      ++p;
      const std::size_t string_start = p;
      while (p < text.size() && text[p] != '"') {
        if (text[p] == '\n' || text[p] == '\r' || text[p] == '\\')
          Fail(line, "include string must be a literal controlled filename");
        ++p;
      }
      if (p == text.size()) Fail(line, "unterminated include string");
      tokens.push_back({text.substr(string_start, p - string_start), line, TokenKind::String});
      ++p;
      if (tokens.size() > kMaxTokens) Fail(line, "token limit exceeded");
      continue;
    } else if (c == '-' && p + 1 < text.size() && text[p + 1] == '>') {
      p += 2;
    } else if (c == '=' && p + 1 < text.size() && text[p + 1] == '=') {
      // Recognize the lexical token so an if statement receives a precise
      // unsupported-classical-control diagnostic at its original source line.
      p += 2;
    } else if (std::string(";()[]{}+-*/^,").find(c) != std::string::npos) {
      ++p;
    } else {
      Fail(line, "unsupported character or operator");
    }
    tokens.push_back({text.substr(start, p - start), line, kind});
    if (tokens.size() > kMaxTokens) Fail(line, "token limit exceeded");
  }
  tokens.push_back({"", line, TokenKind::End});
  return tokens;
}

// Flat reverse-Polish expressions avoid unbounded destruction/evaluation stacks
// for long left-associative input. Only the syntactic nesting uses recursion.
struct Instruction {
  char kind = 'n';
  double number = 0;
  std::size_t parameter = 0;
  std::string function;
};
using Expression = std::vector<Instruction>;
struct BodyCall {
  std::string name;
  std::vector<Expression> arguments;
  std::vector<std::size_t> qubits;
  bool barrier = false;
};
struct Gate {
  std::vector<std::string> parameters;
  std::vector<std::string> qubits;
  std::vector<BodyCall> body;
};
struct Register {
  std::size_t offset;
  std::size_t size;
  bool quantum;
};
struct Operand {
  std::string name;
  std::size_t offset;
  std::size_t size;
  std::size_t index;
  bool whole_register;
};

double Finite(double x, std::size_t line) {
  if (!std::isfinite(x)) Fail(line, "parameter expression produced a non-finite value");
  return x;
}
double Evaluate(const Expression &expression, const std::vector<double> &parameters,
                std::size_t line) {
  std::vector<double> stack;
  stack.reserve(expression.size());
  for (const auto &instruction : expression) {
    if (instruction.kind == 'n') stack.push_back(instruction.number);
    else if (instruction.kind == 'p') stack.push_back(parameters.at(instruction.parameter));
    else if (instruction.kind == '~') stack.back() = Finite(-stack.back(), line);
    else if (instruction.kind == 'f') {
      const double a = stack.back();
      double r = 0;
      if (instruction.function == "sin") r = std::sin(a);
      else if (instruction.function == "cos") r = std::cos(a);
      else if (instruction.function == "tan") r = std::tan(a);
      else if (instruction.function == "exp") r = std::exp(a);
      else if (instruction.function == "ln") r = std::log(a);
      else r = std::sqrt(a);
      stack.back() = Finite(r, line);
    } else {
      const double b = stack.back();
      stack.pop_back();
      const double a = stack.back();
      double r = 0;
      switch (instruction.kind) {
        case '+': r = a + b; break;
        case '-': r = a - b; break;
        case '*': r = a * b; break;
        case '/':
          if (b == 0) Fail(line, "division by zero in parameter expression");
          r = a / b;
          break;
        case '^': r = std::pow(a, b); break;
        default: Fail(line, "invalid expression operation");
      }
      stack.back() = Finite(r, line);
    }
  }
  return stack.at(0);
}

class Parser {
 public:
  Parser(const std::string &text, bool defer, bool paper)
      : tokens_(Lex(text)), defer_(defer), paper_(paper) {}

  ParsedQasm Parse() {
    Expect("OPENQASM");
    Expect("2.0");
    Expect(";");
    while (Peek().kind != TokenKind::End) {
      if (Peek().kind != TokenKind::Word) Fail(Peek().line, "expected a statement keyword or gate name");
      if (Peek().text == "include") Include();
      else if (Peek().text == "qreg" || Peek().text == "creg") DeclareRegister();
      else if (Peek().text == "gate") DeclareGate();
      else if (Peek().text == "measure") Measure();
      else if (Peek().text == "barrier") Barrier();
      else if (Peek().text == "reset" || Peek().text == "if" || Peek().text == "opaque")
        Fail(Peek().line, "unsupported statement '" + Peek().text + "'");
      else Invoke();
    }
    if (result_.num_sites == 0) Fail(Peek().line, "at least one nonempty qreg is required");
    return std::move(result_);
  }

 private:
  const Token &Peek() const { return tokens_.at(position_); }
  Token Take() {
    const auto token = Peek();
    if (token.kind == TokenKind::End) Fail(token.line, "unexpected end of input");
    ++position_;
    return token;
  }
  bool Match(const std::string &s) {
    if (Peek().kind == TokenKind::String || Peek().kind == TokenKind::End || Peek().text != s) return false;
    ++position_;
    return true;
  }
  void Expect(const std::string &s) {
    if (!Match(s)) Fail(Peek().line, "expected '" + s + "'");
  }
  std::string Identifier() {
    const Token t = Take();
    if (t.kind != TokenKind::Word || t.text[0] < 'a' || t.text[0] > 'z' || Reserved(t.text))
      Fail(t.line, "illegal or reserved identifier '" + t.text + "'");
    return t.text;
  }
  void NewGlobal(const std::string &name, std::size_t line) const {
    if (registers_.count(name) || gates_.count(name))
      Fail(line, "duplicate global identifier '" + name + "'");
  }
  std::size_t Integer() {
    const Token token = Take();
    if (token.kind != TokenKind::Number || token.text.empty() ||
        (token.text.size() > 1 && token.text.front() == '0'))
      Fail(token.line, "expected a nonnegative decimal integer");
    std::size_t value = 0;
    for (char c : token.text) {
      if (!Digit(c)) Fail(token.line, "expected a nonnegative decimal integer");
      const auto digit = static_cast<std::size_t>(c - '0');
      if (value > (std::numeric_limits<std::size_t>::max() - digit) / 10)
        Fail(token.line, "integer overflow");
      value = value * 10 + digit;
    }
    return value;
  }
  static std::size_t FormalIndex(const std::vector<std::string> &names,
                                 const std::string &name, std::size_t line) {
    const auto it = std::find(names.begin(), names.end(), name);
    if (it == names.end()) Fail(line, "undeclared formal parameter or qubit '" + name + "'");
    return static_cast<std::size_t>(it - names.begin());
  }
  std::vector<std::string> Names(const std::string &terminator, bool allow_empty) {
    std::vector<std::string> names;
    if (allow_empty && Peek().text == terminator) return names;
    do {
      const std::size_t line = Peek().line;
      auto name = Identifier();
      if (std::find(names.begin(), names.end(), name) != names.end())
        Fail(line, "duplicate formal identifier '" + name + "'");
      names.push_back(std::move(name));
      if (names.size() > kMaxArity) Fail(line, "gate arity limit exceeded");
    } while (Match(","));
    return names;
  }
  void DeclareRegister() {
    const Token start = Take();
    const bool quantum = start.text == "qreg";
    const std::string name = Identifier();
    NewGlobal(name, start.line);
    Expect("[");
    const std::size_t size = Integer();
    Expect("]");
    Expect(";");
    auto &count = quantum ? result_.num_sites : classical_count_;
    if (size == 0 || size > kMaxSites - count)
      Fail(start.line, "register size is zero or total register size exceeds 1000000");
    registers_.emplace(name, Register{count, size, quantum});
    count += size;
  }
  static int Precedence(const std::string &op) {
    if (op == "+" || op == "-") return 1;
    if (op == "*" || op == "/") return 2;
    if (op == "^") return 4;
    return -1;
  }
  void ExpressionPart(Expression &out, const std::vector<std::string> &parameters,
                      int minimum, std::size_t depth, std::size_t start) {
    if (depth > kMaxDepth) Fail(Peek().line, "expression nesting limit exceeded");
    if (position_ - start > kMaxExpressionTokens) Fail(Peek().line, "expression token limit exceeded");
    const Token token = Take();
    if (token.kind == TokenKind::Symbol && (token.text == "+" || token.text == "-")) {
      ExpressionPart(out, parameters, 3, depth + 1, start);
      if (token.text == "-") out.push_back({'~', 0, 0, {}});
    } else if (token.kind == TokenKind::Symbol && token.text == "(") {
      ExpressionPart(out, parameters, 0, depth + 1, start);
      Expect(")");
    } else if (token.kind == TokenKind::Number) {
      std::istringstream stream(token.text);
      stream.imbue(std::locale::classic());
      double value = 0;
      stream >> value;
      if (!stream || !stream.eof()) Fail(token.line, "invalid or overflowing numeric literal");
      out.push_back({'n', Finite(value, token.line), 0, {}});
    } else if (token.kind == TokenKind::Word && token.text == "pi") {
      out.push_back({'n', kPi, 0, {}});
    } else if (token.kind == TokenKind::Word && FunctionName(token.text)) {
      Expect("(");
      ExpressionPart(out, parameters, 0, depth + 1, start);
      Expect(")");
      out.push_back({'f', 0, 0, token.text});
    } else if (token.kind == TokenKind::Word) {
      out.push_back({'p', 0, FormalIndex(parameters, token.text, token.line), {}});
    } else {
      Fail(token.line, "expected parameter expression");
    }
    while (Peek().kind == TokenKind::Symbol && Precedence(Peek().text) >= minimum) {
      const Token op = Take();
      const int precedence = Precedence(op.text);
      ExpressionPart(out, parameters, precedence + (op.text == "^" ? 0 : 1), depth + 1, start);
      out.push_back({op.text[0], 0, 0, {}});
    }
    if (position_ - start > kMaxExpressionTokens) Fail(token.line, "expression token limit exceeded");
  }
  std::vector<Expression> Arguments(const std::vector<std::string> &parameters) {
    std::vector<Expression> expressions;
    if (!Match("(")) return expressions;
    if (Match(")")) return expressions;
    do {
      Expression expression;
      ExpressionPart(expression, parameters, 0, 0, position_);
      expressions.push_back(std::move(expression));
      if (expressions.size() > kMaxArity) Fail(Peek().line, "gate arity limit exceeded");
    } while (Match(","));
    Expect(")");
    return expressions;
  }
  void CheckCall(const std::string &name, std::size_t parameters,
                 std::size_t qubits, std::size_t line) const {
    std::size_t wanted_parameters = 0;
    std::size_t wanted_qubits = 0;
    if (name == "U") { wanted_parameters = 3; wanted_qubits = 1; }
    else if (name == "CX") { wanted_qubits = 2; }
    else {
      const auto it = gates_.find(name);
      if (it == gates_.end())
        Fail(line, "unknown gate '" + name + "' (gates must be declared before use; recursion is unsupported)");
      wanted_parameters = it->second.parameters.size();
      wanted_qubits = it->second.qubits.size();
    }
    if (parameters != wanted_parameters || qubits != wanted_qubits)
      Fail(line, "wrong parameter or qubit arity for gate '" + name + "'");
  }
  static void Distinct(const std::vector<std::size_t> &sites, std::size_t line) {
    std::unordered_set<std::size_t> seen;
    for (auto site : sites)
      if (!seen.insert(site).second) Fail(line, "aliased qubits in one gate or barrier");
  }
  void DeclareGate() {
    const Token start = Take();
    const std::string name = Identifier();
    NewGlobal(name, start.line);
    Gate gate;
    if (Match("(")) {
      gate.parameters = Names(")", true);
      Expect(")");
    }
    gate.qubits = Names("{", false);
    for (const auto &q : gate.qubits)
      if (std::find(gate.parameters.begin(), gate.parameters.end(), q) != gate.parameters.end())
        Fail(start.line, "parameter and qubit formal names must be distinct");
    Expect("{");
    while (!Match("}")) {
      const Token op = Take();
      if (op.kind != TokenKind::Word) Fail(op.line, "expected a gate name or barrier in gate body");
      BodyCall call;
      call.name = op.text;
      call.barrier = op.text == "barrier";
      if (!call.barrier) call.arguments = Arguments(gate.parameters);
      do {
        const std::size_t line = Peek().line;
        const auto formal = Identifier();
        call.qubits.push_back(FormalIndex(gate.qubits, formal, line));
        if (call.qubits.size() > kMaxArity) Fail(line, "gate arity limit exceeded");
      } while (Match(","));
      Expect(";");
      Distinct(call.qubits, op.line);
      if (!call.barrier) CheckCall(call.name, call.arguments.size(), call.qubits.size(), op.line);
      gate.body.push_back(std::move(call));
    }
    gates_.emplace(name, std::move(gate));
  }
  void Include() {
    const Token start = Take();
    const Token filename = Take();
    if (filename.kind != TokenKind::String || filename.text != "qelib1.inc")
      Fail(start.line, "only the embedded include \"qelib1.inc\" is supported");
    Expect(";");
    if (included_) Fail(start.line, "duplicate qelib1.inc include");
    included_ = true;
    auto outer_tokens = std::move(tokens_);
    const auto outer_position = position_;
    tokens_ = Lex(kQasmQelib1);
    position_ = 0;
    try {
      while (Peek().kind != TokenKind::End) {
        Expect("gate");
        --position_;
        DeclareGate();
      }
    } catch (const std::invalid_argument &error) {
      Fail(start.line, "while including qelib1.inc: " + std::string(error.what()));
    }
    tokens_ = std::move(outer_tokens);
    position_ = outer_position;
  }
  Operand ReadOperand(bool quantum) {
    const std::size_t line = Peek().line;
    const auto name = Identifier();
    const auto it = registers_.find(name);
    if (it == registers_.end() || it->second.quantum != quantum)
      Fail(line, std::string("expected declared ") + (quantum ? "quantum" : "classical") + " register");
    const auto &reg = it->second;
    Operand op{name, reg.offset, reg.size, 0, true};
    if (Match("[")) {
      const auto index = Integer();
      Expect("]");
      if (index >= reg.size) Fail(line, "register index out of bounds");
      op.offset += index;
      op.size = 1;
      op.index = index;
      op.whole_register = false;
    }
    return op;
  }
  std::vector<Operand> Operands() {
    std::vector<Operand> operands;
    do {
      operands.push_back(ReadOperand(true));
      if (operands.size() > kMaxArity) Fail(Peek().line, "gate arity limit exceeded");
    } while (Match(","));
    return operands;
  }
  void CountCall(std::size_t line) {
    if (++expanded_calls_ > kMaxExpandedCalls)
      Fail(line, "expanded invocation limit of 1000000 exceeded");
  }
  void CheckPayload(std::size_t count, std::size_t line) const {
    if (count > kMaxOutputSiteEntries - output_site_entries_)
      Fail(line, "cumulative output operand/measurement limit of 1000000 exceeded");
  }
  void ChargePayload(std::size_t count, std::size_t line) {
    CheckPayload(count, line);
    output_site_entries_ += count;
  }
  void ChargeStrings(std::size_t bytes_per_entry, std::size_t count, std::size_t line) {
    if (count && bytes_per_entry > (kMaxOutputStringBytes - output_string_bytes_) / count)
      Fail(line, "cumulative output token/register-name string limit of 16 MiB exceeded");
    output_string_bytes_ += bytes_per_entry * count;
  }
  void EmitBarrier(const std::vector<std::size_t> &sites, std::size_t line) {
    CountCall(line);
    ChargePayload(sites.size(), line);
    ChargeStrings(7, 1, line);
    QasmOperation op;
    op.source_line = line;
    op.token = "barrier";
    op.sites = sites;
    op.barrier = true;
    result_.operations.push_back(std::move(op));
  }
  void Expand(const std::string &name, const std::vector<double> &parameters,
              const std::vector<std::size_t> &sites, std::size_t line,
              std::size_t depth, const std::string &source_token) {
    CountCall(line);
    if (depth > kMaxDepth) Fail(line, "gate expansion depth limit exceeded");
    if (name != "U" && name != "CX") {
      const auto &gate = gates_.at(name);
      for (const auto &call : gate.body) {
        std::vector<std::size_t> actual_sites;
        for (auto q : call.qubits) actual_sites.push_back(sites.at(q));
        if (call.barrier) EmitBarrier(actual_sites, line);
        else {
          std::vector<double> actual_parameters;
          for (const auto &expression : call.arguments)
            actual_parameters.push_back(Evaluate(expression, parameters, line));
          Expand(call.name, actual_parameters, actual_sites, line, depth + 1, source_token);
        }
      }
      return;
    }
    ChargePayload(sites.size(), line);
    ChargeStrings(source_token.size(), 1, line);
    QasmOperation op;
    op.source_line = line;
    op.token = source_token;
    op.sites = sites;
    if (name == "U") {
      const double theta = parameters.at(0), phi = parameters.at(1), lambda = parameters.at(2);
      const double c = std::cos(theta / 2), s = std::sin(theta / 2);
      const Complex phase_phi = std::polar(1., phi);
      const Complex phase_lambda = std::polar(1., lambda);
      Matrix2 matrix{Complex(c), phase_phi * s, -phase_lambda * s,
                     phase_phi * phase_lambda * c};
      if (paper_) {
        // Separate halves avoid phi+lambda overflow for finite large angles.
        const Complex phase = std::polar(1., -phi / 2) * std::polar(1., -lambda / 2);
        for (auto &entry : matrix) entry *= phase;
      }
      op.gate.name = "explicit_2x2";
      op.gate.matrix2 = matrix;
    } else {
      Matrix4 matrix{};
      for (std::size_t control = 0; control < 2; ++control)
        for (std::size_t target = 0; target < 2; ++target)
          matrix[Matrix4Index(control, target, control, target ^ control)] = 1.;
      op.gate.name = "explicit_4x4";
      op.gate.matrix4 = matrix;
    }
    result_.operations.push_back(std::move(op));
  }
  void Invoke() {
    const Token start = Take();
    if (start.kind != TokenKind::Word) Fail(start.line, "expected a gate statement");
    if (measured_) Fail(start.line, "quantum gates after deferred measurement are unsupported");
    const auto expressions = Arguments({});
    const auto operands = Operands();
    Expect(";");
    CheckCall(start.text, expressions.size(), operands.size(), start.line);
    std::vector<double> parameters;
    for (const auto &expression : expressions) parameters.push_back(Evaluate(expression, {}, start.line));
    std::size_t broadcast = 0;
    for (const auto &operand : operands) {
      if (operand.whole_register) {
        if (broadcast && broadcast != operand.size) Fail(start.line, "mismatched register broadcast lengths");
        broadcast = operand.size;
      }
    }
    if (!broadcast) broadcast = 1;
    for (std::size_t i = 0; i < broadcast; ++i) {
      std::vector<std::size_t> sites;
      for (const auto &operand : operands)
        sites.push_back(operand.offset + (operand.whole_register ? i : 0));
      Distinct(sites, start.line);
      Expand(start.text, parameters, sites, start.line, 0, start.text);
    }
  }
  void Barrier() {
    const Token start = Take();
    const auto operands = Operands();
    Expect(";");
    std::size_t total_sites = 0;
    for (const auto &operand : operands) {
      if (operand.size > kMaxSites - total_sites) Fail(start.line, "barrier size limit exceeded");
      total_sites += operand.size;
    }
    // Reject the aggregate payload before allocating another register-sized
    // vector: repeated barriers can otherwise multiply a small text input.
    CheckPayload(total_sites, start.line);
    std::vector<std::size_t> sites;
    sites.reserve(total_sites);
    for (const auto &operand : operands) {
      if (operand.size > kMaxSites - sites.size()) Fail(start.line, "barrier size limit exceeded");
      for (std::size_t i = 0; i < operand.size; ++i) sites.push_back(operand.offset + i);
    }
    Distinct(sites, start.line);
    EmitBarrier(sites, start.line);
  }
  void Measure() {
    const Token start = Take();
    if (!defer_) Fail(start.line, "measure requires the explicit defer-terminal measurement policy");
    const auto qubits = ReadOperand(true);
    Expect("->");
    const auto bits = ReadOperand(false);
    Expect(";");
    if (qubits.size != bits.size) Fail(start.line, "measurement source and destination lengths differ");
    ChargePayload(qubits.size, start.line);
    ChargeStrings(bits.name.size(), qubits.size, start.line);
    for (std::size_t i = 0; i < qubits.size; ++i) {
      if (!measured_sites_.insert(qubits.offset + i).second)
        Fail(start.line, "duplicate measured qubit");
      if (!measured_bits_.insert(bits.offset + i).second)
        Fail(start.line, "duplicate measurement destination");
      result_.measurements.push_back({start.line, qubits.offset + i, bits.name, bits.index + i});
    }
    measured_ = true;
  }

  std::vector<Token> tokens_;
  std::size_t position_ = 0;
  bool defer_;
  bool paper_;
  bool included_ = false;
  bool measured_ = false;
  std::size_t classical_count_ = 0;
  std::size_t expanded_calls_ = 0;
  std::size_t output_site_entries_ = 0;
  std::size_t output_string_bytes_ = 0;
  ParsedQasm result_;
  std::unordered_map<std::string, Register> registers_;
  std::unordered_map<std::string, Gate> gates_;
  std::unordered_set<std::size_t> measured_sites_;
  std::unordered_set<std::size_t> measured_bits_;
};

}  // namespace

ParsedQasm ParseQasmText(const std::string &text, bool defer_terminal_measurements,
                        bool paper_u_convention) {
  return Parser(text, defer_terminal_measurements, paper_u_convention).Parse();
}

}  // namespace sam
