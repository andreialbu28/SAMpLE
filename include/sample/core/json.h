#ifndef SAMPLE_CORE_JSON_H
#define SAMPLE_CORE_JSON_H

/**
 * @file  json.h
 * @brief Small, dependency-free JSON reader (RFC 8259 subset used by configs).
 *
 * Supports objects, arrays, strings (with the standard escapes), numbers,
 * booleans and null. `//` line comments are accepted as an extension.
 * Values are read-only after parsing.
 */

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sample {
namespace json {

class Value
{
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Value() = default;
    Type type() const noexcept { return type_; }

    bool is_null()   const noexcept { return type_ == Type::Null; }
    bool is_bool()   const noexcept { return type_ == Type::Bool; }
    bool is_number() const noexcept { return type_ == Type::Number; }
    bool is_string() const noexcept { return type_ == Type::String; }
    bool is_array()  const noexcept { return type_ == Type::Array; }
    bool is_object() const noexcept { return type_ == Type::Object; }

    bool               as_bool()   const { expect(Type::Bool,   "boolean"); return b_; }
    double             as_number() const { expect(Type::Number, "number");  return n_; }
    const std::string& as_string() const { expect(Type::String, "string");  return s_; }
    const std::vector<Value>&           as_array()  const { expect(Type::Array,  "array");  return a_; }
    const std::map<std::string, Value>& as_object() const { expect(Type::Object, "object"); return o_; }

    /** Object member access; returns a null Value when absent. */
    const Value& operator[](const std::string& key) const
    {
        static const Value null_value;
        if (type_ != Type::Object) return null_value;
        const auto it = o_.find(key);
        return it == o_.end() ? null_value : it->second;
    }
    bool contains(const std::string& key) const
    {
        return type_ == Type::Object && o_.count(key) != 0;
    }

    // Typed getters with defaults (absent or null → default)
    double      get(const std::string& k, double d)             const { const Value& v = (*this)[k]; return v.is_null() ? d : v.as_number(); }
    int         get(const std::string& k, int d)                const { const Value& v = (*this)[k]; return v.is_null() ? d : static_cast<int>(v.as_number()); }
    bool        get(const std::string& k, bool d)               const { const Value& v = (*this)[k]; return v.is_null() ? d : v.as_bool(); }
    std::string get(const std::string& k, const std::string& d) const { const Value& v = (*this)[k]; return v.is_null() ? d : v.as_string(); }
    std::string get(const std::string& k, const char* d)        const { return get(k, std::string(d)); }

    static Value make_bool(bool b)              { Value v; v.type_ = Type::Bool;   v.b_ = b; return v; }
    static Value make_number(double n)          { Value v; v.type_ = Type::Number; v.n_ = n; return v; }
    static Value make_string(std::string s)     { Value v; v.type_ = Type::String; v.s_ = std::move(s); return v; }
    static Value make_array(std::vector<Value> a){ Value v; v.type_ = Type::Array;  v.a_ = std::move(a); return v; }
    static Value make_object(std::map<std::string, Value> o) { Value v; v.type_ = Type::Object; v.o_ = std::move(o); return v; }

    /** Set or replace an object member (used for command-line overrides). */
    void set(const std::string& key, Value v)
    {
        if (type_ == Type::Null) type_ = Type::Object;
        expect(Type::Object, "object");
        o_[key] = std::move(v);
    }
    Value& member(const std::string& key)
    {
        if (type_ == Type::Null) type_ = Type::Object;
        expect(Type::Object, "object");
        return o_[key];
    }

private:
    void expect(Type t, const char* what) const
    {
        if (type_ != t) throw std::runtime_error(std::string("json: value is not a ") + what);
    }

    Type                         type_ = Type::Null;
    bool                         b_    = false;
    double                       n_    = 0.0;
    std::string                  s_;
    std::vector<Value>           a_;
    std::map<std::string, Value> o_;
};

namespace detail {

class Parser
{
public:
    explicit Parser(const std::string& text) : s_(text) {}

    Value parse()
    {
        Value v = value();
        ws();
        if (i_ != s_.size()) fail("unexpected trailing characters");
        return v;
    }

private:
    [[noreturn]] void fail(const std::string& msg) const
    {
        std::size_t line = 1;
        for (std::size_t k = 0; k < i_ && k < s_.size(); ++k) if (s_[k] == '\n') ++line;
        throw std::runtime_error("json: " + msg + " (line " + std::to_string(line) + ")");
    }

    void ws()
    {
        for (;;) {
            while (i_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[i_]))) ++i_;
            if (i_ + 1 < s_.size() && s_[i_] == '/' && s_[i_ + 1] == '/') {
                while (i_ < s_.size() && s_[i_] != '\n') ++i_;
                continue;
            }
            return;
        }
    }

    bool consume(const char* word)
    {
        const std::string w(word);
        if (s_.compare(i_, w.size(), w) == 0) { i_ += w.size(); return true; }
        return false;
    }

    Value value()
    {
        ws();
        if (i_ >= s_.size()) fail("unexpected end of input");
        const char c = s_[i_];
        if (c == '{') return object();
        if (c == '[') return array();
        if (c == '"') return Value::make_string(string());
        if (consume("true"))  return Value::make_bool(true);
        if (consume("false")) return Value::make_bool(false);
        if (consume("null"))  return Value();
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return number();
        fail(std::string("unexpected character '") + c + "'");
    }

    Value object()
    {
        std::map<std::string, Value> members;
        ++i_; ws();
        if (i_ < s_.size() && s_[i_] == '}') { ++i_; return Value::make_object(std::move(members)); }
        for (;;) {
            ws();
            if (i_ >= s_.size() || s_[i_] != '"') fail("expected a string key");
            std::string key = string();
            ws();
            if (i_ >= s_.size() || s_[i_] != ':') fail("expected ':'");
            ++i_;
            members[key] = value();
            ws();
            if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
            if (i_ < s_.size() && s_[i_] == '}') { ++i_; break; }
            fail("expected ',' or '}'");
        }
        return Value::make_object(std::move(members));
    }

    Value array()
    {
        std::vector<Value> items;
        ++i_; ws();
        if (i_ < s_.size() && s_[i_] == ']') { ++i_; return Value::make_array(std::move(items)); }
        for (;;) {
            items.push_back(value());
            ws();
            if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
            if (i_ < s_.size() && s_[i_] == ']') { ++i_; break; }
            fail("expected ',' or ']'");
        }
        return Value::make_array(std::move(items));
    }

    std::string string()
    {
        std::string out;
        ++i_;  // opening quote
        while (i_ < s_.size() && s_[i_] != '"') {
            char c = s_[i_++];
            if (c != '\\') { out += c; continue; }
            if (i_ >= s_.size()) break;
            const char e = s_[i_++];
            switch (e) {
                case '"': out += '"'; break;   case '\\': out += '\\'; break;
                case '/': out += '/'; break;   case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;  case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;  case 't': out += '\t'; break;
                case 'u': {
                    if (i_ + 4 > s_.size()) fail("bad \\u escape");
                    const unsigned cp = static_cast<unsigned>(std::strtoul(s_.substr(i_, 4).c_str(), nullptr, 16));
                    i_ += 4;
                    if (cp < 0x80) out += static_cast<char>(cp);
                    else if (cp < 0x800) { out += static_cast<char>(0xC0 | (cp >> 6)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
                    else { out += static_cast<char>(0xE0 | (cp >> 12)); out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
                    break;
                }
                default: fail("bad escape sequence");
            }
        }
        if (i_ >= s_.size()) fail("unterminated string");
        ++i_;  // closing quote
        return out;
    }

    Value number()
    {
        const char* begin = s_.c_str() + i_;
        char* end = nullptr;
        const double d = std::strtod(begin, &end);
        if (end == begin) fail("bad number");
        i_ += static_cast<std::size_t>(end - begin);
        return Value::make_number(d);
    }

    const std::string& s_;
    std::size_t        i_ = 0;
};

} // namespace detail

inline Value parse(const std::string& text) { return detail::Parser(text).parse(); }

inline Value parse_file(const std::string& path)
{
    std::ifstream f(path);
    if (!f) throw std::runtime_error("json: cannot open " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    try {
        return parse(ss.str());
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string(e.what()) + " in " + path);
    }
}

/** Parse a command-line literal: JSON if it parses, otherwise a plain string. */
inline Value parse_literal(const std::string& text)
{
    try { return parse(text); } catch (...) { return Value::make_string(text); }
}

} // namespace json
} // namespace sample

#endif // SAMPLE_CORE_JSON_H
