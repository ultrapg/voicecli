#pragma once

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace voxcpm2 {
namespace json {

struct Value {
    enum Type { Null, Bool, Number, String, Array, Object };

    Type type = Null;
    bool bool_val = false;
    double num_val = 0.0;
    int64_t int_val = 0;
    bool is_int = false;
    std::string str_val;
    std::vector<Value> arr_val;
    std::vector<std::pair<std::string, Value>> obj_val;

    const Value * find(std::string_view key) const {
        if (type != Object) return nullptr;
        for (const auto & kv : obj_val) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    std::string as_string(const std::string & def = "") const {
        return type == String ? str_val : def;
    }

    int64_t as_i64(int64_t def = 0) const {
        if (type != Number) return def;
        return is_int ? int_val : static_cast<int64_t>(num_val);
    }

    double as_f64(double def = 0.0) const {
        if (type != Number) return def;
        return num_val;
    }

    bool as_bool(bool def = false) const {
        return type == Bool ? bool_val : def;
    }

    std::string opt_str(std::string_view key, const std::string & def = "") const {
        const Value * v = find(key);
        return v ? v->as_string(def) : def;
    }

    int64_t opt_i64(std::string_view key, int64_t def = 0) const {
        const Value * v = find(key);
        return v ? v->as_i64(def) : def;
    }

    double opt_f64(std::string_view key, double def = 0.0) const {
        const Value * v = find(key);
        return v ? v->as_f64(def) : def;
    }

    bool opt_bool(std::string_view key, bool def = false) const {
        const Value * v = find(key);
        return v ? v->as_bool(def) : def;
    }
};

class Cursor {
public:
    Cursor(const char * data, size_t len) : p_(data), end_(data + len) {}

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) {
            ++p_;
        }
    }

    bool eof() const { return p_ >= end_; }
    char peek() const { return p_ < end_ ? *p_ : '\0'; }
    bool consume(char c) {
        skip_ws();
        if (p_ < end_ && *p_ == c) {
            ++p_;
            return true;
        }
        return false;
    }

    static void append_utf8(std::string & out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t & val) {
        if (p_ + 4 > end_) return false;
        val = 0;
        for (int i = 0; i < 4; ++i) {
            char c = p_[i];
            uint32_t d = 0;
            if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
            else return false;
            val = (val << 4) | d;
        }
        p_ += 4;
        return true;
    }

    bool parse_string(std::string & out) {
        skip_ws();
        if (p_ >= end_ || *p_ != '"') return false;
        ++p_;
        out.clear();
        while (p_ < end_) {
            const char c = *p_++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= end_) return false;
                const char esc = *p_++;
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF && p_ + 2 <= end_ && p_[0] == '\\' && p_[1] == 'u') {
                            const char * saved = p_;
                            p_ += 2;
                            uint32_t low = 0;
                            if (parse_hex4(low) && low >= 0xDC00 && low <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                            } else {
                                p_ = saved;
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        out.push_back(esc);
                        break;
                }
            } else {
                // Fast scan run of unescaped bytes
                const char * start = p_ - 1;
                while (p_ < end_ && *p_ != '"' && *p_ != '\\') {
                    ++p_;
                }
                out.append(start, static_cast<size_t>(p_ - start));
            }
        }
        return false;
    }

    bool parse_number(double & dval, int64_t & ival, bool & is_int) {
        skip_ws();
        if (p_ >= end_) return false;
        const char * start = p_;
        bool has_dot_or_exp = false;
        if (*p_ == '-') ++p_;
        while (p_ < end_ && (*p_ >= '0' && *p_ <= '9')) ++p_;
        if (p_ < end_ && *p_ == '.') {
            has_dot_or_exp = true;
            ++p_;
            while (p_ < end_ && (*p_ >= '0' && *p_ <= '9')) ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            has_dot_or_exp = true;
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            while (p_ < end_ && (*p_ >= '0' && *p_ <= '9')) ++p_;
        }
        if (p_ == start) return false;
        std::string tmp(start, static_cast<size_t>(p_ - start));
        dval = std::strtod(tmp.c_str(), nullptr);
        if (!has_dot_or_exp) {
            ival = std::strtoll(tmp.c_str(), nullptr, 10);
            is_int = true;
        } else {
            ival = static_cast<int64_t>(dval);
            is_int = false;
        }
        return true;
    }

    bool parse_value(Value & out, int depth = 0) {
        if (depth > 64) return false;
        skip_ws();
        if (p_ >= end_) return false;
        const char c = *p_;
        if (c == '"') {
            out = Value{};
            out.type = Value::String;
            return parse_string(out.str_val);
        }
        if (c == '{') {
            ++p_;
            out = Value{};
            out.type = Value::Object;
            skip_ws();
            if (p_ < end_ && *p_ == '}') {
                ++p_;
                return true;
            }
            while (p_ < end_) {
                std::string key;
                if (!parse_string(key)) return false;
                if (!consume(':')) return false;
                Value val;
                if (!parse_value(val, depth + 1)) return false;
                out.obj_val.emplace_back(std::move(key), std::move(val));
                skip_ws();
                if (p_ < end_ && *p_ == ',') {
                    ++p_;
                    continue;
                }
                if (p_ < end_ && *p_ == '}') {
                    ++p_;
                    return true;
                }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++p_;
            out = Value{};
            out.type = Value::Array;
            skip_ws();
            if (p_ < end_ && *p_ == ']') {
                ++p_;
                return true;
            }
            while (p_ < end_) {
                Value elem;
                if (!parse_value(elem, depth + 1)) return false;
                out.arr_val.push_back(std::move(elem));
                skip_ws();
                if (p_ < end_ && *p_ == ',') {
                    ++p_;
                    continue;
                }
                if (p_ < end_ && *p_ == ']') {
                    ++p_;
                    return true;
                }
                return false;
            }
            return false;
        }
        if (c == 't' && p_ + 4 <= end_ && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4;
            out = Value{};
            out.type = Value::Bool;
            out.bool_val = true;
            return true;
        }
        if (c == 'f' && p_ + 5 <= end_ && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5;
            out = Value{};
            out.type = Value::Bool;
            out.bool_val = false;
            return true;
        }
        if (c == 'n' && p_ + 4 <= end_ && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4;
            out = Value{};
            out.type = Value::Null;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            out = Value{};
            out.type = Value::Number;
            return parse_number(out.num_val, out.int_val, out.is_int);
        }
        return false;
    }

    bool skip_value(int depth = 0) {
        if (depth > 64) return false;
        skip_ws();
        if (p_ >= end_) return false;
        const char c = *p_;
        if (c == '"') {
            std::string dummy;
            return parse_string(dummy);
        }
        if (c == '{') {
            ++p_;
            skip_ws();
            if (p_ < end_ && *p_ == '}') { ++p_; return true; }
            while (p_ < end_) {
                std::string dummy;
                if (!parse_string(dummy)) return false;
                if (!consume(':')) return false;
                if (!skip_value(depth + 1)) return false;
                skip_ws();
                if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                if (p_ < end_ && *p_ == '}') { ++p_; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++p_;
            skip_ws();
            if (p_ < end_ && *p_ == ']') { ++p_; return true; }
            while (p_ < end_) {
                if (!skip_value(depth + 1)) return false;
                skip_ws();
                if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                if (p_ < end_ && *p_ == ']') { ++p_; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && p_ + 4 <= end_ && std::memcmp(p_, "true", 4) == 0) { p_ += 4; return true; }
        if (c == 'f' && p_ + 5 <= end_ && std::memcmp(p_, "false", 5) == 0) { p_ += 5; return true; }
        if (c == 'n' && p_ + 4 <= end_ && std::memcmp(p_, "null", 4) == 0) { p_ += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            double d = 0; int64_t iv = 0; bool ii = false;
            return parse_number(d, iv, ii);
        }
        return false;
    }

private:
    const char * p_;
    const char * end_;
};

inline bool parse(std::string_view text, Value & out) {
    Cursor cur(text.data(), text.size());
    return cur.parse_value(out);
}

inline std::string escape_string(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

} // namespace json
} // namespace voxcpm2
