#include "ff_json.hpp"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace ff {
namespace {

struct Parser {
    std::string_view sv;
    size_t pos = 0;

    void skip_ws() {
        while (pos < sv.size() && (sv[pos] == ' ' || sv[pos] == '\t' || sv[pos] == '\r' || sv[pos] == '\n')) {
            ++pos;
        }
    }

    char peek() {
        skip_ws();
        if (pos >= sv.size()) throw std::runtime_error("JSON: unexpected EOF");
        return sv[pos];
    }

    char get() {
        char c = peek();
        ++pos;
        return c;
    }

    std::string parse_str() {
        if (get() != '"') throw std::runtime_error("JSON: expected '\"'");
        std::string out;
        while (pos < sv.size()) {
            char c = sv[pos++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos >= sv.size()) throw std::runtime_error("JSON: truncated escape");
                char e = sv[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos + 4 > sv.size()) throw std::runtime_error("JSON: truncated \\u");
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = sv[pos++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(10 + h - 'A');
                            else throw std::runtime_error("JSON: bad hex in \\u");
                        }
                        if (cp <= 0x7Fu) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp <= 0x7FFu) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("JSON: unterminated string");
    }

    JsonValue parse_val() {
        char c = peek();
        if (c == '"') return JsonValue(parse_str());
        if (c == '{') {
            ++pos;
            JsonValue obj = JsonValue::object();
            if (peek() == '}') { ++pos; return obj; }
            while (true) {
                std::string k = parse_str();
                if (get() != ':') throw std::runtime_error("JSON: expected ':'");
                obj.obj_val[std::move(k)] = parse_val();
                char sep = get();
                if (sep == '}') break;
                if (sep != ',') throw std::runtime_error("JSON: expected ',' or '}'");
            }
            return obj;
        }
        if (c == '[') {
            ++pos;
            JsonValue arr = JsonValue::array();
            if (peek() == ']') { ++pos; return arr; }
            while (true) {
                arr.arr_val.push_back(parse_val());
                char sep = get();
                if (sep == ']') break;
                if (sep != ',') throw std::runtime_error("JSON: expected ',' or ']'");
            }
            return arr;
        }
        if (c == 't') {
            if (sv.substr(pos, 4) != "true") throw std::runtime_error("JSON: bad true");
            pos += 4;
            return JsonValue(true);
        }
        if (c == 'f') {
            if (sv.substr(pos, 5) != "false") throw std::runtime_error("JSON: bad false");
            pos += 5;
            return JsonValue(false);
        }
        if (c == 'n') {
            if (sv.substr(pos, 4) != "null") throw std::runtime_error("JSON: bad null");
            pos += 4;
            return JsonValue(nullptr);
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            size_t start = pos;
            bool is_float = false;
            if (sv[pos] == '-') ++pos;
            while (pos < sv.size() && std::isdigit(static_cast<unsigned char>(sv[pos]))) ++pos;
            if (pos < sv.size() && sv[pos] == '.') {
                is_float = true;
                ++pos;
                while (pos < sv.size() && std::isdigit(static_cast<unsigned char>(sv[pos]))) ++pos;
            }
            if (pos < sv.size() && (sv[pos] == 'e' || sv[pos] == 'E')) {
                is_float = true;
                ++pos;
                if (pos < sv.size() && (sv[pos] == '+' || sv[pos] == '-')) ++pos;
                while (pos < sv.size() && std::isdigit(static_cast<unsigned char>(sv[pos]))) ++pos;
            }
            std::string tok(sv.substr(start, pos - start));
            if (!is_float) {
                char* endp = nullptr;
                long long iv = std::strtoll(tok.c_str(), &endp, 10);
                if (endp && *endp == '\0') {
                    return JsonValue(static_cast<int64_t>(iv));
                }
            }
            char* endp = nullptr;
            double dv = std::strtod(tok.c_str(), &endp);
            if (!endp || *endp != '\0') throw std::runtime_error("JSON: invalid number");
            return JsonValue(dv);
        }
        throw std::runtime_error("JSON: unexpected character");
    }
};

void escape_str(std::string& out, const std::string& s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

void dump_rec(std::string& out, const JsonValue& v) {
    switch (v.kind) {
        case JsonValue::Kind::Null: out += "null"; break;
        case JsonValue::Kind::Bool: out += (v.b_val ? "true" : "false"); break;
        case JsonValue::Kind::Int: out += std::to_string(v.i_val); break;
        case JsonValue::Kind::Double: {
            if (!std::isfinite(v.d_val)) {
                out += "0.0";
            } else {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.17g", v.d_val);
                out += buf;
            }
            break;
        }
        case JsonValue::Kind::String: escape_str(out, v.s_val); break;
        case JsonValue::Kind::Array: {
            out.push_back('[');
            for (size_t i = 0; i < v.arr_val.size(); ++i) {
                if (i > 0) out.push_back(',');
                dump_rec(out, v.arr_val[i]);
            }
            out.push_back(']');
            break;
        }
        case JsonValue::Kind::Object: {
            out.push_back('{');
            bool first = true;
            for (const auto& kv : v.obj_val) {
                if (!first) out.push_back(',');
                first = false;
                escape_str(out, kv.first);
                out.push_back(':');
                dump_rec(out, kv.second);
            }
            out.push_back('}');
            break;
        }
    }
}

}  // namespace

JsonValue JsonValue::parse(std::string_view text) {
    Parser p{text, 0};
    JsonValue v = p.parse_val();
    p.skip_ws();
    return v;
}

std::string JsonValue::dump() const {
    std::string out;
    out.reserve(256);
    dump_rec(out, *this);
    return out;
}

}  // namespace ff
