#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace ff {

struct JsonValue {
    enum class Kind { Null, Bool, Int, Double, String, Array, Object };

    Kind kind = Kind::Null;
    bool b_val = false;
    int64_t i_val = 0;
    double d_val = 0.0;
    std::string s_val;
    std::vector<JsonValue> arr_val;
    std::map<std::string, JsonValue> obj_val;

    JsonValue() = default;
    JsonValue(std::nullptr_t) : kind(Kind::Null) {}
    JsonValue(bool b) : kind(Kind::Bool), b_val(b) {}
    JsonValue(int v) : kind(Kind::Int), i_val(v), d_val(v) {}
    JsonValue(int64_t v) : kind(Kind::Int), i_val(v), d_val(static_cast<double>(v)) {}
    JsonValue(double v) : kind(Kind::Double), i_val(static_cast<int64_t>(v)), d_val(v) {}
    JsonValue(const char* s) : kind(Kind::String), s_val(s ? s : "") {}
    JsonValue(std::string s) : kind(Kind::String), s_val(std::move(s)) {}
    JsonValue(std::string_view s) : kind(Kind::String), s_val(s) {}

    static JsonValue array(std::vector<JsonValue> a = {}) {
        JsonValue v;
        v.kind = Kind::Array;
        v.arr_val = std::move(a);
        return v;
    }

    static JsonValue object(std::map<std::string, JsonValue> o = {}) {
        JsonValue v;
        v.kind = Kind::Object;
        v.obj_val = std::move(o);
        return v;
    }

    bool is_null() const { return kind == Kind::Null; }
    bool is_bool() const { return kind == Kind::Bool; }
    bool is_number() const { return kind == Kind::Int || kind == Kind::Double; }
    bool is_string() const { return kind == Kind::String; }
    bool is_array() const { return kind == Kind::Array; }
    bool is_object() const { return kind == Kind::Object; }

    bool as_bool(bool def = false) const { return is_bool() ? b_val : def; }
    int64_t as_int64(int64_t def = 0) const {
        if (kind == Kind::Int) return i_val;
        if (kind == Kind::Double) return static_cast<int64_t>(d_val);
        return def;
    }
    int as_int(int def = 0) const { return static_cast<int>(as_int64(def)); }
    double as_double(double def = 0.0) const {
        if (kind == Kind::Double) return d_val;
        if (kind == Kind::Int) return static_cast<double>(i_val);
        return def;
    }
    const std::string& as_string() const {
        static const std::string empty;
        return is_string() ? s_val : empty;
    }

    bool contains(const std::string& key) const {
        return is_object() && obj_val.find(key) != obj_val.end();
    }

    const JsonValue& operator[](const std::string& key) const {
        static const JsonValue null_v;
        if (!is_object()) return null_v;
        auto it = obj_val.find(key);
        return (it != obj_val.end()) ? it->second : null_v;
    }

    JsonValue& operator[](const std::string& key) {
        if (kind != Kind::Object) {
            kind = Kind::Object;
            obj_val.clear();
        }
        return obj_val[key];
    }

    void push_back(JsonValue v) {
        if (kind != Kind::Array) {
            kind = Kind::Array;
            arr_val.clear();
        }
        arr_val.push_back(std::move(v));
    }

    static JsonValue parse(std::string_view text);
    std::string dump() const;
};

}  // namespace ff
