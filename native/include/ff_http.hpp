#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace ff {

struct HttpResponse {
    int status = 0;
    std::map<std::string, std::string> headers;  // lowercase keys
    std::vector<uint8_t> body;

    std::string body_text() const {
        return std::string(reinterpret_cast<const char*>(body.data()), body.size());
    }
};

HttpResponse http_request(
    const std::string& method,
    const std::string& full_url,
    const std::vector<std::pair<std::string, std::string>>& headers = {},
    const uint8_t* body = nullptr,
    size_t body_len = 0,
    int timeout_ms = 30000);

}  // namespace ff
