#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ff {

std::string sha256_hex(const uint8_t* data, size_t len);
std::string sha256_hex(std::string_view sv);
std::string sha256_hex(const std::vector<uint8_t>& buf);

}  // namespace ff
