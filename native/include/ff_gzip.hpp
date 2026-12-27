#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ff {

bool is_gzip_bytes(const uint8_t* data, size_t len);
std::vector<uint8_t> gzip_compress(const uint8_t* data, size_t len);
std::vector<uint8_t> gzip_decompress(const uint8_t* data, size_t len, size_t limit = SIZE_MAX);

}  // namespace ff
