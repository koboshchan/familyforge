#pragma once

#include "ff_gzip.hpp"
#include <stdexcept>
#include <string_view>

namespace ff::detail {

// The server sniffs gzip by magic alone. Even incompressible binary
// layouts starting with those bytes need an unambiguous outer wrapper.
inline std::vector<uint8_t> upload_wrapper(const std::vector<uint8_t>& raw, bool compress) {
    const bool ambiguous = is_gzip_bytes(raw.data(), raw.size());
    if (!ambiguous && (!compress || raw.size() < 512)) return {};
    auto gz = gzip_compress(raw.data(), raw.size());
    if (!ambiguous && gz.size() >= raw.size()) return {};
    return gz;
}

// Retry only a definitive pre-ingestion rejection, never a lost reply.
template<class Submit>
auto submit_gpu_batch(Submit submit) {
    try {
        return submit();
    } catch (const std::exception& e) {
        std::string_view msg(e.what());
        if (msg.find("HTTP 400 POST /api/v3/report: referenced blob_hash ") == std::string_view::npos ||
            msg.find("not found on server") == std::string_view::npos) throw;
        // The pending batch still owns its layouts and will upload them again.
    }
    return submit();
}

// One serialized GPU report stream. Slow down repeated re-leases even
// when the scheduler rotates among several failing targets.
struct ReportWatchdog {
    int failures = 0;
    int observe(bool success) {
        if (success) failures = 0;
        else if (failures < 8) ++failures;
        return failures < 3 ? 0 : 1 << (failures - 3);
    }
};
} // namespace ff::detail
