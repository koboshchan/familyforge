#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <future>
#include <vector>

namespace ff::detail {

// Called inside the single pending GPU report. Use that thread plus up to
// three helpers. The caller owns all items and can emit them in rank order
// once every upload succeeds. A failed upload must abort the entire report.
template<class Upload>
void upload_survivors(std::size_t count, Upload upload, std::size_t max_parallel = 4) {
    if (!count) return;
    const auto lanes = std::min(count, std::max<std::size_t>(1, max_parallel));
    std::atomic<std::size_t> next{0};
    auto run = [&] {
        try {
            for (;;) {
                auto i = next.fetch_add(1);
                if (i >= count) return;
                upload(i);
            }
        } catch (...) {
            next.store(count);
            throw;
        }
    };

    // launch::async futures also join during unwinding, before next and
    // upload go out of scope or the worker releases the failed lease.
    std::vector<std::future<void>> helpers;
    helpers.reserve(lanes - 1);
    for (std::size_t i = 1; i < lanes; ++i) {
        helpers.push_back(std::async(std::launch::async, run));
    }
    run();
    for (auto& task : helpers) task.get();
}

}  // namespace ff::detail
