#include "../src/upload_survivors.hpp"
#include "../src/report_recovery.hpp"
#include <random>

#include <array>
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>

int main() {
    std::mt19937 rng(42);
    std::vector<uint8_t> raw(790 * 24);
    for (auto& b : raw) b = static_cast<uint8_t>(rng());
    raw[0] = 0x1f;
    raw[1] = 0x8b;
    raw[2] = 0xff;
    for (bool compress : {true, false}) {
        auto wire = ff::detail::upload_wrapper(raw, compress);
        if (wire.size() <= raw.size() || ff::gzip_decompress(wire.data(), wire.size()) != raw) return 1;
    }
    raw[0] = 0;
    if (!ff::detail::upload_wrapper(raw, true).empty()) return 1;
    if (ff::detail::upload_wrapper(std::vector<uint8_t>(1024), true).empty()) return 1;
    raw = {0x1f, 0x8b, 0xff};
    auto small = ff::detail::upload_wrapper(raw, true);
    if (ff::gzip_decompress(small.data(), small.size()) != raw) return 1;

    const char* missing = "HTTP 400 POST /api/v3/report: referenced blob_hash abc not found on server";
    int attempts = 0, resets = 0;
    int result = ff::detail::submit_gpu_batch([&] {
        if (++attempts == 1) throw std::runtime_error(missing);
        return 42;
    }, [&] { ++resets; });
    if (result != 42 || attempts != 2 || resets != 1) return 1;
    for (const char* error : {missing, "timeout"}) {
        attempts = resets = 0;
        try {
            ff::detail::submit_gpu_batch([&]() -> int {
                ++attempts;
                throw std::runtime_error(error);
            }, [&] { ++resets; });
            return 1;
        } catch (const std::runtime_error&) {
            if (attempts != (error == missing ? 2 : 1) || resets != attempts - 1) return 1;
        }
    }
    ff::detail::ReportWatchdog watchdog;
    for (int delay : {0, 0, 1, 2, 4, 8, 16, 32, 32})
        if (watchdog.observe(false) != delay) return 1;
    if (watchdog.observe(true) || watchdog.observe(false)) return 1;

    using ff::detail::upload_survivors;
    upload_survivors(0, [](std::size_t) { throw std::logic_error("unexpected upload"); });
    std::array<int, 16> visits{};
    std::mutex mu;
    std::condition_variable cv;
    int active = 0, peak = 0;
    upload_survivors(visits.size(), [&](std::size_t i) {
        std::unique_lock<std::mutex> lock(mu);
        peak = std::max(peak, ++active);
        cv.notify_all();
        if (!cv.wait_for(lock, std::chrono::seconds(5), [&] { return peak >= 4; }))
            throw std::runtime_error("uploads serialized");
        ++visits.at(i);
        --active;
    });
    if (peak != 4 || active != 0) return 1;
    for (int count : visits) if (count != 1) return 1;

    // Exercise exceptions in both the caller and helper threads. No work
    // may still be running when the report code handles an upload failure.
    for (std::size_t count : {1, 12, 16}) {
        std::atomic<int> in_flight{0};
        try {
            upload_survivors(count, [&](std::size_t i) {
                if (i == count / 2) throw std::runtime_error("simulated failure");
                ++in_flight;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                --in_flight;
            });
            return 1;
        } catch (const std::runtime_error&) {
            if (in_flight != 0) return 1;
        }
    }
    std::cout << "GPU upload concurrency and failure tests passed\n";
}
