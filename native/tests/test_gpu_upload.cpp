#include "../src/upload_survivors.hpp"
#include "../src/report_recovery.hpp"
#include "../src/gpu_report_queue.hpp"
#include "ff_cuda.hpp"
#include <random>

#include <array>
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>

int main() {
    ff::CudaGPUProfile p;
    p.backend = "cuda";
    p.cc_major = 12;
    p.sm_count = 170;
    p.vram_gb = 32;
    p.free_vram_gb = 25;
    p.use_bf16 = true;
    auto profile = [&](int n) { return ff::derive_cuda_profile_for_n(p, n); };
    if (profile(150).stage1_batch != 4096 || profile(151).stage1_batch != 3072 ||
        profile(500).stage1_batch != 3072 || profile(501).stage1_batch != 2048 ||
        profile(501).stage2_batch != 96 || profile(501).stage1_steps != 280 ||
        ff::derive_cuda_profile_for_n(p, 501, 128).stage1_batch != 128) return 1;
    p.free_vram_gb = 4;
    if (profile(730).stage1_batch != 1024) return 1;
    p.free_vram_gb = 10;
    p.sm_count = 56;
    if (profile(730).stage1_batch != 1024) return 1;
    p.cc_major = 8;
    p.vram_gb = 12;
    if (profile(334).stage1_batch != 1536 || profile(730).stage1_batch != 768) return 1;

    // Hold all slots, then release the last one. The producer must block
    // until a completion, and must not wait for the oldest report.
    using namespace std::chrono_literals;
    ff::detail::GpuReportQueue queue;
    std::promise<void> slow, fast;
    auto blocked = slow.get_future().share();
    auto last = fast.get_future().share();
    for (size_t i = 1; i < queue.capacity; ++i)
        queue.submit([&] { blocked.wait(); });
    queue.submit([&] { last.wait(); });
    auto next = std::async(std::launch::async, [&] { queue.submit([] {}); });
    bool held = next.wait_for(50ms) == std::future_status::timeout;
    fast.set_value();
    bool resumed = next.wait_for(5s) == std::future_status::ready;
    slow.set_value();
    next.get();
    queue.drain();
    if (!held || !resumed) return 1;
    std::atomic<bool> completed{false};
    queue.submit([&] { std::this_thread::sleep_for(20ms); completed = true; });
    queue.submit([] { throw std::runtime_error("failed report"); });
    try {
        queue.drain();
        return 1;
    } catch (const std::runtime_error&) {
        if (!completed) return 1;
    }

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

    // A compressed lease must respect the output bound even when the trailer
    // understates its size. Include a repeated match ending at the last byte.
    raw.assign(100000, 42);
    auto pack = ff::gzip_compress(raw.data(), raw.size());
    if (ff::gzip_decompress(pack.data(), pack.size(), raw.size()) != raw) return 1;
    for (int pass = 0; pass < 2; ++pass) {
        if (pass) std::fill(pack.end() - 4, pack.end(), 0);
        try {
            ff::gzip_decompress(pack.data(), pack.size(), raw.size() - 1);
            return 1;
        } catch (const std::runtime_error& e) {
            if (std::string_view(e.what()) != "gzip: output too large") return 1;
        }
    }

    const char* missing = "HTTP 400 POST /api/v3/report: referenced blob_hash abc not found on server";
    int attempts = 0;
    int result = ff::detail::submit_gpu_batch([&] {
        if (++attempts == 1) throw std::runtime_error(missing);
        return 42;
    });
    if (result != 42 || attempts != 2) return 1;
    for (const char* error : {missing, "timeout"}) {
        attempts = 0;
        try {
            ff::detail::submit_gpu_batch([&]() -> int {
                ++attempts;
                throw std::runtime_error(error);
            });
            return 1;
        } catch (const std::runtime_error&) {
            if (attempts != (error == missing ? 2 : 1)) return 1;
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
