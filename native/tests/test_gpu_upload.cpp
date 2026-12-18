#include "../src/upload_survivors.hpp"

#include <array>
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>

int main() {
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
