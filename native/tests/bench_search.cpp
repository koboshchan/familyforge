#include "ff_families.hpp"
#include "ff_sha256.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
ff::Layout fixture(int n) {
    int side = static_cast<int>(std::ceil(std::sqrt(n)));
    ff::Layout p(n);
    for (int i = 0; i < n; ++i) {
        p[i] = {(i % side) * 1.03, (i / side) * 1.03, i % 3 == 0 ? 0.08 : 0.0};
    }
    return ff::inflated_layout(p, 1e-6).p;
}

// Keep output verification outside the timer. Compare digests on the same toolchain.
template<class Run>
void measure(int n, const char* label, Run run) {
    using Clock = std::chrono::steady_clock;
    std::vector<double> times;
    std::string expected;
    for (int rep = 0; rep <= 5; ++rep) {
        auto start = Clock::now();
        auto layouts = run();
        auto end = Clock::now();
        if (layouts.empty()) throw std::runtime_error("empty result");
        std::string signature;
        for (const auto& p : layouts) {
            if (static_cast<int>(p.size()) != n) throw std::runtime_error("wrong layout size");
            signature += ff::sha256_hex(ff::encode_f64_layout(p));
            signature += ff::layout_basin_hash(p);
        }
        if (rep == 0) {
            expected = ff::sha256_hex(signature);
        } else {
            if (ff::sha256_hex(signature) != expected) throw std::runtime_error("output changed");
            times.push_back(std::chrono::duration<double, std::milli>(end - start).count());
        }
    }
    std::sort(times.begin(), times.end());
    std::printf("%d,%s,%.4f,%s\n", n, label, times[times.size() / 2], expected.c_str());
    std::fflush(stdout);
}
} // namespace

int main() {
    std::puts("n,operation,median_ms,layout_digest");
    for (int n : {39, 147, 503}) {
        int k = static_cast<int>(std::ceil(std::sqrt(n)));
        std::vector<ff::Layout> parents{fixture(n), fixture(n + 1), fixture(n + 2 * k - 1)};
        double side = ff::bounding_extent(parents[0]);
        measure(n, "crop", [&] {
            auto crop = ff::compact_k_subset(parents[1], n);
            return std::vector<ff::Layout>{std::move(crop.value().first)};
        });
        for (auto family : {"dual_axis_konig", "motif_step_surgical"}) {
            measure(n, family, [&] {
                return ff::run_cpu_family_search_cpp(n, family, side, side, 42, 64, parents, {}, nullptr).pack;
            });
        }
    }
}
