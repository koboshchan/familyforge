#include "ff_cuda.hpp"
#include "ff_sha256.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    if (argc < 4 || !ff::cuda_is_available_native()) {
        std::fprintf(stderr, "Requires CUDA or Metal. Usage: ff_stage1_bench batch repeats n [n ...]\n");
        return 2;
    }
    const int batch = std::stoi(argv[1]), repeats = std::stoi(argv[2]);
    if (batch < 1 || repeats < 1) return 2;
    std::puts("n,batch,steps,rep,stage_ms,wall_ms,digest");
    for (int arg = 3; arg < argc; ++arg) {
        const int n = std::stoi(argv[arg]);
        if (n < 1 || n > 1024) return 2;
        auto profile = ff::detect_cuda_profile_native(n);
        const int side = static_cast<int>(std::ceil(std::sqrt(n)));
        std::mt19937 rng(42);
        auto jitter = [&] { return (static_cast<int>(rng() % 201) - 100) * 0.0005; };
        std::vector<ff::Layout> seeds(std::min(batch, 64), ff::Layout(n));
        for (auto& layout : seeds) {
            for (int i = 0; i < n; ++i)
                layout[i] = {i % side + jitter(), i / side + jitter(), jitter()};
        }
        for (int rep = 0; rep <= repeats; ++rep) {
            const auto start = std::chrono::steady_clock::now();
            auto out = ff::relax_stage1_only_cuda(seeds, side, profile, batch, 0, 42);
            const auto elapsed = std::chrono::steady_clock::now() - start;
            if (rep == 0) continue;
            if (out.p_top.empty() || out.batch_size != batch) return 1;
            std::vector<uint8_t> bytes;
            for (size_t i = 0; i < out.p_top.size(); ++i) {
                if (static_cast<int>(out.p_top[i].size()) != n || !std::isfinite(out.L_top.at(i)) ||
                    !std::isfinite(out.gap_top.at(i))) throw std::runtime_error("invalid survivor");
                auto raw = ff::encode_f64_layout(out.p_top[i]);
                bytes.insert(bytes.end(), raw.begin(), raw.end());
                auto append = [&](const auto& value) {
                    auto p = reinterpret_cast<const uint8_t*>(&value);
                    bytes.insert(bytes.end(), p, p + sizeof(value));
                };
                append(out.orig_indices.at(i));
                append(out.L_top[i]);
                append(out.gap_top[i]);
            }
            std::printf("%d,%d,%d,%d,%.4f,%.4f,%s\n", n, batch, profile.stage1_steps, rep,
                        out.stage1_sec * 1000, std::chrono::duration<double, std::milli>(elapsed).count(),
                        ff::sha256_hex(bytes).c_str());
            std::fflush(stdout);
        }
    }
}
