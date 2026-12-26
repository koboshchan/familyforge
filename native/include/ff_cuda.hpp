#pragma once

#include "ff_geometry.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ff {

struct CudaGPUProfile {
    std::string name = "CPU";
    std::string backend = "cpu";
    int device_id = 0;
    double vram_gb = 0.0;
    double free_vram_gb = 0.0;
    bool available = false;
    bool use_bf16 = false;
    bool supports_fp64 = true;
    int cc_major = 0;
    int cc_minor = 0;
    int sm_count = 0;
    int k_neighbors = 28;
    int stage1_batch = 64;
    int stage2_batch = 12;
    int stage1_steps = 280;
    int stage2_alm_outer = 6;
    int stage2_lbfgs_iters = 24;
    double fp64_tflops = 0.15;
    double fp32_tflops = 0.60;
};

struct Stage1CudaOutput {
    std::vector<Layout> p_top;        // Sorted by L_top ascending; uninflated when gap >= -0.045
    std::vector<double> L_top;        // Honest exact float64 safety-inflated zero-overlap side length
    std::vector<double> gap_top;      // Exact all-pairs float64 minimum SAT gap prior to inflation
    std::vector<int> orig_indices;    // Original index in [0, B)
    double stage1_sec = 0.0;
    int batch_size = 0;
    int top_k = 0;
    double gpu_layouts_per_sec = 0.0;
};

struct Stage2CudaOutput {
    std::vector<Layout> p_top;        // Sorted by L_top ascending; exact safety-inflated feasible float64
    std::vector<double> L_top;        // Exact float64 feasible bounding side length
    std::vector<double> gap_top;      // Exact float64 minimum SAT gap prior to final safety inflation
    std::vector<int> orig_indices;    // Original index in [0, B)
    double stage2_sec = 0.0;
    int batch_size = 0;
    double gpu_layouts_per_sec = 0.0;
};

bool cuda_is_available_native();

// Clears thread-local scratch device pointers and resets the CUDA device context after a sticky WDDM/CUDA error.
bool cuda_reset_device_native(int device_id = 0);

CudaGPUProfile detect_cuda_profile_native(int n, int device_id = 0, int batch_override = 0);

// Pure host derivation of per-n batch/neighbor parameters from a cached hardware profile
// (avoids a synchronous helper-process IPC round-trip on every GPU job).
inline CudaGPUProfile derive_cuda_profile_for_n(CudaGPUProfile prof, int n, int batch_override = 0) {
    int b1 = 2048, b2 = 128, k = std::min(28, std::max(1, n - 1));
    int steps1 = 280, outer2 = 6, iters2 = 24;
    if (prof.backend == "metal") {
        b2 = 64;
        if (prof.vram_gb >= 24.0) {
            if (n <= 150) { b1 = 4096; b2 = 128; k = std::min(28, std::max(1, n - 1)); }
            else if (n <= 500) { b1 = 2048; b2 = 96; k = 32; }
            else { b1 = 1024; b2 = 64; k = 32; }
            steps1 = 280; outer2 = 6; iters2 = 24;
        } else if (prof.vram_gb >= 10.0) {
            if (n <= 150) { b1 = 2048; b2 = 64; k = std::min(28, std::max(1, n - 1)); }
            else if (n <= 500) { b1 = 1024; b2 = 48; k = 32; }
            else { b1 = 512; b2 = 32; k = 32; }
            steps1 = 280; outer2 = 6; iters2 = 24;
        } else {
            if (n <= 150) { b1 = 1024; b2 = 48; k = std::min(28, std::max(1, n - 1)); }
            else if (n <= 500) { b1 = 512; b2 = 32; k = 32; }
            else { b1 = 256; b2 = 24; k = 32; }
            steps1 = 260; outer2 = 6; iters2 = 24;
        }
    } else if (prof.vram_gb >= 36.0) {
        if (n <= 120) { b1 = 8192; b2 = 384; k = std::min(28, std::max(1, n - 1)); }
        else if (n <= 300) { b1 = 4096; b2 = 256; k = std::min(28, std::max(1, n - 1)); }
        else if (n <= 600) { b1 = 3072; b2 = 192; k = 32; }
        else { b1 = 2048; b2 = 128; k = 32; }
        steps1 = 300; outer2 = 8; iters2 = 48;
    } else if (prof.vram_gb >= 20.0) {
        if (n <= 150) { b1 = 4096; b2 = 192; k = std::min(28, std::max(1, n - 1)); }
        else if (n <= 500) { b1 = 2048; b2 = 128; k = 32; }
        else { b1 = 1024; b2 = 96; k = 32; }
        // Extra broad waves on large Blackwell GPUs. Keep the original
        // solver and refine parameters, including under memory pressure.
        if (prof.backend == "cuda" && prof.cc_major == 12 && prof.sm_count >= 120 &&
            prof.free_vram_gb >= 8.0 && n > 150) {
            b1 = n <= 500 ? 3072 : 2048;
        }
        steps1 = 280; outer2 = 7; iters2 = 44;
    } else if (prof.use_bf16 && prof.vram_gb >= 11.0) {
        if (n <= 150) { b1 = 3072; b2 = 96; k = std::min(28, std::max(1, n - 1)); }
        else if (n <= 500) { b1 = 1536; b2 = 64; k = 32; }
        else { b1 = 768; b2 = 48; k = 32; }
        steps1 = 280; outer2 = 7; iters2 = 44;
    } else {
        if (n <= 150) { b1 = 2048; b2 = 128; k = std::min(28, std::max(1, n - 1)); }
        else if (n <= 500) { b1 = 1024; b2 = 96; k = 32; }
        else { b1 = 512; b2 = 64; k = 32; }
        steps1 = 260; outer2 = 7; iters2 = 40;
    }
    if (prof.free_vram_gb > 0.0 && prof.free_vram_gb < 1.5) {
        b1 = std::min(b1, 1024);
        b2 = std::min(b2, 48);
    }
    if (batch_override > 0) {
        b1 = batch_override;
    }
    prof.k_neighbors = std::min(32, k);
    prof.stage1_batch = b1;
    prof.stage2_batch = b2;
    prof.stage1_steps = steps1;
    prof.stage2_alm_outer = outer2;
    prof.stage2_lbfgs_iters = iters2;
    return prof;
}

// Pure CUDA C++ Stage 1: Fused shared-memory Verlet + multi-step analytic SAT Adam + exact FP64 top-K verify.
// Expands `seed_pack` (K layouts of size n) on-device to `target_B` (`profile.stage1_batch` if <= 0).
Stage1CudaOutput relax_stage1_only_cuda(
    const std::vector<Layout>& seed_pack,
    double L_ref,
    const CudaGPUProfile& profile,
    int target_B = 0,
    int top_k = 0,
    uint64_t fanout_seed = 0,
    const std::vector<double>& target_deltas = {0.00015, 0.0006, 0.0020, 0.0055, 0.0130});

// Pure CUDA C++ Stage 2: Zero-sync float64 PHR-ALM + per-block Two-Loop L-BFGS + exact all-pairs FP64 verify.
Stage2CudaOutput relax_stage2_only_cuda(
    const std::vector<Layout>& candidates,
    double L_ref,
    const CudaGPUProfile& profile);

}  // namespace ff
