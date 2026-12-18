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

// Pure CUDA C++ Stage 1: Fused shared-memory Verlet + multi-step analytic SAT Adam + exact FP64 top-K verify.
// Expands `seed_pack` (K layouts of size n) on-device to `target_B` (`profile.stage1_batch` if <= 0).
Stage1CudaOutput relax_stage1_only_cuda(
    const std::vector<Layout>& seed_pack,
    double L_ref,
    const CudaGPUProfile& profile,
    int target_B = 0,
    int top_k = 0,
    uint64_t fanout_seed = 0,
    const std::vector<double>& target_deltas = {0.0005, 0.002, 0.006, 0.015, 0.03});

// Pure CUDA C++ Stage 2: Zero-sync float64 PHR-ALM + per-block Two-Loop L-BFGS + exact all-pairs FP64 verify.
Stage2CudaOutput relax_stage2_only_cuda(
    const std::vector<Layout>& candidates,
    double L_ref,
    const CudaGPUProfile& profile);

}  // namespace ff
