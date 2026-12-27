#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include "ff_cuda.hpp"
#include "ff_macos_ui.hpp"
#include "relax_metal_shaders.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <deque>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ff {
namespace {

constexpr double usage_window_seconds = 3.0;
std::mutex usage_mutex;
std::deque<std::pair<double, double>> completed_gpu_intervals;
std::vector<id<MTLCommandBuffer>> submitted_buffers;
id<MTLDevice> usage_device;

double gpu_clock_seconds() {
    return static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) / 1e9;
}

void prune_gpu_intervals(double cutoff) {
    for (auto it = completed_gpu_intervals.begin(); it != completed_gpu_intervals.end();) {
        if (it->second <= cutoff) it = completed_gpu_intervals.erase(it);
        else ++it;
    }
}

void run_command_buffer(id<MTLCommandBuffer> buffer) {
    {
        std::lock_guard<std::mutex> lock(usage_mutex);
        usage_device = buffer.device;
        submitted_buffers.push_back(buffer);
    }
    [buffer commit];
    [buffer waitUntilCompleted];
    std::lock_guard<std::mutex> lock(usage_mutex);
    submitted_buffers.erase(std::find(submitted_buffers.begin(), submitted_buffers.end(), buffer));
    prune_gpu_intervals(gpu_clock_seconds() - usage_window_seconds);
    if (buffer.GPUStartTime > 0 && buffer.GPUEndTime > buffer.GPUStartTime) {
        completed_gpu_intervals.emplace_back(buffer.GPUStartTime, buffer.GPUEndTime);
    }
}

constexpr int BLOCK_THREADS = 256;
constexpr int MAX_N_SHARED = 1024;
constexpr int MAX_K_NBR = 32;
constexpr int LBFGS_HIST = 8;
constexpr int MAX_ADAM_CHUNK = 20;

struct Df64 {
    float hi;
    float lo;
};
static_assert(sizeof(Df64) == 8, "Df64 must be 8 bytes");

inline Df64 double_to_df64(double d) {
    float hi = static_cast<float>(d);
    float lo = static_cast<float>(d - static_cast<double>(hi));
    return Df64{hi, lo};
}

inline double df64_to_double(Df64 v) {
    return static_cast<double>(v.hi) + static_cast<double>(v.lo);
}

inline size_t align16(size_t bytes) {
    return (bytes + 15u) & ~size_t(15u);
}

inline NSUInteger choose_tg_threads(int work_items) {
    int rounded = ((work_items + 31) / 32) * 32;
    return static_cast<NSUInteger>(std::clamp(rounded, 32, BLOCK_THREADS));
}

// Mirror uniform structs from relax_metal_stage1.metal & relax_metal_stage2.metal
struct FanoutParams {
    int32_t K_seeds;
    int32_t B;
    int32_t n;
    int32_t _pad;
    uint64_t seed;
};

struct VerletParams {
    int32_t stride_elems;
    int32_t B;
    int32_t n;
    int32_t K;
    float R_skin;
    float R_skin_sq;
    float _pad0;
    float _pad1;
};

struct InitStage1Params {
    int32_t B;
    int32_t n;
    int32_t n_deltas;
    int32_t _pad;
    float L_ref;
    float L_lb;
};

struct Stage1AdamParams {
    int32_t B;
    int32_t n;
    int32_t K;
    int32_t n_substeps;
    int32_t t_start;
    int32_t total_steps;
    float L_frac[MAX_ADAM_CHUNK];
    float step_xy[MAX_ADAM_CHUNK];
    float step_ang[MAX_ADAM_CHUNK];
    float eps_scaled[MAX_ADAM_CHUNK];
};

struct Stage1MetricsParams {
    int32_t B;
    int32_t n;
    int32_t K;
    int32_t _pad;
};

struct InitStage2Params {
    int32_t B;
    int32_t n;
    Df64 L_ref;
    Df64 rho_init;
};

struct CarryParams {
    int32_t B;
    int32_t n;
    int32_t K;
    int32_t _pad;
};

struct AlmEvalParams {
    int32_t B;
    int32_t n;
    int32_t K;
    int32_t mode;
};

struct ScaleRhoParams {
    int32_t B;
    int32_t _pad;
    Df64 mult;
};

struct Stage2AdamParams {
    int32_t B;
    int32_t n;
    Df64 inv_bc2;
    Df64 scale_base;
};

struct LbfgsDirParams {
    int32_t B;
    int32_t D;
    int32_t count;
    int32_t head;
};

struct LbfgsAcceptParams {
    int32_t B;
    int32_t D;
    int32_t head;
    int32_t _pad;
};

std::vector<id<MTLDevice>> enumerate_metal_devices() {
    std::vector<id<MTLDevice>> devs;
    @autoreleasepool {
        NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
        if (all != nil && all.count > 0) {
            id<MTLDevice> def = MTLCreateSystemDefaultDevice();
            if (def != nil) {
                devs.push_back(def);
            }
            for (id<MTLDevice> d in all) {
                if (def != nil && d.registryID == def.registryID) continue;
                devs.push_back(d);
            }
        } else {
            id<MTLDevice> def = MTLCreateSystemDefaultDevice();
            if (def != nil) devs.push_back(def);
        }
    }
    return devs;
}

struct MetalDeviceContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLBuffer> dummy_buf = nil;

    // Stage 1 pipelines (FP32)
    id<MTLComputePipelineState> pso_fanout = nil;
    id<MTLComputePipelineState> pso_verlet_f32 = nil;
    id<MTLComputePipelineState> pso_init_s1 = nil;
    id<MTLComputePipelineState> pso_adam_s1_p1 = nil;
    id<MTLComputePipelineState> pso_adam_s1_p2 = nil;
    id<MTLComputePipelineState> pso_adam_s1_p4 = nil;
    id<MTLComputePipelineState> pso_metrics_s1 = nil;

    // Stage 2 pipelines (strict-IEEE df64)
    id<MTLComputePipelineState> pso_verlet_df64 = nil;
    id<MTLComputePipelineState> pso_init_s2 = nil;
    id<MTLComputePipelineState> pso_carry_df64 = nil;
    id<MTLComputePipelineState> pso_alm_fg_df64 = nil;
    id<MTLComputePipelineState> pso_alm_outer_df64 = nil;
    id<MTLComputePipelineState> pso_scale_rho_df64 = nil;
    id<MTLComputePipelineState> pso_adam_s2_df64 = nil;
    id<MTLComputePipelineState> pso_lbfgs_dir_p2 = nil;
    id<MTLComputePipelineState> pso_lbfgs_dir_p6 = nil;
    id<MTLComputePipelineState> pso_lbfgs_dir_p13 = nil;
    id<MTLComputePipelineState> pso_lbfgs_acc_df64 = nil;
};

id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* fn_name) {
    NSString* name = [NSString stringWithUTF8String:fn_name];
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        throw std::runtime_error(std::string("Metal function not found: ") + fn_name);
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        std::string msg = err ? err.localizedDescription.UTF8String : "unknown error";
        throw std::runtime_error(std::string("Metal pipeline creation failed for ") + fn_name + ": " + msg);
    }
    return pso;
}

id<MTLLibrary> compile_metal_library(id<MTLDevice> dev, const char* source_utf8, bool strict_ieee) {
    NSString* src = [NSString stringWithUTF8String:source_utf8];
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    if (strict_ieee) {
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
#else
        opts.fastMathEnabled = NO;
#endif
    }
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        std::string msg = err ? err.localizedDescription.UTF8String : "unknown compile error";
        throw std::runtime_error(std::string("Metal shader compile failed: ") + msg);
    }
    return lib;
}

std::mutex& metal_context_mutex() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<int, MetalDeviceContext>& metal_context_cache() {
    static std::unordered_map<int, MetalDeviceContext> cache;
    return cache;
}

MetalDeviceContext& get_metal_context(int device_id) {
    std::lock_guard<std::mutex> lk(metal_context_mutex());
    auto& cache = metal_context_cache();
    auto devs = enumerate_metal_devices();
    if (devs.empty()) {
        throw std::runtime_error("No Metal GPU device available");
    }
    int idx = std::clamp(device_id, 0, static_cast<int>(devs.size()) - 1);
    auto it = cache.find(idx);
    if (it != cache.end()) return it->second;

    @autoreleasepool {
        MetalDeviceContext ctx;
        ctx.device = devs[idx];
        ctx.queue = [ctx.device newCommandQueue];
        if (ctx.queue == nil) {
            throw std::runtime_error("Failed to create Metal command queue");
        }
        ctx.dummy_buf = [ctx.device newBufferWithLength:64 options:MTLResourceStorageModeShared];

        id<MTLLibrary> lib_s1 = compile_metal_library(ctx.device, detail::kMetalStage1ShaderSource, false);
        id<MTLLibrary> lib_s2 = compile_metal_library(ctx.device, detail::kMetalStage2ShaderSource, true);

        ctx.pso_fanout     = make_pso(ctx.device, lib_s1, "k_fanout_seed_pack_f32");
        ctx.pso_verlet_f32 = make_pso(ctx.device, lib_s1, "k_build_verlet_neighbors_f32");
        ctx.pso_init_s1    = make_pso(ctx.device, lib_s1, "k_init_stage1_f32");
        ctx.pso_adam_s1_p1 = make_pso(ctx.device, lib_s1, "k_stage1_sat_adam_fused_f32_p1");
        ctx.pso_adam_s1_p2 = make_pso(ctx.device, lib_s1, "k_stage1_sat_adam_fused_f32_p2");
        ctx.pso_adam_s1_p4 = make_pso(ctx.device, lib_s1, "k_stage1_sat_adam_fused_f32_p4");
        ctx.pso_metrics_s1 = make_pso(ctx.device, lib_s1, "k_stage1_final_metrics_f32");

        ctx.pso_verlet_df64    = make_pso(ctx.device, lib_s2, "k_build_verlet_neighbors_df64");
        ctx.pso_init_s2        = make_pso(ctx.device, lib_s2, "k_init_stage2_z_df64");
        ctx.pso_carry_df64     = make_pso(ctx.device, lib_s2, "k_carry_pair_multipliers_df64");
        ctx.pso_alm_fg_df64    = make_pso(ctx.device, lib_s2, "k_stage2_alm_fg_df64");
        ctx.pso_alm_outer_df64 = make_pso(ctx.device, lib_s2, "k_stage2_alm_outer_df64");
        ctx.pso_scale_rho_df64 = make_pso(ctx.device, lib_s2, "k_scale_rho_df64");
        ctx.pso_adam_s2_df64   = make_pso(ctx.device, lib_s2, "k_stage2_adam_step_df64");
        ctx.pso_lbfgs_dir_p2   = make_pso(ctx.device, lib_s2, "k_lbfgs_direction_df64_p2");
        ctx.pso_lbfgs_dir_p6   = make_pso(ctx.device, lib_s2, "k_lbfgs_direction_df64_p6");
        ctx.pso_lbfgs_dir_p13  = make_pso(ctx.device, lib_s2, "k_lbfgs_direction_df64_p13");
        ctx.pso_lbfgs_acc_df64 = make_pso(ctx.device, lib_s2, "k_lbfgs_accept_df64");

        auto [ins_it, _] = cache.emplace(idx, std::move(ctx));
        return ins_it->second;
    }
}

// Thread-local reusable MTLBuffer pool (StorageModeShared for zero-copy unified memory)
class MetalScratchPool {
public:
    void invalidate() {
        slots_.clear();
        dev_ = nil;
    }

    id<MTLBuffer> get(id<MTLDevice> dev, int slot, size_t bytes) {
        bytes = std::max<size_t>(64, bytes);
        if (dev_ != dev) {
            slots_.clear();
            dev_ = dev;
        }
        if (static_cast<int>(slots_.size()) <= slot) {
            slots_.resize(slot + 1);
        }
        auto& s = slots_[slot];
        if (s.buf == nil || s.bytes < bytes) {
            size_t alloc_bytes = bytes + (bytes >> 3);  // +12.5% headroom
            s.buf = [dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
            if (s.buf == nil) {
                throw std::runtime_error("Metal buffer allocation failed (" + std::to_string(alloc_bytes) + " bytes)");
            }
            s.bytes = alloc_bytes;
        }
        return s.buf;
    }

private:
    struct Slot {
        id<MTLBuffer> buf = nil;
        size_t bytes = 0;
    };
    id<MTLDevice> dev_ = nil;
    std::vector<Slot> slots_;
};

MetalScratchPool& scratch_pool() {
    thread_local MetalScratchPool pool;
    return pool;
}

void check_command_buffer(id<MTLCommandBuffer> cb, const char* label) {
    if (cb.status != MTLCommandBufferStatusCompleted) {
        std::string msg = cb.error ? cb.error.localizedDescription.UTF8String : "unknown Metal execution error";
        throw std::runtime_error(std::string("Metal command buffer failed (") + label + "): " + msg);
    }
}

std::pair<double, double> estimate_apple_tflops(const std::string& name) {
    std::string up = name;
    for (char& c : up) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    if (up.find("ULTRA") != std::string::npos) return {2.10, 24.0};
    if (up.find("MAX") != std::string::npos)   return {1.10, 13.5};
    if (up.find("PRO") != std::string::npos)   return {0.55, 6.8};
    if (up.find("M4") != std::string::npos)    return {0.40, 4.5};
    if (up.find("M3") != std::string::npos)    return {0.36, 4.1};
    if (up.find("M2") != std::string::npos)    return {0.32, 3.6};
    if (up.find("M1") != std::string::npos)    return {0.26, 2.6};
    return {0.25, 2.5};
}

// ---------------------------------------------------------------------------
// Zero-Allocation Exact IEEE-754 Float64 All-Pairs Verification & Safety Inflation
// Matches k_exact_all_pairs_inflate_f64 semantics identically.
// ---------------------------------------------------------------------------
struct VerifiedLayout {
    Layout p_out;
    double L_inf = 1e300;
    double min_gap = 0.0;
};

struct VerifyThreadScratch {
    std::vector<double> cs;
    std::vector<double> sn;
    Layout centered;
    SpatialGrid2D grid;
};

template <typename ReadPoseFn>
VerifiedLayout exact_all_pairs_inflate_impl(
    int n,
    ReadPoseFn&& read_pose,
    double safety,
    bool keep_tight_for_stage2
) {
    thread_local VerifyThreadScratch sc;
    VerifiedLayout out;
    out.p_out.resize(n);
    if (n == 0) {
        out.L_inf = 0.0;
        out.min_gap = 0.0;
        return out;
    }

    sc.cs.resize(n);
    sc.sn.resize(n);
    sc.centered.resize(n);

    double gx_min = 1e300, gx_max = -1e300, gy_min = 1e300, gy_max = -1e300;
    for (int i = 0; i < n; ++i) {
        Pose pi = read_pose(i);
        if (!std::isfinite(pi.x) || !std::isfinite(pi.y) || !std::isfinite(pi.a)) {
            for (int k = 0; k < n; ++k) out.p_out[k] = read_pose(k);
            out.L_inf = 1e300;
            out.min_gap = -1.0;
            return out;
        }
        double c = std::cos(pi.a);
        double s = std::sin(pi.a);
        sc.cs[i] = c;
        sc.sn[i] = s;
        sc.centered[i] = pi;
        double h = 0.5 * (std::abs(c) + std::abs(s));
        gx_min = std::min(gx_min, pi.x - h);
        gx_max = std::max(gx_max, pi.x + h);
        gy_min = std::min(gy_min, pi.y - h);
        gy_max = std::max(gy_max, pi.y + h);
    }
    double cx = 0.5 * (gx_min + gx_max);
    double cy = 0.5 * (gy_min + gy_max);

    for (int i = 0; i < n; ++i) {
        sc.centered[i].x -= cx;
        sc.centered[i].y -= cy;
    }

    constexpr double cutoff = 1.4142135623730951 + 1e-5;
    constexpr double cutoff_sq = cutoff * cutoff;
    double min_gap = 1e300;

    auto check_pair = [&](int i, int j) {
        double dx = sc.centered[i].x - sc.centered[j].x;
        double dy = sc.centered[i].y - sc.centered[j].y;
        if (dx * dx + dy * dy < cutoff_sq) {
            double ci = sc.cs[i], si = sc.sn[i], cj = sc.cs[j], sj = sc.sn[j];
            double co = ci * cj + si * sj;
            double so = si * cj - ci * sj;
            double r = 0.5 * (1.0 + std::abs(co) + std::abs(so));
            double u = std::abs(dx * ci + dy * si);
            double v = std::abs(-dx * si + dy * ci);
            double w = std::abs(dx * cj + dy * sj);
            double zz = std::abs(-dx * sj + dy * cj);
            double m = std::max(std::max(u, v), std::max(w, zz));
            double gap = m - r;
            if (gap < min_gap) min_gap = gap;
        }
    };

    if (n <= 48) {
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                check_pair(i, j);
            }
        }
    } else {
        sc.grid.build(sc.centered, 1.45);
        sc.grid.for_each_close_pair(sc.centered, cutoff, check_pair);
    }

    if (min_gap > 1e200) min_gap = 0.0;

    double denom = std::max(1e-6, 1.0 + min_gap);
    double scale = (min_gap < safety) ? ((1.0 + safety) / denom) : 1.0;
    double out_scale = (keep_tight_for_stage2 && min_gap >= -0.045) ? 1.0 : scale;

    double ix0 = 1e300, ix1 = -1e300, iy0 = 1e300, iy1 = -1e300;
    for (int i = 0; i < n; ++i) {
        double xi = sc.centered[i].x;
        double yi = sc.centered[i].y;
        double h = 0.5 * (std::abs(sc.cs[i]) + std::abs(sc.sn[i]));
        double sxi = xi * scale;
        double syi = yi * scale;
        ix0 = std::min(ix0, sxi - h);
        ix1 = std::max(ix1, sxi + h);
        iy0 = std::min(iy0, syi - h);
        iy1 = std::max(iy1, syi + h);

        out.p_out[i] = {xi * out_scale, yi * out_scale, sc.centered[i].a};
    }

    double L_inf = std::max(ix1 - ix0, iy1 - iy0);
    out.L_inf = (min_gap > -0.5) ? L_inf : 1e300;
    out.min_gap = min_gap;
    return out;
}

inline VerifiedLayout exact_all_pairs_inflate_f32_ptr(
    const float* src,
    int n,
    double safety,
    bool keep_tight_for_stage2
) {
    return exact_all_pairs_inflate_impl(
        n,
        [src](int i) -> Pose {
            return Pose{
                static_cast<double>(src[3 * i + 0]),
                static_cast<double>(src[3 * i + 1]),
                static_cast<double>(src[3 * i + 2])
            };
        },
        safety,
        keep_tight_for_stage2);
}

inline VerifiedLayout exact_all_pairs_inflate_df64_ptr(
    const Df64* src,
    int n,
    double safety,
    bool keep_tight_for_stage2
) {
    return exact_all_pairs_inflate_impl(
        n,
        [src](int i) -> Pose {
            return Pose{
                df64_to_double(src[3 * i + 0]),
                df64_to_double(src[3 * i + 1]),
                df64_to_double(src[3 * i + 2])
            };
        },
        safety,
        keep_tight_for_stage2);
}

template <typename Fn>
void parallel_for_batch(int B, int n, Fn&& fn) {
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    int n_threads = (B >= 4 && (B * n) >= 1024 && hw > 1) ? std::min(B, std::min(hw, 8)) : 1;
    if (n_threads <= 1) {
        for (int b = 0; b < B; ++b) fn(b);
        return;
    }
    const int chunk = (B + n_threads - 1) / n_threads;
    auto* fn_ptr = &fn;
    dispatch_apply(static_cast<size_t>(n_threads),
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t t) {
                       int lo = static_cast<int>(t) * chunk;
                       int hi = std::min(B, lo + chunk);
                       for (int b = lo; b < hi; ++b) {
                           (*fn_ptr)(b);
                       }
                   });
}

}  // namespace

MetalUsage sample_metal_usage() {
    std::lock_guard<std::mutex> lock(usage_mutex);
    const double now = gpu_clock_seconds();
    const double cutoff = now - usage_window_seconds;
    prune_gpu_intervals(cutoff);
    std::vector<std::pair<double, double>> intervals(completed_gpu_intervals.begin(),
                                                     completed_gpu_intervals.end());
    for (id<MTLCommandBuffer> buffer : submitted_buffers) {
        if (buffer.GPUStartTime > 0) {
            const double end = buffer.GPUEndTime;
            intervals.emplace_back(buffer.GPUStartTime, end > 0 ? end : now);
        }
    }
    std::sort(intervals.begin(), intervals.end());
    double busy = 0.0;
    double covered_until = cutoff;
    for (const auto& [start, end] : intervals) {
        busy += std::max(0.0, std::min(end, now) - std::max(start, covered_until));
        covered_until = std::max(covered_until, end);
    }
    return {static_cast<int>(std::lround(100 * busy / usage_window_seconds)),
            !submitted_buffers.empty(), usage_device.currentAllocatedSize};
}

// ---------------------------------------------------------------------------
// Public Host API (matching native/include/ff_cuda.hpp)
// ---------------------------------------------------------------------------
bool cuda_is_available_native() {
    return !enumerate_metal_devices().empty();
}

bool cuda_reset_device_native(int device_id) {
    scratch_pool().invalidate();
    {
        std::lock_guard<std::mutex> lk(metal_context_mutex());
        auto& cache = metal_context_cache();
        auto devs = enumerate_metal_devices();
        if (devs.empty()) return false;
        int idx = std::clamp(device_id, 0, static_cast<int>(devs.size()) - 1);
        cache.erase(idx);
    }
    try {
        (void)get_metal_context(device_id);
        return true;
    } catch (...) {
        return false;
    }
}

CudaGPUProfile detect_cuda_profile_native(int n, int device_id, int batch_override) {
    CudaGPUProfile prof;
    auto devs = enumerate_metal_devices();
    if (devs.empty()) return prof;

    device_id = std::clamp(device_id, 0, static_cast<int>(devs.size()) - 1);
    @autoreleasepool {
        id<MTLDevice> dev = devs[device_id];
        std::string dev_name = dev.name ? std::string(dev.name.UTF8String) : "Apple_Metal";

        double vram_gb = static_cast<double>(dev.recommendedMaxWorkingSetSize) / (1024.0 * 1024.0 * 1024.0);
        double used_gb = static_cast<double>(dev.currentAllocatedSize) / (1024.0 * 1024.0 * 1024.0);
        double free_gb = std::max(0.0, vram_gb - used_gb);
        auto [fp64_tf, fp32_tf] = estimate_apple_tflops(dev_name);

        int b1 = 2048, b2 = 64, k = std::min(28, std::max(1, n - 1));
        int steps1 = 280, outer2 = 6, iters2 = 24;

        if (vram_gb >= 24.0) {
            if (n <= 150) { b1 = 4096; b2 = 128; k = std::min(28, std::max(1, n - 1)); }
            else if (n <= 500) { b1 = 2048; b2 = 96; k = 32; }
            else { b1 = 1024; b2 = 64; k = 32; }
            steps1 = 280; outer2 = 6; iters2 = 24;
        } else if (vram_gb >= 10.0) {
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

        if (batch_override > 0) {
            b1 = batch_override;
        }

        prof.name = dev_name;
        prof.backend = "metal";
        prof.device_id = device_id;
        prof.vram_gb = std::round(vram_gb * 10.0) / 10.0;
        prof.free_vram_gb = std::round(free_gb * 10.0) / 10.0;
        prof.available = true;
        prof.use_bf16 = false;
        prof.supports_fp64 = true;
        prof.cc_major = 0;
        prof.cc_minor = 0;
        prof.sm_count = 0;
        prof.k_neighbors = std::min(MAX_K_NBR, k);
        prof.stage1_batch = b1;
        prof.stage2_batch = b2;
        prof.stage1_steps = steps1;
        prof.stage2_alm_outer = outer2;
        prof.stage2_lbfgs_iters = iters2;
        prof.fp64_tflops = fp64_tf;
        prof.fp32_tflops = fp32_tf;
    }
    return prof;
}

Stage1CudaOutput relax_stage1_only_cuda(
    const std::vector<Layout>& seed_pack,
    double L_ref,
    const CudaGPUProfile& profile,
    int target_B,
    int top_k,
    uint64_t fanout_seed,
    const std::vector<double>& target_deltas) {
    if (seed_pack.empty() || seed_pack[0].empty()) {
        throw std::invalid_argument("relax_stage1_only_cuda: empty seed_pack");
    }
    const int K_seeds = static_cast<int>(seed_pack.size());
    const int n = static_cast<int>(seed_pack[0].size());
    if (n > MAX_N_SHARED) {
        throw std::invalid_argument("relax_stage1_only_cuda: n exceeds MAX_N_SHARED (1024)");
    }

    auto& ctx = get_metal_context(profile.device_id);
    const int B = (target_B > 0) ? target_B : std::max(K_seeds, profile.stage1_batch);
    const int K = std::min(MAX_K_NBR, std::min(profile.k_neighbors, std::max(0, n - 1)));
    const int steps = std::max(1, profile.stage1_steps);
    const int ramp_steps = std::max(1, static_cast<int>(0.45 * steps));
    constexpr int rebuild_every = MAX_ADAM_CHUNK;

    std::vector<float> h_deltas;
    if (target_deltas.empty()) h_deltas = {0.0005f, 0.002f, 0.006f, 0.015f, 0.03f};
    else for (double d : target_deltas) h_deltas.push_back(static_cast<float>(d));

    const size_t seeds_bytes = static_cast<size_t>(K_seeds) * n * 3 * sizeof(float);
    const size_t p_bytes     = static_cast<size_t>(B) * n * 3 * sizeof(float);
    const size_t nbr_bytes   = static_cast<size_t>(B) * std::max(1, K) * n * sizeof(int16_t);
    const size_t cnt_bytes   = static_cast<size_t>(B) * n * sizeof(uint8_t);
    const size_t b_f32_bytes = static_cast<size_t>(B) * sizeof(float);

    double s1_sec = 0.0;
    std::vector<int> pick;
    std::vector<VerifiedLayout> verified;

    @autoreleasepool {
        auto& pool = scratch_pool();
        id<MTLBuffer> d_seeds   = pool.get(ctx.device, 0, seeds_bytes);
        id<MTLBuffer> d_p       = pool.get(ctx.device, 1, p_bytes);
        id<MTLBuffer> d_m1      = pool.get(ctx.device, 2, p_bytes);
        id<MTLBuffer> d_v2      = pool.get(ctx.device, 3, p_bytes);
        id<MTLBuffer> d_nbr     = pool.get(ctx.device, 4, nbr_bytes);
        id<MTLBuffer> d_Ls      = pool.get(ctx.device, 5, b_f32_bytes);
        id<MTLBuffer> d_Lt      = pool.get(ctx.device, 6, b_f32_bytes);
        id<MTLBuffer> d_del     = pool.get(ctx.device, 7, h_deltas.size() * sizeof(float));
        id<MTLBuffer> d_eng     = pool.get(ctx.device, 8, b_f32_bytes);
        id<MTLBuffer> d_mv      = pool.get(ctx.device, 9, b_f32_bytes);
        id<MTLBuffer> d_ext     = pool.get(ctx.device, 10, b_f32_bytes);
        id<MTLBuffer> d_nbr_cnt = pool.get(ctx.device, 11, cnt_bytes);

        float* seeds_ptr = static_cast<float*>(d_seeds.contents);
        for (int k = 0; k < K_seeds; ++k) {
            for (int i = 0; i < n; ++i) {
                seeds_ptr[(static_cast<size_t>(k) * n + i) * 3 + 0] = static_cast<float>(seed_pack[k][i].x);
                seeds_ptr[(static_cast<size_t>(k) * n + i) * 3 + 1] = static_cast<float>(seed_pack[k][i].y);
                seeds_ptr[(static_cast<size_t>(k) * n + i) * 3 + 2] = static_cast<float>(seed_pack[k][i].a);
            }
        }
        std::memcpy(d_del.contents, h_deltas.data(), h_deltas.size() * sizeof(float));

        const MTLSize grid_B = MTLSizeMake(static_cast<NSUInteger>(B), 1, 1);
        const MTLSize tg_n   = MTLSizeMake(choose_tg_threads(n), 1, 1);
        id<MTLComputePipelineState> pso_adam_s1 =
            (n <= 256) ? ctx.pso_adam_s1_p1 : ((n <= 512) ? ctx.pso_adam_s1_p2 : ctx.pso_adam_s1_p4);

        const size_t pose_sh_bytes = static_cast<size_t>(4 * n) * sizeof(float);
        const size_t cache_sh_bytes = (n <= 256)
            ? (static_cast<size_t>(32 * n) * sizeof(uint8_t))
            : ((n <= 512) ? (static_cast<size_t>(7 * n) * sizeof(uint16_t))
                          : (static_cast<size_t>(6 * n) * sizeof(uint16_t)));
        const NSUInteger sh_verlet  = static_cast<NSUInteger>(align16(static_cast<size_t>(2 * n) * sizeof(float)));
        const NSUInteger sh_s1_adam = static_cast<NSUInteger>(align16(pose_sh_bytes + cache_sh_bytes));
        const NSUInteger sh_metrics = static_cast<NSUInteger>(align16(pose_sh_bytes));

        auto t0 = std::chrono::steady_clock::now();

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        {
            // Note: d_m1 and d_v2 are zero-initialized in registers at t_start == 1 (no blit needed!)
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // 1. Fanout + D4 + center
            FanoutParams fp{K_seeds, B, n, 0, fanout_seed};
            [enc setComputePipelineState:ctx.pso_fanout];
            [enc setBuffer:d_seeds offset:0 atIndex:0];
            [enc setBuffer:d_p offset:0 atIndex:1];
            [enc setBytes:&fp length:sizeof(fp) atIndex:2];
            [enc dispatchThreadgroups:grid_B threadsPerThreadgroup:tg_n];

            // 2. Stage-1 init (wall-lock schedule)
            const float L_lb = static_cast<float>(std::sqrt(static_cast<double>(n)) + 1e-5);
            InitStage1Params ip{B, n, static_cast<int32_t>(h_deltas.size()), 0, static_cast<float>(L_ref), L_lb};
            [enc setComputePipelineState:ctx.pso_init_s1];
            [enc setBuffer:d_p offset:0 atIndex:0];
            [enc setBuffer:d_del offset:0 atIndex:1];
            [enc setBuffer:d_Ls offset:0 atIndex:2];
            [enc setBuffer:d_Lt offset:0 atIndex:3];
            [enc setBytes:&ip length:sizeof(ip) atIndex:4];
            [enc dispatchThreadgroups:grid_B threadsPerThreadgroup:tg_n];

            // 3. Multi-step fused Spatial-Grid Verlet + Threadgroup-SRAM SAT Adam
            constexpr float R_skin_s1 = 2.10f;
            VerletParams vp{3 * n, B, n, K, R_skin_s1, R_skin_s1 * R_skin_s1, 0.0f, 0.0f};
            const float denom_steps = static_cast<float>((steps > 1) ? (steps - 1) : 1);

            for (int t_start = 1; t_start <= steps; t_start += rebuild_every) {
                int t_end = std::min(steps, t_start + rebuild_every - 1);
                [enc setComputePipelineState:ctx.pso_verlet_f32];
                [enc setBuffer:d_p offset:0 atIndex:0];
                [enc setBuffer:d_nbr offset:0 atIndex:1];
                [enc setBuffer:d_nbr_cnt offset:0 atIndex:2];
                [enc setBytes:&vp length:sizeof(vp) atIndex:3];
                [enc setThreadgroupMemoryLength:sh_verlet atIndex:0];
                [enc dispatchThreadgroups:grid_B threadsPerThreadgroup:tg_n];

                Stage1AdamParams ap{};
                ap.B = B;
                ap.n = n;
                ap.K = K;
                ap.n_substeps = t_end - t_start + 1;
                ap.t_start = t_start;
                ap.total_steps = steps;
                for (int sub = 0; sub < ap.n_substeps; ++sub) {
                    int t = t_start + sub;
                    ap.L_frac[sub] = (t <= ramp_steps)
                        ? (static_cast<float>(t) / static_cast<float>(ramp_steps))
                        : 1.0f;
                    float bc1 = 1.0f - std::pow(0.88f, static_cast<float>(t));
                    float bc2 = 1.0f - std::pow(0.99f, static_cast<float>(t));
                    float sqrt_bc2 = std::sqrt(bc2);
                    ap.eps_scaled[sub] = 1e-8f * sqrt_bc2;
                    float cos_mult = 0.06f + 0.47f * (1.0f + std::cos(3.14159265358979323846f * static_cast<float>(t - 1) / denom_steps));
                    float base_scale = (cos_mult / bc1) * sqrt_bc2;
                    ap.step_xy[sub] = base_scale * 0.048f;
                    ap.step_ang[sub] = base_scale * 0.065f;
                }

                [enc setComputePipelineState:pso_adam_s1];
                [enc setBuffer:d_p offset:0 atIndex:0];
                [enc setBuffer:d_m1 offset:0 atIndex:1];
                [enc setBuffer:d_v2 offset:0 atIndex:2];
                [enc setBuffer:d_nbr offset:0 atIndex:3];
                [enc setBuffer:d_nbr_cnt offset:0 atIndex:4];
                [enc setBuffer:d_Ls offset:0 atIndex:5];
                [enc setBuffer:d_Lt offset:0 atIndex:6];
                [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                [enc setThreadgroupMemoryLength:sh_s1_adam atIndex:0];
                [enc dispatchThreadgroups:grid_B threadsPerThreadgroup:tg_n];
            }

            // 4. Final Verlet + Metrics
            [enc setComputePipelineState:ctx.pso_verlet_f32];
            [enc setBuffer:d_p offset:0 atIndex:0];
            [enc setBuffer:d_nbr offset:0 atIndex:1];
            [enc setBuffer:d_nbr_cnt offset:0 atIndex:2];
            [enc setBytes:&vp length:sizeof(vp) atIndex:3];
            [enc setThreadgroupMemoryLength:sh_verlet atIndex:0];
            [enc dispatchThreadgroups:grid_B threadsPerThreadgroup:tg_n];

            Stage1MetricsParams mp{B, n, K, 0};
            [enc setComputePipelineState:ctx.pso_metrics_s1];
            [enc setBuffer:d_p offset:0 atIndex:0];
            [enc setBuffer:d_nbr offset:0 atIndex:1];
            [enc setBuffer:d_nbr_cnt offset:0 atIndex:2];
            [enc setBuffer:d_Lt offset:0 atIndex:3];
            [enc setBuffer:d_eng offset:0 atIndex:4];
            [enc setBuffer:d_mv offset:0 atIndex:5];
            [enc setBuffer:d_ext offset:0 atIndex:6];
            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
            [enc setThreadgroupMemoryLength:sh_metrics atIndex:0];
            [enc dispatchThreadgroups:grid_B threadsPerThreadgroup:tg_n];

            [enc endEncoding];
        }
        run_command_buffer(cb);
        check_command_buffer(cb, "stage1");

        s1_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        // The command buffer has completed. Rank directly from this thread's shared buffers.
        const auto* h_eng = static_cast<const float*>(d_eng.contents);
        const auto* h_mv = static_cast<const float*>(d_mv.contents);
        const auto* h_ext = static_cast<const float*>(d_ext.contents);

        const int k_out = std::min(B, (top_k > 0) ? top_k : std::max(32, std::min(96, profile.stage2_batch)));
        const int half = std::max(1, k_out / 2);

        std::vector<int> idx_inf(B), idx_eng(B);
        std::iota(idx_inf.begin(), idx_inf.end(), 0);
        std::iota(idx_eng.begin(), idx_eng.end(), 0);

        std::vector<float> est_inf(B);
        for (int b = 0; b < B; ++b) {
            est_inf[b] = h_ext[b] / std::max(0.2f, 1.0f - h_mv[b]);
        }
        std::partial_sort(idx_inf.begin(), idx_inf.begin() + std::min(B, half), idx_inf.end(),
                          [&](int a, int b) { return est_inf[a] < est_inf[b]; });
        std::partial_sort(idx_eng.begin(), idx_eng.begin() + std::min(B, k_out), idx_eng.end(),
                          [&](int a, int b) { return h_eng[a] < h_eng[b]; });

        pick.reserve(k_out);
        // Each permutation is unique. Only the two rankings can overlap.
        std::vector<uint8_t> seen(B, 0);
        for (int i = 0; i < std::min(B, half) && static_cast<int>(pick.size()) < k_out; ++i) {
            seen[idx_inf[i]] = 1;
            pick.push_back(idx_inf[i]);
        }
        for (int i = 0; i < std::min(B, k_out) && static_cast<int>(pick.size()) < k_out; ++i) {
            if (!seen[idx_eng[i]]) pick.push_back(idx_eng[i]);
        }

        const int Kp = static_cast<int>(pick.size());
        verified.resize(Kp);
        const float* p_ptr = static_cast<const float*>(d_p.contents);
        parallel_for_batch(Kp, n, [&](int r) {
            const float* src = p_ptr + static_cast<size_t>(pick[r]) * n * 3;
            verified[r] = exact_all_pairs_inflate_f32_ptr(src, n, 1e-12, true);
        });
    }

    const int Kp = static_cast<int>(pick.size());

    std::vector<int> order(Kp);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return verified[a].L_inf < verified[b].L_inf; });

    Stage1CudaOutput res;
    res.stage1_sec = s1_sec;
    res.batch_size = B;
    res.top_k = Kp;
    res.gpu_layouts_per_sec = static_cast<double>(B) / std::max(1e-6, s1_sec);
    res.p_top.resize(Kp);
    res.L_top.resize(Kp);
    res.gap_top.resize(Kp);
    res.orig_indices.resize(Kp);

    for (int r = 0; r < Kp; ++r) {
        int idx = order[r];
        res.p_top[r] = std::move(verified[idx].p_out);
        res.L_top[r] = verified[idx].L_inf;
        res.gap_top[r] = verified[idx].min_gap;
        res.orig_indices[r] = pick[idx];
    }
    return res;
}

Stage2CudaOutput relax_stage2_only_cuda(
    const std::vector<Layout>& candidates,
    double L_ref,
    const CudaGPUProfile& profile) {
    if (candidates.empty() || candidates[0].empty()) {
        throw std::invalid_argument("relax_stage2_only_cuda: empty candidates");
    }
    const int B = static_cast<int>(candidates.size());
    const int n = static_cast<int>(candidates[0].size());
    if (n > MAX_N_SHARED) {
        throw std::invalid_argument("relax_stage2_only_cuda: n exceeds MAX_N_SHARED (1024)");
    }

    auto& ctx = get_metal_context(profile.device_id);
    const int K = std::min(MAX_K_NBR, std::min(profile.k_neighbors, std::max(0, n - 1)));
    const int D = 3 * n + 1;
    const int outer_iters = std::max(1, profile.stage2_alm_outer);
    const int inner_iters = std::max(1, profile.stage2_lbfgs_iters);

    const size_t pin_bytes   = static_cast<size_t>(B) * n * 3 * sizeof(Df64);
    const size_t z_bytes     = static_cast<size_t>(B) * D * sizeof(Df64);
    const size_t b_df_bytes  = static_cast<size_t>(B) * sizeof(Df64);
    const size_t nbr_bytes   = static_cast<size_t>(B) * std::max(1, K) * n * sizeof(int16_t);
    const size_t cnt_bytes   = static_cast<size_t>(B) * n * sizeof(uint8_t);
    const size_t mask_bytes  = static_cast<size_t>(B) * n * sizeof(uint32_t);
    const size_t lwx_bytes   = static_cast<size_t>(B) * n * sizeof(Df64);
    const size_t lpr_bytes   = static_cast<size_t>(B) * std::max(1, K) * n * sizeof(Df64);
    const size_t hist_bytes  = static_cast<size_t>(B) * LBFGS_HIST * D * sizeof(Df64);
    const size_t r_bytes     = static_cast<size_t>(B) * LBFGS_HIST * sizeof(Df64);

    std::vector<VerifiedLayout> best_out(B);
    double s2_sec = 0.0;

    auto t0 = std::chrono::steady_clock::now();

    @autoreleasepool {
        auto& pool = scratch_pool();
        id<MTLBuffer> d_p_in     = pool.get(ctx.device, 20, pin_bytes);
        id<MTLBuffer> d_z        = pool.get(ctx.device, 21, z_bytes);
        id<MTLBuffer> d_f        = pool.get(ctx.device, 22, b_df_bytes);
        id<MTLBuffer> d_g        = pool.get(ctx.device, 23, z_bytes);
        id<MTLBuffer> d_nbr      = pool.get(ctx.device, 24, nbr_bytes);
        id<MTLBuffer> d_new_nbr  = pool.get(ctx.device, 25, nbr_bytes);
        id<MTLBuffer> d_lwx      = pool.get(ctx.device, 26, lwx_bytes);
        id<MTLBuffer> d_lwy      = pool.get(ctx.device, 27, lwx_bytes);
        id<MTLBuffer> d_lpr      = pool.get(ctx.device, 28, lpr_bytes);
        id<MTLBuffer> d_new_lpr  = pool.get(ctx.device, 29, lpr_bytes);
        id<MTLBuffer> d_rho      = pool.get(ctx.device, 30, b_df_bytes);
        id<MTLBuffer> d_best_vL  = pool.get(ctx.device, 31, b_df_bytes);
        id<MTLBuffer> d_best_vp  = pool.get(ctx.device, 32, pin_bytes);
        id<MTLBuffer> d_need_adm = pool.get(ctx.device, 33, sizeof(int32_t));
        id<MTLBuffer> d_lay_adm  = pool.get(ctx.device, 54, static_cast<size_t>(B));
        id<MTLBuffer> d_nbr_cnt  = pool.get(ctx.device, 55, cnt_bytes);
        id<MTLBuffer> d_new_cnt  = pool.get(ctx.device, 56, cnt_bytes);
        id<MTLBuffer> d_lam_mask = pool.get(ctx.device, 57, mask_bytes);
        id<MTLBuffer> d_new_mask = pool.get(ctx.device, 58, mask_bytes);

        id<MTLBuffer> d_S        = pool.get(ctx.device, 34, hist_bytes);
        id<MTLBuffer> d_Y        = pool.get(ctx.device, 35, hist_bytes);
        id<MTLBuffer> d_R        = pool.get(ctx.device, 36, r_bytes);
        id<MTLBuffer> d_dir      = pool.get(ctx.device, 37, z_bytes);
        id<MTLBuffer> d_dg       = pool.get(ctx.device, 38, b_df_bytes);
        id<MTLBuffer> d_z1       = pool.get(ctx.device, 39, z_bytes);
        id<MTLBuffer> d_f1       = pool.get(ctx.device, 40, b_df_bytes);
        id<MTLBuffer> d_g1       = pool.get(ctx.device, 41, z_bytes);
        id<MTLBuffer> d_z2       = pool.get(ctx.device, 42, z_bytes);
        id<MTLBuffer> d_f2       = pool.get(ctx.device, 43, b_df_bytes);
        id<MTLBuffer> d_g2       = pool.get(ctx.device, 44, z_bytes);

        Df64* p_in_ptr = static_cast<Df64*>(d_p_in.contents);
        for (int b = 0; b < B; ++b) {
            for (int i = 0; i < n; ++i) {
                size_t base = (static_cast<size_t>(b) * n + i) * 3;
                p_in_ptr[base + 0] = double_to_df64(candidates[b][i].x);
                p_in_ptr[base + 1] = double_to_df64(candidates[b][i].y);
                p_in_ptr[base + 2] = double_to_df64(candidates[b][i].a);
            }
        }

        const MTLSize grid_B = MTLSizeMake(static_cast<NSUInteger>(B), 1, 1);
        const MTLSize tg_n   = MTLSizeMake(choose_tg_threads(n), 1, 1);
        const MTLSize tg_D   = MTLSizeMake(choose_tg_threads(D), 1, 1);
        id<MTLComputePipelineState> pso_lbfgs_dir =
            (D <= 512) ? ctx.pso_lbfgs_dir_p2 : ((D <= 1536) ? ctx.pso_lbfgs_dir_p6 : ctx.pso_lbfgs_dir_p13);

        const NSUInteger sh_verlet = static_cast<NSUInteger>(align16(static_cast<size_t>(2 * n) * sizeof(float)));
        const NSUInteger sh_alm    = static_cast<NSUInteger>(align16(std::max<size_t>(64, static_cast<size_t>(4 * n)) * sizeof(Df64)));
        constexpr float R_skin_s2  = 2.25f;
        const VerletParams vp_s2{D, B, n, K, R_skin_s2, R_skin_s2 * R_skin_s2, 0.0f, 0.0f};

        auto encode_alm_fg = [&](id<MTLComputeCommandEncoder> enc,
                                 id<MTLBuffer> z_buf,
                                 id<MTLBuffer> nbr_buf,
                                 id<MTLBuffer> cnt_buf,
                                 id<MTLBuffer> lpr_buf,
                                 id<MTLBuffer> mask_buf,
                                 int mode,
                                 id<MTLBuffer> f_buf,
                                 id<MTLBuffer> g_buf,
                                 id<MTLBuffer> f0_check_buf = nil,
                                 id<MTLBuffer> dg_check_buf = nil,
                                 id<MTLBuffer> f1_check_buf = nil) {
            AlmEvalParams ap{B, n, K, mode};
            [enc setComputePipelineState:ctx.pso_alm_fg_df64];
            [enc setBuffer:z_buf offset:0 atIndex:0];
            [enc setBuffer:nbr_buf offset:0 atIndex:1];
            [enc setBuffer:cnt_buf offset:0 atIndex:2];
            [enc setBuffer:d_lwx offset:0 atIndex:3];
            [enc setBuffer:d_lwy offset:0 atIndex:4];
            [enc setBuffer:lpr_buf offset:0 atIndex:5];
            [enc setBuffer:mask_buf offset:0 atIndex:6];
            [enc setBuffer:d_rho offset:0 atIndex:7];
            [enc setBuffer:f_buf offset:0 atIndex:8];
            [enc setBuffer:g_buf offset:0 atIndex:9];
            [enc setBytes:&ap length:sizeof(ap) atIndex:10];
            [enc setBuffer:(f0_check_buf ? f0_check_buf : ctx.dummy_buf) offset:0 atIndex:11];
            [enc setBuffer:(dg_check_buf ? dg_check_buf : ctx.dummy_buf) offset:0 atIndex:12];
            [enc setBuffer:(f1_check_buf ? f1_check_buf : ctx.dummy_buf) offset:0 atIndex:13];
            [enc setThreadgroupMemoryLength:sh_alm atIndex:0];
            [enc dispatchThreadgroups:grid_B threadsPerThreadgroup:tg_n];
        };

        auto encode_alm_outer = [&](id<MTLComputeCommandEncoder> enc,
                                    id<MTLBuffer> z_buf,
                                    id<MTLBuffer> nbr_buf,
                                    id<MTLBuffer> cnt_buf,
                                    id<MTLBuffer> lpr_buf,
                                    id<MTLBuffer> mask_buf,
                                    int mode,
                                    id<MTLBuffer> bvL_buf,
                                    id<MTLBuffer> bvp_buf,
                                    id<MTLBuffer> need_buf = nil,
                                    id<MTLBuffer> lay_buf = nil) {
            AlmEvalParams ap{B, n, K, mode};
            [enc setComputePipelineState:ctx.pso_alm_outer_df64];
            [enc setBuffer:z_buf offset:0 atIndex:0];
            [enc setBuffer:nbr_buf offset:0 atIndex:1];
            [enc setBuffer:cnt_buf offset:0 atIndex:2];
            [enc setBuffer:d_lwx offset:0 atIndex:3];
            [enc setBuffer:d_lwy offset:0 atIndex:4];
            [enc setBuffer:lpr_buf offset:0 atIndex:5];
            [enc setBuffer:mask_buf offset:0 atIndex:6];
            [enc setBuffer:d_rho offset:0 atIndex:7];
            [enc setBuffer:bvL_buf offset:0 atIndex:8];
            [enc setBuffer:bvp_buf offset:0 atIndex:9];
            [enc setBuffer:(need_buf ? need_buf : ctx.dummy_buf) offset:0 atIndex:10];
            [enc setBuffer:(lay_buf ? lay_buf : ctx.dummy_buf) offset:0 atIndex:11];
            [enc setBytes:&ap length:sizeof(ap) atIndex:12];
            [enc setThreadgroupMemoryLength:sh_alm atIndex:0];
            [enc dispatchThreadgroups:grid_B threadsPerThreadgroup:tg_n];
        };

        // Command buffer 1: Init z/rho + initial Spatial-Grid Verlet + Mode 1 quality/Adam-warmup check
        {
            id<MTLCommandBuffer> cb1 = [ctx.queue commandBuffer];
            {
                id<MTLBlitCommandEncoder> blit = [cb1 blitCommandEncoder];
                [blit fillBuffer:d_lwx range:NSMakeRange(0, lwx_bytes) value:0];
                [blit fillBuffer:d_lwy range:NSMakeRange(0, lwx_bytes) value:0];
                // Zero 32-bit bitmask (B*n*4 B) instead of full d_lpr (B*K*n*8 B -> 16x smaller!)
                [blit fillBuffer:d_lam_mask range:NSMakeRange(0, mask_bytes) value:0];
                [blit fillBuffer:d_need_adm range:NSMakeRange(0, sizeof(int32_t)) value:0];
                [blit endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];

                InitStage2Params ip{B, n, double_to_df64(L_ref), double_to_df64(350.0)};
                [enc setComputePipelineState:ctx.pso_init_s2];
                [enc setBuffer:d_p_in offset:0 atIndex:0];
                [enc setBuffer:d_z offset:0 atIndex:1];
                [enc setBuffer:d_rho offset:0 atIndex:2];
                [enc setBytes:&ip length:sizeof(ip) atIndex:3];
                [enc dispatchThreadgroups:grid_B threadsPerThreadgroup:tg_n];

                [enc setComputePipelineState:ctx.pso_verlet_df64];
                [enc setBuffer:d_z offset:0 atIndex:0];
                [enc setBuffer:d_nbr offset:0 atIndex:1];
                [enc setBuffer:d_nbr_cnt offset:0 atIndex:2];
                [enc setBytes:&vp_s2 length:sizeof(vp_s2) atIndex:3];
                [enc setThreadgroupMemoryLength:sh_verlet atIndex:0];
                [enc dispatchThreadgroups:grid_B threadsPerThreadgroup:tg_n];

                encode_alm_outer(enc, d_z, d_nbr, d_nbr_cnt, d_lpr, d_lam_mask, 1,
                                 d_best_vL, d_best_vp, d_need_adm, d_lay_adm);
                [enc endEncoding];
            }
            run_command_buffer(cb1);
            check_command_buffer(cb1, "stage2-init");
        }

        int32_t h_need_adam = *static_cast<const int32_t*>(d_need_adm.contents);
        const int adam_outers = (h_need_adam != 0) ? std::max(1, outer_iters / 3) : 0;

        // Command buffer 2: Entire outer PHR-ALM + inner Adam/L-BFGS loop with ZERO host syncs
        // and ONE continuous MTLComputeCommandEncoder across all L-BFGS outer iterations!
        {
            id<MTLCommandBuffer> cb2 = [ctx.queue commandBuffer];
            id<MTLBuffer> cur_nbr  = d_nbr;
            id<MTLBuffer> nxt_nbr  = d_new_nbr;
            id<MTLBuffer> cur_cnt  = d_nbr_cnt;
            id<MTLBuffer> nxt_cnt  = d_new_cnt;
            id<MTLBuffer> cur_lpr  = d_lpr;
            id<MTLBuffer> nxt_lpr  = d_new_lpr;
            id<MTLBuffer> cur_mask = d_lam_mask;
            id<MTLBuffer> nxt_mask = d_new_mask;

            id<MTLComputeCommandEncoder> enc = nil;
            auto ensure_compute_enc = [&]() -> id<MTLComputeCommandEncoder> {
                if (enc == nil) enc = [cb2 computeCommandEncoder];
                return enc;
            };
            auto close_compute_enc = [&]() {
                if (enc != nil) {
                    [enc endEncoding];
                    enc = nil;
                }
            };

            for (int outer = 0; outer < outer_iters; ++outer) {
                if (outer < adam_outers) {
                    close_compute_enc();
                    {
                        id<MTLBlitCommandEncoder> blit = [cb2 blitCommandEncoder];
                        [blit fillBuffer:d_z1 range:NSMakeRange(0, z_bytes) value:0];
                        [blit fillBuffer:d_z2 range:NSMakeRange(0, z_bytes) value:0];
                        [blit endEncoding];
                    }
                    auto cenc = ensure_compute_enc();
                    const int adam_steps = std::max(24, inner_iters);
                    const double denom_steps = static_cast<double>((adam_steps > 1) ? (adam_steps - 1) : 1);
                    for (int t = 1; t <= adam_steps; ++t) {
                        encode_alm_fg(cenc, d_z, cur_nbr, cur_cnt, cur_lpr, cur_mask, 0, d_f, d_g);
                        const double bc1 = 1.0 - std::pow(0.85, static_cast<double>(t));
                        const double bc2 = 1.0 - std::pow(0.98, static_cast<double>(t));
                        const double cos_m = 0.15 + 0.425 * (1.0 + std::cos(PI * static_cast<double>(t - 1) / denom_steps));
                        Stage2AdamParams ap{B, n, double_to_df64(1.0 / bc2), double_to_df64(cos_m / bc1)};
                        [cenc setComputePipelineState:ctx.pso_adam_s2_df64];
                        [cenc setBuffer:d_z offset:0 atIndex:0];
                        [cenc setBuffer:d_g offset:0 atIndex:1];
                        [cenc setBuffer:d_z1 offset:0 atIndex:2];
                        [cenc setBuffer:d_z2 offset:0 atIndex:3];
                        [cenc setBuffer:d_lay_adm offset:0 atIndex:4];
                        [cenc setBytes:&ap length:sizeof(ap) atIndex:5];
                        [cenc dispatchThreadgroups:grid_B threadsPerThreadgroup:tg_D];
                    }
                } else {
                    // Note: d_S, d_Y, d_R never need zeroing because it=0 reads 0 slots and each
                    // iteration populates slot `head` before any subsequent step reads it!
                    auto cenc = ensure_compute_enc();
                    encode_alm_fg(cenc, d_z, cur_nbr, cur_cnt, cur_lpr, cur_mask, 0, d_f, d_g);

                    int head = 0;
                    for (int it = 0; it < inner_iters; ++it) {
                        LbfgsDirParams dp{B, D, it, head};
                        [cenc setComputePipelineState:pso_lbfgs_dir];
                        [cenc setBuffer:d_z offset:0 atIndex:0];
                        [cenc setBuffer:d_g offset:0 atIndex:1];
                        [cenc setBuffer:d_S offset:0 atIndex:2];
                        [cenc setBuffer:d_Y offset:0 atIndex:3];
                        [cenc setBuffer:d_R offset:0 atIndex:4];
                        [cenc setBuffer:d_dir offset:0 atIndex:5];
                        [cenc setBuffer:d_dg offset:0 atIndex:6];
                        [cenc setBuffer:d_z1 offset:0 atIndex:7];
                        [cenc setBuffer:d_z2 offset:0 atIndex:8];
                        [cenc setBytes:&dp length:sizeof(dp) atIndex:9];
                        [cenc dispatchThreadgroups:grid_B threadsPerThreadgroup:tg_D];

                        // Always evaluate unit step z1 = z + dir
                        encode_alm_fg(cenc, d_z1, cur_nbr, cur_cnt, cur_lpr, cur_mask, 0, d_f1, d_g1);
                        // Mode 3: Only evaluate fallback z2 = z + 0.25*dir for threadgroups where z1 failed Armijo!
                        encode_alm_fg(cenc, d_z2, cur_nbr, cur_cnt, cur_lpr, cur_mask, 3, d_f2, d_g2, d_f, d_dg, d_f1);

                        LbfgsAcceptParams acp{B, D, head, 0};
                        [cenc setComputePipelineState:ctx.pso_lbfgs_acc_df64];
                        [cenc setBuffer:d_z offset:0 atIndex:0];
                        [cenc setBuffer:d_f offset:0 atIndex:1];
                        [cenc setBuffer:d_g offset:0 atIndex:2];
                        [cenc setBuffer:d_dg offset:0 atIndex:3];
                        [cenc setBuffer:d_z1 offset:0 atIndex:4];
                        [cenc setBuffer:d_f1 offset:0 atIndex:5];
                        [cenc setBuffer:d_g1 offset:0 atIndex:6];
                        [cenc setBuffer:d_z2 offset:0 atIndex:7];
                        [cenc setBuffer:d_f2 offset:0 atIndex:8];
                        [cenc setBuffer:d_g2 offset:0 atIndex:9];
                        [cenc setBuffer:d_S offset:0 atIndex:10];
                        [cenc setBuffer:d_Y offset:0 atIndex:11];
                        [cenc setBuffer:d_R offset:0 atIndex:12];
                        [cenc setBytes:&acp length:sizeof(acp) atIndex:13];
                        [cenc dispatchThreadgroups:grid_B threadsPerThreadgroup:tg_D];

                        head = (head + 1) % LBFGS_HIST;
                    }
                }

                // Mode 2: Update PHR multipliers + bitmask + monotonic Verlet-inflated tracking + center z
                auto cenc = ensure_compute_enc();
                encode_alm_outer(cenc, d_z, cur_nbr, cur_cnt, cur_lpr, cur_mask, 2,
                                 d_best_vL, d_best_vp);

                if (outer + 1 < outer_iters) {
                    if (K > 0) {
                        [cenc setComputePipelineState:ctx.pso_verlet_df64];
                        [cenc setBuffer:d_z offset:0 atIndex:0];
                        [cenc setBuffer:nxt_nbr offset:0 atIndex:1];
                        [cenc setBuffer:nxt_cnt offset:0 atIndex:2];
                        [cenc setBytes:&vp_s2 length:sizeof(vp_s2) atIndex:3];
                        [cenc setThreadgroupMemoryLength:sh_verlet atIndex:0];
                        [cenc dispatchThreadgroups:grid_B threadsPerThreadgroup:tg_n];

                        CarryParams cp{B, n, K, 0};
                        [cenc setComputePipelineState:ctx.pso_carry_df64];
                        [cenc setBuffer:cur_nbr offset:0 atIndex:0];
                        [cenc setBuffer:cur_cnt offset:0 atIndex:1];
                        [cenc setBuffer:cur_lpr offset:0 atIndex:2];
                        [cenc setBuffer:cur_mask offset:0 atIndex:3];
                        [cenc setBuffer:nxt_nbr offset:0 atIndex:4];
                        [cenc setBuffer:nxt_cnt offset:0 atIndex:5];
                        [cenc setBuffer:nxt_lpr offset:0 atIndex:6];
                        [cenc setBuffer:nxt_mask offset:0 atIndex:7];
                        [cenc setBytes:&cp length:sizeof(cp) atIndex:8];
                        [cenc dispatchThreadgroups:grid_B threadsPerThreadgroup:tg_n];

                        std::swap(cur_nbr, nxt_nbr);
                        std::swap(cur_cnt, nxt_cnt);
                        std::swap(cur_lpr, nxt_lpr);
                        std::swap(cur_mask, nxt_mask);
                    }
                    ScaleRhoParams srp{B, 0, double_to_df64(3.5)};
                    [cenc setComputePipelineState:ctx.pso_scale_rho_df64];
                    [cenc setBuffer:d_rho offset:0 atIndex:0];
                    [cenc setBytes:&srp length:sizeof(srp) atIndex:1];
                    [cenc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((B + 127) / 128), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
            close_compute_enc();
            run_command_buffer(cb2);
            check_command_buffer(cb2, "stage2-alm");
        }

        const Df64* bvp_ptr = static_cast<const Df64*>(d_best_vp.contents);
        const Df64* z_ptr   = static_cast<const Df64*>(d_z.contents);
        parallel_for_batch(B, n, [&](int b) {
            const Df64* src_a = bvp_ptr + static_cast<size_t>(b) * n * 3;
            const Df64* src_b = z_ptr + static_cast<size_t>(b) * D;
            auto va = exact_all_pairs_inflate_df64_ptr(src_a, n, 1e-12, false);
            auto vb = exact_all_pairs_inflate_df64_ptr(src_b, n, 1e-12, false);
            best_out[b] = (vb.L_inf < va.L_inf) ? std::move(vb) : std::move(va);
        });
    }

    s2_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::vector<int> order(B);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return best_out[a].L_inf < best_out[b].L_inf; });

    Stage2CudaOutput res;
    res.stage2_sec = s2_sec;
    res.batch_size = B;
    res.gpu_layouts_per_sec = static_cast<double>(B) / std::max(1e-6, s2_sec);
    res.p_top.resize(B);
    res.L_top.resize(B);
    res.gap_top.resize(B);
    res.orig_indices.resize(B);

    for (int r = 0; r < B; ++r) {
        int idx = order[r];
        res.p_top[r] = std::move(best_out[idx].p_out);
        res.L_top[r] = best_out[idx].L_inf;
        res.gap_top[r] = best_out[idx].min_gap;
        res.orig_indices[r] = idx;
    }
    return res;
}

}  // namespace ff
