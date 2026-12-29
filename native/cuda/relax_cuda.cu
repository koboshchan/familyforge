#include "ff_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace ff {
namespace {

constexpr int BLOCK_THREADS = 256;
constexpr int STAGE1_CHUNK = 20;
constexpr int MAX_N_SHARED = 1024;
constexpr int MAX_PER_THREAD = 4;   // 256 * 4 = 1024 >= max n (1000)
constexpr int MAX_K_NBR = 32;
constexpr int LBFGS_HIST = 8;
constexpr int MAX_D_PER_THREAD = 12;  // 256 * 12 = 3072 >= 3*1000 + 1

#define FF_CUDA_CHECK(call)                                                                     \
    do {                                                                                        \
        cudaError_t err__ = (call);                                                             \
        if (err__ != cudaSuccess) {                                                             \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +           \
                                     std::to_string(__LINE__) + " (" +                          \
                                     cudaGetErrorString(err__) + ")");                          \
        }                                                                                       \
    } while (0)

// Thread-local reusable device memory pool to avoid repeated WDDM cudaMalloc/cudaFree locks
class CudaScratchPool {
public:
    ~CudaScratchPool() {
        for (auto& s : slots_) {
            if (s.ptr) cudaFree(s.ptr);
        }
    }

    // Drop cached pointers before cudaDeviceReset() so corrupted/freed allocations are never reused.
    void invalidate() {
        for (auto& s : slots_) {
            s.ptr = nullptr;
            s.bytes = 0;
        }
    }

    template <typename T>
    T* get(int slot, size_t count) {
        size_t bytes = std::max<size_t>(64, count * sizeof(T));
        if (static_cast<int>(slots_.size()) <= slot) {
            slots_.resize(slot + 1);
        }
        auto& s = slots_[slot];
        if (s.bytes < bytes) {
            if (s.ptr) {
                cudaFree(s.ptr);
                s.ptr = nullptr;
                s.bytes = 0;
            }
            size_t alloc_bytes = bytes + (bytes >> 3);  // +12.5% headroom
            FF_CUDA_CHECK(cudaMalloc(&s.ptr, alloc_bytes));
            s.bytes = alloc_bytes;
        }
        return static_cast<T*>(s.ptr);
    }

private:
    struct Slot {
        void* ptr = nullptr;
        size_t bytes = 0;
    };
    std::vector<Slot> slots_;
};

CudaScratchPool& scratch_pool() {
    thread_local CudaScratchPool pool;
    return pool;
}

std::pair<double, double> estimate_cuda_tflops(const std::string& name, int major, int minor) {
    std::string up = name;
    for (char& c : up) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    if (up.find("H100") != std::string::npos || up.find("H200") != std::string::npos)
        return {34.0, 67.0};
    if (up.find("A100") != std::string::npos || (major == 8 && minor == 0))
        return {9.7, 19.5};
    if (up.find("V100") != std::string::npos || (major == 7 && minor == 0))
        return {7.8, 15.7};
    if (up.find("L40") != std::string::npos) return {0.71, 90.5};
    if (up.find("L4") != std::string::npos) return {0.38, 24.2};
    if (up.find("T4") != std::string::npos) return {0.25, 8.1};
    if (up.find("4090") != std::string::npos) return {1.29, 82.6};
    if (up.find("4080") != std::string::npos) return {0.76, 48.7};
    if (up.find("4070") != std::string::npos) return {0.55, 35.5};
    if (up.find("3090") != std::string::npos) return {0.56, 35.6};
    return (major >= 8) ? std::make_pair(0.50, 20.0) : std::make_pair(0.25, 8.0);
}

// ---------------------------------------------------------------------------
// Stateless Device PRNG (SplitMix64 + Box-Muller) & Block Reductions
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ float rand_uniform01(uint64_t& st) {
    uint32_t u = static_cast<uint32_t>(splitmix64(st) >> 40);
    return (static_cast<float>(u) + 0.5f) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float2 rand_normal2(uint64_t& st) {
    float u1 = fmaxf(1e-7f, rand_uniform01(st));
    float u2 = rand_uniform01(st);
    float r = sqrtf(-2.0f * logf(u1));
    float ang = 6.283185307179586f * u2;
    float s, c;
    sincosf(ang, &s, &c);
    return make_float2(r * c, r * s);
}

template <typename T>
__device__ __forceinline__ void block_reduce_sum2(T v0, T v1, T sh[2][16], T& out0, T& out1) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    const int tid = threadIdx.x;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v0 += __shfl_down_sync(0xffffffffu, v0, off);
        v1 += __shfl_down_sync(0xffffffffu, v1, off);
    }
    if ((tid & 31) == 0) {
        sh[0][tid >> 5] = v0;
        sh[1][tid >> 5] = v1;
    }
    __syncthreads();
    if (tid < 32) {
        T w0 = (tid < NUM_WARPS) ? sh[0][tid] : static_cast<T>(0);
        T w1 = (tid < NUM_WARPS) ? sh[1][tid] : static_cast<T>(0);
        #pragma unroll
        for (int off = NUM_WARPS / 2; off > 0; off >>= 1) {
            w0 += __shfl_down_sync(0xffffffffu, w0, off);
            w1 += __shfl_down_sync(0xffffffffu, w1, off);
        }
        if (tid == 0) {
            sh[0][NUM_WARPS] = w0;
            sh[1][NUM_WARPS] = w1;
        }
    }
    __syncthreads();
    out0 = sh[0][NUM_WARPS];
    out1 = sh[1][NUM_WARPS];
}

template <int MaxThreads = BLOCK_THREADS, typename T, int N>
__device__ __forceinline__ void block_reduce_minmax(T vmin, T vmax, T sh[2][N], T& out_min, T& out_max) {
    constexpr int NUM_WARPS = MaxThreads / 32;
    static_assert(N > NUM_WARPS && NUM_WARPS <= 32);
    static_assert((NUM_WARPS & (NUM_WARPS - 1)) == 0);
    const int tid = threadIdx.x;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        T omin = __shfl_down_sync(0xffffffffu, vmin, off);
        T omax = __shfl_down_sync(0xffffffffu, vmax, off);
        if (omin < vmin) vmin = omin;
        if (omax > vmax) vmax = omax;
    }
    if ((tid & 31) == 0) {
        sh[0][tid >> 5] = vmin;
        sh[1][tid >> 5] = vmax;
    }
    __syncthreads();
    if (tid < 32) {
        // Smaller stage-one blocks still reduce a full tree. Replicate warp
        // zero for inactive leaves so they cannot affect either extremum.
        const int warp = tid < int(blockDim.x) / 32 ? tid : 0;
        T wmin = sh[0][warp];
        T wmax = sh[1][warp];
        #pragma unroll
        for (int off = NUM_WARPS / 2; off > 0; off >>= 1) {
            T omin = __shfl_down_sync(0xffffffffu, wmin, off);
            T omax = __shfl_down_sync(0xffffffffu, wmax, off);
            if (omin < wmin) wmin = omin;
            if (omax > wmax) wmax = omax;
        }
        if (tid == 0) {
            sh[0][NUM_WARPS] = wmin;
            sh[1][NUM_WARPS] = wmax;
        }
    }
    __syncthreads();
    out_min = sh[0][NUM_WARPS];
    out_max = sh[1][NUM_WARPS];
}

// ---------------------------------------------------------------------------
// Kernel 1: On-Device Seed Pack Fan-Out + D4 Perturbation + Centering
// ---------------------------------------------------------------------------
__global__ void k_fanout_seed_pack_f32(
    const float* __restrict__ d_seeds,  // [K_seeds, n, 3]
    int K_seeds,
    int B,
    int n,
    uint64_t seed,
    float* __restrict__ d_out           // [B, n, 3]
) {
    __shared__ float sh_red[2][16];
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;

    int src_k = (b < K_seeds) ? b : ((b - K_seeds) % K_seeds);
    bool perturb = (b >= K_seeds);
    int mode = perturb ? (((b - K_seeds) / (K_seeds > 0 ? K_seeds : 1)) & 7) : 0;

    const float sig_xy_tbl[4]  = {0.0003f, 0.0015f, 0.0055f, 0.0150f};
    const float sig_ang_tbl[4] = {0.0004f, 0.0020f, 0.0075f, 0.0200f};

    uint64_t b_rng = seed ^ (static_cast<uint64_t>(b) * 0xD1B54A32D192ED03ULL);
    bool flip_x = false;
    bool rot90 = false;
    float anchor_x = 0.0f, anchor_y = 0.0f;
    float pocket_r2 = 0.0f;
    float strip_shift = 0.0f;
    bool strip_y = false;
    float wall_cut = 0.0f;

    const float* src_base = d_seeds + static_cast<size_t>(src_k) * n * 3;
    if (perturb) {
        uint64_t sym_bits = splitmix64(b_rng);
        flip_x = (sym_bits & 1ULL) != 0;
        rot90 = (sym_bits & 2ULL) != 0;
        int a_idx = static_cast<int>((sym_bits >> 8) % static_cast<uint64_t>(n));
        // For localized defect-pocket & strip modes, probe up to 8 candidates to anchor on a tilted defect square!
        if (mode >= 4 && mode <= 6) {
            uint64_t probe_rng = b_rng ^ 0x94D049BB133111EBULL;
            for (int pr = 0; pr < 8; ++pr) {
                int cand = static_cast<int>(splitmix64(probe_rng) % static_cast<uint64_t>(n));
                float ang = src_base[3 * cand + 2];
                float folded = ang - 1.5707963267948966f * rintf(ang * 0.6366197723675813f);
                if (fabsf(folded) > 0.008f) {
                    a_idx = cand;
                    break;
                }
            }
        }
        anchor_x = src_base[3 * a_idx + 0];
        anchor_y = src_base[3 * a_idx + 1];
        if (mode == 4) {
            pocket_r2 = 2.6f * 2.6f;
        } else if (mode == 5) {
            pocket_r2 = 4.2f * 4.2f;
        } else if (mode == 6) {
            strip_y = ((sym_bits & 4ULL) != 0);
            strip_shift = (rand_uniform01(b_rng) - 0.5f) * 0.024f;
        } else if (mode == 7) {
            wall_cut = fmaxf(1.0f, 0.5f * sqrtf(static_cast<float>(n)) - 2.2f);
        }
    }

    float rx[MAX_PER_THREAD], ry[MAX_PER_THREAD], ra[MAX_PER_THREAD];
    float min_x = 1e30f, max_x = -1e30f, min_y = 1e30f, max_y = -1e30f;

    #pragma unroll
    for (int s = 0; s < MAX_PER_THREAD; ++s) {
        const int i = tid + s * BLOCK_THREADS;
        if (i < n) {
            float x = src_base[3 * i + 0];
            float y = src_base[3 * i + 1];
            float a = src_base[3 * i + 2];

            if (perturb) {
                uint64_t st = seed ^ (static_cast<uint64_t>(b) * 1000003ULL + static_cast<uint64_t>(i) * 9176ULL);
                float2 nxy = rand_normal2(st);
                float2 na = rand_normal2(st);
                float sig_xy = 0.00015f;
                float sig_ang = 0.00020f;
                if (mode < 4) {
                    sig_xy = sig_xy_tbl[mode];
                    sig_ang = sig_ang_tbl[mode];
                } else if (mode == 4 || mode == 5) {
                    // Localized defect pocket: preserve exterior crystal contacts while unlocking a local rearrangement
                    float dx = x - anchor_x;
                    float dy = y - anchor_y;
                    if (dx * dx + dy * dy <= pocket_r2) {
                        sig_xy = (mode == 4) ? 0.0090f : 0.0170f;
                        sig_ang = (mode == 4) ? 0.0140f : 0.0260f;
                    }
                } else if (mode == 6) {
                    // Coherent strip/seam shear + local jitter along one row or column band
                    float dist_s = fabsf((strip_y ? y : x) - (strip_y ? anchor_y : anchor_x));
                    if (dist_s <= 1.6f) {
                        if (strip_y) x += strip_shift;
                        else y += strip_shift;
                        sig_xy = 0.0045f;
                        sig_ang = 0.0070f;
                    }
                } else {
                    // Boundary-layer unlock: free outer rim squares while holding interior lattice tight
                    if (fmaxf(fabsf(x), fabsf(y)) >= wall_cut) {
                        sig_xy = 0.0075f;
                        sig_ang = 0.0130f;
                    }
                }
                x += nxy.x * sig_xy;
                y += nxy.y * sig_xy;
                a += na.x * sig_ang;
                if (flip_x) {
                    x = -x;
                    a = -a;
                }
                if (rot90) {
                    float xo = x;
                    x = -y;
                    y = xo;
                    a += 1.5707963267948966f;
                }
            }
            rx[s] = x;
            ry[s] = y;
            ra[s] = a;

            float sn, cs;
            sincosf(a, &sn, &cs);
            float h = 0.5f * (fabsf(cs) + fabsf(sn));
            min_x = fminf(min_x, x - h);
            max_x = fmaxf(max_x, x + h);
            min_y = fminf(min_y, y - h);
            max_y = fmaxf(max_y, y + h);
        }
    }

    float gx_min, gx_max, gy_min, gy_max;
    block_reduce_minmax(min_x, max_x, sh_red, gx_min, gx_max);
    block_reduce_minmax(min_y, max_y, sh_red, gy_min, gy_max);
    float cx = 0.5f * (gx_min + gx_max);
    float cy = 0.5f * (gy_min + gy_max);

    float* dst_base = d_out + static_cast<size_t>(b) * n * 3;
    #pragma unroll
    for (int s = 0; s < MAX_PER_THREAD; ++s) {
        const int i = tid + s * BLOCK_THREADS;
        if (i < n) {
            dst_base[3 * i + 0] = rx[s] - cx;
            dst_base[3 * i + 1] = ry[s] - cy;
            dst_base[3 * i + 2] = ra[s];
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Shared-Memory Spatial-Grid Verlet Builder (Zero stack spills, -1 sentinel)
// Stores d_nbr in [B, K, n] layout so thread i reads d_nbr[(b*K + k)*n + i] coalesced.
// ---------------------------------------------------------------------------
template <typename T>
__global__ void k_build_verlet_neighbors(
    const T* __restrict__ d_p,          // [B, stride_elems] where first 3*n are (x,y,a)
    int stride_elems,
    int B,
    int n,
    int K,
    float cut_r,
    int16_t* __restrict__ d_nbr         // [B, K, n]
) {
    extern __shared__ float sh_xy_buf[];
    float* sh_x = sh_xy_buf;
    float* sh_y = sh_xy_buf + n;
    __shared__ float sh_red[2][16];
    __shared__ int16_t sh_head[256];
    __shared__ int16_t sh_next[MAX_N_SHARED];
    __shared__ uint8_t sh_cell[MAX_N_SHARED];

    const int b = blockIdx.x;
    if (b >= B || K <= 0) return;
    const int tid = threadIdx.x;

    const T* p_base = d_p + static_cast<size_t>(b) * stride_elems;
    float min_x = 1e30f, max_x = -1e30f, min_y = 1e30f, max_y = -1e30f;
    for (int i = tid; i < n; i += BLOCK_THREADS) {
        float x = static_cast<float>(p_base[3 * i + 0]);
        float y = static_cast<float>(p_base[3 * i + 1]);
        sh_x[i] = x;
        sh_y[i] = y;
        min_x = fminf(min_x, x);
        max_x = fmaxf(max_x, x);
        min_y = fminf(min_y, y);
        max_y = fmaxf(max_y, y);
    }

    int16_t* nbr_base = d_nbr + static_cast<size_t>(b) * K * n;
    const float cut2 = cut_r * cut_r;

    if (n <= 64) {
        __syncthreads();
        for (int i = tid; i < n; i += BLOCK_THREADS) {
            float xi = sh_x[i], yi = sh_y[i];
            int cnt = 0;
            float worst_d2 = cut2;
            int worst_k = -1;
            for (int j = 0; j < n; ++j) {
                if (j == i) continue;
                float dx = xi - sh_x[j];
                float dy = yi - sh_y[j];
                float d2 = dx * dx + dy * dy;
                if (d2 < worst_d2) {
                    if (cnt < K) {
                        nbr_base[static_cast<size_t>(cnt) * n + i] = static_cast<int16_t>(j);
                        ++cnt;
                    } else {
                        if (worst_k < 0) {
                            worst_d2 = -1.0f;
                            worst_k = 0;
                            for (int m = 0; m < K; ++m) {
                                int jm = nbr_base[static_cast<size_t>(m) * n + i];
                                float dxm = xi - sh_x[jm], dym = yi - sh_y[jm];
                                float dm2 = dxm * dxm + dym * dym;
                                if (dm2 > worst_d2) { worst_d2 = dm2; worst_k = m; }
                            }
                        }
                        if (d2 < worst_d2) {
                            nbr_base[static_cast<size_t>(worst_k) * n + i] = static_cast<int16_t>(j);
                            worst_d2 = -1.0f;
                            worst_k = 0;
                            for (int m = 0; m < K; ++m) {
                                int jm = nbr_base[static_cast<size_t>(m) * n + i];
                                float dxm = xi - sh_x[jm], dym = yi - sh_y[jm];
                                float dm2 = dxm * dxm + dym * dym;
                                if (dm2 > worst_d2) { worst_d2 = dm2; worst_k = m; }
                            }
                        }
                    }
                }
            }
            if (cnt < K) {
                nbr_base[static_cast<size_t>(cnt) * n + i] = static_cast<int16_t>(-1);
            }
        }
        return;
    }

    float gx0, gx1, gy0, gy1;
    block_reduce_minmax(min_x, max_x, sh_red, gx0, gx1);
    block_reduce_minmax(min_y, max_y, sh_red, gy0, gy1);

    float span = fmaxf(gx1 - gx0, gy1 - gy0);
    if (!(span >= 0.0f && span < 1e15f)) span = 0.0f;
    const float cs = fmaxf(cut_r, span * (1.0f / 15.0f) + 1e-3f);
    const float inv_cs = 1.0f / cs;

    for (int i = tid; i < n; i += BLOCK_THREADS) {
        float u = (sh_x[i] - gx0) * inv_cs;
        float v = (sh_y[i] - gy0) * inv_cs;
        int cx = (u >= 0.0f) ? ((u < 15.0f) ? static_cast<int>(u) : 15) : 0;
        int cy = (v >= 0.0f) ? ((v < 15.0f) ? static_cast<int>(v) : 15) : 0;
        sh_cell[i] = static_cast<uint8_t>((cy << 4) | cx);
    }
    __syncthreads();

    // Deterministic parallel cell linking: thread tid (0..255) owns cell tid via broadcast reads.
    int16_t head = -1;
    for (int i = n - 1; i >= 0; --i) {
        if (sh_cell[i] == static_cast<uint8_t>(tid)) {
            sh_next[i] = head;
            head = static_cast<int16_t>(i);
        }
    }
    sh_head[tid] = head;
    __syncthreads();

    for (int i = tid; i < n; i += BLOCK_THREADS) {
        const float xi = sh_x[i];
        const float yi = sh_y[i];
        const uint8_t ci_pack = sh_cell[i];
        const int cxi = ci_pack & 15;
        const int cyi = ci_pack >> 4;

        const int cy_lo = (cyi > 0) ? (cyi - 1) : 0;
        const int cy_hi = (cyi < 15) ? (cyi + 1) : 15;
        const int cx_lo = (cxi > 0) ? (cxi - 1) : 0;
        const int cx_hi = (cxi < 15) ? (cxi + 1) : 15;

        int cnt = 0;
        float worst_d2 = cut2;
        int worst_k = -1;

        for (int cy = cy_lo; cy <= cy_hi; ++cy) {
            const int row_off = cy << 4;
            for (int cx = cx_lo; cx <= cx_hi; ++cx) {
                for (int j = sh_head[row_off | cx]; j >= 0; j = sh_next[j]) {
                    if (j == i) continue;
                    float dx = xi - sh_x[j];
                    float dy = yi - sh_y[j];
                    float d2 = dx * dx + dy * dy;
                    if (d2 < worst_d2) {
                        if (cnt < K) {
                            nbr_base[static_cast<size_t>(cnt) * n + i] = static_cast<int16_t>(j);
                            ++cnt;
                        } else {
                            if (worst_k < 0) {
                                worst_d2 = -1.0f;
                                worst_k = 0;
                                for (int m = 0; m < K; ++m) {
                                    int jm = nbr_base[static_cast<size_t>(m) * n + i];
                                    float dxm = xi - sh_x[jm], dym = yi - sh_y[jm];
                                    float dm2 = dxm * dxm + dym * dym;
                                    if (dm2 > worst_d2) { worst_d2 = dm2; worst_k = m; }
                                }
                            }
                            if (d2 < worst_d2) {
                                nbr_base[static_cast<size_t>(worst_k) * n + i] = static_cast<int16_t>(j);
                                worst_d2 = -1.0f;
                                worst_k = 0;
                                for (int m = 0; m < K; ++m) {
                                    int jm = nbr_base[static_cast<size_t>(m) * n + i];
                                    float dxm = xi - sh_x[jm], dym = yi - sh_y[jm];
                                    float dm2 = dxm * dxm + dym * dym;
                                    if (dm2 > worst_d2) { worst_d2 = dm2; worst_k = m; }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (cnt < K) {
            nbr_base[static_cast<size_t>(cnt) * n + i] = static_cast<int16_t>(-1);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Stage-1 Initialization (Centering + Compact-Seed Wall Lock Schedule)
// ---------------------------------------------------------------------------
__global__ void k_init_stage1_f32(
    float* __restrict__ d_p,
    int B,
    int n,
    float L_ref,
    float L_lb,
    const float* __restrict__ d_deltas,
    int n_deltas,
    float* __restrict__ d_L_start,
    float* __restrict__ d_L_tgt
) {
    __shared__ float sh_red[2][16];
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;

    float* p_base = d_p + static_cast<size_t>(b) * n * 3;
    float min_x = 1e30f, max_x = -1e30f, min_y = 1e30f, max_y = -1e30f;
    for (int i = tid; i < n; i += BLOCK_THREADS) {
        float x = p_base[3 * i + 0];
        float y = p_base[3 * i + 1];
        float a = p_base[3 * i + 2];
        float s, c;
        sincosf(a, &s, &c);
        float h = 0.5f * (fabsf(c) + fabsf(s));
        min_x = fminf(min_x, x - h);
        max_x = fmaxf(max_x, x + h);
        min_y = fminf(min_y, y - h);
        max_y = fmaxf(max_y, y + h);
    }

    float gx_min, gx_max, gy_min, gy_max;
    block_reduce_minmax(min_x, max_x, sh_red, gx_min, gx_max);
    block_reduce_minmax(min_y, max_y, sh_red, gy_min, gy_max);

    float cx = 0.5f * (gx_min + gx_max);
    float cy = 0.5f * (gy_min + gy_max);
    float ext0 = fmaxf(gx_max - gx_min, gy_max - gy_min);

    for (int i = tid; i < n; i += BLOCK_THREADS) {
        p_base[3 * i + 0] -= cx;
        p_base[3 * i + 1] -= cy;
    }

    if (tid == 0) {
        float L_tgt = fmaxf(L_lb, L_ref - d_deltas[b % n_deltas]);
        float L_start = (ext0 <= L_tgt * 1.003f)
            ? fmaxf(L_tgt, ext0)
            : fmaxf(L_tgt * 1.015f, ext0 * 0.995f);
        d_L_tgt[b] = L_tgt;
        d_L_start[b] = L_start;
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: Fused Multi-Step Shared-Memory Stage-1 SAT + Wall Penalty Adam
// Executes `t_start .. t_end` (20 steps) inside ONE kernel launch!
// ---------------------------------------------------------------------------
// One square per thread keeps all nine state variables in registers.
__global__ __launch_bounds__(MAX_N_SHARED) void k_stage1_sat_adam_fused_f32(
    float* __restrict__ d_p,            // [B, n, 3]
    float* __restrict__ d_m1,           // [B, n, 3]
    float* __restrict__ d_v2,           // [B, n, 3]
    const int16_t* __restrict__ d_nbr,  // [B, K, n]
    const float* __restrict__ d_L_start,
    const float* __restrict__ d_L_tgt,
    int B,
    int n,
    int K,
    int t_start,
    int t_end,
    int total_steps,
    int ramp_steps
) {
    extern __shared__ float sh_s1[];
    float* sh_x = sh_s1;
    float* sh_y = sh_x + n;
    float* sh_c = sh_y + n;
    float* sh_s = sh_c + n;
    __shared__ float sh_red[2][MAX_N_SHARED / 32 + 1];

    const int b = blockIdx.x;
    if (b >= B) return;
    const int i = threadIdx.x;

    const float L_s = d_L_start[b];
    const float L_t = d_L_tgt[b];
    float* p_base = d_p + static_cast<size_t>(b) * n * 3;
    float* m1_base = d_m1 + static_cast<size_t>(b) * n * 3;
    float* v2_base = d_v2 + static_cast<size_t>(b) * n * 3;
    const int16_t* nbr_base = d_nbr + static_cast<size_t>(b) * K * n;

    int count = 0;
    float rx, ry, ra;
    float m1x, m1y, m1a;
    float v2x, v2y, v2a;

    if (i < n) {
        while (count < K && nbr_base[count * n + i] >= 0) ++count;
        rx = p_base[3 * i + 0];
        ry = p_base[3 * i + 1];
        ra = p_base[3 * i + 2];
        m1x = t_start == 1 ? 0.0f : m1_base[3 * i + 0];
        m1y = t_start == 1 ? 0.0f : m1_base[3 * i + 1];
        m1a = t_start == 1 ? 0.0f : m1_base[3 * i + 2];
        v2x = t_start == 1 ? 0.0f : v2_base[3 * i + 0];
        v2y = t_start == 1 ? 0.0f : v2_base[3 * i + 1];
        v2a = t_start == 1 ? 0.0f : v2_base[3 * i + 2];

        sh_x[i] = rx;
        sh_y[i] = ry;
        sincosf(ra, &sh_s[i], &sh_c[i]);
    }
    constexpr float beta1 = 0.88f;
    constexpr float beta2 = 0.99f;
    constexpr float one_m_b1 = 1.0f - beta1;
    constexpr float one_m_b2 = 1.0f - beta2;
    constexpr float adam_eps = 1e-8f;
    constexpr float lr_xy = 0.048f;
    constexpr float lr_ang = 0.065f;
    constexpr float eps2_wall = 1e-14f;
    constexpr float eps2_pair = 1e-10f;

    const float lr_mult = ((b & 1) == 0) ? 1.0f : 0.72f;
    const float aniso_sign = ((b & 3) == 2) ? 1.0f : (((b & 3) == 3) ? -1.0f : 0.0f);
    const float denom_steps = static_cast<float>((total_steps > 1) ? (total_steps - 1) : 1);

    // Each lane of the first warp prepares one step for the entire block.
    struct Step { float half_Lx, half_Ly, inv_bc2, step_xy, step_ang; };
    static_assert(STAGE1_CHUNK <= 32);
    __shared__ Step schedule[STAGE1_CHUNK];
    if (i <= t_end - t_start) {
        const int t = t_start + i;
        float L_cur = (t <= ramp_steps)
            ? (L_s + (L_t - L_s) * (static_cast<float>(t) / static_cast<float>(ramp_steps)))
            : L_t;
        float half_L = 0.5f * L_cur;
        float prog = static_cast<float>(t - 1) / denom_steps;
        // Mild temporary anisotropic box breathing on 50% of runs during first 35% of steps
        // to help square-locked defect pockets slide past saddle points before locking square!
        float aniso = (aniso_sign != 0.0f && prog < 0.35f)
            ? (aniso_sign * 0.004f * (1.0f - prog * (1.0f / 0.35f)))
            : 0.0f;
        float half_Lx = half_L * (1.0f + aniso);
        float half_Ly = half_L * (1.0f - aniso);

        float bc1 = 1.0f - powf(beta1, static_cast<float>(t));
        float bc2 = 1.0f - powf(beta2, static_cast<float>(t));
        float inv_bc2 = 1.0f / bc2;
        float cos_mult = 0.06f + 0.47f * (1.0f + cosf(3.14159265358979323846f * prog));
        if (prog > 0.85f) {
            float tail = (prog - 0.85f) * (1.0f / 0.15f);
            cos_mult *= (1.0f - 0.75f * tail);  // smooth final-15% settle without hurting mid-run relaxation
        }
        float step_xy = (cos_mult / bc1) * lr_xy * lr_mult;
        float step_ang = (cos_mult / bc1) * lr_ang * lr_mult;
        schedule[i] = {half_Lx, half_Ly, inv_bc2, step_xy, step_ang};
    }
    __syncthreads();

    for (int t = t_start; t <= t_end; ++t) {
        if (i < n) {
            const auto [half_Lx, half_Ly, inv_bc2, step_xy, step_ang] = schedule[t - t_start];
            float xi = rx, yi = ry;
            float ci = sh_c[i], si = sh_s[i];

            float c2w = ci * ci + eps2_wall;
            float s2w = si * si + eps2_wall;
            float inv_sc = rsqrtf(c2w);
            float inv_ss = rsqrtf(s2w);
            float h = 0.5f * (c2w * inv_sc + s2w * inv_ss);
            float dh_da = 0.5f * ci * si * (inv_ss - inv_sc);

            float wx = fmaxf(fabsf(xi) + h - half_Lx, 0.0f);
            float wy = fmaxf(fabsf(yi) + h - half_Ly, 0.0f);

            float gx = ((xi > 0.0f) ? 1.0f : ((xi < 0.0f) ? -1.0f : 0.0f)) * wx;
            float gy = ((yi > 0.0f) ? 1.0f : ((yi < 0.0f) ? -1.0f : 0.0f)) * wy;
            float ga = (wx + wy) * dh_da;

            // Compact the nearby pairs before SAT so lanes process their
            // first contact together. Low bits preserve the original sum order.
            static_assert(MAX_K_NBR <= 32);
            unsigned nearby = 0;
            #pragma unroll 4
            for (int k = 0; k < count; ++k) {
                int j = nbr_base[k * n + i];
                float dx = xi - sh_x[j];
                float dy = yi - sh_y[j];
                if (dx * dx + dy * dy <= 2.001f) nearby |= 1u << k;
            }
            while (nearby) {
                int k = __ffs(nearby) - 1;
                nearby &= nearby - 1;
                int j = nbr_base[k * n + i];
                float dx = xi - sh_x[j];
                float dy = yi - sh_y[j];
                float cj = sh_c[j];
                float sj = sh_s[j];

                float u = dx * ci + dy * si;
                float v = -dx * si + dy * ci;
                float w = dx * cj + dy * sj;
                float zz = -dx * sj + dy * cj;

                float au = fabsf(u), av = fabsf(v), aw = fabsf(w), az = fabsf(zz);
                float m = fmaxf(fmaxf(au, av), fmaxf(aw, az));

                float co = ci * cj + si * sj;
                float so = si * cj - ci * sj;
                float c2e = co * co + eps2_pair;
                float s2e = so * so + eps2_pair;
                float inv_sco = rsqrtf(c2e);
                float inv_sso = rsqrtf(s2e);
                float r = 0.5f * (1.0f + c2e * inv_sco + s2e * inv_sso);

                float ov = r - m;
                if (ov > 0.0f) {
                    bool is_u = (au >= m);
                    bool is_v = (!is_u) && (av >= m);
                    bool is_w = (!is_u) && (!is_v) && (aw >= m);
                    float nx, ny;
                    if (is_u) {
                        float sg = (u >= 0.0f) ? 1.0f : -1.0f;
                        nx = ci * sg; ny = si * sg;
                    } else if (is_v) {
                        float sg = (v >= 0.0f) ? 1.0f : -1.0f;
                        nx = -si * sg; ny = ci * sg;
                    } else if (is_w) {
                        float sg = (w >= 0.0f) ? 1.0f : -1.0f;
                        nx = cj * sg; ny = sj * sg;
                    } else {
                        float sg = (zz >= 0.0f) ? 1.0f : -1.0f;
                        nx = -sj * sg; ny = cj * sg;
                    }
                    float dr_da = 0.5f * co * so * (inv_sso - inv_sco);
                    float dm_da = (is_u || is_v) ? (dy * nx - dx * ny) : 0.0f;
                    gx -= nx * ov;
                    gy -= ny * ov;
                    ga += (dr_da - dm_da) * ov;
                }
            }

            gx = fminf(10.0f, fmaxf(-10.0f, gx));
            gy = fminf(10.0f, fmaxf(-10.0f, gy));
            ga = fminf(10.0f, fmaxf(-10.0f, ga));

            // Keep the same rounded momentum products as the multi-square kernel.
            m1x = __fmaf_rn(one_m_b1, gx, beta1 * m1x);
            m1y = __fmaf_rn(one_m_b1, gy, beta1 * m1y);
            m1a = __fmaf_rn(one_m_b1, ga, beta1 * m1a);

            v2x = __fmaf_rn(one_m_b2 * gx, gx, beta2 * v2x);
            v2y = __fmaf_rn(one_m_b2 * gy, gy, beta2 * v2y);
            v2a = __fmaf_rn(one_m_b2 * ga, ga, beta2 * v2a);

            rx -= step_xy * (m1x / (sqrtf(v2x * inv_bc2) + adam_eps));
            ry -= step_xy * (m1y / (sqrtf(v2y * inv_bc2) + adam_eps));
            ra -= step_ang * (m1a / (sqrtf(v2a * inv_bc2) + adam_eps));
        }
        // Write the next poses to the other bank while peers finish reading.
        sh_x = sh_s1 + ((t - t_start + 1) & 1) * (4 * n);
        sh_y = sh_x + n;
        sh_c = sh_y + n;
        sh_s = sh_c + n;
        if ((t & 63) == 0 || t == total_steps) {
            float min_x = 1e30f, max_x = -1e30f, min_y = 1e30f, max_y = -1e30f;
            if (i < n) {
                float sn, cs;
                sincosf(ra, &sn, &cs);
                sh_c[i] = cs;
                sh_s[i] = sn;
                float h = 0.5f * (fabsf(cs) + fabsf(sn));
                min_x = fminf(min_x, rx - h);
                max_x = fmaxf(max_x, rx + h);
                min_y = fminf(min_y, ry - h);
                max_y = fmaxf(max_y, ry + h);
            }
            float gx_min, gx_max, gy_min, gy_max;
            block_reduce_minmax<MAX_N_SHARED>(min_x, max_x, sh_red, gx_min, gx_max);
            block_reduce_minmax<MAX_N_SHARED>(min_y, max_y, sh_red, gy_min, gy_max);
            float cx = 0.5f * (gx_min + gx_max);
            float cy = 0.5f * (gy_min + gy_max);
            if (i < n) {
                rx -= cx;
                ry -= cy;
                sh_x[i] = rx;
                sh_y[i] = ry;
            }
        } else {
            if (i < n) {
                sh_x[i] = rx;
                sh_y[i] = ry;
                sincosf(ra, &sh_s[i], &sh_c[i]);
            }
        }
        __syncthreads();
    }

    if (i < n) {
        p_base[3 * i + 0] = rx;
        p_base[3 * i + 1] = ry;
        p_base[3 * i + 2] = ra;
        if (t_end == total_steps) return;
        m1_base[3 * i + 0] = m1x;
        m1_base[3 * i + 1] = m1y;
        m1_base[3 * i + 2] = m1a;
        v2_base[3 * i + 0] = v2x;
        v2_base[3 * i + 1] = v2y;
        v2_base[3 * i + 2] = v2a;
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: Final Stage-1 Score Evaluation (energy, max_viol, bounding_extent)
// ---------------------------------------------------------------------------
__global__ void k_stage1_final_metrics_f32(
    const float* __restrict__ d_p,
    const int16_t* __restrict__ d_nbr,
    const float* __restrict__ d_L_tgt,
    int B,
    int n,
    int K,
    float* __restrict__ d_energy,
    float* __restrict__ d_max_viol,
    float* __restrict__ d_ext
) {
    extern __shared__ float sh_s1[];
    float* sh_x = sh_s1;
    float* sh_y = sh_x + n;
    float* sh_c = sh_y + n;
    float* sh_s = sh_c + n;
    __shared__ float sh_red[2][16];

    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;

    const float* p_base = d_p + static_cast<size_t>(b) * n * 3;
    const int16_t* nbr_base = d_nbr + static_cast<size_t>(b) * K * n;
    const float half_L = 0.5f * d_L_tgt[b];

    float min_x = 1e30f, max_x = -1e30f, min_y = 1e30f, max_y = -1e30f;
    for (int i = tid; i < n; i += BLOCK_THREADS) {
        float x = p_base[3 * i + 0];
        float y = p_base[3 * i + 1];
        float a = p_base[3 * i + 2];
        float sn, cs;
        sincosf(a, &sn, &cs);
        sh_x[i] = x;
        sh_y[i] = y;
        sh_c[i] = cs;
        sh_s[i] = sn;
        float h = 0.5f * (fabsf(cs) + fabsf(sn));
        min_x = fminf(min_x, x - h);
        max_x = fmaxf(max_x, x + h);
        min_y = fminf(min_y, y - h);
        max_y = fmaxf(max_y, y + h);
    }
    __syncthreads();

    float e_sum = 0.0f;
    float mv_max = 0.0f;
    for (int i = tid; i < n; i += BLOCK_THREADS) {
        float xi = sh_x[i], yi = sh_y[i], ci = sh_c[i], si = sh_s[i];
        float h = 0.5f * (sqrtf(ci * ci + 1e-16f) + sqrtf(si * si + 1e-16f));
        float wx = fmaxf(fabsf(xi) + h - half_L, 0.0f);
        float wy = fmaxf(fabsf(yi) + h - half_L, 0.0f);
        e_sum += 0.5f * (wx * wx + wy * wy);
        mv_max = fmaxf(mv_max, fmaxf(wx, wy));

        for (int k = 0; k < K; ++k) {
            int j = nbr_base[static_cast<size_t>(k) * n + i];
            if (j < 0) break;
            float dx = xi - sh_x[j], dy = yi - sh_y[j];
            if (dx * dx + dy * dy > 2.001f) continue;
            float cj = sh_c[j], sj = sh_s[j];
            float u = fabsf(dx * ci + dy * si);
            float v = fabsf(-dx * si + dy * ci);
            float w = fabsf(dx * cj + dy * sj);
            float zz = fabsf(-dx * sj + dy * cj);
            float m = fmaxf(fmaxf(u, v), fmaxf(w, zz));
            if (m >= 1.207107f) continue;
            float co = ci * cj + si * sj;
            float so = si * cj - ci * sj;
            float r = 0.5f * (1.0f + sqrtf(co * co + 1e-10f) + sqrtf(so * so + 1e-10f));
            float ov = fmaxf(r - m, 0.0f);
            e_sum += 0.25f * ov * ov;
            mv_max = fmaxf(mv_max, ov);
        }
    }

    float gx_min, gx_max, gy_min, gy_max;
    block_reduce_minmax(min_x, max_x, sh_red, gx_min, gx_max);
    block_reduce_minmax(min_y, max_y, sh_red, gy_min, gy_max);

    float dummy_min, tot_mv;
    block_reduce_minmax(0.0f, mv_max, sh_red, dummy_min, tot_mv);

    float tot_e, dummy_sum;
    block_reduce_sum2(e_sum, 0.0f, sh_red, tot_e, dummy_sum);

    if (tid == 0) {
        d_energy[b] = tot_e;
        d_max_viol[b] = tot_mv;
        d_ext[b] = fmaxf(gx_max - gx_min, gy_max - gy_min);
    }
}

__global__ void k_gather_f32_to_f64(
    const float* __restrict__ d_p_all,
    const int* __restrict__ d_pick,
    int Kp,
    int elems_per_layout,
    double* __restrict__ d_sel_out
) {
    const int r = blockIdx.x;
    if (r >= Kp) return;
    const float* src = d_p_all + static_cast<size_t>(d_pick[r]) * elems_per_layout;
    double* dst = d_sel_out + static_cast<size_t>(r) * elems_per_layout;
    for (int j = threadIdx.x; j < elems_per_layout; j += BLOCK_THREADS) {
        dst[j] = static_cast<double>(src[j]);
    }
}

// ---------------------------------------------------------------------------
// Kernel 6: Exact All-Pairs Float64 SAT Verification & Safety Inflation
// ---------------------------------------------------------------------------
__global__ void k_exact_all_pairs_inflate_f64(
    const double* __restrict__ d_p_in,  // [B, n, 3]
    int B,
    int n,
    double safety,
    bool keep_tight_for_stage2,         // true in Stage 1 (`gap >= -0.045` keeps centered uninflated coords)
    double* __restrict__ d_p_out,       // [B, n, 3]
    double* __restrict__ d_L_inf,       // [B]
    double* __restrict__ d_min_gap      // [B]
) {
    extern __shared__ double sh_f64[];
    double* sh_x = sh_f64;
    double* sh_y = sh_x + n;
    double* sh_c = sh_y + n;
    double* sh_s = sh_c + n;
    __shared__ double sh_red[2][16];

    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;

    const double* p_in = d_p_in + static_cast<size_t>(b) * n * 3;
    double min_x = 1e300, max_x = -1e300, min_y = 1e300, max_y = -1e300;

    for (int i = tid; i < n; i += BLOCK_THREADS) {
        double x = p_in[3 * i + 0];
        double y = p_in[3 * i + 1];
        double a = p_in[3 * i + 2];
        double sn, cs;
        sincos(a, &sn, &cs);
        sh_x[i] = x;
        sh_y[i] = y;
        sh_c[i] = cs;
        sh_s[i] = sn;
        double h = 0.5 * (fabs(cs) + fabs(sn));
        min_x = fmin(min_x, x - h);
        max_x = fmax(max_x, x + h);
        min_y = fmin(min_y, y - h);
        max_y = fmax(max_y, y + h);
    }

    double gx_min, gx_max, gy_min, gy_max;
    block_reduce_minmax(min_x, max_x, sh_red, gx_min, gx_max);
    block_reduce_minmax(min_y, max_y, sh_red, gy_min, gy_max);
    double cx = 0.5 * (gx_min + gx_max);
    double cy = 0.5 * (gy_min + gy_max);

    for (int i = tid; i < n; i += BLOCK_THREADS) {
        sh_x[i] -= cx;
        sh_y[i] -= cy;
    }
    __syncthreads();

    constexpr double cutoff = 1.4142135623730951 + 1e-5;
    constexpr double cutoff_sq = cutoff * cutoff;
    double local_min_gap = 1e300;

    for (int i = 0; i < n; ++i) {
        double xi = sh_x[i], yi = sh_y[i], ci = sh_c[i], si = sh_s[i];
        for (int j = i + 1 + tid; j < n; j += BLOCK_THREADS) {
            double dx = xi - sh_x[j];
            double dy = yi - sh_y[j];
            if (dx * dx + dy * dy < cutoff_sq) {
                double cj = sh_c[j], sj = sh_s[j];
                double co = ci * cj + si * sj;
                double so = si * cj - ci * sj;
                double r = 0.5 * (1.0 + fabs(co) + fabs(so));
                double u = fabs(dx * ci + dy * si);
                double v = fabs(-dx * si + dy * ci);
                double w = fabs(dx * cj + dy * sj);
                double zz = fabs(-dx * sj + dy * cj);
                double m = fmax(fmax(u, v), fmax(w, zz));
                double gap = m - r;
                if (gap < local_min_gap) local_min_gap = gap;
            }
        }
    }

    double min_gap, dummy_max;
    block_reduce_minmax(local_min_gap, 0.0, sh_red, min_gap, dummy_max);
    if (min_gap > 1e200) min_gap = 0.0;

    double denom = fmax(1e-6, 1.0 + min_gap);
    double scale = (min_gap < safety) ? ((1.0 + safety) / denom) : 1.0;

    double inf_min_x = 1e300, inf_max_x = -1e300, inf_min_y = 1e300, inf_max_y = -1e300;
    double out_scale = (keep_tight_for_stage2 && min_gap >= -0.045) ? 1.0 : scale;
    double* p_out = d_p_out + static_cast<size_t>(b) * n * 3;

    for (int i = tid; i < n; i += BLOCK_THREADS) {
        double xi = sh_x[i], yi = sh_y[i];
        double h = 0.5 * (fabs(sh_c[i]) + fabs(sh_s[i]));
        double sxi = xi * scale, syi = yi * scale;
        inf_min_x = fmin(inf_min_x, sxi - h);
        inf_max_x = fmax(inf_max_x, sxi + h);
        inf_min_y = fmin(inf_min_y, syi - h);
        inf_max_y = fmax(inf_max_y, syi + h);

        p_out[3 * i + 0] = xi * out_scale;
        p_out[3 * i + 1] = yi * out_scale;
        p_out[3 * i + 2] = p_in[3 * i + 2];
    }

    double ix0, ix1, iy0, iy1;
    block_reduce_minmax(inf_min_x, inf_max_x, sh_red, ix0, ix1);
    block_reduce_minmax(inf_min_y, inf_max_y, sh_red, iy0, iy1);

    if (tid == 0) {
        double L_inf = fmax(ix1 - ix0, iy1 - iy0);
        d_L_inf[b] = (min_gap > -0.5) ? L_inf : 1e300;
        d_min_gap[b] = min_gap;
    }
}

// ---------------------------------------------------------------------------
// Stage 2 Float64 Kernels: PHR-ALM Eval, Multiplier Update, Carryover & L-BFGS
// ---------------------------------------------------------------------------
__global__ void k_init_stage2_z_f64(
    const double* __restrict__ d_p_in,  // [B, n, 3]
    int B,
    int n,
    double L_ref,
    double rho_init,
    double* __restrict__ d_z,           // [B, 3*n + 1]
    double* __restrict__ d_rho          // [B]
) {
    __shared__ double sh_red[2][16];
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int D = 3 * n + 1;

    const double* p_in = d_p_in + static_cast<size_t>(b) * n * 3;
    double min_x = 1e300, max_x = -1e300, min_y = 1e300, max_y = -1e300;

    for (int i = tid; i < n; i += BLOCK_THREADS) {
        double x = p_in[3 * i + 0], y = p_in[3 * i + 1], a = p_in[3 * i + 2];
        double sn, cs;
        sincos(a, &sn, &cs);
        double h = 0.5 * (fabs(cs) + fabs(sn));
        min_x = fmin(min_x, x - h);
        max_x = fmax(max_x, x + h);
        min_y = fmin(min_y, y - h);
        max_y = fmax(max_y, y + h);
    }

    double gx0, gx1, gy0, gy1;
    block_reduce_minmax(min_x, max_x, sh_red, gx0, gx1);
    block_reduce_minmax(min_y, max_y, sh_red, gy0, gy1);
    double cx = 0.5 * (gx0 + gx1);
    double cy = 0.5 * (gy0 + gy1);
    double ext0 = fmax(gx1 - gx0, gy1 - gy0);

    double* z_out = d_z + static_cast<size_t>(b) * D;
    for (int i = tid; i < n; i += BLOCK_THREADS) {
        z_out[3 * i + 0] = p_in[3 * i + 0] - cx;
        z_out[3 * i + 1] = p_in[3 * i + 1] - cy;
        z_out[3 * i + 2] = p_in[3 * i + 2];
    }
    if (tid == 0) {
        z_out[3 * n] = fmin(ext0, L_ref);
        d_rho[b] = rho_init;
    }
}

__global__ void k_carry_pair_multipliers_f64(
    const int16_t* __restrict__ old_nbr,
    const double* __restrict__ old_lam,
    const int16_t* __restrict__ new_nbr,
    int B,
    int n,
    int K,
    double* __restrict__ new_lam
) {
    const int b = blockIdx.x;
    if (b >= B || K <= 0) return;
    const int tid = threadIdx.x;

    const int16_t* on_base = old_nbr + static_cast<size_t>(b) * K * n;
    const double* ol_base = old_lam + static_cast<size_t>(b) * K * n;
    const int16_t* nn_base = new_nbr + static_cast<size_t>(b) * K * n;
    double* nl_base = new_lam + static_cast<size_t>(b) * K * n;

    int16_t r_old_j[MAX_K_NBR];
    double r_old_l[MAX_K_NBR];

    for (int i = tid; i < n; i += BLOCK_THREADS) {
        int old_cnt = 0;
        for (int m = 0; m < K; ++m) {
            int16_t oj = on_base[static_cast<size_t>(m) * n + i];
            if (oj < 0) break;
            r_old_j[old_cnt] = oj;
            r_old_l[old_cnt] = ol_base[static_cast<size_t>(m) * n + i];
            ++old_cnt;
        }
        bool ended = false;
        for (int k = 0; k < K; ++k) {
            double carried = 0.0;
            if (!ended) {
                int16_t target_j = nn_base[static_cast<size_t>(k) * n + i];
                if (target_j < 0) {
                    ended = true;
                } else {
                    for (int m = 0; m < old_cnt; ++m) {
                        if (r_old_j[m] == target_j) {
                            carried = r_old_l[m];
                            break;
                        }
                    }
                }
            }
            nl_base[static_cast<size_t>(k) * n + i] = carried;
        }
    }
}

// Mode 0: Evaluate (f, g) only (used inside Adam & L-BFGS inner steps)
// Mode 1: Initialize best_v_L, best_v_p, and flag d_need_adam if any max_ov0 > 0.025
// Mode 2: Outer-step PHR multiplier update + monotonic Verlet-inflated tracking + center z
__global__ void k_stage2_phr_alm_eval_f64(
    double* __restrict__ d_z,              // [B, 3*n + 1]
    const int16_t* __restrict__ d_nbr,     // [B, K, n]
    double* __restrict__ d_lam_wx,         // [B, n]
    double* __restrict__ d_lam_wy,         // [B, n]
    double* __restrict__ d_lam_pair,       // [B, K, n]
    const double* __restrict__ d_rho,      // [B]
    int B,
    int n,
    int K,
    int mode,
    double* __restrict__ d_f,              // [B] (mode 0)
    double* __restrict__ d_g,              // [B, 3*n + 1] (mode 0)
    double* __restrict__ d_best_v_L,       // [B] (mode 1, 2)
    double* __restrict__ d_best_v_p,       // [B, n, 3] (mode 1, 2)
    int* __restrict__ d_need_adam,         // [1] (mode 1)
    uint8_t* __restrict__ d_layout_adam,   // [B] (mode 1)
    const double* __restrict__ d_f0_skip = nullptr,
    const double* __restrict__ d_dg_skip = nullptr,
    const double* __restrict__ d_f1_skip = nullptr
) {
    extern __shared__ double sh_alm[];
    double* sh_x = sh_alm;
    double* sh_y = sh_x + n;
    double* sh_c = sh_y + n;
    double* sh_s = sh_c + n;
    __shared__ double sh_red[2][16];

    const int b = blockIdx.x;
    if (b >= B) return;
    if (d_f1_skip != nullptr) {
        double f1_prev = d_f1_skip[b];
        if (isfinite(f1_prev) && (f1_prev <= d_f0_skip[b] + 1e-4 * d_dg_skip[b])) {
            return;
        }
    }
    const int tid = threadIdx.x;
    const int D = 3 * n + 1;

    double* z_base = d_z + static_cast<size_t>(b) * D;
    const int16_t* nbr_base = d_nbr + static_cast<size_t>(b) * K * n;
    double* lwx = d_lam_wx + static_cast<size_t>(b) * n;
    double* lwy = d_lam_wy + static_cast<size_t>(b) * n;
    double* lpr = d_lam_pair + static_cast<size_t>(b) * K * n;

    const double Lv = z_base[3 * n];
    const double half_L = 0.5 * Lv;
    const double rho = d_rho[b];
    const double inv_rho = 1.0 / rho;
    constexpr double eps2 = 1e-18;

    double min_x = 1e300, max_x = -1e300, min_y = 1e300, max_y = -1e300;
    for (int i = tid; i < n; i += BLOCK_THREADS) {
        double x = z_base[3 * i + 0];
        double y = z_base[3 * i + 1];
        double a = z_base[3 * i + 2];
        double sn, cs;
        sincos(a, &sn, &cs);
        sh_x[i] = x;
        sh_y[i] = y;
        sh_c[i] = cs;
        sh_s[i] = sn;
        if (mode != 0) {
            double h = 0.5 * (fabs(cs) + fabs(sn));
            min_x = fmin(min_x, x - h);
            max_x = fmax(max_x, x + h);
            min_y = fmin(min_y, y - h);
            max_y = fmax(max_y, y + h);
        }
    }
    __syncthreads();

    if (mode == 0) {
        double* g_base = d_g + static_cast<size_t>(b) * D;
        double e_sum = 0.0;
        double gL_part = 0.0;

        for (int i = tid; i < n; i += BLOCK_THREADS) {
            double xi = sh_x[i], yi = sh_y[i], ci = sh_c[i], si = sh_s[i];
            double sc = sqrt(ci * ci + eps2);
            double ss = sqrt(si * si + eps2);
            double h = 0.5 * (sc + ss);
            double dh_da = 0.5 * ci * si * ((sc - ss) / (sc * ss));

            double vx = fabs(xi) + h - half_L;
            double vy = fabs(yi) + h - half_L;
            double lw_x = lwx[i], lw_y = lwy[i];
            double sx = fmax(lw_x + rho * vx, 0.0);
            double sy = fmax(lw_y + rho * vy, 0.0);

            e_sum += 0.5 * inv_rho * (sx * sx - lw_x * lw_x + sy * sy - lw_y * lw_y);
            double gx = ((xi > 0.0) ? 1.0 : ((xi < 0.0) ? -1.0 : 0.0)) * sx;
            double gy = ((yi > 0.0) ? 1.0 : ((yi < 0.0) ? -1.0 : 0.0)) * sy;
            double ga = (sx + sy) * dh_da;
            gL_part -= 0.5 * (sx + sy);

            for (int k = 0; k < K; ++k) {
                size_t idx = static_cast<size_t>(k) * n + i;
                int j = nbr_base[idx];
                if (j < 0) break;
                double dx = xi - sh_x[j];
                double dy = yi - sh_y[j];
                double lp = lpr[idx];
                if (lp == 0.0 && dx * dx + dy * dy > 2.001) continue;

                double cj = sh_c[j], sj = sh_s[j];
                double u = dx * ci + dy * si;
                double v = -dx * si + dy * ci;
                double w = dx * cj + dy * sj;
                double zz = -dx * sj + dy * cj;
                double au = fabs(u), av = fabs(v), aw = fabs(w), az = fabs(zz);
                double m = fmax(fmax(au, av), fmax(aw, az));
                if (lp == 0.0 && m >= 1.2071067812) continue;

                double co = ci * cj + si * sj;
                double so = si * cj - ci * sj;
                double sco = sqrt(co * co + eps2);
                double sso = sqrt(so * so + eps2);
                double r = 0.5 * (1.0 + sco + sso);
                double ov_signed = r - m;

                double sp = fmax(lp + rho * ov_signed, 0.0);
                e_sum += 0.25 * inv_rho * (sp * sp - lp * lp);
                if (sp > 0.0) {
                    bool is_u = (au >= m);
                    bool is_v = (!is_u) && (av >= m);
                    bool is_w = (!is_u) && (!is_v) && (aw >= m);
                    double nx, ny;
                    if (is_u) {
                        double sg = (u >= 0.0) ? 1.0 : -1.0;
                        nx = ci * sg; ny = si * sg;
                    } else if (is_v) {
                        double sg = (v >= 0.0) ? 1.0 : -1.0;
                        nx = -si * sg; ny = ci * sg;
                    } else if (is_w) {
                        double sg = (w >= 0.0) ? 1.0 : -1.0;
                        nx = cj * sg; ny = sj * sg;
                    } else {
                        double sg = (zz >= 0.0) ? 1.0 : -1.0;
                        nx = -sj * sg; ny = cj * sg;
                    }
                    double dr_da = 0.5 * co * so * ((sco - sso) / (sco * sso));
                    double dm_da = (is_u || is_v) ? (dy * nx - dx * ny) : 0.0;
                    gx -= nx * sp;
                    gy -= ny * sp;
                    ga += (dr_da - dm_da) * sp;
                }
            }

            g_base[3 * i + 0] = gx;
            g_base[3 * i + 1] = gy;
            g_base[3 * i + 2] = ga;
        }

        double tot_e, tot_gL;
        block_reduce_sum2(e_sum, gL_part, sh_red, tot_e, tot_gL);
        if (tid == 0) {
            if (d_f != nullptr) d_f[b] = Lv + tot_e;
            g_base[3 * n] = 1.0 + tot_gL;
        }
        return;
    }

    // Mode 1 (initial Verlet quality) or Mode 2 (outer multiplier update + Verlet tracking + center)
    double local_max_ov = 0.0;
    for (int i = tid; i < n; i += BLOCK_THREADS) {
        double xi = sh_x[i], yi = sh_y[i], ci = sh_c[i], si = sh_s[i];
        if (mode == 2) {
            double h = 0.5 * (sqrt(ci * ci + eps2) + sqrt(si * si + eps2));
            double vx = fabs(xi) + h - half_L;
            double vy = fabs(yi) + h - half_L;
            lwx[i] = fmin(1e6, fmax(0.0, lwx[i] + rho * vx));
            lwy[i] = fmin(1e6, fmax(0.0, lwy[i] + rho * vy));
        }

        for (int k = 0; k < K; ++k) {
            size_t idx = static_cast<size_t>(k) * n + i;
            int j = nbr_base[idx];
            if (j < 0) break;
            double dx = xi - sh_x[j], dy = yi - sh_y[j];
            double lp = (mode == 2) ? lpr[idx] : 0.0;
            if (lp == 0.0 && dx * dx + dy * dy > 2.001) continue;
            double cj = sh_c[j], sj = sh_s[j];
            double u = fabs(dx * ci + dy * si);
            double v = fabs(-dx * si + dy * ci);
            double w = fabs(dx * cj + dy * sj);
            double zz = fabs(-dx * sj + dy * cj);
            double m = fmax(fmax(u, v), fmax(w, zz));
            if (lp == 0.0 && m >= 1.2071067812) continue;
            double co = ci * cj + si * sj;
            double so = si * cj - ci * sj;
            double r = 0.5 * (1.0 + sqrt(co * co + eps2) + sqrt(so * so + eps2));
            double ov_signed = r - m;
            if (ov_signed > local_max_ov) local_max_ov = ov_signed;
            if (mode == 2) {
                lpr[idx] = fmin(1e6, fmax(0.0, lp + rho * ov_signed));
            }
        }
    }

    double gx0, gx1, gy0, gy1, dummy_min, max_ov;
    block_reduce_minmax(min_x, max_x, sh_red, gx0, gx1);
    block_reduce_minmax(min_y, max_y, sh_red, gy0, gy1);
    block_reduce_minmax(0.0, local_max_ov, sh_red, dummy_min, max_ov);

    double ext_cur = fmax(gx1 - gx0, gy1 - gy0);
    double est_L = (max_ov < 0.4)
        ? (ext_cur * (1.0 + 1e-12) / fmax(0.2, 1.0 - max_ov))
        : 1e300;

    double* bv_p = d_best_v_p + static_cast<size_t>(b) * n * 3;
    if (mode == 1) {
        if (tid == 0) {
            d_best_v_L[b] = est_L;
            bool need_a = (max_ov > 0.025);
            if (d_layout_adam != nullptr) d_layout_adam[b] = need_a ? 1 : 0;
            if (need_a && d_need_adam != nullptr) {
                *d_need_adam = 1;
            }
        }
        for (int i = tid; i < n; i += BLOCK_THREADS) {
            bv_p[3 * i + 0] = z_base[3 * i + 0];
            bv_p[3 * i + 1] = z_base[3 * i + 1];
            bv_p[3 * i + 2] = z_base[3 * i + 2];
        }
    } else {
        bool better = (est_L < d_best_v_L[b]);
        __syncthreads();
        if (better) {
            if (tid == 0) d_best_v_L[b] = est_L;
            for (int i = tid; i < n; i += BLOCK_THREADS) {
                bv_p[3 * i + 0] = z_base[3 * i + 0];
                bv_p[3 * i + 1] = z_base[3 * i + 1];
                bv_p[3 * i + 2] = z_base[3 * i + 2];
            }
        }
        double cx = 0.5 * (gx0 + gx1);
        double cy = 0.5 * (gy0 + gy1);
        for (int i = tid; i < n; i += BLOCK_THREADS) {
            z_base[3 * i + 0] -= cx;
            z_base[3 * i + 1] -= cy;
        }
    }
}

// Multi-SM Split Mode-0 Evaluation for small B (e.g. squeeze_refine B=16 across 56 SMs)
__global__ void k_stage2_phr_alm_eval_m0_split_f64(
    const double* __restrict__ d_z,        // [B, 3*n + 1]
    const int16_t* __restrict__ d_nbr,     // [B, K, n]
    const double* __restrict__ d_lam_wx,   // [B, n]
    const double* __restrict__ d_lam_wy,   // [B, n]
    const double* __restrict__ d_lam_pair, // [B, K, n]
    const double* __restrict__ d_rho,      // [B]
    int B,
    int n,
    int K,
    int G,
    double* __restrict__ d_g,              // [B, 3*n + 1]
    double* __restrict__ d_part_e,         // [B * G]
    double* __restrict__ d_part_gL,        // [B * G]
    const double* __restrict__ d_f0_skip = nullptr,
    const double* __restrict__ d_dg_skip = nullptr,
    const double* __restrict__ d_f1_skip = nullptr
) {
    extern __shared__ double sh_alm[];
    double* sh_x = sh_alm;
    double* sh_y = sh_x + n;
    double* sh_c = sh_y + n;
    double* sh_s = sh_c + n;
    __shared__ double sh_red[2][16];

    const int b = blockIdx.x;
    const int sub = blockIdx.y;
    if (b >= B || sub >= G) return;
    if (d_f1_skip != nullptr) {
        double f1_prev = d_f1_skip[b];
        if (isfinite(f1_prev) && (f1_prev <= d_f0_skip[b] + 1e-4 * d_dg_skip[b])) {
            return;
        }
    }
    const int tid = threadIdx.x;
    const int D = 3 * n + 1;

    const double* z_base = d_z + static_cast<size_t>(b) * D;
    const int16_t* nbr_base = d_nbr + static_cast<size_t>(b) * K * n;
    const double* lwx = d_lam_wx + static_cast<size_t>(b) * n;
    const double* lwy = d_lam_wy + static_cast<size_t>(b) * n;
    const double* lpr = d_lam_pair + static_cast<size_t>(b) * K * n;

    const double Lv = z_base[3 * n];
    const double half_L = 0.5 * Lv;
    const double rho = d_rho[b];
    const double inv_rho = 1.0 / rho;
    constexpr double eps2 = 1e-18;

    for (int i = tid; i < n; i += BLOCK_THREADS) {
        double x = z_base[3 * i + 0];
        double y = z_base[3 * i + 1];
        double a = z_base[3 * i + 2];
        double sn, cs;
        sincos(a, &sn, &cs);
        sh_x[i] = x;
        sh_y[i] = y;
        sh_c[i] = cs;
        sh_s[i] = sn;
    }
    __syncthreads();

    double* g_base = d_g + static_cast<size_t>(b) * D;
    double e_sum = 0.0;
    double gL_part = 0.0;

    // Warp-aligned balanced chunk [i_begin, i_end) for sub-block `sub`
    const int chunk = (((n + G - 1) / G) + 31) & ~31;
    const int i_begin = sub * chunk;
    const int i_end = (i_begin + chunk < n) ? (i_begin + chunk) : n;

    for (int i = i_begin + tid; i < i_end; i += BLOCK_THREADS) {
        double xi = sh_x[i], yi = sh_y[i], ci = sh_c[i], si = sh_s[i];
        double sc = sqrt(ci * ci + eps2);
        double ss = sqrt(si * si + eps2);
        double h = 0.5 * (sc + ss);
        double dh_da = 0.5 * ci * si * ((sc - ss) / (sc * ss));

        double vx = fabs(xi) + h - half_L;
        double vy = fabs(yi) + h - half_L;
        double lw_x = lwx[i], lw_y = lwy[i];
        double sx = fmax(lw_x + rho * vx, 0.0);
        double sy = fmax(lw_y + rho * vy, 0.0);

        e_sum += 0.5 * inv_rho * (sx * sx - lw_x * lw_x + sy * sy - lw_y * lw_y);
        double gx = ((xi > 0.0) ? 1.0 : ((xi < 0.0) ? -1.0 : 0.0)) * sx;
        double gy = ((yi > 0.0) ? 1.0 : ((yi < 0.0) ? -1.0 : 0.0)) * sy;
        double ga = (sx + sy) * dh_da;
        gL_part -= 0.5 * (sx + sy);

        for (int k = 0; k < K; ++k) {
            size_t idx = static_cast<size_t>(k) * n + i;
            int j = nbr_base[idx];
            if (j < 0) break;
            double dx = xi - sh_x[j];
            double dy = yi - sh_y[j];
            double lp = lpr[idx];
            if (lp == 0.0 && dx * dx + dy * dy > 2.001) continue;

            double cj = sh_c[j], sj = sh_s[j];
            double u = dx * ci + dy * si;
            double v = -dx * si + dy * ci;
            double w = dx * cj + dy * sj;
            double zz = -dx * sj + dy * cj;
            double au = fabs(u), av = fabs(v), aw = fabs(w), az = fabs(zz);
            double m = fmax(fmax(au, av), fmax(aw, az));
            if (lp == 0.0 && m >= 1.2071067812) continue;

            double co = ci * cj + si * sj;
            double so = si * cj - ci * sj;
            double sco = sqrt(co * co + eps2);
            double sso = sqrt(so * so + eps2);
            double r = 0.5 * (1.0 + sco + sso);
            double ov_signed = r - m;

            double sp = fmax(lp + rho * ov_signed, 0.0);
            e_sum += 0.25 * inv_rho * (sp * sp - lp * lp);
            if (sp > 0.0) {
                bool is_u = (au >= m);
                bool is_v = (!is_u) && (av >= m);
                bool is_w = (!is_u) && (!is_v) && (aw >= m);
                double nx, ny;
                if (is_u) {
                    double sg = (u >= 0.0) ? 1.0 : -1.0;
                    nx = ci * sg; ny = si * sg;
                } else if (is_v) {
                    double sg = (v >= 0.0) ? 1.0 : -1.0;
                    nx = -si * sg; ny = ci * sg;
                } else if (is_w) {
                    double sg = (w >= 0.0) ? 1.0 : -1.0;
                    nx = cj * sg; ny = sj * sg;
                } else {
                    double sg = (zz >= 0.0) ? 1.0 : -1.0;
                    nx = -sj * sg; ny = cj * sg;
                }
                double dr_da = 0.5 * co * so * ((sco - sso) / (sco * sso));
                double dm_da = (is_u || is_v) ? (dy * nx - dx * ny) : 0.0;
                gx -= nx * sp;
                gy -= ny * sp;
                ga += (dr_da - dm_da) * sp;
            }
        }

        g_base[3 * i + 0] = gx;
        g_base[3 * i + 1] = gy;
        g_base[3 * i + 2] = ga;
    }

    double tot_e, tot_gL;
    block_reduce_sum2(e_sum, gL_part, sh_red, tot_e, tot_gL);
    if (tid == 0) {
        d_part_e[b * G + sub] = tot_e;
        d_part_gL[b * G + sub] = tot_gL;
    }
}

__global__ void k_stage2_reduce_partials_f64(
    const double* __restrict__ d_z,
    const double* __restrict__ d_part_e,
    const double* __restrict__ d_part_gL,
    int B,
    int D,
    int G,
    double* __restrict__ d_f,
    double* __restrict__ d_g,
    const double* __restrict__ d_f0_skip = nullptr,
    const double* __restrict__ d_dg_skip = nullptr,
    const double* __restrict__ d_f1_skip = nullptr
) {
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < B; b += gridDim.x * blockDim.x) {
        if (d_f1_skip != nullptr) {
            double f1_prev = d_f1_skip[b];
            if (isfinite(f1_prev) && (f1_prev <= d_f0_skip[b] + 1e-4 * d_dg_skip[b])) {
                continue;
            }
        }
        double tot_e = 0.0;
        double tot_gL = 0.0;
        const int base = b * G;
        for (int s = 0; s < G; ++s) {
            tot_e += d_part_e[base + s];
            tot_gL += d_part_gL[base + s];
        }
        const size_t off = static_cast<size_t>(b) * D;
        const int idx_L = D - 1;
        if (d_f != nullptr) {
            d_f[b] = d_z[off + idx_L] + tot_e;
        }
        d_g[off + idx_L] = 1.0 + tot_gL;
    }
}

__global__ void k_scale_rho_f64(double* d_rho, int B, double mult) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < B) d_rho[i] = fmin(5e6, d_rho[i] * mult);
}

__global__ void k_stage2_adam_step_f64(
    double* __restrict__ d_z,
    const double* __restrict__ d_g,
    double* __restrict__ d_m1,
    double* __restrict__ d_v2,
    const uint8_t* __restrict__ d_layout_adam,
    int B,
    int n,
    int t,
    int total_steps
) {
    const int b = blockIdx.x;
    if (b >= B || (d_layout_adam != nullptr && d_layout_adam[b] == 0)) return;
    const int tid = threadIdx.x;
    const int D = 3 * n + 1;

    constexpr double beta1 = 0.85, beta2 = 0.98, eps = 1e-12;
    const double bc1 = 1.0 - pow(beta1, static_cast<double>(t));
    const double bc2 = 1.0 - pow(beta2, static_cast<double>(t));
    const double denom_steps = static_cast<double>((total_steps > 1) ? (total_steps - 1) : 1);
    const double cos_m = 0.15 + 0.425 * (1.0 + cos(3.14159265358979323846 * static_cast<double>(t - 1) / denom_steps));
    const double scale_base = cos_m / bc1;

    double* z = d_z + static_cast<size_t>(b) * D;
    const double* g = d_g + static_cast<size_t>(b) * D;
    double* m1 = d_m1 + static_cast<size_t>(b) * D;
    double* v2 = d_v2 + static_cast<size_t>(b) * D;

    for (int j = tid; j < D; j += BLOCK_THREADS) {
        double gj = fmin(200.0, fmax(-200.0, g[j]));
        double m = beta1 * m1[j] + (1.0 - beta1) * gj;
        double v = beta2 * v2[j] + (1.0 - beta2) * gj * gj;
        m1[j] = m;
        v2[j] = v;
        double lr = (j == 3 * n) ? 0.004 : (((j % 3) == 2) ? 0.012 : 0.008);
        z[j] -= scale_base * lr * (m / (sqrt(v / bc2) + eps));
    }
}

// Per-layout Two-Loop L-BFGS direction + Hessian-scaled init + adaptive step scale + z1/z2 trial points!
__global__ void k_lbfgs_direction_f64(
    const double* __restrict__ d_z,         // [B, D]
    const double* __restrict__ d_g,         // [B, D]
    const double* __restrict__ d_S,         // [B, LBFGS_HIST, D]
    const double* __restrict__ d_Y,         // [B, LBFGS_HIST, D]
    const double* __restrict__ d_R,         // [B, LBFGS_HIST]
    const double* __restrict__ d_rho,       // [B]
    const double* __restrict__ d_step_sc,   // [B]
    const int* __restrict__ d_hist_cnt,     // [B]
    const int* __restrict__ d_head,         // [B]
    int B,
    int D,
    double L_lb,
    double* __restrict__ d_dir,             // [B, D]
    double* __restrict__ d_dg,              // [B]
    double* __restrict__ d_z1,              // [B, D]
    double* __restrict__ d_z2               // [B, D]
) {
    __shared__ double sh_red[2][16];
    __shared__ double sh_alpha[LBFGS_HIST];

    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;

    const double* z = d_z + static_cast<size_t>(b) * D;
    const double* g = d_g + static_cast<size_t>(b) * D;
    const double* S = d_S + static_cast<size_t>(b) * LBFGS_HIST * D;
    const double* Y = d_Y + static_cast<size_t>(b) * LBFGS_HIST * D;
    const double* R = d_R + static_cast<size_t>(b) * LBFGS_HIST;

    const double rho_b = d_rho[b];
    const double step_sc = d_step_sc[b];
    const int count = d_hist_cnt[b];
    const int head = d_head[b];

    double q_reg[MAX_D_PER_THREAD];
    double g2_local = 0.0;
    #pragma unroll
    for (int s = 0; s < MAX_D_PER_THREAD; ++s) {
        const int j = tid + s * BLOCK_THREADS;
        if (j < D) {
            double gj = g[j];
            q_reg[s] = gj;
            g2_local += gj * gj;
        }
    }

    double g2_sum, dummy;
    block_reduce_sum2(g2_local, 0.0, sh_red, g2_sum, dummy);
    double gnorm = sqrt(g2_sum);

    const int m_cur = (count < LBFGS_HIST) ? count : LBFGS_HIST;

    // Loop 1: Newest to oldest
    for (int k = 0; k < m_cur; ++k) {
        int slot = (head - 1 - k + LBFGS_HIST * 4) % LBFGS_HIST;
        const double* s_k = S + static_cast<size_t>(slot) * D;
        const double* y_k = Y + static_cast<size_t>(slot) * D;
        double dot_local = 0.0;
        #pragma unroll
        for (int s = 0; s < MAX_D_PER_THREAD; ++s) {
            const int j = tid + s * BLOCK_THREADS;
            if (j < D) dot_local += s_k[j] * q_reg[s];
        }
        double dot_sum, d2;
        block_reduce_sum2(dot_local, 0.0, sh_red, dot_sum, d2);
        double a_k = R[slot] * dot_sum;
        if (tid == 0) sh_alpha[k] = a_k;
        #pragma unroll
        for (int s = 0; s < MAX_D_PER_THREAD; ++s) {
            const int j = tid + s * BLOCK_THREADS;
            if (j < D) q_reg[s] -= a_k * y_k[j];
        }
    }
    __syncthreads();

    // Curvature-aware default gamma: matches ~1/rho PHR-ALM Hessian so iteration 0 accepts Armijo!
    double gamma = fmin(0.02 / fmax(1.0, gnorm), 0.5 / fmax(1.0, rho_b));
    if (m_cur > 0) {
        int last = (head - 1 + LBFGS_HIST * 4) % LBFGS_HIST;
        const double* s_l = S + static_cast<size_t>(last) * D;
        const double* y_l = Y + static_cast<size_t>(last) * D;
        double sy_l = 0.0, yy_l = 0.0;
        for (int j = tid; j < D; j += BLOCK_THREADS) {
            double yv = y_l[j];
            sy_l += s_l[j] * yv;
            yy_l += yv * yv;
        }
        double sy_sum, yy_sum;
        block_reduce_sum2(sy_l, yy_l, sh_red, sy_sum, yy_sum);
        if (yy_sum > 1e-30 && sy_sum > 1e-30) {
            gamma = fmin(10.0, fmax(1e-8, sy_sum / yy_sum));
        }
    }

    #pragma unroll
    for (int s = 0; s < MAX_D_PER_THREAD; ++s) {
        const int j = tid + s * BLOCK_THREADS;
        if (j < D) q_reg[s] *= gamma;
    }

    // Loop 2: Oldest to newest
    for (int k = m_cur - 1; k >= 0; --k) {
        int slot = (head - 1 - k + LBFGS_HIST * 4) % LBFGS_HIST;
        const double* s_k = S + static_cast<size_t>(slot) * D;
        const double* y_k = Y + static_cast<size_t>(slot) * D;
        double dot_local = 0.0;
        #pragma unroll
        for (int s = 0; s < MAX_D_PER_THREAD; ++s) {
            const int j = tid + s * BLOCK_THREADS;
            if (j < D) dot_local += y_k[j] * q_reg[s];
        }
        double dot_sum, d2;
        block_reduce_sum2(dot_local, 0.0, sh_red, dot_sum, d2);
        double b_k = R[slot] * dot_sum;
        double diff = sh_alpha[k] - b_k;
        #pragma unroll
        for (int s = 0; s < MAX_D_PER_THREAD; ++s) {
            const int j = tid + s * BLOCK_THREADS;
            if (j < D) q_reg[s] += diff * s_k[j];
        }
    }

    // direction = -q_reg; fallback to curvature-scaled steepest descent if non-descent
    double dg_local = 0.0;
    #pragma unroll
    for (int s = 0; s < MAX_D_PER_THREAD; ++s) {
        const int j = tid + s * BLOCK_THREADS;
        if (j < D) {
            q_reg[s] = -q_reg[s];
            dg_local += q_reg[s] * g[j];
        }
    }
    double dg_sum, d3;
    block_reduce_sum2(dg_local, 0.0, sh_red, dg_sum, d3);

    if (dg_sum >= -1e-24) {
        double sd_sc = -fmin(0.02 / fmax(1.0, gnorm), 0.5 / fmax(1.0, rho_b));
        dg_local = 0.0;
        #pragma unroll
        for (int s = 0; s < MAX_D_PER_THREAD; ++s) {
            const int j = tid + s * BLOCK_THREADS;
            if (j < D) {
                double sd = g[j] * sd_sc;
                q_reg[s] = sd;
                dg_local += sd * g[j];
            }
        }
        block_reduce_sum2(dg_local, 0.0, sh_red, dg_sum, d3);
    }

    // Cap single-step coordinate displacement (j < D - 1) to 0.15 and apply adaptive step_sc
    double max_c_local = 0.0;
    #pragma unroll
    for (int s = 0; s < MAX_D_PER_THREAD; ++s) {
        const int j = tid + s * BLOCK_THREADS;
        if (j + 1 < D) {
            max_c_local = fmax(max_c_local, fabs(q_reg[s]));
        }
    }
    double dmin, max_comp;
    block_reduce_minmax(0.0, max_c_local, sh_red, dmin, max_comp);
    double cap = ((max_comp > 0.15) ? (0.15 / fmax(1e-12, max_comp)) : 1.0) * step_sc;

    double* dir_out = d_dir + static_cast<size_t>(b) * D;
    double* z1_out = d_z1 + static_cast<size_t>(b) * D;
    double* z2_out = d_z2 + static_cast<size_t>(b) * D;

    #pragma unroll
    for (int s = 0; s < MAX_D_PER_THREAD; ++s) {
        const int j = tid + s * BLOCK_THREADS;
        if (j < D) {
            double dj = q_reg[s] * cap;
            double zj = z[j];
            double z1v = zj + dj;
            double z2v = zj + 0.20 * dj;
            if (j + 1 == D) {
                z1v = fmax(L_lb, z1v);
                z2v = fmax(L_lb, z2v);
            }
            dir_out[j] = dj;
            z1_out[j] = z1v;
            z2_out[j] = z2v;
        }
    }
    if (tid == 0) {
        d_dg[b] = dg_sum * cap;
    }
}

// Adaptive 2-point Armijo selection + clean per-block L-BFGS curvature history & step-scale backoff
__global__ void k_lbfgs_accept_f64(
    double* __restrict__ d_z,
    double* __restrict__ d_f,
    double* __restrict__ d_g,
    const double* __restrict__ d_dg,
    const double* __restrict__ d_z1,
    const double* __restrict__ d_f1,
    const double* __restrict__ d_g1,
    const double* __restrict__ d_z2,
    const double* __restrict__ d_f2,
    const double* __restrict__ d_g2,
    double* __restrict__ d_S,
    double* __restrict__ d_Y,
    double* __restrict__ d_R,
    double* __restrict__ d_step_sc,
    int* __restrict__ d_hist_cnt,
    int* __restrict__ d_head,
    int B,
    int D
) {
    __shared__ double sh_red[2][16];
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;

    double f0 = d_f[b];
    double dg = d_dg[b];
    double f1 = d_f1[b];
    double f2 = d_f2[b];

    bool ok1 = isfinite(f1) && (f1 <= f0 + 1e-4 * dg);
    bool ok2 = (!ok1) && isfinite(f2) && (f2 <= f0 + 2e-5 * dg);
    bool accepted = ok1 || ok2;

    double* z = d_z + static_cast<size_t>(b) * D;
    double* g = d_g + static_cast<size_t>(b) * D;
    const double* zn = ok1 ? (d_z1 + static_cast<size_t>(b) * D)
                           : (ok2 ? (d_z2 + static_cast<size_t>(b) * D) : z);
    const double* gn = ok1 ? (d_g1 + static_cast<size_t>(b) * D)
                           : (ok2 ? (d_g2 + static_cast<size_t>(b) * D) : g);

    double sy_local = 0.0;
    if (accepted) {
        for (int j = tid; j < D; j += BLOCK_THREADS) {
            sy_local += (zn[j] - z[j]) * (gn[j] - g[j]);
        }
    }
    double sy_sum, dummy;
    block_reduce_sum2(sy_local, 0.0, sh_red, sy_sum, dummy);
    bool valid_curv = accepted && (sy_sum > 1e-22);

    const int head = d_head[b];
    double* S_slot = d_S + (static_cast<size_t>(b) * LBFGS_HIST + head) * D;
    double* Y_slot = d_Y + (static_cast<size_t>(b) * LBFGS_HIST + head) * D;

    for (int j = tid; j < D; j += BLOCK_THREADS) {
        if (valid_curv) {
            S_slot[j] = zn[j] - z[j];
            Y_slot[j] = gn[j] - g[j];
        }
        if (accepted) {
            z[j] = zn[j];
            g[j] = gn[j];
        }
    }
    if (tid == 0) {
        if (valid_curv) {
            d_R[static_cast<size_t>(b) * LBFGS_HIST + head] = 1.0 / sy_sum;
            d_head[b] = (head + 1) % LBFGS_HIST;
            d_hist_cnt[b] = d_hist_cnt[b] + 1;
        }
        if (ok1) {
            d_f[b] = f1;
            d_step_sc[b] = fmin(1.0, d_step_sc[b] * 1.5);
        } else if (ok2) {
            d_f[b] = f2;
            d_step_sc[b] = fmax(1e-6, d_step_sc[b] * 0.5);
        } else {
            double ns = fmax(1e-7, d_step_sc[b] * 0.15);
            d_step_sc[b] = ns;
            // Reset stale curvature history if line search stalled so next step takes clean curvature-scaled SD
            if (ns < 1e-2 && d_hist_cnt[b] > 0) {
                d_hist_cnt[b] = 0;
                d_head[b] = 0;
                d_step_sc[b] = 1.0;
            }
        }
    }
}

__global__ void k_fill_double_const(double* d_arr, int B, double val) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < B) d_arr[i] = val;
}

__global__ void k_pick_better_inflated_f64(
    const double* __restrict__ p_a,
    const double* __restrict__ L_a,
    const double* __restrict__ gap_a,
    const double* __restrict__ p_b,
    const double* __restrict__ L_b,
    const double* __restrict__ gap_b,
    int B,
    int n,
    double* __restrict__ p_out,
    double* __restrict__ L_out,
    double* __restrict__ gap_out
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    bool use_b = (L_b[b] < L_a[b]);

    const double* src = (use_b ? p_b : p_a) + static_cast<size_t>(b) * n * 3;
    double* dst = p_out + static_cast<size_t>(b) * n * 3;
    for (int j = tid; j < 3 * n; j += BLOCK_THREADS) {
        dst[j] = src[j];
    }
    if (tid == 0) {
        L_out[b] = use_b ? L_b[b] : L_a[b];
        gap_out[b] = use_b ? gap_b[b] : gap_a[b];
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Public Host API
// ---------------------------------------------------------------------------
bool cuda_is_available_native() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    return (err == cudaSuccess && count > 0);
}

bool cuda_reset_device_native(int device_id) {
    scratch_pool().invalidate();
    int count = 0;
    (void)cudaGetLastError();
    if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
        device_id = std::clamp(device_id, 0, count - 1);
        (void)cudaSetDevice(device_id);
    }
    (void)cudaGetLastError();
    (void)cudaDeviceReset();
    (void)cudaGetLastError();
    if (cudaSetDevice(std::max(0, device_id)) != cudaSuccess) {
        return false;
    }
    return cudaFree(nullptr) == cudaSuccess;
}

CudaGPUProfile detect_cuda_profile_native(int n, int device_id, int batch_override) {
    CudaGPUProfile prof;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return prof;
    }
    device_id = std::clamp(device_id, 0, count - 1);
    FF_CUDA_CHECK(cudaSetDevice(device_id));

    struct CachedDeviceInfo {
        int fp_ratio = 0;
        int clock_khz = 0;
        bool valid = false;
        int dev = -1;
        cudaDeviceProp props{};
        size_t free_b = 0;
        size_t total_b = 0;
        std::chrono::steady_clock::time_point last_mem_query{};
    };
    thread_local CachedDeviceInfo cache;
    auto now_tp = std::chrono::steady_clock::now();
    if (!cache.valid || cache.dev != device_id) {
        FF_CUDA_CHECK(cudaGetDeviceProperties(&cache.props, device_id));
        cache.fp_ratio = 0;
        cache.clock_khz = 0;
        cudaDeviceGetAttribute(&cache.fp_ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, device_id);
        cudaDeviceGetAttribute(&cache.clock_khz, cudaDevAttrClockRate, device_id);
        cache.dev = device_id;
        cache.total_b = cache.props.totalGlobalMem;
        cache.free_b = cache.total_b;
        cudaMemGetInfo(&cache.free_b, &cache.total_b);
        cache.last_mem_query = now_tp;
        cache.valid = true;
    } else if (std::chrono::duration<double>(now_tp - cache.last_mem_query).count() >= 30.0) {
        cudaMemGetInfo(&cache.free_b, &cache.total_b);
        cache.last_mem_query = now_tp;
    }
    const cudaDeviceProp& props = cache.props;
    size_t free_b = cache.free_b;
    size_t total_b = cache.total_b;

    double vram_gb = static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0);
    double free_gb = static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0);
    bool use_bf16 = (props.major >= 8);
    auto [fp64_tf, fp32_tf] = estimate_cuda_tflops(props.name, props.major, props.minor);
    // SM generation alone cannot distinguish workstation and server GPUs.
    // Use the device's scalar throughput ratio, never tensor-core throughput.
    if (cache.fp_ratio > 0 && cache.clock_khz > 0 && props.major >= 7) {
        const int lanes = (props.major == 7 || (props.major == 8 && props.minor == 0)) ? 64 : 128;
        fp32_tf = 2.0 * props.multiProcessorCount * lanes * cache.clock_khz / 1e9;
        fp64_tf = fp32_tf / cache.fp_ratio;
    }

    prof.name = props.name;
    prof.backend = "cuda";
    prof.device_id = device_id;
    prof.vram_gb = std::round(vram_gb * 10.0) / 10.0;
    prof.free_vram_gb = std::round(free_gb * 10.0) / 10.0;
    prof.available = true;
    prof.use_bf16 = use_bf16;
    prof.supports_fp64 = true;
    prof.cc_major = props.major;
    prof.cc_minor = props.minor;
    prof.sm_count = props.multiProcessorCount;
    prof.fp64_tflops = fp64_tf;
    prof.fp32_tflops = fp32_tf;
    return derive_cuda_profile_for_n(std::move(prof), n, batch_override);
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

    FF_CUDA_CHECK(cudaSetDevice(profile.device_id));
    const int B = (target_B > 0) ? target_B : std::max(K_seeds, profile.stage1_batch);
    const int K = std::min(MAX_K_NBR, std::min(profile.k_neighbors, std::max(0, n - 1)));
    const int steps = std::max(1, profile.stage1_steps);
    const int ramp_steps = std::max(1, static_cast<int>(0.45 * steps));

    auto& pool = scratch_pool();
    std::vector<float> h_seeds(static_cast<size_t>(K_seeds) * n * 3);
    for (int k = 0; k < K_seeds; ++k) {
        for (int i = 0; i < n; ++i) {
            h_seeds[(static_cast<size_t>(k) * n + i) * 3 + 0] = static_cast<float>(seed_pack[k][i].x);
            h_seeds[(static_cast<size_t>(k) * n + i) * 3 + 1] = static_cast<float>(seed_pack[k][i].y);
            h_seeds[(static_cast<size_t>(k) * n + i) * 3 + 2] = static_cast<float>(seed_pack[k][i].a);
        }
    }

    std::vector<float> h_deltas;
    if (target_deltas.empty()) h_deltas = {0.00015f, 0.0006f, 0.0020f, 0.0055f, 0.0130f};
    else for (double d : target_deltas) h_deltas.push_back(static_cast<float>(d));

    float* d_seeds = pool.get<float>(0, h_seeds.size());
    float* d_p     = pool.get<float>(1, static_cast<size_t>(B) * n * 3);
    float* d_m1    = pool.get<float>(2, static_cast<size_t>(B) * n * 3);
    float* d_v2    = pool.get<float>(3, static_cast<size_t>(B) * n * 3);
    int16_t* d_nbr = pool.get<int16_t>(4, static_cast<size_t>(B) * std::max(1, K) * n);
    float* d_Ls    = pool.get<float>(5, B);
    float* d_Lt    = pool.get<float>(6, B);
    float* d_del   = pool.get<float>(7, h_deltas.size());
    float* d_eng   = pool.get<float>(8, B);
    float* d_mv    = pool.get<float>(9, B);
    float* d_ext   = pool.get<float>(10, B);

    FF_CUDA_CHECK(cudaMemcpy(d_seeds, h_seeds.data(), h_seeds.size() * sizeof(float), cudaMemcpyHostToDevice));
    FF_CUDA_CHECK(cudaMemcpy(d_del, h_deltas.data(), h_deltas.size() * sizeof(float), cudaMemcpyHostToDevice));

    auto t0 = std::chrono::steady_clock::now();

    k_fanout_seed_pack_f32<<<B, BLOCK_THREADS>>>(d_seeds, K_seeds, B, n, fanout_seed, d_p);

    const float L_lb = static_cast<float>(std::sqrt(static_cast<double>(n)) + 1e-5);
    k_init_stage1_f32<<<B, BLOCK_THREADS>>>(
        d_p, B, n, static_cast<float>(L_ref), L_lb, d_del, static_cast<int>(h_deltas.size()), d_Ls, d_Lt);

    const size_t sh_verlet = static_cast<size_t>(2 * n) * sizeof(float);
    const size_t sh_s1 = static_cast<size_t>(4 * n) * sizeof(float);

    const int threads = 32 * ((n + 31) / 32);
    for (int t_start = 1; t_start <= steps; t_start += STAGE1_CHUNK) {
        int t_end = std::min(steps, t_start + STAGE1_CHUNK - 1);
        if (K > 0) {
            k_build_verlet_neighbors<float><<<B, BLOCK_THREADS, sh_verlet>>>(d_p, 3 * n, B, n, K, 2.55f, d_nbr);
        }
        k_stage1_sat_adam_fused_f32<<<B, threads, 2 * sh_s1>>>(
            d_p, d_m1, d_v2, d_nbr, d_Ls, d_Lt, B, n, K, t_start, t_end, steps, ramp_steps);
    }

    if (K > 0) {
        k_build_verlet_neighbors<float><<<B, BLOCK_THREADS, sh_verlet>>>(d_p, 3 * n, B, n, K, 1.50f, d_nbr);
    }
    k_stage1_final_metrics_f32<<<B, BLOCK_THREADS, sh_s1>>>(d_p, d_nbr, d_Lt, B, n, K, d_eng, d_mv, d_ext);
    FF_CUDA_CHECK(cudaDeviceSynchronize());

    double s1_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::vector<float> h_eng(B), h_mv(B), h_ext(B);
    FF_CUDA_CHECK(cudaMemcpy(h_eng.data(), d_eng, B * sizeof(float), cudaMemcpyDeviceToHost));
    FF_CUDA_CHECK(cudaMemcpy(h_mv.data(), d_mv, B * sizeof(float), cudaMemcpyDeviceToHost));
    FF_CUDA_CHECK(cudaMemcpy(h_ext.data(), d_ext, B * sizeof(float), cudaMemcpyDeviceToHost));

    // Rank top_k: half by estimated inflated extent, half by minimum penalty energy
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

    std::vector<int> pick;
    pick.reserve(k_out);
    std::unordered_set<int> seen;
    for (int i = 0; i < std::min(B, half) && static_cast<int>(pick.size()) < k_out; ++i) {
        if (seen.insert(idx_inf[i]).second) pick.push_back(idx_inf[i]);
    }
    for (int i = 0; i < std::min(B, k_out) && static_cast<int>(pick.size()) < k_out; ++i) {
        if (seen.insert(idx_eng[i]).second) pick.push_back(idx_eng[i]);
    }
    const int Kp = static_cast<int>(pick.size());

    // Gather picked layouts directly on GPU into float64 and run exact all-pairs float64 verification
    const size_t sel_elems = static_cast<size_t>(Kp) * n * 3;
    int* d_pick       = pool.get<int>(15, Kp);
    double* d_sel_in  = pool.get<double>(11, sel_elems);
    double* d_sel_out = pool.get<double>(12, sel_elems);
    double* d_L_inf   = pool.get<double>(13, Kp);
    double* d_gap_inf = pool.get<double>(14, Kp);

    FF_CUDA_CHECK(cudaMemcpy(d_pick, pick.data(), Kp * sizeof(int), cudaMemcpyHostToDevice));
    k_gather_f32_to_f64<<<Kp, BLOCK_THREADS>>>(d_p, d_pick, Kp, 3 * n, d_sel_in);
    const size_t sh_f64 = static_cast<size_t>(4 * n) * sizeof(double);
    k_exact_all_pairs_inflate_f64<<<Kp, BLOCK_THREADS, sh_f64>>>(
        d_sel_in, Kp, n, 1e-12, true, d_sel_out, d_L_inf, d_gap_inf);
    FF_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> h_out_p(sel_elems), h_L(Kp), h_gap(Kp);
    FF_CUDA_CHECK(cudaMemcpy(h_out_p.data(), d_sel_out, h_out_p.size() * sizeof(double), cudaMemcpyDeviceToHost));
    FF_CUDA_CHECK(cudaMemcpy(h_L.data(), d_L_inf, Kp * sizeof(double), cudaMemcpyDeviceToHost));
    FF_CUDA_CHECK(cudaMemcpy(h_gap.data(), d_gap_inf, Kp * sizeof(double), cudaMemcpyDeviceToHost));

    std::vector<int> order(Kp);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return h_L[a] < h_L[b]; });

    Stage1CudaOutput res;
    res.stage1_sec = s1_sec;
    res.batch_size = B;
    res.top_k = Kp;
    res.gpu_layouts_per_sec = static_cast<double>(B) / std::max(1e-6, s1_sec);
    res.p_top.resize(Kp, Layout(n));
    res.L_top.resize(Kp);
    res.gap_top.resize(Kp);
    res.orig_indices.resize(Kp);

    for (int r = 0; r < Kp; ++r) {
        int idx = order[r];
        res.L_top[r] = h_L[idx];
        res.gap_top[r] = h_gap[idx];
        res.orig_indices[r] = pick[idx];
        for (int i = 0; i < n; ++i) {
            res.p_top[r][i] = {
                h_out_p[(static_cast<size_t>(idx) * n + i) * 3 + 0],
                h_out_p[(static_cast<size_t>(idx) * n + i) * 3 + 1],
                h_out_p[(static_cast<size_t>(idx) * n + i) * 3 + 2]
            };
        }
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

    FF_CUDA_CHECK(cudaSetDevice(profile.device_id));
    const int K = std::min(MAX_K_NBR, std::min(profile.k_neighbors, std::max(0, n - 1)));
    const int D = 3 * n + 1;
    const int outer_iters = std::max(1, profile.stage2_alm_outer);
    const int inner_iters = std::max(1, profile.stage2_lbfgs_iters);

    std::vector<double> h_in(static_cast<size_t>(B) * n * 3);
    for (int b = 0; b < B; ++b) {
        for (int i = 0; i < n; ++i) {
            h_in[(static_cast<size_t>(b) * n + i) * 3 + 0] = candidates[b][i].x;
            h_in[(static_cast<size_t>(b) * n + i) * 3 + 1] = candidates[b][i].y;
            h_in[(static_cast<size_t>(b) * n + i) * 3 + 2] = candidates[b][i].a;
        }
    }

    auto& pool = scratch_pool();
    double* d_p_in     = pool.get<double>(20, h_in.size());
    double* d_z        = pool.get<double>(21, static_cast<size_t>(B) * D);
    double* d_f        = pool.get<double>(22, B);
    double* d_g        = pool.get<double>(23, static_cast<size_t>(B) * D);
    int16_t* d_nbr     = pool.get<int16_t>(24, static_cast<size_t>(B) * std::max(1, K) * n);
    int16_t* d_new_nbr = pool.get<int16_t>(25, static_cast<size_t>(B) * std::max(1, K) * n);
    double* d_lwx      = pool.get<double>(26, static_cast<size_t>(B) * n);
    double* d_lwy      = pool.get<double>(27, static_cast<size_t>(B) * n);
    double* d_lpr      = pool.get<double>(28, static_cast<size_t>(B) * std::max(1, K) * n);
    double* d_new_lpr  = pool.get<double>(29, static_cast<size_t>(B) * std::max(1, K) * n);
    double* d_rho      = pool.get<double>(30, B);
    double* d_best_vL  = pool.get<double>(31, B);
    double* d_best_vp  = pool.get<double>(32, static_cast<size_t>(B) * n * 3);
    int* d_need_adam   = pool.get<int>(33, 1);
    uint8_t* d_lay_adm = pool.get<uint8_t>(54, B);

    // L-BFGS / Adam scratch
    double* d_S        = pool.get<double>(34, static_cast<size_t>(B) * LBFGS_HIST * D);
    double* d_Y        = pool.get<double>(35, static_cast<size_t>(B) * LBFGS_HIST * D);
    double* d_R        = pool.get<double>(36, static_cast<size_t>(B) * LBFGS_HIST);
    double* d_dir      = pool.get<double>(37, static_cast<size_t>(B) * D);
    double* d_dg       = pool.get<double>(38, B);
    double* d_z1       = pool.get<double>(39, static_cast<size_t>(B) * D);
    double* d_f1       = pool.get<double>(40, B);
    double* d_g1       = pool.get<double>(41, static_cast<size_t>(B) * D);
    double* d_z2       = pool.get<double>(42, static_cast<size_t>(B) * D);
    double* d_f2       = pool.get<double>(43, B);
    double* d_g2       = pool.get<double>(44, static_cast<size_t>(B) * D);

    const int max_g_sm = std::clamp(std::max(1, profile.sm_count) / std::max(1, B), 1, 4);
    const int max_g_n  = std::clamp((n + 63) / 64, 1, 4);
    const int G_m0     = std::min(max_g_sm, max_g_n);

    double* d_part_e   = (G_m0 > 1) ? pool.get<double>(55, static_cast<size_t>(B) * G_m0) : nullptr;
    double* d_part_gL  = (G_m0 > 1) ? pool.get<double>(56, static_cast<size_t>(B) * G_m0) : nullptr;
    double* d_step_sc  = pool.get<double>(57, B);
    int* d_hist_cnt    = pool.get<int>(58, B);
    int* d_head        = pool.get<int>(59, B);
    const double L_lb_s2 = std::sqrt(static_cast<double>(n)) * 0.99;

    FF_CUDA_CHECK(cudaMemcpy(d_p_in, h_in.data(), h_in.size() * sizeof(double), cudaMemcpyHostToDevice));

    auto t0 = std::chrono::steady_clock::now();

    k_init_stage2_z_f64<<<B, BLOCK_THREADS>>>(d_p_in, B, n, L_ref, 250.0, d_z, d_rho);

    FF_CUDA_CHECK(cudaMemsetAsync(d_lwx, 0, static_cast<size_t>(B) * n * sizeof(double)));
    FF_CUDA_CHECK(cudaMemsetAsync(d_lwy, 0, static_cast<size_t>(B) * n * sizeof(double)));
    FF_CUDA_CHECK(cudaMemsetAsync(d_lpr, 0, static_cast<size_t>(B) * std::max(1, K) * n * sizeof(double)));
    FF_CUDA_CHECK(cudaMemsetAsync(d_need_adam, 0, sizeof(int)));

    const size_t sh_verlet = static_cast<size_t>(2 * n) * sizeof(float);
    const size_t sh_alm = static_cast<size_t>(4 * n) * sizeof(double);

    auto launch_eval_m0 = [&](double* z_ev, double* f_ev, double* g_ev,
                              const double* f0_sk = nullptr, const double* dg_sk = nullptr,
                              const double* f1_sk = nullptr) {
        if (G_m0 <= 1) {
            k_stage2_phr_alm_eval_f64<<<B, BLOCK_THREADS, sh_alm>>>(
                z_ev, d_nbr, d_lwx, d_lwy, d_lpr, d_rho, B, n, K, 0,
                f_ev, g_ev, nullptr, nullptr, nullptr, nullptr, f0_sk, dg_sk, f1_sk);
        } else {
            k_stage2_phr_alm_eval_m0_split_f64<<<dim3(B, G_m0), BLOCK_THREADS, sh_alm>>>(
                z_ev, d_nbr, d_lwx, d_lwy, d_lpr, d_rho, B, n, K, G_m0,
                g_ev, d_part_e, d_part_gL, f0_sk, dg_sk, f1_sk);
            k_stage2_reduce_partials_f64<<<(B + BLOCK_THREADS - 1) / BLOCK_THREADS, BLOCK_THREADS>>>(
                z_ev, d_part_e, d_part_gL, B, D, G_m0, f_ev, g_ev, f0_sk, dg_sk, f1_sk);
        }
    };

    if (K > 0) {
        k_build_verlet_neighbors<double><<<B, BLOCK_THREADS, sh_verlet>>>(d_z, D, B, n, K, 2.40f, d_nbr);
    }

    // Mode 1: Record initial Verlet-inflated quality BEFORE step 1 & check if Adam warmup is needed
    k_stage2_phr_alm_eval_f64<<<B, BLOCK_THREADS, sh_alm>>>(
        d_z, d_nbr, d_lwx, d_lwy, d_lpr, d_rho, B, n, K, 1,
        nullptr, nullptr, d_best_vL, d_best_vp, d_need_adam, d_lay_adm);

    int h_need_adam = 0;
    FF_CUDA_CHECK(cudaMemcpy(&h_need_adam, d_need_adam, sizeof(int), cudaMemcpyDeviceToHost));
    const int adam_outers = (h_need_adam != 0) ? std::max(1, outer_iters / 3) : 0;

    for (int outer = 0; outer < outer_iters; ++outer) {
        if (outer < adam_outers) {
            const int adam_steps = std::max(24, inner_iters);
            // Reuse d_z1, d_z2 as Adam m1, v2 buffers
            FF_CUDA_CHECK(cudaMemsetAsync(d_z1, 0, static_cast<size_t>(B) * D * sizeof(double)));
            FF_CUDA_CHECK(cudaMemsetAsync(d_z2, 0, static_cast<size_t>(B) * D * sizeof(double)));
            for (int t = 1; t <= adam_steps; ++t) {
                launch_eval_m0(d_z, d_f, d_g);
                k_stage2_adam_step_f64<<<B, BLOCK_THREADS>>>(d_z, d_g, d_z1, d_z2, d_lay_adm, B, n, t, adam_steps);
            }
        } else {
            FF_CUDA_CHECK(cudaMemsetAsync(d_S, 0, static_cast<size_t>(B) * LBFGS_HIST * D * sizeof(double)));
            FF_CUDA_CHECK(cudaMemsetAsync(d_Y, 0, static_cast<size_t>(B) * LBFGS_HIST * D * sizeof(double)));
            FF_CUDA_CHECK(cudaMemsetAsync(d_R, 0, static_cast<size_t>(B) * LBFGS_HIST * sizeof(double)));
            FF_CUDA_CHECK(cudaMemsetAsync(d_hist_cnt, 0, static_cast<size_t>(B) * sizeof(int)));
            FF_CUDA_CHECK(cudaMemsetAsync(d_head, 0, static_cast<size_t>(B) * sizeof(int)));
            k_fill_double_const<<<(B + 127) / 128, 128>>>(d_step_sc, B, 1.0);

            launch_eval_m0(d_z, d_f, d_g);

            for (int it = 0; it < inner_iters; ++it) {
                k_lbfgs_direction_f64<<<B, BLOCK_THREADS>>>(
                    d_z, d_g, d_S, d_Y, d_R, d_rho, d_step_sc, d_hist_cnt, d_head,
                    B, D, L_lb_s2, d_dir, d_dg, d_z1, d_z2);
                launch_eval_m0(d_z1, d_f1, d_g1);
                // Skip z2 evaluation for blocks whose unit step z1 already satisfied Armijo!
                launch_eval_m0(d_z2, d_f2, d_g2, d_f, d_dg, d_f1);
                k_lbfgs_accept_f64<<<B, BLOCK_THREADS>>>(
                    d_z, d_f, d_g, d_dg, d_z1, d_f1, d_g1, d_z2, d_f2, d_g2,
                    d_S, d_Y, d_R, d_step_sc, d_hist_cnt, d_head, B, D);
            }
        }

        // Mode 2: Update PHR multipliers + monotonic Verlet-inflated tracking + center z
        k_stage2_phr_alm_eval_f64<<<B, BLOCK_THREADS, sh_alm>>>(
            d_z, d_nbr, d_lwx, d_lwy, d_lpr, d_rho, B, n, K, 2,
            nullptr, nullptr, d_best_vL, d_best_vp, nullptr, nullptr);

        if (outer + 1 < outer_iters) {
            if (K > 0) {
                k_build_verlet_neighbors<double><<<B, BLOCK_THREADS, sh_verlet>>>(d_z, D, B, n, K, 2.40f, d_new_nbr);
                k_carry_pair_multipliers_f64<<<B, BLOCK_THREADS>>>(d_nbr, d_lpr, d_new_nbr, B, n, K, d_new_lpr);
                std::swap(d_nbr, d_new_nbr);
                std::swap(d_lpr, d_new_lpr);
            }
            k_scale_rho_f64<<<(B + 127) / 128, 128>>>(d_rho, B, 3.2);
        }
    }

    // Extract final p from d_z[:, :3*n] into d_p_in, then exact float64 all-pairs verify both d_best_vp and d_p_in!
    FF_CUDA_CHECK(cudaMemcpy2DAsync(
        d_p_in, static_cast<size_t>(3 * n) * sizeof(double),
        d_z, static_cast<size_t>(D) * sizeof(double),
        static_cast<size_t>(3 * n) * sizeof(double), B,
        cudaMemcpyDeviceToDevice));

    double* d_pa   = pool.get<double>(45, static_cast<size_t>(B) * n * 3);
    double* d_La   = pool.get<double>(46, B);
    double* d_gapa = pool.get<double>(47, B);
    double* d_pb   = pool.get<double>(48, static_cast<size_t>(B) * n * 3);
    double* d_Lb   = pool.get<double>(49, B);
    double* d_gapb = pool.get<double>(50, B);
    double* d_pout = pool.get<double>(51, static_cast<size_t>(B) * n * 3);
    double* d_Lout = pool.get<double>(52, B);
    double* d_gout = pool.get<double>(53, B);

    const size_t sh_f64 = static_cast<size_t>(4 * n) * sizeof(double);
    k_exact_all_pairs_inflate_f64<<<B, BLOCK_THREADS, sh_f64>>>(
        d_best_vp, B, n, 1e-12, false, d_pa, d_La, d_gapa);
    k_exact_all_pairs_inflate_f64<<<B, BLOCK_THREADS, sh_f64>>>(
        d_p_in, B, n, 1e-12, false, d_pb, d_Lb, d_gapb);
    k_pick_better_inflated_f64<<<B, BLOCK_THREADS>>>(
        d_pa, d_La, d_gapa, d_pb, d_Lb, d_gapb, B, n, d_pout, d_Lout, d_gout);

    FF_CUDA_CHECK(cudaDeviceSynchronize());
    double s2_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::vector<double> h_p(static_cast<size_t>(B) * n * 3), h_L(B), h_gap(B);
    FF_CUDA_CHECK(cudaMemcpy(h_p.data(), d_pout, h_p.size() * sizeof(double), cudaMemcpyDeviceToHost));
    FF_CUDA_CHECK(cudaMemcpy(h_L.data(), d_Lout, B * sizeof(double), cudaMemcpyDeviceToHost));
    FF_CUDA_CHECK(cudaMemcpy(h_gap.data(), d_gout, B * sizeof(double), cudaMemcpyDeviceToHost));

    std::vector<int> order(B);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return h_L[a] < h_L[b]; });

    Stage2CudaOutput res;
    res.stage2_sec = s2_sec;
    res.batch_size = B;
    res.gpu_layouts_per_sec = static_cast<double>(B) / std::max(1e-6, s2_sec);
    res.p_top.resize(B, Layout(n));
    res.L_top.resize(B);
    res.gap_top.resize(B);
    res.orig_indices.resize(B);

    for (int r = 0; r < B; ++r) {
        int idx = order[r];
        res.L_top[r] = h_L[idx];
        res.gap_top[r] = h_gap[idx];
        res.orig_indices[r] = idx;
        for (int i = 0; i < n; ++i) {
            res.p_top[r][i] = {
                h_p[(static_cast<size_t>(idx) * n + i) * 3 + 0],
                h_p[(static_cast<size_t>(idx) * n + i) * 3 + 1],
                h_p[(static_cast<size_t>(idx) * n + i) * 3 + 2]
            };
        }
    }
    return res;
}

}  // namespace ff
