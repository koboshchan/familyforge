#include <metal_stdlib>
using namespace metal;

constant uint MAX_PER_THREAD = 4;   // 256 * 4 = 1024 >= max n (1000)
constant uint MAX_ADAM_CHUNK = 20;

// ---------------------------------------------------------------------------
// Stateless Device PRNG (SplitMix64 + Box-Muller)
// ---------------------------------------------------------------------------
inline ulong splitmix64(thread ulong& x) {
    ulong z = (x += 0x9E3779B97F4A7C15UL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
    return z ^ (z >> 31);
}

inline float rand_uniform01(thread ulong& st) {
    uint u = uint(splitmix64(st) >> 40);
    return (float(u) + 0.5f) * (1.0f / 16777216.0f);
}

inline float2 rand_normal2(thread ulong& st) {
    float u1 = max(1e-7f, rand_uniform01(st));
    float u2 = rand_uniform01(st);
    float r = sqrt(-2.0f * log(u1));
    float ang = 6.283185307179586f * u2;
    float cs;
    float sn = sincos(ang, cs);
    return float2(r * cs, r * sn);
}

// ---------------------------------------------------------------------------
// SIMD-Accelerated Threadgroup Reductions (FP32)
// ---------------------------------------------------------------------------
inline void tg_reduce_minmax_f32(
    float vmin,
    float vmax,
    uint simd_lane,
    uint simd_id,
    uint simd_size,
    uint num_simds,
    threadgroup float* sh_min,
    threadgroup float* sh_max,
    thread float& out_min,
    thread float& out_max
) {
    vmin = simd_min(vmin);
    vmax = simd_max(vmax);
    if (simd_lane == 0) {
        sh_min[simd_id] = vmin;
        sh_max[simd_id] = vmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        float m0 = 1e30f;
        float m1 = -1e30f;
        for (uint k = simd_lane; k < num_simds; k += simd_size) {
            m0 = min(m0, sh_min[k]);
            m1 = max(m1, sh_max[k]);
        }
        m0 = simd_min(m0);
        m1 = simd_max(m1);
        if (simd_lane == 0) {
            sh_min[0] = m0;
            sh_max[0] = m1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out_min = sh_min[0];
    out_max = sh_max[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void tg_reduce_sum2_f32(
    float v0,
    float v1,
    uint simd_lane,
    uint simd_id,
    uint simd_size,
    uint num_simds,
    threadgroup float* sh_s0,
    threadgroup float* sh_s1,
    thread float& out0,
    thread float& out1
) {
    v0 = simd_sum(v0);
    v1 = simd_sum(v1);
    if (simd_lane == 0) {
        sh_s0[simd_id] = v0;
        sh_s1[simd_id] = v1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        float s0 = 0.0f;
        float s1 = 0.0f;
        for (uint k = simd_lane; k < num_simds; k += simd_size) {
            s0 += sh_s0[k];
            s1 += sh_s1[k];
        }
        s0 = simd_sum(s0);
        s1 = simd_sum(s1);
        if (simd_lane == 0) {
            sh_s0[0] = s0;
            sh_s1[0] = s1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out0 = sh_s0[0];
    out1 = sh_s1[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ---------------------------------------------------------------------------
// Uniform Parameter Structs
// ---------------------------------------------------------------------------
struct FanoutParams {
    int K_seeds;
    int B;
    int n;
    int _pad;
    ulong seed;
};

struct VerletParams {
    int stride_elems;
    int B;
    int n;
    int K;
    float R_skin;
    float R_skin_sq;
    float _pad0;
    float _pad1;
};

struct InitStage1Params {
    int B;
    int n;
    int n_deltas;
    int _pad;
    float L_ref;
    float L_lb;
};

struct Stage1AdamParams {
    int B;
    int n;
    int K;
    int n_substeps;
    int t_start;
    int total_steps;
    float L_frac[MAX_ADAM_CHUNK];
    float step_xy[MAX_ADAM_CHUNK];
    float step_ang[MAX_ADAM_CHUNK];
    float eps_scaled[MAX_ADAM_CHUNK];
};

struct Stage1MetricsParams {
    int B;
    int n;
    int K;
    int _pad;
};

// ---------------------------------------------------------------------------
// Kernel 1: On-Device Seed Pack Fan-Out + D4 Perturbation + Centering
// ---------------------------------------------------------------------------
kernel void k_fanout_seed_pack_f32(
    const device float* d_seeds [[buffer(0)]],
    device float* d_out [[buffer(1)]],
    constant FanoutParams& pm [[buffer(2)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_size [[threads_per_simdgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]
) {
    threadgroup float sh_r0[32];
    threadgroup float sh_r1[32];

    const int b = int(b_u);
    if (b >= pm.B) return;

    const int K_seeds = pm.K_seeds;
    const int n = pm.n;

    int src_k = (b < K_seeds) ? b : ((b - K_seeds) % K_seeds);
    bool perturb = (b >= K_seeds);
    int tier = perturb ? (((b - K_seeds) / (K_seeds > 0 ? K_seeds : 1)) & 3) : 0;

    const float sig_xy_tbl[4]  = {0.0006f, 0.0025f, 0.0080f, 0.0180f};
    const float sig_ang_tbl[4] = {0.0008f, 0.0032f, 0.0100f, 0.0240f};
    float sig_xy = sig_xy_tbl[tier];
    float sig_ang = sig_ang_tbl[tier];

    ulong b_rng = pm.seed ^ (ulong(b) * 0xD1B54A32D192ED03UL);
    bool flip_x = false;
    bool rot90 = false;
    if (perturb) {
        ulong sym_bits = splitmix64(b_rng);
        flip_x = (sym_bits & 1UL) != 0UL;
        rot90 = (sym_bits & 2UL) != 0UL;
    }

    float rx[MAX_PER_THREAD], ry[MAX_PER_THREAD], ra[MAX_PER_THREAD];
    float min_x = 1e30f, max_x = -1e30f, min_y = 1e30f, max_y = -1e30f;

    const device float* src_base = d_seeds + ulong(src_k) * ulong(n) * 3UL;
    uint s = 0;
    for (int i = int(tid); i < n; i += int(tg_size), ++s) {
        float x = src_base[3 * i + 0];
        float y = src_base[3 * i + 1];
        float a = src_base[3 * i + 2];

        if (perturb) {
            ulong st = pm.seed ^ (ulong(b) * 1000003UL + ulong(i) * 9176UL);
            float2 nxy = rand_normal2(st);
            float2 na = rand_normal2(st);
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

        float cs;
        float sn = sincos(a, cs);
        float h = 0.5f * (fabs(cs) + fabs(sn));
        min_x = min(min_x, x - h);
        max_x = max(max_x, x + h);
        min_y = min(min_y, y - h);
        max_y = max(max_y, y + h);
    }

    float gx_min, gx_max, gy_min, gy_max;
    tg_reduce_minmax_f32(min_x, max_x, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, gx_min, gx_max);
    tg_reduce_minmax_f32(min_y, max_y, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, gy_min, gy_max);
    float cx = 0.5f * (gx_min + gx_max);
    float cy = 0.5f * (gy_min + gy_max);

    device float* dst_base = d_out + ulong(b) * ulong(n) * 3UL;
    s = 0;
    for (int i = int(tid); i < n; i += int(tg_size), ++s) {
        dst_base[3 * i + 0] = rx[s] - cx;
        dst_base[3 * i + 1] = ry[s] - cy;
        dst_base[3 * i + 2] = ra[s];
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Zero-Spill O(N) Threadgroup Spatial-Grid Verlet Builder (FP32)
// Eliminates private stack arrays completely:
// - Direct O(1) skin scan for n <= 64
// - 16x16 on-chip threadgroup spatial hash grid for n > 64
// - Scalar radius bisection fallback when > K squares lie inside R_skin
// - Outputs per-square neighbor count d_nbr_cnt[b * n + i] <= K
// ---------------------------------------------------------------------------
kernel void k_build_verlet_neighbors_f32(
    const device float* d_p [[buffer(0)]],
    device short* d_nbr [[buffer(1)]],
    device uchar* d_nbr_cnt [[buffer(2)]],
    constant VerletParams& pm [[buffer(3)]],
    threadgroup float2* sh_xy [[threadgroup(0)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_size [[threads_per_simdgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]
) {
    threadgroup atomic_int sh_head[256];
    threadgroup short sh_next[1024];
    threadgroup float sh_r0[32];
    threadgroup float sh_r1[32];

    const int b = int(b_u);
    const int n = pm.n;
    const int K = pm.K;
    if (b >= pm.B) return;

    device uchar* cnt_base = d_nbr_cnt + ulong(b) * ulong(n);
    if (K <= 0) {
        for (int i = int(tid); i < n; i += int(tg_size)) cnt_base[i] = uchar(0);
        return;
    }

    const device float* p_base = d_p + ulong(b) * ulong(pm.stride_elems);
    device short* nbr_base = d_nbr + ulong(b) * ulong(K) * ulong(n);
    const float R_skin_sq = pm.R_skin_sq;

    // Fast direct path for small n (<= 64): zero grid overhead, zero stack arrays
    if (n <= 64) {
        for (int i = int(tid); i < n; i += int(tg_size)) {
            sh_xy[i] = float2(p_base[3 * i + 0], p_base[3 * i + 1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int i = int(tid); i < n; i += int(tg_size)) {
            float2 pi = sh_xy[i];
            int cnt = 0;
            for (int j = 0; j < n; ++j) {
                if (j == i) continue;
                float2 d = pi - sh_xy[j];
                float d2 = d.x * d.x + d.y * d.y;
                if (d2 <= R_skin_sq) {
                    if (cnt < K) {
                        nbr_base[ulong(cnt) * ulong(n) + ulong(i)] = short(j);
                    }
                    ++cnt;
                }
            }
            if (cnt > K) {
                float lo = 0.0f, hi = R_skin_sq;
                for (int it = 0; it < 6; ++it) {
                    float mid = 0.5f * (lo + hi);
                    int c = 0;
                    for (int j = 0; j < n; ++j) {
                        if (j == i) continue;
                        float2 d = pi - sh_xy[j];
                        if (d.x * d.x + d.y * d.y <= mid) ++c;
                    }
                    if (c > K) hi = mid;
                    else lo = mid;
                }
                int slot = 0;
                for (int j = 0; j < n && slot < K; ++j) {
                    if (j == i) continue;
                    float2 d = pi - sh_xy[j];
                    if (d.x * d.x + d.y * d.y <= lo) {
                        nbr_base[ulong(slot) * ulong(n) + ulong(i)] = short(j);
                        ++slot;
                    }
                }
                for (int j = 0; j < n && slot < K; ++j) {
                    if (j == i) continue;
                    float2 d = pi - sh_xy[j];
                    float d2 = d.x * d.x + d.y * d.y;
                    if (d2 > lo && d2 <= hi) {
                        nbr_base[ulong(slot) * ulong(n) + ulong(i)] = short(j);
                        ++slot;
                    }
                }
                cnt = slot;
            }
            cnt_base[i] = uchar(cnt);
        }
        return;
    }

    // O(N) 16x16 threadgroup spatial hash grid for n > 64
    for (uint c = tid; c < 256u; c += tg_size) {
        atomic_store_explicit(&sh_head[c], -1, memory_order_relaxed);
    }
    float min_x = 1e30f, max_x = -1e30f, min_y = 1e30f, max_y = -1e30f;
    for (int i = int(tid); i < n; i += int(tg_size)) {
        float x = p_base[3 * i + 0];
        float y = p_base[3 * i + 1];
        sh_xy[i] = float2(x, y);
        min_x = min(min_x, x);
        max_x = max(max_x, x);
        min_y = min(min_y, y);
        max_y = max(max_y, y);
    }
    float gx_min, gx_max, gy_min, gy_max;
    tg_reduce_minmax_f32(min_x, max_x, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, gx_min, gx_max);
    tg_reduce_minmax_f32(min_y, max_y, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, gy_min, gy_max);

    const float ox = gx_min - 0.05f;
    const float oy = gy_min - 0.05f;
    const float span = max(gx_max - ox, gy_max - oy) + 0.1f;
    // Guarantee cs >= R_skin so 3x3 cells cover 100% of pairs within R_skin
    const float cs = max(pm.R_skin, span * (1.0f / 15.0f));
    const float inv_cs = 1.0f / cs;

    for (int i = int(tid); i < n; i += int(tg_size)) {
        float2 pi = sh_xy[i];
        int cx = clamp(int((pi.x - ox) * inv_cs), 0, 15);
        int cy = clamp(int((pi.y - oy) * inv_cs), 0, 15);
        int prev = atomic_exchange_explicit(&sh_head[cy * 16 + cx], i, memory_order_relaxed);
        sh_next[i] = short(prev);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < n; i += int(tg_size)) {
        float2 pi = sh_xy[i];
        int cx = clamp(int((pi.x - ox) * inv_cs), 0, 15);
        int cy = clamp(int((pi.y - oy) * inv_cs), 0, 15);
        int y0 = max(0, cy - 1), y1 = min(15, cy + 1);
        int x0 = max(0, cx - 1), x1 = min(15, cx + 1);

        int cnt = 0;
        for (int ny = y0; ny <= y1; ++ny) {
            for (int nx = x0; nx <= x1; ++nx) {
                int j = atomic_load_explicit(&sh_head[ny * 16 + nx], memory_order_relaxed);
                while (j >= 0) {
                    if (j != i) {
                        float2 d = pi - sh_xy[j];
                        float d2 = d.x * d.x + d.y * d.y;
                        if (d2 <= R_skin_sq) {
                            if (cnt < K) {
                                nbr_base[ulong(cnt) * ulong(n) + ulong(i)] = short(j);
                            }
                            ++cnt;
                        }
                    }
                    j = int(sh_next[j]);
                }
            }
        }

        if (cnt > K) {
            float lo = 0.0f, hi = R_skin_sq;
            for (int it = 0; it < 6; ++it) {
                float mid = 0.5f * (lo + hi);
                int c = 0;
                for (int ny = y0; ny <= y1; ++ny) {
                    for (int nx = x0; nx <= x1; ++nx) {
                        int j = atomic_load_explicit(&sh_head[ny * 16 + nx], memory_order_relaxed);
                        while (j >= 0) {
                            if (j != i) {
                                float2 d = pi - sh_xy[j];
                                if (d.x * d.x + d.y * d.y <= mid) ++c;
                            }
                            j = int(sh_next[j]);
                        }
                    }
                }
                if (c > K) hi = mid;
                else lo = mid;
            }
            int slot = 0;
            for (int ny = y0; ny <= y1 && slot < K; ++ny) {
                for (int nx = x0; nx <= x1 && slot < K; ++nx) {
                    int j = atomic_load_explicit(&sh_head[ny * 16 + nx], memory_order_relaxed);
                    while (j >= 0 && slot < K) {
                        if (j != i) {
                            float2 d = pi - sh_xy[j];
                            if (d.x * d.x + d.y * d.y <= lo) {
                                nbr_base[ulong(slot) * ulong(n) + ulong(i)] = short(j);
                                ++slot;
                            }
                        }
                        j = int(sh_next[j]);
                    }
                }
            }
            for (int ny = y0; ny <= y1 && slot < K; ++ny) {
                for (int nx = x0; nx <= x1 && slot < K; ++nx) {
                    int j = atomic_load_explicit(&sh_head[ny * 16 + nx], memory_order_relaxed);
                    while (j >= 0 && slot < K) {
                        if (j != i) {
                            float2 d = pi - sh_xy[j];
                            float d2 = d.x * d.x + d.y * d.y;
                            if (d2 > lo && d2 <= hi) {
                                nbr_base[ulong(slot) * ulong(n) + ulong(i)] = short(j);
                                ++slot;
                            }
                        }
                        j = int(sh_next[j]);
                    }
                }
            }
            cnt = slot;
        }
        cnt_base[i] = uchar(cnt);
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Stage-1 Initialization (Centering + Compact-Seed Wall Lock Schedule)
// ---------------------------------------------------------------------------
kernel void k_init_stage1_f32(
    device float* d_p [[buffer(0)]],
    const device float* d_deltas [[buffer(1)]],
    device float* d_L_start [[buffer(2)]],
    device float* d_L_tgt [[buffer(3)]],
    constant InitStage1Params& pm [[buffer(4)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_size [[threads_per_simdgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]
) {
    threadgroup float sh_r0[32];
    threadgroup float sh_r1[32];

    const int b = int(b_u);
    if (b >= pm.B) return;
    const int n = pm.n;

    device float* p_base = d_p + ulong(b) * ulong(n) * 3UL;
    float min_x = 1e30f, max_x = -1e30f, min_y = 1e30f, max_y = -1e30f;
    for (int i = int(tid); i < n; i += int(tg_size)) {
        float x = p_base[3 * i + 0];
        float y = p_base[3 * i + 1];
        float a = p_base[3 * i + 2];
        float cs;
        float sn = sincos(a, cs);
        float h = 0.5f * (fabs(cs) + fabs(sn));
        min_x = min(min_x, x - h);
        max_x = max(max_x, x + h);
        min_y = min(min_y, y - h);
        max_y = max(max_y, y + h);
    }

    float gx_min, gx_max, gy_min, gy_max;
    tg_reduce_minmax_f32(min_x, max_x, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, gx_min, gx_max);
    tg_reduce_minmax_f32(min_y, max_y, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, gy_min, gy_max);

    float cx = 0.5f * (gx_min + gx_max);
    float cy = 0.5f * (gy_min + gy_max);
    float ext0 = max(gx_max - gx_min, gy_max - gy_min);

    for (int i = int(tid); i < n; i += int(tg_size)) {
        p_base[3 * i + 0] -= cx;
        p_base[3 * i + 1] -= cy;
    }

    if (tid == 0) {
        float L_tgt = max(pm.L_lb, pm.L_ref - d_deltas[b % pm.n_deltas]);
        float L_start = (ext0 <= L_tgt * 1.003f)
            ? max(L_tgt, ext0)
            : max(L_tgt * 1.015f, ext0 * 0.995f);
        d_L_tgt[b] = L_tgt;
        d_L_start[b] = L_start;
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: Fused Multi-Step Threadgroup-SRAM Stage-1 SAT + Wall Penalty Adam
// - Vectorized float2 poses (sh_xy, sh_cs)
// - On-chip Threadgroup SRAM neighbor cache (uchar for n<=256, ushort for n>256)
// - Precomputed host step schedule (zero device pow/cos/div per step)
// ---------------------------------------------------------------------------
template <typename NbrCacheT, uint CACHE_K>
inline void stage1_compute_grad_and_step_cached(
    int i, int n, int cnt,
    float half_L, float eps_sc, float step_xy, float step_ang,
    float ci, float si,
    const device short* nbr_base,
    threadgroup const NbrCacheT* sh_nbr,
    threadgroup const float2* sh_xy,
    threadgroup const float2* sh_cs,
    thread float& rx, thread float& ry, thread float& ra,
    thread float& m1x, thread float& m1y, thread float& m1a,
    thread float& v2x, thread float& v2y, thread float& v2a
) {
    constexpr float beta1 = 0.88f;
    constexpr float beta2 = 0.99f;
    constexpr float one_m_b1 = 1.0f - beta1;
    constexpr float one_m_b2 = 1.0f - beta2;
    constexpr float eps2_wall = 1e-14f;
    constexpr float eps2_pair = 1e-10f;

    float xi = rx, yi = ry;

    float inv_sc = rsqrt(ci * ci + eps2_wall);
    float inv_ss = rsqrt(si * si + eps2_wall);
    float sc = (ci * ci + eps2_wall) * inv_sc;
    float ss = (si * si + eps2_wall) * inv_ss;
    float h = 0.5f * (sc + ss);
    float dh_da = 0.5f * ci * si * (inv_ss - inv_sc);

    float wx = max(fabs(xi) + h - half_L, 0.0f);
    float wy = max(fabs(yi) + h - half_L, 0.0f);

    float gx = ((xi > 0.0f) ? 1.0f : ((xi < 0.0f) ? -1.0f : 0.0f)) * wx;
    float gy = ((yi > 0.0f) ? 1.0f : ((yi < 0.0f) ? -1.0f : 0.0f)) * wy;
    float ga = (wx + wy) * dh_da;

    // The host caps Verlet lists at 32. Pack close neighbors into a bit
    // mask so SIMD lanes evaluate SAT together, in the original order.
    uint nearby = 0;
    for (int k = 0; k < cnt; ++k) {
        int j = (uint(k) < CACHE_K)
            ? int(sh_nbr[ulong(k) * ulong(n) + ulong(i)])
            : int(nbr_base[ulong(k) * ulong(n) + ulong(i)]);
        float2 xyj = sh_xy[j];
        float dx = xi - xyj.x;
        float dy = yi - xyj.y;
        if (dx * dx + dy * dy <= 2.02f) nearby |= 1u << uint(k);
    }
    while (nearby != 0) {
        uint k = ctz(nearby);
        nearby &= nearby - 1u;
        int j = (uint(k) < CACHE_K)
            ? int(sh_nbr[ulong(k) * ulong(n) + ulong(i)])
            : int(nbr_base[ulong(k) * ulong(n) + ulong(i)]);
        float2 xyj = sh_xy[j];
        float dx = xi - xyj.x;
        float dy = yi - xyj.y;
        float2 csj = sh_cs[j];
        float cj = csj.x, sj = csj.y;

        float u = dx * ci + dy * si;
        float v = -dx * si + dy * ci;
        float w = dx * cj + dy * sj;
        float zz = -dx * sj + dy * cj;

        float au = fabs(u), av = fabs(v), aw = fabs(w), az = fabs(zz);
        float m = max(max(au, av), max(aw, az));

        float co = ci * cj + si * sj;
        float so = si * cj - ci * sj;
        // Fast exact upper-bound pre-filter: sqrt(x^2 + 1e-10) <= |x| + 1e-5, avoids 2 SFU rsqrt calls when separated
        if (m >= 0.5f * (1.00003f + fabs(co) + fabs(so))) continue;

        float inv_sco = rsqrt(co * co + eps2_pair);
        float inv_sso = rsqrt(so * so + eps2_pair);
        float sco = (co * co + eps2_pair) * inv_sco;
        float sso = (so * so + eps2_pair) * inv_sso;
        float r = 0.5f * (1.0f + sco + sso);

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

    gx = clamp(gx, -10.0f, 10.0f);
    gy = clamp(gy, -10.0f, 10.0f);
    ga = clamp(ga, -10.0f, 10.0f);

    m1x = beta1 * m1x + one_m_b1 * gx;
    m1y = beta1 * m1y + one_m_b1 * gy;
    m1a = beta1 * m1a + one_m_b1 * ga;

    v2x = beta2 * v2x + one_m_b2 * gx * gx;
    v2y = beta2 * v2y + one_m_b2 * gy * gy;
    v2a = beta2 * v2a + one_m_b2 * ga * ga;

    rx -= step_xy * (m1x / (sqrt(v2x) + eps_sc));
    ry -= step_xy * (m1y / (sqrt(v2y) + eps_sc));
    ra -= step_ang * (m1a / (sqrt(v2a) + eps_sc));
}

template <uint PER_THREAD, typename NbrCacheT, uint CACHE_K>
inline void stage1_sat_adam_impl(
    device float* d_p,
    device float* d_m1,
    device float* d_v2,
    const device short* d_nbr,
    const device uchar* d_nbr_cnt,
    const device float* d_L_start,
    const device float* d_L_tgt,
    constant Stage1AdamParams& pm,
    threadgroup float2* sh_buf,
    threadgroup float* sh_r0,
    threadgroup float* sh_r1,
    uint b_u,
    uint tid,
    uint tg_size,
    uint simd_lane,
    uint simd_id,
    uint simd_size,
    uint num_simds
) {
    const int b = int(b_u);
    if (b >= pm.B) return;

    const int n = pm.n;
    const int K = pm.K;
    threadgroup float2* sh_xy = sh_buf;
    threadgroup float2* sh_cs = sh_xy + n;
    threadgroup NbrCacheT* sh_nbr = reinterpret_cast<threadgroup NbrCacheT*>(sh_cs + n);

    const float half_Ls = 0.5f * d_L_start[b];
    const float half_Ldiff = 0.5f * (d_L_tgt[b] - d_L_start[b]);
    device float* p_base = d_p + ulong(b) * ulong(n) * 3UL;
    device float* m1_base = d_m1 + ulong(b) * ulong(n) * 3UL;
    device float* v2_base = d_v2 + ulong(b) * ulong(n) * 3UL;
    const device short* nbr_base = d_nbr + ulong(b) * ulong(K) * ulong(n);
    const device uchar* cnt_base = d_nbr_cnt + ulong(b) * ulong(n);

    float rx[PER_THREAD], ry[PER_THREAD], ra[PER_THREAD];
    float rci[PER_THREAD], rsi[PER_THREAD];
    float m1x[PER_THREAD], m1y[PER_THREAD], m1a[PER_THREAD];
    float v2x[PER_THREAD], v2y[PER_THREAD], v2a[PER_THREAD];
    int rcnt[PER_THREAD];

    const bool init_zero_moments = (pm.t_start == 1);
    #pragma unroll
    for (uint s = 0; s < PER_THREAD; ++s) {
        int i = int(tid) + int(s * tg_size);
        if (i < n) {
            rx[s] = p_base[3 * i + 0];
            ry[s] = p_base[3 * i + 1];
            ra[s] = p_base[3 * i + 2];
            if (init_zero_moments) {
                m1x[s] = 0.0f; m1y[s] = 0.0f; m1a[s] = 0.0f;
                v2x[s] = 0.0f; v2y[s] = 0.0f; v2a[s] = 0.0f;
            } else {
                m1x[s] = m1_base[3 * i + 0];
                m1y[s] = m1_base[3 * i + 1];
                m1a[s] = m1_base[3 * i + 2];
                v2x[s] = v2_base[3 * i + 0];
                v2y[s] = v2_base[3 * i + 1];
                v2a[s] = v2_base[3 * i + 2];
            }
            int c = int(cnt_base[i]);
            rcnt[s] = c;

            sh_xy[i] = float2(rx[s], ry[s]);
            float cs;
            float sn = sincos(ra[s], cs);
            rci[s] = cs;
            rsi[s] = sn;
            sh_cs[i] = float2(cs, sn);

            int cache_lim = min(c, int(CACHE_K));
            for (int k = 0; k < cache_lim; ++k) {
                sh_nbr[ulong(k) * ulong(n) + ulong(i)] = NbrCacheT(nbr_base[ulong(k) * ulong(n) + ulong(i)]);
            }
        } else {
            rcnt[s] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int n_sub = pm.n_substeps;
    for (int sub = 0; sub < n_sub; ++sub) {
        int t = pm.t_start + sub;
        float half_L = half_Ls + half_Ldiff * pm.L_frac[sub];
        float eps_sc = pm.eps_scaled[sub];
        float step_xy = pm.step_xy[sub];
        float step_ang = pm.step_ang[sub];

        #pragma unroll
        for (uint s = 0; s < PER_THREAD; ++s) {
            int i = int(tid) + int(s * tg_size);
            if (i < n) {
                stage1_compute_grad_and_step_cached<NbrCacheT, CACHE_K>(
                    i, n, rcnt[s], half_L, eps_sc, step_xy, step_ang, rci[s], rsi[s],
                    nbr_base, sh_nbr, sh_xy, sh_cs,
                    rx[s], ry[s], ra[s], m1x[s], m1y[s], m1a[s], v2x[s], v2y[s], v2a[s]);
                float cs;
                float sn = sincos(ra[s], cs);
                rci[s] = cs;
                rsi[s] = sn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((t & 63) == 0 || t == pm.total_steps) {
            float min_x = 1e30f, max_x = -1e30f, min_y = 1e30f, max_y = -1e30f;
            #pragma unroll
            for (uint s = 0; s < PER_THREAD; ++s) {
                int i = int(tid) + int(s * tg_size);
                if (i < n) {
                    sh_cs[i] = float2(rci[s], rsi[s]);
                    float h = 0.5f * (fabs(rci[s]) + fabs(rsi[s]));
                    min_x = min(min_x, rx[s] - h);
                    max_x = max(max_x, rx[s] + h);
                    min_y = min(min_y, ry[s] - h);
                    max_y = max(max_y, ry[s] + h);
                }
            }
            float gx_min, gx_max, gy_min, gy_max;
            tg_reduce_minmax_f32(min_x, max_x, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, gx_min, gx_max);
            tg_reduce_minmax_f32(min_y, max_y, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, gy_min, gy_max);
            float cx = 0.5f * (gx_min + gx_max);
            float cy = 0.5f * (gy_min + gy_max);
            #pragma unroll
            for (uint s = 0; s < PER_THREAD; ++s) {
                int i = int(tid) + int(s * tg_size);
                if (i < n) {
                    rx[s] -= cx;
                    ry[s] -= cy;
                    sh_xy[i] = float2(rx[s], ry[s]);
                }
            }
        } else {
            #pragma unroll
            for (uint s = 0; s < PER_THREAD; ++s) {
                int i = int(tid) + int(s * tg_size);
                if (i < n) {
                    sh_xy[i] = float2(rx[s], ry[s]);
                    sh_cs[i] = float2(rci[s], rsi[s]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint s = 0; s < PER_THREAD; ++s) {
        int i = int(tid) + int(s * tg_size);
        if (i < n) {
            p_base[3 * i + 0] = rx[s];
            p_base[3 * i + 1] = ry[s];
            p_base[3 * i + 2] = ra[s];
            m1_base[3 * i + 0] = m1x[s];
            m1_base[3 * i + 1] = m1y[s];
            m1_base[3 * i + 2] = m1a[s];
            v2_base[3 * i + 0] = v2x[s];
            v2_base[3 * i + 1] = v2y[s];
            v2_base[3 * i + 2] = v2a[s];
        }
    }
}

kernel void k_stage1_sat_adam_fused_f32_p1(
    device float* d_p [[buffer(0)]],
    device float* d_m1 [[buffer(1)]],
    device float* d_v2 [[buffer(2)]],
    const device short* d_nbr [[buffer(3)]],
    const device uchar* d_nbr_cnt [[buffer(4)]],
    const device float* d_L_start [[buffer(5)]],
    const device float* d_L_tgt [[buffer(6)]],
    constant Stage1AdamParams& pm [[buffer(7)]],
    threadgroup float2* sh_buf [[threadgroup(0)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_size [[threads_per_simdgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]
) {
    threadgroup float sh_r0[32];
    threadgroup float sh_r1[32];
    stage1_sat_adam_impl<1, uchar, 32>(d_p, d_m1, d_v2, d_nbr, d_nbr_cnt, d_L_start, d_L_tgt, pm,
                                       sh_buf, sh_r0, sh_r1, b_u, tid, tg_size, simd_lane, simd_id, simd_size, num_simds);
}

kernel void k_stage1_sat_adam_fused_f32_p2(
    device float* d_p [[buffer(0)]],
    device float* d_m1 [[buffer(1)]],
    device float* d_v2 [[buffer(2)]],
    const device short* d_nbr [[buffer(3)]],
    const device uchar* d_nbr_cnt [[buffer(4)]],
    const device float* d_L_start [[buffer(5)]],
    const device float* d_L_tgt [[buffer(6)]],
    constant Stage1AdamParams& pm [[buffer(7)]],
    threadgroup float2* sh_buf [[threadgroup(0)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_size [[threads_per_simdgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]
) {
    threadgroup float sh_r0[32];
    threadgroup float sh_r1[32];
    stage1_sat_adam_impl<2, ushort, 7>(d_p, d_m1, d_v2, d_nbr, d_nbr_cnt, d_L_start, d_L_tgt, pm,
                                       sh_buf, sh_r0, sh_r1, b_u, tid, tg_size, simd_lane, simd_id, simd_size, num_simds);
}

kernel void k_stage1_sat_adam_fused_f32_p4(
    device float* d_p [[buffer(0)]],
    device float* d_m1 [[buffer(1)]],
    device float* d_v2 [[buffer(2)]],
    const device short* d_nbr [[buffer(3)]],
    const device uchar* d_nbr_cnt [[buffer(4)]],
    const device float* d_L_start [[buffer(5)]],
    const device float* d_L_tgt [[buffer(6)]],
    constant Stage1AdamParams& pm [[buffer(7)]],
    threadgroup float2* sh_buf [[threadgroup(0)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_size [[threads_per_simdgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]
) {
    threadgroup float sh_r0[32];
    threadgroup float sh_r1[32];
    stage1_sat_adam_impl<4, ushort, 6>(d_p, d_m1, d_v2, d_nbr, d_nbr_cnt, d_L_start, d_L_tgt, pm,
                                       sh_buf, sh_r0, sh_r1, b_u, tid, tg_size, simd_lane, simd_id, simd_size, num_simds);
}

// ---------------------------------------------------------------------------
// Kernel 5: Final Stage-1 Score Evaluation (energy, max_viol, bounding_extent)
// ---------------------------------------------------------------------------
kernel void k_stage1_final_metrics_f32(
    const device float* d_p [[buffer(0)]],
    const device short* d_nbr [[buffer(1)]],
    const device uchar* d_nbr_cnt [[buffer(2)]],
    const device float* d_L_tgt [[buffer(3)]],
    device float* d_energy [[buffer(4)]],
    device float* d_max_viol [[buffer(5)]],
    device float* d_ext [[buffer(6)]],
    constant Stage1MetricsParams& pm [[buffer(7)]],
    threadgroup float2* sh_buf [[threadgroup(0)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_size [[threads_per_simdgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]
) {
    threadgroup float sh_r0[32];
    threadgroup float sh_r1[32];

    const int b = int(b_u);
    if (b >= pm.B) return;
    const int n = pm.n;
    const int K = pm.K;

    threadgroup float2* sh_xy = sh_buf;
    threadgroup float2* sh_cs = sh_xy + n;

    const device float* p_base = d_p + ulong(b) * ulong(n) * 3UL;
    const device short* nbr_base = d_nbr + ulong(b) * ulong(K) * ulong(n);
    const device uchar* cnt_base = d_nbr_cnt + ulong(b) * ulong(n);
    const float half_L = 0.5f * d_L_tgt[b];

    float min_x = 1e30f, max_x = -1e30f, min_y = 1e30f, max_y = -1e30f;
    for (int i = int(tid); i < n; i += int(tg_size)) {
        float x = p_base[3 * i + 0];
        float y = p_base[3 * i + 1];
        float a = p_base[3 * i + 2];
        float cs;
        float sn = sincos(a, cs);
        sh_xy[i] = float2(x, y);
        sh_cs[i] = float2(cs, sn);
        float h = 0.5f * (fabs(cs) + fabs(sn));
        min_x = min(min_x, x - h);
        max_x = max(max_x, x + h);
        min_y = min(min_y, y - h);
        max_y = max(max_y, y + h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float e_sum = 0.0f;
    float mv_max = 0.0f;
    for (int i = int(tid); i < n; i += int(tg_size)) {
        float2 xyi = sh_xy[i];
        float2 csi = sh_cs[i];
        float xi = xyi.x, yi = xyi.y, ci = csi.x, si = csi.y;
        float h = 0.5f * (sqrt(ci * ci + 1e-16f) + sqrt(si * si + 1e-16f));
        float wx = max(fabs(xi) + h - half_L, 0.0f);
        float wy = max(fabs(yi) + h - half_L, 0.0f);
        e_sum += 0.5f * (wx * wx + wy * wy);
        mv_max = max(mv_max, max(wx, wy));

        int cnt = int(cnt_base[i]);
        for (int k = 0; k < cnt; ++k) {
            int j = int(nbr_base[ulong(k) * ulong(n) + ulong(i)]);
            float2 xyj = sh_xy[j];
            float dx = xi - xyj.x, dy = yi - xyj.y;
            if (dx * dx + dy * dy > 2.02f) continue;
            float2 csj = sh_cs[j];
            float cj = csj.x, sj = csj.y;
            float co = ci * cj + si * sj;
            float so = si * cj - ci * sj;
            float r = 0.5f * (1.0f + sqrt(co * co + 1e-10f) + sqrt(so * so + 1e-10f));
            float u = fabs(dx * ci + dy * si);
            float v = fabs(-dx * si + dy * ci);
            float w = fabs(dx * cj + dy * sj);
            float zz = fabs(-dx * sj + dy * cj);
            float m = max(max(u, v), max(w, zz));
            float ov = max(r - m, 0.0f);
            e_sum += 0.25f * ov * ov;
            mv_max = max(mv_max, ov);
        }
    }

    float gx_min, gx_max, gy_min, gy_max;
    tg_reduce_minmax_f32(min_x, max_x, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, gx_min, gx_max);
    tg_reduce_minmax_f32(min_y, max_y, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, gy_min, gy_max);

    float dummy_min, tot_mv;
    tg_reduce_minmax_f32(0.0f, mv_max, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, dummy_min, tot_mv);

    float tot_e, dummy_sum;
    tg_reduce_sum2_f32(e_sum, 0.0f, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, tot_e, dummy_sum);

    if (tid == 0) {
        d_energy[b] = tot_e;
        d_max_viol[b] = tot_mv;
        d_ext[b] = max(gx_max - gx_min, gy_max - gy_min);
    }
}
