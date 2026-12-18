#include <metal_stdlib>
using namespace metal;

constant uint LBFGS_HIST = 8;

// ---------------------------------------------------------------------------
// Strict IEEE-754 Double-Float (df64: ~48-bit significand, compiled with safe math)
// ---------------------------------------------------------------------------
struct df64 {
    float hi;
    float lo;
};

inline df64 df_make(float x) {
    return df64{x, 0.0f};
}

inline df64 df_neg(df64 a) {
    return df64{-a.hi, -a.lo};
}

inline df64 df_abs(df64 a) {
    return (a.hi < 0.0f || (a.hi == 0.0f && a.lo < 0.0f)) ? df64{-a.hi, -a.lo} : a;
}

inline bool df_lt(df64 a, df64 b) {
    return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo);
}

inline bool df_le(df64 a, df64 b) {
    return (a.hi < b.hi) || (a.hi == b.hi && a.lo <= b.lo);
}

inline bool df_gt(df64 a, df64 b) {
    return (a.hi > b.hi) || (a.hi == b.hi && a.lo > b.lo);
}

inline bool df_ge(df64 a, df64 b) {
    return (a.hi > b.hi) || (a.hi == b.hi && a.lo >= b.lo);
}

inline df64 df_min(df64 a, df64 b) {
    return df_lt(a, b) ? a : b;
}

inline df64 df_max(df64 a, df64 b) {
    return df_gt(a, b) ? a : b;
}

inline bool df_isfinite(df64 a) {
    return isfinite(a.hi) && isfinite(a.lo);
}

inline df64 quick_two_sum(float a, float b) {
    float s = a + b;
    float e = b - (s - a);
    return df64{s, e};
}

inline df64 two_sum(float a, float b) {
    float s = a + b;
    float bb = s - a;
    float e = (a - (s - bb)) + (b - bb);
    return df64{s, e};
}

inline df64 two_prod(float a, float b) {
    float p = a * b;
    float e = fma(a, b, -p);
    return df64{p, e};
}

// Fast 11-op Dekker/QD double-float addition (~48-bit precision)
inline df64 df_add(df64 a, df64 b) {
    df64 s = two_sum(a.hi, b.hi);
    s.lo += (a.lo + b.lo);
    return quick_two_sum(s.hi, s.lo);
}

inline df64 df_sub(df64 a, df64 b) {
    return df_add(a, df_neg(b));
}

inline df64 df_mul(df64 a, df64 b) {
    df64 p = two_prod(a.hi, b.hi);
    p.lo = fma(a.hi, b.lo, p.lo);
    p.lo = fma(a.lo, b.hi, p.lo);
    return quick_two_sum(p.hi, p.lo);
}

// Exact scaling by a power-of-two float (0.5f, 0.25f, 2.0f, etc.)
inline df64 df_scale_pow2(df64 a, float pow2_s) {
    return df64{a.hi * pow2_s, a.lo * pow2_s};
}

inline df64 df_mul_f(df64 a, float b) {
    df64 p = two_prod(a.hi, b);
    p.lo = fma(a.lo, b, p.lo);
    return quick_two_sum(p.hi, p.lo);
}

// 1-reciprocal 48-bit division
inline df64 df_div(df64 a, df64 b) {
    float inv_b = 1.0f / b.hi;
    float q1 = a.hi * inv_b;
    df64 r = df_sub(a, df_mul_f(b, q1));
    float q2 = (r.hi + r.lo) * inv_b;
    return quick_two_sum(q1, q2);
}

// Sterbenz-exact 6-op 48-bit reciprocal
inline df64 df_recip(df64 b) {
    float inv_b = 1.0f / b.hi;
    df64 p = two_prod(b.hi, inv_b);
    p.lo = fma(b.lo, inv_b, p.lo);
    float err = (1.0f - p.hi) - p.lo;
    return quick_two_sum(inv_b, err * inv_b);
}

// Hardware-FMA 48-bit square root
inline df64 df_sqrt(df64 a) {
    if (a.hi <= 0.0f) return df_make(0.0f);
    float s0 = sqrt(a.hi);
    float e = fma(-s0, s0, a.hi) + a.lo;
    return quick_two_sum(s0, e / (2.0f * s0));
}

// Full ~48-bit accurate sincos via 3-part PI/2 range reduction + mixed FMA-tail / df64 Horner
inline void df_sincos(df64 a, thread df64& out_s, thread df64& out_c) {
    constexpr float INV_PI2 = 0.636619772367581343f;
    constexpr float PI2_0 = 0x1.921fb60000000p+0f;
    constexpr float PI2_1 = -0x1.777a5c0000000p-25f;
    constexpr float PI2_2 = -0x1.ee59da0000000p-50f;

    float kf = rint(a.hi * INV_PI2);
    df64 r = df_sub(a, two_prod(kf, PI2_0));
    r = df_sub(r, two_prod(kf, PI2_1));
    r = df_sub(r, two_prod(kf, PI2_2));

    df64 r2 = df_mul(r, r);
    float r2f = r2.hi;

    // sin(r): float FMA tail for k=5,6,7 (magnitude < 2^-28 -> 52-bit accurate relative to 1)
    float st = fma(r2f, -0x1.ae7f3e0000000p-41f, 0x1.6124620000000p-33f);
    st = fma(r2f, st, -0x1.ae64560000000p-26f);
    df64 sp = df_add(df64{ 0x1.71de3a0000000p-19f,  0x1.55b1cc0000000p-45f}, df_mul_f(r2, st));  // +1/9!
    sp = df_add(df64{-0x1.a01a020000000p-13f,  0x1.7f97fa0000000p-39f}, df_mul(r2, sp));        // -1/7!
    sp = df_add(df64{ 0x1.1111120000000p-7f,  -0x1.ddddde0000000p-32f}, df_mul(r2, sp));        // +1/5!
    sp = df_add(df64{-0x1.5555560000000p-3f,   0x1.5555560000000p-28f}, df_mul(r2, sp));        // -1/3!
    df64 sr = df_add(r, df_mul(r, df_mul(r2, sp)));

    // cos(r): float FMA tail for k=5,6,7
    float ct = fma(r2f, -0x1.93974a0000000p-37f, 0x1.1eed8e0000000p-29f);
    ct = fma(r2f, ct, -0x1.27e4fc0000000p-22f);
    df64 cp = df_add(df64{ 0x1.a01a020000000p-16f, -0x1.7f97fa0000000p-42f}, df_mul_f(r2, ct));  // +1/8!
    cp = df_add(df64{-0x1.6c16c20000000p-10f,  0x1.27d27e0000000p-35f}, df_mul(r2, cp));        // -1/6!
    cp = df_add(df64{ 0x1.5555560000000p-5f,  -0x1.5555560000000p-30f}, df_mul(r2, cp));        // +1/4!
    cp = df_add(df64{-0x1.0000000000000p-1f,   0.0f},                   df_mul(r2, cp));        // -1/2!
    df64 cr = df_add(df_make(1.0f), df_mul(r2, cp));

    int q = int(kf) & 3;
    if (q == 0) {
        out_s = sr;
        out_c = cr;
    } else if (q == 1) {
        out_s = cr;
        out_c = df_neg(sr);
    } else if (q == 2) {
        out_s = df_neg(sr);
        out_c = df_neg(cr);
    } else {
        out_s = df_neg(cr);
        out_c = sr;
    }
}

// ---------------------------------------------------------------------------
// SIMD-Accelerated Threadgroup Reductions (FP32 & df64)
// ---------------------------------------------------------------------------
inline void tg_reduce_minmax_f32_s2(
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

inline df64 simd_sum_df64(df64 v, uint simd_size) {
    for (uint off = simd_size >> 1; off > 0; off >>= 1) {
        df64 o;
        o.hi = simd_shuffle_down(v.hi, off);
        o.lo = simd_shuffle_down(v.lo, off);
        v = df_add(v, o);
    }
    return v;
}

inline df64 simd_min_df64(df64 v, uint simd_size) {
    for (uint off = simd_size >> 1; off > 0; off >>= 1) {
        df64 o;
        o.hi = simd_shuffle_down(v.hi, off);
        o.lo = simd_shuffle_down(v.lo, off);
        v = df_min(v, o);
    }
    return v;
}

inline df64 simd_max_df64(df64 v, uint simd_size) {
    for (uint off = simd_size >> 1; off > 0; off >>= 1) {
        df64 o;
        o.hi = simd_shuffle_down(v.hi, off);
        o.lo = simd_shuffle_down(v.lo, off);
        v = df_max(v, o);
    }
    return v;
}

inline df64 tg_reduce_sum_df64(
    df64 v0,
    uint simd_lane,
    uint simd_id,
    uint simd_size,
    uint num_simds,
    threadgroup df64* sh_s0
) {
    v0 = simd_sum_df64(v0, simd_size);
    if (simd_lane == 0) {
        sh_s0[simd_id] = v0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        df64 s0 = df_make(0.0f);
        for (uint k = simd_lane; k < num_simds; k += simd_size) {
            s0 = df_add(s0, sh_s0[k]);
        }
        s0 = simd_sum_df64(s0, simd_size);
        if (simd_lane == 0) {
            sh_s0[0] = s0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    df64 out0 = sh_s0[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out0;
}

inline void tg_reduce_sum2_df64(
    df64 v0,
    df64 v1,
    uint simd_lane,
    uint simd_id,
    uint simd_size,
    uint num_simds,
    threadgroup df64* sh_s0,
    threadgroup df64* sh_s1,
    thread df64& out0,
    thread df64& out1
) {
    v0 = simd_sum_df64(v0, simd_size);
    v1 = simd_sum_df64(v1, simd_size);
    if (simd_lane == 0) {
        sh_s0[simd_id] = v0;
        sh_s1[simd_id] = v1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        df64 s0 = df_make(0.0f);
        df64 s1 = df_make(0.0f);
        for (uint k = simd_lane; k < num_simds; k += simd_size) {
            s0 = df_add(s0, sh_s0[k]);
            s1 = df_add(s1, sh_s1[k]);
        }
        s0 = simd_sum_df64(s0, simd_size);
        s1 = simd_sum_df64(s1, simd_size);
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

inline void tg_reduce_minmax_df64(
    df64 vmin,
    df64 vmax,
    uint simd_lane,
    uint simd_id,
    uint simd_size,
    uint num_simds,
    threadgroup df64* sh_min,
    threadgroup df64* sh_max,
    thread df64& out_min,
    thread df64& out_max
) {
    vmin = simd_min_df64(vmin, simd_size);
    vmax = simd_max_df64(vmax, simd_size);
    if (simd_lane == 0) {
        sh_min[simd_id] = vmin;
        sh_max[simd_id] = vmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        df64 m0 = df_make(1e30f);
        df64 m1 = df_make(-1e30f);
        for (uint k = simd_lane; k < num_simds; k += simd_size) {
            m0 = df_min(m0, sh_min[k]);
            m1 = df_max(m1, sh_max[k]);
        }
        m0 = simd_min_df64(m0, simd_size);
        m1 = simd_max_df64(m1, simd_size);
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

// ---------------------------------------------------------------------------
// Uniform Parameter Structs
// ---------------------------------------------------------------------------
struct VerletDf64Params {
    int stride_elems;
    int B;
    int n;
    int K;
    float R_skin;
    float R_skin_sq;
    float _pad0;
    float _pad1;
};

struct InitStage2Params {
    int B;
    int n;
    df64 L_ref;
    df64 rho_init;
};

struct CarryParams {
    int B;
    int n;
    int K;
    int _pad;
};

struct AlmEvalParams {
    int B;
    int n;
    int K;
    int mode;
};

struct ScaleRhoParams {
    int B;
    int _pad;
    df64 mult;
};

struct Stage2AdamParams {
    int B;
    int n;
    df64 inv_bc2;
    df64 scale_base;
};

struct LbfgsDirParams {
    int B;
    int D;
    int count;
    int head;
};

struct LbfgsAcceptParams {
    int B;
    int D;
    int head;
    int _pad;
};

// ---------------------------------------------------------------------------
// Kernel S2-0: Zero-Spill O(N) Spatial-Grid Verlet Neighbor Builder (df64)
// ---------------------------------------------------------------------------
kernel void k_build_verlet_neighbors_df64(
    const device df64* d_p [[buffer(0)]],
    device short* d_nbr [[buffer(1)]],
    device uchar* d_nbr_cnt [[buffer(2)]],
    constant VerletDf64Params& pm [[buffer(3)]],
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

    const device df64* p_base = d_p + ulong(b) * ulong(pm.stride_elems);
    device short* nbr_base = d_nbr + ulong(b) * ulong(K) * ulong(n);
    const float R_skin_sq = pm.R_skin_sq;

    if (n <= 64) {
        for (int i = int(tid); i < n; i += int(tg_size)) {
            sh_xy[i] = float2(p_base[3 * i + 0].hi, p_base[3 * i + 1].hi);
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

    for (uint c = tid; c < 256u; c += tg_size) {
        atomic_store_explicit(&sh_head[c], -1, memory_order_relaxed);
    }
    float min_x = 1e30f, max_x = -1e30f, min_y = 1e30f, max_y = -1e30f;
    for (int i = int(tid); i < n; i += int(tg_size)) {
        float x = p_base[3 * i + 0].hi;
        float y = p_base[3 * i + 1].hi;
        sh_xy[i] = float2(x, y);
        min_x = min(min_x, x);
        max_x = max(max_x, x);
        min_y = min(min_y, y);
        max_y = max(max_y, y);
    }
    float gx_min, gx_max, gy_min, gy_max;
    tg_reduce_minmax_f32_s2(min_x, max_x, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, gx_min, gx_max);
    tg_reduce_minmax_f32_s2(min_y, max_y, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, gy_min, gy_max);

    const float ox = gx_min - 0.05f;
    const float oy = gy_min - 0.05f;
    const float span = max(gx_max - ox, gy_max - oy) + 0.1f;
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
// Kernel S2-1: Initialize Stage-2 z = [centered_p, min(ext0, L_ref)] and rho
// ---------------------------------------------------------------------------
kernel void k_init_stage2_z_df64(
    const device df64* d_p_in [[buffer(0)]],
    device df64* d_z [[buffer(1)]],
    device df64* d_rho [[buffer(2)]],
    constant InitStage2Params& pm [[buffer(3)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_size [[threads_per_simdgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]
) {
    threadgroup df64 sh_r0[32];
    threadgroup df64 sh_r1[32];

    const int b = int(b_u);
    if (b >= pm.B) return;
    const int n = pm.n;
    const int D = 3 * n + 1;

    const device df64* p_in = d_p_in + ulong(b) * ulong(n) * 3UL;
    df64 min_x = df_make(1e30f), max_x = df_make(-1e30f);
    df64 min_y = df_make(1e30f), max_y = df_make(-1e30f);

    for (int i = int(tid); i < n; i += int(tg_size)) {
        df64 x = p_in[3 * i + 0];
        df64 y = p_in[3 * i + 1];
        df64 a = p_in[3 * i + 2];
        df64 sn, cs;
        df_sincos(a, sn, cs);
        df64 h = df_scale_pow2(df_add(df_abs(cs), df_abs(sn)), 0.5f);
        min_x = df_min(min_x, df_sub(x, h));
        max_x = df_max(max_x, df_add(x, h));
        min_y = df_min(min_y, df_sub(y, h));
        max_y = df_max(max_y, df_add(y, h));
    }

    df64 gx0, gx1, gy0, gy1;
    tg_reduce_minmax_df64(min_x, max_x, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, gx0, gx1);
    tg_reduce_minmax_df64(min_y, max_y, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, gy0, gy1);
    df64 cx = df_scale_pow2(df_add(gx0, gx1), 0.5f);
    df64 cy = df_scale_pow2(df_add(gy0, gy1), 0.5f);
    df64 ext0 = df_max(df_sub(gx1, gx0), df_sub(gy1, gy0));

    device df64* z_out = d_z + ulong(b) * ulong(D);
    for (int i = int(tid); i < n; i += int(tg_size)) {
        z_out[3 * i + 0] = df_sub(p_in[3 * i + 0], cx);
        z_out[3 * i + 1] = df_sub(p_in[3 * i + 1], cy);
        z_out[3 * i + 2] = p_in[3 * i + 2];
    }
    if (tid == 0) {
        z_out[3 * n] = df_min(ext0, pm.L_ref);
        d_rho[b] = pm.rho_init;
    }
}

// ---------------------------------------------------------------------------
// Kernel S2-2: Zero-Spill Bitmask-Accelerated Carry Pair Multipliers
// Skips squares with zero active multipliers in O(1) and only scans set bits.
// ---------------------------------------------------------------------------
kernel void k_carry_pair_multipliers_df64(
    const device short* old_nbr [[buffer(0)]],
    const device uchar* old_nbr_cnt [[buffer(1)]],
    const device df64* old_lam [[buffer(2)]],
    const device uint* old_lam_mask [[buffer(3)]],
    const device short* new_nbr [[buffer(4)]],
    const device uchar* new_nbr_cnt [[buffer(5)]],
    device df64* new_lam [[buffer(6)]],
    device uint* new_lam_mask [[buffer(7)]],
    constant CarryParams& pm [[buffer(8)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    const int b = int(b_u);
    const int n = pm.n;
    const int K = pm.K;
    if (b >= pm.B || K <= 0) return;

    const device short* on_base = old_nbr + ulong(b) * ulong(K) * ulong(n);
    const device uchar* oc_base = old_nbr_cnt + ulong(b) * ulong(n);
    const device df64* ol_base = old_lam + ulong(b) * ulong(K) * ulong(n);
    const device uint* om_base = old_lam_mask + ulong(b) * ulong(n);
    const device short* nn_base = new_nbr + ulong(b) * ulong(K) * ulong(n);
    const device uchar* nc_base = new_nbr_cnt + ulong(b) * ulong(n);
    device df64* nl_base = new_lam + ulong(b) * ulong(K) * ulong(n);
    device uint* nm_base = new_lam_mask + ulong(b) * ulong(n);

    for (int i = int(tid); i < n; i += int(tg_size)) {
        uint omask = om_base[i];
        if (omask == 0u) {
            nm_base[i] = 0u;
            continue;
        }
        int oc = int(oc_base[i]);
        int nc = int(nc_base[i]);
        if (oc < 32) {
            omask &= ((1u << uint(oc)) - 1u);
        }
        uint nmask = 0u;
        while (omask != 0u) {
            uint bit = uint(ctz(omask));
            omask &= (omask - 1u);
            ulong oidx = ulong(bit) * ulong(n) + ulong(i);
            short active_j = on_base[oidx];
            df64 active_lp = ol_base[oidx];
            for (int k = 0; k < nc; ++k) {
                ulong nidx = ulong(k) * ulong(n) + ulong(i);
                if (nn_base[nidx] == active_j) {
                    nl_base[nidx] = active_lp;
                    nmask |= (1u << uint(k));
                    break;
                }
            }
        }
        nm_base[i] = nmask;
    }
}

// Conservative bit-exact FP32 SAT separation pre-filter for pairs with lp == 0:
// Returns true ONLY when exact df64 ov_signed = r - m is guaranteed strictly < 0.
inline bool s2_pair_definitely_separated_f32(
    df64 xi, df64 yi, float ci_f, float si_f, bool i_coord_safe,
    df64 xj, df64 yj, float cj_f, float sj_f
) {
    float dx_f = (xi.hi - xj.hi) + (xi.lo - xj.lo);
    float dy_f = (yi.hi - yj.hi) + (yi.lo - yj.lo);
    float d2_f = fma(dx_f, dx_f, dy_f * dy_f);
    if (d2_f > 2.015f) return true;
    if (!i_coord_safe) return false;

    float co_f = fma(ci_f, cj_f, si_f * sj_f);
    float so_f = fma(si_f, cj_f, -ci_f * sj_f);
    float r_f = 0.5f * (1.0f + fabs(co_f) + fabs(so_f));

    float u_f = fabs(fma(dx_f, ci_f, dy_f * si_f));
    float v_f = fabs(fma(dy_f, ci_f, -dx_f * si_f));
    float w_f = fabs(fma(dx_f, cj_f, dy_f * sj_f));
    float z_f = fabs(fma(dy_f, cj_f, -dx_f * sj_f));
    float m_f = max(max(u_f, v_f), max(w_f, z_f));
    return (m_f - r_f) > 2.5e-4f;
}

// ---------------------------------------------------------------------------
// Kernel S2-3a: Lean Hot-Loop Stage-2 PHR-ALM (f, g) Evaluation (df64)
// Mode 0: Evaluate (f, g)
// Mode 3: Conditional z2 Evaluate (f2, g2) — exits immediately if z1 already accepted!
// Separated from Mode 1/2 outer updates to minimize register pressure and maximize occupancy.
// ---------------------------------------------------------------------------
kernel void k_stage2_alm_fg_df64(
    const device df64* d_z [[buffer(0)]],
    const device short* d_nbr [[buffer(1)]],
    const device uchar* d_nbr_cnt [[buffer(2)]],
    const device df64* d_lam_wx [[buffer(3)]],
    const device df64* d_lam_wy [[buffer(4)]],
    const device df64* d_lam_pair [[buffer(5)]],
    const device uint* d_lam_mask [[buffer(6)]],
    const device df64* d_rho [[buffer(7)]],
    device df64* d_f [[buffer(8)]],
    device df64* d_g [[buffer(9)]],
    constant AlmEvalParams& pm [[buffer(10)]],
    const device df64* d_f0_check [[buffer(11)]],
    const device df64* d_dg_check [[buffer(12)]],
    const device df64* d_f1_check [[buffer(13)]],
    threadgroup df64* sh_alm [[threadgroup(0)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_size [[threads_per_simdgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]
) {
    const int b = int(b_u);
    if (b >= pm.B) return;

    // Mode 3: Per-threadgroup zero-sync Armijo skip for z2 when unit step z1 already succeeded!
    if (pm.mode == 3) {
        df64 f0 = d_f0_check[b];
        df64 dg = d_dg_check[b];
        df64 f1 = d_f1_check[b];
        df64 c1e4 = df64{0x1.a36e2e0000000p-14f, 0x1.6388660000000p-39f};
        if (df_isfinite(f1) && df_le(f1, df_add(f0, df_mul(c1e4, dg)))) {
            return;
        }
    }

    const int n = pm.n;
    const int K = pm.K;
    const int D = 3 * n + 1;

    threadgroup df64* sh_x = sh_alm;
    threadgroup df64* sh_y = sh_x + n;
    threadgroup df64* sh_c = sh_y + n;
    threadgroup df64* sh_s = sh_c + n;

    const device df64* z_base = d_z + ulong(b) * ulong(D);
    const device short* nbr_base = d_nbr + ulong(b) * ulong(K) * ulong(n);
    const device uchar* cnt_base = d_nbr_cnt + ulong(b) * ulong(n);
    const device df64* lwx = d_lam_wx + ulong(b) * ulong(n);
    const device df64* lwy = d_lam_wy + ulong(b) * ulong(n);
    const device df64* lpr = d_lam_pair + ulong(b) * ulong(K) * ulong(n);
    const device uint* mask_base = d_lam_mask + ulong(b) * ulong(n);

    const df64 Lv = z_base[3 * n];
    const df64 half_L = df_scale_pow2(Lv, 0.5f);
    const df64 rho = d_rho[b];
    const df64 inv_rho = df_recip(rho);
    const df64 eps2 = df_make(1e-18f);
    const df64 zero = df_make(0.0f);
    const df64 one = df_make(1.0f);

    for (int i = int(tid); i < n; i += int(tg_size)) {
        df64 x = z_base[3 * i + 0];
        df64 y = z_base[3 * i + 1];
        df64 a = z_base[3 * i + 2];
        df64 sn, cs;
        df_sincos(a, sn, cs);
        sh_x[i] = x;
        sh_y[i] = y;
        sh_c[i] = cs;
        sh_s[i] = sn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device df64* g_base = d_g + ulong(b) * ulong(D);
    df64 e_sum = zero;
    df64 gL_part = zero;

    for (int i = int(tid); i < n; i += int(tg_size)) {
        df64 xi = sh_x[i], yi = sh_y[i], ci = sh_c[i], si = sh_s[i];
        float ci_f = ci.hi, si_f = si.hi;
        bool i_coord_safe = (fabs(xi.hi) <= 64.0f) && (fabs(yi.hi) <= 64.0f);

        df64 lw_x = lwx[i], lw_y = lwy[i];
        df64 gx = zero, gy = zero, ga = zero;

        // Exact fast-skip for interior squares not touching the [-L/2, L/2] boundary (h <= sqrt(2)/2 < 0.708f)
        bool wall_inactive = i_coord_safe &&
            (lw_x.hi == 0.0f) && (lw_x.lo == 0.0f) &&
            (lw_y.hi == 0.0f) && (lw_y.lo == 0.0f) &&
            (max(fabs(xi.hi), fabs(yi.hi)) + 0.708f < half_L.hi);

        if (!wall_inactive) {
            df64 sc = df_sqrt(df_add(df_mul(ci, ci), eps2));
            df64 ss = df_sqrt(df_add(df_mul(si, si), eps2));
            df64 h = df_scale_pow2(df_add(sc, ss), 0.5f);

            df64 vx = df_sub(df_add(df_abs(xi), h), half_L);
            df64 vy = df_sub(df_add(df_abs(yi), h), half_L);
            df64 sx = df_max(df_add(lw_x, df_mul(rho, vx)), zero);
            df64 sy = df_max(df_add(lw_y, df_mul(rho, vy)), zero);

            df64 wx_term = df_sub(df_mul(sx, sx), df_mul(lw_x, lw_x));
            df64 wy_term = df_sub(df_mul(sy, sy), df_mul(lw_y, lw_y));
            e_sum = df_add(e_sum, df_scale_pow2(df_mul(inv_rho, df_add(wx_term, wy_term)), 0.5f));

            df64 sxy = df_add(sx, sy);
            if (df_gt(sxy, zero)) {
                gx = df_gt(xi, zero) ? sx : (df_lt(xi, zero) ? df_neg(sx) : zero);
                gy = df_gt(yi, zero) ? sy : (df_lt(yi, zero) ? df_neg(sy) : zero);
                df64 dh_da = df_scale_pow2(df_mul(df_mul(ci, si), df_sub(df_recip(ss), df_recip(sc))), 0.5f);
                ga = df_mul(sxy, dh_da);
                gL_part = df_sub(gL_part, df_scale_pow2(sxy, 0.5f));
            }
        }

        int cnt = int(cnt_base[i]);
        uint lmask = mask_base[i];

        for (int k = 0; k < cnt; ++k) {
            ulong idx = ulong(k) * ulong(n) + ulong(i);
            int j = int(nbr_base[idx]);
            bool has_lp = (lmask & (1u << uint(k))) != 0u;

            df64 xj = sh_x[j], yj = sh_y[j];
            if (!has_lp && s2_pair_definitely_separated_f32(
                    xi, yi, ci_f, si_f, i_coord_safe, xj, yj, sh_c[j].hi, sh_s[j].hi)) {
                continue;
            }

            df64 dx = df_sub(xi, xj);
            df64 dy = df_sub(yi, yj);
            df64 cj = sh_c[j], sj = sh_s[j];

            df64 co = df_add(df_mul(ci, cj), df_mul(si, sj));
            df64 so = df_sub(df_mul(si, cj), df_mul(ci, sj));
            df64 sco = df_sqrt(df_add(df_mul(co, co), eps2));
            df64 sso = df_sqrt(df_add(df_mul(so, so), eps2));
            df64 r = df_scale_pow2(df_add(one, df_add(sco, sso)), 0.5f);

            df64 u = df_add(df_mul(dx, ci), df_mul(dy, si));
            df64 v = df_sub(df_mul(dy, ci), df_mul(dx, si));
            df64 w = df_add(df_mul(dx, cj), df_mul(dy, sj));
            df64 zz = df_sub(df_mul(dy, cj), df_mul(dx, sj));

            df64 au = df_abs(u), av = df_abs(v), aw = df_abs(w), az = df_abs(zz);
            df64 m = df_max(df_max(au, av), df_max(aw, az));
            df64 ov_signed = df_sub(r, m);

            df64 sp;
            if (has_lp) {
                df64 lp = lpr[idx];
                sp = df_max(df_add(lp, df_mul(rho, ov_signed)), zero);
                e_sum = df_add(e_sum, df_scale_pow2(df_mul(inv_rho, df_sub(df_mul(sp, sp), df_mul(lp, lp))), 0.25f));
                if (!df_gt(sp, zero)) continue;
            } else {
                if (!df_gt(ov_signed, zero)) continue;
                sp = df_mul(rho, ov_signed);
                e_sum = df_add(e_sum, df_scale_pow2(df_mul(inv_rho, df_mul(sp, sp)), 0.25f));
            }

            bool is_u = df_ge(au, m);
            bool is_v = (!is_u) && df_ge(av, m);
            bool is_w = (!is_u) && (!is_v) && df_ge(aw, m);
            df64 nx, ny;
            if (is_u) {
                bool pos = df_ge(u, zero);
                nx = pos ? ci : df_neg(ci);
                ny = pos ? si : df_neg(si);
            } else if (is_v) {
                bool pos = df_ge(v, zero);
                nx = pos ? df_neg(si) : si;
                ny = pos ? ci : df_neg(ci);
            } else if (is_w) {
                bool pos = df_ge(w, zero);
                nx = pos ? cj : df_neg(cj);
                ny = pos ? sj : df_neg(sj);
            } else {
                bool pos = df_ge(zz, zero);
                nx = pos ? df_neg(sj) : sj;
                ny = pos ? cj : df_neg(cj);
            }
            df64 dr_da = df_scale_pow2(df_mul(df_mul(co, so), df_sub(df_recip(sso), df_recip(sco))), 0.5f);
            df64 dm_da = (is_u || is_v) ? df_sub(df_mul(dy, nx), df_mul(dx, ny)) : zero;
            gx = df_sub(gx, df_mul(nx, sp));
            gy = df_sub(gy, df_mul(ny, sp));
            ga = df_add(ga, df_mul(df_sub(dr_da, dm_da), sp));
        }

        g_base[3 * i + 0] = gx;
        g_base[3 * i + 1] = gy;
        g_base[3 * i + 2] = ga;
    }

    // All threads done reading sh_x/y/c/s; safe to alias sh_alm for reduction scratch
    threadgroup_barrier(mem_flags::mem_threadgroup);
    df64 tot_e, tot_gL;
    tg_reduce_sum2_df64(e_sum, gL_part, simd_lane, simd_id, simd_size, num_simds,
                        sh_alm, sh_alm + 32, tot_e, tot_gL);
    if (tid == 0) {
        d_f[b] = df_add(Lv, tot_e);
        g_base[3 * n] = df_add(one, tot_gL);
    }
}

// ---------------------------------------------------------------------------
// Kernel S2-3b: Stage-2 PHR-ALM Init / Outer Multiplier Update (df64)
// Mode 1: Record initial best_v_L, best_v_p, and Adam warmup flags
// Mode 2: Outer-step PHR multiplier update + bitmask write + monotonic tracking + center z
// ---------------------------------------------------------------------------
kernel void k_stage2_alm_outer_df64(
    device df64* d_z [[buffer(0)]],
    const device short* d_nbr [[buffer(1)]],
    const device uchar* d_nbr_cnt [[buffer(2)]],
    device df64* d_lam_wx [[buffer(3)]],
    device df64* d_lam_wy [[buffer(4)]],
    device df64* d_lam_pair [[buffer(5)]],
    device uint* d_lam_mask [[buffer(6)]],
    const device df64* d_rho [[buffer(7)]],
    device df64* d_best_v_L [[buffer(8)]],
    device df64* d_best_v_p [[buffer(9)]],
    device atomic_int* d_need_adam [[buffer(10)]],
    device uchar* d_layout_adam [[buffer(11)]],
    constant AlmEvalParams& pm [[buffer(12)]],
    threadgroup df64* sh_alm [[threadgroup(0)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_size [[threads_per_simdgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]
) {
    const int b = int(b_u);
    if (b >= pm.B) return;
    const int mode = pm.mode;
    const int n = pm.n;
    const int K = pm.K;
    const int D = 3 * n + 1;

    threadgroup df64* sh_x = sh_alm;
    threadgroup df64* sh_y = sh_x + n;
    threadgroup df64* sh_c = sh_y + n;
    threadgroup df64* sh_s = sh_c + n;

    device df64* z_base = d_z + ulong(b) * ulong(D);
    const device short* nbr_base = d_nbr + ulong(b) * ulong(K) * ulong(n);
    const device uchar* cnt_base = d_nbr_cnt + ulong(b) * ulong(n);
    device df64* lwx = d_lam_wx + ulong(b) * ulong(n);
    device df64* lwy = d_lam_wy + ulong(b) * ulong(n);
    device df64* lpr = d_lam_pair + ulong(b) * ulong(K) * ulong(n);
    device uint* mask_base = d_lam_mask + ulong(b) * ulong(n);

    const df64 Lv = z_base[3 * n];
    const df64 half_L = df_scale_pow2(Lv, 0.5f);
    const df64 rho = d_rho[b];
    const df64 eps2 = df_make(1e-18f);
    const df64 zero = df_make(0.0f);
    const df64 one = df_make(1.0f);
    const df64 lam_cap = df_make(1e6f);

    df64 min_x = df_make(1e30f), max_x = df_make(-1e30f);
    df64 min_y = df_make(1e30f), max_y = df_make(-1e30f);
    for (int i = int(tid); i < n; i += int(tg_size)) {
        df64 x = z_base[3 * i + 0];
        df64 y = z_base[3 * i + 1];
        df64 a = z_base[3 * i + 2];
        df64 sn, cs;
        df_sincos(a, sn, cs);
        sh_x[i] = x;
        sh_y[i] = y;
        sh_c[i] = cs;
        sh_s[i] = sn;
        df64 h = df_scale_pow2(df_add(df_abs(cs), df_abs(sn)), 0.5f);
        min_x = df_min(min_x, df_sub(x, h));
        max_x = df_max(max_x, df_add(x, h));
        min_y = df_min(min_y, df_sub(y, h));
        max_y = df_max(max_y, df_add(y, h));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    df64 local_max_ov = zero;
    for (int i = int(tid); i < n; i += int(tg_size)) {
        df64 xi = sh_x[i], yi = sh_y[i], ci = sh_c[i], si = sh_s[i];
        if (mode == 2) {
            df64 sc = df_sqrt(df_add(df_mul(ci, ci), eps2));
            df64 ss = df_sqrt(df_add(df_mul(si, si), eps2));
            df64 h = df_scale_pow2(df_add(sc, ss), 0.5f);
            df64 vx = df_sub(df_add(df_abs(xi), h), half_L);
            df64 vy = df_sub(df_add(df_abs(yi), h), half_L);
            lwx[i] = df_min(lam_cap, df_max(zero, df_add(lwx[i], df_mul(rho, vx))));
            lwy[i] = df_min(lam_cap, df_max(zero, df_add(lwy[i], df_mul(rho, vy))));
        }

        int cnt = int(cnt_base[i]);
        uint lmask = (mode == 2) ? mask_base[i] : 0u;
        uint new_mask = 0u;
        float ci_f = ci.hi, si_f = si.hi;
        bool i_coord_safe = (fabs(xi.hi) <= 64.0f) && (fabs(yi.hi) <= 64.0f);

        for (int k = 0; k < cnt; ++k) {
            ulong idx = ulong(k) * ulong(n) + ulong(i);
            int j = int(nbr_base[idx]);
            bool has_lp = (lmask & (1u << uint(k))) != 0u;

            df64 xj = sh_x[j], yj = sh_y[j];
            if (!has_lp && s2_pair_definitely_separated_f32(
                    xi, yi, ci_f, si_f, i_coord_safe, xj, yj, sh_c[j].hi, sh_s[j].hi)) {
                continue;
            }

            df64 dx = df_sub(xi, xj);
            df64 dy = df_sub(yi, yj);
            df64 cj = sh_c[j], sj = sh_s[j];
            df64 co = df_add(df_mul(ci, cj), df_mul(si, sj));
            df64 so = df_sub(df_mul(si, cj), df_mul(ci, sj));
            df64 sco = df_sqrt(df_add(df_mul(co, co), eps2));
            df64 sso = df_sqrt(df_add(df_mul(so, so), eps2));
            df64 r = df_scale_pow2(df_add(one, df_add(sco, sso)), 0.5f);

            df64 u = df_abs(df_add(df_mul(dx, ci), df_mul(dy, si)));
            df64 v = df_abs(df_sub(df_mul(dy, ci), df_mul(dx, si)));
            df64 w = df_abs(df_add(df_mul(dx, cj), df_mul(dy, sj)));
            df64 zz = df_abs(df_sub(df_mul(dy, cj), df_mul(dx, sj)));
            df64 m = df_max(df_max(u, v), df_max(w, zz));
            df64 ov_signed = df_sub(r, m);
            if (df_gt(ov_signed, local_max_ov)) local_max_ov = ov_signed;
            if (mode == 2) {
                df64 lp_cur = has_lp ? lpr[idx] : zero;
                df64 lp_new = df_min(lam_cap, df_max(zero, df_add(lp_cur, df_mul(rho, ov_signed))));
                if (df_gt(lp_new, zero)) {
                    lpr[idx] = lp_new;
                    new_mask |= (1u << uint(k));
                }
            }
        }
        if (mode == 2) {
            mask_base[i] = new_mask;
        }
    }

    // All threads done reading sh_x/y/c/s; safe to alias sh_alm for reduction scratch
    threadgroup_barrier(mem_flags::mem_threadgroup);
    df64 gx0, gx1, gy0, gy1, dummy_min, max_ov;
    tg_reduce_minmax_df64(min_x, max_x, simd_lane, simd_id, simd_size, num_simds, sh_alm, sh_alm + 32, gx0, gx1);
    tg_reduce_minmax_df64(min_y, max_y, simd_lane, simd_id, simd_size, num_simds, sh_alm, sh_alm + 32, gy0, gy1);
    tg_reduce_minmax_df64(zero, local_max_ov, simd_lane, simd_id, simd_size, num_simds, sh_alm, sh_alm + 32, dummy_min, max_ov);

    df64 ext_cur = df_max(df_sub(gx1, gx0), df_sub(gy1, gy0));
    df64 safety_num = df_add(one, df_make(1e-12f));
    df64 est_L = df_lt(max_ov, df_make(0.4f))
        ? df_div(df_mul(ext_cur, safety_num), df_max(df_make(0.2f), df_sub(one, max_ov)))
        : df_make(1e30f);

    device df64* bv_p = d_best_v_p + ulong(b) * ulong(n) * 3UL;
    if (mode == 1) {
        if (tid == 0) {
            d_best_v_L[b] = est_L;
            bool need_a = df_gt(max_ov, df_make(0.025f));
            d_layout_adam[b] = need_a ? uchar(1) : uchar(0);
            if (need_a) {
                atomic_store_explicit(d_need_adam, 1, memory_order_relaxed);
            }
        }
        for (int i = int(tid); i < n; i += int(tg_size)) {
            bv_p[3 * i + 0] = z_base[3 * i + 0];
            bv_p[3 * i + 1] = z_base[3 * i + 1];
            bv_p[3 * i + 2] = z_base[3 * i + 2];
        }
    } else {
        bool better = df_lt(est_L, d_best_v_L[b]);
        threadgroup_barrier(mem_flags::mem_device);
        if (better) {
            if (tid == 0) d_best_v_L[b] = est_L;
            for (int i = int(tid); i < n; i += int(tg_size)) {
                bv_p[3 * i + 0] = z_base[3 * i + 0];
                bv_p[3 * i + 1] = z_base[3 * i + 1];
                bv_p[3 * i + 2] = z_base[3 * i + 2];
            }
        }
        df64 cx = df_scale_pow2(df_add(gx0, gx1), 0.5f);
        df64 cy = df_scale_pow2(df_add(gy0, gy1), 0.5f);
        for (int i = int(tid); i < n; i += int(tg_size)) {
            z_base[3 * i + 0] = df_sub(z_base[3 * i + 0], cx);
            z_base[3 * i + 1] = df_sub(z_base[3 * i + 1], cy);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel S2-4: Scale Penalty Parameter rho
// ---------------------------------------------------------------------------
kernel void k_scale_rho_df64(
    device df64* d_rho [[buffer(0)]],
    constant ScaleRhoParams& pm [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int(gid) < pm.B) {
        d_rho[gid] = df_min(df_make(5e6f), df_mul(d_rho[gid], pm.mult));
    }
}

// ---------------------------------------------------------------------------
// Kernel S2-5: Stage-2 Adam Warmup Step (df64)
// ---------------------------------------------------------------------------
kernel void k_stage2_adam_step_df64(
    device df64* d_z [[buffer(0)]],
    const device df64* d_g [[buffer(1)]],
    device df64* d_m1 [[buffer(2)]],
    device df64* d_v2 [[buffer(3)]],
    const device uchar* d_layout_adam [[buffer(4)]],
    constant Stage2AdamParams& pm [[buffer(5)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    const int b = int(b_u);
    if (b >= pm.B || d_layout_adam[b] == uchar(0)) return;
    const int n = pm.n;
    const int D = 3 * n + 1;

    const df64 beta1 = df64{0x1.b333340000000p-1f, -0x1.99999a0000000p-26f};
    const df64 one_m_b1 = df64{0x1.3333340000000p-3f, -0x1.99999a0000000p-28f};
    const df64 beta2 = df64{0x1.f5c2900000000p-1f, -0x1.47ae140000000p-26f};
    const df64 one_m_b2 = df64{0x1.47ae140000000p-6f,  0x1.eb851e0000000p-32f};
    const df64 eps = df_make(1e-12f);
    const df64 lr_L = df64{0x1.0624de0000000p-8f, -0x1.a1cac00000000p-33f};
    const df64 lr_a = df64{0x1.89374c0000000p-7f, -0x1.cac0840000000p-34f};
    const df64 lr_xy = df64{0x1.0624de0000000p-7f, -0x1.a1cac00000000p-32f};
    const df64 g_lo = df_make(-200.0f);
    const df64 g_hi = df_make(200.0f);

    device df64* z = d_z + ulong(b) * ulong(D);
    const device df64* g = d_g + ulong(b) * ulong(D);
    device df64* m1 = d_m1 + ulong(b) * ulong(D);
    device df64* v2 = d_v2 + ulong(b) * ulong(D);

    for (int j = int(tid); j < D; j += int(tg_size)) {
        df64 gj = df_min(g_hi, df_max(g_lo, g[j]));
        df64 m = df_add(df_mul(beta1, m1[j]), df_mul(one_m_b1, gj));
        df64 v = df_add(df_mul(beta2, v2[j]), df_mul(one_m_b2, df_mul(gj, gj)));
        m1[j] = m;
        v2[j] = v;
        df64 lr = (j == 3 * n) ? lr_L : (((j % 3) == 2) ? lr_a : lr_xy);
        df64 denom = df_add(df_sqrt(df_mul(v, pm.inv_bc2)), eps);
        df64 step = df_mul(df_mul(pm.scale_base, lr), df_div(m, denom));
        z[j] = df_sub(z[j], step);
    }
}

// ---------------------------------------------------------------------------
// Kernel S2-6: Compile-Time Unrolled Register L-BFGS Direction + Verlet Cap + z1/z2
// Specializations p2 (D <= 512), p6 (D <= 1536), p13 (D <= 3328) avoid stack spills
// and fuse sy_l/yy_l accumulation directly into k == 0 of Loop 1.
// ---------------------------------------------------------------------------
template <uint D_PER_THREAD>
inline void lbfgs_direction_df64_impl(
    const device df64* d_z,
    const device df64* d_g,
    const device df64* d_S,
    const device df64* d_Y,
    const device df64* d_R,
    device df64* d_dir,
    device df64* d_dg,
    device df64* d_z1,
    device df64* d_z2,
    constant LbfgsDirParams& pm,
    threadgroup df64* sh_r0,
    threadgroup df64* sh_r1,
    threadgroup df64* sh_alpha,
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
    const int D = pm.D;
    const int count = pm.count;
    const int head = pm.head;

    const device df64* z = d_z + ulong(b) * ulong(D);
    const device df64* g = d_g + ulong(b) * ulong(D);
    const device df64* S = d_S + ulong(b) * ulong(LBFGS_HIST) * ulong(D);
    const device df64* Y = d_Y + ulong(b) * ulong(LBFGS_HIST) * ulong(D);
    const device df64* R = d_R + ulong(b) * ulong(LBFGS_HIST);

    const df64 zero = df_make(0.0f);
    const df64 one = df_make(1.0f);

    df64 q_reg[D_PER_THREAD];
    df64 g2_local = zero;
    #pragma unroll
    for (uint s = 0; s < D_PER_THREAD; ++s) {
        int j = int(tid) + int(s * tg_size);
        if (j < D) {
            df64 gj = g[j];
            q_reg[s] = gj;
            g2_local = df_add(g2_local, df_mul(gj, gj));
        } else {
            q_reg[s] = zero;
        }
    }

    df64 g2_sum = tg_reduce_sum_df64(g2_local, simd_lane, simd_id, simd_size, num_simds, sh_r0);
    df64 gnorm = df_sqrt(g2_sum);

    const int m_cur = (count < int(LBFGS_HIST)) ? count : int(LBFGS_HIST);
    df64 sy_l = zero, yy_l = zero;
    bool has_last_curv = false;

    // Loop 1: Newest to oldest (skips empty/rejected slots in O(1); fuses sy_l/yy_l into k == 0)
    for (int k = 0; k < m_cur; ++k) {
        int slot = (head - 1 - k + int(LBFGS_HIST) * 4) % int(LBFGS_HIST);
        df64 r_k = R[slot];
        if (r_k.hi == 0.0f && r_k.lo == 0.0f) {
            if (tid == 0) sh_alpha[k] = zero;
            continue;
        }
        if (k == 0) has_last_curv = true;
        const device df64* s_k = S + ulong(slot) * ulong(D);
        const device df64* y_k = Y + ulong(slot) * ulong(D);
        df64 dot_local = zero;
        #pragma unroll
        for (uint s = 0; s < D_PER_THREAD; ++s) {
            int j = int(tid) + int(s * tg_size);
            if (j < D) {
                df64 sv = s_k[j];
                dot_local = df_add(dot_local, df_mul(sv, q_reg[s]));
                if (k == 0) {
                    df64 yv = y_k[j];
                    sy_l = df_add(sy_l, df_mul(sv, yv));
                    yy_l = df_add(yy_l, df_mul(yv, yv));
                }
            }
        }
        df64 dot_sum = tg_reduce_sum_df64(dot_local, simd_lane, simd_id, simd_size, num_simds, sh_r0);
        df64 a_k = df_mul(r_k, dot_sum);
        if (tid == 0) sh_alpha[k] = a_k;
        #pragma unroll
        for (uint s = 0; s < D_PER_THREAD; ++s) {
            int j = int(tid) + int(s * tg_size);
            if (j < D) {
                q_reg[s] = df_sub(q_reg[s], df_mul(a_k, y_k[j]));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    df64 gamma = one;
    if (m_cur > 0) {
        if (has_last_curv) {
            df64 sy_sum, yy_sum;
            tg_reduce_sum2_df64(sy_l, yy_l, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, sy_sum, yy_sum);
            if (df_gt(yy_sum, df_make(1e-30f))) {
                gamma = df_min(df_make(1e3f), df_max(df_make(1e-6f), df_div(sy_sum, df_max(df_make(1e-30f), yy_sum))));
            }
        }
    } else {
        df64 c005 = df64{0x1.99999a0000000p-5f, -0x1.99999a0000000p-31f};  // 0.05
        gamma = df_div(c005, df_max(one, gnorm));
    }

    #pragma unroll
    for (uint s = 0; s < D_PER_THREAD; ++s) {
        int j = int(tid) + int(s * tg_size);
        if (j < D) {
            q_reg[s] = df_mul(q_reg[s], gamma);
        }
    }

    // Loop 2: Oldest to newest
    for (int k = m_cur - 1; k >= 0; --k) {
        int slot = (head - 1 - k + int(LBFGS_HIST) * 4) % int(LBFGS_HIST);
        df64 r_k = R[slot];
        if (r_k.hi == 0.0f && r_k.lo == 0.0f) {
            continue;
        }
        const device df64* s_k = S + ulong(slot) * ulong(D);
        const device df64* y_k = Y + ulong(slot) * ulong(D);
        df64 dot_local = zero;
        #pragma unroll
        for (uint s = 0; s < D_PER_THREAD; ++s) {
            int j = int(tid) + int(s * tg_size);
            if (j < D) {
                dot_local = df_add(dot_local, df_mul(y_k[j], q_reg[s]));
            }
        }
        df64 dot_sum = tg_reduce_sum_df64(dot_local, simd_lane, simd_id, simd_size, num_simds, sh_r0);
        df64 b_k = df_mul(r_k, dot_sum);
        df64 diff = df_sub(sh_alpha[k], b_k);
        #pragma unroll
        for (uint s = 0; s < D_PER_THREAD; ++s) {
            int j = int(tid) + int(s * tg_size);
            if (j < D) {
                q_reg[s] = df_add(q_reg[s], df_mul(diff, s_k[j]));
            }
        }
    }

    // direction = -q_reg; check descent dg < -1e-20
    df64 dg_local = zero;
    #pragma unroll
    for (uint s = 0; s < D_PER_THREAD; ++s) {
        int j = int(tid) + int(s * tg_size);
        if (j < D) {
            q_reg[s] = df_neg(q_reg[s]);
            dg_local = df_add(dg_local, df_mul(q_reg[s], g[j]));
        }
    }
    df64 dg_sum = tg_reduce_sum_df64(dg_local, simd_lane, simd_id, simd_size, num_simds, sh_r0);

    if (df_ge(dg_sum, df_make(-1e-20f))) {
        df64 inv_gn = df_neg(df_recip(df_max(one, gnorm)));
        dg_local = zero;
        #pragma unroll
        for (uint s = 0; s < D_PER_THREAD; ++s) {
            int j = int(tid) + int(s * tg_size);
            if (j < D) {
                df64 gj = g[j];
                df64 sd = df_mul(gj, inv_gn);
                q_reg[s] = sd;
                dg_local = df_add(dg_local, df_mul(sd, gj));
            }
        }
        dg_sum = tg_reduce_sum_df64(dg_local, simd_lane, simd_id, simd_size, num_simds, sh_r0);
    }

    // Cap single-step coordinate displacement (j < D - 1) to 0.20
    df64 max_c_local = zero;
    #pragma unroll
    for (uint s = 0; s < D_PER_THREAD; ++s) {
        int j = int(tid) + int(s * tg_size);
        if (j + 1 < D) {
            max_c_local = df_max(max_c_local, df_abs(q_reg[s]));
        }
    }
    df64 dmin, max_comp;
    tg_reduce_minmax_df64(zero, max_c_local, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, dmin, max_comp);
    df64 c020 = df64{0x1.99999a0000000p-3f, -0x1.99999a0000000p-29f};  // 0.20
    df64 cap = df_gt(max_comp, c020) ? df_div(c020, df_max(df_make(1e-12f), max_comp)) : one;

    device df64* dir_out = d_dir + ulong(b) * ulong(D);
    device df64* z1_out = d_z1 + ulong(b) * ulong(D);
    device df64* z2_out = d_z2 + ulong(b) * ulong(D);

    #pragma unroll
    for (uint s = 0; s < D_PER_THREAD; ++s) {
        int j = int(tid) + int(s * tg_size);
        if (j < D) {
            df64 dj = df_mul(q_reg[s], cap);
            df64 zj = z[j];
            dir_out[j] = dj;
            z1_out[j] = df_add(zj, dj);
            z2_out[j] = df_add(zj, df_scale_pow2(dj, 0.25f));
        }
    }
    if (tid == 0) {
        d_dg[b] = df_mul(dg_sum, cap);
    }
}

kernel void k_lbfgs_direction_df64_p2(
    const device df64* d_z [[buffer(0)]],
    const device df64* d_g [[buffer(1)]],
    const device df64* d_S [[buffer(2)]],
    const device df64* d_Y [[buffer(3)]],
    const device df64* d_R [[buffer(4)]],
    device df64* d_dir [[buffer(5)]],
    device df64* d_dg [[buffer(6)]],
    device df64* d_z1 [[buffer(7)]],
    device df64* d_z2 [[buffer(8)]],
    constant LbfgsDirParams& pm [[buffer(9)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_size [[threads_per_simdgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]
) {
    threadgroup df64 sh_r0[32];
    threadgroup df64 sh_r1[32];
    threadgroup df64 sh_alpha[LBFGS_HIST];
    lbfgs_direction_df64_impl<2>(d_z, d_g, d_S, d_Y, d_R, d_dir, d_dg, d_z1, d_z2, pm,
                                 sh_r0, sh_r1, sh_alpha, b_u, tid, tg_size, simd_lane, simd_id, simd_size, num_simds);
}

kernel void k_lbfgs_direction_df64_p6(
    const device df64* d_z [[buffer(0)]],
    const device df64* d_g [[buffer(1)]],
    const device df64* d_S [[buffer(2)]],
    const device df64* d_Y [[buffer(3)]],
    const device df64* d_R [[buffer(4)]],
    device df64* d_dir [[buffer(5)]],
    device df64* d_dg [[buffer(6)]],
    device df64* d_z1 [[buffer(7)]],
    device df64* d_z2 [[buffer(8)]],
    constant LbfgsDirParams& pm [[buffer(9)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_size [[threads_per_simdgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]
) {
    threadgroup df64 sh_r0[32];
    threadgroup df64 sh_r1[32];
    threadgroup df64 sh_alpha[LBFGS_HIST];
    lbfgs_direction_df64_impl<6>(d_z, d_g, d_S, d_Y, d_R, d_dir, d_dg, d_z1, d_z2, pm,
                                 sh_r0, sh_r1, sh_alpha, b_u, tid, tg_size, simd_lane, simd_id, simd_size, num_simds);
}

kernel void k_lbfgs_direction_df64_p13(
    const device df64* d_z [[buffer(0)]],
    const device df64* d_g [[buffer(1)]],
    const device df64* d_S [[buffer(2)]],
    const device df64* d_Y [[buffer(3)]],
    const device df64* d_R [[buffer(4)]],
    device df64* d_dir [[buffer(5)]],
    device df64* d_dg [[buffer(6)]],
    device df64* d_z1 [[buffer(7)]],
    device df64* d_z2 [[buffer(8)]],
    constant LbfgsDirParams& pm [[buffer(9)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_size [[threads_per_simdgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]
) {
    threadgroup df64 sh_r0[32];
    threadgroup df64 sh_r1[32];
    threadgroup df64 sh_alpha[LBFGS_HIST];
    lbfgs_direction_df64_impl<13>(d_z, d_g, d_S, d_Y, d_R, d_dir, d_dg, d_z1, d_z2, pm,
                                  sh_r0, sh_r1, sh_alpha, b_u, tid, tg_size, simd_lane, simd_id, simd_size, num_simds);
}

// ---------------------------------------------------------------------------
// Kernel S2-7: Branchless 2-Point Armijo Selection + L-BFGS History Update
// ---------------------------------------------------------------------------
kernel void k_lbfgs_accept_df64(
    device df64* d_z [[buffer(0)]],
    device df64* d_f [[buffer(1)]],
    device df64* d_g [[buffer(2)]],
    const device df64* d_dg [[buffer(3)]],
    const device df64* d_z1 [[buffer(4)]],
    const device df64* d_f1 [[buffer(5)]],
    const device df64* d_g1 [[buffer(6)]],
    const device df64* d_z2 [[buffer(7)]],
    const device df64* d_f2 [[buffer(8)]],
    const device df64* d_g2 [[buffer(9)]],
    device df64* d_S [[buffer(10)]],
    device df64* d_Y [[buffer(11)]],
    device df64* d_R [[buffer(12)]],
    constant LbfgsAcceptParams& pm [[buffer(13)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_size [[threads_per_simdgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]
) {
    threadgroup df64 sh_r0[32];

    const int b = int(b_u);
    if (b >= pm.B) return;
    const int D = pm.D;
    const int head = pm.head;

    const df64 zero = df_make(0.0f);
    df64 f0 = d_f[b];
    df64 dg = d_dg[b];
    df64 f1 = d_f1[b];

    df64 c1e4 = df64{0x1.a36e2e0000000p-14f, 0x1.6388660000000p-39f};
    df64 c25e5 = df64{0x1.a36e2e0000000p-16f, 0x1.6388660000000p-41f};
    bool ok1 = df_isfinite(f1) && df_le(f1, df_add(f0, df_mul(c1e4, dg)));
    df64 f2 = ok1 ? f1 : d_f2[b];
    bool ok2 = (!ok1) && df_isfinite(f2) && df_le(f2, df_add(f0, df_mul(c25e5, dg)));
    if (!ok1 && !ok2) {
        if (tid == 0) {
            d_R[ulong(b) * ulong(LBFGS_HIST) + ulong(head)] = zero;
        }
        return;
    }

    device df64* z = d_z + ulong(b) * ulong(D);
    device df64* g = d_g + ulong(b) * ulong(D);
    const device df64* zn = ok1 ? (d_z1 + ulong(b) * ulong(D)) : (d_z2 + ulong(b) * ulong(D));
    const device df64* gn = ok1 ? (d_g1 + ulong(b) * ulong(D)) : (d_g2 + ulong(b) * ulong(D));

    df64 sy_local = zero;
    for (int j = int(tid); j < D; j += int(tg_size)) {
        df64 dz = df_sub(zn[j], z[j]);
        df64 dg_v = df_sub(gn[j], g[j]);
        sy_local = df_add(sy_local, df_mul(dz, dg_v));
    }
    df64 sy_sum = tg_reduce_sum_df64(sy_local, simd_lane, simd_id, simd_size, num_simds, sh_r0);
    bool valid_curv = df_gt(sy_sum, df_make(1e-18f));

    if (valid_curv) {
        device df64* S_slot = d_S + (ulong(b) * ulong(LBFGS_HIST) + ulong(head)) * ulong(D);
        device df64* Y_slot = d_Y + (ulong(b) * ulong(LBFGS_HIST) + ulong(head)) * ulong(D);
        for (int j = int(tid); j < D; j += int(tg_size)) {
            df64 zj_new = zn[j];
            df64 gj_new = gn[j];
            S_slot[j] = df_sub(zj_new, z[j]);
            Y_slot[j] = df_sub(gj_new, g[j]);
            z[j] = zj_new;
            g[j] = gj_new;
        }
    } else {
        for (int j = int(tid); j < D; j += int(tg_size)) {
            z[j] = zn[j];
            g[j] = gn[j];
        }
    }
    if (tid == 0) {
        d_R[ulong(b) * ulong(LBFGS_HIST) + ulong(head)] =
            valid_curv ? df_recip(df_max(df_make(1e-30f), sy_sum)) : zero;
        d_f[b] = ok1 ? f1 : f2;
    }
}
