#include <metal_stdlib>
using namespace metal;

constant uint BLOCK_THREADS = 256;
constant uint MAX_K_NBR = 32;
constant uint LBFGS_HIST = 8;
constant uint MAX_D_PER_THREAD = 13;  // 256 * 13 = 3328 >= 3*1024 + 1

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

inline df64 df_add(df64 a, df64 b) {
    df64 s = two_sum(a.hi, b.hi);
    df64 t = two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = quick_two_sum(s.hi, s.lo);
    s.lo += t.lo;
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

inline df64 df_div(df64 a, df64 b) {
    float q1 = a.hi / b.hi;
    df64 r = df_sub(a, df_mul_f(b, q1));
    float q2 = r.hi / b.hi;
    df64 r2 = df_sub(r, df_mul_f(b, q2));
    float q3 = r2.hi / b.hi;
    df64 q = quick_two_sum(q1, q2);
    return df_add(q, df_make(q3));
}

inline df64 df_recip(df64 b) {
    return df_div(df_make(1.0f), b);
}

inline df64 df_sqrt(df64 a) {
    if (a.hi <= 0.0f) return df_make(0.0f);
    float s0 = sqrt(a.hi);
    df64 rem = df_sub(a, two_prod(s0, s0));
    float corr = rem.hi / (2.0f * s0);
    return quick_two_sum(s0, corr);
}

// Full ~48-bit accurate sincos via 3-part PI/2 range reduction + degree-15/16 Taylor series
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

    // sin(r) = r * (1 + r2*(S1 + r2*(S2 + ... + r2*S7)))
    df64 sp = df64{-0x1.ae7f3e0000000p-41f, -0x1.ccee080000000p-67f};  // -1/15!
    sp = df_add(df64{ 0x1.6124620000000p-33f, -0x1.8af25e0000000p-58f}, df_mul(r2, sp));  // +1/13!
    sp = df_add(df64{-0x1.ae64560000000p-26f, -0x1.fd51380000000p-52f}, df_mul(r2, sp));  // -1/11!
    sp = df_add(df64{ 0x1.71de3a0000000p-19f,  0x1.55b1cc0000000p-45f}, df_mul(r2, sp));  // +1/9!
    sp = df_add(df64{-0x1.a01a020000000p-13f,  0x1.7f97fa0000000p-39f}, df_mul(r2, sp));  // -1/7!
    sp = df_add(df64{ 0x1.1111120000000p-7f,  -0x1.ddddde0000000p-32f}, df_mul(r2, sp));  // +1/5!
    sp = df_add(df64{-0x1.5555560000000p-3f,   0x1.5555560000000p-28f}, df_mul(r2, sp));  // -1/3!
    df64 sr = df_add(r, df_mul(r, df_mul(r2, sp)));

    // cos(r) = 1 + r2*(C1 + r2*(C2 + ... + r2*C8))
    df64 cp = df64{ 0x1.ae7f3e0000000p-45f,  0.0f};                                        // +1/16!
    cp = df_add(df64{-0x1.93974a0000000p-37f, -0x1.180f940000000p-62f}, df_mul(r2, cp));  // -1/14!
    cp = df_add(df64{ 0x1.1eed8e0000000p-29f,  0x1.ff1b120000000p-54f}, df_mul(r2, cp));  // +1/12!
    cp = df_add(df64{-0x1.27e4fc0000000p-22f,  0x1.10ec140000000p-47f}, df_mul(r2, cp));  // -1/10!
    cp = df_add(df64{ 0x1.a01a020000000p-16f, -0x1.7f97fa0000000p-42f}, df_mul(r2, cp));  // +1/8!
    cp = df_add(df64{-0x1.6c16c20000000p-10f,  0x1.27d27e0000000p-35f}, df_mul(r2, cp));  // -1/6!
    cp = df_add(df64{ 0x1.5555560000000p-5f,  -0x1.5555560000000p-30f}, df_mul(r2, cp));  // +1/4!
    cp = df_add(df64{-0x1.0000000000000p-1f,   0.0f},                   df_mul(r2, cp));  // -1/2!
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
// SIMD-Accelerated Threadgroup Reductions (df64)
// ---------------------------------------------------------------------------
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
// Kernel S2-0: Verlet Neighbor Builder reading df64 positions (uses .hi)
// ---------------------------------------------------------------------------
kernel void k_build_verlet_neighbors_df64(
    const device df64* d_p [[buffer(0)]],
    device short* d_nbr [[buffer(1)]],
    constant VerletDf64Params& pm [[buffer(2)]],
    threadgroup float* sh_xy_buf [[threadgroup(0)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    const int b = int(b_u);
    const int n = pm.n;
    const int K = pm.K;
    if (b >= pm.B || K <= 0) return;

    threadgroup float* sh_x = sh_xy_buf;
    threadgroup float* sh_y = sh_xy_buf + n;

    const device df64* p_base = d_p + ulong(b) * ulong(pm.stride_elems);
    for (int i = int(tid); i < n; i += int(tg_size)) {
        sh_x[i] = p_base[3 * i + 0].hi;
        sh_y[i] = p_base[3 * i + 1].hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device short* nbr_base = d_nbr + ulong(b) * ulong(K) * ulong(n);

    if (n <= K + 1) {
        for (int i = int(tid); i < n; i += int(tg_size)) {
            int slot = 0;
            for (int j = 0; j < n; ++j) {
                if (j != i && slot < K) {
                    nbr_base[ulong(slot) * ulong(n) + ulong(i)] = short(j);
                    ++slot;
                }
            }
        }
        return;
    }

    float best_d2[MAX_K_NBR];
    short best_j[MAX_K_NBR];

    for (int i = int(tid); i < n; i += int(tg_size)) {
        float xi = sh_x[i];
        float yi = sh_y[i];
        for (int k = 0; k < K; ++k) {
            best_d2[k] = 1e30f;
            best_j[k] = 0;
        }
        int worst_k = 0;
        float worst_d2 = 1e30f;

        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            float dx = xi - sh_x[j];
            float dy = yi - sh_y[j];
            float d2 = dx * dx + dy * dy;
            if (d2 < worst_d2) {
                best_d2[worst_k] = d2;
                best_j[worst_k] = short(j);
                worst_d2 = best_d2[0];
                worst_k = 0;
                for (int k = 1; k < K; ++k) {
                    if (best_d2[k] > worst_d2) {
                        worst_d2 = best_d2[k];
                        worst_k = k;
                    }
                }
            }
        }
        for (int k = 0; k < K; ++k) {
            nbr_base[ulong(k) * ulong(n) + ulong(i)] = best_j[k];
        }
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
// Kernel S2-2: Carry Pair Multipliers Across Verlet Rebuilds
// ---------------------------------------------------------------------------
kernel void k_carry_pair_multipliers_df64(
    const device short* old_nbr [[buffer(0)]],
    const device df64* old_lam [[buffer(1)]],
    const device short* new_nbr [[buffer(2)]],
    device df64* new_lam [[buffer(3)]],
    constant CarryParams& pm [[buffer(4)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    const int b = int(b_u);
    const int n = pm.n;
    const int K = pm.K;
    if (b >= pm.B || K <= 0) return;

    const device short* on_base = old_nbr + ulong(b) * ulong(K) * ulong(n);
    const device df64* ol_base = old_lam + ulong(b) * ulong(K) * ulong(n);
    const device short* nn_base = new_nbr + ulong(b) * ulong(K) * ulong(n);
    device df64* nl_base = new_lam + ulong(b) * ulong(K) * ulong(n);

    short r_old_j[MAX_K_NBR];
    df64 r_old_l[MAX_K_NBR];

    for (int i = int(tid); i < n; i += int(tg_size)) {
        for (int m = 0; m < K; ++m) {
            ulong idx = ulong(m) * ulong(n) + ulong(i);
            r_old_j[m] = on_base[idx];
            r_old_l[m] = ol_base[idx];
        }
        for (int k = 0; k < K; ++k) {
            ulong idx = ulong(k) * ulong(n) + ulong(i);
            short target_j = nn_base[idx];
            df64 carried = df_make(0.0f);
            for (int m = 0; m < K; ++m) {
                if (r_old_j[m] == target_j) {
                    carried = r_old_l[m];
                    break;
                }
            }
            nl_base[idx] = carried;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel S2-3: Stage-2 PHR-ALM Eval / Init / Outer Update (df64)
// Mode 0: Evaluate (f, g)
// Mode 1: Record initial best_v_L, best_v_p, and Adam warmup flags
// Mode 2: Outer-step PHR multiplier update + monotonic tracking + center z
// ---------------------------------------------------------------------------
kernel void k_stage2_phr_alm_eval_df64(
    device df64* d_z [[buffer(0)]],
    const device short* d_nbr [[buffer(1)]],
    device df64* d_lam_wx [[buffer(2)]],
    device df64* d_lam_wy [[buffer(3)]],
    device df64* d_lam_pair [[buffer(4)]],
    const device df64* d_rho [[buffer(5)]],
    device df64* d_f [[buffer(6)]],
    device df64* d_g [[buffer(7)]],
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
    const int n = pm.n;
    const int K = pm.K;
    const int mode = pm.mode;
    const int D = 3 * n + 1;

    threadgroup df64* sh_x = sh_alm;
    threadgroup df64* sh_y = sh_x + n;
    threadgroup df64* sh_c = sh_y + n;
    threadgroup df64* sh_s = sh_c + n;

    device df64* z_base = d_z + ulong(b) * ulong(D);
    const device short* nbr_base = d_nbr + ulong(b) * ulong(K) * ulong(n);
    device df64* lwx = d_lam_wx + ulong(b) * ulong(n);
    device df64* lwy = d_lam_wy + ulong(b) * ulong(n);
    device df64* lpr = d_lam_pair + ulong(b) * ulong(K) * ulong(n);

    const df64 Lv = z_base[3 * n];
    const df64 half_L = df_scale_pow2(Lv, 0.5f);
    const df64 rho = d_rho[b];
    const df64 inv_rho = df_recip(rho);
    const df64 eps2 = df_make(1e-18f);
    const df64 zero = df_make(0.0f);
    const df64 one = df_make(1.0f);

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
        if (mode != 0) {
            df64 h = df_scale_pow2(df_add(df_abs(cs), df_abs(sn)), 0.5f);
            min_x = df_min(min_x, df_sub(x, h));
            max_x = df_max(max_x, df_add(x, h));
            min_y = df_min(min_y, df_sub(y, h));
            max_y = df_max(max_y, df_add(y, h));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (mode == 0) {
        device df64* g_base = d_g + ulong(b) * ulong(D);
        df64 e_sum = zero;
        df64 gL_part = zero;

        for (int i = int(tid); i < n; i += int(tg_size)) {
            df64 xi = sh_x[i], yi = sh_y[i], ci = sh_c[i], si = sh_s[i];
            df64 sc = df_sqrt(df_add(df_mul(ci, ci), eps2));
            df64 ss = df_sqrt(df_add(df_mul(si, si), eps2));
            df64 h = df_scale_pow2(df_add(sc, ss), 0.5f);
            df64 dh_da = df_scale_pow2(df_mul(df_mul(ci, si), df_sub(df_recip(ss), df_recip(sc))), 0.5f);

            df64 vx = df_sub(df_add(df_abs(xi), h), half_L);
            df64 vy = df_sub(df_add(df_abs(yi), h), half_L);
            df64 lw_x = lwx[i], lw_y = lwy[i];
            df64 sx = df_max(df_add(lw_x, df_mul(rho, vx)), zero);
            df64 sy = df_max(df_add(lw_y, df_mul(rho, vy)), zero);

            df64 wx_term = df_sub(df_mul(sx, sx), df_mul(lw_x, lw_x));
            df64 wy_term = df_sub(df_mul(sy, sy), df_mul(lw_y, lw_y));
            e_sum = df_add(e_sum, df_scale_pow2(df_mul(inv_rho, df_add(wx_term, wy_term)), 0.5f));

            df64 gx = df_gt(xi, zero) ? sx : (df_lt(xi, zero) ? df_neg(sx) : zero);
            df64 gy = df_gt(yi, zero) ? sy : (df_lt(yi, zero) ? df_neg(sy) : zero);
            df64 sxy = df_add(sx, sy);
            df64 ga = df_mul(sxy, dh_da);
            gL_part = df_sub(gL_part, df_scale_pow2(sxy, 0.5f));

            for (int k = 0; k < K; ++k) {
                ulong idx = ulong(k) * ulong(n) + ulong(i);
                int j = int(nbr_base[idx]);
                df64 lp = lpr[idx];

                // Exact early-out: if lp == 0 and d^2 > 2.05, ov_signed < -0.01 so sp == 0 (bit-identical)
                float dx_f = xi.hi - sh_x[j].hi;
                float dy_f = yi.hi - sh_y[j].hi;
                if (lp.hi == 0.0f && lp.lo == 0.0f && (dx_f * dx_f + dy_f * dy_f) > 2.05f) continue;

                df64 dx = df_sub(xi, sh_x[j]);
                df64 dy = df_sub(yi, sh_y[j]);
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

                df64 sp = df_max(df_add(lp, df_mul(rho, ov_signed)), zero);
                e_sum = df_add(e_sum, df_scale_pow2(df_mul(inv_rho, df_sub(df_mul(sp, sp), df_mul(lp, lp))), 0.25f));
                if (df_gt(sp, zero)) {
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
        return;
    }

    // Mode 1 (initial Verlet quality) or Mode 2 (outer multiplier update + tracking + center)
    const df64 lam_cap = df_make(1e6f);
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

        for (int k = 0; k < K; ++k) {
            ulong idx = ulong(k) * ulong(n) + ulong(i);
            int j = int(nbr_base[idx]);
            df64 lp_cur = lpr[idx];
            float dx_f = xi.hi - sh_x[j].hi;
            float dy_f = yi.hi - sh_y[j].hi;
            if (lp_cur.hi == 0.0f && lp_cur.lo == 0.0f && (dx_f * dx_f + dy_f * dy_f) > 2.05f) continue;

            df64 dx = df_sub(xi, sh_x[j]);
            df64 dy = df_sub(yi, sh_y[j]);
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
                lpr[idx] = df_min(lam_cap, df_max(zero, df_add(lp_cur, df_mul(rho, ov_signed))));
            }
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

    // Exact df64 constants for 0.85, 0.15, 0.98, 0.02, 0.004, 0.012, 0.008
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
// Kernel S2-6: Per-Layout Two-Loop L-BFGS Direction + Verlet Cap + z1/z2
// ---------------------------------------------------------------------------
kernel void k_lbfgs_direction_df64(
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

    df64 q_reg[MAX_D_PER_THREAD];
    df64 g2_local = zero;
    uint s = 0;
    for (int j = int(tid); j < D; j += int(tg_size), ++s) {
        df64 gj = g[j];
        q_reg[s] = gj;
        g2_local = df_add(g2_local, df_mul(gj, gj));
    }

    df64 g2_sum, dummy;
    tg_reduce_sum2_df64(g2_local, zero, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, g2_sum, dummy);
    df64 gnorm = df_sqrt(g2_sum);

    const int m_cur = (count < int(LBFGS_HIST)) ? count : int(LBFGS_HIST);

    // Loop 1: Newest to oldest
    for (int k = 0; k < m_cur; ++k) {
        int slot = (head - 1 - k + int(LBFGS_HIST) * 4) % int(LBFGS_HIST);
        const device df64* s_k = S + ulong(slot) * ulong(D);
        const device df64* y_k = Y + ulong(slot) * ulong(D);
        df64 dot_local = zero;
        s = 0;
        for (int j = int(tid); j < D; j += int(tg_size), ++s) {
            dot_local = df_add(dot_local, df_mul(s_k[j], q_reg[s]));
        }
        df64 dot_sum, d2;
        tg_reduce_sum2_df64(dot_local, zero, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, dot_sum, d2);
        df64 a_k = df_mul(R[slot], dot_sum);
        if (tid == 0) sh_alpha[k] = a_k;
        s = 0;
        for (int j = int(tid); j < D; j += int(tg_size), ++s) {
            q_reg[s] = df_sub(q_reg[s], df_mul(a_k, y_k[j]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    df64 gamma = one;
    if (m_cur > 0) {
        int last = (head - 1 + int(LBFGS_HIST) * 4) % int(LBFGS_HIST);
        const device df64* s_l = S + ulong(last) * ulong(D);
        const device df64* y_l = Y + ulong(last) * ulong(D);
        df64 sy_l = zero, yy_l = zero;
        for (int j = int(tid); j < D; j += int(tg_size)) {
            df64 yv = y_l[j];
            sy_l = df_add(sy_l, df_mul(s_l[j], yv));
            yy_l = df_add(yy_l, df_mul(yv, yv));
        }
        df64 sy_sum, yy_sum;
        tg_reduce_sum2_df64(sy_l, yy_l, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, sy_sum, yy_sum);
        if (df_gt(yy_sum, df_make(1e-30f))) {
            gamma = df_min(df_make(1e3f), df_max(df_make(1e-6f), df_div(sy_sum, df_max(df_make(1e-30f), yy_sum))));
        }
    } else {
        df64 c005 = df64{0x1.99999a0000000p-5f, -0x1.99999a0000000p-31f};  // 0.05
        gamma = df_div(c005, df_max(one, gnorm));
    }

    s = 0;
    for (int j = int(tid); j < D; j += int(tg_size), ++s) {
        q_reg[s] = df_mul(q_reg[s], gamma);
    }

    // Loop 2: Oldest to newest
    for (int k = m_cur - 1; k >= 0; --k) {
        int slot = (head - 1 - k + int(LBFGS_HIST) * 4) % int(LBFGS_HIST);
        const device df64* s_k = S + ulong(slot) * ulong(D);
        const device df64* y_k = Y + ulong(slot) * ulong(D);
        df64 dot_local = zero;
        s = 0;
        for (int j = int(tid); j < D; j += int(tg_size), ++s) {
            dot_local = df_add(dot_local, df_mul(y_k[j], q_reg[s]));
        }
        df64 dot_sum, d2;
        tg_reduce_sum2_df64(dot_local, zero, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, dot_sum, d2);
        df64 b_k = df_mul(R[slot], dot_sum);
        df64 diff = df_sub(sh_alpha[k], b_k);
        s = 0;
        for (int j = int(tid); j < D; j += int(tg_size), ++s) {
            q_reg[s] = df_add(q_reg[s], df_mul(diff, s_k[j]));
        }
    }

    // direction = -q_reg; check descent dg < -1e-20
    df64 dg_local = zero;
    s = 0;
    for (int j = int(tid); j < D; j += int(tg_size), ++s) {
        q_reg[s] = df_neg(q_reg[s]);
        dg_local = df_add(dg_local, df_mul(q_reg[s], g[j]));
    }
    df64 dg_sum, d3;
    tg_reduce_sum2_df64(dg_local, zero, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, dg_sum, d3);

    if (df_ge(dg_sum, df_make(-1e-20f))) {
        df64 inv_gn = df_neg(df_recip(df_max(one, gnorm)));
        dg_local = zero;
        s = 0;
        for (int j = int(tid); j < D; j += int(tg_size), ++s) {
            df64 sd = df_mul(g[j], inv_gn);
            q_reg[s] = sd;
            dg_local = df_add(dg_local, df_mul(sd, g[j]));
        }
        tg_reduce_sum2_df64(dg_local, zero, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, dg_sum, d3);
    }

    // Cap single-step coordinate displacement (j < D - 1) to 0.20
    df64 max_c_local = zero;
    s = 0;
    for (int j = int(tid); j < D; j += int(tg_size), ++s) {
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

    s = 0;
    for (int j = int(tid); j < D; j += int(tg_size), ++s) {
        df64 dj = df_mul(q_reg[s], cap);
        df64 zj = z[j];
        dir_out[j] = dj;
        z1_out[j] = df_add(zj, dj);
        z2_out[j] = df_add(zj, df_scale_pow2(dj, 0.25f));
    }
    if (tid == 0) {
        d_dg[b] = df_mul(dg_sum, cap);
    }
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
    threadgroup df64 sh_r1[32];

    const int b = int(b_u);
    if (b >= pm.B) return;
    const int D = pm.D;
    const int head = pm.head;

    const df64 zero = df_make(0.0f);
    df64 f0 = d_f[b];
    df64 dg = d_dg[b];
    df64 f1 = d_f1[b];
    df64 f2 = d_f2[b];

    df64 c1e4 = df64{0x1.a36e2e0000000p-14f, 0x1.6388660000000p-39f};
    df64 c25e5 = df64{0x1.a36e2e0000000p-16f, 0x1.6388660000000p-41f};
    bool ok1 = df_isfinite(f1) && df_le(f1, df_add(f0, df_mul(c1e4, dg)));
    bool ok2 = (!ok1) && df_isfinite(f2) && df_le(f2, df_add(f0, df_mul(c25e5, dg)));
    bool accepted = ok1 || ok2;

    device df64* z = d_z + ulong(b) * ulong(D);
    device df64* g = d_g + ulong(b) * ulong(D);
    const device df64* zn = ok1 ? (d_z1 + ulong(b) * ulong(D))
                                : (ok2 ? (d_z2 + ulong(b) * ulong(D)) : z);
    const device df64* gn = ok1 ? (d_g1 + ulong(b) * ulong(D))
                                : (ok2 ? (d_g2 + ulong(b) * ulong(D)) : g);

    df64 sy_local = zero;
    if (accepted) {
        for (int j = int(tid); j < D; j += int(tg_size)) {
            df64 dz = df_sub(zn[j], z[j]);
            df64 dg_v = df_sub(gn[j], g[j]);
            sy_local = df_add(sy_local, df_mul(dz, dg_v));
        }
    }
    df64 sy_sum, dummy;
    tg_reduce_sum2_df64(sy_local, zero, simd_lane, simd_id, simd_size, num_simds, sh_r0, sh_r1, sy_sum, dummy);
    bool valid_curv = accepted && df_gt(sy_sum, df_make(1e-18f));

    device df64* S_slot = d_S + (ulong(b) * ulong(LBFGS_HIST) + ulong(head)) * ulong(D);
    device df64* Y_slot = d_Y + (ulong(b) * ulong(LBFGS_HIST) + ulong(head)) * ulong(D);

    for (int j = int(tid); j < D; j += int(tg_size)) {
        if (valid_curv) {
            S_slot[j] = df_sub(zn[j], z[j]);
            Y_slot[j] = df_sub(gn[j], g[j]);
        } else {
            S_slot[j] = zero;
            Y_slot[j] = zero;
        }
        if (accepted) {
            z[j] = zn[j];
            g[j] = gn[j];
        }
    }
    if (tid == 0) {
        d_R[ulong(b) * ulong(LBFGS_HIST) + ulong(head)] =
            valid_curv ? df_recip(df_max(df_make(1e-30f), sy_sum)) : zero;
        if (ok1) d_f[b] = f1;
        else if (ok2) d_f[b] = f2;
    }
}
