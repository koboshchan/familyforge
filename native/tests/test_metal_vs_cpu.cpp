#include "ff_cert.hpp"
#include "ff_close_cpu.hpp"
#include "ff_cuda.hpp"
#include "ff_families.hpp"
#include "ff_geometry.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#define FF_CHECK(cond)                                                                             \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FF_CHECK FAILED] %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            std::fflush(stderr);                                                                   \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

using namespace ff;

// ---------------------------------------------------------------------------
// Exact Pure-C++ Reference Implementations of CUDA Stage 1 (FP32) & Stage 2 (IEEE-754 FP64)
// Used for bit/numerical parity verification and CPU-vs-Metal benchmarking.
// ---------------------------------------------------------------------------
inline uint64_t ref_splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline float ref_rand_uniform01(uint64_t& st) {
    uint32_t u = static_cast<uint32_t>(ref_splitmix64(st) >> 40);
    return (static_cast<float>(u) + 0.5f) * (1.0f / 16777216.0f);
}

inline std::pair<float, float> ref_rand_normal2(uint64_t& st) {
    float u1 = std::max(1e-7f, ref_rand_uniform01(st));
    float u2 = ref_rand_uniform01(st);
    float r = std::sqrt(-2.0f * std::log(u1));
    float ang = 6.283185307179586f * u2;
    return {r * std::cos(ang), r * std::sin(ang)};
}

template <typename Fn>
void run_parallel_cpu(int B, int num_threads, Fn&& fn) {
    int nt = std::clamp(num_threads, 1, std::max(1, B));
    if (nt <= 1) {
        for (int b = 0; b < B; ++b) fn(b);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(nt - 1);
    int chunk = (B + nt - 1) / nt;
    for (int t = 1; t < nt; ++t) {
        int lo = t * chunk;
        int hi = std::min(B, lo + chunk);
        if (lo >= hi) break;
        workers.emplace_back([&, lo, hi]() {
            for (int b = lo; b < hi; ++b) fn(b);
        });
    }
    int hi0 = std::min(B, chunk);
    for (int b = 0; b < hi0; ++b) fn(b);
    for (auto& w : workers) w.join();
}

template <typename T>
void build_verlet_one(const T* p_base, int n, int K, std::vector<int16_t>& nbr) {
    nbr.resize(static_cast<size_t>(K) * n);
    if (K <= 0) return;
    if (n <= K + 1) {
        for (int i = 0; i < n; ++i) {
            int slot = 0;
            for (int j = 0; j < n; ++j) {
                if (j != i && slot < K) {
                    nbr[static_cast<size_t>(slot) * n + i] = static_cast<int16_t>(j);
                    ++slot;
                }
            }
        }
        return;
    }
    std::vector<float> px(n), py(n);
    for (int i = 0; i < n; ++i) {
        px[i] = static_cast<float>(p_base[3 * i + 0]);
        py[i] = static_cast<float>(p_base[3 * i + 1]);
    }
    float best_d2[32];
    int16_t best_j[32];
    for (int i = 0; i < n; ++i) {
        float xi = px[i], yi = py[i];
        for (int k = 0; k < K; ++k) { best_d2[k] = 1e30f; best_j[k] = 0; }
        int worst_k = 0;
        float worst_d2 = 1e30f;
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            float dx = xi - px[j], dy = yi - py[j];
            float d2 = dx * dx + dy * dy;
            if (d2 < worst_d2) {
                best_d2[worst_k] = d2;
                best_j[worst_k] = static_cast<int16_t>(j);
                worst_d2 = best_d2[0];
                worst_k = 0;
                for (int k = 1; k < K; ++k) {
                    if (best_d2[k] > worst_d2) { worst_d2 = best_d2[k]; worst_k = k; }
                }
            }
        }
        for (int k = 0; k < K; ++k) nbr[static_cast<size_t>(k) * n + i] = best_j[k];
    }
}

struct RefVerified {
    Layout p;
    double L_inf = 1e300;
    double min_gap = 0.0;
};

RefVerified exact_verify_f64(const Layout& p_in, double safety, bool keep_tight_for_stage2) {
    const int n = static_cast<int>(p_in.size());
    std::vector<double> cs(n), sn(n);
    double gx0 = 1e300, gx1 = -1e300, gy0 = 1e300, gy1 = -1e300;
    for (int i = 0; i < n; ++i) {
        cs[i] = std::cos(p_in[i].a);
        sn[i] = std::sin(p_in[i].a);
        double h = 0.5 * (std::abs(cs[i]) + std::abs(sn[i]));
        gx0 = std::min(gx0, p_in[i].x - h);
        gx1 = std::max(gx1, p_in[i].x + h);
        gy0 = std::min(gy0, p_in[i].y - h);
        gy1 = std::max(gy1, p_in[i].y + h);
    }
    double cx = 0.5 * (gx0 + gx1), cy = 0.5 * (gy0 + gy1);
    Layout c(n);
    for (int i = 0; i < n; ++i) c[i] = {p_in[i].x - cx, p_in[i].y - cy, p_in[i].a};

    constexpr double cutoff = 1.4142135623730951 + 1e-5;
    constexpr double cutoff_sq = cutoff * cutoff;
    double min_gap = 1e300;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            double dx = c[i].x - c[j].x, dy = c[i].y - c[j].y;
            if (dx * dx + dy * dy < cutoff_sq) {
                double co = cs[i] * cs[j] + sn[i] * sn[j];
                double so = sn[i] * cs[j] - cs[i] * sn[j];
                double r = 0.5 * (1.0 + std::abs(co) + std::abs(so));
                double u = std::abs(dx * cs[i] + dy * sn[i]);
                double v = std::abs(-dx * sn[i] + dy * cs[i]);
                double w = std::abs(dx * cs[j] + dy * sn[j]);
                double zz = std::abs(-dx * sn[j] + dy * cs[j]);
                double m = std::max(std::max(u, v), std::max(w, zz));
                min_gap = std::min(min_gap, m - r);
            }
        }
    }
    if (min_gap > 1e200) min_gap = 0.0;
    double scale = (min_gap < safety) ? ((1.0 + safety) / std::max(1e-6, 1.0 + min_gap)) : 1.0;
    double out_scale = (keep_tight_for_stage2 && min_gap >= -0.045) ? 1.0 : scale;

    double ix0 = 1e300, ix1 = -1e300, iy0 = 1e300, iy1 = -1e300;
    RefVerified out;
    out.p.resize(n);
    for (int i = 0; i < n; ++i) {
        double h = 0.5 * (std::abs(cs[i]) + std::abs(sn[i]));
        double sx = c[i].x * scale, sy = c[i].y * scale;
        ix0 = std::min(ix0, sx - h); ix1 = std::max(ix1, sx + h);
        iy0 = std::min(iy0, sy - h); iy1 = std::max(iy1, sy + h);
        out.p[i] = {c[i].x * out_scale, c[i].y * out_scale, p_in[i].a};
    }
    out.L_inf = (min_gap > -0.5) ? std::max(ix1 - ix0, iy1 - iy0) : 1e300;
    out.min_gap = min_gap;
    return out;
}

Stage1CudaOutput relax_stage1_cpu_ref(
    const std::vector<Layout>& seed_pack,
    double L_ref,
    const CudaGPUProfile& profile,
    int target_B,
    int top_k,
    uint64_t fanout_seed,
    int num_threads,
    const std::vector<double>& target_deltas = {0.00015, 0.0006, 0.0020, 0.0055, 0.0130}
) {
    const int K_seeds = static_cast<int>(seed_pack.size());
    const int n = static_cast<int>(seed_pack[0].size());
    const int B = (target_B > 0) ? target_B : std::max(K_seeds, profile.stage1_batch);
    const int K = std::min(32, std::min(profile.k_neighbors, std::max(0, n - 1)));
    const int steps = std::max(1, profile.stage1_steps);
    const int ramp_steps = std::max(1, static_cast<int>(0.45 * steps));
    const float L_lb = static_cast<float>(std::sqrt(static_cast<double>(n)) + 1e-5);
    std::vector<float> deltas;
    for (double d : target_deltas) deltas.push_back(static_cast<float>(d));

    std::vector<std::vector<float>> all_p(B, std::vector<float>(3 * n));
    std::vector<float> h_eng(B), h_mv(B), h_ext(B);

    auto t0 = std::chrono::steady_clock::now();
    run_parallel_cpu(B, num_threads, [&](int b) {
        auto& p = all_p[b];
        int src_k = (b < K_seeds) ? b : ((b - K_seeds) % K_seeds);
        bool perturb = (b >= K_seeds);
        const bool cuda = profile.backend == "cuda";
        int tier = perturb ? (((b - K_seeds) / std::max(1, K_seeds)) & 3) : 0;
        const float sig_xy_tbl[4]  = {0.0006f, 0.0025f, 0.0080f, 0.0180f};
        const float sig_ang_tbl[4] = {0.0008f, 0.0032f, 0.0100f, 0.0240f};
        uint64_t b_rng = fanout_seed ^ (static_cast<uint64_t>(b) * 0xD1B54A32D192ED03ULL);
        int mode = perturb ? (((b-K_seeds)/K_seeds)&7) : 0;
        float ax=0, ay=0, shift=0;
        bool stripY=false;
        bool flip_x = false, rot90 = false;
        if (perturb) {
            uint64_t sb = ref_splitmix64(b_rng);
            flip_x = (sb & 1ULL) != 0;
            rot90 = (sb & 2ULL) != 0;
            if (cuda && mode >= 4 && mode <= 6) {
                int anchor = (sb >> 8) % n;
                uint64_t probe = b_rng ^ 0x94D049BB133111EBULL;
                for (int k=0; k<8; ++k) {
                    int j = ref_splitmix64(probe) % n;
                    float angle = static_cast<float>(seed_pack[src_k][j].a);
                    if (std::abs(angle - 1.5707963267948966f * std::rint(angle * 0.6366197723675813f)) > 0.008f) {
                        anchor=j;
                        break;
                    }
                }
                ax=static_cast<float>(seed_pack[src_k][anchor].x);
                ay=static_cast<float>(seed_pack[src_k][anchor].y);
                stripY=(sb&4)!=0;
                shift=(ref_rand_uniform01(b_rng)-0.5f)*0.024f;
            }
        }
        float gx0 = 1e30f, gx1 = -1e30f, gy0 = 1e30f, gy1 = -1e30f;
        for (int i = 0; i < n; ++i) {
            float x = static_cast<float>(seed_pack[src_k][i].x);
            float y = static_cast<float>(seed_pack[src_k][i].y);
            float a = static_cast<float>(seed_pack[src_k][i].a);
            if (perturb) {
                uint64_t st = fanout_seed ^ (static_cast<uint64_t>(b) * 1000003ULL + static_cast<uint64_t>(i) * 9176ULL);
                auto [nx, ny] = ref_rand_normal2(st);
                auto [na, _] = ref_rand_normal2(st);
                float xy=sig_xy_tbl[tier], ang=sig_ang_tbl[tier];
                if (cuda) {
                    const float pos[]={0.0003f,0.0015f,0.0055f,0.015f};
                    const float rot[]={0.0004f,0.002f,0.0075f,0.020f};
                    xy=0.00015f; ang=0.0002f;
                    if (mode<4) { xy=pos[mode]; ang=rot[mode]; }
                    else if (mode<=5) {
                        float r=mode==4 ? 2.6f : 4.2f;
                        if ((x-ax)*(x-ax)+(y-ay)*(y-ay)<=r*r) {
                            xy=mode==4 ? 0.009f : 0.017f;
                            ang=mode==4 ? 0.014f : 0.026f;
                        }
                    } else if (mode==6) {
                        if (std::abs(stripY ? y-ay : x-ax)<=1.6f) {
                            (stripY ? x : y)+=shift;
                            xy=0.0045f; ang=0.007f;
                        }
                    } else if (std::max(std::abs(x),std::abs(y))>=std::max(1.f,0.5f*std::sqrt(float(n))-2.2f)) {
                        xy=0.0075f; ang=0.013f;
                    }
                }
                x += nx * xy;
                y += ny * xy;
                a += na * ang;
                if (flip_x) { x = -x; a = -a; }
                if (rot90) { float xo = x; x = -y; y = xo; a += 1.5707963267948966f; }
            }
            p[3 * i + 0] = x; p[3 * i + 1] = y; p[3 * i + 2] = a;
            float h = 0.5f * (std::abs(std::cos(a)) + std::abs(std::sin(a)));
            gx0 = std::min(gx0, x - h); gx1 = std::max(gx1, x + h);
            gy0 = std::min(gy0, y - h); gy1 = std::max(gy1, y + h);
        }
        float cx = 0.5f * (gx0 + gx1), cy = 0.5f * (gy0 + gy1);
        float ext0 = std::max(gx1 - gx0, gy1 - gy0);
        for (int i = 0; i < n; ++i) { p[3 * i + 0] -= cx; p[3 * i + 1] -= cy; }

        float L_t = std::max(L_lb, static_cast<float>(L_ref) - deltas[b % deltas.size()]);
        float L_s = (ext0 <= L_t * 1.003f) ? std::max(L_t, ext0) : std::max(L_t * 1.015f, ext0 * 0.995f);

        std::vector<float> m1(3 * n, 0.0f), v2(3 * n, 0.0f);
        std::vector<float> cs(n), sn(n), gx_arr(n), gy_arr(n), ga_arr(n);
        std::vector<int16_t> nbr;
        const float denom_steps = static_cast<float>(std::max(1, steps - 1));

        for (int t = 1; t <= steps; ++t) {
            if (K > 0 && ((t - 1) % 20) == 0) build_verlet_one(p.data(), n, K, nbr);
            for (int i = 0; i < n; ++i) { cs[i] = std::cos(p[3 * i + 2]); sn[i] = std::sin(p[3 * i + 2]); }

            float L_cur = (t <= ramp_steps) ? (L_s + (L_t - L_s) * (static_cast<float>(t) / ramp_steps)) : L_t;
            float half_L = 0.5f * L_cur;
            float bc1 = 1.0f - std::pow(0.88f, static_cast<float>(t));
            float bc2 = 1.0f - std::pow(0.99f, static_cast<float>(t));
            float inv_bc2 = 1.0f / bc2;
            float cos_mult = 0.06f + 0.47f * (1.0f + std::cos(3.14159265358979323846f * (t - 1) / denom_steps));
            float aniso=0;
            if (cuda) {
                const float prog=(t-1)/denom_steps;
                if (prog<0.35f && (b&2)) aniso=((b&1) ? -0.004f : 0.004f)*(1.f-prog/0.35f);
                if (prog>0.85f) cos_mult*=1.f-0.75f*(prog-0.85f)/0.15f;
            }
            float step_xy = (cos_mult / bc1) * 0.048f;
            float step_ang = (cos_mult / bc1) * 0.065f;
            if (cuda && (b&1)) { step_xy*=0.72f; step_ang*=0.72f; }

            for (int i = 0; i < n; ++i) {
                float xi = p[3 * i + 0], yi = p[3 * i + 1], ci = cs[i], si = sn[i];
                float sc = std::sqrt(ci * ci + 1e-14f), ss = std::sqrt(si * si + 1e-14f);
                float h = 0.5f * (sc + ss);
                float dh_da = 0.5f * ci * si * (1.0f / ss - 1.0f / sc);
                float wx = std::max(std::abs(xi) + h - half_L*(1.f+aniso), 0.0f);
                float wy = std::max(std::abs(yi) + h - half_L*(1.f-aniso), 0.0f);
                float gx = ((xi > 0.0f) ? 1.0f : ((xi < 0.0f) ? -1.0f : 0.0f)) * wx;
                float gy = ((yi > 0.0f) ? 1.0f : ((yi < 0.0f) ? -1.0f : 0.0f)) * wy;
                float ga = (wx + wy) * dh_da;
                for (int k = 0; k < K; ++k) {
                    int j = nbr[static_cast<size_t>(k) * n + i];
                    float dx = xi - p[3 * j + 0], dy = yi - p[3 * j + 1];
                    float cj = cs[j], sj = sn[j];
                    float co = ci * cj + si * sj, so = si * cj - ci * sj;
                    float sco = std::sqrt(co * co + 1e-10f), sso = std::sqrt(so * so + 1e-10f);
                    float r = 0.5f * (1.0f + sco + sso);
                    float u = dx * ci + dy * si, v = -dx * si + dy * ci;
                    float w = dx * cj + dy * sj, zz = -dx * sj + dy * cj;
                    float au = std::abs(u), av = std::abs(v), aw = std::abs(w), az = std::abs(zz);
                    float m = std::max(std::max(au, av), std::max(aw, az));
                    float ov = r - m;
                    if (ov > 0.0f) {
                        bool is_u = (au >= m);
                        bool is_v = (!is_u) && (av >= m);
                        bool is_w = (!is_u) && (!is_v) && (aw >= m);
                        float nx, ny;
                        if (is_u) { float sg = (u >= 0.0f) ? 1.0f : -1.0f; nx = ci * sg; ny = si * sg; }
                        else if (is_v) { float sg = (v >= 0.0f) ? 1.0f : -1.0f; nx = -si * sg; ny = ci * sg; }
                        else if (is_w) { float sg = (w >= 0.0f) ? 1.0f : -1.0f; nx = cj * sg; ny = sj * sg; }
                        else { float sg = (zz >= 0.0f) ? 1.0f : -1.0f; nx = -sj * sg; ny = cj * sg; }
                        float dr_da = 0.5f * co * so * (1.0f / sso - 1.0f / sco);
                        float dm_da = (is_u || is_v) ? (dy * nx - dx * ny) : 0.0f;
                        gx -= nx * ov; gy -= ny * ov; ga += (dr_da - dm_da) * ov;
                    }
                }
                gx_arr[i] = std::clamp(gx, -10.0f, 10.0f);
                gy_arr[i] = std::clamp(gy, -10.0f, 10.0f);
                ga_arr[i] = std::clamp(ga, -10.0f, 10.0f);
            }
            for (int i = 0; i < n; ++i) {
                float g3[3] = {gx_arr[i], gy_arr[i], ga_arr[i]};
                float st3[3] = {step_xy, step_xy, step_ang};
                for (int c = 0; c < 3; ++c) {
                    int idx = 3 * i + c;
                    m1[idx] = 0.88f * m1[idx] + 0.12f * g3[c];
                    v2[idx] = 0.99f * v2[idx] + 0.01f * g3[c] * g3[c];
                    p[idx] -= st3[c] * (m1[idx] / (std::sqrt(v2[idx] * inv_bc2) + 1e-8f));
                }
            }
            if ((t & 63) == 0 || t == steps) {
                float x0 = 1e30f, x1 = -1e30f, y0 = 1e30f, y1 = -1e30f;
                for (int i = 0; i < n; ++i) {
                    float h = 0.5f * (std::abs(std::cos(p[3 * i + 2])) + std::abs(std::sin(p[3 * i + 2])));
                    x0 = std::min(x0, p[3 * i + 0] - h); x1 = std::max(x1, p[3 * i + 0] + h);
                    y0 = std::min(y0, p[3 * i + 1] - h); y1 = std::max(y1, p[3 * i + 1] + h);
                }
                float mcx = 0.5f * (x0 + x1), mcy = 0.5f * (y0 + y1);
                for (int i = 0; i < n; ++i) { p[3 * i + 0] -= mcx; p[3 * i + 1] -= mcy; }
            }
        }

        if (K > 0) build_verlet_one(p.data(), n, K, nbr);
        float half_L = 0.5f * L_t;
        float x0 = 1e30f, x1 = -1e30f, y0 = 1e30f, y1 = -1e30f;
        for (int i = 0; i < n; ++i) {
            cs[i] = std::cos(p[3 * i + 2]); sn[i] = std::sin(p[3 * i + 2]);
            float h = 0.5f * (std::abs(cs[i]) + std::abs(sn[i]));
            x0 = std::min(x0, p[3 * i + 0] - h); x1 = std::max(x1, p[3 * i + 0] + h);
            y0 = std::min(y0, p[3 * i + 1] - h); y1 = std::max(y1, p[3 * i + 1] + h);
        }
        float e_sum = 0.0f, mv_max = 0.0f;
        for (int i = 0; i < n; ++i) {
            float xi = p[3 * i + 0], yi = p[3 * i + 1], ci = cs[i], si = sn[i];
            float h = 0.5f * (std::sqrt(ci * ci + 1e-16f) + std::sqrt(si * si + 1e-16f));
            float wx = std::max(std::abs(xi) + h - half_L, 0.0f);
            float wy = std::max(std::abs(yi) + h - half_L, 0.0f);
            e_sum += 0.5f * (wx * wx + wy * wy);
            mv_max = std::max(mv_max, std::max(wx, wy));
            for (int k = 0; k < K; ++k) {
                int j = nbr[static_cast<size_t>(k) * n + i];
                float dx = xi - p[3 * j + 0], dy = yi - p[3 * j + 1];
                float cj = cs[j], sj = sn[j];
                float co = ci * cj + si * sj, so = si * cj - ci * sj;
                float r = 0.5f * (1.0f + std::sqrt(co * co + 1e-10f) + std::sqrt(so * so + 1e-10f));
                float u = std::abs(dx * ci + dy * si), v = std::abs(-dx * si + dy * ci);
                float w = std::abs(dx * cj + dy * sj), zz = std::abs(-dx * sj + dy * cj);
                float ov = std::max(r - std::max(std::max(u, v), std::max(w, zz)), 0.0f);
                e_sum += 0.25f * ov * ov;
                mv_max = std::max(mv_max, ov);
            }
        }
        h_eng[b] = e_sum;
        h_mv[b] = mv_max;
        h_ext[b] = std::max(x1 - x0, y1 - y0);
    });
    double s1_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    const int k_out = std::min(B, (top_k > 0) ? top_k : std::max(32, std::min(96, profile.stage2_batch)));
    const int half = std::max(1, k_out / 2);
    std::vector<int> idx_inf(B), idx_eng(B);
    std::iota(idx_inf.begin(), idx_inf.end(), 0);
    std::iota(idx_eng.begin(), idx_eng.end(), 0);
    std::vector<float> est_inf(B);
    for (int b = 0; b < B; ++b) est_inf[b] = h_ext[b] / std::max(0.2f, 1.0f - h_mv[b]);
    std::partial_sort(idx_inf.begin(), idx_inf.begin() + std::min(B, half), idx_inf.end(),
                      [&](int a, int b) { return est_inf[a] < est_inf[b]; });
    std::partial_sort(idx_eng.begin(), idx_eng.begin() + std::min(B, k_out), idx_eng.end(),
                      [&](int a, int b) { return h_eng[a] < h_eng[b]; });

    std::vector<int> pick;
    std::unordered_set<int> seen;
    for (int i = 0; i < std::min(B, half) && static_cast<int>(pick.size()) < k_out; ++i)
        if (seen.insert(idx_inf[i]).second) pick.push_back(idx_inf[i]);
    for (int i = 0; i < std::min(B, k_out) && static_cast<int>(pick.size()) < k_out; ++i)
        if (seen.insert(idx_eng[i]).second) pick.push_back(idx_eng[i]);

    const int Kp = static_cast<int>(pick.size());
    std::vector<RefVerified> ver(Kp);
    run_parallel_cpu(Kp, num_threads, [&](int r) {
        Layout lay(n);
        const auto& src = all_p[pick[r]];
        for (int i = 0; i < n; ++i) lay[i] = {src[3 * i + 0], src[3 * i + 1], src[3 * i + 2]};
        ver[r] = exact_verify_f64(lay, 1e-12, true);
    });
    std::vector<int> order(Kp);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return ver[a].L_inf < ver[b].L_inf; });

    Stage1CudaOutput res;
    res.stage1_sec = s1_sec;
    res.batch_size = B;
    res.top_k = Kp;
    res.gpu_layouts_per_sec = static_cast<double>(B) / std::max(1e-6, s1_sec);
    for (int r = 0; r < Kp; ++r) {
        int idx = order[r];
        res.p_top.push_back(std::move(ver[idx].p));
        res.L_top.push_back(ver[idx].L_inf);
        res.gap_top.push_back(ver[idx].min_gap);
        res.orig_indices.push_back(pick[idx]);
    }
    return res;
}

Stage2CudaOutput relax_stage2_cpu_ref_f64(
    const std::vector<Layout>& candidates,
    double L_ref,
    const CudaGPUProfile& profile,
    int num_threads
) {
    const int B = static_cast<int>(candidates.size());
    const int n = static_cast<int>(candidates[0].size());
    const int K = std::min(32, std::min(profile.k_neighbors, std::max(0, n - 1)));
    const int D = 3 * n + 1;
    const int outer_iters = std::max(1, profile.stage2_alm_outer);
    const int inner_iters = std::max(1, profile.stage2_lbfgs_iters);
    constexpr int LBFGS_HIST = 8;
    constexpr double eps2 = 1e-18;

    auto t0 = std::chrono::steady_clock::now();

    // First determine global need_adam (matching CUDA's batch-level adam_outers + per-layout mask)
    std::vector<std::vector<double>> all_z(B, std::vector<double>(D));
    std::vector<std::vector<int16_t>> all_nbr(B);
    std::vector<double> best_vL(B, 1e300);
    std::vector<Layout> best_vp(B, Layout(n));
    std::vector<uint8_t> lay_adam(B, 0);

    run_parallel_cpu(B, num_threads, [&](int b) {
        double gx0 = 1e300, gx1 = -1e300, gy0 = 1e300, gy1 = -1e300;
        std::vector<double> cs(n), sn(n);
        for (int i = 0; i < n; ++i) {
            cs[i] = std::cos(candidates[b][i].a);
            sn[i] = std::sin(candidates[b][i].a);
            double h = 0.5 * (std::abs(cs[i]) + std::abs(sn[i]));
            gx0 = std::min(gx0, candidates[b][i].x - h); gx1 = std::max(gx1, candidates[b][i].x + h);
            gy0 = std::min(gy0, candidates[b][i].y - h); gy1 = std::max(gy1, candidates[b][i].y + h);
        }
        double cx = 0.5 * (gx0 + gx1), cy = 0.5 * (gy0 + gy1);
        double ext0 = std::max(gx1 - gx0, gy1 - gy0);
        for (int i = 0; i < n; ++i) {
            all_z[b][3 * i + 0] = candidates[b][i].x - cx;
            all_z[b][3 * i + 1] = candidates[b][i].y - cy;
            all_z[b][3 * i + 2] = candidates[b][i].a;
            best_vp[b][i] = {all_z[b][3 * i + 0], all_z[b][3 * i + 1], all_z[b][3 * i + 2]};
        }
        all_z[b][3 * n] = std::min(ext0, L_ref);
        build_verlet_one(all_z[b].data(), n, K, all_nbr[b]);

        double max_ov = 0.0;
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < K; ++k) {
                int j = all_nbr[b][static_cast<size_t>(k) * n + i];
                double dx = all_z[b][3 * i + 0] - all_z[b][3 * j + 0];
                double dy = all_z[b][3 * i + 1] - all_z[b][3 * j + 1];
                double co = cs[i] * cs[j] + sn[i] * sn[j], so = sn[i] * cs[j] - cs[i] * sn[j];
                double r = 0.5 * (1.0 + std::sqrt(co * co + eps2) + std::sqrt(so * so + eps2));
                double u = std::abs(dx * cs[i] + dy * sn[i]), v = std::abs(-dx * sn[i] + dy * cs[i]);
                double w = std::abs(dx * cs[j] + dy * sn[j]), zz = std::abs(-dx * sn[j] + dy * cs[j]);
                max_ov = std::max(max_ov, r - std::max(std::max(u, v), std::max(w, zz)));
            }
        }
        best_vL[b] = (max_ov < 0.4) ? (ext0 * (1.0 + 1e-12) / std::max(0.2, 1.0 - max_ov)) : 1e300;
        lay_adam[b] = (max_ov > 0.025) ? 1 : 0;
    });

    bool any_adam = std::any_of(lay_adam.begin(), lay_adam.end(), [](uint8_t v) { return v != 0; });
    const int adam_outers = any_adam ? std::max(1, outer_iters / 3) : 0;

    std::vector<RefVerified> best_out(B);
    run_parallel_cpu(B, num_threads, [&](int b) {
        auto& z = all_z[b];
        auto& nbr = all_nbr[b];
        std::vector<double> lwx(n, 0.0), lwy(n, 0.0), lpr(static_cast<size_t>(std::max(1, K)) * n, 0.0);
        const bool cuda = profile.backend == "cuda";
        double rho = cuda ? 250.0 : 350.0;
        std::vector<double> cs(n), sn(n);

        auto eval_fg = [&](const std::vector<double>& zv, std::vector<double>& gv) -> double {
            gv.assign(D, 0.0);
            double Lv = zv[3 * n], half_L = 0.5 * Lv, inv_rho = 1.0 / rho;
            for (int i = 0; i < n; ++i) { cs[i] = std::cos(zv[3 * i + 2]); sn[i] = std::sin(zv[3 * i + 2]); }
            double e_sum = 0.0, gL = 1.0;
            for (int i = 0; i < n; ++i) {
                double xi = zv[3 * i + 0], yi = zv[3 * i + 1], ci = cs[i], si = sn[i];
                double sc = std::sqrt(ci * ci + eps2), ss = std::sqrt(si * si + eps2);
                double h = 0.5 * (sc + ss), dh_da = 0.5 * ci * si * (1.0 / ss - 1.0 / sc);
                double vx = std::abs(xi) + h - half_L, vy = std::abs(yi) + h - half_L;
                double sx = std::max(lwx[i] + rho * vx, 0.0), sy = std::max(lwy[i] + rho * vy, 0.0);
                e_sum += 0.5 * inv_rho * (sx * sx - lwx[i] * lwx[i] + sy * sy - lwy[i] * lwy[i]);
                double gx = ((xi > 0.0) ? 1.0 : ((xi < 0.0) ? -1.0 : 0.0)) * sx;
                double gy = ((yi > 0.0) ? 1.0 : ((yi < 0.0) ? -1.0 : 0.0)) * sy;
                double ga = (sx + sy) * dh_da;
                gL -= 0.5 * (sx + sy);
                for (int k = 0; k < K; ++k) {
                    size_t idx = static_cast<size_t>(k) * n + i;
                    int j = nbr[idx];
                    double lp = lpr[idx];
                    double dx = xi - zv[3 * j + 0], dy = yi - zv[3 * j + 1];
                    double cj = cs[j], sj = sn[j];
                    double co = ci * cj + si * sj, so = si * cj - ci * sj;
                    double sco = std::sqrt(co * co + eps2), sso = std::sqrt(so * so + eps2);
                    double r = 0.5 * (1.0 + sco + sso);
                    double u = dx * ci + dy * si, v = -dx * si + dy * ci;
                    double w = dx * cj + dy * sj, zz = -dx * sj + dy * cj;
                    double au = std::abs(u), av = std::abs(v), aw = std::abs(w), az = std::abs(zz);
                    double m = std::max(std::max(au, av), std::max(aw, az));
                    double sp = std::max(lp + rho * (r - m), 0.0);
                    e_sum += 0.25 * inv_rho * (sp * sp - lp * lp);
                    if (sp > 0.0) {
                        bool is_u = (au >= m);
                        bool is_v = (!is_u) && (av >= m);
                        bool is_w = (!is_u) && (!is_v) && (aw >= m);
                        double nx, ny;
                        if (is_u) { double sg = (u >= 0.0) ? 1.0 : -1.0; nx = ci * sg; ny = si * sg; }
                        else if (is_v) { double sg = (v >= 0.0) ? 1.0 : -1.0; nx = -si * sg; ny = ci * sg; }
                        else if (is_w) { double sg = (w >= 0.0) ? 1.0 : -1.0; nx = cj * sg; ny = sj * sg; }
                        else { double sg = (zz >= 0.0) ? 1.0 : -1.0; nx = -sj * sg; ny = cj * sg; }
                        double dr_da = 0.5 * co * so * (1.0 / sso - 1.0 / sco);
                        double dm_da = (is_u || is_v) ? (dy * nx - dx * ny) : 0.0;
                        gx -= nx * sp; gy -= ny * sp; ga += (dr_da - dm_da) * sp;
                    }
                }
                gv[3 * i + 0] = gx; gv[3 * i + 1] = gy; gv[3 * i + 2] = ga;
            }
            gv[3 * n] = gL;
            return Lv + e_sum;
        };

        std::vector<double> g(D), g1(D), g2(D), z1(D), z2(D), q(D);
        std::vector<double> S(LBFGS_HIST * D), Y(LBFGS_HIST * D), R(LBFGS_HIST);

        for (int outer = 0; outer < outer_iters; ++outer) {
            if (outer < adam_outers) {
                if (lay_adam[b]) {
                    int adam_steps = std::max(24, inner_iters);
                    std::vector<double> m1(D, 0.0), v2(D, 0.0);
                    double denom_s = static_cast<double>(std::max(1, adam_steps - 1));
                    for (int t = 1; t <= adam_steps; ++t) {
                        (void)eval_fg(z, g);
                        double bc1 = 1.0 - std::pow(0.85, t), bc2 = 1.0 - std::pow(0.98, t);
                        double cos_m = 0.15 + 0.425 * (1.0 + std::cos(PI * (t - 1) / denom_s));
                        double sb = cos_m / bc1;
                        for (int j = 0; j < D; ++j) {
                            double gj = std::clamp(g[j], -200.0, 200.0);
                            m1[j] = 0.85 * m1[j] + 0.15 * gj;
                            v2[j] = 0.98 * v2[j] + 0.02 * gj * gj;
                            double lr = (j == 3 * n) ? 0.004 : (((j % 3) == 2) ? 0.012 : 0.008);
                            z[j] -= sb * lr * (m1[j] / (std::sqrt(v2[j] / bc2) + 1e-12));
                        }
                    }
                }
            } else {
                std::fill(S.begin(), S.end(), 0.0);
                std::fill(Y.begin(), Y.end(), 0.0);
                std::fill(R.begin(), R.end(), 0.0);
                double f = eval_fg(z, g);
                int head = 0, history = 0;
                double scale = 1.0;
                double alphas[8] = {};
                for (int it = 0; it < inner_iters; ++it) {
                    double g2s = 0.0;
                    for (int j = 0; j < D; ++j) { q[j] = g[j]; g2s += g[j] * g[j]; }
                    double gnorm = std::sqrt(g2s);
                    int m_cur = std::min(history, LBFGS_HIST);
                    for (int k = 0; k < m_cur; ++k) {
                        int slot = (head - 1 - k + LBFGS_HIST * 4) % LBFGS_HIST;
                        double dot = 0.0;
                        for (int j = 0; j < D; ++j) dot += S[slot * D + j] * q[j];
                        alphas[k] = R[slot] * dot;
                        for (int j = 0; j < D; ++j) q[j] -= alphas[k] * Y[slot * D + j];
                    }
                    const double sd = std::min(0.02 / std::max(1.0, gnorm), 0.5 / std::max(1.0, rho));
                    double gamma = cuda ? sd : 1.0;
                    if (m_cur > 0) {
                        int last = (head - 1 + LBFGS_HIST * 4) % LBFGS_HIST;
                        double sy = 0.0, yy = 0.0;
                        for (int j = 0; j < D; ++j) { sy += S[last * D + j] * Y[last * D + j]; yy += Y[last * D + j] * Y[last * D + j]; }
                        if (cuda && yy > 1e-30 && sy > 1e-30) gamma = std::clamp(sy / yy, 1e-8, 10.0);
                        else if (!cuda && yy > 1e-30) gamma = std::clamp(sy / std::max(1e-30, yy), 1e-6, 1e3);
                    } else {
                        gamma = cuda ? sd : 0.05 / std::max(1.0, gnorm);
                    }
                    for (int j = 0; j < D; ++j) q[j] *= gamma;
                    for (int k = m_cur - 1; k >= 0; --k) {
                        int slot = (head - 1 - k + LBFGS_HIST * 4) % LBFGS_HIST;
                        double dot = 0.0;
                        for (int j = 0; j < D; ++j) dot += Y[slot * D + j] * q[j];
                        double diff = alphas[k] - R[slot] * dot;
                        for (int j = 0; j < D; ++j) q[j] += diff * S[slot * D + j];
                    }
                    double dg = 0.0;
                    for (int j = 0; j < D; ++j) { q[j] = -q[j]; dg += q[j] * g[j]; }
                    if (dg >= (cuda ? -1e-24 : -1e-20)) {
                        double inv_gn = cuda ? -sd : -1.0 / std::max(1.0, gnorm);
                        dg = 0.0;
                        for (int j = 0; j < D; ++j) { q[j] = g[j] * inv_gn; dg += q[j] * g[j]; }
                    }
                    double max_comp = 0.0;
                    for (int j = 0; j < D - 1; ++j) max_comp = std::max(max_comp, std::abs(q[j]));
                    const double limit = cuda ? 0.15 : 0.20;
                    double cap = scale * (max_comp > limit ? limit / max_comp : 1.0);
                    dg *= cap;
                    for (int j = 0; j < D; ++j) {
                        double dj = q[j] * cap;
                        z1[j] = z[j] + dj;
                        z2[j] = z[j] + (cuda ? 0.20 : 0.25) * dj;
                        if (cuda && j == D-1) {
                            double lb = std::sqrt(double(n))*0.99;
                            z1[j]=std::max(lb,z1[j]);
                            z2[j]=std::max(lb,z2[j]);
                        }
                    }
                    double f1 = eval_fg(z1, g1);
                    double f2 = eval_fg(z2, g2);
                    bool ok1 = std::isfinite(f1) && (f1 <= f + 1e-4 * dg);
                    bool ok2 = (!ok1) && std::isfinite(f2) && (f2 <= f + (cuda ? 2e-5 : 2.5e-5) * dg);
                    bool accepted = ok1 || ok2;
                    const auto& zn = ok1 ? z1 : (ok2 ? z2 : z);
                    const auto& gn = ok1 ? g1 : (ok2 ? g2 : g);
                    double sy = 0.0;
                    if (accepted) for (int j = 0; j < D; ++j) sy += (zn[j] - z[j]) * (gn[j] - g[j]);
                    bool vc = accepted && (sy > (cuda ? 1e-22 : 1e-18));
                    for (int j = 0; j < D; ++j) {
                        if (!cuda || vc) S[head * D + j] = vc ? (zn[j] - z[j]) : 0.0;
                        if (!cuda || vc) Y[head * D + j] = vc ? (gn[j] - g[j]) : 0.0;
                        if (accepted) { z[j] = zn[j]; g[j] = gn[j]; }
                    }
                    if (!cuda || vc) R[head] = vc ? (1.0 / std::max(1e-30, sy)) : 0.0;
                    if (ok1) f = f1; else if (ok2) f = f2;
                    if (!cuda || vc) {
                        head = (head + 1) % LBFGS_HIST;
                        ++history;
                    }
                    if (cuda) {
                        if (ok1) scale = std::min(1.0, scale*1.5);
                        else if (ok2) scale = std::max(1e-6, scale*0.5);
                        else {
                            scale = std::max(1e-7, scale*0.15);
                            if (scale < 1e-2 && history) {
                                history = head = 0;
                                scale = 1.0;
                            }
                        }
                    }
                }
            }

            // Mode 2: outer multiplier update + tracking + center
            double half_L = 0.5 * z[3 * n];
            double gx0 = 1e300, gx1 = -1e300, gy0 = 1e300, gy1 = -1e300, max_ov = 0.0;
            for (int i = 0; i < n; ++i) {
                cs[i] = std::cos(z[3 * i + 2]); sn[i] = std::sin(z[3 * i + 2]);
                double h0 = 0.5 * (std::abs(cs[i]) + std::abs(sn[i]));
                gx0 = std::min(gx0, z[3 * i + 0] - h0); gx1 = std::max(gx1, z[3 * i + 0] + h0);
                gy0 = std::min(gy0, z[3 * i + 1] - h0); gy1 = std::max(gy1, z[3 * i + 1] + h0);
                double h = 0.5 * (std::sqrt(cs[i] * cs[i] + eps2) + std::sqrt(sn[i] * sn[i] + eps2));
                lwx[i] = std::clamp(lwx[i] + rho * (std::abs(z[3 * i + 0]) + h - half_L), 0.0, 1e6);
                lwy[i] = std::clamp(lwy[i] + rho * (std::abs(z[3 * i + 1]) + h - half_L), 0.0, 1e6);
            }
            for (int i = 0; i < n; ++i) {
                for (int k = 0; k < K; ++k) {
                    size_t idx = static_cast<size_t>(k) * n + i;
                    int j = nbr[idx];
                    double dx = z[3 * i + 0] - z[3 * j + 0], dy = z[3 * i + 1] - z[3 * j + 1];
                    double co = cs[i] * cs[j] + sn[i] * sn[j], so = sn[i] * cs[j] - cs[i] * sn[j];
                    double r = 0.5 * (1.0 + std::sqrt(co * co + eps2) + std::sqrt(so * so + eps2));
                    double u = std::abs(dx * cs[i] + dy * sn[i]), v = std::abs(-dx * sn[i] + dy * cs[i]);
                    double w = std::abs(dx * cs[j] + dy * sn[j]), zz = std::abs(-dx * sn[j] + dy * cs[j]);
                    double ov = r - std::max(std::max(u, v), std::max(w, zz));
                    max_ov = std::max(max_ov, ov);
                    lpr[idx] = std::clamp(lpr[idx] + rho * ov, 0.0, 1e6);
                }
            }
            double ext_cur = std::max(gx1 - gx0, gy1 - gy0);
            double est_L = (max_ov < 0.4) ? (ext_cur * (1.0 + 1e-12) / std::max(0.2, 1.0 - max_ov)) : 1e300;
            if (est_L < best_vL[b]) {
                best_vL[b] = est_L;
                for (int i = 0; i < n; ++i) best_vp[b][i] = {z[3 * i + 0], z[3 * i + 1], z[3 * i + 2]};
            }
            double cx = 0.5 * (gx0 + gx1), cy = 0.5 * (gy0 + gy1);
            for (int i = 0; i < n; ++i) { z[3 * i + 0] -= cx; z[3 * i + 1] -= cy; }

            if (outer + 1 < outer_iters) {
                if (K > 0) {
                    std::vector<int16_t> new_nbr;
                    build_verlet_one(z.data(), n, K, new_nbr);
                    std::vector<double> new_lpr(static_cast<size_t>(K) * n, 0.0);
                    for (int i = 0; i < n; ++i) {
                        for (int k = 0; k < K; ++k) {
                            int16_t tj = new_nbr[static_cast<size_t>(k) * n + i];
                            for (int m = 0; m < K; ++m) {
                                if (nbr[static_cast<size_t>(m) * n + i] == tj) {
                                    new_lpr[static_cast<size_t>(k) * n + i] = lpr[static_cast<size_t>(m) * n + i];
                                    break;
                                }
                            }
                        }
                    }
                    nbr.swap(new_nbr);
                    lpr.swap(new_lpr);
                }
                rho = std::min(5e6, rho * (cuda ? 3.2 : 3.5));
            }
        }

        Layout fin(n);
        for (int i = 0; i < n; ++i) fin[i] = {z[3 * i + 0], z[3 * i + 1], z[3 * i + 2]};
        auto va = exact_verify_f64(best_vp[b], 1e-12, false);
        auto vb = exact_verify_f64(fin, 1e-12, false);
        best_out[b] = (vb.L_inf < va.L_inf) ? std::move(vb) : std::move(va);
    });

    double s2_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::vector<int> order(B);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return best_out[a].L_inf < best_out[b].L_inf; });

    Stage2CudaOutput res;
    res.stage2_sec = s2_sec;
    res.batch_size = B;
    res.gpu_layouts_per_sec = static_cast<double>(B) / std::max(1e-6, s2_sec);
    for (int r = 0; r < B; ++r) {
        int idx = order[r];
        res.p_top.push_back(std::move(best_out[idx].p));
        res.L_top.push_back(best_out[idx].L_inf);
        res.gap_top.push_back(best_out[idx].min_gap);
        res.orig_indices.push_back(idx);
    }
    return res;
}

Layout make_tilted_seed(int n, double spacing, double tilt, uint64_t rng_seed) {
    int k = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(n))));
    Layout p(n);
    uint64_t st = rng_seed;
    for (int i = 0; i < n; ++i) {
        double x = ((i % k) - 0.5 * (k - 1)) * spacing;
        double y = ((i / k) - 0.5 * (k - 1)) * spacing;
        double a = ((i % 3) == 0) ? tilt : (((i % 5) == 0) ? -0.5 * tilt : 0.0);
        auto [nx, ny] = ref_rand_normal2(st);
        p[i] = {x + 0.008 * nx, y + 0.008 * ny, a + 0.01 * ref_rand_uniform01(st)};
    }
    return center_box(p).first;
}

std::vector<Layout> make_candidate_batch(int n, int B, double spacing, double tilt, uint64_t base_seed) {
    std::vector<Layout> out;
    out.reserve(B);
    for (int b = 0; b < B; ++b) {
        out.push_back(make_tilted_seed(n, spacing, tilt, base_seed + static_cast<uint64_t>(b) * 1337ULL));
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    bool gpu_only_bench = false;
    std::string dump_csv_dir;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bench") do_bench = true;
        else if (a == "--bench-gpu" || a == "--bench-metal") { do_bench = true; gpu_only_bench = true; }
        else if (a == "--dump-csv" && i + 1 < argc) dump_csv_dir = argv[++i];
    }

    if (!cuda_is_available_native()) {
        std::printf("[test_metal_vs_cpu] No GPU device available in this environment; skipping GPU parity tests.\n");
        return 0;
    }

    const int hw_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    auto prof0 = detect_cuda_profile_native(147, 0);
    std::printf("[test_metal_vs_cpu] GPU: %s (backend=%s, vram=%.1f GB, supports_fp64=%d, hw_cpu_threads=%d)\n",
                prof0.name.c_str(), prof0.backend.c_str(), prof0.vram_gb, prof0.supports_fp64 ? 1 : 0, hw_threads);
    FF_CHECK(prof0.available);

    // -----------------------------------------------------------------------
    // Test 1: Short Stage-1 trajectory exact parity (n=39, B=32, 10 steps)
    // -----------------------------------------------------------------------
    {
        auto seeds = make_candidate_batch(39, 8, 1.03, 0.14, 1001ULL);
        double L_ref = bounding_extent(seeds[0]);
        auto prof = detect_cuda_profile_native(39, 0);
        prof.stage1_steps = 10;

        auto gpu = relax_stage1_only_cuda(seeds, L_ref, prof, 32, 16, 42ULL);
        auto cpu = relax_stage1_cpu_ref(seeds, L_ref, prof, 32, 16, 42ULL, hw_threads);

        // The same layout can rank highly by both energy and inflated side.
        FF_CHECK(gpu.orig_indices.size() == 16);
        bool picked[32] = {};
        for (int index : gpu.orig_indices) {
            FF_CHECK(index >= 0 && index < 32 && !picked[index]);
            picked[index] = true;
        }

        double max_L_diff = 0.0;
        for (int r = 0; r < 16; ++r) {
            max_L_diff = std::max(max_L_diff, std::abs(gpu.L_top[r] - cpu.L_top[r]));
        }
        std::printf("[Test 1] Stage-1 10-step parity (n=39, B=32): gpu_L0=%.8f cpu_L0=%.8f max_diff=%.3e\n",
                    gpu.L_top[0], cpu.L_top[0], max_L_diff);
        FF_CHECK(max_L_diff < 1e-4);
    }

    // Exercise partial warps, all 32 mask bits, a full CUDA block, and a
    // short final chunk that crosses the step-64 recentering boundary.
    for (int n : {26, 65, 257, 513, 1024}) {
        const double spacing = n == 65 ? 0.30 : 1.03;
        auto seeds = make_candidate_batch(n, 4, spacing, 0.12, 1111ULL + n);
        auto profile = detect_cuda_profile_native(n, 0);
        profile.stage1_steps = 67;
        profile.k_neighbors = 32;
        const auto run = [&] {
            return relax_stage1_only_cuda(seeds, bounding_extent(seeds[0]), profile, 8, 4, 42ULL);
        };
        auto first = run();
        FF_CHECK(first.p_top.size() == 4 && first.L_top.size() == 4);
        for (int r = 0; r < 4; ++r) {
            FF_CHECK(static_cast<int>(first.p_top[r].size()) == n);
            FF_CHECK(std::isfinite(first.L_top[r]) && first.L_top[r] >= std::sqrt(n) - 1e-6);
            FF_CHECK(r == 0 || first.L_top[r] >= first.L_top[r - 1]);
        }
        // CUDA constructs the neighbor lists in deterministic order. Reusing
        // scratch buffers must not carry moments over from the previous job.
        if (profile.backend == "cuda") {
            auto repeat = run();
            FF_CHECK(first.orig_indices == repeat.orig_indices && first.L_top == repeat.L_top);
            for (int r = 0; r < 4; ++r)
                FF_CHECK(encode_f64_layout(first.p_top[r]) == encode_f64_layout(repeat.p_top[r]));
        }
    }

    // -----------------------------------------------------------------------
    // Test 2: Full Stage-1 280-step parity (n=147, B=128)
    // -----------------------------------------------------------------------
    {
        auto seeds = make_candidate_batch(147, 16, 1.04, 0.12, 2002ULL);
        double L_ref = bounding_extent(seeds[0]);
        auto prof = detect_cuda_profile_native(147, 0);
        prof.stage1_steps = 280;

        auto gpu = relax_stage1_only_cuda(seeds, L_ref, prof, 128, 32, 777ULL);
        auto cpu = relax_stage1_cpu_ref(seeds, L_ref, prof, 128, 32, 777ULL, hw_threads);

        double diff0 = std::abs(gpu.L_top[0] - cpu.L_top[0]);
        std::printf("[Test 2] Stage-1 280-step parity (n=147, B=128): gpu_L0=%.8f cpu_L0=%.8f diff=%.3e\n",
                    gpu.L_top[0], cpu.L_top[0], diff0);
        FF_CHECK(diff0 < 5e-3);
        FF_CHECK(gpu.L_top[0] < L_ref);
    }

    // -----------------------------------------------------------------------
    // Adaptive CUDA line searches diverge after repeated Armijo branches.
    // Check tight parity early, then check feasibility and best quality at
    // the full horizon. Metal uses the original fixed-step reference.
    auto check_cuda_full = [&](const std::vector<Layout>& cands, double ref,
                               CudaGPUProfile profile, double tolerance) {
        if (profile.backend != "cuda") return;
        profile.stage2_alm_outer = 6;
        auto gpu = relax_stage2_only_cuda(cands, ref, profile);
        auto cpu = relax_stage2_cpu_ref_f64(cands, ref, profile, hw_threads);
        FF_CHECK(gpu.p_top.size() == cands.size());
        for (const auto& layout : gpu.p_top) FF_CHECK(sat_max_overlap(layout) <= 0.0);
        FF_CHECK(gpu.L_top[0] < cpu.L_top[0] + tolerance);
    };
    // Test 3: Stage-2 Pure L-BFGS FP64 parity (max_ov < 0.025, n=39 & n=147)
    // -----------------------------------------------------------------------
    for (int n_test : {39, 147}) {
        auto cands = make_candidate_batch(n_test, 16, 1.03, 0.15, 3003ULL + n_test);
        // Slightly compress so max_ov ~ 0.005..0.018 (< 0.025 -> pure L-BFGS!)
        for (auto& lay : cands) {
            for (auto& s : lay) { s.x *= 0.985; s.y *= 0.985; }
        }
        double L_in_best = 1e300;
        for (const auto& lay : cands) L_in_best = std::min(L_in_best, inflated_layout(lay).L);
        double L_ref = L_in_best;

        auto prof = detect_cuda_profile_native(n_test, 0);
        prof.stage2_alm_outer = prof.backend == "cuda" ? 3 : 6;
        prof.stage2_lbfgs_iters = 24;

        auto gpu = relax_stage2_only_cuda(cands, L_ref, prof);
        auto cpu = relax_stage2_cpu_ref_f64(cands, L_ref, prof, hw_threads);

        // Map by orig_indices to compare identical layouts directly!
        std::vector<double> gpu_L(16), cpu_L(16);
        for (int r = 0; r < 16; ++r) {
            gpu_L[gpu.orig_indices[r]] = gpu.L_top[r];
            cpu_L[cpu.orig_indices[r]] = cpu.L_top[r];
            FF_CHECK(sat_max_overlap(gpu.p_top[r]) <= 0.0);
        }
        double max_rel = 0.0;
        for (int b = 0; b < 16; ++b) {
            max_rel = std::max(max_rel, std::abs(gpu_L[b] - cpu_L[b]) / std::max(1.0, cpu_L[b]));
        }
        double diff_best = std::abs(gpu.L_top[0] - cpu.L_top[0]);
        std::printf("[Test 3] Stage-2 L-BFGS vs CPU FP64 (n=%d, B=16): L_in=%.6f -> gpu=%.8f cpu=%.8f (best_diff=%.3e, max_rel=%.3e)\n",
                    n_test, L_in_best, gpu.L_top[0], cpu.L_top[0], diff_best, max_rel);
        FF_CHECK(gpu.L_top[0] < L_in_best - 1e-3);
        FF_CHECK(diff_best < 1e-3);
        FF_CHECK(max_rel < 2e-3);
        check_cuda_full(cands, L_ref, prof, 1e-3);
    }

    // -----------------------------------------------------------------------
    // Test 4: Stage-2 Adam-Warmup + L-BFGS FP64 parity (max_ov > 0.025, n=39)
    // -----------------------------------------------------------------------
    {
        auto cands = make_candidate_batch(39, 16, 0.96, 0.18, 4004ULL);
        double L_in_best = 1e300;
        for (const auto& lay : cands) L_in_best = std::min(L_in_best, inflated_layout(lay).L);
        double L_ref = std::ceil(std::sqrt(39.0));

        auto prof = detect_cuda_profile_native(39, 0);
        prof.stage2_alm_outer = prof.backend == "cuda" ? 3 : 6;
        prof.stage2_lbfgs_iters = 24;

        auto gpu = relax_stage2_only_cuda(cands, L_ref, prof);
        auto cpu = relax_stage2_cpu_ref_f64(cands, L_ref, prof, hw_threads);

        for (int r = 0; r < 16; ++r) {
            FF_CHECK(sat_max_overlap(gpu.p_top[r]) <= 0.0);
        }
        double diff_best = std::abs(gpu.L_top[0] - cpu.L_top[0]);
        std::printf("[Test 4] Stage-2 Adam+L-BFGS vs CPU FP64 (n=39, B=16): L_in=%.6f -> gpu=%.8f cpu=%.8f (best_diff=%.3e)\n",
                    L_in_best, gpu.L_top[0], cpu.L_top[0], diff_best);
        FF_CHECK(gpu.L_top[0] < L_in_best - 1e-2);
        FF_CHECK(diff_best < 2e-3);
        check_cuda_full(cands, L_ref, prof, 2e-3);
    }

    // -----------------------------------------------------------------------
    // Test 5: Large-n threadgroup memory boundary check (n=1000, Stage 1 + Stage 2)
    // -----------------------------------------------------------------------
    {
        auto cands = make_candidate_batch(1000, 4, 1.02, 0.05, 5005ULL);
        double L_ref = bounding_extent(cands[0]);
        auto prof = detect_cuda_profile_native(1000, 0);
        prof.stage1_steps = 40;
        prof.stage2_alm_outer = 2;
        prof.stage2_lbfgs_iters = 8;

        auto s1 = relax_stage1_only_cuda(cands, L_ref, prof, 8, 4, 99ULL);
        FF_CHECK(s1.batch_size == 8 && s1.top_k == 4 && std::isfinite(s1.L_top[0]));
        auto s2 = relax_stage2_only_cuda(s1.p_top, L_ref, prof);
        FF_CHECK(s2.batch_size == 4 && sat_max_overlap(s2.p_top[0]) <= 0.0 && std::isfinite(s2.L_top[0]));
        std::printf("[Test 5] Max-n (n=1000) Stage-1 (L=%.6f) + Stage-2 (L=%.6f, max_ov=%.2e) OK\n",
                    s1.L_top[0], s2.L_top[0], sat_max_overlap(s2.p_top[0]));
    }

    // -----------------------------------------------------------------------
    // Test 6: End-to-End Pipeline (Stage 1 -> Stage 2 -> CPU Closer -> 106-bit Certifier)
    // -----------------------------------------------------------------------
    if (!dump_csv_dir.empty()) {
        std::filesystem::create_directories(dump_csv_dir);
    }
    for (int n_test : {26, 39, 77, 147}) {
        auto seeds = make_candidate_batch(n_test, 8, 1.04, 0.14, 6006ULL + n_test);
        double L_init = bounding_extent(seeds[0]);
        auto prof = detect_cuda_profile_native(n_test, 0);
        prof.stage1_steps = 160;
        prof.stage2_alm_outer = 6;
        prof.stage2_lbfgs_iters = 24;

        auto s1 = relax_stage1_only_cuda(seeds, L_init, prof, 64, 8, 12345ULL + n_test);
        auto s2 = relax_stage2_only_cuda(s1.p_top, L_init, prof);
        FF_CHECK(sat_max_overlap(s2.p_top[0]) <= 0.0);

        auto cl = hybrid_close_candidate_cpp(s2.p_top[0], L_init, 0.020, 14, 6, 80, 6.0);
        auto cert = certify_single_candidate_native(n_test, cl.p_best, L_init + 0.05);
        FF_CHECK(cert.certified);
        FF_CHECK(sat_max_overlap(cl.p_best) <= 1e-12);
        std::printf("[Test 6] E2E n=%3d: init=%.6f -> S1=%.6f -> S2=%.6f -> closed=%.6f -> cert_lit=%s\n",
                    n_test, L_init, s1.L_top[0], s2.L_top[0], cl.L_best, cert.L_literal.substr(0, 14).c_str());

        if (!dump_csv_dir.empty()) {
            auto p = std::filesystem::path(dump_csv_dir) / ("closed_n" + std::to_string(n_test) + ".csv");
            std::ofstream f(p, std::ios::binary | std::ios::trunc);
            f << cert.csv_text;
        }
    }

    // -----------------------------------------------------------------------
    // Optional Benchmark Suite: GPU vs CPU-only (1-thread & all-cores)
    // -----------------------------------------------------------------------
    if (do_bench) {
        std::printf("\n=== Benchmark: %s GPU (%s) ===\n", prof0.name.c_str(), prof0.backend.c_str());
        struct BenchCase { int n; int B1; int B2; };
        std::vector<BenchCase> cases = {{39, 1024, 64}, {147, 1024, 64}, {500, 512, 32}};

        for (const auto& bc : cases) {
            auto seeds = make_candidate_batch(bc.n, 32, 1.03, 0.12, 9001ULL + bc.n);
            double L_ref = bounding_extent(seeds[0]);
            auto prof = detect_cuda_profile_native(bc.n, 0);
            prof.stage1_steps = 280;
            prof.stage2_alm_outer = 6;
            prof.stage2_lbfgs_iters = 24;

            // Warmup GPU
            (void)relax_stage1_only_cuda(seeds, L_ref, prof, 64, 16, 7ULL);
            (void)relax_stage2_only_cuda({seeds[0], seeds[1]}, L_ref, prof);

            // Stage 1 GPU
            auto t0 = std::chrono::steady_clock::now();
            auto s1_gpu = relax_stage1_only_cuda(seeds, L_ref, prof, bc.B1, bc.B2, 101ULL);
            double s1_gpu_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            // Stage 2 GPU (on s1_gpu.p_top)
            auto t2 = std::chrono::steady_clock::now();
            auto s2_gpu = relax_stage2_only_cuda(s1_gpu.p_top, L_ref, prof);
            double s2_gpu_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();

            if (gpu_only_bench) {
                std::printf("\nn=%d (B1=%d x 280 steps, B2=%d x 6x24 ALM+L-BFGS):\n", bc.n, bc.B1, bc.B2);
                std::printf("  Stage 1 | GPU: %7.1f ms (%6.0f/s, L=%.6f)\n",
                            s1_gpu_sec * 1e3, bc.B1 / s1_gpu_sec, s1_gpu.L_top[0]);
                std::printf("  Stage 2 | GPU: %7.1f ms (%6.0f/s, L=%.6f)\n",
                            s2_gpu_sec * 1e3, bc.B2 / s2_gpu_sec, s2_gpu.L_top[0]);
                continue;
            }

            // Stage 1 CPU multi-thread
            auto t1 = std::chrono::steady_clock::now();
            auto s1_cpu_mt = relax_stage1_cpu_ref(seeds, L_ref, prof, bc.B1, bc.B2, 101ULL, hw_threads);
            double s1_cpu_mt_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();

            // Stage 1 CPU 1-thread (scaled on smaller batch if large n to keep runtime reasonable)
            int B1_1t = (bc.n >= 500) ? 32 : 128;
            auto t1s = std::chrono::steady_clock::now();
            (void)relax_stage1_cpu_ref(seeds, L_ref, prof, B1_1t, 16, 101ULL, 1);
            double s1_cpu_1t_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1s).count()
                                   * (static_cast<double>(bc.B1) / B1_1t);

            // Stage 2 CPU multi-thread (on same s1_gpu.p_top)
            auto t3 = std::chrono::steady_clock::now();
            auto s2_cpu_mt = relax_stage2_cpu_ref_f64(s1_gpu.p_top, L_ref, prof, hw_threads);
            double s2_cpu_mt_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t3).count();

            // Stage 2 CPU 1-thread (scaled on smaller batch)
            int B2_1t = std::min(bc.B2, (bc.n >= 500) ? 4 : 8);
            std::vector<Layout> sub2(s1_gpu.p_top.begin(), s1_gpu.p_top.begin() + B2_1t);
            auto t3s = std::chrono::steady_clock::now();
            (void)relax_stage2_cpu_ref_f64(sub2, L_ref, prof, 1);
            double s2_cpu_1t_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t3s).count()
                                   * (static_cast<double>(bc.B2) / B2_1t);

            std::printf("\nn=%d (B1=%d x 280 steps, B2=%d x 6x24 ALM+L-BFGS):\n", bc.n, bc.B1, bc.B2);
            std::printf("  Stage 1 | GPU: %7.1f ms (%6.0f/s, L=%.6f) | CPU %dT: %8.1f ms (%5.0f/s) [%.1fx] | CPU 1T: %9.1f ms (%4.0f/s) [%.1fx]\n",
                        s1_gpu_sec * 1e3, bc.B1 / s1_gpu_sec, s1_gpu.L_top[0],
                        hw_threads, s1_cpu_mt_sec * 1e3, bc.B1 / s1_cpu_mt_sec, s1_cpu_mt_sec / s1_gpu_sec,
                        s1_cpu_1t_sec * 1e3, bc.B1 / s1_cpu_1t_sec, s1_cpu_1t_sec / s1_gpu_sec);
            std::printf("  Stage 2 | GPU: %7.1f ms (%6.0f/s, L=%.6f) | CPU %dT: %8.1f ms (%5.0f/s, L=%.6f) [%.1fx] | CPU 1T: %9.1f ms (%4.0f/s) [%.1fx]\n",
                        s2_gpu_sec * 1e3, bc.B2 / s2_gpu_sec, s2_gpu.L_top[0],
                        hw_threads, s2_cpu_mt_sec * 1e3, bc.B2 / s2_cpu_mt_sec, s2_cpu_mt.L_top[0], s2_cpu_mt_sec / s2_gpu_sec,
                        s2_cpu_1t_sec * 1e3, bc.B2 / s2_cpu_1t_sec, s2_cpu_1t_sec / s2_gpu_sec);
        }
    }

    std::printf("\n[test_metal_vs_cpu] ALL PARITY & CERTIFICATION TESTS PASSED\n");
    return 0;
}
