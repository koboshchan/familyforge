#include "ff_families.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <unordered_map>

#if defined(__AVX2__)
#include <cstring>
#include <immintrin.h>
#include <type_traits>
#endif

namespace ff {
namespace {

static constexpr double BASE_ANGLES[11] = {
    0.0,
    0.16514867741462683,  // atan(1/6)
    0.19739555984988078,  // atan(1/5)
    0.24497866312686414,  // atan(1/4)
    0.3217505543966422,   // atan(1/3)
    0.3805063771123649,   // atan(2/5)
    0.4636476090008061,   // atan(1/2)
    0.5404195002705842,   // atan(3/5)
    0.5880026035475675,   // atan(2/3)
    0.6435011087932844,   // atan(3/4)
    QUARTER_PI,
};

std::string normalize_family_alias(const std::string& fam) {
    if (fam == "ocean_dual_axis_konig") return "dual_axis_konig";
    if (fam == "ocean_soft_triple_konig") return "soft_triple_konig";
    return fam;
}

std::unordered_map<int, std::vector<Layout>> collect_donors_by_m(
    int n,
    const std::vector<Layout>& parent_layouts,
    const MainBank* main_bank) {
    std::unordered_map<int, std::vector<Layout>> by_m;
    for (const auto& arr : parent_layouts) {
        if (arr.size() >= 2) {
            by_m[static_cast<int>(arr.size())].push_back(center_box(arr).first);
        }
    }
    if (main_bank) {
        int k = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(std::max(2, n)))));
        int km = k - 1;
        int s = n - km * km;
        int wanted[] = {
            n, n - 2, n - 1, n + 1, n + 2, n + 3,
            k * k + s, k * k + s - 1, k * k + s + 1,
            (k + 1) * (k + 1) + s,
            (k >= 4) ? ((k - 2) * (k - 2) + s) : -1
        };
        for (int m : wanted) {
            if (m >= 2 && m <= 1000) {
                auto it = main_bank->layouts.find(m);
                if (it != main_bank->layouts.end()) {
                    by_m[m].push_back(center_box(it->second).first);
                }
            }
        }
    }
    return by_m;
}

Layout adjust_exact_count(const Layout& p, int target_n, double L_box, std::mt19937_64& rng) {
    if (static_cast<int>(p.size()) == target_n) return p;
    if (static_cast<int>(p.size()) > target_n) {
        if ((rng() & 3) != 0) {
            if (auto comp = compact_k_subset(p, target_n)) {
                return center_box(comp->first).first;
            }
        }
        return center_box(drop_excess_smart(box_0L(p).first, static_cast<int>(p.size()) - target_n)).first;
    }

    Layout cur = center_box(p).first;
    int add = target_n - static_cast<int>(cur.size());
    double half = std::max(0.5, 0.5 * L_box - 0.52);
    std::uniform_real_distribution<double> uni(-half, half);

    double dom_ang = 0.0;
    for (const auto& s : cur) {
        if (std::abs(fold_angle_pm_pi4(s.a)) > 0.008) { dom_ang = s.a; break; }
    }

    for (int k = 0; k < add; ++k) {
        Pose best_pt{0.0, 0.0, dom_ang};
        double best_d2 = -1.0;
        for (int tr = 0; tr < 96; ++tr) {
            double cx = uni(rng), cy = uni(rng);
            double md2 = 1e30;
            for (const auto& s : cur) {
                double dx = cx - s.x, dy = cy - s.y;
                md2 = std::min(md2, dx * dx + dy * dy);
            }
            if (md2 > best_d2) {
                best_d2 = md2;
                best_pt = {cx, cy, (md2 < 0.90) ? dom_ang : 0.0};
            }
        }
        cur.push_back(best_pt);
    }
    return center_box(cur).first;
}

Layout peel_one_shell_step(const Layout& donor, std::mt19937_64& rng) {
    auto [q, L] = center_box(donor);
    auto pick_cut = [&](int axis) {
        double best_c = -0.5 * L + 0.5;
        double best_sc = -1e9;
        std::uniform_real_distribution<double> u(0.0, 1.4);
        int steps = std::max(4, static_cast<int>(std::round(L)));
        for (int i = 0; i < steps; ++i) {
            double c = -0.5 * L + 0.5 + (L - 1.0) * (i / static_cast<double>(std::max(1, steps - 1)));
            int n_ax = 0, n_tl = 0;
            for (const auto& s : q) {
                double v = (axis == 0) ? s.x : s.y;
                if (std::abs(v - c) < 0.52) {
                    if (std::abs(fold_angle_pm_pi4(s.a)) < 0.006) ++n_ax;
                    else ++n_tl;
                }
            }
            double wb = (std::abs(std::abs(c) - (0.5 * L - 0.5)) < 0.40) ? 1.8 : 0.0;
            double sc = n_ax * 1.3 - n_tl * 2.2 + wb + u(rng);
            if (sc > best_sc) { best_sc = sc; best_c = c; }
        }
        return best_c;
    };

    double xc = pick_cut(0);
    double yc = pick_cut(1);
    Layout kept;
    kept.reserve(q.size());
    for (const auto& s : q) {
        if (std::abs(s.x - xc) < 0.50 || std::abs(s.y - yc) < 0.50) continue;
        Pose ns = s;
        ns.x += (ns.x > xc) ? -0.50 : 0.50;
        ns.y += (ns.y > yc) ? -0.50 : 0.50;
        kept.push_back(ns);
    }
    kept = center_box(kept).first;
    double L_goal = std::max(2.0, L - 0.995);
    for (auto& s : kept) {
        double h = half_extent(s.a);
        double lim = std::max(0.05, 0.5 * L_goal - h);
        s.x = std::clamp(s.x, -lim, lim);
        s.y = std::clamp(s.y, -lim, lim);
    }
    return center_box(kept).first;
}

std::pair<std::vector<Layout>, std::vector<std::string>> gen_motif_shell_peel_cpp(
    int n, double L_ref, int B, uint64_t seed, const std::vector<Layout>& parents, const MainBank* bank) {
    std::mt19937_64 rng(seed ^ 0xA5A5F0F012345678ull);
    auto by_m = collect_donors_by_m(n, parents, bank);
    int k = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(std::max(2, n)))));
    int km = k - 1;
    int s = n - km * km;

    struct Spec { int m; int mode; Layout arr; };
    std::vector<Spec> specs;
    for (int ds : {0, -1, 1}) {
        int st = s + ds;
        if (st < 1) continue;
        int m_up1 = k * k + st;
        if (m_up1 < (k + 1) * (k + 1) && by_m.count(m_up1)) {
            for (size_t i = 0; i < std::min<size_t>(2, by_m[m_up1].size()); ++i) specs.push_back({m_up1, 1, by_m[m_up1][i]});
        }
        int m_up2 = (k + 1) * (k + 1) + st;
        if (ds == 0 && m_up2 < (k + 2) * (k + 2) && by_m.count(m_up2)) {
            specs.push_back({m_up2, 2, by_m[m_up2][0]});
        }
    }
    if (specs.empty()) {
        return generate_family_batch_cpu("motif_step_surgical", n, L_ref, B, seed + 17, parents, bank);
    }

    std::vector<Layout> out(B);
    std::vector<std::string> genomes(B);
    std::normal_distribution<double> norm(0.0, 1.0);
    for (int b = 0; b < B; ++b) {
        const auto& sp = specs[rng() % specs.size()];
        int sym = static_cast<int>(rng() & 7);
        Layout w = apply_d4_centered(sp.arr, sym);
        w = peel_one_shell_step(w, rng);
        if (sp.mode == 2) w = peel_one_shell_step(w, rng);
        w = adjust_exact_count(w, n, L_ref, rng);
        double jxy = (b % 3 == 0) ? 0.002 : ((b % 3 == 1) ? 0.006 : 0.011);
        for (auto& p : w) {
            p.x = p.x * 0.998 + norm(rng) * jxy;
            p.y = p.y * 0.998 + norm(rng) * jxy;
            p.a += norm(rng) * jxy * 1.2;
        }
        out[b] = center_box(w).first;
        genomes[b] = "msp_cpp;src=" + std::to_string(sp.m) + ";sym=" + std::to_string(sym);
    }
    return {std::move(out), std::move(genomes)};
}

// Identify indices of tilted/defect squares (|fold_angle(a)| > 0.006) plus wall-pinched squares.
std::vector<int> collect_defect_anchors(const Layout& w, double L_box) {
    std::vector<int> tilted, boundary;
    tilted.reserve(w.size());
    boundary.reserve(w.size());
    const double wall_thr = 0.5 * L_box - 0.04;
    for (int i = 0; i < static_cast<int>(w.size()); ++i) {
        if (std::abs(fold_angle_pm_pi4(w[i].a)) > 0.006) {
            tilted.push_back(i);
        } else {
            double h = half_extent(w[i].a);
            if (std::abs(w[i].x) + h >= wall_thr || std::abs(w[i].y) + h >= wall_thr) {
                boundary.push_back(i);
            }
        }
    }
    if (!tilted.empty()) return tilted;
    return boundary;
}

std::pair<std::vector<Layout>, std::vector<std::string>> gen_motif_step_surgical_cpp(
    int n, double L_ref, int B, uint64_t seed, const std::vector<Layout>& parents, const MainBank* bank) {
    std::mt19937_64 rng(seed ^ 0x33445566778899AAull);
    auto by_m = collect_donors_by_m(n, parents, bank);
    std::vector<Layout> donors;
    for (int m : {n + 1, n + 2, n + 3, n, n - 1}) {
        if (by_m.count(m)) {
            for (const auto& d : by_m[m]) donors.push_back(d);
        }
    }
    if (donors.empty()) {
        return generate_family_batch_cpu("interior_grain_junction", n, L_ref, B, seed, parents, bank);
    }

    std::vector<Layout> out(B);
    std::vector<std::string> genomes(B);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    for (int b = 0; b < B; ++b) {
        Layout w = apply_d4_centered(donors[rng() % donors.size()], static_cast<int>(rng() & 7));
        int src_m = static_cast<int>(w.size());
        int mode = b & 3;
        double pocket_cx = 0.0, pocket_cy = 0.0;
        bool has_pocket = false;

        if (src_m > n) {
            if (mode == 0) {
                if (auto comp = compact_k_subset(w, n)) {
                    w = center_box(comp->first).first;
                }
            }
            while (static_cast<int>(w.size()) > n) {
                double wL = bounding_extent(w);
                int drop_i = static_cast<int>(rng() % w.size());
                // Mode 1 & 3: bias deletion toward boundary-blocking or tilted seam squares
                if (mode == 1 || mode == 3) {
                    double best_sc = -1e9;
                    for (int tr = 0; tr < 10; ++tr) {
                        int cand = static_cast<int>(rng() % w.size());
                        const auto& sq = w[cand];
                        double h = half_extent(sq.a);
                        double edge = std::max(std::abs(sq.x) + h, std::abs(sq.y) + h) - 0.5 * wL;
                        double tilt = std::abs(fold_angle_pm_pi4(sq.a));
                        double sc = edge * 6.0 + ((tilt > 0.008) ? 0.35 : 0.0) + u01(rng) * 0.45;
                        if (sc > best_sc) {
                            best_sc = sc;
                            drop_i = cand;
                        }
                    }
                }
                Pose victim = w[drop_i];
                pocket_cx = victim.x;
                pocket_cy = victim.y;
                has_pocket = true;
                w.erase(w.begin() + drop_i);
                double pull_amp = (mode == 1 || mode == 3) ? 0.20 : 0.10;
                double pull_r2 = (mode == 1 || mode == 3) ? 3.2 : 2.3;
                for (auto& s : w) {
                    double dx = victim.x - s.x, dy = victim.y - s.y;
                    double d2 = dx * dx + dy * dy;
                    double pull = pull_amp * std::exp(-d2 / pull_r2);
                    s.x += dx * pull;
                    s.y += dy * pull;
                }
            }
        } else if (src_m < n) {
            w = adjust_exact_count(w, n, L_ref, rng);
        }

        if (mode == 3 || (src_m == n && mode == 2)) {
            // Defect-targeted localized pocket perturbation: preserve exterior crystal while unlocking a tilted/defect pocket
            if (!has_pocket && !w.empty()) {
                auto defects = collect_defect_anchors(w, bounding_extent(w));
                int a_idx = (!defects.empty() && (rng() & 3) != 0)
                    ? defects[rng() % defects.size()]
                    : static_cast<int>(rng() % w.size());
                pocket_cx = w[a_idx].x;
                pocket_cy = w[a_idx].y;
            }
            double rad = 2.4 + 2.0 * u01(rng);
            double rad2 = rad * rad;
            double j_in = (mode == 3) ? 0.011 : 0.0065;
            for (auto& s : w) {
                double dx = s.x - pocket_cx, dy = s.y - pocket_cy;
                double d2 = dx * dx + dy * dy;
                double j = (d2 <= rad2) ? j_in : 0.00020;
                s.x = s.x * 0.9996 + norm(rng) * j;
                s.y = s.y * 0.9996 + norm(rng) * j;
                s.a += norm(rng) * j * 1.25;
            }
        } else {
            double jxy = (mode == 0) ? 0.0007 : ((mode == 1) ? 0.0028 : 0.0080);
            double scale = (mode == 0) ? 0.9993 : 0.9986;
            for (auto& s : w) {
                s.x = s.x * scale + norm(rng) * jxy;
                s.y = s.y * scale + norm(rng) * jxy;
                s.a += norm(rng) * jxy * 1.3;
            }
        }
        out[b] = center_box(w).first;
        genomes[b] = "mss_cpp;src=" + std::to_string(src_m) + ";m=" + std::to_string(mode);
    }
    return {std::move(out), std::move(genomes)};
}

std::pair<std::vector<Layout>, std::vector<std::string>> gen_motif_param_evolve_cpp(
    int n, double L_ref, int B, uint64_t seed, const std::vector<Layout>& parents, const MainBank* bank) {
    std::mt19937_64 rng(seed ^ 0x55AA55AA11223344ull);
    auto by_m = collect_donors_by_m(n, parents, bank);
    std::vector<Layout> exact = by_m.count(n) ? by_m[n] : std::vector<Layout>{};
    if (exact.empty()) {
        return gen_motif_step_surgical_cpp(n, L_ref, B, seed, parents, bank);
    }

    std::vector<Layout> out(B);
    std::vector<std::string> genomes(B);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::uniform_real_distribution<double> d_ang(-0.045, 0.045);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    for (int b = 0; b < B; ++b) {
        Layout w = apply_d4_centered(exact[b % exact.size()], static_cast<int>(rng() & 7));
        double wL = bounding_extent(w);
        auto defects = collect_defect_anchors(w, wL);
        double delta_theta = d_ang(rng);
        int mode = b & 3;

        auto pick_anchor = [&]() -> int {
            if (!defects.empty() && (rng() & 3) != 0) {
                return defects[rng() % defects.size()];
            }
            return static_cast<int>(rng() % w.size());
        };

        int a1 = pick_anchor();
        double pcx = w[a1].x, pcy = w[a1].y, pa = fold_angle_pm_pi4(w[a1].a);

        if (mode == 0 && !defects.empty()) {
            // Mode 0: Coherent Tilted-Grain Cluster Evolution (rigidly shift + micro-rotate one tilted domain)
            double grain_r2 = (3.4 + 2.0 * u01(rng));
            grain_r2 *= grain_r2;
            double dth = delta_theta * 0.45;
            double cs = std::cos(dth), sn = std::sin(dth);
            double shift_x = norm(rng) * 0.008;
            double shift_y = norm(rng) * 0.008;
            for (auto& s : w) {
                double dx = s.x - pcx, dy = s.y - pcy;
                double fa = fold_angle_pm_pi4(s.a);
                bool same_grain = (dx * dx + dy * dy <= grain_r2) &&
                                  (std::abs(fa) > 0.006) &&
                                  (std::abs(fa - pa) < 0.14);
                if (same_grain) {
                    s.x = pcx + (dx * cs - dy * sn) * 0.9992 + shift_x + norm(rng) * 0.0018;
                    s.y = pcy + (dx * sn + dy * cs) * 0.9992 + shift_y + norm(rng) * 0.0018;
                    s.a += dth + norm(rng) * 0.0022;
                } else if (dx * dx + dy * dy <= grain_r2 * 1.35) {
                    // Interface ring around grain gets light relaxation freedom
                    s.x = s.x * 0.9996 + norm(rng) * 0.0024;
                    s.y = s.y * 0.9996 + norm(rng) * 0.0024;
                    s.a += norm(rng) * 0.0030;
                } else {
                    s.x *= 0.9997;
                    s.y *= 0.9997;
                }
            }
        } else if (mode == 2 && defects.size() >= 2) {
            // Mode 2: Dual-Pocket Joint Defect Relief (relieve two distinct defect pockets simultaneously)
            int a2 = defects[rng() % defects.size()];
            double p2x = w[a2].x, p2y = w[a2].y;
            double r2 = (2.3 + 1.2 * u01(rng));
            r2 *= r2;
            for (auto& s : w) {
                double d1 = (s.x - pcx) * (s.x - pcx) + (s.y - pcy) * (s.y - pcy);
                double d2 = (s.x - p2x) * (s.x - p2x) + (s.y - p2y) * (s.y - p2y);
                if (d1 <= r2 || d2 <= r2) {
                    bool is_tilted = std::abs(fold_angle_pm_pi4(s.a)) > 0.006;
                    if (is_tilted) s.a += delta_theta * 0.6;
                    else if ((rng() % 10) == 0) s.a += BASE_ANGLES[1 + (rng() % 6)] * ((rng() & 1) ? 1.0 : -1.0);
                    s.x = s.x * 0.9995 + norm(rng) * 0.0075;
                    s.y = s.y * 0.9995 + norm(rng) * 0.0075;
                    s.a += norm(rng) * 0.0090;
                } else {
                    s.x *= 0.9997;
                    s.y *= 0.9997;
                }
            }
        } else if (mode == 3) {
            // Mode 3: Single Defect-Seam Pocket Surgery (anchored on tilted/defect seam!)
            double rad2 = (2.6 + 2.0 * u01(rng));
            rad2 *= rad2;
            for (auto& s : w) {
                bool in_pocket = ((s.x - pcx) * (s.x - pcx) + (s.y - pcy) * (s.y - pcy)) <= rad2;
                bool is_tilted = std::abs(fold_angle_pm_pi4(s.a)) > 0.006;
                if (in_pocket) {
                    if (is_tilted) s.a += delta_theta * 0.7;
                    else if ((rng() % 8) == 0) s.a += BASE_ANGLES[1 + (rng() % 6)] * ((rng() & 1) ? 1.0 : -1.0);
                    s.x = s.x * 0.9996 + norm(rng) * 0.0085;
                    s.y = s.y * 0.9996 + norm(rng) * 0.0085;
                    s.a += norm(rng) * 0.009;
                } else {
                    s.x *= 0.9997;
                    s.y *= 0.9997;
                }
            }
        } else {
            // Mode 1 (or fallback when no tilted squares): alternating ultra-fine & medium tilted-angle evolution
            const bool fine = ((b & 4) == 0);
            for (auto& s : w) {
                bool is_tilted = std::abs(fold_angle_pm_pi4(s.a)) > 0.006;
                if (is_tilted) {
                    s.a += delta_theta * (fine ? 0.35 : 0.90);
                } else if (!fine && (rng() % 24) == 0) {
                    s.a += BASE_ANGLES[1 + (rng() % 6)] * ((rng() & 1) ? 1.0 : -1.0);
                }
                double j = fine ? 0.0010 : 0.0045;
                double sc = fine ? 0.9994 : 0.9988;
                s.x = s.x * sc + norm(rng) * j;
                s.y = s.y * sc + norm(rng) * j;
                s.a += norm(rng) * j;
            }
        }
        out[b] = center_box(w).first;
        genomes[b] = "mpe_cpp;m=" + std::to_string(mode);
    }
    return {std::move(out), std::move(genomes)};
}

std::pair<std::vector<Layout>, std::vector<std::string>> gen_cross_elite_graft_cpp(
    int n, double L_ref, int B, uint64_t seed, const std::vector<Layout>& parents, const MainBank* bank) {
    std::vector<Layout> pool;
    for (const auto& p : parents) {
        if (static_cast<int>(p.size()) >= std::max(4, n - 4)) pool.push_back(center_box(p).first);
    }
    if (pool.size() < 2 && bank) {
        for (int m : {n, n + 1, n - 1, n + 2}) {
            auto it = bank->layouts.find(m);
            if (it != bank->layouts.end()) pool.push_back(center_box(it->second).first);
        }
    }
    if (pool.size() < 2) {
        return gen_motif_param_evolve_cpp(n, L_ref, B, seed, parents, bank);
    }

    std::mt19937_64 rng(seed ^ 0x7711223344556688ull);
    std::uniform_real_distribution<double> u_phi(-PI, PI);
    std::uniform_real_distribution<double> u_frac(0.32, 0.68);
    std::normal_distribution<double> jit(0.0, 0.006);

    std::vector<Layout> out(B);
    std::vector<std::string> genomes(B);
    const size_t np = pool.size();

    for (int b = 0; b < B; ++b) {
        size_t ia = rng() % np;
        size_t ib = (ia + 1 + (rng() % (np - 1))) % np;
        Layout pa = apply_d4_centered(pool[ia], static_cast<int>(rng() & 7));
        Layout pb = apply_d4_centered(pool[ib], static_cast<int>(rng() & 7));

        double phi = u_phi(rng);
        double cp = std::cos(phi), sp = std::sin(phi);
        double cut = (u_frac(rng) - 0.5) * L_ref * 0.85;

        Layout ka, cb;
        for (const auto& s : pa) if (s.x * cp + s.y * sp <= cut + 0.08) ka.push_back(s);
        for (const auto& s : pb) if (s.x * cp + s.y * sp > cut - 0.12) cb.push_back(s);

        Layout merged = box_0L(ka).first;
        // Re-box both into [0, L_ref]^2 and use exact König MIS merge!
        double half_L = 0.5 * L_ref;
        Layout ka0 = ka, cb0 = cb;
        for (auto& s : ka0) { s.x += half_L; s.y += half_L; }
        for (auto& s : cb0) { s.x += half_L; s.y += half_L; }
        merged = konig_mis_merge(ka0, cb0, 0.020);

        Layout fin = adjust_exact_count(center_box(merged).first, n, L_ref, rng);
        for (auto& s : fin) {
            s.x += jit(rng);
            s.y += jit(rng);
            s.a += jit(rng);
        }
        out[b] = center_box(fin).first;
        genomes[b] = "xeg_cpp;pa=" + std::to_string(ia) + ";pb=" + std::to_string(ib);
    }
    return {std::move(out), std::move(genomes)};
}

std::pair<std::vector<Layout>, std::vector<std::string>> gen_literature_lattice_cpp(
    const std::string& family, int n, double L_ref, int B, uint64_t seed) {
    std::mt19937_64 rng(seed ^ 0xCAFEBABE12345678ull);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> jit(0.0, 0.012);

    std::vector<Layout> out(B);
    std::vector<std::string> genomes(B);
    int rad = static_cast<int>(std::ceil(0.8 * L_ref)) + 2;

    for (int b = 0; b < B; ++b) {
        double th1 = BASE_ANGLES[rng() % 11];
        double th2 = BASE_ANGLES[rng() % 11];
        double phi = (u01(rng) * 2.0 - 1.0) * PI;
        double cp = std::cos(phi), sp = std::sin(phi);
        double cut = (u01(rng) - 0.5) * 0.4 * L_ref;
        double px = u01(rng) - 0.5, py = u01(rng) - 0.5;

        struct Cand { double sc; Pose p; };
        std::vector<Cand> cands;
        for (int g = 0; g < 2; ++g) {
            double th = (g == 0) ? th1 : th2;
            double ct = std::cos(th), st = std::sin(th);
            for (int iu = -rad; iu <= rad; ++iu) {
                for (int iv = -rad; iv <= rad; ++iv) {
                    double u = (iu + px) * 1.002;
                    double v = (iv + py) * 1.002;
                    double x = u * ct - v * st;
                    double y = u * st + v * ct;
                    double h = half_extent(th);
                    double margin = std::min(0.5 * L_ref - (std::abs(x) + h), 0.5 * L_ref - (std::abs(y) + h));
                    if (margin < -0.22) continue;
                    double side = x * cp + y * sp - cut;
                    bool right_grain = (g == 0) ? (side <= 0.0) : (side > 0.0);
                    if (!right_grain && std::abs(side) > 0.15) continue;
                    double sc = (right_grain ? 10.0 : 2.0) + margin * 3.0 - 0.02 * std::hypot(x, y);
                    cands.push_back({sc, {x + jit(rng), y + jit(rng), th + jit(rng)}});
                }
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.sc > b.sc; });
        Layout lay;
        lay.reserve(n);
        constexpr int G_DIM = 96;
        constexpr double G_INV = 1.0 / 0.56;
        const double g_ox = -0.6 * L_ref - 2.0;
        const double g_oy = -0.6 * L_ref - 2.0;
        std::array<int32_t, G_DIM * G_DIM> g_head;
        g_head.fill(-1);
        std::vector<int32_t> g_next;
        g_next.reserve(n);
        for (const auto& c : cands) {
            if (static_cast<int>(lay.size()) >= n) break;
            // Avoid direct center superposition (< sqrt(0.30) ~ 0.548) in O(1) via 2D grid
            int cx = std::clamp(static_cast<int>((c.p.x - g_ox) * G_INV), 0, G_DIM - 1);
            int cy = std::clamp(static_cast<int>((c.p.y - g_oy) * G_INV), 0, G_DIM - 1);
            bool clash = false;
            for (int dy = -1; dy <= 1 && !clash; ++dy) {
                int ny = cy + dy;
                if (ny < 0 || ny >= G_DIM) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = cx + dx;
                    if (nx < 0 || nx >= G_DIM) continue;
                    for (int j = g_head[ny * G_DIM + nx]; j >= 0; j = g_next[j]) {
                        const auto& e = lay[j];
                        if ((c.p.x - e.x) * (c.p.x - e.x) + (c.p.y - e.y) * (c.p.y - e.y) < 0.30) {
                            clash = true;
                            break;
                        }
                    }
                    if (clash) break;
                }
            }
            if (!clash) {
                int idx = static_cast<int>(lay.size());
                lay.push_back(c.p);
                int cell = cy * G_DIM + cx;
                g_next.push_back(g_head[cell]);
                g_head[cell] = idx;
            }
        }
        while (static_cast<int>(lay.size()) < n) {
            lay.push_back({(u01(rng) - 0.5) * (L_ref - 1.0), (u01(rng) - 0.5) * (L_ref - 1.0), th1});
        }
        out[b] = apply_d4_centered(lay, static_cast<int>(rng() & 7));
        genomes[b] = family + "_cpp;a1=" + std::to_string(th1).substr(0, 4);
    }
    return {std::move(out), std::move(genomes)};
}

// Fast single-layout analytic SAT + wall Adam pre-screen on CPU
std::pair<Layout, double> prescreen_adam_single(
    const Layout& p_init,
    double L_tgt,
    int steps,
    double lr_xy,
    double lr_ang) {
    Layout p = center_box(p_init).first;
    const int n = static_cast<int>(p.size());
    if (n <= 1 || steps <= 0) {
        double mv = std::max(0.0, sat_max_overlap(p));
        return {p, bounding_extent(p) / std::max(0.25, 1.0 - mv)};
    }

    double ext0 = bounding_extent(p);
    double L_start = (ext0 <= L_tgt * 1.003) ? std::max(L_tgt, ext0) : std::max(L_tgt * 1.015, ext0 * 0.995);
    int ramp = std::max(1, static_cast<int>(0.45 * steps));

    std::vector<Pose> m1(n), v2(n), grad(n);
    std::vector<double> c(n), s(n);
    SpatialGrid2D grid;

    constexpr double beta1 = 0.88, beta2 = 0.99, eps_a = 1e-8, eps2 = 1e-12;
    double b1_pow = 1.0, b2_pow = 1.0;

    for (int t = 1; t <= steps; ++t) {
        b1_pow *= beta1;
        b2_pow *= beta2;
        double L_cur = (t <= ramp) ? (L_start + (L_tgt - L_start) * (static_cast<double>(t) / ramp)) : L_tgt;
        double half_L = 0.5 * L_cur;

        for (int i = 0; i < n; ++i) {
            c[i] = std::cos(p[i].a);
            s[i] = std::sin(p[i].a);
            // Even with the smooth absolute value, a half extent is at most
            // sqrt(2 + 4 * eps2) / 2. Interior poses have no wall gradient.
            if (std::max(std::abs(p[i].x), std::abs(p[i].y)) + 0.708 < half_L) {
                grad[i] = {};
                continue;
            }
            double sc = std::sqrt(c[i] * c[i] + eps2);
            double ss = std::sqrt(s[i] * s[i] + eps2);
            double h = 0.5 * (sc + ss);
            double dh = 0.5 * c[i] * s[i] * (1.0 / ss - 1.0 / sc);
            double wx = std::max(0.0, std::abs(p[i].x) + h - half_L);
            double wy = std::max(0.0, std::abs(p[i].y) + h - half_L);
            double sx = (p[i].x > 0.0) ? 1.0 : ((p[i].x < 0.0) ? -1.0 : 0.0);
            double sy = (p[i].y > 0.0) ? 1.0 : ((p[i].y < 0.0) ? -1.0 : 0.0);
            grad[i] = {sx * wx, sy * wy, (wx + wy) * dh};
        }

        if (t == 1 || (t - 1) % 10 == 0) {
            grid.build(p, 1.50);
        }

        grid.for_each_close_pair(p, 1.48, [&](int i, int j) {
            double dx = p[i].x - p[j].x;
            double dy = p[i].y - p[j].y;
            double co = c[i] * c[j] + s[i] * s[j];
            double so = s[i] * c[j] - c[i] * s[j];

            double u = dx * c[i] + dy * s[i];
            double v = -dx * s[i] + dy * c[i];
            double w = dx * c[j] + dy * s[j];
            double z = -dx * s[j] + dy * c[j];
            double au = std::abs(u), av = std::abs(v), aw = std::abs(w), az = std::abs(z);
            double m = std::max(std::max(au, av), std::max(aw, az));
            // sqrt(x*x + eps2) <= abs(x) + 1e-6 for this smoothing.
            if (m > 0.5 * (1.000003 + std::abs(co) + std::abs(so))) return;
            double sco = std::sqrt(co * co + eps2);
            double sso = std::sqrt(so * so + eps2);
            double r = 0.5 * (1.0 + sco + sso);
            double ov = r - m;
            if (ov <= 0.0) return;

            bool is_u = (au >= m);
            bool is_v = (!is_u) && (av >= m);
            bool is_w = (!is_u) && (!is_v) && (aw >= m);
            double nx, ny;
            if (is_u) { double sg = (u >= 0.0 ? 1.0 : -1.0); nx = c[i] * sg; ny = s[i] * sg; }
            else if (is_v) { double sg = (v >= 0.0 ? 1.0 : -1.0); nx = -s[i] * sg; ny = c[i] * sg; }
            else if (is_w) { double sg = (w >= 0.0 ? 1.0 : -1.0); nx = c[j] * sg; ny = s[j] * sg; }
            else { double sg = (z >= 0.0 ? 1.0 : -1.0); nx = -s[j] * sg; ny = c[j] * sg; }

            double torque = 0.5 * co * so * (1.0 / sso - 1.0 / sco);
            double fx = nx * ov, fy = ny * ov;
            grad[i].x -= fx; grad[i].y -= fy;
            grad[j].x += fx; grad[j].y += fy;
            grad[i].a += torque * ov;
            grad[j].a -= torque * ov;
            if (is_u || is_v) {
                grad[i].a -= (dy * nx - dx * ny) * ov;
            } else {
                grad[j].a += (dy * nx - dx * ny) * ov;
            }
        });

        double cos_m = 0.06 + 0.94 * 0.5 * (1.0 + std::cos(PI * (t - 1) / std::max(1, steps - 1)));
        double bc1 = 1.0 - b1_pow;
        double bc2 = 1.0 - b2_pow;

        const double step_xy = cos_m * lr_xy / bc1;
        const double step_ang = cos_m * lr_ang / bc1;
        int i = 0;
#if defined(__AVX2__)
        // Four x,y,angle triples are exactly three AVX vectors. Use memcpy
        // to load and store the triples without aliasing across Pose objects.
        static_assert(std::is_trivially_copyable_v<Pose> && sizeof(Pose) == 3 * sizeof(double));
        const __m256d scale[3] = {
            _mm256_setr_pd(step_xy, step_xy, step_ang, step_xy),
            _mm256_setr_pd(step_xy, step_ang, step_xy, step_xy),
            _mm256_setr_pd(step_ang, step_xy, step_xy, step_ang)
        };
        for (; i + 3 < n; i += 4) {
            __m256d g[3], m[3], v[3], q[3];
            std::memcpy(g, &grad[i], sizeof(g));
            std::memcpy(m, &m1[i], sizeof(m));
            std::memcpy(v, &v2[i], sizeof(v));
            std::memcpy(q, &p[i], sizeof(q));
            for (int lane = 0; lane < 3; ++lane) {
                const auto clipped = _mm256_max_pd(_mm256_set1_pd(-10.0),
                    _mm256_min_pd(_mm256_set1_pd(10.0), g[lane]));
                m[lane] = _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(beta1), m[lane]),
                                        _mm256_mul_pd(_mm256_set1_pd(1.0 - beta1), clipped));
                v[lane] = _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(beta2), v[lane]),
                    _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(1.0 - beta2), clipped), clipped));
                const auto corrected = _mm256_div_pd(v[lane], _mm256_set1_pd(bc2));
                const auto denom = _mm256_add_pd(_mm256_sqrt_pd(corrected), _mm256_set1_pd(eps_a));
                q[lane] = _mm256_sub_pd(q[lane], _mm256_mul_pd(scale[lane], _mm256_div_pd(m[lane], denom)));
            }
            std::memcpy(&m1[i], m, sizeof(m));
            std::memcpy(&v2[i], v, sizeof(v));
            std::memcpy(&p[i], q, sizeof(q));
        }
#endif
        for (; i < n; ++i) {
            double gx = std::clamp(grad[i].x, -10.0, 10.0);
            double gy = std::clamp(grad[i].y, -10.0, 10.0);
            double ga = std::clamp(grad[i].a, -10.0, 10.0);

            m1[i].x = beta1 * m1[i].x + (1.0 - beta1) * gx;
            m1[i].y = beta1 * m1[i].y + (1.0 - beta1) * gy;
            m1[i].a = beta1 * m1[i].a + (1.0 - beta1) * ga;

            v2[i].x = beta2 * v2[i].x + (1.0 - beta2) * gx * gx;
            v2[i].y = beta2 * v2[i].y + (1.0 - beta2) * gy * gy;
            v2[i].a = beta2 * v2[i].a + (1.0 - beta2) * ga * ga;

            p[i].x -= step_xy * (m1[i].x / (std::sqrt(v2[i].x / bc2) + eps_a));
            p[i].y -= step_xy * (m1[i].y / (std::sqrt(v2[i].y / bc2) + eps_a));
            p[i].a -= step_ang * (m1[i].a / (std::sqrt(v2[i].a / bc2) + eps_a));
        }
    }

    p = center_box(p).first;
    double mv = std::max(0.0, sat_max_overlap(p));
    double est_L = bounding_extent(p) / std::max(0.25, 1.0 - mv);
    return {std::move(p), est_L};
}

}  // namespace

std::pair<std::vector<Layout>, std::vector<std::string>> generate_family_batch_cpu(
    const std::string& family_raw,
    int n,
    double L_ref,
    int B,
    uint64_t seed,
    const std::vector<Layout>& parent_layouts,
    const MainBank* main_bank) {
    const std::string family = normalize_family_alias(family_raw);
    if (family == "soft_triple_konig" || family == "dual_axis_konig") {
        auto scored = (family == "soft_triple_konig")
            ? search_soft_triple_konig_seeds(n, L_ref, B, seed, parent_layouts, main_bank)
            : search_dual_axis_konig_seeds(n, L_ref, B, seed, parent_layouts, main_bank);
        if (scored.empty()) {
            return gen_motif_shell_peel_cpp(n, L_ref, B, seed, parent_layouts, main_bank);
        }
        std::vector<Layout> out(B);
        std::vector<std::string> genomes(B);
        int k_uniq = std::min<int>(B, static_cast<int>(scored.size()));
        for (int i = 0; i < k_uniq; ++i) {
            out[i] = scored[i].q_centered;
            genomes[i] = scored[i].genome;
        }
        std::mt19937_64 rng(seed ^ 0x13579BDF2468ACE0ull);
        std::normal_distribution<double> norm(0.0, 1.0);
        int top_pool = std::min<int>(16, static_cast<int>(scored.size()));
        static constexpr double JXY[4] = {0.0003, 0.0009, 0.0022, 0.0050};
        static constexpr double JANG[4] = {0.0004, 0.0012, 0.0030, 0.0070};
        for (int b = k_uniq; b < B; ++b) {
            const auto& base = scored[b % top_pool];
            Layout w = base.q_centered;
            int tier = (b - k_uniq) & 3;
            for (auto& s : w) {
                s.x += norm(rng) * JXY[tier];
                s.y += norm(rng) * JXY[tier];
                s.a += norm(rng) * JANG[tier];
            }
            out[b] = center_box(w).first;
            genomes[b] = base.genome + ";jit=" + std::to_string(tier);
        }
        return {std::move(out), std::move(genomes)};
    }
    if (family == "motif_shell_peel") {
        return gen_motif_shell_peel_cpp(n, L_ref, B, seed, parent_layouts, main_bank);
    }
    if (family == "motif_step_surgical") {
        return gen_motif_step_surgical_cpp(n, L_ref, B, seed, parent_layouts, main_bank);
    }
    if (family == "motif_param_evolve") {
        return gen_motif_param_evolve_cpp(n, L_ref, B, seed, parent_layouts, main_bank);
    }
    if (family == "cross_elite_graft") {
        return gen_cross_elite_graft_cpp(n, L_ref, B, seed, parent_layouts, main_bank);
    }
    if (family == "mixed_motif" || family == "mixed_all") {
        static const char* FAMS[5] = {
            "soft_triple_konig", "dual_axis_konig",
            "motif_shell_peel", "motif_step_surgical", "motif_param_evolve"
        };
        std::vector<Layout> out;
        std::vector<std::string> gen;
        int per = std::max(1, B / 5);
        int rem = B;
        for (int i = 0; i < 5 && rem > 0; ++i) {
            int cnt = (i == 4) ? rem : std::min(per, rem);
            auto [pb, gb] = generate_family_batch_cpu(FAMS[i], n, L_ref, cnt, seed + 10007ull * (i + 1), parent_layouts, main_bank);
            for (auto& x : pb) out.push_back(std::move(x));
            for (auto& g : gb) gen.push_back(std::move(g));
            rem -= cnt;
        }
        return {std::move(out), std::move(gen)};
    }
    return gen_literature_lattice_cpp(family, n, L_ref, B, seed);
}

FamilySearchResult run_cpu_family_search_cpp(
    int n,
    const std::string& family_raw,
    double L_main,
    double best_L,
    uint64_t seed,
    int pack_size,
    const std::vector<Layout>& parent_layouts,
    const std::unordered_set<std::string>& known_basins,
    const MainBank* main_bank,
    int oversample,
    int prescreen_steps,
    FastCloseCallback fast_closer) {
    auto t0 = std::chrono::steady_clock::now();
    const std::string family = normalize_family_alias(family_raw);
    FamilySearchResult res;
    res.n = n;
    res.family = family;

    double L_ref = (best_L > 0.0) ? std::min(L_main, best_L) : L_main;
    std::unordered_set<std::string> seen = known_basins;
    bool is_konig = (family == "soft_triple_konig" || family == "dual_axis_konig");

    std::vector<Layout> direct_pack;
    std::vector<std::string> direct_genomes;
    std::vector<double> direct_ests;

    if (is_konig) {
        auto raw_konig = (family == "soft_triple_konig")
            ? search_soft_triple_konig_seeds(n, L_ref, pack_size, seed, parent_layouts, main_bank)
            : search_dual_axis_konig_seeds(n, L_ref, pack_size, seed, parent_layouts, main_bank);
        int max_verbatim = std::max(4, pack_size / 2);
        int tried_sqp = 0;

        for (const auto& sc : raw_konig) {
            if (sc.L_box > L_ref + 0.015 || sc.max_ov > 0.038) continue;
            std::string hq = layout_basin_hash(sc.q_centered);
            if (seen.count(hq)) {
                ++res.skipped_known_basins;
                continue;
            }
            if (fast_closer && tried_sqp < 1 && sc.L_box <= L_ref + 0.0025 && sc.max_ov <= 0.035 && n <= 750) {
                ++tried_sqp;
                if (auto dc = fast_closer(sc.q_centered, L_ref, sc.genome)) {
                    if (dc->L_best <= L_main + 0.020 && !seen.count(dc->graph_hash)) {
                        seen.insert(dc->graph_hash);
                        direct_pack.push_back(dc->p_best);
                        direct_genomes.push_back(dc->genome);
                        direct_ests.push_back(dc->L_best);
                        res.direct_closed.push_back(std::move(*dc));
                        if (static_cast<int>(direct_pack.size()) >= max_verbatim) break;
                    }
                }
            }
            if (!seen.count(hq)) {
                seen.insert(hq);
                direct_pack.push_back(sc.q_centered);
                direct_genomes.push_back(sc.genome);
                direct_ests.push_back(sc.L_box / std::max(0.25, 1.0 - sc.max_ov));
                if (static_cast<int>(direct_pack.size()) >= max_verbatim) break;
            }
        }
    }

    int rem_need = std::max(4, pack_size - static_cast<int>(direct_pack.size()));
    int B_pre = std::max(rem_need * std::max(1, oversample), rem_need + 12);

    auto [p_init, genomes] = generate_family_batch_cpu(
        family, n, L_ref, B_pre, seed + 131ull, parent_layouts, main_bank);

    double L_tgt = std::max(std::sqrt(static_cast<double>(n)) + 1e-4, L_ref - 0.0025);
    int eff_steps = is_konig ? std::min(prescreen_steps, 16) : prescreen_steps;
    double lr_xy = is_konig ? 0.018 : 0.048;
    double lr_ang = is_konig ? 0.024 : 0.065;

    struct PreItem { double est_L; int idx; Layout p; };
    std::vector<PreItem> pre(B_pre);
    for (int i = 0; i < B_pre; ++i) {
        auto [pp, est] = prescreen_adam_single(p_init[i], L_tgt, eff_steps, lr_xy, lr_ang);
        pre[i] = {est, i, std::move(pp)};
    }
    std::sort(pre.begin(), pre.end(), [](const PreItem& a, const PreItem& b) { return a.est_L < b.est_L; });

    res.pack = std::move(direct_pack);
    res.genomes = std::move(direct_genomes);
    for (double e : direct_ests) res.seed_best_L = std::min(res.seed_best_L, e);

    for (auto& item : pre) {
        if (static_cast<int>(res.pack.size()) >= pack_size) break;
        if (!std::isfinite(item.est_L)) continue;
        std::string h = layout_basin_hash(item.p);
        if (seen.count(h)) {
            ++res.skipped_known_basins;
            continue;
        }
        seen.insert(h);
        res.seed_best_L = std::min(res.seed_best_L, item.est_L);
        res.pack.push_back(std::move(item.p));
        res.genomes.push_back(genomes[item.idx]);
    }

    if (res.pack.empty() && !pre.empty()) {
        int take = std::min<int>(pack_size, static_cast<int>(pre.size()));
        for (int i = 0; i < take; ++i) {
            res.seed_best_L = std::min(res.seed_best_L, pre[i].est_L);
            res.pack.push_back(std::move(pre[i].p));
            res.genomes.push_back(genomes[pre[i].idx]);
        }
    }

    res.attempts = B_pre + static_cast<int>(direct_ests.size());
    res.wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

std::vector<RankedTarget> rank_trend_anomaly_targets_cpp(
    const MainBank& bank,
    int max_targets,
    int min_n) {
    std::vector<RankedTarget> records;
    for (int n = std::max(2, min_n); n <= 1000; ++n) {
        auto it = bank.sides.find(n);
        if (it == bank.sides.end()) continue;
        int k = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(n))));
        if (k * k == n) continue;
        int km = k - 1;
        int s = n - km * km;
        double L = it->second;
        double frac = L - km;
        bool is_wall = std::abs(L - k) < 1e-6;
        bool locked_diag = false;
        if (!is_wall && bank.sides.count(n + 1) && std::abs(bank.sides.at(n + 1) - L) <= 1e-6) {
            constexpr double INV_SQRT2 = 0.70710678118654752440;
            for (int b = 1; b <= 9; ++b) {
                double rem = L - b * INV_SQRT2;
                if (std::abs(rem - std::round(rem)) < 2e-6) {
                    locked_diag = true;
                    break;
                }
            }
        }

        double iso_up_gain = 0.0;
        double multi_shell_gain = 0.0;
        for (int m_step = 1; m_step <= 6; ++m_step) {
            int n_up = (km + m_step) * (km + m_step) + s;
            if (n_up <= 1000 && n_up < (km + m_step + 1) * (km + m_step + 1)) {
                auto u_it = bank.sides.find(n_up);
                if (u_it != bank.sides.end()) {
                    double gain = frac - (u_it->second - (km + m_step));
                    if (m_step <= 2 && gain > iso_up_gain) iso_up_gain = gain;
                    if (gain > multi_shell_gain) multi_shell_gain = gain;
                }
            }
        }

        int n_dn1 = (k >= 4 && s < 2 * (k - 1) - 1) ? ((k - 2) * (k - 2) + s) : -1;
        int n_up1 = k * k + s;
        double plateau_cascade = 0.0;
        if (!is_wall && n_dn1 > 0 && bank.sides.count(n_dn1) && multi_shell_gain > 0.0025) {
            double f_dn1 = bank.sides.at(n_dn1) - (km - 1);
            if (std::abs(f_dn1 - frac) < 0.0012) {
                plateau_cascade = std::min(0.035, multi_shell_gain) * 1.10;
            }
        }

        double iso_conv_bump = 0.0;
        if (n_dn1 > 0 && bank.sides.count(n_dn1) && n_up1 <= 1000 && bank.sides.count(n_up1)) {
            double f_dn = bank.sides.at(n_dn1) - (km - 1);
            double f_up = bank.sides.at(n_up1) - k;
            iso_conv_bump = std::max(0.0, frac - 0.5 * (f_dn + f_up));
        }

        double in_shell_d2 = 0.0;
        if ((n - 1) > km * km && (n + 1) < k * k && bank.sides.count(n - 1) && bank.sides.count(n + 1)) {
            in_shell_d2 = std::max(0.0, L - 0.5 * (bank.sides.at(n - 1) + bank.sides.at(n + 1)));
        }

        double step_up = ((n + 1) <= k * k && bank.sides.count(n + 1)) ? (bank.sides.at(n + 1) - L) : 1.0;
        double step_cliff = 0.0;
        if (!is_wall && !locked_diag && step_up >= 0.0 && step_up < 0.014) {
            step_cliff = (0.014 - step_up) * ((step_up < 0.004) ? 2.6 : 1.5);
        }

        if (is_wall && iso_up_gain < 0.004) continue;
        if (locked_diag && iso_up_gain < 0.005) continue;

        double asym = std::max(0.0, frac * (1.0 - static_cast<double>(km) / k));
        double excess_iso = std::max(0.0, iso_up_gain - asym * 0.85);
        double weakness_mm = iso_conv_bump * 1600.0 + excess_iso * 1350.0 +
                             plateau_cascade * 1350.0 + in_shell_d2 * 1250.0 + step_cliff * 1650.0;
        if (weakness_mm < 1.5) continue;

        double prio = 110.0 + 24.0 * std::log1p(weakness_mm) - (is_wall ? 18.0 : 0.0) - (locked_diag ? 24.0 : 0.0);
        if (n >= 260) prio += 10.0;
        else if (n < 130) prio -= 12.0;
        RankedTarget rt;
        rt.n = n;
        rt.L_main = L;
        rt.tier = (plateau_cascade >= 0.003 || iso_conv_bump >= 0.005 || excess_iso >= 0.005) ? "iso_shell_lag" : "within_shell_spike";
        rt.priority = prio;
        rt.families = {
            "dual_axis_konig",
            "soft_triple_konig",
            "motif_shell_peel",
            "motif_step_surgical",
            "motif_param_evolve",
        };
        records.push_back(std::move(rt));
    }

    std::sort(records.begin(), records.end(), [](const RankedTarget& a, const RankedTarget& b) {
        return a.priority > b.priority;
    });
    if (static_cast<int>(records.size()) > max_targets) records.resize(max_targets);
    return records;
}

}  // namespace ff
