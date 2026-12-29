#include "ff_families.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <unordered_map>

namespace ff {
namespace {

struct WitnessBox {
    bool ok = false;
    int best_cnt = 0;
    double best_ox = 0.0;
    double best_oy = 0.0;
};

constexpr double crop_endpoint_eps = 1e-13;

struct OriginBounds {
    double xmin, xmax, ymin, ymax;
};

WitnessBox witness_box_2d(const Layout& q, const std::vector<double>& h, double T,
                          const OriginBounds* bounds = nullptr) {
    const int n = static_cast<int>(q.size());
    std::vector<double> xl, xh, yl, yh;
    xl.reserve(n); xh.reserve(n); yl.reserve(n); yh.reserve(n);
    int covered = 0;

    for (int i = 0; i < n; ++i) {
        double x0 = q[i].x + h[i] - T;
        double x1 = q[i].x - h[i];
        double y0 = q[i].y + h[i] - T;
        double y1 = q[i].y - h[i];
        if (x0 <= x1 + crop_endpoint_eps && y0 <= y1 + crop_endpoint_eps) {
            x1 = std::max(x0, x1);
            y1 = std::max(y0, y1);
            if (bounds) {
                // Only boundary rectangles can change the count within this region.
                if (x1 < bounds->xmin || x0 > bounds->xmax ||
                    y1 < bounds->ymin || y0 > bounds->ymax) continue;
                if (x0 <= bounds->xmin && x1 >= bounds->xmax &&
                    y0 <= bounds->ymin && y1 >= bounds->ymax) {
                    ++covered;
                    continue;
                }
                x0 = std::max(x0, bounds->xmin);
                x1 = std::min(x1, bounds->xmax);
                y0 = std::max(y0, bounds->ymin);
                y1 = std::min(y1, bounds->ymax);
            }
            xl.push_back(x0);
            xh.push_back(x1);
            yl.push_back(y0);
            yh.push_back(y1);
        }
    }
    const int m = static_cast<int>(xl.size());
    if (m == 0) {
        if (bounds && covered) return {true, covered, bounds->xmin, bounds->ymin};
        return {};
    }

    std::vector<double> ys;
    ys.reserve(2 * m);
    ys.insert(ys.end(), yl.begin(), yl.end());
    ys.insert(ys.end(), yh.begin(), yh.end());
    std::sort(ys.begin(), ys.end());
    ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
    const int ny = static_cast<int>(ys.size());

    struct Event {
        double x;
        int delta;  // +1 before -1 at equal x
        int y0;
        int y1;
    };
    std::vector<Event> evs;
    evs.reserve(2 * m);
    for (int i = 0; i < m; ++i) {
        int iy0 = static_cast<int>(std::lower_bound(ys.begin(), ys.end(), yl[i]) - ys.begin());
        int iy1 = static_cast<int>(std::lower_bound(ys.begin(), ys.end(), yh[i]) - ys.begin());
        evs.push_back({xl[i], +1, iy0, iy1});
        evs.push_back({xh[i], -1, iy0, iy1});
    }
    std::sort(evs.begin(), evs.end(), [](const Event& a, const Event& b) {
        if (a.x != b.x) return a.x < b.x;
        return a.delta > b.delta;
    });

    int size = 1;
    while (size < ny) size <<= 1;
    std::vector<int> mx(2 * size, 0);
    std::vector<int> lz(2 * size, 0);

    auto range_add = [&](int ql, int qr, int val) {
        int l = ql + size;
        int r = qr + size;
        int l0 = l, r0 = r;
        while (l <= r) {
            if (l & 1) { mx[l] += val; lz[l] += val; ++l; }
            if (!(r & 1)) { mx[r] += val; lz[r] += val; --r; }
            l >>= 1;
            r >>= 1;
        }
        for (int i = l0 >> 1; i >= 1; i >>= 1) {
            mx[i] = std::max(mx[i << 1], mx[(i << 1) | 1]) + lz[i];
        }
        for (int i = r0 >> 1; i >= 1; i >>= 1) {
            mx[i] = std::max(mx[i << 1], mx[(i << 1) | 1]) + lz[i];
        }
    };

    auto argmax_leaf = [&]() -> int {
        int node = 1;
        while (node < size) {
            int left = node << 1;
            int right = left | 1;
            node = (mx[left] >= mx[right]) ? left : right;
        }
        return std::min(ny - 1, node - size);
    };

    WitnessBox res;
    res.ok = true;
    for (const auto& ev : evs) {
        range_add(ev.y0, ev.y1, ev.delta);
        if (mx[1] > res.best_cnt) {
            res.best_cnt = mx[1];
            res.best_ox = ev.x;
            res.best_oy = ys[argmax_leaf()];
        }
    }
    res.best_cnt += covered;
    return res;
}

// Hopcroft-Karp O(E sqrt(V)) maximum bipartite matching + alternating BFS König MIS
std::pair<std::vector<uint8_t>, std::vector<uint8_t>> bipartite_mis_masks(
    int na, int nb, const std::vector<std::pair<int, int>>& edges) {
    std::vector<uint8_t> keep_a(na, 1), keep_b(nb, 1);
    if (na == 0 || nb == 0 || edges.empty()) return {keep_a, keep_b};

    std::vector<std::vector<int>> adj(na);
    for (const auto& e : edges) {
        adj[e.first].push_back(e.second);
    }

    std::vector<int> match_a(na, -1), match_b(nb, -1), dist(na, -1);
    std::vector<int> q(na);

    auto bfs = [&]() -> bool {
        int head = 0, tail = 0;
        for (int u = 0; u < na; ++u) {
            if (match_a[u] < 0) {
                dist[u] = 0;
                q[tail++] = u;
            } else {
                dist[u] = -1;
            }
        }
        bool found = false;
        while (head < tail) {
            int u = q[head++];
            for (int v : adj[u]) {
                int u2 = match_b[v];
                if (u2 < 0) {
                    found = true;
                } else if (dist[u2] < 0) {
                    dist[u2] = dist[u] + 1;
                    q[tail++] = u2;
                }
            }
        }
        return found;
    };

    std::vector<size_t> it_ptr(na, 0);
    auto dfs = [&](auto& self, int u) -> bool {
        for (size_t& idx = it_ptr[u]; idx < adj[u].size(); ++idx) {
            int v = adj[u][idx];
            int u2 = match_b[v];
            if (u2 < 0 || (dist[u2] == dist[u] + 1 && self(self, u2))) {
                match_a[u] = v;
                match_b[v] = u;
                return true;
            }
        }
        dist[u] = -1;
        return false;
    };

    while (bfs()) {
        std::fill(it_ptr.begin(), it_ptr.end(), 0);
        for (int u = 0; u < na; ++u) {
            if (match_a[u] < 0) dfs(dfs, u);
        }
    }

    // König alternating BFS from unmatched A vertices
    std::vector<uint8_t> vis_a(na, 0), vis_b(nb, 0);
    std::vector<int> aq;
    aq.reserve(na);
    for (int u = 0; u < na; ++u) {
        if (match_a[u] < 0) {
            vis_a[u] = 1;
            aq.push_back(u);
        }
    }
    size_t head = 0;
    while (head < aq.size()) {
        int u = aq[head++];
        for (int v : adj[u]) {
            if (!vis_b[v] && match_a[u] != v) {
                vis_b[v] = 1;
                int u2 = match_b[v];
                if (u2 >= 0 && !vis_a[u2]) {
                    vis_a[u2] = 1;
                    aq.push_back(u2);
                }
            }
        }
    }
    for (int u = 0; u < na; ++u) keep_a[u] = vis_a[u];
    for (int v = 0; v < nb; ++v) keep_b[v] = vis_b[v] ? 0 : 1;
    return {keep_a, keep_b};
}

Layout crop_soft_wall(const Layout& arr, double T, double wall_margin = 0.008) {
    Layout out;
    out.reserve(arr.size());
    for (const auto& s : arr) {
        double h = half_extent(s.a);
        if (s.x - h >= -wall_margin && s.x + h <= T + wall_margin &&
            s.y - h >= -wall_margin && s.y + h <= T + wall_margin) {
            Pose p = s;
            double hi = std::max(h, T - h);
            p.x = std::clamp(p.x, h, hi);
            p.y = std::clamp(p.y, h, hi);
            out.push_back(p);
        }
    }
    return out;
}

std::pair<Layout, Layout> select_seam_patch(
    const Layout& a, const Layout& b, const Layout& c, double tol, int max_patch = 11) {
    auto conflicts = sat_bipartite_conflicts(a, b, tol);
    if (conflicts.empty() || c.empty()) return {};

    std::vector<uint8_t> ua(a.size(), 0), ub(b.size(), 0);
    std::vector<std::pair<double, double>> mids;
    mids.reserve(conflicts.size());
    for (const auto& e : conflicts) {
        ua[e.ia] = 1;
        ub[e.ib] = 1;
        mids.emplace_back(0.5 * (a[e.ia].x + b[e.ib].x), 0.5 * (a[e.ia].y + b[e.ib].y));
    }

    Layout seam_ab;
    for (size_t i = 0; i < a.size(); ++i) if (ua[i]) seam_ab.push_back(a[i]);
    for (size_t j = 0; j < b.size(); ++j) if (ub[j]) seam_ab.push_back(b[j]);

    std::vector<std::pair<double, int>> dist_c(c.size());
    for (int i = 0; i < static_cast<int>(c.size()); ++i) {
        double best_d2 = 1e30;
        for (const auto& m : mids) {
            double dx = c[i].x - m.first;
            double dy = c[i].y - m.second;
            best_d2 = std::min(best_d2, dx * dx + dy * dy);
        }
        dist_c[i] = {best_d2, i};
    }
    std::sort(dist_c.begin(), dist_c.end());

    Layout patch;
    int lim = std::min(max_patch, static_cast<int>(c.size()));
    for (int k = 0; k < lim; ++k) {
        if (dist_c[k].first < 2.4 * 2.4) {
            patch.push_back(c[dist_c[k].second]);
        }
    }
    return {std::move(patch), std::move(seam_ab)};
}

std::vector<Layout> dual_contact_snaps(
    const Layout& c_patch, const Layout& seam_ab, double T, double max_shift = 0.50, int max_snaps = 5) {
    std::vector<Layout> out;
    if (c_patch.empty()) return out;
    Layout base_in = crop_soft_wall(c_patch, T, 0.008);
    if (!base_in.empty()) out.push_back(base_in);
    if (seam_ab.size() < 2) return out;

    struct ContactEq {
        int ic, is;
        double nx, ny, rhs;
    };
    std::vector<ContactEq> eqs;
    for (int ic = 0; ic < static_cast<int>(c_patch.size()); ++ic) {
        double cc = std::cos(c_patch[ic].a), sc = std::sin(c_patch[ic].a);
        int taken = 0;
        for (int is = 0; is < static_cast<int>(seam_ab.size()) && taken < 4; ++is) {
            double dx = c_patch[ic].x - seam_ab[is].x;
            double dy = c_patch[ic].y - seam_ab[is].y;
            if (dx * dx + dy * dy > 1.85 * 1.85) continue;
            ++taken;
            double cs = std::cos(seam_ab[is].a), ss = std::sin(seam_ab[is].a);
            double co = cc * cs + sc * ss;
            double so = sc * cs - cc * ss;
            double rad = 0.5 * (1.0 + std::abs(co) + std::abs(so));

            double opts[4][2] = {{cc, sc}, {-sc, cc}, {cs, ss}, {-ss, cs}};
            int pick = 0;
            double best_abs = -1.0;
            double best_proj = 0.0;
            for (int k = 0; k < 4; ++k) {
                double pr = opts[k][0] * dx + opts[k][1] * dy;
                if (std::abs(pr) > best_abs) {
                    best_abs = std::abs(pr);
                    best_proj = pr;
                    pick = k;
                }
            }
            double sgn = (best_proj >= 0.0) ? 1.0 : -1.0;
            double nx = opts[pick][0] * sgn;
            double ny = opts[pick][1] * sgn;
            double rhs = (rad - 0.004) - (nx * dx + ny * dy);
            if (std::abs(rhs) <= max_shift) {
                eqs.push_back({ic, is, nx, ny, rhs});
            }
        }
    }

    std::vector<std::pair<double, double>> seen = {{0.0, 0.0}};
    int lim = std::min<int>(static_cast<int>(eqs.size()), 24);
    for (int i = 0; i < lim; ++i) {
        for (int j = i + 1; j < lim; ++j) {
            if (eqs[i].ic == eqs[j].ic && eqs[i].is == eqs[j].is) continue;
            double det = eqs[i].nx * eqs[j].ny - eqs[i].ny * eqs[j].nx;
            if (std::abs(det) < 0.22) continue;
            double sx = (eqs[i].rhs * eqs[j].ny - eqs[j].rhs * eqs[i].ny) / det;
            double sy = (eqs[i].nx * eqs[j].rhs - eqs[j].nx * eqs[i].rhs) / det;
            if (std::hypot(sx, sy) > max_shift) continue;
            bool dup = false;
            for (const auto& pr : seen) {
                if (std::hypot(sx - pr.first, sy - pr.second) < 0.035) { dup = true; break; }
            }
            if (dup) continue;
            seen.emplace_back(sx, sy);
            Layout shifted = c_patch;
            for (auto& s : shifted) { s.x += sx; s.y += sy; }
            Layout cr = crop_soft_wall(shifted, T, 0.008);
            if (!cr.empty()) {
                out.push_back(std::move(cr));
                if (static_cast<int>(out.size()) >= max_snaps) return out;
            }
        }
    }
    return out;
}

Layout fill_small_deficit_0L(const Layout& q_0L, int target_n, double T_box, std::mt19937_64& rng) {
    Layout cur = q_0L;
    int need = target_n - static_cast<int>(cur.size());
    if (need <= 0) return cur;

    std::vector<double> tilted;
    for (const auto& s : cur) {
        double fa = std::abs(fold_angle_pm_pi4(s.a));
        if (fa > 0.01) tilted.push_back(fa);
    }
    double dom_ang = 0.0;
    if (!tilted.empty()) {
        std::sort(tilted.begin(), tilted.end());
        dom_ang = tilted[tilted.size() / 2];
    }
    double cand_angles[4] = {0.0, dom_ang, -dom_ang, QUARTER_PI};

    double lo = 0.505;
    double hi = std::max(lo + 0.05, T_box - 0.505);
    std::normal_distribution<double> jit(0.0, 0.035);

    for (int step = 0; step < need; ++step) {
        std::vector<std::tuple<double, double, double>> pts;
        pts.reserve(22 * 22);
        for (int ix = 0; ix < 22; ++ix) {
            for (int iy = 0; iy < 22; ++iy) {
                double px = std::clamp(lo + (hi - lo) * (ix / 21.0) + jit(rng), lo, hi);
                double py = std::clamp(lo + (hi - lo) * (iy / 21.0) + jit(rng), lo, hi);
                double best_d2 = 1e30;
                for (const auto& s : cur) {
                    double dx = px - s.x, dy = py - s.y;
                    best_d2 = std::min(best_d2, dx * dx + dy * dy);
                }
                pts.emplace_back(-best_d2, px, py);
            }
        }
        std::partial_sort(pts.begin(), pts.begin() + std::min<size_t>(6, pts.size()), pts.end());

        Pose best_tile{0.5 * T_box, 0.5 * T_box, dom_ang};
        double best_ov = 1e9;
        size_t top_k = std::min<size_t>(6, pts.size());
        for (size_t k = 0; k < top_k; ++k) {
            double px = std::get<1>(pts[k]);
            double py = std::get<2>(pts[k]);
            for (double ang : cand_angles) {
                double h = half_extent(ang);
                double tx = std::clamp(px, h + 1e-4, std::max(h + 2e-4, T_box - h - 1e-4));
                double ty = std::clamp(py, h + 1e-4, std::max(h + 2e-4, T_box - h - 1e-4));
                Layout one = {{tx, ty, ang}};
                auto conf = sat_bipartite_conflicts(cur, one, 0.0);
                double mov = 0.0;
                for (const auto& ce : conf) mov = std::max(mov, ce.ov);
                if (mov < best_ov) {
                    best_ov = mov;
                    best_tile = {tx, ty, ang};
                }
            }
        }
        cur.push_back(best_tile);
    }
    return cur;
}

struct DonorEntry {
    double L = 0.0;
    std::string tag;
    Layout q_0L;
};

struct ShellDonor {
    double score = 0.0;
    int k_cand = 0;
    int dk = 0;
    double Lk = 0.0;
    std::string tag;
    Layout q_0L;
};

struct DonorPool {
    int m = 0;
    int s = 0;
    std::unordered_map<int, std::vector<DonorEntry>> by_count;
    std::vector<ShellDonor> shell_donors;
};

DonorPool pick_konig_donors_cpp(
    int n,
    double L_ref,
    const std::vector<Layout>& parent_layouts,
    const MainBank* main_bank,
    size_t max_shell_donors = 10) {
    DonorPool pool;
    pool.m = static_cast<int>(std::floor(std::sqrt(static_cast<double>(std::max(2, n)))));
    pool.s = n - pool.m * pool.m;

    for (size_t idx = 0; idx < parent_layouts.size(); ++idx) {
        if (parent_layouts[idx].size() >= 2) {
            auto [q, Lq] = box_0L(parent_layouts[idx]);
            pool.by_count[static_cast<int>(q.size())].push_back({Lq, "elite" + std::to_string(idx), std::move(q)});
        }
    }
    if (main_bank) {
        auto add_main_k = [&](int k_id) {
            if (k_id < 2 || k_id > 1000) return;
            auto it = main_bank->layouts.find(k_id);
            if (it == main_bank->layouts.end()) return;
            for (const auto& e : pool.by_count[k_id]) {
                if (e.tag.rfind("main", 0) == 0) return;
            }
            auto [q, Lq] = box_0L(it->second);
            pool.by_count[k_id].push_back({Lq, "main" + std::to_string(k_id), std::move(q)});
        };
        for (int kd = n - 3; kd <= n + 4; ++kd) add_main_k(kd);
        for (int dk = -8; dk <= 8; ++dk) {
            if (dk == 0) continue;
            int mk = pool.m + dk;
            if (mk < 3) continue;
            int b1 = mk * mk + pool.s;
            int b2 = mk * mk + static_cast<int>(std::llround(static_cast<double>(pool.s) * mk / std::max(1, pool.m)));
            for (int d = -1; d <= 2; ++d) {
                add_main_k(b1 + d);
                add_main_k(b2 + d);
            }
        }
    }
    for (auto& kv : pool.by_count) {
        std::sort(kv.second.begin(), kv.second.end(), [](const DonorEntry& a, const DonorEntry& b) {
            return a.L < b.L;
        });
    }

    std::unordered_set<int> seen_k;
    for (int dk = -8; dk <= 8; ++dk) {
        if (dk == 0) continue;
        int mk = pool.m + dk;
        if (mk < 3) continue;
        int base_ks[2] = {
            mk * mk + pool.s,
            mk * mk + static_cast<int>(std::llround(static_cast<double>(pool.s) * mk / std::max(1, pool.m)))
        };
        for (int k0 : base_ks) {
            for (int delta : {0, -1, 1, 2}) {
                int kc = k0 + delta;
                if (kc <= mk * mk || kc >= (mk + 1) * (mk + 1) || kc > 1000 || kc == n) continue;
                if (seen_k.count(kc)) continue;
                auto it = pool.by_count.find(kc);
                if (it == pool.by_count.end() || it->second.empty()) continue;
                seen_k.insert(kc);
                const auto& top = it->second.front();
                double proj_L = top.L - dk;
                int sk = kc - mk * mk;
                double ds = std::min(
                    std::abs(static_cast<double>(sk - pool.s)),
                    std::abs(sk * (static_cast<double>(pool.m) / mk) - pool.s));
                double sc = (proj_L - L_ref) + 0.0025 * std::abs(dk) + 0.0020 * ds;
                pool.shell_donors.push_back({sc, kc, dk, top.L, top.tag, top.q_0L});
            }
        }
    }
    std::sort(pool.shell_donors.begin(), pool.shell_donors.end(), [](const ShellDonor& a, const ShellDonor& b) {
        return a.score < b.score;
    });
    if (pool.shell_donors.size() > max_shell_donors) {
        pool.shell_donors.resize(max_shell_donors);
    }
    return pool;
}

std::optional<std::tuple<Layout, double, double, std::string>> dual_axis_clone_one(
    const Layout& q_src,
    double L_src,
    int dm,
    int target_n,
    double L_ref,
    const char* mode,
    double tol,
    double shrink_delta,
    std::mt19937_64& rng) {
    double T_box = std::min(L_src + dm, L_ref) - shrink_delta;
    if (T_box <= std::sqrt(static_cast<double>(target_n)) + 1e-5) return std::nullopt;

    double shift = (L_src + dm <= L_ref + 0.006) ? static_cast<double>(dm) : (T_box - L_src);
    Layout p_bl = crop_soft_wall(q_src, T_box, 0.008);
    Layout merged;

    auto shift_and_crop = [&](double dx, double dy) {
        Layout sh = q_src;
        for (auto& s : sh) { s.x += dx; s.y += dy; }
        return crop_soft_wall(sh, T_box, 0.008);
    };

    std::string mstr(mode);
    if (mstr == "BLTR") {
        merged = konig_mis_merge(p_bl, shift_and_crop(shift, shift), tol);
    } else if (mstr == "BLTRh_y") {
        merged = konig_mis_merge(p_bl, shift_and_crop(shift, shift + 0.5), tol);
    } else if (mstr == "BLTRh_x") {
        merged = konig_mis_merge(p_bl, shift_and_crop(shift + 0.5, shift), tol);
    } else if (mstr == "TLBR") {
        merged = konig_mis_merge(shift_and_crop(0.0, shift), shift_and_crop(shift, 0.0), tol);
    } else {
        Layout d1 = konig_mis_merge(p_bl, shift_and_crop(shift, shift), tol);
        Layout d2 = konig_mis_merge(shift_and_crop(0.0, shift), shift_and_crop(shift, 0.0), tol);
        merged = konig_mis_merge(d1, d2, tol);
    }

    int ng = static_cast<int>(merged.size());
    if (ng < target_n - 3) return std::nullopt;

    Layout q_out;
    double L_out = 0.0;
    if (ng >= target_n) {
        auto comp = compact_k_subset(merged, target_n);
        if (!comp) return std::nullopt;
        q_out = std::move(comp->first);
        L_out = comp->second;
    } else {
        auto filled = fill_small_deficit_0L(merged, target_n, T_box, rng);
        auto boxed = box_0L(filled);
        q_out = std::move(boxed.first);
        L_out = boxed.second;
    }

    auto st = pair_stress_stats(q_out);
    if (st.max_ov > 0.048 || st.num_bad > std::max(24, target_n / 10)) return std::nullopt;

    char tag_buf[96];
    std::snprintf(tag_buf, sizeof(tag_buf), "%s;dm=%+d;ng=%d;tol=%.3f", mode, dm, ng, tol);
    return std::make_tuple(std::move(q_out), L_out, st.max_ov, std::string(tag_buf));
}

std::optional<std::tuple<Layout, double, double, std::string>> rect_l_border_lift(
    const Layout& q_0L, double L_src, int dm_grow, int target_n, int sym) {
    if (dm_grow < 1) return std::nullopt;
    Layout cur = apply_d4_0L(q_0L, sym);
    double L_cur = L_src;
    for (int step = 0; step < dm_grow; ++step) {
        double L_next = L_cur + 1.0;
        int m_strip = static_cast<int>(std::floor(L_next + 1e-6));
        if (m_strip < 2) return std::nullopt;
        int nx = std::max(1, m_strip - 1);
        for (int i = 0; i < nx; ++i) {
            double x = (nx == 1) ? 0.5 : (0.5 + (L_next - 2.0) * (static_cast<double>(i) / (nx - 1)));
            cur.push_back({x, L_next - 0.5, 0.0});
        }
        for (int j = 0; j < m_strip; ++j) {
            double y = (m_strip == 1) ? 0.5 : (0.5 + (L_next - 1.0) * (static_cast<double>(j) / (m_strip - 1)));
            cur.push_back({L_next - 0.5, y, 0.0});
        }
        L_cur = L_next;
    }
    if (static_cast<int>(cur.size()) < target_n) return std::nullopt;
    auto comp = compact_k_subset(cur, target_n);
    if (!comp) return std::nullopt;
    auto st = pair_stress_stats(comp->first);
    if (st.max_ov > 0.025) return std::nullopt;
    return std::make_tuple(
        std::move(comp->first), comp->second, st.max_ov,
        "Llift;dm=+" + std::to_string(dm_grow) + ";s=" + std::to_string(sym));
}

}  // namespace

CropResult max_count_crop_origin(const Layout& q, double T, double eps) {
    CropResult res;
    const int n = static_cast<int>(q.size());
    res.mask.assign(n, 0);
    if (n == 0) return res;

    std::vector<double> h(n);
    for (int i = 0; i < n; ++i) h[i] = half_extent(q[i].a);

    WitnessBox wb = witness_box_2d(q, h, T);
    if (!wb.ok) return res;

    res.ox = wb.best_ox;
    res.oy = wb.best_oy;
    int cnt = 0;
    for (int i = 0; i < n; ++i) {
        if (q[i].x - h[i] >= res.ox - eps && q[i].x + h[i] <= res.ox + T + eps &&
            q[i].y - h[i] >= res.oy - eps && q[i].y + h[i] <= res.oy + T + eps) {
            res.mask[i] = 1;
            ++cnt;
        }
    }
    res.count = cnt;
    return res;
}

Layout drop_excess_smart(const Layout& q, int excess) {
    Layout cur = q;
    if (excess <= 0 || static_cast<int>(cur.size()) <= excess) return cur;

    for (int step = 0; step < excess; ++step) {
        const int n = static_cast<int>(cur.size());
        std::vector<double> c(n), s(n), ov_sum(n, 0.0);
        for (int i = 0; i < n; ++i) { c[i] = std::cos(cur[i].a); s[i] = std::sin(cur[i].a); }

        SpatialGrid2D grid;
        grid.build(cur, 1.45);
        grid.for_each_close_pair(cur, 1.4142136, [&](int i, int j) {
            double ov = pair_sat_penetration(cur[i], c[i], s[i], cur[j], c[j], s[j]);
            if (ov > 0.0) {
                ov_sum[i] += ov;
                ov_sum[j] += ov;
            }
        });

        int drop_i = 0;
        double max_ov_s = *std::max_element(ov_sum.begin(), ov_sum.end());
        if (max_ov_s > 1e-12) {
            drop_i = static_cast<int>(std::max_element(ov_sum.begin(), ov_sum.end()) - ov_sum.begin());
        } else {
            double lo_x = 1e30, hi_x = -1e30, lo_y = 1e30, hi_y = -1e30, cx = 0.0, cy = 0.0;
            std::vector<double> h(n);
            for (int i = 0; i < n; ++i) {
                h[i] = 0.5 * (std::abs(c[i]) + std::abs(s[i]));
                lo_x = std::min(lo_x, cur[i].x - h[i]);
                hi_x = std::max(hi_x, cur[i].x + h[i]);
                lo_y = std::min(lo_y, cur[i].y - h[i]);
                hi_y = std::max(hi_y, cur[i].y + h[i]);
                cx += cur[i].x;
                cy += cur[i].y;
            }
            cx /= n;
            cy /= n;
            double best_sc = -1e30;
            for (int i = 0; i < n; ++i) {
                double wt = ((cur[i].x - h[i]) <= lo_x + 1e-6 ? 1.0 : 0.0) +
                            ((cur[i].x + h[i]) >= hi_x - 1e-6 ? 1.0 : 0.0) +
                            ((cur[i].y - h[i]) <= lo_y + 1e-6 ? 1.0 : 0.0) +
                            ((cur[i].y + h[i]) >= hi_y - 1e-6 ? 1.0 : 0.0);
                double rad = std::max(std::abs(cur[i].x - cx), std::abs(cur[i].y - cy)) + h[i];
                double sc = wt * 2.0 + rad;
                if (sc > best_sc) { best_sc = sc; drop_i = i; }
            }
        }
        cur.erase(cur.begin() + drop_i);
    }
    return cur;
}

std::optional<std::pair<Layout, double>> compact_k_subset(const Layout& q, int k, int bisection_iters) {
    const int n = static_cast<int>(q.size());
    if (n < k || k <= 0) return std::nullopt;
    auto boxed = box_0L(q);
    auto& q_box = boxed.first;
    const double L_full = boxed.second;
    if (n == k) return std::make_pair(std::move(q_box), L_full);

    std::vector<double> h(n), edges(n);
    for (int i = 0; i < n; ++i) {
        h[i] = half_extent(q_box[i].a);
        edges[i] = 2.0 * h[i];
    }
    std::nth_element(edges.begin(), edges.begin() + (k - 1), edges.end());
    double lo = std::max(edges[k - 1], std::sqrt(static_cast<double>(k)) * 0.85);
    double hi = L_full;

    // A crop containing k squares cannot start beyond the kth largest
    // left/bottom edge. These bounds do not depend on the trial side.
    auto origin_limit = [&](double Pose::*axis) {
        for (int i = 0; i < n; ++i) edges[i] = q_box[i].*axis - h[i];
        std::nth_element(edges.begin(), edges.begin() + (n - k), edges.end());
        return edges[n - k];
    };
    const double ox = origin_limit(&Pose::x);
    const double oy = origin_limit(&Pose::y);
    std::optional<std::pair<double, double>> far_edges;
    auto fits = [&](double side) {
        int outside = 0, inside = 0;
        for (int i = 0; i < n; ++i) {
            const double x0 = q_box[i].x + h[i] - side;
            const double y0 = q_box[i].y + h[i] - side;
            // Include the sweep's endpoint tolerance when ruling out a square.
            if (x0 > ox + crop_endpoint_eps || y0 > oy + crop_endpoint_eps) {
                if (++outside > n - k) return false;
            } else if (x0 <= ox && y0 <= oy && ox <= q_box[i].x - h[i] && oy <= q_box[i].y - h[i]) {
                if (++inside >= k) return true;
            }
        }
        // The opposite edge must reach at least the kth smallest right/top
        // edge. Compute those two order statistics only on the first sweep.
        if (!far_edges) {
            auto far_limit = [&](double Pose::*axis) {
                for (int i = 0; i < n; ++i) edges[i] = q_box[i].*axis + h[i];
                std::nth_element(edges.begin(), edges.begin() + (k - 1), edges.end());
                return edges[k - 1];
            };
            far_edges = std::pair{far_limit(&Pose::x), far_limit(&Pose::y)};
        }
        const OriginBounds bounds{far_edges->first - side, ox + crop_endpoint_eps,
                                  far_edges->second - side, oy + crop_endpoint_eps};
        if (bounds.xmin > bounds.xmax || bounds.ymin > bounds.ymax) return false;
        return witness_box_2d(q_box, h, side, &bounds).best_cnt >= k;
    };

    for (int it = 0; it < bisection_iters; ++it) {
        double mid = 0.5 * (lo + hi);
        if (fits(mid)) hi = mid;
        else lo = mid;
    }

    auto crop = max_count_crop_origin(q_box, hi + 1e-11, 1e-9);
    if (crop.count < k) {
        crop = max_count_crop_origin(q_box, hi + 1e-7, 1e-8);
        if (crop.count < k) {
            return box_0L(drop_excess_smart(q_box, n - k));
        }
    }

    Layout sub;
    sub.reserve(crop.count);
    for (int i = 0; i < n; ++i) {
        if (crop.mask[i]) sub.push_back(q_box[i]);
    }
    if (static_cast<int>(sub.size()) > k) {
        sub = drop_excess_smart(sub, static_cast<int>(sub.size()) - k);
    }
    return box_0L(sub);
}

Layout konig_mis_merge(const Layout& a, const Layout& b, double tol) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    auto conflicts = sat_bipartite_conflicts(a, b, tol);
    std::vector<std::pair<int, int>> edges;
    edges.reserve(conflicts.size());
    for (const auto& ce : conflicts) edges.emplace_back(ce.ia, ce.ib);

    auto [ka, kb] = bipartite_mis_masks(static_cast<int>(a.size()), static_cast<int>(b.size()), edges);
    Layout out;
    out.reserve(a.size() + b.size());
    for (size_t i = 0; i < a.size(); ++i) if (ka[i]) out.push_back(a[i]);
    for (size_t j = 0; j < b.size(); ++j) if (kb[j]) out.push_back(b[j]);
    return out;
}

Layout soft_triple_konig_solve(const Layout& a, const Layout& b, const Layout& c_in, double tol, int node_limit) {
    if (c_in.empty()) return konig_mis_merge(a, b, tol);

    // Prune internal overlaps in C > tol
    Layout c;
    c.reserve(c_in.size());
    for (const auto& s : c_in) {
        Layout one = {s};
        if (sat_bipartite_conflicts(c, one, tol).empty()) {
            c.push_back(s);
        }
    }
    if (c.empty()) return konig_mis_merge(a, b, tol);

    const int na = static_cast<int>(a.size());
    const int nb = static_cast<int>(b.size());
    const int nc = static_cast<int>(c.size());

    auto e_ab = sat_bipartite_conflicts(a, b, tol);
    auto e_ac = sat_bipartite_conflicts(a, c, tol);
    auto e_bc = sat_bipartite_conflicts(b, c, tol);

    std::vector<std::vector<uint8_t>> c_blocks_a(nc, std::vector<uint8_t>(na, 0));
    std::vector<std::vector<uint8_t>> c_blocks_b(nc, std::vector<uint8_t>(nb, 0));
    for (const auto& e : e_ac) c_blocks_a[e.ib][e.ia] = 1;
    for (const auto& e : e_bc) c_blocks_b[e.ib][e.ia] = 1;

    std::vector<int> free_c, active_c, c_deg(nc, 0);
    for (int w = 0; w < nc; ++w) {
        int d = 0;
        for (int u = 0; u < na; ++u) d += c_blocks_a[w][u];
        for (int v = 0; v < nb; ++v) d += c_blocks_b[w][v];
        c_deg[w] = d;
        if (d == 0) free_c.push_back(w);
        else active_c.push_back(w);
    }
    std::sort(active_c.begin(), active_c.end(), [&](int x, int y) { return c_deg[x] < c_deg[y]; });

    std::vector<std::pair<int, int>> ab_pairs;
    ab_pairs.reserve(e_ab.size());
    for (const auto& e : e_ab) ab_pairs.emplace_back(e.ia, e.ib);

    auto [best_ka, best_kb] = bipartite_mis_masks(na, nb, ab_pairs);
    std::vector<uint8_t> best_kc(nc, 0);
    for (int w : free_c) best_kc[w] = 1;

    int best_total = 0;
    for (auto v : best_ka) best_total += v;
    for (auto v : best_kb) best_total += v;
    best_total += static_cast<int>(free_c.size());

    if (!active_c.empty()) {
        int nodes_used = 0;
        std::vector<int> map_a(na, -1), map_b(nb, -1);

        auto solve_ab_sub = [&](const std::vector<uint8_t>& av_a, const std::vector<uint8_t>& av_b) {
            std::vector<int> idx_a, idx_b;
            std::fill(map_a.begin(), map_a.end(), -1);
            std::fill(map_b.begin(), map_b.end(), -1);
            for (int i = 0; i < na; ++i) if (av_a[i]) { map_a[i] = static_cast<int>(idx_a.size()); idx_a.push_back(i); }
            for (int j = 0; j < nb; ++j) if (av_b[j]) { map_b[j] = static_cast<int>(idx_b.size()); idx_b.push_back(j); }
            if (idx_a.empty() || idx_b.empty()) {
                return std::make_tuple(static_cast<int>(idx_a.size() + idx_b.size()), av_a, av_b);
            }
            std::vector<std::pair<int, int>> sub_edges;
            for (const auto& e : ab_pairs) {
                int ma = map_a[e.first], mb = map_b[e.second];
                if (ma >= 0 && mb >= 0) sub_edges.emplace_back(ma, mb);
            }
            auto [ka_s, kb_s] = bipartite_mis_masks(static_cast<int>(idx_a.size()), static_cast<int>(idx_b.size()), sub_edges);
            std::vector<uint8_t> oa(na, 0), ob(nb, 0);
            int tot = 0;
            for (size_t i = 0; i < idx_a.size(); ++i) if (ka_s[i]) { oa[idx_a[i]] = 1; ++tot; }
            for (size_t j = 0; j < idx_b.size(); ++j) if (kb_s[j]) { ob[idx_b[j]] = 1; ++tot; }
            return std::make_tuple(tot, std::move(oa), std::move(ob));
        };

        std::vector<uint8_t> cur_c = best_kc;
        auto dfs = [&](auto& self, int pos, const std::vector<uint8_t>& av_a, const std::vector<uint8_t>& av_b, int c_cnt) -> void {
            if (nodes_used >= node_limit) return;
            ++nodes_used;
            auto [ab_val, ka_cur, kb_cur] = solve_ab_sub(av_a, av_b);
            if (ab_val + c_cnt > best_total) {
                best_total = ab_val + c_cnt;
                best_ka = std::move(ka_cur);
                best_kb = std::move(kb_cur);
                best_kc = cur_c;
            }
            int rem_c = static_cast<int>(active_c.size()) - pos;
            if (pos >= static_cast<int>(active_c.size()) || ab_val + c_cnt + rem_c <= best_total) return;

            int w = active_c[pos];
            std::vector<uint8_t> next_a(na), next_b(nb);
            int avail_cnt = 0;
            for (int i = 0; i < na; ++i) { next_a[i] = av_a[i] & (!c_blocks_a[w][i]); avail_cnt += next_a[i]; }
            for (int j = 0; j < nb; ++j) { next_b[j] = av_b[j] & (!c_blocks_b[w][j]); avail_cnt += next_b[j]; }
            if (avail_cnt + c_cnt + rem_c > best_total) {
                cur_c[w] = 1;
                self(self, pos + 1, next_a, next_b, c_cnt + 1);
                cur_c[w] = 0;
            }
            if (ab_val + c_cnt + (rem_c - 1) > best_total) {
                self(self, pos + 1, av_a, av_b, c_cnt);
            }
        };

        dfs(dfs, 0, std::vector<uint8_t>(na, 1), std::vector<uint8_t>(nb, 1), static_cast<int>(free_c.size()));
    }

    Layout out;
    out.reserve(best_total);
    for (int i = 0; i < na; ++i) if (best_ka[i]) out.push_back(a[i]);
    for (int j = 0; j < nb; ++j) if (best_kb[j]) out.push_back(b[j]);
    for (int w = 0; w < nc; ++w) if (best_kc[w]) out.push_back(c[w]);
    return out;
}

std::vector<ScoredSeed> search_dual_axis_konig_seeds(
    int n,
    double L_ref,
    int B,
    uint64_t seed,
    const std::vector<Layout>& parent_layouts,
    const MainBank* main_bank) {
    std::mt19937_64 rng(seed ^ 0x9E3779B97F4A7C15ull);
    DonorPool bank = pick_konig_donors_cpp(n, L_ref, parent_layouts, main_bank, 10);
    std::vector<ScoredSeed> scored;

    auto record = [&](const Layout& q_0L, double ov, const std::string& tag) {
        auto [qc, Lc] = center_box(q_0L);
        scored.push_back({(Lc - L_ref) + 0.14 * ov, Lc, ov, std::move(qc), tag});
    };

    // 1. Exact surplus subset crops from n+1..n+3
    for (int n_sur : {n + 1, n + 2, n + 3}) {
        auto it = bank.by_count.find(n_sur);
        if (it == bank.by_count.end()) continue;
        for (size_t di = 0; di < std::min<size_t>(2, it->second.size()); ++di) {
            for (int sym : {0, 1, 4}) {
                Layout qs = apply_d4_0L(it->second[di].q_0L, sym);
                if (auto comp = compact_k_subset(qs, n)) {
                    auto st = pair_stress_stats(comp->first);
                    record(comp->first, st.max_ov,
                           "odak;sur=" + std::to_string(n_sur) + "(" + it->second[di].tag + ");s=" + std::to_string(sym));
                }
            }
        }
    }

    // 2. Cross-shell 2D dual-axis, half-row sawtooth, 4-piece König clones & L-border lifts
    static constexpr const char* MODES[5] = {"BLTR", "BLTRh_y", "BLTRh_x", "TLBR", "4piece"};
    static constexpr double TOLS[4] = {0.012, 0.022, 0.0, 0.028};
    static constexpr double SHRINKS[4] = {0.0005, 0.0020, 0.0045, 0.0};

    int n_trials = std::max(6, std::min(18, (B * 2) / std::max<int>(1, static_cast<int>(bank.shell_donors.size()))));
    for (const auto& sd : bank.shell_donors) {
        int dm = -sd.dk;
        if (dm > 0 && dm <= 4) {
            for (int sym : {0, 2, 4, 6}) {
                if (auto lifted = rect_l_border_lift(sd.q_0L, sd.Lk, dm, n, sym)) {
                    record(std::get<0>(*lifted), std::get<2>(*lifted),
                           "odak;src=" + std::to_string(sd.k_cand) + ";" + std::get<3>(*lifted));
                }
            }
        }
        for (int t = 0; t < n_trials; ++t) {
            int sym = static_cast<int>((t + (rng() & 7)) & 7);
            Layout qs = apply_d4_0L(sd.q_0L, sym);
            auto res = dual_axis_clone_one(
                qs, sd.Lk, dm, n, L_ref, MODES[t % 5], TOLS[(t / 2) % 4], SHRINKS[t % 4], rng);
            if (res) {
                record(std::get<0>(*res), std::get<2>(*res),
                       "odak;src=" + std::to_string(sd.k_cand) + "(" + sd.tag + ");s=" + std::to_string(sym) + ";" + std::get<3>(*res));
            }
        }
    }

    std::sort(scored.begin(), scored.end(), [](const ScoredSeed& a, const ScoredSeed& b) {
        return a.merit < b.merit;
    });
    return scored;
}

std::vector<ScoredSeed> search_soft_triple_konig_seeds(
    int n,
    double L_ref,
    int B,
    uint64_t seed,
    const std::vector<Layout>& parent_layouts,
    const MainBank* main_bank,
    double budget_sec) {
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(seed ^ 0xD1B54A32D192ED03ull);
    DonorPool bank = pick_konig_donors_cpp(n, L_ref, parent_layouts, main_bank, 6);

    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    std::vector<DonorEntry> donors;
    for (int kd : {n + 1, n + 2, n, n - 1, n + 3}) {
        auto it = bank.by_count.find(kd);
        if (it == bank.by_count.end()) continue;
        for (size_t i = 0; i < std::min<size_t>(2, it->second.size()); ++i) {
            donors.push_back({it->second[i].L, it->second[i].tag + "_k" + std::to_string(kd), it->second[i].q_0L});
        }
    }
    // Only build up to 2 cross-shell clones if within preprocessing budget (< 25% of total budget)
    const size_t max_sh = (donors.size() >= 4) ? 1 : 2;
    for (size_t i = 0; i < std::min<size_t>(max_sh, bank.shell_donors.size()) && elapsed() < budget_sec * 0.25; ++i) {
        const auto& sd = bank.shell_donors[i];
        if (auto cl = dual_axis_clone_one(sd.q_0L, sd.Lk, -sd.dk, n, L_ref, "BLTR", 0.015, 0.001, rng)) {
            if (std::get<2>(*cl) <= 0.028) {
                donors.push_back({std::get<1>(*cl), "sh" + std::to_string(sd.k_cand), std::move(std::get<0>(*cl))});
            }
        }
    }

    std::vector<ScoredSeed> scored;
    if (donors.empty()) return scored;

    auto accept_cand = [&](const Layout& merged, double T, const std::string& tag) {
        int ng = static_cast<int>(merged.size());
        if (ng < n - 3) return;
        Layout q_out;
        if (ng >= n) {
            auto comp = compact_k_subset(merged, n);
            if (!comp) return;
            q_out = std::move(comp->first);
        } else {
            q_out = box_0L(fill_small_deficit_0L(merged, n, T, rng)).first;
        }
        auto st = pair_stress_stats(q_out);
        const bool need_more = (scored.size() < 8);
        const double ov_lim = need_more ? 0.060 : 0.042;
        const int bad_lim = need_more ? std::max(36, n / 6) : std::max(24, n / 10);
        if (st.max_ov > ov_lim || st.num_bad > bad_lim) return;
        auto [qc, Lc] = center_box(q_out);
        double merit = (Lc - L_ref) + 0.12 * st.max_ov + 0.015 * st.sum_ov;
        scored.push_back({merit, Lc, st.max_ov, std::move(qc), tag + ";ng=" + std::to_string(ng)});
    };

    static constexpr double SHRINKS[3] = {0.0008, 0.0022, 0.0045};
    static constexpr double TOLS[3] = {0.016, 0.023, 0.028};
    double T_main = std::max(std::sqrt(static_cast<double>(n)) + 1e-4, L_ref - SHRINKS[seed % 3]);

    struct DonorVars {
        std::string name;
        std::vector<std::pair<std::string, Layout>> vars;
    };
    std::vector<DonorVars> vpd;
    const size_t max_donors = std::min<size_t>(5, donors.size());
    for (size_t di = 0; di < max_donors && (vpd.size() < 2 || elapsed() < budget_sec * 0.45); ++di) {
        DonorVars dv;
        dv.name = donors[di].tag;
        int syms[2] = {0, static_cast<int>(1 + (rng() % 7))};
        for (int si = 0; si < 2; ++si) {
            int sym = syms[si];
            Layout qs = apply_d4_0L(donors[di].q_0L, sym);
            // Run O(n log n) witness crop only for sym==0 on top 3 donors; O(n) corner anchors are instant!
            if (si == 0 && di < 3 && elapsed() < budget_sec * 0.35) {
                auto crop = max_count_crop_origin(qs, T_main);
                if (crop.count >= 4) {
                    Layout sub;
                    sub.reserve(crop.count);
                    for (size_t k = 0; k < qs.size(); ++k) {
                        if (crop.mask[k]) sub.push_back({qs[k].x - crop.ox, qs[k].y - crop.oy, qs[k].a});
                    }
                    dv.vars.emplace_back("s" + std::to_string(sym) + "opt", std::move(sub));
                }
            }
            const std::pair<const char*, std::pair<double, double>> anchors[4] = {
                {"BL", {0.0, 0.0}},
                {"TR", {T_main - donors[di].L, T_main - donors[di].L}},
                {"TL", {0.0, T_main - donors[di].L}},
                {"BR", {T_main - donors[di].L, 0.0}},
            };
            for (const auto& anc : anchors) {
                Layout sh = qs;
                for (auto& s : sh) { s.x += anc.second.first; s.y += anc.second.second; }
                Layout cr = crop_soft_wall(sh, T_main, 0.008);
                if (cr.size() >= 4) {
                    dv.vars.emplace_back("s" + std::to_string(sym) + anc.first, std::move(cr));
                }
            }
        }
        if (!dv.vars.empty()) vpd.push_back(std::move(dv));
    }

    const int nd = static_cast<int>(vpd.size());
    for (int i = 0; i < nd && (scored.empty() || elapsed() < budget_sec * 0.72); ++i) {
        const Layout* va = nullptr;
        const Layout* vb = nullptr;
        for (const auto& v : vpd[i].vars) {
            if (!va && v.first.size() >= 2 && v.first.substr(v.first.size() - 2) == "BL") va = &v.second;
            if (!vb && v.first.size() >= 2 && v.first.substr(v.first.size() - 2) == "TR") vb = &v.second;
        }
        if (va && vb) {
            for (int ti = 0; ti < 2 && (scored.empty() || elapsed() < budget_sec * 0.72); ++ti) {
                double tol = TOLS[ti];
                accept_cand(konig_mis_merge(*va, *vb, tol), T_main, "ostk;self=" + vpd[i].name);
                if (nd >= 2 && elapsed() < budget_sec * 0.72) {
                    const auto& vc = vpd[(i + 1) % nd].vars.front().second;
                    auto [cp, seam] = select_seam_patch(*va, *vb, vc, tol, 9);
                    auto snaps = dual_contact_snaps(cp, seam, T_main, 0.50, 2);
                    for (size_t si = 0; si < snaps.size() && elapsed() < budget_sec * 0.72; ++si) {
                        accept_cand(soft_triple_konig_solve(*va, *vb, snaps[si], tol, 160), T_main,
                                    "ostk;self3=" + vpd[i].name + "+" + vpd[(i + 1) % nd].name);
                    }
                }
            }
        }
    }

    int max_rounds = std::max(10, std::min(28, B));
    for (int r = 0; r < max_rounds && nd >= 1 && (scored.size() < 4 || elapsed() < budget_sec); ++r) {
        double T_cur = std::max(std::sqrt(static_cast<double>(n)) + 1e-4, L_ref - SHRINKS[r % 3]);
        double tol = TOLS[r % 3];
        int ia = static_cast<int>(rng() % nd);
        int ib = (ia + 1 + static_cast<int>(rng() % std::max(1, nd - 1))) % nd;
        int ic = (ib + 1 + static_cast<int>(rng() % std::max(1, nd - 1))) % nd;

        const auto& pa = vpd[ia].vars[rng() % vpd[ia].vars.size()];
        const auto& pb = vpd[ib].vars[rng() % vpd[ib].vars.size()];
        const auto& pc = vpd[ic].vars[rng() % vpd[ic].vars.size()];

        Layout va = pa.second, vb = pb.second, vc = pc.second;
        if (std::abs(T_cur - T_main) > 1e-7 && T_main > 1.0) {
            double sc = T_cur / T_main;
            for (auto& s : va) { s.x *= sc; s.y *= sc; }
            for (auto& s : vb) { s.x *= sc; s.y *= sc; }
            for (auto& s : vc) { s.x *= sc; s.y *= sc; }
        }

        Layout ab_m = konig_mis_merge(va, vb, tol);
        accept_cand(ab_m, T_cur, "ostk;ab=" + vpd[ia].name + "+" + vpd[ib].name);

        if (elapsed() < budget_sec) {
            auto [cp, seam] = select_seam_patch(va, vb, vc, tol, 9);
            if (!cp.empty()) {
                auto snaps = dual_contact_snaps(cp, seam, T_cur, 0.50, 2);
                for (size_t si = 0; si < snaps.size() && elapsed() < budget_sec; ++si) {
                    Layout tri = soft_triple_konig_solve(va, vb, snaps[si], tol, 160);
                    if (tri.size() >= ab_m.size()) {
                        accept_cand(tri, T_cur, "ostk;abc=" + vpd[ia].name + "+" + vpd[ib].name + "+" + vpd[ic].name);
                    }
                }
            }
        }
    }

    std::sort(scored.begin(), scored.end(), [](const ScoredSeed& a, const ScoredSeed& b) {
        return a.merit < b.merit;
    });
    return scored;
}

}  // namespace ff
