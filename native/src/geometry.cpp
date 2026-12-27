#include "ff_geometry.hpp"
#include "ff_sha256.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ff {

void SpatialGrid2D::build(const Layout& p, double cell_size) {
    const int n = static_cast<int>(p.size());
    next.assign(n, -1);
    if (n == 0) {
        gx = gy = 1;
        head[0] = -1;
        return;
    }
    double min_x = p[0].x, max_x = p[0].x;
    double min_y = p[0].y, max_y = p[0].y;
    for (int i = 1; i < n; ++i) {
        min_x = std::min(min_x, p[i].x);
        max_x = std::max(max_x, p[i].x);
        min_y = std::min(min_y, p[i].y);
        max_y = std::max(max_y, p[i].y);
    }
    ox = min_x - 0.05;
    oy = min_y - 0.05;
    double span_x = std::max(1.0, (max_x - ox) + 0.1);
    double span_y = std::max(1.0, (max_y - oy) + 0.1);
    double cs = std::max({cell_size, span_x / (MAX_DIM - 1), span_y / (MAX_DIM - 1)});
    inv_cell = 1.0 / cs;
    gx = std::clamp(static_cast<int>(span_x * inv_cell) + 1, 1, MAX_DIM);
    gy = std::clamp(static_cast<int>(span_y * inv_cell) + 1, 1, MAX_DIM);
    std::fill_n(head.data(), gx * gy, -1);

    for (int i = 0; i < n; ++i) {
        int cx = std::clamp(static_cast<int>((p[i].x - ox) * inv_cell), 0, gx - 1);
        int cy = std::clamp(static_cast<int>((p[i].y - oy) * inv_cell), 0, gy - 1);
        int cell = cy * gx + cx;
        next[i] = head[cell];
        head[cell] = i;
    }
}

std::pair<Layout, double> box_0L(const Layout& p) {
    Layout q = p;
    if (q.empty()) return {q, 0.0};
    double lo_x = std::numeric_limits<double>::infinity();
    double lo_y = std::numeric_limits<double>::infinity();
    double hi_x = -std::numeric_limits<double>::infinity();
    double hi_y = -std::numeric_limits<double>::infinity();
    for (auto& s : q) {
        s.a = fold_angle_pm_pi4(s.a);
        double h = half_extent(s.a);
        lo_x = std::min(lo_x, s.x - h);
        lo_y = std::min(lo_y, s.y - h);
        hi_x = std::max(hi_x, s.x + h);
        hi_y = std::max(hi_y, s.y + h);
    }
    for (auto& s : q) {
        s.x -= lo_x;
        s.y -= lo_y;
    }
    return {std::move(q), std::max(hi_x - lo_x, hi_y - lo_y)};
}

std::pair<Layout, double> center_box(const Layout& p) {
    Layout q = p;
    if (q.empty()) return {q, 0.0};
    double lo_x = std::numeric_limits<double>::infinity();
    double lo_y = std::numeric_limits<double>::infinity();
    double hi_x = -std::numeric_limits<double>::infinity();
    double hi_y = -std::numeric_limits<double>::infinity();
    for (auto& s : q) {
        s.a = fold_angle_pm_pi4(s.a);
        double h = half_extent(s.a);
        lo_x = std::min(lo_x, s.x - h);
        lo_y = std::min(lo_y, s.y - h);
        hi_x = std::max(hi_x, s.x + h);
        hi_y = std::max(hi_y, s.y + h);
    }
    double cx = 0.5 * (lo_x + hi_x);
    double cy = 0.5 * (lo_y + hi_y);
    for (auto& s : q) {
        s.x -= cx;
        s.y -= cy;
    }
    return {std::move(q), std::max(hi_x - lo_x, hi_y - lo_y)};
}

double bounding_extent(const Layout& p) {
    if (p.empty()) return 0.0;
    double lo_x = std::numeric_limits<double>::infinity();
    double lo_y = std::numeric_limits<double>::infinity();
    double hi_x = -std::numeric_limits<double>::infinity();
    double hi_y = -std::numeric_limits<double>::infinity();
    for (const auto& s : p) {
        double h = half_extent(s.a);
        lo_x = std::min(lo_x, s.x - h);
        lo_y = std::min(lo_y, s.y - h);
        hi_x = std::max(hi_x, s.x + h);
        hi_y = std::max(hi_y, s.y + h);
    }
    return std::max(hi_x - lo_x, hi_y - lo_y);
}

static Layout apply_d4_raw(const Layout& p, int sym) {
    Layout q = p;
    if (sym & 4) {
        for (auto& s : q) {
            s.x = -s.x;
            s.a = -s.a;
        }
    }
    int rot = sym & 3;
    if (rot == 1) {
        for (auto& s : q) {
            double ox = s.x;
            s.x = -s.y;
            s.y = ox;
            s.a += HALF_PI;
        }
    } else if (rot == 2) {
        for (auto& s : q) {
            s.x = -s.x;
            s.y = -s.y;
            s.a += PI;
        }
    } else if (rot == 3) {
        for (auto& s : q) {
            double ox = s.x;
            s.x = s.y;
            s.y = -ox;
            s.a -= HALF_PI;
        }
    }
    return q;
}

Layout apply_d4_0L(const Layout& p, int sym) {
    return box_0L(apply_d4_raw(p, sym)).first;
}

Layout apply_d4_centered(const Layout& p, int sym) {
    return center_box(apply_d4_raw(p, sym)).first;
}

namespace {
struct GeomScratch {
    std::vector<double> c, s, cb, sb;
    SpatialGrid2D grid;
};
GeomScratch& geom_scratch() {
    thread_local GeomScratch gs;
    return gs;
}
}  // namespace

double sat_max_overlap(const Layout& p) {
    const int n = static_cast<int>(p.size());
    if (n < 2) return -1.0;
    auto& gs = geom_scratch();
    gs.c.resize(n);
    gs.s.resize(n);
    double* __restrict cp = gs.c.data();
    double* __restrict sp = gs.s.data();
    for (int i = 0; i < n; ++i) {
        cp[i] = std::cos(p[i].a);
        sp[i] = std::sin(p[i].a);
    }
    gs.grid.build(p, 1.45);
    double max_ov = -1.0;
    gs.grid.for_each_close_pair(p, 1.415, [&](int i, int j) {
        double ov = pair_sat_penetration(p[i], cp[i], sp[i], p[j], cp[j], sp[j]);
        if (ov > max_ov) max_ov = ov;
    });
    return max_ov;
}

StressStats pair_stress_stats(const Layout& p) {
    StressStats st;
    const int n = static_cast<int>(p.size());
    if (n < 2) return st;
    auto& gs = geom_scratch();
    gs.c.resize(n);
    gs.s.resize(n);
    double* __restrict cp = gs.c.data();
    double* __restrict sp = gs.s.data();
    for (int i = 0; i < n; ++i) {
        cp[i] = std::cos(p[i].a);
        sp[i] = std::sin(p[i].a);
    }
    gs.grid.build(p, 1.45);
    gs.grid.for_each_close_pair(p, 1.4142136, [&](int i, int j) {
        double ov = pair_sat_penetration(p[i], cp[i], sp[i], p[j], cp[j], sp[j]);
        if (ov > 0.0) {
            if (ov > st.max_ov) st.max_ov = ov;
            st.sum_ov += ov;
            st.num_bad += 1;
        }
    });
    return st;
}

std::vector<ConflictEdge> sat_bipartite_conflicts(const Layout& a, const Layout& b, double tol) {
    std::vector<ConflictEdge> out;
    if (a.empty() || b.empty()) return out;
    const int na = static_cast<int>(a.size());
    const int nb = static_cast<int>(b.size());
    auto& gs = geom_scratch();
    gs.c.resize(na); gs.s.resize(na);
    gs.cb.resize(nb); gs.sb.resize(nb);
    for (int i = 0; i < na; ++i) { gs.c[i] = std::cos(a[i].a); gs.s[i] = std::sin(a[i].a); }
    for (int j = 0; j < nb; ++j) { gs.cb[j] = std::cos(b[j].a); gs.sb[j] = std::sin(b[j].a); }

    gs.grid.build(b, 1.45);
    for (int i = 0; i < na; ++i) {
        gs.grid.query_point(a[i].x, a[i].y, b, 1.4142136, [&](int j) {
            double ov = pair_sat_penetration(a[i], gs.c[i], gs.s[i], b[j], gs.cb[j], gs.sb[j]);
            if (ov > tol) {
                out.push_back({i, j, ov});
            }
        });
    }
    return out;
}

InflatedResult inflated_layout(const Layout& p, double safety) {
    auto [q, ext0] = center_box(p);
    double max_ov = sat_max_overlap(q);
    double min_gap = (max_ov == -1.0) ? 0.0 : -max_ov;
    if (min_gap < safety) {
        double denom = std::max(1e-6, 1.0 + min_gap);
        double scale = (1.0 + safety) / denom;
        for (auto& s : q) {
            s.x *= scale;
            s.y *= scale;
        }
    }
    return {bounding_extent(q), min_gap, std::move(q)};
}

std::string layout_basin_hash(const Layout& p) {
    if (p.empty()) return "empty";
    const int n = static_cast<int>(p.size());
    double lo_x = std::numeric_limits<double>::infinity();
    double lo_y = std::numeric_limits<double>::infinity();
    double hi_x = -std::numeric_limits<double>::infinity();
    double hi_y = -std::numeric_limits<double>::infinity();
    double max_ang_mod = 0.0;
    std::vector<double> ang_mod(n);

    for (int i = 0; i < n; ++i) {
        double h = half_extent(p[i].a);
        lo_x = std::min(lo_x, p[i].x - h);
        lo_y = std::min(lo_y, p[i].y - h);
        hi_x = std::max(hi_x, p[i].x + h);
        hi_y = std::max(hi_y, p[i].y + h);
        double am = std::abs(fold_angle_pm_pi4(p[i].a));
        ang_mod[i] = am;
        max_ang_mod = std::max(max_ang_mod, am);
    }

    double ext = std::max(hi_x - lo_x, hi_y - lo_y);
    int k = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(n))));
    if (max_ang_mod < 1e-3 && ext >= k - 1e-3 && ext <= k + 0.08) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "axis_wall_n%04d_k%02d", n, k);
        return std::string(buf);
    }

    double cx = 0.5 * (lo_x + hi_x);
    double cy = 0.5 * (lo_y + hi_y);
    std::vector<double> r2(n);
    for (int i = 0; i < n; ++i) {
        double r = std::hypot(p[i].x - cx, p[i].y - cy);
        r2[i] = std::nearbyint(r * 20.0) / 20.0;
        ang_mod[i] = std::nearbyint(ang_mod[i] * 100.0) / 100.0;
    }
    std::sort(r2.begin(), r2.end());
    std::sort(ang_mod.begin(), ang_mod.end());

    std::string sig = std::to_string(n) + "|";
    sig.reserve(sig.size() + 11 * p.size());
    // Both series are already rounded to multiples of 0.01. Emit the same
    // fixed two decimals without invoking printf twice per square.
    auto append_series = [&](const std::vector<double>& values) {
        for (int i = 0; i < n; ++i) {
            if (i > 0) sig.push_back(',');
            const double v = values[i];
            if (v >= 0.0 && v < 100.0) {
                const int cents = static_cast<int>(v * 100.0 + 0.5);
                if (cents >= 1000) sig.push_back('0' + cents / 1000);
                sig.push_back('0' + cents / 100 % 10);
                sig.push_back('.');
                sig.push_back('0' + cents / 10 % 10);
                sig.push_back('0' + cents % 10);
            } else {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%.2f", v);
                sig += buf;
            }
        }
    };
    append_series(r2);
    sig.push_back('|');
    append_series(ang_mod);
    return sha256_hex(sig).substr(0, 20);
}

std::vector<uint8_t> encode_f64_layout(const Layout& p) {
    std::vector<uint8_t> out(p.size() * 3 * sizeof(double));
    double* dst = reinterpret_cast<double*>(out.data());
    for (size_t i = 0; i < p.size(); ++i) {
        dst[i * 3 + 0] = p[i].x;
        dst[i * 3 + 1] = p[i].y;
        dst[i * 3 + 2] = p[i].a;
    }
    return out;
}

Layout decode_f64_layout(const uint8_t* raw, size_t len, int n) {
    if (n <= 0 || len != static_cast<size_t>(n) * 24u) {
        throw std::runtime_error("decode_f64_layout: byte size mismatch");
    }
    Layout out(n);
    for (int i = 0; i < n; ++i) {
        std::memcpy(&out[i].x, raw + (i * 3 + 0) * 8, 8);
        std::memcpy(&out[i].y, raw + (i * 3 + 1) * 8, 8);
        std::memcpy(&out[i].a, raw + (i * 3 + 2) * 8, 8);
    }
    return out;
}

std::vector<uint8_t> encode_f32_pack(const std::vector<Layout>& pack, int n) {
    std::vector<uint8_t> out(pack.size() * static_cast<size_t>(n) * 3 * sizeof(float));
    float* dst = reinterpret_cast<float*>(out.data());
    size_t idx = 0;
    for (const auto& lay : pack) {
        if (static_cast<int>(lay.size()) != n) {
            throw std::runtime_error("encode_f32_pack: layout n mismatch");
        }
        for (int i = 0; i < n; ++i) {
            dst[idx++] = static_cast<float>(lay[i].x);
            dst[idx++] = static_cast<float>(lay[i].y);
            dst[idx++] = static_cast<float>(lay[i].a);
        }
    }
    return out;
}

std::vector<Layout> decode_f32_pack(const uint8_t* raw, size_t len, int n) {
    const size_t stride = static_cast<size_t>(n) * 12u;
    if (n <= 0 || len == 0 || (len % stride) != 0) {
        throw std::runtime_error("decode_f32_pack: invalid byte length");
    }
    const size_t k = len / stride;
    std::vector<Layout> out(k, Layout(n));
    size_t off = 0;
    for (size_t b = 0; b < k; ++b) {
        for (int i = 0; i < n; ++i) {
            float fx, fy, fa;
            std::memcpy(&fx, raw + off, 4); off += 4;
            std::memcpy(&fy, raw + off, 4); off += 4;
            std::memcpy(&fa, raw + off, 4); off += 4;
            out[b][i] = {static_cast<double>(fx), static_cast<double>(fy), static_cast<double>(fa)};
        }
    }
    return out;
}

}  // namespace ff
