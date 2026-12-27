#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace ff {

constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double HALF_PI = 0.5 * PI;
constexpr double QUARTER_PI = 0.25 * PI;
constexpr double SQRT2 = 1.414213562373095048801688724209698079;

struct Pose {
    double x = 0.0;
    double y = 0.0;
    double a = 0.0;
};

struct PoseF32 {
    float x = 0.0f;
    float y = 0.0f;
    float a = 0.0f;
};

using Layout = std::vector<Pose>;

inline double fold_angle_pm_pi4(double a) {
    double m = std::fmod(a + QUARTER_PI, HALF_PI);
    if (m < 0.0) m += HALF_PI;
    return m - QUARTER_PI;
}

inline double half_extent(double a) {
    return 0.5 * (std::abs(std::cos(a)) + std::abs(std::sin(a)));
}

inline double pair_sat_penetration(const Pose& pi, double ci, double si,
                                   const Pose& pj, double cj, double sj) {
    double dx = pj.x - pi.x;
    double dy = pj.y - pi.y;
    double co = ci * cj + si * sj;
    double so = si * cj - ci * sj;
    double r = 0.5 * (1.0 + std::abs(co) + std::abs(so));
    double s1 = std::max(std::abs(dx * ci + dy * si), std::abs(dy * ci - dx * si));
    double s2 = std::max(std::abs(dx * cj + dy * sj), std::abs(dy * cj - dx * sj));
    return r - std::max(s1, s2);  // > 0 means strict overlap, < 0 means separated
}

// Flat zero-heap-allocation 2D spatial hash grid for fast O(N) pair queries up to n=1000
struct SpatialGrid2D {
    static constexpr int MAX_DIM = 48;
    static constexpr int MAX_CELLS = MAX_DIM * MAX_DIM;
    double ox = 0.0;
    double oy = 0.0;
    double inv_cell = 1.0 / 1.45;
    int gx = 1;
    int gy = 1;
    std::array<int32_t, MAX_CELLS> head;
    std::vector<int32_t> next;

    void build(const Layout& p, double cell_size = 1.45);

    template <typename Fn>
    void for_each_close_pair(const Layout& p, double cutoff, Fn&& fn) const {
        const int n = static_cast<int>(p.size());
        const double cut2 = cutoff * cutoff;
        for (int i = 0; i < n; ++i) {
            int cx = std::clamp(static_cast<int>((p[i].x - ox) * inv_cell), 0, gx - 1);
            int cy = std::clamp(static_cast<int>((p[i].y - oy) * inv_cell), 0, gy - 1);
            for (int dy = -1; dy <= 1; ++dy) {
                int ny = cy + dy;
                if (ny < 0 || ny >= gy) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = cx + dx;
                    if (nx < 0 || nx >= gx) continue;
                    int j = head[ny * gx + nx];
                    // build() prepends increasing indices, so each chain is descending.
                    while (j > i) {
                        double ddx = p[j].x - p[i].x;
                        double ddy = p[j].y - p[i].y;
                        if (ddx * ddx + ddy * ddy <= cut2) {
                            fn(i, j);
                        }
                        j = next[j];
                    }
                }
            }
        }
    }

    template <typename Fn>
    void query_point(double qx, double qy, const Layout& p, double cutoff, Fn&& fn) const {
        const double cut2 = cutoff * cutoff;
        int cx = std::clamp(static_cast<int>((qx - ox) * inv_cell), 0, gx - 1);
        int cy = std::clamp(static_cast<int>((qy - oy) * inv_cell), 0, gy - 1);
        for (int dy = -1; dy <= 1; ++dy) {
            int ny = cy + dy;
            if (ny < 0 || ny >= gy) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                int nx = cx + dx;
                if (nx < 0 || nx >= gx) continue;
                int j = head[ny * gx + nx];
                while (j >= 0) {
                    double ddx = p[j].x - qx;
                    double ddy = p[j].y - qy;
                    if (ddx * ddx + ddy * ddy <= cut2) {
                        fn(j);
                    }
                    j = next[j];
                }
            }
        }
    }
};

std::pair<Layout, double> box_0L(const Layout& p);
std::pair<Layout, double> center_box(const Layout& p);
double bounding_extent(const Layout& p);
Layout apply_d4_0L(const Layout& p, int sym);
Layout apply_d4_centered(const Layout& p, int sym);

double sat_max_overlap(const Layout& p);

struct StressStats {
    double max_ov = 0.0;
    double sum_ov = 0.0;
    int num_bad = 0;
};
StressStats pair_stress_stats(const Layout& p);

struct ConflictEdge {
    int ia;
    int ib;
    double ov;
};
std::vector<ConflictEdge> sat_bipartite_conflicts(const Layout& a, const Layout& b, double tol = 0.0);

struct InflatedResult {
    double L = 0.0;
    double min_gap = 0.0;  // >= 0 means separated
    Layout p;
};
InflatedResult inflated_layout(const Layout& p, double safety = 1e-12);

// Protocol-identical D4-invariant basin fingerprint matching `sat_gpu.py` & `worker.py`
std::string layout_basin_hash(const Layout& p);

// Binary blob codec matching `forge_v3_client.py` little-endian `<f8` / `<f4`
std::vector<uint8_t> encode_f64_layout(const Layout& p);
Layout decode_f64_layout(const uint8_t* raw, size_t len, int n);
std::vector<uint8_t> encode_f32_pack(const std::vector<Layout>& pack, int n);
std::vector<Layout> decode_f32_pack(const uint8_t* raw, size_t len, int n);

}  // namespace ff
