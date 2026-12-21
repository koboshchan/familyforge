#include "ff_close_cpu.hpp"
#include "normal_cholesky.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <unordered_map>

namespace ff {
namespace {

constexpr double INF_BOUND = 1e19;

// Sparse-aware right-looking Cholesky L L^T solver for SPD matrix A (N x N, lower triangle populated)
// Skips zero entries in column k, reducing 2D planar square-packing normal equations from O(N^3) to ~O(N * bw^2)!
bool factor_dense_cholesky(int N, std::vector<double>& A) {
    thread_local std::vector<int> nz_rows;
    thread_local std::vector<double> col_vals;
    nz_rows.reserve(N);
    col_vals.reserve(N);
    for (int k = 0; k < N; ++k) {
        double diag = A[static_cast<size_t>(k) * N + k];
        if (diag <= 1e-18 || !std::isfinite(diag)) return false;
        double l_kk = std::sqrt(diag);
        A[static_cast<size_t>(k) * N + k] = l_kk;
        double inv_lkk = 1.0 / l_kk;

        nz_rows.clear();
        col_vals.clear();
        for (int i = k + 1; i < N; ++i) {
            double v = A[static_cast<size_t>(i) * N + k];
            if (v != 0.0) {
                double scaled = v * inv_lkk;
                A[static_cast<size_t>(i) * N + k] = scaled;
                nz_rows.push_back(i);
                col_vals.push_back(scaled);
            }
        }
        const int cnt = static_cast<int>(nz_rows.size());
        const int* r_ptr = nz_rows.data();
        const double* v_ptr = col_vals.data();
        for (int a = 0; a < cnt; ++a) {
            const double lik = v_ptr[a];
            double* Ai = &A[static_cast<size_t>(r_ptr[a]) * N];
            for (int b = 0; b <= a; ++b) {
                Ai[r_ptr[b]] -= lik * v_ptr[b];
            }
        }
    }
    return true;
}

void solve_factored(int N, const std::vector<double>& A, const std::vector<double>& rhs, std::vector<double>& x) {
    x.resize(N);
    for (int i = 0; i < N; ++i) {
        double sum = rhs[i];
        const double* Ai = &A[static_cast<size_t>(i) * N];
        for (int k = 0; k < i; ++k) sum -= Ai[k] * x[k];
        x[i] = sum / Ai[i];
    }
    for (int i = N - 1; i >= 0; --i) {
        double sum = x[i];
        for (int k = i + 1; k < N; ++k) sum -= A[static_cast<size_t>(k) * N + i] * x[k];
        x[i] = sum / A[static_cast<size_t>(i) * N + i];
    }
}

bool solve_pcg(
    int m,
    int nv,
    const std::vector<int>& row_ptr,
    const std::vector<int>& col_idx,
    const std::vector<double>& val,
    const std::vector<double>& W,
    const std::vector<double>& Dx,
    const std::vector<double>& rhs,
    std::vector<double>& dx) {
    // Matrix-free Jacobi-Preconditioned Conjugate Gradient
    std::vector<double> inv_diag(nv);
    for (int j = 0; j < nv; ++j) inv_diag[j] = Dx[j];
    for (int i = 0; i < m; ++i) {
        double wi = W[i];
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
            inv_diag[col_idx[k]] += wi * val[k] * val[k];
        }
    }
    for (int j = 0; j < nv; ++j) {
        inv_diag[j] = 1.0 / std::max(1e-15, inv_diag[j]);
    }

    std::vector<double> tmp_m(m);
    auto matvec = [&](const std::vector<double>& p, std::vector<double>& Ap) {
        for (int j = 0; j < nv; ++j) Ap[j] = Dx[j] * p[j];
        for (int i = 0; i < m; ++i) {
            double s = 0.0;
            for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
                s += val[k] * p[col_idx[k]];
            }
            tmp_m[i] = W[i] * s;
        }
        for (int i = 0; i < m; ++i) {
            double u = tmp_m[i];
            if (u == 0.0) continue;
            for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
                Ap[col_idx[k]] += val[k] * u;
            }
        }
    };

    dx.assign(nv, 0.0);
    std::vector<double> r = rhs;
    std::vector<double> z(nv), p(nv), Ap(nv);
    double rz = 0.0, rhs_norm2 = 0.0;
    for (int j = 0; j < nv; ++j) {
        rhs_norm2 += rhs[j] * rhs[j];
        z[j] = inv_diag[j] * r[j];
        p[j] = z[j];
        rz += r[j] * z[j];
    }
    if (rhs_norm2 < 1e-30) return true;
    const double stop_r2 = std::max(1e-26, rhs_norm2 * 1e-20);
    const int max_cg = std::min(600, std::max(160, nv / 2));

    for (int it = 0; it < max_cg; ++it) {
        matvec(p, Ap);
        double pAp = 0.0;
        for (int j = 0; j < nv; ++j) pAp += p[j] * Ap[j];
        if (pAp <= 1e-28 || !std::isfinite(pAp)) break;
        double alpha = rz / pAp;
        double r_norm2 = 0.0, rz_new = 0.0;
        for (int j = 0; j < nv; ++j) {
            dx[j] += alpha * p[j];
            r[j] -= alpha * Ap[j];
            r_norm2 += r[j] * r[j];
            z[j] = inv_diag[j] * r[j];
            rz_new += r[j] * z[j];
        }
        if (r_norm2 <= stop_r2) break;
        double beta = rz_new / std::max(1e-30, rz);
        for (int j = 0; j < nv; ++j) {
            p[j] = z[j] + beta * p[j];
        }
        rz = rz_new;
    }
    for (double v : dx) if (!std::isfinite(v)) return false;
    return true;
}

std::pair<Layout, double> precision_clearance_0L(const Layout& p) {
    auto [q, side] = box_0L(p);
    double ov = sat_max_overlap(q);
    if (ov >= 0.1) return {q, 1e9};
    if (ov < -1e-15) return {q, side};
    static constexpr double PADS[4] = {2e-15, 8e-15, 4e-14, 1e-12};
    for (double pad : PADS) {
        Layout tr = q;
        double sc = (1.0 + pad) / (1.0 - std::max(0.0, ov));
        for (auto& s : tr) {
            s.x = (s.x - 0.5 * side) * sc;
            s.y = (s.y - 0.5 * side) * sc;
        }
        auto [tb, L] = box_0L(tr);
        if (sat_max_overlap(tb) < -1e-15) return {std::move(tb), L};
    }
    double sc = (1.0 + 1e-11) / (1.0 - std::max(0.0, ov));
    for (auto& s : q) { s.x *= sc; s.y *= sc; }
    return box_0L(q);
}

// ---------------------------------------------------------------------------
// Exact 4-Corner Active Constraint Selection, Sparse Jacobian & Hessian
// ---------------------------------------------------------------------------
static constexpr double W_CORNERS[4][2] = {
    {0.5, 0.5}, {-0.5, 0.5}, {-0.5, -0.5}, {0.5, -0.5}
};

struct Active4C {
    std::vector<int> pw_w, pw_o, pw_ax, pw_k;
    std::vector<double> pw_sgn;
    std::vector<int> wl_i, wl_k, wl_type;
};

struct Eval4C {
    std::vector<double> g;
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<double> val;
};

struct CloseScratch {
    std::vector<double> ct, st;
    std::vector<std::array<std::pair<double, double>, 4>> rk;
    SpatialGrid2D grid;
    std::vector<std::vector<std::pair<int, double>>> col_rows;
    Active4C cset_buf;
    Eval4C eval_buf;
};

CloseScratch& close_scratch() {
    thread_local CloseScratch cs;
    return cs;
}

void select_active_constraints_4c_into(
    Active4C& out,
    const Layout& p,
    double ox,
    double oy,
    double side,
    double gap_cut = 0.09) {
    out.pw_w.clear();
    out.pw_o.clear();
    out.pw_ax.clear();
    out.pw_k.clear();
    out.pw_sgn.clear();
    out.wl_i.clear();
    out.wl_k.clear();
    out.wl_type.clear();

    const int n = static_cast<int>(p.size());
    auto& cs = close_scratch();
    cs.ct.resize(n);
    cs.st.resize(n);
    cs.rk.resize(n);
    double* __restrict ct = cs.ct.data();
    double* __restrict st = cs.st.data();
    auto* __restrict rk = cs.rk.data();
    for (int i = 0; i < n; ++i) {
        ct[i] = std::cos(p[i].a);
        st[i] = std::sin(p[i].a);
        for (int k = 0; k < 4; ++k) {
            rk[i][k] = {
                ct[i] * W_CORNERS[k][0] - st[i] * W_CORNERS[k][1],
                st[i] * W_CORNERS[k][0] + ct[i] * W_CORNERS[k][1]
            };
        }
    }

    cs.grid.build(p, 1.56);
    cs.grid.for_each_close_pair(p, 1.56, [&](int i, int j) {
        double dx = p[j].x - p[i].x;
        double dy = p[j].y - p[i].y;
        double opts[4][2] = {
            {ct[i], st[i]}, {-st[i], ct[i]},
            {ct[j], st[j]}, {-st[j], ct[j]}
        };
        int pick = 0;
        double best_abs = -1.0, p_val = 0.0;
        for (int k = 0; k < 4; ++k) {
            double pr = opts[k][0] * dx + opts[k][1] * dy;
            if (std::abs(pr) > best_abs) {
                best_abs = std::abs(pr);
                p_val = pr;
                pick = k;
            }
        }
        bool i_owner = (pick < 2);
        int w = i_owner ? i : j;
        int o = i_owner ? j : i;
        int ax = i_owner ? pick : (pick - 2);
        double sgn = i_owner ? (p_val >= 0.0 ? 1.0 : -1.0) : (p_val >= 0.0 ? -1.0 : 1.0);
        double nx = sgn * (ax == 0 ? ct[w] : -st[w]);
        double ny = sgn * (ax == 0 ? st[w] : ct[w]);

        double g_all[4];
        double min_g = 1e30;
        for (int k = 0; k < 4; ++k) {
            double dkx = (p[o].x + rk[o][k].first) - p[w].x;
            double dky = (p[o].y + rk[o][k].second) - p[w].y;
            g_all[k] = nx * dkx + ny * dky - 0.5;
            min_g = std::min(min_g, g_all[k]);
        }
        if (min_g < gap_cut) {
            for (int k = 0; k < 4; ++k) {
                if (g_all[k] < gap_cut || g_all[k] <= min_g + 0.06) {
                    out.pw_w.push_back(w);
                    out.pw_o.push_back(o);
                    out.pw_ax.push_back(ax);
                    out.pw_sgn.push_back(sgn);
                    out.pw_k.push_back(k);
                }
            }
        }
    });

    for (int i = 0; i < n; ++i) {
        for (int wt = 0; wt < 4; ++wt) {
            double gw[4];
            double min_g = 1e30;
            for (int k = 0; k < 4; ++k) {
                double cx = p[i].x + rk[i][k].first;
                double cy = p[i].y + rk[i][k].second;
                if (wt == 0) gw[k] = cx - ox;
                else if (wt == 1) gw[k] = (ox + side) - cx;
                else if (wt == 2) gw[k] = cy - oy;
                else gw[k] = (oy + side) - cy;
                min_g = std::min(min_g, gw[k]);
            }
            for (int k = 0; k < 4; ++k) {
                if ((gw[k] < gap_cut || gw[k] <= min_g + 0.03) && gw[k] < gap_cut + 0.05) {
                    out.wl_i.push_back(i);
                    out.wl_k.push_back(k);
                    out.wl_type.push_back(wt);
                }
            }
        }
    }
}

void eval_g_J_4c_into(Eval4C& res, const std::vector<double>& z, int n, const Active4C& cset, bool need_J = true) {
    const int mp = static_cast<int>(cset.pw_w.size());
    const int mw = static_cast<int>(cset.wl_i.size());
    const int M = mp + mw;
    const int OX = 3 * n, OY = 3 * n + 1, DF = 3 * n + 2;
    const double ox = z[OX], oy = z[OY], side = z[DF];

    auto& cs = close_scratch();
    cs.ct.resize(n);
    cs.st.resize(n);
    cs.rk.resize(n);
    double* __restrict ct = cs.ct.data();
    double* __restrict st = cs.st.data();
    auto* __restrict rk = cs.rk.data();
    for (int i = 0; i < n; ++i) {
        double a = z[3 * i + 2];
        ct[i] = std::cos(a);
        st[i] = std::sin(a);
        for (int k = 0; k < 4; ++k) {
            rk[i][k] = {
                ct[i] * W_CORNERS[k][0] - st[i] * W_CORNERS[k][1],
                st[i] * W_CORNERS[k][0] + ct[i] * W_CORNERS[k][1]
            };
        }
    }

    res.g.resize(M);
    res.row_ptr.clear();
    res.col_idx.clear();
    res.val.clear();
    if (need_J) {
        res.row_ptr.reserve(M + 1);
        res.row_ptr.push_back(0);
        res.col_idx.reserve(6 * mp + 4 * mw);
        res.val.reserve(6 * mp + 4 * mw);
    }

    for (int m = 0; m < mp; ++m) {
        int w = cset.pw_w[m], o = cset.pw_o[m], ax = cset.pw_ax[m], k = cset.pw_k[m];
        double sgn = cset.pw_sgn[m];
        double nx = sgn * (ax == 0 ? ct[w] : -st[w]);
        double ny = sgn * (ax == 0 ? st[w] : ct[w]);
        double apx = -ny, apy = nx;
        double rkx = rk[o][k].first, rky = rk[o][k].second;
        double dx = z[3 * o] + rkx - z[3 * w];
        double dy = z[3 * o + 1] + rky - z[3 * w + 1];
        res.g[m] = (nx * dx + ny * dy) - 0.5;

        if (need_J) {
            double dth_w = apx * dx + apy * dy;
            double dth_o = nx * (-rky) + ny * rkx;
            int cols[6] = {3 * w, 3 * w + 1, 3 * w + 2, 3 * o, 3 * o + 1, 3 * o + 2};
            double vs[6] = {-nx, -ny, dth_w, nx, ny, dth_o};
            for (int q = 0; q < 6; ++q) {
                res.col_idx.push_back(cols[q]);
                res.val.push_back(vs[q]);
            }
            res.row_ptr.push_back(static_cast<int>(res.col_idx.size()));
        }
    }

    for (int m = 0; m < mw; ++m) {
        int i = cset.wl_i[m], k = cset.wl_k[m], wt = cset.wl_type[m];
        double rx = rk[i][k].first, ry = rk[i][k].second;
        double cx = z[3 * i] + rx;
        double cy = z[3 * i + 1] + ry;
        if (wt == 0) {
            res.g[mp + m] = cx - ox;
            if (need_J) {
                res.col_idx.insert(res.col_idx.end(), {3 * i, 3 * i + 2, OX});
                res.val.insert(res.val.end(), {1.0, -ry, -1.0});
                res.row_ptr.push_back(static_cast<int>(res.col_idx.size()));
            }
        } else if (wt == 1) {
            res.g[mp + m] = (ox + side) - cx;
            if (need_J) {
                res.col_idx.insert(res.col_idx.end(), {3 * i, 3 * i + 2, OX, DF});
                res.val.insert(res.val.end(), {-1.0, ry, 1.0, 1.0});
                res.row_ptr.push_back(static_cast<int>(res.col_idx.size()));
            }
        } else if (wt == 2) {
            res.g[mp + m] = cy - oy;
            if (need_J) {
                res.col_idx.insert(res.col_idx.end(), {3 * i + 1, 3 * i + 2, OY});
                res.val.insert(res.val.end(), {1.0, rx, -1.0});
                res.row_ptr.push_back(static_cast<int>(res.col_idx.size()));
            }
        } else {
            res.g[mp + m] = (oy + side) - cy;
            if (need_J) {
                res.col_idx.insert(res.col_idx.end(), {3 * i + 1, 3 * i + 2, OY, DF});
                res.val.insert(res.val.end(), {-1.0, -rx, 1.0, 1.0});
                res.row_ptr.push_back(static_cast<int>(res.col_idx.size()));
            }
        }
    }
}

Eval4C eval_g_J_4c(const std::vector<double>& z, int n, const Active4C& cset, bool need_J = true) {
    Eval4C res;
    eval_g_J_4c_into(res, z, n, cset, need_J);
    return res;
}

// Compute d^T H_lag(lam) d where H_lag = -sum lam_m * d^2 g_m
double eval_d_H_d_4c(
    const std::vector<double>& z,
    int n,
    const Active4C& cset,
    const std::vector<double>& lam,
    const std::vector<double>& d) {
    const int mp = static_cast<int>(cset.pw_w.size());
    const int mw = static_cast<int>(cset.wl_i.size());
    double quad = 0.0;

    auto& cs = close_scratch();
    cs.ct.resize(n);
    cs.st.resize(n);
    double* __restrict ct = cs.ct.data();
    double* __restrict st = cs.st.data();
    for (int i = 0; i < n; ++i) {
        ct[i] = std::cos(z[3 * i + 2]);
        st[i] = std::sin(z[3 * i + 2]);
    }

    for (int m = 0; m < mp; ++m) {
        double lp = lam[m];
        if (std::abs(lp) < 1e-18) continue;
        int w = cset.pw_w[m], o = cset.pw_o[m], ax = cset.pw_ax[m], k = cset.pw_k[m];
        double sgn = cset.pw_sgn[m];
        double cw = ct[w], sw = st[w];
        double co = ct[o], so = st[o];
        double nx = sgn * (ax == 0 ? cw : -sw);
        double ny = sgn * (ax == 0 ? sw : cw);
        double apx = -ny, apy = nx;
        double rkx = co * W_CORNERS[k][0] - so * W_CORNERS[k][1];
        double rky = so * W_CORNERS[k][0] + co * W_CORNERS[k][1];
        double dx = z[3 * o] + rkx - z[3 * w];
        double dy = z[3 * o + 1] + rky - z[3 * w + 1];
        double ad = nx * dx + ny * dy;
        double ark = nx * rkx + ny * rky;

        double dw_x = d[3 * w], dw_y = d[3 * w + 1], dtw = d[3 * w + 2];
        double do_x = d[3 * o], do_y = d[3 * o + 1], dto = d[3 * o + 2];

        quad += lp * (ad * dtw * dtw + ark * dto * dto +
                      2.0 * (apx * dw_x + apy * dw_y - apx * do_x - apy * do_y) * dtw -
                      2.0 * ark * dtw * dto);
    }

    for (int m = 0; m < mw; ++m) {
        double lw = lam[mp + m];
        if (std::abs(lw) < 1e-18) continue;
        int i = cset.wl_i[m], k = cset.wl_k[m], wt = cset.wl_type[m];
        double ci = ct[i], si = st[i];
        double rx = ci * W_CORNERS[k][0] - si * W_CORNERS[k][1];
        double ry = si * W_CORNERS[k][0] + ci * W_CORNERS[k][1];
        double dth = d[3 * i + 2];
        double d2w = (wt == 0) ? (lw * rx) : ((wt == 1) ? (-lw * rx) : ((wt == 2) ? (lw * ry) : (-lw * ry)));
        quad += d2w * dth * dth;
    }
    return quad;
}

std::pair<double, double> sat_l1_merit(const Layout& q, double ox, double oy, double side) {
    const int n = static_cast<int>(q.size());
    double total = 0.0, peak = 0.0;
    auto& cs = close_scratch();
    cs.ct.resize(n);
    cs.st.resize(n);
    double* __restrict c = cs.ct.data();
    double* __restrict s = cs.st.data();
    for (int i = 0; i < n; ++i) {
        c[i] = std::cos(q[i].a);
        s[i] = std::sin(q[i].a);
        double h = 0.5 * (std::abs(c[i]) + std::abs(s[i]));
        double x = q[i].x - ox, y = q[i].y - oy;
        double vx0 = std::max(0.0, h - x), vx1 = std::max(0.0, x + h - side);
        double vy0 = std::max(0.0, h - y), vy1 = std::max(0.0, y + h - side);
        total += vx0 + vx1 + vy0 + vy1;
        peak = std::max({peak, vx0, vx1, vy0, vy1});
    }
    cs.grid.build(q, 1.45);
    cs.grid.for_each_close_pair(q, 1.415, [&](int i, int j) {
        double ov = std::max(0.0, pair_sat_penetration(q[i], c[i], s[i], q[j], c[j], s[j]));
        total += ov;
        peak = std::max(peak, ov);
    });
    return {total, peak};
}

// Fast active-set fixed-box minimum-norm Newton projection (`Ja^T (Ja Ja^T + 1e-12 I)^{-1} rhs`)
std::optional<std::pair<Layout, double>> superlu_restore_step_0L_cpp(
    const Layout& q_0L, double L, double ov) {
    const int n = static_cast<int>(q_0L.size());
    const int free_vars = 3 * n;
    std::vector<double> z(free_vars + 3);
    for (int i = 0; i < n; ++i) {
        z[3 * i] = q_0L[i].x;
        z[3 * i + 1] = q_0L[i].y;
        z[3 * i + 2] = q_0L[i].a;
    }
    z[free_vars] = 0.0; z[free_vars + 1] = 0.0; z[free_vars + 2] = L;

    double cut = std::max(5.0 * ov, 2e-6);
    auto& cs = close_scratch();
    select_active_constraints_4c_into(cs.cset_buf, q_0L, 0.0, 0.0, L, cut);
    eval_g_J_4c_into(cs.eval_buf, z, n, cs.cset_buf, true);
    const auto& ev = cs.eval_buf;
    const int total_rows = static_cast<int>(ev.g.size());
    if (total_rows == 0) return std::nullopt;

    const int max_kb = std::min(600, free_vars);
    std::vector<uint8_t> in_bad(total_rows, 0);
    std::vector<int> bad;
    bad.reserve(64);
    for (int i = 0; i < total_rows; ++i) {
        if (ev.g[i] < 2e-14) {
            in_bad[i] = 1;
            bad.push_back(i);
        }
    }
    if (bad.empty() || static_cast<int>(bad.size()) > max_kb) return std::nullopt;

    if (static_cast<int>(cs.col_rows.size()) < free_vars) cs.col_rows.resize(free_vars);

    std::vector<double> d(free_vars, 0.0), y, M, rhs;
    bool solved_any = false;

    for (int pass = 0; pass < 3; ++pass) {
        const int kb = static_cast<int>(bad.size());
        if (kb == 0 || kb > max_kb) break;

        rhs.resize(kb);
        double max_rhs = 0.0;
        for (int r = 0; r < kb; ++r) {
            rhs[r] = 2e-13 - ev.g[bad[r]];
            max_rhs = std::max(max_rhs, rhs[r]);
        }
        if (max_rhs <= 0.0 && pass == 0) return std::nullopt;

        // Build M = Ja_free * Ja_free^T + 1e-12 I via sparse column incidence (box DOFs >= 3*n frozen)
        M.assign(static_cast<size_t>(kb) * kb, 0.0);
        for (int r = 0; r < kb; ++r) M[static_cast<size_t>(r) * kb + r] = 1e-12;

        std::vector<int> touched_cols;
        touched_cols.reserve(kb * 4);
        for (int r = 0; r < kb; ++r) {
            int row = bad[r];
            for (int p = ev.row_ptr[row]; p < ev.row_ptr[row + 1]; ++p) {
                int c = ev.col_idx[p];
                if (c < free_vars) {
                    if (cs.col_rows[c].empty()) touched_cols.push_back(c);
                    cs.col_rows[c].emplace_back(r, ev.val[p]);
                }
            }
        }
        for (int c : touched_cols) {
            const auto& lst = cs.col_rows[c];
            const int sz = static_cast<int>(lst.size());
            for (int a = 0; a < sz; ++a) {
                const int r1 = lst[a].first;
                const double v1 = lst[a].second;
                double* Mr1 = M.data() + static_cast<size_t>(r1) * kb;
                for (int b = 0; b <= a; ++b) {
                    Mr1[lst[b].first] += v1 * lst[b].second;
                }
            }
            cs.col_rows[c].clear();
        }

        if (!factor_dense_cholesky(kb, M)) break;
        solve_factored(kb, M, rhs, y);

        std::fill(d.begin(), d.end(), 0.0);
        for (int r = 0; r < kb; ++r) {
            int row = bad[r];
            double yr = y[r];
            for (int p = ev.row_ptr[row]; p < ev.row_ptr[row + 1]; ++p) {
                int c = ev.col_idx[p];
                if (c < free_vars) d[c] += ev.val[p] * yr;
            }
        }
        solved_any = true;

        // Check if any near-touching passive constraints became violated under step d
        int added = 0;
        for (int i = 0; i < total_rows; ++i) {
            if (in_bad[i]) continue;
            double pred_g = ev.g[i];
            for (int p = ev.row_ptr[i]; p < ev.row_ptr[i + 1]; ++p) {
                int c = ev.col_idx[p];
                if (c < free_vars) pred_g += ev.val[p] * d[c];
            }
            if (pred_g < -1e-14) {
                in_bad[i] = 1;
                bad.push_back(i);
                ++added;
                if (static_cast<int>(bad.size()) > max_kb) break;
            }
        }
        if (added == 0 || static_cast<int>(bad.size()) > max_kb) break;
    }

    if (!solved_any) return std::nullopt;

    double dmax = 0.0;
    for (int j = 0; j < free_vars; ++j) dmax = std::max(dmax, std::abs(d[j]));
    if (!std::isfinite(dmax) || dmax > std::max(0.008, 10.0 * ov)) return std::nullopt;

    Layout qn = q_0L;
    for (int i = 0; i < n; ++i) {
        qn[i].x += d[3 * i];
        qn[i].y += d[3 * i + 1];
        qn[i].a += d[3 * i + 2];
    }
    auto [qb, Lb] = box_0L(qn);
    double new_ov = std::max(0.0, sat_max_overlap(qb));
    if (new_ov < 2e-15 || new_ov < ov * 0.65) {
        return std::make_pair(std::move(qb), Lb);
    }
    return std::nullopt;
}

std::optional<Layout> familyforge_fixed_angle_lp_cpp(const Layout& p, double trust) {
    const int n = static_cast<int>(p.size());
    std::vector<double> ct(n), st(n);
    double lo_x = 1e30, lo_y = 1e30, hi_x = -1e30, hi_y = -1e30;
    for (int i = 0; i < n; ++i) {
        ct[i] = std::cos(p[i].a);
        st[i] = std::sin(p[i].a);
        double h = 0.5 * (std::abs(ct[i]) + std::abs(st[i]));
        lo_x = std::min(lo_x, p[i].x - h); hi_x = std::max(hi_x, p[i].x + h);
        lo_y = std::min(lo_y, p[i].y - h); hi_y = std::max(hi_y, p[i].y + h);
    }
    double length = std::max(hi_x - lo_x, hi_y - lo_y);

    std::vector<int> row_ptr = {0}, col_idx;
    std::vector<double> val, rhs;

    SpatialGrid2D grid;
    grid.build(p, SQRT2 * (1.0 + 2.0 * trust) + 0.05);
    grid.for_each_close_pair(p, SQRT2 * (1.0 + 2.0 * trust) + 1e-6, [&](int i, int j) {
        double dx = p[j].x - p[i].x, dy = p[j].y - p[i].y;
        double opts[4][2] = {{ct[i], st[i]}, {-st[i], ct[i]}, {ct[j], st[j]}, {-st[j], ct[j]}};
        int pick = 0;
        double best_abs = -1.0, pr_pick = 0.0;
        for (int k = 0; k < 4; ++k) {
            double pr = opts[k][0] * dx + opts[k][1] * dy;
            if (std::abs(pr) > best_abs) { best_abs = std::abs(pr); pr_pick = pr; pick = k; }
        }
        double sgn = (pr_pick >= 0.0) ? 1.0 : -1.0;
        double nx = opts[pick][0] * sgn, ny = opts[pick][1] * sgn;
        double rel = p[i].a - p[j].a;
        double rad = 0.5 * (1.0 + std::abs(std::sin(rel)) + std::abs(std::cos(rel)));
        double gap = best_abs - rad;

        col_idx.insert(col_idx.end(), {2 * i, 2 * i + 1, 2 * j, 2 * j + 1});
        val.insert(val.end(), {nx, ny, -nx, -ny});
        rhs.push_back(gap - 1e-10);
        row_ptr.push_back(static_cast<int>(col_idx.size()));
    });

    if (rhs.empty()) return p;

    for (int i = 0; i < n; ++i) {
        double h = 0.5 * (std::abs(ct[i]) + std::abs(st[i]));
        double walls[4] = {
            (p[i].x - h) - lo_x,
            length + lo_x - (p[i].x + h),
            (p[i].y - h) - lo_y,
            length + lo_y - (p[i].y + h)
        };
        int dims[4] = {0, 0, 1, 1};
        double sgns[4] = {-1.0, 1.0, -1.0, 1.0};
        for (int w = 0; w < 4; ++w) {
            if (walls[w] < 2.0 * trust + 0.11) {
                col_idx.insert(col_idx.end(), {2 * i + dims[w], 2 * n});
                val.insert(val.end(), {sgns[w], (sgns[w] > 0.0 ? -1.0 : 0.0)});
                rhs.push_back(walls[w]);
                row_ptr.push_back(static_cast<int>(col_idx.size()));
            }
        }
    }

    int nv = 2 * n + 1;
    std::vector<double> c(nv, 0.0), lb(nv, -trust), ub(nv, trust);
    c[2 * n] = 1.0;
    lb[2 * n] = -0.1; ub[2 * n] = 0.1;

    auto sol = solve_sparse_box_lp_ipm(static_cast<int>(rhs.size()), nv, row_ptr, col_idx, val, rhs, c, lb, ub);
    if (!sol.success) return std::nullopt;

    Layout q = p;
    for (int i = 0; i < n; ++i) {
        q[i].x += sol.x[2 * i];
        q[i].y += sol.x[2 * i + 1];
    }
    return inflated_layout(q).p;
}

std::optional<Layout> contact_lp_step_cpp(const Layout& p, double trust) {
    const int n = static_cast<int>(p.size());
    double lo_x = 1e30, lo_y = 1e30, hi_x = -1e30, hi_y = -1e30;
    for (int i = 0; i < n; ++i) {
        double h = half_extent(p[i].a);
        lo_x = std::min(lo_x, p[i].x - h); hi_x = std::max(hi_x, p[i].x + h);
        lo_y = std::min(lo_y, p[i].y - h); hi_y = std::max(hi_y, p[i].y + h);
    }
    double length = std::max(hi_x - lo_x, hi_y - lo_y);
    double cut = std::min(0.060, std::max(0.012, 2.8 * trust));

    std::vector<double> z(3 * n + 3);
    for (int i = 0; i < n; ++i) {
        z[3 * i] = p[i].x; z[3 * i + 1] = p[i].y; z[3 * i + 2] = p[i].a;
    }
    z[3 * n] = lo_x; z[3 * n + 1] = lo_y; z[3 * n + 2] = length;

    auto& cs = close_scratch();
    select_active_constraints_4c_into(cs.cset_buf, p, lo_x, lo_y, length, cut);
    eval_g_J_4c_into(cs.eval_buf, z, n, cs.cset_buf, true);
    const auto& ev = cs.eval_buf;
    if (ev.g.empty()) return std::nullopt;

    // Filter rows g < cut and convert -J d <= g - 1e-11
    std::vector<int> row_ptr = {0}, col_idx;
    std::vector<double> val, rhs;
    for (int r = 0; r < static_cast<int>(ev.g.size()); ++r) {
        if (ev.g[r] >= cut) continue;
        for (int k = ev.row_ptr[r]; k < ev.row_ptr[r + 1]; ++k) {
            col_idx.push_back(ev.col_idx[k]);
            val.push_back(-ev.val[k]);
        }
        rhs.push_back(ev.g[r] - 1e-11);
        row_ptr.push_back(static_cast<int>(col_idx.size()));
    }
    if (rhs.empty()) return std::nullopt;

    int nv = 3 * n + 3;
    std::vector<double> c(nv, 0.0), lb(nv), ub(nv);
    for (int i = 0; i < n; ++i) {
        lb[3 * i] = -trust; ub[3 * i] = trust;
        lb[3 * i + 1] = -trust; ub[3 * i + 1] = trust;
        lb[3 * i + 2] = -trust / 3.0; ub[3 * i + 2] = trust / 3.0;
    }
    lb[3 * n] = -trust; ub[3 * n] = trust;
    lb[3 * n + 1] = -trust; ub[3 * n + 1] = trust;
    lb[3 * n + 2] = -0.1; ub[3 * n + 2] = 0.1;
    c[3 * n + 2] = 1.0;

    auto sol = solve_sparse_box_lp_ipm(static_cast<int>(rhs.size()), nv, row_ptr, col_idx, val, rhs, c, lb, ub);
    if (!sol.success) return std::nullopt;

    Layout q = p;
    for (int i = 0; i < n; ++i) {
        q[i].x += sol.x[3 * i];
        q[i].y += sol.x[3 * i + 1];
        q[i].a += sol.x[3 * i + 2];
    }
    return q;
}

}  // namespace

// ---------------------------------------------------------------------------
// Mehrotra Predictor-Corrector Primal-Dual Box-LP Interior-Point Solver
// ---------------------------------------------------------------------------
namespace {
struct IpmWorkspace {
    std::vector<uint8_t> has_ub;
    std::vector<double> vl, vu, zl, zu;
    std::vector<double> inv_vl, inv_vu, inv_s;
    std::vector<double> s, rp, rd, W, Dx;
    std::vector<double> r_sy, r_lz, r_uz, rhs;
    std::vector<double> dx, ds, dy, dzl, dzu;
    std::vector<double> dx_aff, ds_aff, dy_aff, dzl_aff, dzu_aff;
    detail::NormalCholesky factor;
};
IpmWorkspace& ipm_workspace() {
    thread_local IpmWorkspace ws;
    return ws;
}
}  // namespace

SparseLPResult solve_sparse_box_lp_ipm(
    int m,
    int nv,
    const std::vector<int>& row_ptr,
    const std::vector<int>& col_idx,
    const std::vector<double>& val,
    const std::vector<double>& b,
    const std::vector<double>& c,
    const std::vector<double>& lb,
    const std::vector<double>& ub,
    int max_iters,
    double tol) {
    SparseLPResult out;
    if (nv <= 0 || m <= 0) return out;

    auto& ws = ipm_workspace();
    ws.has_ub.resize(nv);
    ws.vl.resize(nv); ws.vu.resize(nv); ws.zl.resize(nv); ws.zu.resize(nv);
    ws.inv_vl.resize(nv); ws.inv_vu.resize(nv); ws.inv_s.resize(m);
    ws.s.resize(m); ws.rp.resize(m); ws.rd.resize(nv); ws.W.resize(m); ws.Dx.resize(nv);
    ws.r_sy.resize(m); ws.r_lz.resize(nv); ws.r_uz.resize(nv); ws.rhs.resize(nv);
    ws.dx.resize(nv); ws.ds.resize(m); ws.dy.resize(m); ws.dzl.resize(nv); ws.dzu.resize(nv);
    ws.dx_aff.resize(nv); ws.ds_aff.resize(m); ws.dy_aff.resize(m); ws.dzl_aff.resize(nv); ws.dzu_aff.resize(nv);

    auto& has_ub = ws.has_ub;
    auto& vl = ws.vl; auto& vu = ws.vu; auto& zl = ws.zl; auto& zu = ws.zu;
    auto& inv_vl = ws.inv_vl; auto& inv_vu = ws.inv_vu; auto& inv_s = ws.inv_s;
    auto& s = ws.s; auto& rp = ws.rp; auto& rd = ws.rd; auto& W = ws.W; auto& Dx = ws.Dx;
    auto& r_sy = ws.r_sy; auto& r_lz = ws.r_lz; auto& r_uz = ws.r_uz; auto& rhs = ws.rhs;
    auto& dx = ws.dx; auto& ds = ws.ds; auto& dy = ws.dy; auto& dzl = ws.dzl; auto& dzu = ws.dzu;
    auto& dx_aff = ws.dx_aff; auto& ds_aff = ws.ds_aff; auto& dy_aff = ws.dy_aff;
    auto& dzl_aff = ws.dzl_aff; auto& dzu_aff = ws.dzu_aff;

    std::vector<double> x(nv), y(m, 1.0);
    bool all_bounded = true;
    for (int j = 0; j < nv; ++j) {
        uint8_t hu = (ub[j] < INF_BOUND) ? 1 : 0;
        has_ub[j] = hu;
        if (hu) {
            x[j] = 0.5 * (lb[j] + ub[j]);
            vl[j] = std::max(1e-3, x[j] - lb[j]);
            vu[j] = std::max(1e-3, ub[j] - x[j]);
            zl[j] = 1.0;
            zu[j] = 1.0;
        } else {
            all_bounded = false;
            x[j] = lb[j] + 1.0;
            vl[j] = 1.0;
            vu[j] = 1.0;
            zl[j] = std::max(1.0, std::abs(c[j]));
            zu[j] = 0.0;
        }
    }

    const int* __restrict rp_ptr = row_ptr.data();
    const int* __restrict ci_ptr = col_idx.data();
    const double* __restrict vv_ptr = val.data();

    for (int i = 0; i < m; ++i) {
        double ax = 0.0;
        for (int k = rp_ptr[i]; k < rp_ptr[i + 1]; ++k) ax += vv_ptr[k] * x[ci_ptr[k]];
        s[i] = std::max(1.0, b[i] - ax + 0.5);
    }

    double b_scale = 1.0, c_scale = 1.0;
    for (double bi : b) b_scale = std::max(b_scale, std::abs(bi));
    for (double cj : c) c_scale = std::max(c_scale, std::abs(cj));

    auto& factor = ws.factor;
    factor.prepare(nv, row_ptr, col_idx, val);
    bool factored = false;
    auto build_and_solve = [&](const std::vector<double>& rsy,
                               const std::vector<double>& rlz,
                               const std::vector<double>& ruz,
                               std::vector<double>& out_dx,
                               std::vector<double>& out_ds,
                               std::vector<double>& out_dy,
                               std::vector<double>& out_dzl,
                               std::vector<double>& out_dzu) -> bool {
        if (all_bounded) {
            for (int j = 0; j < nv; ++j) {
                rhs[j] = rd[j] + rlz[j] * inv_vl[j] - ruz[j] * inv_vu[j];
            }
        } else {
            for (int j = 0; j < nv; ++j) {
                rhs[j] = rd[j] + rlz[j] * inv_vl[j] - ruz[j] * inv_vu[j];
            }
        }
        for (int i = 0; i < m; ++i) {
            double t = (rsy[i] - y[i] * rp[i]) * inv_s[i];
            for (int k = rp_ptr[i]; k < rp_ptr[i + 1]; ++k) {
                rhs[ci_ptr[k]] -= vv_ptr[k] * t;
            }
        }
        if (factored) {
            factor.solve(rhs, out_dx);
        } else if (!solve_pcg(m, nv, row_ptr, col_idx, val, W, Dx, rhs, out_dx)) {
            return false;
        }

        const double* __restrict odx = out_dx.data();
        for (int i = 0; i < m; ++i) {
            double adx = 0.0;
            for (int k = rp_ptr[i]; k < rp_ptr[i + 1]; ++k) adx += vv_ptr[k] * odx[ci_ptr[k]];
            double dsi = rp[i] - adx;
            out_ds[i] = dsi;
            out_dy[i] = (rsy[i] - y[i] * dsi) * inv_s[i];
        }
        if (all_bounded) {
            for (int j = 0; j < nv; ++j) {
                out_dzl[j] = (rlz[j] - zl[j] * odx[j]) * inv_vl[j];
                out_dzu[j] = (ruz[j] + zu[j] * odx[j]) * inv_vu[j];
            }
        } else {
            for (int j = 0; j < nv; ++j) {
                out_dzl[j] = (rlz[j] - zl[j] * odx[j]) * inv_vl[j];
                out_dzu[j] = has_ub[j] ? ((ruz[j] + zu[j] * odx[j]) * inv_vu[j]) : 0.0;
            }
        }
        return true;
    };

    auto max_step = [&](const std::vector<double>& d_x,
                        const std::vector<double>& d_s,
                        const std::vector<double>& d_y,
                        const std::vector<double>& d_zl,
                        const std::vector<double>& d_zu,
                        double tau) -> std::pair<double, double> {
        double ap = 1.0, ad = 1.0;
        for (int i = 0; i < m; ++i) {
            if (d_s[i] < 0.0) ap = std::min(ap, -tau * s[i] / d_s[i]);
            if (d_y[i] < 0.0) ad = std::min(ad, -tau * y[i] / d_y[i]);
        }
        if (all_bounded) {
            for (int j = 0; j < nv; ++j) {
                if (d_x[j] < 0.0) ap = std::min(ap, -tau * vl[j] / d_x[j]);
                else if (d_x[j] > 0.0) ap = std::min(ap, tau * vu[j] / d_x[j]);
                if (d_zl[j] < 0.0) ad = std::min(ad, -tau * zl[j] / d_zl[j]);
                if (d_zu[j] < 0.0) ad = std::min(ad, -tau * zu[j] / d_zu[j]);
            }
        } else {
            for (int j = 0; j < nv; ++j) {
                if (d_x[j] < 0.0) ap = std::min(ap, -tau * vl[j] / d_x[j]);
                if (has_ub[j] && d_x[j] > 0.0) ap = std::min(ap, tau * vu[j] / d_x[j]);
                if (d_zl[j] < 0.0) ad = std::min(ad, -tau * zl[j] / d_zl[j]);
                if (has_ub[j] && d_zu[j] < 0.0) ad = std::min(ad, -tau * zu[j] / d_zu[j]);
            }
        }
        return {std::clamp(ap, 0.0, 1.0), std::clamp(ad, 0.0, 1.0)};
    };

    for (int iter = 0; iter < max_iters; ++iter) {
        double max_rp = 0.0, max_rd = 0.0, comp_sum = 0.0;
        int n_comp = m + (all_bounded ? 2 * nv : nv);

        if (all_bounded) {
            for (int j = 0; j < nv; ++j) {
                rd[j] = -c[j] + zl[j] - zu[j];
                comp_sum += vl[j] * zl[j] + vu[j] * zu[j];
            }
        } else {
            for (int j = 0; j < nv; ++j) {
                rd[j] = -c[j] + zl[j] - (has_ub[j] ? zu[j] : 0.0);
                comp_sum += vl[j] * zl[j];
                if (has_ub[j]) { comp_sum += vu[j] * zu[j]; ++n_comp; }
            }
        }
        for (int i = 0; i < m; ++i) {
            double ax = 0.0;
            const double yi = y[i];
            for (int k = rp_ptr[i]; k < rp_ptr[i + 1]; ++k) {
                int col = ci_ptr[k];
                double vk = vv_ptr[k];
                ax += vk * x[col];
                rd[col] -= vk * yi;
            }
            double rpi = b[i] - ax - s[i];
            rp[i] = rpi;
            max_rp = std::max(max_rp, std::abs(rpi));
            comp_sum += s[i] * yi;
        }
        for (int j = 0; j < nv; ++j) max_rd = std::max(max_rd, std::abs(rd[j]));

        double mu = comp_sum / std::max(1, n_comp);
        double eff_tol = std::max(tol, 1e-8);
        if (max_rp <= eff_tol * 5.0 * b_scale && max_rd <= eff_tol * 5.0 * c_scale && mu <= eff_tol * 5.0) {
            out.success = true;
            break;
        }
        if (iter >= 10 && mu <= 5e-9 && max_rp <= 1e-6 * b_scale && max_rd <= 1e-6 * c_scale) {
            out.success = true;
            break;
        }
        if (iter >= 8 && tol >= 1e-8 && mu <= 5e-8 && max_rp <= 5e-6 * b_scale && max_rd <= 5e-6 * c_scale) {
            out.success = true;
            break;
        }

        for (int i = 0; i < m; ++i) {
            double is = 1.0 / s[i];
            inv_s[i] = is;
            W[i] = std::clamp(y[i] * is, 1e-14, 1e14);
        }
        if (all_bounded) {
            for (int j = 0; j < nv; ++j) {
                double ivl = 1.0 / vl[j];
                double ivu = 1.0 / vu[j];
                inv_vl[j] = ivl;
                inv_vu[j] = ivu;
                Dx[j] = std::clamp(zl[j] * ivl + zu[j] * ivu + 1e-11, 1e-12, 1e14);
            }
        } else {
            for (int j = 0; j < nv; ++j) {
                double ivl = 1.0 / vl[j];
                double ivu = has_ub[j] ? (1.0 / vu[j]) : 0.0;
                inv_vl[j] = ivl;
                inv_vu[j] = ivu;
                Dx[j] = std::clamp(zl[j] * ivl + zu[j] * ivu + 1e-11, 1e-12, 1e14);
            }
        }

        factored = factor.factor(row_ptr, val, W, Dx);
        // Predictor (affine scaling, sigma = 0)
        for (int i = 0; i < m; ++i) r_sy[i] = -s[i] * y[i];
        if (all_bounded) {
            for (int j = 0; j < nv; ++j) {
                r_lz[j] = -vl[j] * zl[j];
                r_uz[j] = -vu[j] * zu[j];
            }
        } else {
            for (int j = 0; j < nv; ++j) {
                r_lz[j] = -vl[j] * zl[j];
                r_uz[j] = has_ub[j] ? (-vu[j] * zu[j]) : 0.0;
            }
        }
        if (!build_and_solve(r_sy, r_lz, r_uz, dx_aff, ds_aff, dy_aff, dzl_aff, dzu_aff)) break;

        auto [ap_aff, ad_aff] = max_step(dx_aff, ds_aff, dy_aff, dzl_aff, dzu_aff, 1.0);
        double mu_aff = 0.0;
        for (int i = 0; i < m; ++i) mu_aff += (s[i] + ap_aff * ds_aff[i]) * (y[i] + ad_aff * dy_aff[i]);
        if (all_bounded) {
            for (int j = 0; j < nv; ++j) {
                mu_aff += (vl[j] + ap_aff * dx_aff[j]) * (zl[j] + ad_aff * dzl_aff[j]) +
                          (vu[j] - ap_aff * dx_aff[j]) * (zu[j] + ad_aff * dzu_aff[j]);
            }
        } else {
            for (int j = 0; j < nv; ++j) {
                mu_aff += (vl[j] + ap_aff * dx_aff[j]) * (zl[j] + ad_aff * dzl_aff[j]);
                if (has_ub[j]) mu_aff += (vu[j] - ap_aff * dx_aff[j]) * (zu[j] + ad_aff * dzu_aff[j]);
            }
        }
        mu_aff /= std::max(1, n_comp);
        double ratio = std::clamp(mu_aff / std::max(1e-20, mu), 0.0, 1.0);
        double sigma = ratio * ratio * ratio;
        double target = sigma * mu;

        // Corrector
        for (int i = 0; i < m; ++i) r_sy[i] = target - s[i] * y[i] - ds_aff[i] * dy_aff[i];
        if (all_bounded) {
            for (int j = 0; j < nv; ++j) {
                r_lz[j] = target - vl[j] * zl[j] - dx_aff[j] * dzl_aff[j];
                r_uz[j] = target - vu[j] * zu[j] + dx_aff[j] * dzu_aff[j];
            }
        } else {
            for (int j = 0; j < nv; ++j) {
                r_lz[j] = target - vl[j] * zl[j] - dx_aff[j] * dzl_aff[j];
                r_uz[j] = has_ub[j] ? (target - vu[j] * zu[j] + dx_aff[j] * dzu_aff[j]) : 0.0;
            }
        }
        if (!build_and_solve(r_sy, r_lz, r_uz, dx, ds, dy, dzl, dzu)) break;

        auto [ap, ad] = max_step(dx, ds, dy, dzl, dzu, 0.995);
        if (ap < 1e-12 && ad < 1e-12) break;

        for (int i = 0; i < m; ++i) {
            s[i] = std::max(1e-16, s[i] + ap * ds[i]);
            y[i] = std::max(1e-16, y[i] + ad * dy[i]);
        }
        if (all_bounded) {
            for (int j = 0; j < nv; ++j) {
                double xj = std::clamp(x[j] + ap * dx[j], lb[j] + 1e-15, ub[j] - 1e-15);
                x[j] = xj;
                vu[j] = std::max(1e-16, ub[j] - xj);
                zu[j] = std::max(1e-16, zu[j] + ad * dzu[j]);
                vl[j] = std::max(1e-16, xj - lb[j]);
                zl[j] = std::max(1e-16, zl[j] + ad * dzl[j]);
            }
        } else {
            for (int j = 0; j < nv; ++j) {
                x[j] += ap * dx[j];
                if (has_ub[j]) {
                    x[j] = std::clamp(x[j], lb[j] + 1e-15, ub[j] - 1e-15);
                    vu[j] = std::max(1e-16, ub[j] - x[j]);
                    zu[j] = std::max(1e-16, zu[j] + ad * dzu[j]);
                } else {
                    x[j] = std::max(lb[j] + 1e-15, x[j]);
                }
                vl[j] = std::max(1e-16, x[j] - lb[j]);
                zl[j] = std::max(1e-16, zl[j] + ad * dzl[j]);
            }
        }
    }

    // Verify primal feasibility within relaxed tolerance (accept clean near-optimal IPM iterates)
    double max_viol = 0.0;
    for (int i = 0; i < m; ++i) {
        double ax = 0.0;
        for (int k = rp_ptr[i]; k < rp_ptr[i + 1]; ++k) ax += vv_ptr[k] * x[ci_ptr[k]];
        max_viol = std::max(max_viol, ax - b[i]);
    }
    if (max_viol <= std::max(1e-7, tol * 50.0 * b_scale)) {
        out.success = true;
    }
    if (!out.success) return out;

    double obj = 0.0;
    for (int j = 0; j < nv; ++j) {
        if (has_ub[j]) x[j] = std::clamp(x[j], lb[j], ub[j]);
        else x[j] = std::max(lb[j], x[j]);
        obj += c[j] * x[j];
    }
    out.obj = obj;
    out.x = std::move(x);
    out.duals = std::move(y);
    return out;
}

// ---------------------------------------------------------------------------
// Birgin-Martinez-Raydan PHR Augmented Lagrangian + Two-Loop L-BFGS on CPU
// ---------------------------------------------------------------------------
std::optional<Layout> phr_alm_prepolish_cpp(
    const Layout& p_in,
    double L_ref,
    int outer_iters,
    int inner_iters) {
    if (p_in.size() <= 1 || outer_iters <= 0) return std::nullopt;
    auto [q0, ext0] = center_box(p_in);
    const int n = static_cast<int>(q0.size());
    const int D = 3 * n + 1;

    std::vector<double> z(D);
    for (int i = 0; i < n; ++i) {
        z[3 * i] = q0[i].x; z[3 * i + 1] = q0[i].y; z[3 * i + 2] = q0[i].a;
    }
    z[3 * n] = std::min(ext0, L_ref);

    std::vector<double> lam_wx(n, 0.0), lam_wy(n, 0.0);
    double rho = 400.0;
    constexpr double eps = 1e-8;

    auto best_inf = inflated_layout(q0);
    double best_L = best_inf.L;
    Layout best_q = best_inf.p;

    // Persistent flat L-BFGS + multiplier workspace (zero heap / hash-table churn across 14 threads)
    constexpr int M_HIST = 10;
    struct AlmScratch {
        std::vector<double> S_flat, Y_flat;
        std::vector<double> g, d, z_try, g_try, C_v, S_v;
        SpatialGrid2D grid;
    };
    thread_local AlmScratch asc;
    asc.S_flat.resize(static_cast<size_t>(M_HIST) * D);
    asc.Y_flat.resize(static_cast<size_t>(M_HIST) * D);
    asc.g.resize(D);
    asc.d.resize(D);
    asc.z_try.resize(D);
    asc.g_try.resize(D);
    asc.C_v.resize(n);
    asc.S_v.resize(n);

    struct PairLamEntry { uint64_t key; double lam; };
    std::vector<PairLamEntry> pair_lam, next_plam;
    pair_lam.reserve(static_cast<size_t>(n) * 6u);
    next_plam.reserve(static_cast<size_t>(n) * 6u);

    auto pair_key = [](int a, int b) -> uint64_t {
        return (static_cast<uint64_t>(std::min(a, b)) << 32) | static_cast<uint64_t>(std::max(a, b));
    };

    struct PairItem { int i, j; double lam; };
    std::vector<PairItem> pairs;
    pairs.reserve(static_cast<size_t>(n) * 6u);
    Layout p_cur(n), pv(n);

    for (int outer = 0; outer < outer_iters; ++outer) {
        for (int i = 0; i < n; ++i) p_cur[i] = {z[3 * i], z[3 * i + 1], z[3 * i + 2]};

        pairs.clear();
        asc.grid.build(p_cur, 1.50);
        asc.grid.for_each_close_pair(p_cur, 1.48, [&](int i, int j) {
            uint64_t k = pair_key(i, j);
            double pl = 0.0;
            if (!pair_lam.empty()) {
                auto it = std::lower_bound(
                    pair_lam.begin(), pair_lam.end(), k,
                    [](const PairLamEntry& e, uint64_t key) { return e.key < key; });
                if (it != pair_lam.end() && it->key == k) pl = it->lam;
            }
            pairs.push_back({i, j, pl});
        });

        const double inv_rho = 1.0 / rho;
        double* __restrict C_v = asc.C_v.data();
        double* __restrict S_v = asc.S_v.data();

        auto eval_fg = [&](const std::vector<double>& zv, std::vector<double>& g) -> double {
            std::memset(g.data(), 0, static_cast<size_t>(D) * sizeof(double));
            const double* __restrict zp = zv.data();
            double* __restrict gp = g.data();
            double Lv = zp[3 * n];
            double E = 0.0;
            double gL = 1.0;

            for (int i = 0; i < n; ++i) {
                double x = zp[3 * i], y = zp[3 * i + 1], a = zp[3 * i + 2];
                double C = std::cos(a), S = std::sin(a);
                C_v[i] = C; S_v[i] = S;
                double ac = std::abs(C), as_ = std::abs(S);
                double h = 0.5 * (ac + as_) - 0.5 * Lv;
                double vx = std::abs(x) + h;
                double vy = std::abs(y) + h;
                double sx = std::max(0.0, lam_wx[i] + rho * vx);
                double sy = std::max(0.0, lam_wy[i] + rho * vy);
                E += 0.5 * inv_rho * (sx * sx - lam_wx[i] * lam_wx[i] + sy * sy - lam_wy[i] * lam_wy[i]);

                double gc = C / std::max(eps, ac);
                double gs = S / std::max(eps, as_);
                gp[3 * i] = ((x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0)) * sx;
                gp[3 * i + 1] = ((y > 0.0) ? 1.0 : ((y < 0.0) ? -1.0 : 0.0)) * sy;
                gp[3 * i + 2] = -0.5 * (sx + sy) * (gc * S - gs * C);
                gL -= 0.5 * (sx + sy);
            }

            const int npairs = static_cast<int>(pairs.size());
            const PairItem* __restrict pr_ptr = pairs.data();
            for (int pidx = 0; pidx < npairs; ++pidx) {
                const auto& pr = pr_ptr[pidx];
                int ii = pr.i, jj = pr.j;
                double dx = zp[3 * ii] - zp[3 * jj];
                double dy = zp[3 * ii + 1] - zp[3 * jj + 1];
                if (pr.lam == 0.0 && dx * dx + dy * dy > 2.005) continue;
                double ci = C_v[ii], si = S_v[ii], cj = C_v[jj], sj = S_v[jj];
                double co = ci * cj + si * sj;
                double so = si * cj - ci * sj;
                double aco = std::abs(co), aso = std::abs(so);
                double r = 0.5 * (1.0 + aco + aso);
                double u = dx * ci + dy * si, v = dy * ci - dx * si;
                double w = dx * cj + dy * sj, zz = dy * cj - dx * sj;
                double au = std::abs(u), av = std::abs(v), aw = std::abs(w), az = std::abs(zz);
                double m = std::max(std::max(au, av), std::max(aw, az));
                double ov = r - m;
                double sp = pr.lam + rho * ov;
                if (pr.lam > 0.0) E -= 0.5 * inv_rho * pr.lam * pr.lam;
                if (sp <= 0.0) continue;
                E += 0.5 * inv_rho * sp * sp;

                bool is_u = (au == m);
                bool is_v = (!is_u) && (av == m);
                bool is_w = (!is_u) && (!is_v) && (aw == m);
                double nx, ny;
                if (is_u) { double sg = (u >= 0.0 ? 1.0 : -1.0); nx = ci * sg; ny = si * sg; }
                else if (is_v) { double sg = (v >= 0.0 ? 1.0 : -1.0); nx = -si * sg; ny = ci * sg; }
                else if (is_w) { double sg = (w >= 0.0 ? 1.0 : -1.0); nx = cj * sg; ny = sj * sg; }
                else { double sg = (zz >= 0.0 ? 1.0 : -1.0); nx = -sj * sg; ny = cj * sg; }

                int owner = (is_u || is_v) ? ii : jj;
                double torque = 0.5 * ((so / std::max(eps, aso)) * co - (co / std::max(eps, aco)) * so) * sp;
                double fx = nx * sp, fy = ny * sp;
                gp[3 * ii] -= fx; gp[3 * ii + 1] -= fy; gp[3 * ii + 2] += torque;
                gp[3 * jj] += fx; gp[3 * jj + 1] += fy; gp[3 * jj + 2] -= torque;
                gp[3 * owner + 2] -= (dy * nx - dx * ny) * sp;
            }
            gp[3 * n] = gL;
            return Lv + E;
        };

        double R_hist[M_HIST] = {};
        double alpha_h[M_HIST] = {};
        int head = 0, hist_cnt = 0;

        auto& g = asc.g;
        auto& d = asc.d;
        auto& z_try = asc.z_try;
        auto& g_try = asc.g_try;
        double f = eval_fg(z, g);

        for (int it = 0; it < inner_iters; ++it) {
            double gnorm = 0.0;
            for (int j = 0; j < D; ++j) gnorm = std::max(gnorm, std::abs(g[j]));
            if (gnorm < 1e-10) break;

            std::memcpy(d.data(), g.data(), static_cast<size_t>(D) * sizeof(double));
            int active = std::min(hist_cnt, M_HIST);
            for (int k = 0; k < active; ++k) {
                int idx = (head - 1 - k + M_HIST * 4) % M_HIST;
                const double* __restrict Sh = asc.S_flat.data() + static_cast<size_t>(idx) * D;
                const double* __restrict Yh = asc.Y_flat.data() + static_cast<size_t>(idx) * D;
                double dot = 0.0;
                for (int j = 0; j < D; ++j) dot += Sh[j] * d[j];
                alpha_h[idx] = R_hist[idx] * dot;
                const double ah = alpha_h[idx];
                for (int j = 0; j < D; ++j) d[j] -= ah * Yh[j];
            }

            double gamma = 1.0;
            if (active > 0) {
                int last = (head - 1 + M_HIST * 4) % M_HIST;
                const double* __restrict Sh = asc.S_flat.data() + static_cast<size_t>(last) * D;
                const double* __restrict Yh = asc.Y_flat.data() + static_cast<size_t>(last) * D;
                double sy = 0.0, yy = 0.0;
                for (int j = 0; j < D; ++j) {
                    sy += Sh[j] * Yh[j];
                    yy += Yh[j] * Yh[j];
                }
                if (yy > 1e-24 && sy > 1e-24) gamma = std::clamp(sy / yy, 1e-8, 10.0);
            } else {
                gamma = std::min(1.0, 0.02 / std::max(1.0, gnorm));
            }
            for (int j = 0; j < D; ++j) d[j] *= gamma;

            for (int k = active - 1; k >= 0; --k) {
                int idx = (head - 1 - k + M_HIST * 4) % M_HIST;
                const double* __restrict Sh = asc.S_flat.data() + static_cast<size_t>(idx) * D;
                const double* __restrict Yh = asc.Y_flat.data() + static_cast<size_t>(idx) * D;
                double dot = 0.0;
                for (int j = 0; j < D; ++j) dot += Yh[j] * d[j];
                double sc = alpha_h[idx] - R_hist[idx] * dot;
                for (int j = 0; j < D; ++j) d[j] += Sh[j] * sc;
            }
            for (int j = 0; j < D; ++j) d[j] = -d[j];

            double gd = 0.0;
            for (int j = 0; j < D; ++j) gd += g[j] * d[j];
            if (gd >= 0.0) {
                double sc = -0.01 / std::max(1.0, gnorm);
                for (int j = 0; j < D; ++j) d[j] = g[j] * sc;
                gd = 0.0;
                for (int j = 0; j < D; ++j) gd += g[j] * d[j];
                hist_cnt = 0;
            }

            bool accepted = false;
            double step = 1.0;
            for (int ls = 0; ls < 8; ++ls) {
                for (int j = 0; j < D; ++j) z_try[j] = z[j] + step * d[j];
                double f_try = eval_fg(z_try, g_try);
                if (std::isfinite(f_try) && f_try <= f + 1e-4 * step * gd) {
                    double* __restrict Sh = asc.S_flat.data() + static_cast<size_t>(head) * D;
                    double* __restrict Yh = asc.Y_flat.data() + static_cast<size_t>(head) * D;
                    double sy = 0.0;
                    for (int j = 0; j < D; ++j) {
                        Sh[j] = z_try[j] - z[j];
                        Yh[j] = g_try[j] - g[j];
                        sy += Sh[j] * Yh[j];
                    }
                    if (sy > 1e-20) {
                        R_hist[head] = 1.0 / sy;
                        head = (head + 1) % M_HIST;
                        ++hist_cnt;
                    }
                    z.swap(z_try);
                    g.swap(g_try);
                    f = f_try;
                    accepted = true;
                    break;
                }
                step *= 0.35;
            }
            if (!accepted) break;
        }

        // Update PHR multipliers
        double Lv = z[3 * n];
        double max_v = 0.0;
        for (int i = 0; i < n; ++i) {
            pv[i] = {z[3 * i], z[3 * i + 1], z[3 * i + 2]};
            if (!std::isfinite(pv[i].x) || !std::isfinite(pv[i].y) || !std::isfinite(pv[i].a)) return best_q;
            C_v[i] = std::cos(pv[i].a);
            S_v[i] = std::sin(pv[i].a);
            double h = 0.5 * (std::abs(C_v[i]) + std::abs(S_v[i])) - 0.5 * Lv;
            double vx = std::abs(pv[i].x) + h;
            double vy = std::abs(pv[i].y) + h;
            lam_wx[i] = std::clamp(lam_wx[i] + rho * vx, 0.0, 1e6);
            lam_wy[i] = std::clamp(lam_wy[i] + rho * vy, 0.0, 1e6);
            max_v = std::max({max_v, vx, vy});
        }

        next_plam.clear();
        for (const auto& pr : pairs) {
            double ov = pair_sat_penetration(pv[pr.i], C_v[pr.i], S_v[pr.i], pv[pr.j], C_v[pr.j], S_v[pr.j]);
            max_v = std::max(max_v, ov);
            double upd = std::clamp(pr.lam + rho * ov, 0.0, 1e6);
            if (upd > 1e-10) next_plam.push_back({pair_key(pr.i, pr.j), upd});
        }
        std::sort(next_plam.begin(), next_plam.end(),
                  [](const PairLamEntry& a, const PairLamEntry& b) { return a.key < b.key; });
        pair_lam.swap(next_plam);

        auto inf_cur = inflated_layout(pv);
        if (inf_cur.L < best_L) {
            best_L = inf_cur.L;
            best_q = std::move(inf_cur.p);
        }
        if (max_v < 1e-10) break;
        rho = std::min(5e6, rho * 3.2);
    }
    return best_q;
}

// ---------------------------------------------------------------------------
// Elastic Infeasible Corner-SQP + Sparse Corner-SOC in Pure C++
// ---------------------------------------------------------------------------
std::optional<Layout> infeasible_corner_sqp_cpp(
    const Layout& q_init,
    double L_target,
    int steps,
    double budget_sec,
    double max_rad,
    double initial_radius,
    double M_pen) {
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    auto [q, _] = center_box(q_init);
    const int n = static_cast<int>(q.size());
    if (n <= 1) return std::nullopt;

    const int nvars = 3 * n + 3;
    std::vector<double> z(nvars);
    for (int i = 0; i < n; ++i) {
        z[3 * i] = q[i].x; z[3 * i + 1] = q[i].y; z[3 * i + 2] = q[i].a;
    }
    z[3 * n] = -0.5 * L_target;
    z[3 * n + 1] = -0.5 * L_target;
    z[3 * n + 2] = L_target;

    auto [loss, peak] = sat_l1_merit(q, z[3 * n], z[3 * n + 1], z[3 * n + 2]);
    double merit = z[3 * n + 2] + M_pen * loss;
    double rad = std::min(initial_radius, max_rad);

    for (int step = 0; step < steps; ++step) {
        if (peak < 1e-11 || elapsed() + 0.01 >= budget_sec || rad < 1e-9) break;
        rad = std::min(rad, std::max(1e-8, 4.0 * peak));

        Layout p_cur(n);
        for (int i = 0; i < n; ++i) p_cur[i] = {z[3 * i], z[3 * i + 1], z[3 * i + 2]};
        double cut = std::max(7.25 * rad, 5e-9);
        auto& cs = close_scratch();
        select_active_constraints_4c_into(cs.cset_buf, p_cur, z[3 * n], z[3 * n + 1], z[3 * n + 2], cut);
        const auto& cset = cs.cset_buf;
        if (cset.pw_w.empty() && cset.wl_i.empty()) break;

        eval_g_J_4c_into(cs.eval_buf, z, n, cset, true);
        const auto& ev = cs.eval_buf;
        std::vector<int> rows;
        std::vector<int64_t> raw_ids;
        const int mp = static_cast<int>(cset.pw_w.size());
        for (int r = 0; r < static_cast<int>(ev.g.size()); ++r) {
            if (ev.g[r] < cut) {
                rows.push_back(r);
                int64_t gid = (r < mp)
                    ? (static_cast<int64_t>(cset.pw_w[r]) * n + cset.pw_o[r])
                    : (static_cast<int64_t>(n) * n + cset.wl_i[r - mp] * 4 + cset.wl_type[r - mp]);
                raw_ids.push_back(gid);
            }
        }
        if (rows.empty()) break;

        // Map raw_ids to dense group indices without Red-Black tree allocations
        std::vector<int64_t> uniq_ids = raw_ids;
        std::sort(uniq_ids.begin(), uniq_ids.end());
        uniq_ids.erase(std::unique(uniq_ids.begin(), uniq_ids.end()), uniq_ids.end());
        std::vector<int> grp_idx(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            grp_idx[i] = static_cast<int>(
                std::lower_bound(uniq_ids.begin(), uniq_ids.end(), raw_ids[i]) - uniq_ids.begin());
        }
        int num_grps = static_cast<int>(uniq_ids.size());

        auto solve_elastic = [&](const std::vector<double>& rhs_vec)
            -> std::optional<std::tuple<std::vector<double>, double, std::vector<double>>> {
            std::vector<int> slack_col(num_grps, -1);
            int ns = 0;
            for (size_t i = 0; i < rows.size(); ++i) {
                if (rhs_vec[i] < 0.0 && slack_col[grp_idx[i]] < 0) {
                    slack_col[grp_idx[i]] = ns++;
                }
            }

            std::vector<int> rp_lp = {0}, ci_lp;
            std::vector<double> vv_lp, b_lp(rows.size());
            for (size_t i = 0; i < rows.size(); ++i) {
                int r = rows[i];
                for (int k = ev.row_ptr[r]; k < ev.row_ptr[r + 1]; ++k) {
                    ci_lp.push_back(ev.col_idx[k]);
                    vv_lp.push_back(-ev.val[k]);
                }
                int sc = slack_col[grp_idx[i]];
                if (sc >= 0) {
                    ci_lp.push_back(nvars + sc);
                    vv_lp.push_back(-1.0);
                }
                b_lp[i] = rhs_vec[i] / rad;
                rp_lp.push_back(static_cast<int>(ci_lp.size()));
            }

            int total_v = nvars + ns;
            std::vector<double> c_lp(total_v, 0.0), lb_lp(total_v, -1.0), ub_lp(total_v, 1.0);
            c_lp[nvars - 1] = 1.0;
            for (int s = 0; s < ns; ++s) {
                c_lp[nvars + s] = M_pen;
                lb_lp[nvars + s] = 0.0;
                ub_lp[nvars + s] = INF_BOUND;
            }

            auto sol = solve_sparse_box_lp_ipm(
                static_cast<int>(rows.size()), total_v, rp_lp, ci_lp, vv_lp, b_lp, c_lp, lb_lp, ub_lp);
            if (!sol.success) return std::nullopt;

            std::vector<double> d_out(nvars);
            for (int j = 0; j < nvars; ++j) d_out[j] = rad * sol.x[j];
            double slack_sum = 0.0;
            for (int s = 0; s < ns; ++s) slack_sum += rad * sol.x[nvars + s];
            return std::make_tuple(std::move(d_out), slack_sum, std::move(sol.duals));
        };

        std::vector<double> g_rows(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) g_rows[i] = ev.g[rows[i]];

        auto sol0 = solve_elastic(g_rows);
        if (!sol0) {
            rad *= 0.25;
            continue;
        }

        auto& [d0, sl0, duals0] = *sol0;
        std::vector<double> lam_full(ev.g.size(), 0.0);
        for (size_t i = 0; i < rows.size(); ++i) lam_full[rows[i]] = duals0[i];

        struct Prop { std::vector<double> d; double linear; double curv; };
        std::vector<Prop> props;

        // 1-step 2nd-order exact 4-corner residual correction
        if (loss < 8.0 * rad && elapsed() < budget_sec) {
            std::vector<double> z_tr(nvars);
            for (int j = 0; j < nvars; ++j) z_tr[j] = z[j] + d0[j];
            auto ev_tr = eval_g_J_4c(z_tr, n, cset, false);
            std::vector<double> g_corr(rows.size());
            double max_rem = 0.0;
            for (size_t i = 0; i < rows.size(); ++i) {
                int r = rows[i];
                double jd = 0.0;
                for (int k = ev.row_ptr[r]; k < ev.row_ptr[r + 1]; ++k) jd += ev.val[k] * d0[ev.col_idx[k]];
                double rem = ev_tr.g[r] - (g_rows[i] + jd);
                max_rem = std::max(max_rem, std::abs(rem));
                g_corr[i] = g_rows[i] + rem;
            }
            if (max_rem > 2e-13) {
                if (auto corr = solve_elastic(g_corr)) {
                    auto& [dc, sc, _] = *corr;
                    double c_quad = -0.5 * eval_d_H_d_4c(z, n, cset, lam_full, dc);
                    double c_lin = -dc[nvars - 1] + M_pen * (loss - sc);
                    props.push_back({std::move(dc), c_lin, c_quad});
                }
            }
        }
        double c0_quad = -0.5 * eval_d_H_d_4c(z, n, cset, lam_full, d0);
        double c0_lin = -d0[nvars - 1] + M_pen * (loss - sl0);
        props.push_back({std::move(d0), c0_lin, c0_quad});

        bool accepted = false;
        static constexpr double ALPHAS[6] = {1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125};
        for (const auto& pr : props) {
            if (!std::isfinite(pr.linear + pr.curv)) continue;
            for (double alpha : ALPHAS) {
                if (elapsed() >= budget_sec) break;
                double next_L = z[nvars - 1] + alpha * pr.d[nvars - 1];
                if (next_L <= 0.0) continue;
                Layout q_try(n);
                for (int i = 0; i < n; ++i) {
                    q_try[i] = {
                        z[3 * i] + alpha * pr.d[3 * i],
                        z[3 * i + 1] + alpha * pr.d[3 * i + 1],
                        z[3 * i + 2] + alpha * pr.d[3 * i + 2]
                    };
                }
                double nox = z[3 * n] + alpha * pr.d[3 * n];
                double noy = z[3 * n + 1] + alpha * pr.d[3 * n + 1];
                auto [new_loss, new_peak] = sat_l1_merit(q_try, nox, noy, next_L);
                double new_merit = next_L + M_pen * new_loss;
                double pred = alpha * (pr.linear + alpha * pr.curv);
                if (merit - new_merit <= std::max(2e-14, 1e-4 * pred)) continue;

                for (int j = 0; j < nvars; ++j) z[j] += alpha * pr.d[j];
                merit = new_merit;
                loss = new_loss;
                peak = new_peak;
                rad = std::min(max_rad, rad * (alpha >= 0.75 ? 1.7 : 0.7));
                accepted = true;
                break;
            }
            if (accepted) break;
        }
        if (!accepted) rad *= 0.25;
    }

    Layout out_q(n);
    for (int i = 0; i < n; ++i) out_q[i] = {z[3 * i], z[3 * i + 1], z[3 * i + 2]};
    return center_box(out_q).first;
}

std::optional<Layout> sparse_corner_soc_cpp(
    const Layout& p_feas,
    int steps,
    double budget_sec,
    double initial_radius,
    double max_rad) {
    const int n = static_cast<int>(p_feas.size());
    if (n <= 1 || sat_max_overlap(p_feas) > 1e-8) return std::nullopt;

    auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    auto [p, initial] = box_0L(p_feas);
    double side = initial;
    double cap = max_rad;
    constexpr double floor_rad = 1e-8;
    constexpr double gain_tol = 1e-13;
    constexpr double step_eps = 2.5e-14;
    double rad = std::min(initial_radius, cap);
    if (side <= std::sqrt(static_cast<double>(n)) + step_eps) return std::nullopt;

    const int nvars = 3 * n + 3;
    auto direction = [&](const Layout& q_cur, double L_cur, double radius, bool restore)
        -> std::optional<Layout> {
        radius = std::min(cap, radius);
        std::vector<double> z(nvars);
        for (int i = 0; i < n; ++i) {
            z[3 * i] = q_cur[i].x; z[3 * i + 1] = q_cur[i].y; z[3 * i + 2] = q_cur[i].a;
        }
        z[3 * n] = 0.0; z[3 * n + 1] = 0.0; z[3 * n + 2] = L_cur;

        double cutoff = std::max(7.25 * radius, 5e-9);
        auto& cs = close_scratch();
        select_active_constraints_4c_into(cs.cset_buf, q_cur, 0.0, 0.0, L_cur, cutoff);
        const auto& cset = cs.cset_buf;
        eval_g_J_4c_into(cs.eval_buf, z, n, cset, true);
        const auto& ev = cs.eval_buf;

        std::vector<int> rows, rp_lp = {0}, ci_lp;
        std::vector<double> vv_lp, b_lp;
        for (int r = 0; r < static_cast<int>(ev.g.size()); ++r) {
            if (ev.g[r] >= cutoff) continue;
            rows.push_back(r);
            for (int k = ev.row_ptr[r]; k < ev.row_ptr[r + 1]; ++k) {
                ci_lp.push_back(ev.col_idx[k]);
                vv_lp.push_back(-ev.val[k]);
            }
            b_lp.push_back(ev.g[r] / radius);
            rp_lp.push_back(static_cast<int>(ci_lp.size()));
        }
        if (rows.empty()) return std::nullopt;

        std::vector<double> c_lp(nvars, 0.0), lb_lp(nvars, -1.0), ub_lp(nvars, 1.0);
        c_lp[nvars - 1] = 1.0;

        auto sol = solve_sparse_box_lp_ipm(
            static_cast<int>(rows.size()), nvars, rp_lp, ci_lp, vv_lp, b_lp, c_lp, lb_lp, ub_lp,
            (restore ? 24 : 30),
            (restore ? 2e-8 : (radius < 2e-6 ? 5e-10 : 5e-9)));
        if (!sol.success) return std::nullopt;

        std::vector<double> d(nvars);
        for (int j = 0; j < nvars; ++j) d[j] = sol.x[j] * radius;

        if (!restore) {
            std::vector<double> lam(ev.g.size(), 0.0);
            for (size_t i = 0; i < rows.size(); ++i) lam[rows[i]] = sol.duals[i];
            double pred = -sol.obj * radius - 0.5 * eval_d_H_d_4c(z, n, cset, lam, d);
            if (!std::isfinite(pred) || pred < step_eps) return std::nullopt;
        }

        Layout out_d(n);
        for (int i = 0; i < n; ++i) out_d[i] = {d[3 * i], d[3 * i + 1], d[3 * i + 2]};
        return out_d;
    };

    int consec_reject = 0;
    int tiny_gain_streak = 0;
    for (int st = 0; st < steps; ++st) {
        if (elapsed() >= budget_sec) break;
        auto d = direction(p, side, rad, false);
        double accepted = 0.0, gain = 0.0;

        if (d) {
            static constexpr double RATES[3] = {1.0, 0.375, 0.125};
            for (double rate : RATES) {
                if (elapsed() >= budget_sec) break;
                Layout tr(n);
                for (int i = 0; i < n; ++i) {
                    tr[i] = {p[i].x + rate * (*d)[i].x, p[i].y + rate * (*d)[i].y, p[i].a + rate * (*d)[i].a};
                }
                auto [q, L] = box_0L(tr);
                // Early skip if even before overlap restoration L didn't improve meaningfully
                if (L >= side + 2e-4 * rad + 1e-7) continue;

                const int max_rs = (rate < 0.99) ? 3 : 4;
                for (int rs = 0; rs < max_rs; ++rs) {
                    double ov = std::max(0.0, sat_max_overlap(q));
                    if (ov < 2e-15 || elapsed() >= budget_sec || ov >= 0.06) break;
                    if (ov < 3.5e-3) {
                        if (auto slu = superlu_restore_step_0L_cpp(q, L, ov)) {
                            q = std::move(slu->first);
                            L = slu->second;
                            continue;
                        }
                    }
                    auto corr = direction(q, L, std::max(8e-9, 4.0 * ov), true);
                    if (!corr) {
                        cap = std::max(floor_rad, std::min(0.65 * cap, 0.8 * rad));
                        break;
                    }
                    for (int i = 0; i < n; ++i) {
                        q[i].x += (*corr)[i].x;
                        q[i].y += (*corr)[i].y;
                        q[i].a += (*corr)[i].a;
                    }
                    auto bq = box_0L(q);
                    q = std::move(bq.first);
                    L = bq.second;
                }

                double leftover = sat_max_overlap(q);
                if (leftover >= 0.06) {
                    cap = std::max(floor_rad, std::min(0.65 * cap, 0.8 * rad));
                    continue;
                }
                if (leftover > std::max(1e-12, 0.01 * rad)) {
                    cap = std::max(floor_rad, std::min(0.65 * cap, 0.8 * rad));
                }
                auto [qc, Lc] = precision_clearance_0L(q);
                if (Lc < side - step_eps && sat_max_overlap(qc) < 0.0) {
                    gain = side - Lc;
                    p = std::move(qc);
                    side = Lc;
                    accepted = rate;
                    break;
                }
            }
        }

        if (accepted > 0.0) {
            consec_reject = 0;
            rad = std::min(cap, rad * (accepted > 0.6 ? 2.0 : 0.85));
            if (gain < gain_tol) break;
            if (gain < 5e-9) {
                if (++tiny_gain_streak >= 2) break;
            } else {
                tiny_gain_streak = 0;
            }
        } else {
            if (++consec_reject >= 3) break;
            cap = std::max(floor_rad, std::min(0.65 * cap, 0.8 * rad));
            rad *= 0.2;
        }
        if (rad < floor_rad) break;
    }

    if (side >= initial || sat_max_overlap(p) >= 0.0) return std::nullopt;
    return center_box(p).first;
}

CloseResult hybrid_close_candidate_cpp(
    const Layout& p_init,
    double L_main,
    double trust_init,
    int max_lp_iters,
    int alm_outer,
    int alm_inner,
    double time_budget_sec) {
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    Layout p = center_box(p_init).first;
    auto best_inf = inflated_layout(p);
    double best_L = best_inf.L;
    double best_gap = best_inf.min_gap;
    Layout best_p = std::move(best_inf.p);

    // Stage 0: Elastic Infeasible Corner-SQP on localized soft-seam overlaps
    double ov0 = sat_max_overlap(p);
    if (ov0 > 1e-10 && ov0 < 0.065 && elapsed() < time_budget_sec) {
        double sqp_b = std::min(8.0, std::max(1.0, time_budget_sec * 0.45));
        double L_asp = std::max(std::sqrt(static_cast<double>(p.size())) + 1e-5,
                                std::min(bounding_extent(p), L_main) - 0.0020);
        if (auto q_sqp = infeasible_corner_sqp_cpp(p, L_asp, 38, sqp_b)) {
            auto inf_s = inflated_layout(*q_sqp);
            if (inf_s.L < best_L) {
                best_L = inf_s.L;
                best_gap = inf_s.min_gap;
                best_p = inf_s.p;
            }
            double ov_s = sat_max_overlap(*q_sqp);
            if (ov_s <= 1e-10) p = center_box(inf_s.p).first;
            else if (ov_s < ov0 && bounding_extent(*q_sqp) <= bounding_extent(p) + 0.005) {
                p = center_box(*q_sqp).first;
            }
        }
    }

    // Stage A: Birgin PHR-ALM + Two-Loop L-BFGS
    if (alm_outer > 0 && elapsed() < time_budget_sec) {
        if (auto q_alm = phr_alm_prepolish_cpp(p, std::min(L_main, best_L), alm_outer, alm_inner)) {
            auto inf_a = inflated_layout(*q_alm);
            if (inf_a.L < best_L) {
                best_L = inf_a.L;
                best_gap = inf_a.min_gap;
                best_p = inf_a.p;
            }
            if (inf_a.L < bounding_extent(p) - 1e-8) {
                p = center_box(*q_alm).first;
            }
        }
    }

    // Stage B: Frozen-angle translation LP check
    if (elapsed() < time_budget_sec) {
        if (auto q_ff = familyforge_fixed_angle_lp_cpp(p, std::min(0.03, trust_init * 1.5))) {
            auto inf_f = inflated_layout(*q_ff);
            if (inf_f.L < best_L) {
                best_L = inf_f.L;
                best_gap = inf_f.min_gap;
                best_p = inf_f.p;
            }
            if (inf_f.L < bounding_extent(p) - 1e-8) {
                p = center_box(inf_f.p).first;
            }
        }
    }

    // Stage C: Contact-linearization LP + backtracking + repair
    double trust = trust_init;
    double last = bounding_extent(p);
    int consec_fail = 0;
    int stall_streak = 0;

    for (int k = 0; k < max_lp_iters; ++k) {
        double rem = time_budget_sec - elapsed();
        if (rem <= (best_L <= L_main + 0.015 ? std::min(5.0, time_budget_sec * 0.22) : 0.05)) break;

        auto q_full = contact_lp_step_cpp(p, trust);
        if (!q_full) {
            ++consec_fail;
            if (consec_fail >= 2) break;
            trust *= 0.4;
            if (trust < 1e-4) break;
            continue;
        }
        consec_fail = 0;

        Layout chosen_q = *q_full;
        auto chosen_inf = inflated_layout(*q_full);
        if (chosen_inf.L < best_L) {
            best_L = chosen_inf.L;
            best_gap = chosen_inf.min_gap;
            best_p = chosen_inf.p;
        }

        if (chosen_inf.min_gap < -5e-5 || chosen_inf.L > last + 1e-5) {
            static constexpr double RATES[2] = {0.5, 0.2};
            for (double rate : RATES) {
                Layout qt(p.size());
                for (size_t i = 0; i < p.size(); ++i) {
                    qt[i] = {
                        p[i].x + rate * ((*q_full)[i].x - p[i].x),
                        p[i].y + rate * ((*q_full)[i].y - p[i].y),
                        p[i].a + rate * ((*q_full)[i].a - p[i].a),
                    };
                }
                auto itry = inflated_layout(qt);
                if (itry.L < best_L) {
                    best_L = itry.L;
                    best_gap = itry.min_gap;
                    best_p = itry.p;
                }
                if (itry.L < chosen_inf.L - 1e-9) {
                    chosen_q = std::move(qt);
                    chosen_inf = std::move(itry);
                }
                if (chosen_inf.min_gap >= -5e-6 && chosen_inf.L <= last) break;
            }
            if (chosen_inf.min_gap < -2e-5 && trust > 5e-4 && elapsed() < time_budget_sec) {
                if (auto q_rep = familyforge_fixed_angle_lp_cpp(chosen_q, std::min(0.025, trust * 1.5))) {
                    auto irep = inflated_layout(*q_rep);
                    if (irep.L < best_L) {
                        best_L = irep.L;
                        best_gap = irep.min_gap;
                        best_p = irep.p;
                    }
                    if (irep.L < chosen_inf.L - 1e-9) {
                        chosen_q = irep.p;
                        chosen_inf = std::move(irep);
                    }
                }
            }
        }

        double length = bounding_extent(chosen_q);
        if (last - length < 1e-7) {
            if (++stall_streak >= (best_L <= L_main + 0.003 ? 2 : 3)) break;
        } else {
            stall_streak = 0;
        }
        if (k > 0 && length > last + 1e-7) trust *= 0.35;
        else if (length > last - 1e-8) trust *= 0.42;
        if (k >= 2 && best_L > L_main + 0.0055 && (last - length) < 0.0008) break;
        if (k > 3 && length > L_main + 0.008 && best_L > L_main + 0.004) break;
        if (trust < 1e-5) break;
        last = length;
        p = std::move(chosen_q);
        if (k > 14) trust *= 0.37;
    }

    // Stage D: Fast Sparse Corner-SOC (adaptive step budget based on proximity to L_main)
    auto try_soc_improve = [&](const Layout& start_p, int steps, double bud, double r0) {
        if (auto q_soc = sparse_corner_soc_cpp(start_p, steps, bud, r0)) {
            double ov = sat_max_overlap(*q_soc);
            if (ov < -2e-15) {
                double e_soc = bounding_extent(*q_soc);
                if (e_soc < best_L) {
                    best_L = e_soc;
                    best_gap = -ov;
                    best_p = std::move(*q_soc);
                }
            } else {
                auto isoc = inflated_layout(*q_soc, 2e-13);
                if (isoc.L < best_L) {
                    best_L = isoc.L;
                    best_gap = isoc.min_gap;
                    best_p = std::move(isoc.p);
                }
            }
        }
    };

    double rem_soc = time_budget_sec - elapsed();
    if (best_L <= L_main + 0.014 && rem_soc > 0.25) {
        const bool hot = (best_L <= L_main + 0.006);
        int soc_steps = hot ? 28 : 12;
        double soc_budget = hot ? std::min(6.0, rem_soc) : std::min(2.0, rem_soc);
        double soc_r0 = (best_L <= L_main + 0.001) ? 0.00025 : 0.0005;
        try_soc_improve(best_p, soc_steps, soc_budget, soc_r0);
    }

    // Multi-kick defect-targeted basin-hopping & dust-to-nondust deepening:
    // Triggers on hot near-misses (<= +1.5mm) AND newly-found dust/small wins (delta < 50um)
    // to escape local contact frustration into certified non-dust wins (>= 1um)!
    double rem_esc = time_budget_sec - elapsed();
    const bool is_hot_near_miss = (best_L <= L_main + 0.0015 && best_L > L_main - 5e-5);
    if (is_hot_near_miss && rem_esc >= 1.4 && best_p.size() >= 16) {
        const int n_sq = static_cast<int>(best_p.size());
        uint64_t rng_st = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(n_sq * 2654435761ULL) ^
                          static_cast<uint64_t>(std::llround(best_L * 1e9));
        auto next_u = [&]() {
            uint64_t z = (rng_st += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z ^= (z >> 31);
            return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0) - 0.5;
        };

        // Locate (a) tightest wall-pinched square and (b) tightest wall-closest tilted defect square
        int wall_anchor = 0, defect_anchor = -1;
        double worst_wall = -1e9, best_def_sc = -1e9;
        for (int i = 0; i < n_sq; ++i) {
            double h = half_extent(best_p[i].a);
            double w = std::max(std::abs(best_p[i].x) + h, std::abs(best_p[i].y) + h);
            if (w > worst_wall) { worst_wall = w; wall_anchor = i; }
            if (std::abs(fold_angle_pm_pi4(best_p[i].a)) > 0.006) {
                if (w > best_def_sc) { best_def_sc = w; defect_anchor = i; }
            }
        }
        if (defect_anchor < 0) defect_anchor = wall_anchor;

        // Kick 0: tilted-defect pocket hop; Kick 1: wall-pinched relief hop;
        // Kick 2: broader win-deepening / escape hop (runs if Kick 0/1 improved or basin is dust/<= +0.4mm).
        bool improved_any = false;
        for (int kick = 0; kick < 3; ++kick) {
            double rem_k = time_budget_sec - elapsed();
            if (rem_k < 0.85) break;
            if (kick == 2 && !improved_any && best_L > L_main + 0.0004) break;

            const double prev_best_L = best_L;
            const int anc = (kick == 1) ? wall_anchor : defect_anchor;
            const double ax = best_p[anc].x, ay = best_p[anc].y;
            const double rad2 = (kick == 0) ? 9.0 : ((kick == 1) ? 11.5 : 17.6);
            const double amp_xy = (kick == 0) ? 0.0022 : ((kick == 1) ? 0.0026 : 0.0042);
            const double amp_a  = (kick == 0) ? 0.0032 : ((kick == 1) ? 0.0034 : 0.0058);
            const double pull_in = (kick == 1) ? 0.9997 : 0.99985;

            Layout shaken = best_p;
            for (int i = 0; i < n_sq; ++i) {
                double dx = shaken[i].x - ax, dy = shaken[i].y - ay;
                if (dx * dx + dy * dy <= rad2) {
                    shaken[i].x = shaken[i].x * pull_in + next_u() * amp_xy;
                    shaken[i].y = shaken[i].y * pull_in + next_u() * amp_xy;
                    shaken[i].a += next_u() * amp_a;
                }
            }
            const int alm_o = (kick == 2) ? 5 : 4;
            const int alm_i = (kick == 2) ? 80 : 65;
            if (auto q_sh = phr_alm_prepolish_cpp(shaken, std::min(L_main, best_L), alm_o, alm_i)) {
                auto inf_sh = inflated_layout(*q_sh);
                if (inf_sh.L < best_L) {
                    best_L = inf_sh.L;
                    best_gap = inf_sh.min_gap;
                    best_p = inf_sh.p;
                }
                double rem_s = time_budget_sec - elapsed();
                if (inf_sh.L <= std::min(L_main, best_L) + 0.0035 && rem_s > 0.35) {
                    int s_steps = (kick == 2) ? 22 : 18;
                    double s_bud = std::min((kick == 2) ? 2.2 : 1.8, rem_s);
                    try_soc_improve(inf_sh.p, s_steps, s_bud, 0.0003);
                }
            }
            if (best_L < prev_best_L - 1e-9) {
                improved_any = true;
            }
        }
    }

    CloseResult out;
    out.p_best = center_box(best_p).first;
    out.L_best = best_L;
    out.min_gap = best_gap;
    out.beats_raw = (best_L < L_main - 1e-10);
    out.delta_L = L_main - best_L;
    out.elapsed_sec = elapsed();
    return out;
}

FastCloseCallback make_fast_konig_sqp_closer() {
    return [](const Layout& q, double L_ref, const std::string& tag) -> std::optional<DirectClosedItem> {
        auto cl = hybrid_close_candidate_cpp(q, L_ref, 0.006, 8, 2, 60, 2.0);
        DirectClosedItem item;
        item.p_best = std::move(cl.p_best);
        item.L_best = cl.L_best;
        item.min_gap = cl.min_gap;
        item.genome = tag + ";sqp_cpp";
        item.graph_hash = layout_basin_hash(item.p_best);
        return item;
    };
}

}  // namespace ff
