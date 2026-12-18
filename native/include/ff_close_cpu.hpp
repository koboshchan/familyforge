#pragma once

#include "ff_families.hpp"
#include "ff_geometry.hpp"

#include <optional>
#include <vector>

namespace ff {

struct SparseLPResult {
    bool success = false;
    double obj = 0.0;
    std::vector<double> x;
    std::vector<double> duals;  // nonnegative duals for A x <= b
};

// Solve: min c^T x  s.t.  A x <= b,  lb[j] <= x[j] <= ub[j]  (ub[j] >= 1e20 treated as +inf)
// Matrix A in CSR: row_ptr (m+1), col_idx (nnz), val (nnz).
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
    int max_iters = 38,
    double tol = 1e-9);

std::optional<Layout> phr_alm_prepolish_cpp(
    const Layout& p_in,
    double L_ref,
    int outer_iters = 8,
    int inner_iters = 105);

std::optional<Layout> infeasible_corner_sqp_cpp(
    const Layout& q_init,
    double L_target,
    int steps = 36,
    double budget_sec = 8.0,
    double max_rad = 0.0020,
    double initial_radius = 0.0014,
    double M_pen = 8.0);

std::optional<Layout> sparse_corner_soc_cpp(
    const Layout& p_feas,
    int steps = 28,
    double budget_sec = 8.0,
    double initial_radius = 0.0005,
    double max_rad = 0.0018);

struct CloseResult {
    Layout p_best;
    double L_best = 1e9;
    double min_gap = 0.0;
    bool beats_raw = false;
    double delta_L = 0.0;
    double elapsed_sec = 0.0;
};

CloseResult hybrid_close_candidate_cpp(
    const Layout& p_init,
    double L_main,
    double trust_init = 0.020,
    int max_lp_iters = 20,
    int alm_outer = 8,
    int alm_inner = 105,
    double time_budget_sec = 25.0);

// Fast 3.5s callback suitable for `run_cpu_family_search_cpp` direct König+SQP fast-path
FastCloseCallback make_fast_konig_sqp_closer();

}  // namespace ff
