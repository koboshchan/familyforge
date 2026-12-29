#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace ff::detail {

// Supernodal sparse Cholesky for the IPM normal equations D + A^T W A.
// Features initial twin supervariable compression, 8-slot persistent LRU
// symbolic envelope cache, exact sparsity-pattern slot reuse, zero-copy
// persistent factor workspace, and explicit AVX-512 / AVX2 FMA panel kernels.
class NormalCholesky {
    struct Supernode {
        int col_begin = 0;
        int width = 0;
        int height = 0;
        int row_offset = 0;
        size_t val_offset = 0;
    };

    struct SnUpdate {
        int src_sn = 0;
        int p_begin = 0;
        int p_end = 0;
        int offsets = -1;
    };

    struct CachedSymbolic {
        int n = 0;
        size_t products = 0;
        size_t total_L_vals = 0;
        int max_h = 0;
        uint64_t sym_id = 0;
        uint64_t last_used = 0;
        std::vector<int> order;
        std::vector<Supernode> sns;
        std::vector<int> sn_rows;
        std::vector<int> col_to_sn;
        std::vector<size_t> diag_off;
        std::vector<int> upd_start;
        std::vector<SnUpdate> updates;
        std::vector<uint16_t> offsets;
        std::vector<int> index;
    };

    static constexpr int NUM_CACHE_SLOTS = 8;

    struct SymbolicScratch {
        std::vector<std::vector<int>> graph;
        std::vector<std::vector<int>> sv_graph;
        std::vector<int> sv_of, sv_weight, sv_first_member, sv_next_member;
        std::vector<int> hash_order;
        std::vector<int> head_deg, next_v, prev_v, deg;
        std::vector<uint32_t> closed_hash;
        std::vector<int> local, removed, mark, group, remaining;
        std::vector<int> row_pos, row_stamp;
        std::vector<int> q_head, q_next, q_r, q_q, q_slot;
        std::array<CachedSymbolic, NUM_CACHE_SLOTS> caches;
        uint64_t use_tick = 0;
        uint64_t next_sym_id = 1;
        int stamp = 1;

        void ensure_n(int n) {
            if (static_cast<int>(graph.size()) < n) graph.resize(n);
            for (int i = 0; i < n; ++i) graph[i].clear();
            closed_hash.assign(n, 0);
            sv_of.assign(n, -1);
            sv_weight.clear();
            sv_first_member.clear();
            sv_next_member.assign(n, -1);
            if (static_cast<int>(mark.size()) < n) mark.assign(n, 0);
            if (static_cast<int>(row_pos.size()) < n) row_pos.assign(n, 0);
            if (static_cast<int>(row_stamp.size()) < n) row_stamp.assign(n, 0);
            if (stamp > 1000000000) {
                std::fill(mark.begin(), mark.end(), 0);
                std::fill(row_stamp.begin(), row_stamp.end(), 0);
                stamp = 1;
            }
        }
    };

    static SymbolicScratch& sym_scratch() {
        thread_local SymbolicScratch sc;
        return sc;
    }

    static inline uint32_t mix32(uint32_t x) {
        x += 0x9e3779b9u;
        x = (x ^ (x >> 16)) * 0x85ebca6bu;
        x = (x ^ (x >> 13)) * 0xc2b2ae35u;
        return x ^ (x >> 16);
    }

    int n = 0;
    const CachedSymbolic* active_sym_ = nullptr;
    uint64_t active_sym_id_ = 0;
    // L is capped at 1,500,000 entries, well within 32-bit indices.
    std::vector<uint32_t> slots;  // A^T W A nonzero products -> offsets in L

    // Exact CSR pattern cache for zero-overhead slots reuse across identical-pattern LPs
    int last_pattern_n_ = 0;
    size_t last_products_ = 0;
    uint64_t last_pattern_sym_id_ = 0;
    std::vector<int> last_ptr_;
    std::vector<int> last_col_;

    std::vector<double> L;
    std::vector<double> work;
    std::vector<double> panel_buf;
    std::vector<int> map_T;
    std::vector<uint16_t> rel_idx;

    // -----------------------------------------------------------------------
    // Explicit AVX-512 / AVX2 FMA Micro-Kernels (with portable scalar tail)
    // -----------------------------------------------------------------------
    static inline void fma_sub_1col(
        double* __restrict dst, const double* __restrict c0,
        double v0, int start, int len) {
        int idx = start;
#if defined(__AVX512F__)
        const __m512d bv0 = _mm512_set1_pd(v0);
        for (; idx + 7 < len; idx += 8) {
            __m512d d = _mm512_loadu_pd(dst + idx);
            d = _mm512_fnmadd_pd(bv0, _mm512_loadu_pd(c0 + idx), d);
            _mm512_storeu_pd(dst + idx, d);
        }
#endif
#if defined(__AVX2__)
        const __m256d yv0 = _mm256_set1_pd(v0);
        for (; idx + 3 < len; idx += 4) {
            __m256d d = _mm256_loadu_pd(dst + idx);
            d = _mm256_fnmadd_pd(yv0, _mm256_loadu_pd(c0 + idx), d);
            _mm256_storeu_pd(dst + idx, d);
        }
#endif
        for (; idx < len; ++idx) {
            dst[idx] -= v0 * c0[idx];
        }
    }

    static inline void fma_sub_4col(
        double* __restrict dst,
        const double* __restrict c0, const double* __restrict c1,
        const double* __restrict c2, const double* __restrict c3,
        double v0, double v1, double v2, double v3,
        int start, int len) {
        int idx = start;
#if defined(__AVX512F__)
        const __m512d bv0 = _mm512_set1_pd(v0);
        const __m512d bv1 = _mm512_set1_pd(v1);
        const __m512d bv2 = _mm512_set1_pd(v2);
        const __m512d bv3 = _mm512_set1_pd(v3);
        for (; idx + 7 < len; idx += 8) {
            __m512d d = _mm512_loadu_pd(dst + idx);
            d = _mm512_fnmadd_pd(bv0, _mm512_loadu_pd(c0 + idx), d);
            d = _mm512_fnmadd_pd(bv1, _mm512_loadu_pd(c1 + idx), d);
            d = _mm512_fnmadd_pd(bv2, _mm512_loadu_pd(c2 + idx), d);
            d = _mm512_fnmadd_pd(bv3, _mm512_loadu_pd(c3 + idx), d);
            _mm512_storeu_pd(dst + idx, d);
        }
#endif
#if defined(__AVX2__)
        const __m256d yv0 = _mm256_set1_pd(v0);
        const __m256d yv1 = _mm256_set1_pd(v1);
        const __m256d yv2 = _mm256_set1_pd(v2);
        const __m256d yv3 = _mm256_set1_pd(v3);
        for (; idx + 3 < len; idx += 4) {
            __m256d d = _mm256_loadu_pd(dst + idx);
            d = _mm256_fnmadd_pd(yv0, _mm256_loadu_pd(c0 + idx), d);
            d = _mm256_fnmadd_pd(yv1, _mm256_loadu_pd(c1 + idx), d);
            d = _mm256_fnmadd_pd(yv2, _mm256_loadu_pd(c2 + idx), d);
            d = _mm256_fnmadd_pd(yv3, _mm256_loadu_pd(c3 + idx), d);
            _mm256_storeu_pd(dst + idx, d);
        }
#endif
        for (; idx < len; ++idx) {
            dst[idx] -= v0 * c0[idx] + v1 * c1[idx] + v2 * c2[idx] + v3 * c3[idx];
        }
    }

    static inline void fma_sub_4x4_panel(
        double* d0, double* d1, double* d2, double* d3,
        const double* __restrict c0, const double* __restrict c1,
        const double* __restrict c2, const double* __restrict c3,
        double a00, double a10, double a20, double a30,
        double a01, double a11, double a21, double a31,
        double a02, double a12, double a22, double a32,
        double a03, double a13, double a23, double a33,
        int start, int len) {
        int idx = start;
#if defined(__AVX512F__)
        const __m512d b00 = _mm512_set1_pd(a00), b10 = _mm512_set1_pd(a10), b20 = _mm512_set1_pd(a20), b30 = _mm512_set1_pd(a30);
        const __m512d b01 = _mm512_set1_pd(a01), b11 = _mm512_set1_pd(a11), b21 = _mm512_set1_pd(a21), b31 = _mm512_set1_pd(a31);
        const __m512d b02 = _mm512_set1_pd(a02), b12 = _mm512_set1_pd(a12), b22 = _mm512_set1_pd(a22), b32 = _mm512_set1_pd(a32);
        const __m512d b03 = _mm512_set1_pd(a03), b13 = _mm512_set1_pd(a13), b23 = _mm512_set1_pd(a23), b33 = _mm512_set1_pd(a33);
        for (; idx + 7 < len; idx += 8) {
            const __m512d x0 = _mm512_loadu_pd(c0 + idx);
            const __m512d x1 = _mm512_loadu_pd(c1 + idx);
            const __m512d x2 = _mm512_loadu_pd(c2 + idx);
            const __m512d x3 = _mm512_loadu_pd(c3 + idx);

            __m512d v0 = _mm512_loadu_pd(d0 + idx);
            v0 = _mm512_fnmadd_pd(b00, x0, v0);
            v0 = _mm512_fnmadd_pd(b10, x1, v0);
            v0 = _mm512_fnmadd_pd(b20, x2, v0);
            v0 = _mm512_fnmadd_pd(b30, x3, v0);
            _mm512_storeu_pd(d0 + idx, v0);

            __m512d v1 = _mm512_loadu_pd(d1 + idx);
            v1 = _mm512_fnmadd_pd(b01, x0, v1);
            v1 = _mm512_fnmadd_pd(b11, x1, v1);
            v1 = _mm512_fnmadd_pd(b21, x2, v1);
            v1 = _mm512_fnmadd_pd(b31, x3, v1);
            _mm512_storeu_pd(d1 + idx, v1);

            __m512d v2 = _mm512_loadu_pd(d2 + idx);
            v2 = _mm512_fnmadd_pd(b02, x0, v2);
            v2 = _mm512_fnmadd_pd(b12, x1, v2);
            v2 = _mm512_fnmadd_pd(b22, x2, v2);
            v2 = _mm512_fnmadd_pd(b32, x3, v2);
            _mm512_storeu_pd(d2 + idx, v2);

            __m512d v3 = _mm512_loadu_pd(d3 + idx);
            v3 = _mm512_fnmadd_pd(b03, x0, v3);
            v3 = _mm512_fnmadd_pd(b13, x1, v3);
            v3 = _mm512_fnmadd_pd(b23, x2, v3);
            v3 = _mm512_fnmadd_pd(b33, x3, v3);
            _mm512_storeu_pd(d3 + idx, v3);
        }
#endif
#if defined(__AVX2__)
        const __m256d y00 = _mm256_set1_pd(a00), y10 = _mm256_set1_pd(a10), y20 = _mm256_set1_pd(a20), y30 = _mm256_set1_pd(a30);
        const __m256d y01 = _mm256_set1_pd(a01), y11 = _mm256_set1_pd(a11), y21 = _mm256_set1_pd(a21), y31 = _mm256_set1_pd(a31);
        const __m256d y02 = _mm256_set1_pd(a02), y12 = _mm256_set1_pd(a12), y22 = _mm256_set1_pd(a22), y32 = _mm256_set1_pd(a32);
        const __m256d y03 = _mm256_set1_pd(a03), y13 = _mm256_set1_pd(a13), y23 = _mm256_set1_pd(a23), y33 = _mm256_set1_pd(a33);
        for (; idx + 3 < len; idx += 4) {
            const __m256d x0 = _mm256_loadu_pd(c0 + idx);
            const __m256d x1 = _mm256_loadu_pd(c1 + idx);
            const __m256d x2 = _mm256_loadu_pd(c2 + idx);
            const __m256d x3 = _mm256_loadu_pd(c3 + idx);

            __m256d v0 = _mm256_loadu_pd(d0 + idx);
            v0 = _mm256_fnmadd_pd(y00, x0, v0);
            v0 = _mm256_fnmadd_pd(y10, x1, v0);
            v0 = _mm256_fnmadd_pd(y20, x2, v0);
            v0 = _mm256_fnmadd_pd(y30, x3, v0);
            _mm256_storeu_pd(d0 + idx, v0);

            __m256d v1 = _mm256_loadu_pd(d1 + idx);
            v1 = _mm256_fnmadd_pd(y01, x0, v1);
            v1 = _mm256_fnmadd_pd(y11, x1, v1);
            v1 = _mm256_fnmadd_pd(y21, x2, v1);
            v1 = _mm256_fnmadd_pd(y31, x3, v1);
            _mm256_storeu_pd(d1 + idx, v1);

            __m256d v2 = _mm256_loadu_pd(d2 + idx);
            v2 = _mm256_fnmadd_pd(y02, x0, v2);
            v2 = _mm256_fnmadd_pd(y12, x1, v2);
            v2 = _mm256_fnmadd_pd(y22, x2, v2);
            v2 = _mm256_fnmadd_pd(y32, x3, v2);
            _mm256_storeu_pd(d2 + idx, v2);

            __m256d v3 = _mm256_loadu_pd(d3 + idx);
            v3 = _mm256_fnmadd_pd(y03, x0, v3);
            v3 = _mm256_fnmadd_pd(y13, x1, v3);
            v3 = _mm256_fnmadd_pd(y23, x2, v3);
            v3 = _mm256_fnmadd_pd(y33, x3, v3);
            _mm256_storeu_pd(d3 + idx, v3);
        }
#endif
        for (; idx < len; ++idx) {
            const double x0 = c0[idx], x1 = c1[idx], x2 = c2[idx], x3 = c3[idx];
            d0[idx] -= a00 * x0 + a10 * x1 + a20 * x2 + a30 * x3;
            d1[idx] -= a01 * x0 + a11 * x1 + a21 * x2 + a31 * x3;
            d2[idx] -= a02 * x0 + a12 * x1 + a22 * x2 + a32 * x3;
            d3[idx] -= a03 * x0 + a13 * x1 + a23 * x2 + a33 * x3;
        }
    }

    static inline void fma_add_4x4_panel(
        double* __restrict acc0, double* __restrict acc1,
        double* __restrict acc2, double* __restrict acc3,
        const double* __restrict c0, const double* __restrict c1,
        const double* __restrict c2, const double* __restrict c3,
        double a00, double a10, double a20, double a30,
        double a01, double a11, double a21, double a31,
        double a02, double a12, double a22, double a32,
        double a03, double a13, double a23, double a33,
        int len) {
        int idx = 0;
#if defined(__AVX512F__)
        const __m512d b00 = _mm512_set1_pd(a00), b10 = _mm512_set1_pd(a10), b20 = _mm512_set1_pd(a20), b30 = _mm512_set1_pd(a30);
        const __m512d b01 = _mm512_set1_pd(a01), b11 = _mm512_set1_pd(a11), b21 = _mm512_set1_pd(a21), b31 = _mm512_set1_pd(a31);
        const __m512d b02 = _mm512_set1_pd(a02), b12 = _mm512_set1_pd(a12), b22 = _mm512_set1_pd(a22), b32 = _mm512_set1_pd(a32);
        const __m512d b03 = _mm512_set1_pd(a03), b13 = _mm512_set1_pd(a13), b23 = _mm512_set1_pd(a23), b33 = _mm512_set1_pd(a33);
        for (; idx + 7 < len; idx += 8) {
            const __m512d x0 = _mm512_loadu_pd(c0 + idx);
            const __m512d x1 = _mm512_loadu_pd(c1 + idx);
            const __m512d x2 = _mm512_loadu_pd(c2 + idx);
            const __m512d x3 = _mm512_loadu_pd(c3 + idx);

            __m512d v0 = _mm512_loadu_pd(acc0 + idx);
            v0 = _mm512_fmadd_pd(b00, x0, v0);
            v0 = _mm512_fmadd_pd(b10, x1, v0);
            v0 = _mm512_fmadd_pd(b20, x2, v0);
            v0 = _mm512_fmadd_pd(b30, x3, v0);
            _mm512_storeu_pd(acc0 + idx, v0);

            __m512d v1 = _mm512_loadu_pd(acc1 + idx);
            v1 = _mm512_fmadd_pd(b01, x0, v1);
            v1 = _mm512_fmadd_pd(b11, x1, v1);
            v1 = _mm512_fmadd_pd(b21, x2, v1);
            v1 = _mm512_fmadd_pd(b31, x3, v1);
            _mm512_storeu_pd(acc1 + idx, v1);

            __m512d v2 = _mm512_loadu_pd(acc2 + idx);
            v2 = _mm512_fmadd_pd(b02, x0, v2);
            v2 = _mm512_fmadd_pd(b12, x1, v2);
            v2 = _mm512_fmadd_pd(b22, x2, v2);
            v2 = _mm512_fmadd_pd(b32, x3, v2);
            _mm512_storeu_pd(acc2 + idx, v2);

            __m512d v3 = _mm512_loadu_pd(acc3 + idx);
            v3 = _mm512_fmadd_pd(b03, x0, v3);
            v3 = _mm512_fmadd_pd(b13, x1, v3);
            v3 = _mm512_fmadd_pd(b23, x2, v3);
            v3 = _mm512_fmadd_pd(b33, x3, v3);
            _mm512_storeu_pd(acc3 + idx, v3);
        }
#endif
#if defined(__AVX2__)
        const __m256d y00 = _mm256_set1_pd(a00), y10 = _mm256_set1_pd(a10), y20 = _mm256_set1_pd(a20), y30 = _mm256_set1_pd(a30);
        const __m256d y01 = _mm256_set1_pd(a01), y11 = _mm256_set1_pd(a11), y21 = _mm256_set1_pd(a21), y31 = _mm256_set1_pd(a31);
        const __m256d y02 = _mm256_set1_pd(a02), y12 = _mm256_set1_pd(a12), y22 = _mm256_set1_pd(a22), y32 = _mm256_set1_pd(a32);
        const __m256d y03 = _mm256_set1_pd(a03), y13 = _mm256_set1_pd(a13), y23 = _mm256_set1_pd(a23), y33 = _mm256_set1_pd(a33);
        for (; idx + 3 < len; idx += 4) {
            const __m256d x0 = _mm256_loadu_pd(c0 + idx);
            const __m256d x1 = _mm256_loadu_pd(c1 + idx);
            const __m256d x2 = _mm256_loadu_pd(c2 + idx);
            const __m256d x3 = _mm256_loadu_pd(c3 + idx);

            __m256d v0 = _mm256_loadu_pd(acc0 + idx);
            v0 = _mm256_fmadd_pd(y00, x0, v0);
            v0 = _mm256_fmadd_pd(y10, x1, v0);
            v0 = _mm256_fmadd_pd(y20, x2, v0);
            v0 = _mm256_fmadd_pd(y30, x3, v0);
            _mm256_storeu_pd(acc0 + idx, v0);

            __m256d v1 = _mm256_loadu_pd(acc1 + idx);
            v1 = _mm256_fmadd_pd(y01, x0, v1);
            v1 = _mm256_fmadd_pd(y11, x1, v1);
            v1 = _mm256_fmadd_pd(y21, x2, v1);
            v1 = _mm256_fmadd_pd(y31, x3, v1);
            _mm256_storeu_pd(acc1 + idx, v1);

            __m256d v2 = _mm256_loadu_pd(acc2 + idx);
            v2 = _mm256_fmadd_pd(y02, x0, v2);
            v2 = _mm256_fmadd_pd(y12, x1, v2);
            v2 = _mm256_fmadd_pd(y22, x2, v2);
            v2 = _mm256_fmadd_pd(y32, x3, v2);
            _mm256_storeu_pd(acc2 + idx, v2);

            __m256d v3 = _mm256_loadu_pd(acc3 + idx);
            v3 = _mm256_fmadd_pd(y03, x0, v3);
            v3 = _mm256_fmadd_pd(y13, x1, v3);
            v3 = _mm256_fmadd_pd(y23, x2, v3);
            v3 = _mm256_fmadd_pd(y33, x3, v3);
            _mm256_storeu_pd(acc3 + idx, v3);
        }
#endif
        for (; idx < len; ++idx) {
            const double x0 = c0[idx], x1 = c1[idx], x2 = c2[idx], x3 = c3[idx];
            acc0[idx] += a00 * x0 + a10 * x1 + a20 * x2 + a30 * x3;
            acc1[idx] += a01 * x0 + a11 * x1 + a21 * x2 + a31 * x3;
            acc2[idx] += a02 * x0 + a12 * x1 + a22 * x2 + a32 * x3;
            acc3[idx] += a03 * x0 + a13 * x1 + a23 * x2 + a33 * x3;
        }
    }

    // Each square contributes x, y and angle, so three-column panels
    // dominate the small updates. Keep the same left-to-right accumulation
    // as three fma_sub_1col calls, including the AVX scalar remainder.
    static inline double dot3(double a, double b, double c, double x, double y, double z,
                              int i, int len) {
        double v = a * x;
#if defined(__AVX2__) || defined(__AVX512F__)
#if defined(__AVX2__)
        constexpr int lanes = 4;
#else
        constexpr int lanes = 8;
#endif
        if (i < len - len % lanes) {
            return std::fma(c, z, std::fma(b, y, v));
        }
#else
        (void)i;
        (void)len;
#endif
        v += b * y;
        v += c * z;
        return v;
    }

    // Apply rank-wS outer product from LS[:, 0..wS) directly into contiguous LT columns
    // when rowsS[p0..hS) matches rowsT[t0..hT) 1-for-1 (zero indirect scatter!).
    static inline void update_direct_contiguous(
        const double* __restrict LS, int wS, int hS, int p0, int p1,
        double* __restrict LT, int hT, int t0) {
        int u = p0;
        for (; u + 3 < p1; u += 4) {
            const int a = u - p0;
            const int len = hS - u;
            double* d0 = LT + static_cast<size_t>(t0 + a + 0) * hT + (t0 + a);
            double* d1 = LT + static_cast<size_t>(t0 + a + 1) * hT + (t0 + a);
            double* d2 = LT + static_cast<size_t>(t0 + a + 2) * hT + (t0 + a);
            double* d3 = LT + static_cast<size_t>(t0 + a + 3) * hT + (t0 + a);

            int q = 0;
            for (; q + 3 < wS; q += 4) {
                const double* __restrict c0 = LS + static_cast<size_t>(q + 0) * hS + u;
                const double* __restrict c1 = LS + static_cast<size_t>(q + 1) * hS + u;
                const double* __restrict c2 = LS + static_cast<size_t>(q + 2) * hS + u;
                const double* __restrict c3 = LS + static_cast<size_t>(q + 3) * hS + u;
                const double a00 = c0[0], a10 = c1[0], a20 = c2[0], a30 = c3[0];
                const double a01 = c0[1], a11 = c1[1], a21 = c2[1], a31 = c3[1];
                const double a02 = c0[2], a12 = c1[2], a22 = c2[2], a32 = c3[2];
                const double a03 = c0[3], a13 = c1[3], a23 = c2[3], a33 = c3[3];

                d0[0] -= a00 * c0[0] + a10 * c1[0] + a20 * c2[0] + a30 * c3[0];
                d0[1] -= a00 * c0[1] + a10 * c1[1] + a20 * c2[1] + a30 * c3[1];
                d1[1] -= a01 * c0[1] + a11 * c1[1] + a21 * c2[1] + a31 * c3[1];
                d0[2] -= a00 * c0[2] + a10 * c1[2] + a20 * c2[2] + a30 * c3[2];
                d1[2] -= a01 * c0[2] + a11 * c1[2] + a21 * c2[2] + a31 * c3[2];
                d2[2] -= a02 * c0[2] + a12 * c1[2] + a22 * c2[2] + a32 * c3[2];

                fma_sub_4x4_panel(
                    d0, d1, d2, d3, c0, c1, c2, c3,
                    a00, a10, a20, a30, a01, a11, a21, a31,
                    a02, a12, a22, a32, a03, a13, a23, a33, 3, len);
            }
            for (; q < wS; ++q) {
                const double* __restrict cq = LS + static_cast<size_t>(q) * hS + u;
                const double v0 = cq[0], v1 = cq[1], v2 = cq[2], v3 = cq[3];
                d0[0] -= v0 * cq[0];
                d0[1] -= v0 * cq[1]; d1[1] -= v1 * cq[1];
                d0[2] -= v0 * cq[2]; d1[2] -= v1 * cq[2]; d2[2] -= v2 * cq[2];
                for (int idx = 3; idx < len; ++idx) {
                    const double x = cq[idx];
                    d0[idx] -= v0 * x;
                    d1[idx] -= v1 * x;
                    d2[idx] -= v2 * x;
                    d3[idx] -= v3 * x;
                }
            }
        }
        for (; u < p1; ++u) {
            const int a = u - p0;
            const int len = hS - u;
            double* __restrict dst = LT + static_cast<size_t>(t0 + a) * hT + (t0 + a);
            int q = 0;
            for (; q + 3 < wS; q += 4) {
                const double* __restrict c0 = LS + static_cast<size_t>(q + 0) * hS + u;
                const double* __restrict c1 = LS + static_cast<size_t>(q + 1) * hS + u;
                const double* __restrict c2 = LS + static_cast<size_t>(q + 2) * hS + u;
                const double* __restrict c3 = LS + static_cast<size_t>(q + 3) * hS + u;
                fma_sub_4col(dst, c0, c1, c2, c3, c0[0], c1[0], c2[0], c3[0], 0, len);
            }
            for (; q < wS; ++q) {
                const double* __restrict cq = LS + static_cast<size_t>(q) * hS + u;
                const double vq = cq[0];
                if (vq != 0.0) {
                    fma_sub_1col(dst, cq, vq, 0, len);
                }
            }
        }
    }

    bool eliminate_into(SymbolicScratch& sc, CachedSymbolic& out_sym) {
        // 1. Sort/deduplicate initial scalar graph and compute exact closed-neighborhood hashes
        for (int v = 0; v < n; ++v) {
            auto& adj = sc.graph[v];
            std::sort(adj.begin(), adj.end());
            adj.erase(std::unique(adj.begin(), adj.end()), adj.end());
            uint32_t h = mix32(static_cast<uint32_t>(v));
            for (int u : adj) h ^= mix32(static_cast<uint32_t>(u));
            sc.closed_hash[v] = h;
        }

        // 2. Compress initial indistinguishable twins (N[u] == N[v]) into weighted supervariables
        sc.hash_order.resize(n);
        for (int v = 0; v < n; ++v) sc.hash_order[v] = v;
        std::sort(sc.hash_order.begin(), sc.hash_order.end(), [&](int a, int b) {
            if (sc.closed_hash[a] != sc.closed_hash[b]) return sc.closed_hash[a] < sc.closed_hash[b];
            if (sc.graph[a].size() != sc.graph[b].size()) return sc.graph[a].size() < sc.graph[b].size();
            return a < b;
        });

        int num_sv = 0;
        sc.sv_weight.reserve(n);
        sc.sv_first_member.reserve(n);
        for (int idx = 0; idx < n; ) {
            int j = idx + 1;
            const int rep = sc.hash_order[idx];
            const uint32_t h_rep = sc.closed_hash[rep];
            const size_t d_rep = sc.graph[rep].size();
            while (j < n && sc.closed_hash[sc.hash_order[j]] == h_rep &&
                   sc.graph[sc.hash_order[j]].size() == d_rep) {
                ++j;
            }
            int st_rep = ++sc.stamp;
            sc.mark[rep] = st_rep;
            for (int u : sc.graph[rep]) sc.mark[u] = st_rep;

            int sv_id = num_sv++;
            sc.sv_of[rep] = sv_id;
            sc.sv_weight.push_back(1);
            sc.sv_first_member.push_back(rep);
            int last_m = rep;

            for (int k = idx + 1; k < j; ++k) {
                int cand = sc.hash_order[k];
                if (sc.sv_of[cand] >= 0) continue;
                bool same = (sc.mark[cand] == st_rep);
                if (same) {
                    for (int u : sc.graph[cand]) {
                        if (sc.mark[u] != st_rep) { same = false; break; }
                    }
                }
                if (same) {
                    sc.sv_of[cand] = sv_id;
                    sc.sv_weight[sv_id] += 1;
                    sc.sv_next_member[last_m] = cand;
                    last_m = cand;
                }
            }
            while (idx < j && sc.sv_of[sc.hash_order[idx]] >= 0) ++idx;
        }

        if (static_cast<int>(sc.sv_graph.size()) < num_sv) sc.sv_graph.resize(num_sv);
        for (int s = 0; s < num_sv; ++s) sc.sv_graph[s].clear();
        sc.head_deg.assign(n + 1, -1);
        sc.next_v.assign(num_sv, -1);
        sc.prev_v.assign(num_sv, -1);
        sc.deg.assign(num_sv, 0);
        sc.local.assign(num_sv, -1);
        sc.removed.assign(num_sv, 0);
        sc.closed_hash.assign(num_sv, 0);

        int minimum = n;
        auto bucket_push = [&](int s, int d) {
            sc.deg[s] = d;
            if (d < minimum) minimum = d;
            int h = sc.head_deg[d];
            sc.prev_v[s] = -1;
            sc.next_v[s] = h;
            if (h >= 0) sc.prev_v[h] = s;
            sc.head_deg[d] = s;
        };
        auto bucket_erase = [&](int s) {
            int d = sc.deg[s];
            int pv = sc.prev_v[s];
            int nv = sc.next_v[s];
            if (pv >= 0) sc.next_v[pv] = nv;
            else sc.head_deg[d] = nv;
            if (nv >= 0) sc.prev_v[nv] = pv;
        };

        for (int s = 0; s < num_sv; ++s) {
            int rep = sc.sv_first_member[s];
            int st = ++sc.stamp;
            sc.mark[s] = st;
            auto& sadj = sc.sv_graph[s];
            uint32_t hv = mix32(static_cast<uint32_t>(s));
            int wdeg = sc.sv_weight[s] - 1;
            for (int u : sc.graph[rep]) {
                int su = sc.sv_of[u];
                if (sc.mark[su] != st) {
                    sc.mark[su] = st;
                    sadj.push_back(su);
                    hv ^= mix32(static_cast<uint32_t>(su));
                    wdeg += sc.sv_weight[su];
                }
            }
            sc.closed_hash[s] = hv;
            bucket_push(s, wdeg);
        }

        // 3. Weighted minimum-degree supernodal elimination on compressed graph
        out_sym.order.clear();
        out_sym.order.reserve(n);
        out_sym.sns.clear();
        out_sym.sn_rows.clear();
        size_t total_L_vals = 0;
        int max_h = 0;
        int sv_eliminated = 0;

        while (sv_eliminated < num_sv) {
            while (minimum <= n && sc.head_deg[minimum] < 0) ++minimum;
            int pivot = sc.head_deg[minimum];
            const auto& piv_adj = sc.sv_graph[pivot];
            const size_t piv_len = piv_adj.size();
            const uint32_t piv_hash = sc.closed_hash[pivot];

            sc.group.assign(1, pivot);
            sc.remaining.clear();
            sc.local[pivot] = pivot;
            for (int v : piv_adj) sc.local[v] = pivot;

            for (int v : piv_adj) {
                const auto& adj = sc.sv_graph[v];
                if (adj.size() == piv_len && sc.closed_hash[v] == piv_hash &&
                    std::all_of(adj.begin(), adj.end(), [&](int u) { return sc.local[u] == pivot; })) {
                    sc.group.push_back(v);
                } else {
                    sc.remaining.push_back(v);
                }
            }

            const int c0 = static_cast<int>(out_sym.order.size());
            int w = 0;
            for (int sv : sc.group) {
                bucket_erase(sv);
                sc.removed[sv] = 1;
                ++sv_eliminated;
                for (int m = sc.sv_first_member[sv]; m >= 0; m = sc.sv_next_member[m]) {
                    out_sym.order.push_back(m);
                    ++w;
                }
            }

            int r = 0;
            for (int sv : sc.remaining) r += sc.sv_weight[sv];
            const int h = w + r;
            if (h > max_h) max_h = h;

            total_L_vals += static_cast<size_t>(h) * static_cast<size_t>(w);
            if (total_L_vals > 1500000) return false;

            int ro = static_cast<int>(out_sym.sn_rows.size());
            out_sym.sns.push_back({c0, w, h, ro, total_L_vals - static_cast<size_t>(h) * static_cast<size_t>(w)});
            out_sym.sn_rows.resize(ro + h);
            for (int q = 0; q < w; ++q) out_sym.sn_rows[ro + q] = c0 + q;
            int rp = ro + w;
            for (int sv : sc.remaining) {
                for (int m = sc.sv_first_member[sv]; m >= 0; m = sc.sv_next_member[m]) {
                    out_sym.sn_rows[rp++] = m;
                }
            }

            for (int sv : sc.remaining) {
                bucket_erase(sv);
                auto& adj = sc.sv_graph[sv];
                int st = ++sc.stamp;
                sc.mark[sv] = st;
                int count = 0;
                uint32_t hv = mix32(static_cast<uint32_t>(sv));
                int wdeg = sc.sv_weight[sv] - 1;
                for (int u : adj) {
                    if (!sc.removed[u]) {
                        adj[count++] = u;
                        hv ^= mix32(static_cast<uint32_t>(u));
                        wdeg += sc.sv_weight[u];
                    }
                    sc.mark[u] = st;
                }
                adj.resize(count);
                for (int u : sc.remaining) {
                    if (sc.mark[u] != st) {
                        adj.push_back(u);
                        hv ^= mix32(static_cast<uint32_t>(u));
                        wdeg += sc.sv_weight[u];
                    }
                }
                sc.closed_hash[sv] = hv;
                bucket_push(sv, wdeg);
            }
        }

        out_sym.total_L_vals = total_L_vals;
        out_sym.max_h = max_h;
        return true;
    }

    void bind_workspace(const CachedSymbolic& c) {
        active_sym_ = &c;
        active_sym_id_ = c.sym_id;
        const size_t need_panel = static_cast<size_t>(c.max_h) * 4u;
        if (panel_buf.size() < need_panel) panel_buf.resize(need_panel);
        if (static_cast<int>(rel_idx.size()) < c.max_h) rel_idx.resize(static_cast<size_t>(c.max_h));
        L.resize(c.total_L_vals);
        if (static_cast<int>(work.size()) < n) work.resize(n);
        if (static_cast<int>(map_T.size()) < n) map_T.resize(n, 0);
    }

    bool try_build_slots_from_cached(
        SymbolicScratch& sc,
        CachedSymbolic& c,
        const std::vector<int>& ptr,
        const std::vector<int>& col,
        const std::vector<double>& val,
        size_t products) {
        const int num_sn = static_cast<int>(c.sns.size());
        if (static_cast<int>(sc.row_pos.size()) < n) sc.row_pos.assign(n, 0);
        if (static_cast<int>(sc.row_stamp.size()) < n) sc.row_stamp.assign(n, 0);
        if (sc.stamp > 1000000000) {
            std::fill(sc.mark.begin(), sc.mark.end(), 0);
            std::fill(sc.row_stamp.begin(), sc.row_stamp.end(), 0);
            stamp_reset(sc);
        }

        sc.q_head.assign(num_sn, -1);
        if (sc.q_next.size() < products) {
            sc.q_next.resize(products);
            sc.q_r.resize(products);
            sc.q_q.resize(products);
            sc.q_slot.resize(products);
        }
        int* __restrict qh = sc.q_head.data();
        int* __restrict qn = sc.q_next.data();
        int* __restrict qr = sc.q_r.data();
        int* __restrict qq = sc.q_q.data();
        int* __restrict qs = sc.q_slot.data();

        const int* __restrict idx_ptr = c.index.data();
        const int* __restrict c2sn = c.col_to_sn.data();
        const Supernode* __restrict sns_ptr = c.sns.data();
        const int* __restrict ptr_d = ptr.data();
        const int* __restrict col_d = col.data();
        const double* __restrict val_d = val.data();

        slots.resize(products);
        uint32_t* __restrict slot_out = slots.data();

        int slot_cnt = 0;
        int q_cnt = 0;
        const size_t n_rows = ptr.size();
        for (size_t i = 1; i < n_rows; ++i) {
            const int p0 = ptr_d[i - 1], p1 = ptr_d[i];
            for (int a = p0; a < p1; ++a) {
                if (val_d[a] == 0.0) continue;
                const int ca = col_d[a];
                if (static_cast<unsigned>(ca) >= static_cast<unsigned>(n)) return false;
                const int ia = idx_ptr[ca];
                for (int b = p0; b <= a; ++b) {
                    if (val_d[b] == 0.0) continue;
                    const int ib = idx_ptr[col_d[b]];
                    const int j = (ia < ib) ? ia : ib;
                    const int r = (ia < ib) ? ib : ia;
                    const int s = c2sn[j];
                    const auto& sn = sns_ptr[s];
                    const int q = j - sn.col_begin;
                    const int cur_slot = slot_cnt++;
                    // Fast O(1) direct offset when r falls inside diagonal block of supernode s!
                    if (r < sn.col_begin + sn.width) {
                        slot_out[cur_slot] = static_cast<uint32_t>(sn.val_offset + static_cast<size_t>(q) * sn.height + (r - sn.col_begin));
                    } else {
                        qn[q_cnt] = qh[s];
                        qr[q_cnt] = r;
                        qq[q_cnt] = q;
                        qs[q_cnt] = cur_slot;
                        qh[s] = q_cnt++;
                    }
                }
            }
        }

        slots.resize(slot_cnt);
        slot_out = slots.data();
        int* __restrict rpos = sc.row_pos.data();
        int* __restrict rstamp = sc.row_stamp.data();

        for (int s = 0; s < num_sn; ++s) {
            int qid = qh[s];
            if (qid < 0) continue;
            const auto& sn = sns_ptr[s];
            const int* __restrict rows_s = c.sn_rows.data() + sn.row_offset;
            const int st = ++sc.stamp;
            for (int p = sn.width; p < sn.height; ++p) {
                rpos[rows_s[p]] = p;
                rstamp[rows_s[p]] = st;
            }
            while (qid >= 0) {
                const int r = qr[qid];
                if (rstamp[r] != st) return false;  // New edge outside cached envelope
                slot_out[qs[qid]] = static_cast<uint32_t>(sn.val_offset + static_cast<size_t>(qq[qid]) * sn.height + rpos[r]);
                qid = qn[qid];
            }
        }

        c.last_used = ++sc.use_tick;
        bind_workspace(c);
        return true;
    }

    static void stamp_reset(SymbolicScratch& sc) {
        std::fill(sc.mark.begin(), sc.mark.end(), 0);
        std::fill(sc.row_stamp.begin(), sc.row_stamp.end(), 0);
        sc.stamp = 1;
    }

public:
    NormalCholesky() = default;

    NormalCholesky(int nv, const std::vector<int>& ptr, const std::vector<int>& col,
                   const std::vector<double>& val) {
        prepare(nv, ptr, col, val);
    }

    void prepare(int nv, const std::vector<int>& ptr, const std::vector<int>& col,
                 const std::vector<double>& val) {
        n = nv;
        active_sym_ = nullptr;
        L.clear();
        if (n <= 0 || n > 10000) return;

        size_t products = 0;
        const int* __restrict ptr_d = ptr.data();
        const size_t n_rows = ptr.size();
        for (size_t i = 1; i < n_rows; ++i) {
            size_t width = static_cast<size_t>(ptr_d[i] - ptr_d[i - 1]);
            products += width * (width + 1) / 2;
            if (products > 2000000) return;
        }

        bool has_zero = false;
        const double* __restrict val_d = val.data();
        const size_t nnz = val.size();
        for (size_t k = 0; k < nnz; ++k) {
            if (val_d[k] == 0.0) { has_zero = true; break; }
        }

        auto& sc = sym_scratch();

        // 1. Exact CSR sparsity-pattern reuse fast-path (~0.002 ms, zero slot rebuild!)
        if (!has_zero &&
            n == last_pattern_n_ &&
            products == last_products_ &&
            ptr.size() == last_ptr_.size() &&
            col.size() == last_col_.size() &&
            std::memcmp(ptr.data(), last_ptr_.data(), ptr.size() * sizeof(int)) == 0 &&
            std::memcmp(col.data(), last_col_.data(), col.size() * sizeof(int)) == 0) {
            for (auto& cand : sc.caches) {
                if (cand.sym_id == last_pattern_sym_id_ && cand.n == n && !cand.sns.empty()) {
                    cand.last_used = ++sc.use_tick;
                    bind_workspace(cand);
                    return;
                }
            }
        }

        auto record_pattern = [&]() {
            if (!has_zero && active_sym_ != nullptr) {
                last_pattern_n_ = n;
                last_products_ = products;
                last_pattern_sym_id_ = active_sym_->sym_id;
                last_ptr_.assign(ptr.begin(), ptr.end());
                last_col_.assign(col.begin(), col.end());
            } else {
                last_pattern_n_ = 0;
            }
        };

        // 2. Search all 8 LRU envelope cache slots (preferring superset envelopes so smaller restore LPs
        //    hit the forward envelope without evicting or missing!)
        int order_slots[NUM_CACHE_SLOTS];
        int n_cand = 0;
        for (int idx = 0; idx < NUM_CACHE_SLOTS; ++idx) {
            const auto& c = sc.caches[idx];
            if (c.n != n || c.sns.empty()) continue;
            if (products > c.products * 2 + 128) continue;
            if (c.products > products * 5 + 256) continue;
            order_slots[n_cand++] = idx;
        }
        std::sort(order_slots, order_slots + n_cand, [&](int a, int b) {
            const auto& ca = sc.caches[a];
            const auto& cb = sc.caches[b];
            const bool sup_a = (ca.products >= products);
            const bool sup_b = (cb.products >= products);
            if (sup_a != sup_b) return sup_a;
            const size_t da = sup_a ? (ca.products - products) : (products - ca.products);
            const size_t db = sup_b ? (cb.products - products) : (products - cb.products);
            return da < db;
        });
        for (int k = 0; k < n_cand; ++k) {
            if (try_build_slots_from_cached(sc, sc.caches[order_slots[k]], ptr, col, val, products)) {
                record_pattern();
                return;
            }
        }

        // 3. Full supernodal AMD elimination into LRU cache slot
        sc.ensure_n(n);
        const int* __restrict col_d = col.data();
        for (size_t i = 1; i < n_rows; ++i) {
            const int p0 = ptr_d[i - 1], p1 = ptr_d[i];
            for (int a = p0; a < p1; ++a) {
                if (val_d[a] == 0.0) continue;
                for (int b = p0; b < a; ++b) {
                    if (val_d[b] == 0.0 || col_d[a] == col_d[b]) continue;
                    sc.graph[col_d[a]].push_back(col_d[b]);
                    sc.graph[col_d[b]].push_back(col_d[a]);
                }
            }
        }

        int victim = 0;
        for (int idx = 1; idx < NUM_CACHE_SLOTS; ++idx) {
            if (sc.caches[idx].sns.empty()) { victim = idx; break; }
            if (sc.caches[idx].last_used < sc.caches[victim].last_used) victim = idx;
        }
        CachedSymbolic& dst = sc.caches[victim];
        dst.n = 0;
        dst.sns.clear();

        if (!eliminate_into(sc, dst)) {
            dst.sns.clear();
            L.clear();
            return;
        }

        const int num_sn = static_cast<int>(dst.sns.size());
        dst.index.resize(n);
        int* __restrict index = dst.index.data();
        for (int k = 0; k < n; ++k) index[dst.order[k]] = k;

        dst.col_to_sn.resize(n);
        dst.diag_off.resize(n);
        for (int s = 0; s < num_sn; ++s) {
            const auto& sn = dst.sns[s];
            for (int q = 0; q < sn.width; ++q) {
                dst.col_to_sn[sn.col_begin + q] = s;
                dst.diag_off[sn.col_begin + q] = sn.val_offset + static_cast<size_t>(q) * sn.height + q;
            }
            int* r_ptr = dst.sn_rows.data() + sn.row_offset + sn.width;
            int r_cnt = sn.height - sn.width;
            for (int p = 0; p < r_cnt; ++p) r_ptr[p] = index[r_ptr[p]];
            std::sort(r_ptr, r_ptr + r_cnt);
        }

        dst.upd_start.assign(num_sn + 1, 0);
        for (int s = 0; s < num_sn; ++s) {
            const auto& sn = dst.sns[s];
            const int* rows_s = dst.sn_rows.data() + sn.row_offset;
            int p = sn.width;
            while (p < sn.height) {
                int t = dst.col_to_sn[rows_s[p]];
                int lim = dst.sns[t].col_begin + dst.sns[t].width;
                ++dst.upd_start[t + 1];
                while (p < sn.height && rows_s[p] < lim) ++p;
            }
        }
        for (int s = 0; s < num_sn; ++s) dst.upd_start[s + 1] += dst.upd_start[s];
        std::vector<int>& cur_upd = sc.head_deg;
        std::copy(dst.upd_start.begin(), dst.upd_start.end(), cur_upd.begin());
        dst.updates.resize(dst.upd_start.back());
        for (int s = 0; s < num_sn; ++s) {
            const auto& sn = dst.sns[s];
            const int* rows_s = dst.sn_rows.data() + sn.row_offset;
            int p = sn.width;
            while (p < sn.height) {
                int t = dst.col_to_sn[rows_s[p]];
                int lim = dst.sns[t].col_begin + dst.sns[t].width;
                int p0 = p;
                while (p < sn.height && rows_s[p] < lim) ++p;
                dst.updates[cur_upd[t]++] = {s, p0, p};
            }
        }

        // Each numeric factorization scatters the same rows. Materialize
        // small plans once, keeping a bounded fallback for dense fill.
        dst.offsets.clear();
        constexpr size_t budget = 65536;
        for (int t = 0; t < num_sn; ++t) {
            const auto& target = dst.sns[t];
            const int* rows = dst.sn_rows.data() + target.row_offset;
            for (int i = 0; i < target.height; ++i) sc.row_pos[rows[i]] = i;
            for (int ui = dst.upd_start[t]; ui < dst.upd_start[t + 1]; ++ui) {
                auto& u = dst.updates[ui];
                const auto& src = dst.sns[u.src_sn];
                const int* from = dst.sn_rows.data() + src.row_offset + u.p_begin;
                const int count = src.height - u.p_begin;
                if (count == target.height - (from[0] - target.col_begin)) continue;
                if (dst.offsets.size() + count > budget) continue;
                u.offsets = static_cast<int>(dst.offsets.size());
                for (int k = 0; k < count; ++k) dst.offsets.push_back(static_cast<uint16_t>(sc.row_pos[from[k]]));
            }
        }

        dst.n = n;
        dst.products = products;
        dst.sym_id = sc.next_sym_id++;
        dst.last_used = ++sc.use_tick;

        // Build slots against the freshly constructed envelope
        (void)try_build_slots_from_cached(sc, dst, ptr, col, val, products);
        record_pattern();
    }

    bool factor(const std::vector<int>& ptr, const std::vector<double>& val,
                const std::vector<double>& W, const std::vector<double>& D,
                bool regularize = false) {
        if (L.empty() || active_sym_ == nullptr) return false;
        const CachedSymbolic& sym = *active_sym_;
        std::memset(L.data(), 0, sym.total_L_vals * sizeof(double));

        const double* __restrict D_ptr = D.data();
        const int* __restrict ord_ptr = sym.order.data();
        const size_t* __restrict diag_ptr = sym.diag_off.data();
        double* __restrict L_data = L.data();
        for (int j = 0; j < n; ++j) {
            L_data[diag_ptr[j]] = D_ptr[ord_ptr[j]];
        }

        const int* __restrict ptr_data = ptr.data();
        const double* __restrict val_data = val.data();
        const double* __restrict W_data = W.data();
        const uint32_t* __restrict slot_data = slots.data();
        size_t pos = 0;
        const size_t m_rows = W.size();
        for (size_t i = 0; i < m_rows; ++i) {
            const double wi = W_data[i];
            const int p0 = ptr_data[i], p1 = ptr_data[i + 1];
            for (int a = p0; a < p1; ++a) {
                const double va = val_data[a];
                if (va == 0.0) continue;
                const double wa = wi * va;
                for (int b = p0; b <= a; ++b) {
                    const double vb = val_data[b];
                    if (vb != 0.0) L_data[slot_data[pos++]] += wa * vb;
                }
            }
        }

        if (regularize) {
            for (int k = 0; k < n; ++k) L_data[diag_ptr[k]] *= 1.0 + 1e-12;
        }

        const int num_sn = static_cast<int>(sym.sns.size());
        const Supernode* __restrict sns_ptr = sym.sns.data();
        const int* __restrict upd_st = sym.upd_start.data();
        const SnUpdate* __restrict upds = sym.updates.data();
        int* __restrict map_ptr = map_T.data();

        double* __restrict buf_ptr = panel_buf.data();
        const int* __restrict all_rows = sym.sn_rows.data();

        for (int t = 0; t < num_sn; ++t) {
            const auto& snT = sns_ptr[t];
            const int cT = snT.col_begin;
            const int wT = snT.width;
            const int hT = snT.height;
            const int* rowsT = all_rows + snT.row_offset;
            double* LT = L_data + snT.val_offset;

            const int u_begin = upd_st[t], u_end = upd_st[t + 1];
            if (u_begin < u_end) {
                bool map_ready = false;

                for (int ui = u_begin; ui < u_end; ++ui) {
                    const auto upd = upds[ui];
                    const auto& snS = sns_ptr[upd.src_sn];
                    const int wS = snS.width;
                    const int hS = snS.height;
                    const int p0 = upd.p_begin;
                    const int p1 = upd.p_end;
                    const int mS = hS - p0;
                    const int* rowsS = all_rows + snS.row_offset;
                    const double* LS = L_data + snS.val_offset;

                    const int t0 = rowsS[p0] - cT;
                    if (mS == hT - t0) {
                        update_direct_contiguous(LS, wS, hS, p0, p1, LT, hT, t0);
                        continue;
                    }

                    const uint16_t* rel_ptr;
                    if (upd.offsets >= 0) {
                        rel_ptr = sym.offsets.data() + upd.offsets;
                    } else {
                        if (!map_ready) {
                            for (int p = 0; p < hT; ++p) map_ptr[rowsT[p]] = p;
                            map_ready = true;
                        }
                        for (int idx = 0; idx < mS; ++idx)
                            rel_idx[idx] = static_cast<uint16_t>(map_ptr[rowsS[p0 + idx]]);
                        rel_ptr = rel_idx.data();
                    }

                    if (wS == 1) {
                        for (int u = p0; u < p1; ++u) {
                            const double v0 = LS[u];
                            if (v0 == 0.0) continue;
                            const int a = u - p0;
                            const int len = mS - a;
                            const double* __restrict c0 = LS + u;
                            double* __restrict dst = LT + static_cast<size_t>(rowsS[u] - cT) * hT;
                            const uint16_t* __restrict rel_u = rel_ptr + a;
                            for (int idx = 0; idx < len; ++idx) {
                                dst[rel_u[idx]] -= v0 * c0[idx];
                            }
                        }
                    } else {
                        int u = p0;
                        for (; u + 3 < p1; u += 4) {
                            const int a = u - p0;
                            const int len = mS - a;
                            double* __restrict acc0 = buf_ptr;
                            double* __restrict acc1 = buf_ptr + mS;
                            double* __restrict acc2 = buf_ptr + 2 * mS;
                            double* __restrict acc3 = buf_ptr + 3 * mS;
                            std::memset(acc0, 0, static_cast<size_t>(len) * sizeof(double));
                            std::memset(acc1, 0, static_cast<size_t>(len) * sizeof(double));
                            std::memset(acc2, 0, static_cast<size_t>(len) * sizeof(double));
                            std::memset(acc3, 0, static_cast<size_t>(len) * sizeof(double));

                            int q = 0;
                            for (; q + 3 < wS; q += 4) {
                                const double* __restrict c0 = LS + static_cast<size_t>(q + 0) * hS + u;
                                const double* __restrict c1 = LS + static_cast<size_t>(q + 1) * hS + u;
                                const double* __restrict c2 = LS + static_cast<size_t>(q + 2) * hS + u;
                                const double* __restrict c3 = LS + static_cast<size_t>(q + 3) * hS + u;
                                fma_add_4x4_panel(
                                    acc0, acc1, acc2, acc3, c0, c1, c2, c3,
                                    c0[0], c1[0], c2[0], c3[0],
                                    c0[1], c1[1], c2[1], c3[1],
                                    c0[2], c1[2], c2[2], c3[2],
                                    c0[3], c1[3], c2[3], c3[3], len);
                            }
                            for (; q < wS; ++q) {
                                const double* __restrict cq = LS + static_cast<size_t>(q) * hS + u;
                                const double v0 = cq[0], v1 = cq[1], v2 = cq[2], v3 = cq[3];
                                for (int idx = 0; idx < len; ++idx) {
                                    const double x = cq[idx];
                                    acc0[idx] += v0 * x;
                                    acc1[idx] += v1 * x;
                                    acc2[idx] += v2 * x;
                                    acc3[idx] += v3 * x;
                                }
                            }

                            double* d0 = LT + static_cast<size_t>(rowsS[u + 0] - cT) * hT;
                            double* d1 = LT + static_cast<size_t>(rowsS[u + 1] - cT) * hT;
                            double* d2 = LT + static_cast<size_t>(rowsS[u + 2] - cT) * hT;
                            double* d3 = LT + static_cast<size_t>(rowsS[u + 3] - cT) * hT;
                            const uint16_t* __restrict rel_u = rel_ptr + a;
                            d0[rel_u[0]] -= acc0[0];
                            d0[rel_u[1]] -= acc0[1]; d1[rel_u[1]] -= acc1[1];
                            d0[rel_u[2]] -= acc0[2]; d1[rel_u[2]] -= acc1[2]; d2[rel_u[2]] -= acc2[2];
                            for (int idx = 3; idx < len; ++idx) {
                                const int r_off = rel_u[idx];
                                d0[r_off] -= acc0[idx];
                                d1[r_off] -= acc1[idx];
                                d2[r_off] -= acc2[idx];
                                d3[r_off] -= acc3[idx];
                            }
                        }

                        for (; u < p1; ++u) {
                            const int a = u - p0;
                            const int len = mS - a;
                            if (wS == 3) {
                                const double* x = LS + u;
                                const double* y = x + hS;
                                const double* z = y + hS;
                                double* dst = LT + static_cast<size_t>(rowsS[u] - cT) * hT;
                                const uint16_t* rel = rel_ptr + a;
                                for (int i = 0; i < len; ++i)
                                    dst[rel[i]] -= dot3(x[0], y[0], z[0], x[i], y[i], z[i], i, len);
                                continue;
                            }
                            double* __restrict acc = buf_ptr;
                            std::memset(acc, 0, static_cast<size_t>(len) * sizeof(double));
                            int q = 0;
                            for (; q + 3 < wS; q += 4) {
                                const double* __restrict c0 = LS + static_cast<size_t>(q + 0) * hS + u;
                                const double* __restrict c1 = LS + static_cast<size_t>(q + 1) * hS + u;
                                const double* __restrict c2 = LS + static_cast<size_t>(q + 2) * hS + u;
                                const double* __restrict c3 = LS + static_cast<size_t>(q + 3) * hS + u;
                                fma_sub_4col(acc, c0, c1, c2, c3, -c0[0], -c1[0], -c2[0], -c3[0], 0, len);
                            }
                            for (; q < wS; ++q) {
                                const double* __restrict cq = LS + static_cast<size_t>(q) * hS + u;
                                const double vq = cq[0];
                                if (vq != 0.0) {
                                    fma_sub_1col(acc, cq, -vq, 0, len);
                                }
                            }
                            double* __restrict dst = LT + static_cast<size_t>(rowsS[u] - cT) * hT;
                            const uint16_t* __restrict rel_u = rel_ptr + a;
                            for (int idx = 0; idx < len; ++idx) {
                                dst[rel_u[idx]] -= acc[idx];
                            }
                        }
                    }
                }
            }

            // Dense column-major Cholesky panel factorization within supernode T
            for (int q = 0; q < wT; ++q) {
                double* __restrict col_q = LT + static_cast<size_t>(q) * hT;
                const int len = hT - q;
                double* __restrict dst = col_q + q;
                int prev = 0;
                for (; prev + 3 < q; prev += 4) {
                    const double* __restrict p0 = LT + static_cast<size_t>(prev + 0) * hT + q;
                    const double* __restrict p1 = LT + static_cast<size_t>(prev + 1) * hT + q;
                    const double* __restrict p2 = LT + static_cast<size_t>(prev + 2) * hT + q;
                    const double* __restrict p3 = LT + static_cast<size_t>(prev + 3) * hT + q;
                    fma_sub_4col(dst, p0, p1, p2, p3, p0[0], p1[0], p2[0], p3[0], 0, len);
                }
                for (; prev < q; ++prev) {
                    const double* __restrict pp = LT + static_cast<size_t>(prev) * hT + q;
                    const double vp = pp[0];
                    if (vp != 0.0) {
                        fma_sub_1col(dst, pp, vp, 0, len);
                    }
                }

                const double diag = dst[0];
                if (diag <= 1e-18 || !std::isfinite(diag)) {
                    return !regularize && factor(ptr, val, W, D, true);
                }
                const double l_qq = std::sqrt(diag);
                dst[0] = l_qq;
                const double inv = 1.0 / l_qq;
                int idx = 1;
#if defined(__AVX512F__)
                const __m512d binv = _mm512_set1_pd(inv);
                for (; idx + 7 < len; idx += 8) {
                    _mm512_storeu_pd(dst + idx, _mm512_mul_pd(_mm512_loadu_pd(dst + idx), binv));
                }
#endif
#if defined(__AVX2__)
                const __m256d yinv = _mm256_set1_pd(inv);
                for (; idx + 3 < len; idx += 4) {
                    _mm256_storeu_pd(dst + idx, _mm256_mul_pd(_mm256_loadu_pd(dst + idx), yinv));
                }
#endif
                for (; idx < len; ++idx) {
                    dst[idx] *= inv;
                }
            }
        }
        return true;
    }

    void solve(const std::vector<double>& rhs, std::vector<double>& x) {
        if (active_sym_ == nullptr) return;
        const CachedSymbolic& sym = *active_sym_;
        double* __restrict w_ptr = work.data();
        const int* __restrict ord_ptr = sym.order.data();
        const double* __restrict rhs_ptr = rhs.data();
        for (int k = 0; k < n; ++k) w_ptr[k] = rhs_ptr[ord_ptr[k]];

        const int num_sn = static_cast<int>(sym.sns.size());
        const Supernode* __restrict sns_ptr = sym.sns.data();
        const double* __restrict L_data = L.data();
        const int* __restrict all_rows = sym.sn_rows.data();
        double* __restrict buf = panel_buf.data();

        // Supernodal forward solve: L y = P rhs
        for (int s = 0; s < num_sn; ++s) {
            const auto& sn = sns_ptr[s];
            const int c0 = sn.col_begin;
            const int w = sn.width;
            const int h = sn.height;
            const int r = h - w;
            const double* __restrict LS = L_data + sn.val_offset;

            for (int q = 0; q < w; ++q) {
                const double* __restrict col_q = LS + static_cast<size_t>(q) * h;
                double v = w_ptr[c0 + q] /= col_q[q];
                for (int p = q + 1; p < w; ++p) {
                    w_ptr[c0 + p] -= col_q[p] * v;
                }
            }
            if (r > 0) {
                const int* __restrict off_rows = all_rows + sn.row_offset + w;
                if (w == 1) {
                    const double v0 = w_ptr[c0];
                    const double* __restrict c_off = LS + w;
                    for (int p = 0; p < r; ++p) w_ptr[off_rows[p]] -= c_off[p] * v0;
                } else if (w == 3) {
                    const double* a = LS + w;
                    const double* b = a + h;
                    const double* c = b + h;
                    for (int p = 0; p < r; ++p) {
                        w_ptr[off_rows[p]] -= dot3(w_ptr[c0], w_ptr[c0 + 1], w_ptr[c0 + 2],
                                                   a[p], b[p], c[p], p, r);
                    }
                } else {
                    const double v_first = w_ptr[c0];
                    const double* __restrict c_first = LS + w;
                    for (int p = 0; p < r; ++p) buf[p] = c_first[p] * v_first;
                    int q = 1;
                    for (; q + 3 < w; q += 4) {
                        const double* __restrict p0 = LS + static_cast<size_t>(q + 0) * h + w;
                        const double* __restrict p1 = LS + static_cast<size_t>(q + 1) * h + w;
                        const double* __restrict p2 = LS + static_cast<size_t>(q + 2) * h + w;
                        const double* __restrict p3 = LS + static_cast<size_t>(q + 3) * h + w;
                        fma_sub_4col(buf, p0, p1, p2, p3,
                                     -w_ptr[c0 + q + 0], -w_ptr[c0 + q + 1],
                                     -w_ptr[c0 + q + 2], -w_ptr[c0 + q + 3], 0, r);
                    }
                    for (; q < w; ++q) {
                        const double* __restrict pq = LS + static_cast<size_t>(q) * h + w;
                        fma_sub_1col(buf, pq, -w_ptr[c0 + q], 0, r);
                    }
                    for (int p = 0; p < r; ++p) w_ptr[off_rows[p]] -= buf[p];
                }
            }
        }

        // Supernodal backward solve: L^T z = y
        if (static_cast<int>(x.size()) != n) x.resize(n);
        double* __restrict x_ptr = x.data();
        for (int s = num_sn - 1; s >= 0; --s) {
            const auto& sn = sns_ptr[s];
            const int c0 = sn.col_begin;
            const int w = sn.width;
            const int h = sn.height;
            const int r = h - w;
            const double* __restrict LS = L_data + sn.val_offset;

            if (r > 0) {
                const int* __restrict off_rows = all_rows + sn.row_offset + w;
                for (int p = 0; p < r; ++p) buf[p] = w_ptr[off_rows[p]];
                int q = 0;
                for (; q + 3 < w; q += 4) {
                    const double* __restrict p0 = LS + static_cast<size_t>(q + 0) * h + w;
                    const double* __restrict p1 = LS + static_cast<size_t>(q + 1) * h + w;
                    const double* __restrict p2 = LS + static_cast<size_t>(q + 2) * h + w;
                    const double* __restrict p3 = LS + static_cast<size_t>(q + 3) * h + w;
                    double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
                    int p = 0;
#if defined(__AVX512F__)
                    __m512d acc0 = _mm512_setzero_pd(), acc1 = _mm512_setzero_pd();
                    __m512d acc2 = _mm512_setzero_pd(), acc3 = _mm512_setzero_pd();
                    for (; p + 7 < r; p += 8) {
                        const __m512d b = _mm512_loadu_pd(buf + p);
                        acc0 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + p), b, acc0);
                        acc1 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + p), b, acc1);
                        acc2 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + p), b, acc2);
                        acc3 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + p), b, acc3);
                    }
                    d0 += _mm512_reduce_add_pd(acc0);
                    d1 += _mm512_reduce_add_pd(acc1);
                    d2 += _mm512_reduce_add_pd(acc2);
                    d3 += _mm512_reduce_add_pd(acc3);
#elif defined(__AVX2__)
                    __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
                    __m256d acc2 = _mm256_setzero_pd(), acc3 = _mm256_setzero_pd();
                    for (; p + 3 < r; p += 4) {
                        const __m256d b = _mm256_loadu_pd(buf + p);
                        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + p), b, acc0);
                        acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + p), b, acc1);
                        acc2 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + p), b, acc2);
                        acc3 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + p), b, acc3);
                    }
                    auto hsum256 = [](__m256d v) -> double {
                        __m128d lo = _mm256_castpd256_pd128(v);
                        __m128d hi = _mm256_extractf128_pd(v, 1);
                        __m128d s = _mm_add_pd(lo, hi);
                        return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
                    };
                    d0 += hsum256(acc0);
                    d1 += hsum256(acc1);
                    d2 += hsum256(acc2);
                    d3 += hsum256(acc3);
#endif
                    for (; p < r; ++p) {
                        const double b = buf[p];
                        d0 += p0[p] * b;
                        d1 += p1[p] * b;
                        d2 += p2[p] * b;
                        d3 += p3[p] * b;
                    }
                    w_ptr[c0 + q + 0] -= d0;
                    w_ptr[c0 + q + 1] -= d1;
                    w_ptr[c0 + q + 2] -= d2;
                    w_ptr[c0 + q + 3] -= d3;
                }
                for (; q < w; ++q) {
                    const double* __restrict pq = LS + static_cast<size_t>(q) * h + w;
                    double dot = 0.0;
                    for (int p = 0; p < r; ++p) dot += pq[p] * buf[p];
                    w_ptr[c0 + q] -= dot;
                }
            }
            for (int q = w - 1; q >= 0; --q) {
                const double* __restrict col_q = LS + static_cast<size_t>(q) * h;
                double v = w_ptr[c0 + q];
                for (int p = q + 1; p < w; ++p) v -= col_q[p] * w_ptr[c0 + p];
                v /= col_q[q];
                w_ptr[c0 + q] = v;
                x_ptr[ord_ptr[c0 + q]] = v;
            }
        }
    }
};

}  // namespace ff::detail
