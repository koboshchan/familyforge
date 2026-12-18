#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ff::detail {

// Supernodal sparse Cholesky for the IPM normal equations D + A^T W A.
// Features initial twin supervariable compression (~9x faster symbolic AMD/MD
// on multi-DOF-per-body systems) and 4x4 register-blocked supernodal numeric
// factorization with O(1) direct child-to-parent contiguous panel updates.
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
    };

    struct CachedSymbolic {
        int n = 0;
        size_t products = 0;
        size_t total_L_vals = 0;
        int max_h = 0;
        std::vector<int> order;
        std::vector<Supernode> sns;
        std::vector<int> sn_rows;
        std::vector<int> col_to_sn;
        std::vector<size_t> diag_off;
        std::vector<int> upd_start;
        std::vector<SnUpdate> updates;
        std::vector<int> index;
    };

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
        CachedSymbolic cache;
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
    std::vector<int> order;       // factor column -> original variable
    std::vector<Supernode> sns;   // amalgamated supernodes
    std::vector<int> sn_rows;     // one sorted row list [height] per supernode
    std::vector<int> col_to_sn;   // factor column -> supernode id
    std::vector<size_t> diag_off; // factor column -> diagonal offset in L
    std::vector<size_t> slots;    // A^T W A nonzero products -> offsets in L

    std::vector<int> upd_start;
    std::vector<SnUpdate> updates;

    std::vector<double> L;
    std::vector<double> work;
    std::vector<double> panel_buf;
    std::vector<int> map_T;
    std::vector<int> rel_idx;

    bool eliminate(SymbolicScratch& sc) {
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
            // Partition [idx, j) into exact twin classes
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
            // Any non-matching hash collisions in [idx+1, j) get handled by advancing idx
            while (idx < j && sc.sv_of[sc.hash_order[idx]] >= 0) ++idx;
        }

        // Build compressed supervariable quotient graph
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
        order.clear();
        order.reserve(n);
        sns.clear();
        sn_rows.clear();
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

            const int c0 = static_cast<int>(order.size());
            int w = 0;
            for (int sv : sc.group) {
                bucket_erase(sv);
                sc.removed[sv] = 1;
                ++sv_eliminated;
                for (int m = sc.sv_first_member[sv]; m >= 0; m = sc.sv_next_member[m]) {
                    order.push_back(m);
                    ++w;
                }
            }

            int r = 0;
            for (int sv : sc.remaining) r += sc.sv_weight[sv];
            const int h = w + r;
            if (h > max_h) max_h = h;

            total_L_vals += static_cast<size_t>(h) * static_cast<size_t>(w);
            if (total_L_vals > 1500000) return false;

            int ro = static_cast<int>(sn_rows.size());
            sns.push_back({c0, w, h, ro, total_L_vals - static_cast<size_t>(h) * static_cast<size_t>(w)});
            sn_rows.resize(ro + h);
            for (int q = 0; q < w; ++q) sn_rows[ro + q] = c0 + q;
            int rp = ro + w;
            for (int sv : sc.remaining) {
                for (int m = sc.sv_first_member[sv]; m >= 0; m = sc.sv_next_member[m]) {
                    sn_rows[rp++] = m;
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

        panel_buf.resize(static_cast<size_t>(max_h) * 4u);
        rel_idx.resize(static_cast<size_t>(max_h));
        L.resize(total_L_vals);
        work.resize(n);
        map_T.resize(n, 0);
        return true;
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
            double* __restrict d0 = LT + static_cast<size_t>(t0 + a + 0) * hT + (t0 + a);
            double* __restrict d1 = LT + static_cast<size_t>(t0 + a + 1) * hT + (t0 + a);
            double* __restrict d2 = LT + static_cast<size_t>(t0 + a + 2) * hT + (t0 + a);
            double* __restrict d3 = LT + static_cast<size_t>(t0 + a + 3) * hT + (t0 + a);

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

                for (int idx = 3; idx < len; ++idx) {
                    const double x0 = c0[idx], x1 = c1[idx], x2 = c2[idx], x3 = c3[idx];
                    d0[idx] -= a00 * x0 + a10 * x1 + a20 * x2 + a30 * x3;
                    d1[idx] -= a01 * x0 + a11 * x1 + a21 * x2 + a31 * x3;
                    d2[idx] -= a02 * x0 + a12 * x1 + a22 * x2 + a32 * x3;
                    d3[idx] -= a03 * x0 + a13 * x1 + a23 * x2 + a33 * x3;
                }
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
                const double v0 = c0[0], v1 = c1[0], v2 = c2[0], v3 = c3[0];
                for (int idx = 0; idx < len; ++idx) {
                    dst[idx] -= v0 * c0[idx] + v1 * c1[idx] + v2 * c2[idx] + v3 * c3[idx];
                }
            }
            for (; q < wS; ++q) {
                const double* __restrict cq = LS + static_cast<size_t>(q) * hS + u;
                const double vq = cq[0];
                if (vq != 0.0) {
                    for (int idx = 0; idx < len; ++idx) dst[idx] -= vq * cq[idx];
                }
            }
        }
    }

    bool try_build_slots_from_cached(
        SymbolicScratch& sc,
        const std::vector<int>& ptr,
        const std::vector<int>& col,
        const std::vector<double>& val,
        size_t products) {
        const auto& c = sc.cache;
        if (c.n != n || c.sns.empty()) return false;
        // Only reuse cached envelope when problem density is comparable (avoid bloated fill).
        if (products * 5 < c.products * 3 || products > c.products * 2 + 64) return false;

        const int num_sn = static_cast<int>(c.sns.size());
        if (static_cast<int>(sc.row_pos.size()) < n) sc.row_pos.assign(n, 0);
        if (static_cast<int>(sc.row_stamp.size()) < n) sc.row_stamp.assign(n, 0);
        if (sc.stamp > 1000000000) {
            std::fill(sc.mark.begin(), sc.mark.end(), 0);
            std::fill(sc.row_stamp.begin(), sc.row_stamp.end(), 0);
            sc.stamp = 1;
        }

        sc.q_head.assign(num_sn, -1);
        sc.q_next.clear(); sc.q_next.reserve(products);
        sc.q_r.clear();    sc.q_r.reserve(products);
        sc.q_q.clear();    sc.q_q.reserve(products);
        sc.q_slot.clear(); sc.q_slot.reserve(products);

        const int* idx_ptr = c.index.data();
        const int* c2sn = c.col_to_sn.data();
        int slot_cnt = 0;
        for (size_t i = 1; i < ptr.size(); ++i) {
            for (int a = ptr[i - 1]; a < ptr[i]; ++a) {
                if (val[a] == 0.0) continue;
                int ca = col[a];
                if (ca < 0 || ca >= n) return false;
                int ia = idx_ptr[ca];
                for (int b = ptr[i - 1]; b <= a; ++b) {
                    if (val[b] == 0.0) continue;
                    int ib = idx_ptr[col[b]];
                    int j = std::min(ia, ib);
                    int r = std::max(ia, ib);
                    int s = c2sn[j];
                    int q = j - c.sns[s].col_begin;
                    int qid = static_cast<int>(sc.q_next.size());
                    sc.q_next.push_back(sc.q_head[s]);
                    sc.q_r.push_back(r);
                    sc.q_q.push_back(q);
                    sc.q_slot.push_back(slot_cnt++);
                    sc.q_head[s] = qid;
                }
            }
        }

        slots.resize(slot_cnt);
        for (int s = 0; s < num_sn; ++s) {
            int qid = sc.q_head[s];
            if (qid < 0) continue;
            const auto& sn = c.sns[s];
            const int* rows_s = c.sn_rows.data() + sn.row_offset;
            const int st = ++sc.stamp;
            for (int p = 0; p < sn.height; ++p) {
                sc.row_pos[rows_s[p]] = p;
                sc.row_stamp[rows_s[p]] = st;
            }
            while (qid >= 0) {
                int r = sc.q_r[qid];
                if (sc.row_stamp[r] != st) return false;  // New edge outside cached envelope!
                int p = sc.row_pos[r];
                slots[sc.q_slot[qid]] = sn.val_offset + static_cast<size_t>(sc.q_q[qid]) * sn.height + p;
                qid = sc.q_next[qid];
            }
        }

        order = c.order;
        sns = c.sns;
        sn_rows = c.sn_rows;
        col_to_sn = c.col_to_sn;
        diag_off = c.diag_off;
        upd_start = c.upd_start;
        updates = c.updates;
        panel_buf.resize(static_cast<size_t>(c.max_h) * 4u);
        rel_idx.resize(static_cast<size_t>(c.max_h));
        L.resize(c.total_L_vals);
        work.resize(n);
        map_T.resize(n, 0);
        return true;
    }

public:
    NormalCholesky(int nv, const std::vector<int>& ptr, const std::vector<int>& col,
                   const std::vector<double>& val) : n(nv) {
        if (n <= 0 || n > 10000) return;

        size_t products = 0;
        for (size_t i = 1; i < ptr.size(); ++i) {
            size_t width = static_cast<size_t>(ptr[i] - ptr[i - 1]);
            products += width * (width + 1) / 2;
            if (products > 2000000) return;
        }

        auto& sc = sym_scratch();
        if (try_build_slots_from_cached(sc, ptr, col, val, products)) {
            return;
        }

        sc.ensure_n(n);
        for (size_t i = 1; i < ptr.size(); ++i) {
            for (int a = ptr[i - 1]; a < ptr[i]; ++a) {
                if (val[a] == 0.0) continue;
                for (int b = ptr[i - 1]; b < a; ++b) {
                    if (val[b] == 0.0 || col[a] == col[b]) continue;
                    sc.graph[col[a]].push_back(col[b]);
                    sc.graph[col[b]].push_back(col[a]);
                }
            }
        }
        if (!eliminate(sc)) {
            L.clear();
            return;
        }

        const int num_sn = static_cast<int>(sns.size());
        std::vector<int>& index = sc.sv_of;  // length n
        for (int k = 0; k < n; ++k) index[order[k]] = k;

        col_to_sn.resize(n);
        diag_off.resize(n);
        for (int s = 0; s < num_sn; ++s) {
            const auto& sn = sns[s];
            for (int q = 0; q < sn.width; ++q) {
                col_to_sn[sn.col_begin + q] = s;
                diag_off[sn.col_begin + q] = sn.val_offset + static_cast<size_t>(q) * sn.height + q;
            }
            int* r_ptr = sn_rows.data() + sn.row_offset + sn.width;
            int r_cnt = sn.height - sn.width;
            for (int p = 0; p < r_cnt; ++p) r_ptr[p] = index[r_ptr[p]];
            std::sort(r_ptr, r_ptr + r_cnt);
        }

        upd_start.assign(num_sn + 1, 0);
        for (int s = 0; s < num_sn; ++s) {
            const auto& sn = sns[s];
            const int* rows_s = sn_rows.data() + sn.row_offset;
            int p = sn.width;
            while (p < sn.height) {
                int t = col_to_sn[rows_s[p]];
                int lim = sns[t].col_begin + sns[t].width;
                ++upd_start[t + 1];
                while (p < sn.height && rows_s[p] < lim) ++p;
            }
        }
        for (int s = 0; s < num_sn; ++s) upd_start[s + 1] += upd_start[s];
        std::vector<int>& cur_upd = sc.head_deg;  // length n+1 >= num_sn+1
        std::copy(upd_start.begin(), upd_start.end(), cur_upd.begin());
        updates.resize(upd_start.back());
        for (int s = 0; s < num_sn; ++s) {
            const auto& sn = sns[s];
            const int* rows_s = sn_rows.data() + sn.row_offset;
            int p = sn.width;
            while (p < sn.height) {
                int t = col_to_sn[rows_s[p]];
                int lim = sns[t].col_begin + sns[t].width;
                int p0 = p;
                while (p < sn.height && rows_s[p] < lim) ++p;
                updates[cur_upd[t]++] = {s, p0, p};
            }
        }

        sc.q_head.assign(num_sn, -1);
        sc.q_next.clear(); sc.q_next.reserve(products);
        sc.q_r.clear();    sc.q_r.reserve(products);
        sc.q_q.clear();    sc.q_q.reserve(products);
        sc.q_slot.clear(); sc.q_slot.reserve(products);

        int slot_cnt = 0;
        for (size_t i = 1; i < ptr.size(); ++i) {
            for (int a = ptr[i - 1]; a < ptr[i]; ++a) {
                if (val[a] == 0.0) continue;
                int ia = index[col[a]];
                for (int b = ptr[i - 1]; b <= a; ++b) {
                    if (val[b] == 0.0) continue;
                    int ib = index[col[b]];
                    int j = std::min(ia, ib);
                    int r = std::max(ia, ib);
                    int s = col_to_sn[j];
                    int q = j - sns[s].col_begin;
                    int qid = static_cast<int>(sc.q_next.size());
                    sc.q_next.push_back(sc.q_head[s]);
                    sc.q_r.push_back(r);
                    sc.q_q.push_back(q);
                    sc.q_slot.push_back(slot_cnt++);
                    sc.q_head[s] = qid;
                }
            }
        }
        slots.resize(slot_cnt);
        for (int s = 0; s < num_sn; ++s) {
            int qid = sc.q_head[s];
            if (qid < 0) continue;
            const auto& sn = sns[s];
            const int* rows_s = sn_rows.data() + sn.row_offset;
            for (int p = 0; p < sn.height; ++p) sc.row_pos[rows_s[p]] = p;
            while (qid >= 0) {
                int p = sc.row_pos[sc.q_r[qid]];
                slots[sc.q_slot[qid]] = sn.val_offset + static_cast<size_t>(sc.q_q[qid]) * sn.height + p;
                qid = sc.q_next[qid];
            }
        }

        // Save verified supernodal envelope in thread-local cache for subsequent LPs
        sc.cache.n = n;
        sc.cache.products = products;
        sc.cache.total_L_vals = L.size();
        sc.cache.max_h = static_cast<int>(rel_idx.size());
        sc.cache.order = order;
        sc.cache.sns = sns;
        sc.cache.sn_rows = sn_rows;
        sc.cache.col_to_sn = col_to_sn;
        sc.cache.diag_off = diag_off;
        sc.cache.upd_start = upd_start;
        sc.cache.updates = updates;
        sc.cache.index.assign(index.begin(), index.begin() + n);
    }

    bool factor(const std::vector<int>& ptr, const std::vector<double>& val,
                const std::vector<double>& W, const std::vector<double>& D,
                bool regularize = false) {
        if (L.empty()) return false;
        std::memset(L.data(), 0, L.size() * sizeof(double));

        const double* D_ptr = D.data();
        const int* ord_ptr = order.data();
        double* L_data = L.data();
        for (int j = 0; j < n; ++j) {
            L_data[diag_off[j]] = D_ptr[ord_ptr[j]];
        }

        const int* ptr_data = ptr.data();
        const double* val_data = val.data();
        const double* W_data = W.data();
        const size_t* slot_data = slots.data();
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
            for (int k = 0; k < n; ++k) L_data[diag_off[k]] *= 1.0 + 1e-12;
        }

        const int num_sn = static_cast<int>(sns.size());
        int* map_ptr = map_T.data();
        int* rel_ptr = rel_idx.data();
        double* buf_ptr = panel_buf.data();
        const int* all_rows = sn_rows.data();

        for (int t = 0; t < num_sn; ++t) {
            const auto& snT = sns[t];
            const int cT = snT.col_begin;
            const int wT = snT.width;
            const int hT = snT.height;
            const int* rowsT = all_rows + snT.row_offset;
            double* LT = L_data + snT.val_offset;

            const int u_begin = upd_start[t], u_end = upd_start[t + 1];
            if (u_begin < u_end) {
                bool map_ready = false;

                for (int ui = u_begin; ui < u_end; ++ui) {
                    const auto upd = updates[ui];
                    const auto& snS = sns[upd.src_sn];
                    const int wS = snS.width;
                    const int hS = snS.height;
                    const int p0 = upd.p_begin;
                    const int p1 = upd.p_end;
                    const int mS = hS - p0;
                    const int* rowsS = all_rows + snS.row_offset;
                    const double* LS = L_data + snS.val_offset;

                    // O(1) exact contiguous child-to-parent check: since rowsS[p0..hS) is a
                    // strictly increasing subset of rowsT[t0..hT), equal lengths => identical rows!
                    const int t0 = rowsS[p0] - cT;
                    if (mS == hT - t0) {
                        update_direct_contiguous(LS, wS, hS, p0, p1, LT, hT, t0);
                        continue;
                    }

                    if (!map_ready) {
                        for (int p = 0; p < hT; ++p) map_ptr[rowsT[p]] = p;
                        map_ready = true;
                    }
                    for (int idx = 0; idx < mS; ++idx) {
                        rel_ptr[idx] = map_ptr[rowsS[p0 + idx]];
                    }

                    if (wS == 1) {
                        for (int u = p0; u < p1; ++u) {
                            const double v0 = LS[u];
                            if (v0 == 0.0) continue;
                            const int a = u - p0;
                            const int len = mS - a;
                            const double* c0 = LS + u;
                            double* dst = LT + static_cast<size_t>(rowsS[u] - cT) * hT;
                            const int* rel_u = rel_ptr + a;
                            for (int idx = 0; idx < len; ++idx) {
                                dst[rel_u[idx]] -= v0 * c0[idx];
                            }
                        }
                    } else {
                        int u = p0;
                        // 4x4 register-blocked indirect supernode update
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
                                const double a00 = c0[0], a10 = c1[0], a20 = c2[0], a30 = c3[0];
                                const double a01 = c0[1], a11 = c1[1], a21 = c2[1], a31 = c3[1];
                                const double a02 = c0[2], a12 = c1[2], a22 = c2[2], a32 = c3[2];
                                const double a03 = c0[3], a13 = c1[3], a23 = c2[3], a33 = c3[3];
                                for (int idx = 0; idx < len; ++idx) {
                                    const double x0 = c0[idx], x1 = c1[idx], x2 = c2[idx], x3 = c3[idx];
                                    acc0[idx] += a00 * x0 + a10 * x1 + a20 * x2 + a30 * x3;
                                    acc1[idx] += a01 * x0 + a11 * x1 + a21 * x2 + a31 * x3;
                                    acc2[idx] += a02 * x0 + a12 * x1 + a22 * x2 + a32 * x3;
                                    acc3[idx] += a03 * x0 + a13 * x1 + a23 * x2 + a33 * x3;
                                }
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
                            const int* rel_u = rel_ptr + a;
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
                            double* __restrict acc = buf_ptr;
                            int q = 0;
                            if (wS >= 4) {
                                const double* __restrict c0 = LS + 0 * hS + u;
                                const double* __restrict c1 = LS + 1 * hS + u;
                                const double* __restrict c2 = LS + 2 * hS + u;
                                const double* __restrict c3 = LS + 3 * hS + u;
                                const double v0 = c0[0], v1 = c1[0], v2 = c2[0], v3 = c3[0];
                                for (int idx = 0; idx < len; ++idx) {
                                    acc[idx] = v0 * c0[idx] + v1 * c1[idx] + v2 * c2[idx] + v3 * c3[idx];
                                }
                                q = 4;
                            } else {
                                const double* __restrict c0 = LS + u;
                                const double v0 = c0[0];
                                for (int idx = 0; idx < len; ++idx) acc[idx] = v0 * c0[idx];
                                q = 1;
                            }
                            for (; q + 3 < wS; q += 4) {
                                const double* __restrict c0 = LS + static_cast<size_t>(q + 0) * hS + u;
                                const double* __restrict c1 = LS + static_cast<size_t>(q + 1) * hS + u;
                                const double* __restrict c2 = LS + static_cast<size_t>(q + 2) * hS + u;
                                const double* __restrict c3 = LS + static_cast<size_t>(q + 3) * hS + u;
                                const double v0 = c0[0], v1 = c1[0], v2 = c2[0], v3 = c3[0];
                                for (int idx = 0; idx < len; ++idx) {
                                    acc[idx] += v0 * c0[idx] + v1 * c1[idx] + v2 * c2[idx] + v3 * c3[idx];
                                }
                            }
                            for (; q < wS; ++q) {
                                const double* __restrict cq = LS + static_cast<size_t>(q) * hS + u;
                                const double vq = cq[0];
                                if (vq != 0.0) {
                                    for (int idx = 0; idx < len; ++idx) acc[idx] += vq * cq[idx];
                                }
                            }
                            double* dst = LT + static_cast<size_t>(rowsS[u] - cT) * hT;
                            const int* rel_u = rel_ptr + a;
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
                    const double v0 = p0[0], v1 = p1[0], v2 = p2[0], v3 = p3[0];
                    for (int idx = 0; idx < len; ++idx) {
                        dst[idx] -= v0 * p0[idx] + v1 * p1[idx] + v2 * p2[idx] + v3 * p3[idx];
                    }
                }
                for (; prev < q; ++prev) {
                    const double* __restrict pp = LT + static_cast<size_t>(prev) * hT + q;
                    const double vp = pp[0];
                    if (vp != 0.0) {
                        for (int idx = 0; idx < len; ++idx) dst[idx] -= vp * pp[idx];
                    }
                }

                const double diag = dst[0];
                if (diag <= 1e-18 || !std::isfinite(diag)) {
                    return !regularize && factor(ptr, val, W, D, true);
                }
                const double l_qq = std::sqrt(diag);
                dst[0] = l_qq;
                const double inv = 1.0 / l_qq;
                for (int idx = 1; idx < len; ++idx) {
                    dst[idx] *= inv;
                }
            }
        }
        return true;
    }

    void solve(const std::vector<double>& rhs, std::vector<double>& x) {
        double* __restrict w_ptr = work.data();
        const int* __restrict ord_ptr = order.data();
        const double* __restrict rhs_ptr = rhs.data();
        for (int k = 0; k < n; ++k) w_ptr[k] = rhs_ptr[ord_ptr[k]];

        const int num_sn = static_cast<int>(sns.size());
        const double* L_data = L.data();
        const int* all_rows = sn_rows.data();
        double* __restrict buf = panel_buf.data();

        // Supernodal forward solve: L y = P rhs
        for (int s = 0; s < num_sn; ++s) {
            const auto& sn = sns[s];
            const int c0 = sn.col_begin;
            const int w = sn.width;
            const int h = sn.height;
            const int r = h - w;
            const double* LS = L_data + sn.val_offset;

            for (int q = 0; q < w; ++q) {
                const double* col_q = LS + static_cast<size_t>(q) * h;
                double v = w_ptr[c0 + q] /= col_q[q];
                for (int p = q + 1; p < w; ++p) {
                    w_ptr[c0 + p] -= col_q[p] * v;
                }
            }
            if (r > 0) {
                const int* off_rows = all_rows + sn.row_offset + w;
                if (w == 1) {
                    const double v0 = w_ptr[c0];
                    const double* __restrict c_off = LS + w;
                    for (int p = 0; p < r; ++p) w_ptr[off_rows[p]] -= c_off[p] * v0;
                } else {
                    const double v_first = w_ptr[c0];
                    const double* __restrict c_first = LS + w;
                    for (int p = 0; p < r; ++p) buf[p] = c_first[p] * v_first;
                    int q = 1;
                    for (; q + 3 < w; q += 4) {
                        const double v0 = w_ptr[c0 + q + 0], v1 = w_ptr[c0 + q + 1];
                        const double v2 = w_ptr[c0 + q + 2], v3 = w_ptr[c0 + q + 3];
                        const double* __restrict p0 = LS + static_cast<size_t>(q + 0) * h + w;
                        const double* __restrict p1 = LS + static_cast<size_t>(q + 1) * h + w;
                        const double* __restrict p2 = LS + static_cast<size_t>(q + 2) * h + w;
                        const double* __restrict p3 = LS + static_cast<size_t>(q + 3) * h + w;
                        for (int p = 0; p < r; ++p) {
                            buf[p] += v0 * p0[p] + v1 * p1[p] + v2 * p2[p] + v3 * p3[p];
                        }
                    }
                    for (; q < w; ++q) {
                        const double vq = w_ptr[c0 + q];
                        const double* __restrict pq = LS + static_cast<size_t>(q) * h + w;
                        for (int p = 0; p < r; ++p) buf[p] += vq * pq[p];
                    }
                    for (int p = 0; p < r; ++p) w_ptr[off_rows[p]] -= buf[p];
                }
            }
        }

        // Supernodal backward solve: L^T z = y
        x.resize(n);
        double* __restrict x_ptr = x.data();
        for (int s = num_sn - 1; s >= 0; --s) {
            const auto& sn = sns[s];
            const int c0 = sn.col_begin;
            const int w = sn.width;
            const int h = sn.height;
            const int r = h - w;
            const double* LS = L_data + sn.val_offset;

            if (r > 0) {
                const int* off_rows = all_rows + sn.row_offset + w;
                for (int p = 0; p < r; ++p) buf[p] = w_ptr[off_rows[p]];
                int q = 0;
                for (; q + 3 < w; q += 4) {
                    const double* __restrict p0 = LS + static_cast<size_t>(q + 0) * h + w;
                    const double* __restrict p1 = LS + static_cast<size_t>(q + 1) * h + w;
                    const double* __restrict p2 = LS + static_cast<size_t>(q + 2) * h + w;
                    const double* __restrict p3 = LS + static_cast<size_t>(q + 3) * h + w;
                    double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
                    for (int p = 0; p < r; ++p) {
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
                const double* col_q = LS + static_cast<size_t>(q) * h;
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
