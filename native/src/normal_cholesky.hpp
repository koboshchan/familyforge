#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace ff::detail {

// Sparse Cholesky for the IPM normal equations D + A^T W A. A is fixed
// throughout an LP. Only the two positive diagonal weights change.
class NormalCholesky {
    int n;
    std::vector<int> order;  // factor column -> original variable
    std::vector<int> start{0}, row;  // lower CSC, diagonal first
    std::vector<double> L, work;

    // For each column k, list the earlier columns j with L(k,j) in
    // the pattern. Each update is the suffix of column j from row k on.
    struct Update { int begin, end; };
    std::vector<int> update_start;
    std::vector<Update> updates;
    std::vector<int> slots;  // A row outer-product entries -> CSC offsets

    // Minimum degree elimination. Each eliminated vertex contributes
    // one factor column and makes its surviving neighbors a clique.
    bool eliminate(std::vector<std::vector<int>>& graph) {
        std::vector<std::vector<int>> buckets(n);
        std::vector<int> position(n), mark(n, -1);
        int minimum = n;
        auto insert = [&](int v) {
            int degree = static_cast<int>(graph[v].size());
            minimum = std::min(minimum, degree);
            position[v] = static_cast<int>(buckets[degree].size());
            buckets[degree].push_back(v);
        };
        for (int v = 0; v < n; ++v) {
            auto& adj = graph[v];
            std::sort(adj.begin(), adj.end());
            adj.erase(std::unique(adj.begin(), adj.end()), adj.end());
            insert(v);
        }

        // Neighbors with identical closed neighborhoods can be
        // eliminated together, updating the remaining clique just once.
        std::vector<int> group, remaining;
        std::vector<int> local(n, -1), removed(n, 0);
        int stamp = 0;
        while (static_cast<int>(order.size()) < n) {
            while (buckets[minimum].empty()) ++minimum;
            int pivot = buckets[minimum].back();
            group.assign(1, pivot);
            remaining.clear();
            local[pivot] = pivot;
            for (int v : graph[pivot]) local[v] = pivot;
            for (int v : graph[pivot]) {
                const auto& adj = graph[v];
                if (adj.size() == graph[pivot].size() &&
                    std::all_of(adj.begin(), adj.end(), [&](int u) { return local[u] == pivot; })) {
                    group.push_back(v);
                } else {
                    remaining.push_back(v);
                }
            }

            auto erase = [&](int v) {
                auto& bucket = buckets[graph[v].size()];
                bucket[position[v]] = bucket.back();
                position[bucket.back()] = position[v];
                bucket.pop_back();
            };
            for (auto it = group.begin(); it != group.end(); ++it) {
                int v = *it;
                erase(v);
                removed[v] = 1;
                order.push_back(v);
                row.insert(row.end(), it, group.end());
                row.insert(row.end(), remaining.begin(), remaining.end());
                if (row.size() > 1000000) return false;
                start.push_back(static_cast<int>(row.size()));
            }

            for (int v : remaining) {
                erase(v);
                auto& adj = graph[v];
                ++stamp;
                mark[v] = stamp;
                int count = 0;
                for (int u : adj) {
                    if (!removed[u]) adj[count++] = u;
                    mark[u] = stamp;
                }
                adj.resize(count);
                for (int u : remaining) {
                    if (mark[u] != stamp) adj.push_back(u);
                }
                insert(v);
            }
        }
        return true;
    }

public:
    NormalCholesky(int nv, const std::vector<int>& ptr, const std::vector<int>& col,
                   const std::vector<double>& val) : n(nv) {
        // Bound symbolic work for atypical LPs. Fall back to matrix-free
        // PCG for wide rows, excessive fill or failed numeric pivots.
        if (n > 10000) return;
        std::vector<std::vector<int>> graph(n);
        size_t products = 0;
        for (size_t i = 1; i < ptr.size(); ++i) {
            size_t width = ptr[i] - ptr[i - 1];
            products += width * (width + 1) / 2;
            if (products > 2000000) return;
            for (int a = ptr[i - 1]; a < ptr[i]; ++a) {
                if (val[a] == 0.0) continue;
                for (int b = ptr[i - 1]; b < a; ++b) {
                    if (val[b] == 0.0 || col[a] == col[b]) continue;
                    graph[col[a]].push_back(col[b]);
                    graph[col[b]].push_back(col[a]);
                }
            }
        }
        if (!eliminate(graph)) return;

        std::vector<int> index(n);
        for (int k = 0; k < n; ++k) index[order[k]] = k;
        update_start.assign(n + 1, 0);
        for (int k = 0; k < n; ++k) {
            row[start[k]] = k;
            for (int p = start[k] + 1; p < start[k + 1]; ++p) {
                row[p] = index[row[p]];
                ++update_start[row[p] + 1];
            }
            std::sort(row.begin() + start[k] + 1, row.begin() + start[k + 1]);
        }
        for (int k = 0; k < n; ++k) update_start[k + 1] += update_start[k];
        auto next = update_start;
        updates.resize(update_start.back());
        for (int k = 0; k < n; ++k) {
            for (int p = start[k] + 1; p < start[k + 1]; ++p) {
                updates[next[row[p]]++] = {p, start[k + 1]};
            }
        }

        slots.reserve(products);
        for (size_t i = 1; i < ptr.size(); ++i) {
            for (int a = ptr[i - 1]; a < ptr[i]; ++a) {
                if (val[a] == 0.0) continue;
                for (int b = ptr[i - 1]; b <= a; ++b) {
                    if (val[b] == 0.0) continue;
                    int j = std::min(index[col[a]], index[col[b]]);
                    int r = std::max(index[col[a]], index[col[b]]);
                    auto it = std::lower_bound(row.begin() + start[j], row.begin() + start[j + 1], r);
                    slots.push_back(static_cast<int>(it - row.begin()));
                }
            }
        }
        L.resize(row.size());
        work.resize(n);
    }

    bool factor(const std::vector<int>& ptr, const std::vector<double>& val,
                const std::vector<double>& W, const std::vector<double>& D,
                bool regularize = false) {
        if (L.empty()) return false;
        std::fill(L.begin(), L.end(), 0.0);
        for (int j = 0; j < n; ++j) L[start[j]] = D[order[j]];
        size_t pos = 0;
        for (size_t i = 0; i < W.size(); ++i) {
            for (int a = ptr[i]; a < ptr[i + 1]; ++a) {
                if (val[a] == 0.0) continue;
                double wa = W[i] * val[a];
                for (int b = ptr[i]; b <= a; ++b) {
                    if (val[b] != 0.0) L[slots[pos++]] += wa * val[b];
                }
            }
        }

        // Late barrier iterations can lose positive definiteness to
        // cancellation when W/D is extreme. On failure retry once with
        // a relative diagonal shift before switching to matrix-free PCG.
        if (regularize) {
            for (int k = 0; k < n; ++k) L[start[k]] *= 1.0 + 1e-12;
        }

        // Left-looking numeric factorization. Clique fill guarantees
        // every entry touched by a suffix is in this column's pattern.
        for (int k = 0; k < n; ++k) {
            int first = start[k], end = start[k + 1];
            for (int p = first; p < end; ++p) work[row[p]] = L[p];
            for (int u = update_start[k]; u < update_start[k + 1]; ++u) {
                auto [begin, stop] = updates[u];
                double v = L[begin];
                if (v == 0.0) continue;
                for (int p = begin; p < stop; ++p) work[row[p]] -= v * L[p];
            }
            if (work[k] <= 1e-18 || !std::isfinite(work[k])) {
                return !regularize && factor(ptr, val, W, D, true);
            }
            L[first] = std::sqrt(work[k]);
            double inv = 1.0 / L[first];
            for (int p = first + 1; p < end; ++p) L[p] = work[row[p]] * inv;
        }
        return true;
    }

    void solve(const std::vector<double>& rhs, std::vector<double>& x) {
        for (int k = 0; k < n; ++k) work[k] = rhs[order[k]];
        for (int k = 0; k < n; ++k) {
            double v = work[k] /= L[start[k]];
            for (int p = start[k] + 1; p < start[k + 1]; ++p) work[row[p]] -= L[p] * v;
        }
        x.resize(n);
        for (int k = n - 1; k >= 0; --k) {
            double v = work[k];
            for (int p = start[k] + 1; p < start[k + 1]; ++p) v -= L[p] * work[row[p]];
            x[order[k]] = work[k] = v / L[start[k]];
        }
    }
};

}  // namespace ff::detail
