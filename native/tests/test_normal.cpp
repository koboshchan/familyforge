#include "../src/normal_cholesky.hpp"

#include <cstdio>
#include <random>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "Failed line %d: %s\n", __LINE__, #expr); return 1; \
} } while (0)

int main() {
    std::mt19937 rng(42);
    // Unsorted CSR, explicit zeros, isolated columns, and varying fill.
    // Include a system beyond the old dense cutoff.
    constexpr int grid_variables = 3 * 4 * 4;
    for (int n : {1, 7, 28, 150, 5001, grid_variables}) {
        std::vector<int> ptr{0}, col;
        std::vector<double> val;
        const int m = 2 * n;
        for (int i = 0; i < m; ++i) {
            if (n == grid_variables) {
                // Each contact couples the x, y and angle of two grid neighbors.
                const int edge = i % 12;
                const int a = (i / 12) % 2 ? edge : edge + edge / 3;
                const int b = a + ((i / 12) % 2 ? 4 : 1);
                for (int square : {a, b}) {
                    for (int axis = 0; axis < 3; ++axis) {
                        col.push_back(3 * square + axis);
                        val.push_back(0.001 * (rng() % 2001) - 1.0);
                    }
                }
                ptr.push_back(static_cast<int>(val.size()));
                continue;
            }
            int width = std::min(n, 1 + static_cast<int>(rng() % 7));
            int base = static_cast<int>(rng() % n);
            for (int j = 0; j < width; ++j) {
                // The large test uses local contacts so factor fill stays sparse.
                int v = (base + j) % n;
                if (n < 500 && j > 0) {
                    v = static_cast<int>(rng() % n);
                    while (std::find(col.begin() + ptr.back(), col.end(), v) != col.end())
                        v = static_cast<int>(rng() % n);
                }
                col.push_back(v);
                val.push_back(v == n - 1 ? 0.0 : (static_cast<int>(rng() % 9) - 4) * 0.25);
            }
            ptr.push_back(static_cast<int>(val.size()));
        }

        ff::detail::NormalCholesky solver(n, ptr, col, val);
        std::vector<double> W(m), D(n), rhs(n), x;
        for (int iter = 0; iter < 4; ++iter) {
            for (double& d : D) d = 0.1 + 0.01 * (rng() % 100);
            for (double& w : W) w = 0.2 + 0.02 * (rng() % 100);
            CHECK(solver.factor(ptr, val, W, D));
            for (int solve = 0; solve < 2; ++solve) {
                for (double& r : rhs) r = 0.001 * (rng() % 2001) - 1.0;
                solver.solve(rhs, x);
                // Independent matrix-free residual in the original variable order.
                std::vector<double> product(n);
                for (int j = 0; j < n; ++j) product[j] = D[j] * x[j];
                for (int i = 0; i < m; ++i) {
                    double dot = 0;
                    for (int k = ptr[i]; k < ptr[i + 1]; ++k) dot += val[k] * x[col[k]];
                    for (int k = ptr[i]; k < ptr[i + 1]; ++k) product[col[k]] += W[i] * val[k] * dot;
                }
                for (int j = 0; j < n; ++j) CHECK(std::abs(product[j] - rhs[j]) < 1e-11);
            }
        }
    }

    // D rounds away at this scale. A retry must give a finite direction.
    std::vector<int> ptr{0, 2}, col{1, 0};
    std::vector<double> val{1, 1}, x;
    ff::detail::NormalCholesky solver(2, ptr, col, val);
    CHECK(solver.factor(ptr, val, {1e14}, {1e-12, 1e-12}));
    solver.solve({1, 1}, x);
    CHECK(std::abs(1e14 * (x[0] + x[1]) - 1) < 1e-10);
    CHECK(!solver.factor(ptr, val, {0}, {0, 0}));
    return 0;
}
