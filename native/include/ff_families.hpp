#pragma once

#include "ff_cert.hpp"
#include "ff_geometry.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ff {

struct CropResult {
    int count = 0;
    double ox = 0.0;
    double oy = 0.0;
    std::vector<uint8_t> mask;
};

CropResult max_count_crop_origin(const Layout& q, double T, double eps = 1e-11);
Layout drop_excess_smart(const Layout& q, int excess);
std::optional<std::pair<Layout, double>> compact_k_subset(const Layout& q, int k, int bisection_iters = 26);

Layout konig_mis_merge(const Layout& a, const Layout& b, double tol = 0.015);
Layout soft_triple_konig_solve(const Layout& a, const Layout& b, const Layout& c, double tol = 0.018, int node_limit = 320);

struct ScoredSeed {
    double merit = 0.0;
    double L_box = 0.0;
    double max_ov = 0.0;
    Layout q_centered;
    std::string genome;
};

std::vector<ScoredSeed> search_dual_axis_konig_seeds(
    int n,
    double L_ref,
    int B,
    uint64_t seed,
    const std::vector<Layout>& parent_layouts,
    const MainBank* main_bank);

std::vector<ScoredSeed> search_soft_triple_konig_seeds(
    int n,
    double L_ref,
    int B,
    uint64_t seed,
    const std::vector<Layout>& parent_layouts,
    const MainBank* main_bank,
    double budget_sec = 0.55);

std::pair<std::vector<Layout>, std::vector<std::string>> generate_family_batch_cpu(
    const std::string& family,
    int n,
    double L_ref,
    int B,
    uint64_t seed,
    const std::vector<Layout>& parent_layouts,
    const MainBank* main_bank);

struct DirectClosedItem {
    Layout p_best;
    double L_best = 0.0;
    double min_gap = 0.0;
    std::string genome;
    std::string graph_hash;
};

using FastCloseCallback = std::function<std::optional<DirectClosedItem>(const Layout& q, double L_ref, const std::string& tag)>;

struct FamilySearchResult {
    int n = 0;
    std::string family;
    std::vector<Layout> pack;
    std::vector<std::string> genomes;
    std::vector<DirectClosedItem> direct_closed;
    double seed_best_L = 1e9;
    int attempts = 0;
    int skipped_known_basins = 0;
    double wall_sec = 0.0;
};

FamilySearchResult run_cpu_family_search_cpp(
    int n,
    const std::string& family,
    double L_main,
    double best_L,
    uint64_t seed,
    int pack_size,
    const std::vector<Layout>& parent_layouts,
    const std::unordered_set<std::string>& known_basins,
    const MainBank* main_bank,
    int oversample = 2,
    int prescreen_steps = 20,
    FastCloseCallback fast_closer = nullptr);

struct RankedTarget {
    int n = 0;
    double L_main = 0.0;
    std::string tier;
    double priority = 0.0;
    std::vector<std::string> families;
};

std::vector<RankedTarget> rank_trend_anomaly_targets_cpp(
    const MainBank& bank,
    int max_targets = 90,
    int min_n = 35);

}  // namespace ff
