#pragma once

#include "ff_geometry.hpp"

#include <string>
#include <unordered_map>

namespace ff {

struct MainBank {
    std::unordered_map<int, Layout> layouts;
    std::unordered_map<int, double> sides;
    double official_score = 0.0;
};

// Load `baseline.csv` (`id,n,square_id,x,y,angle`) into `MainBank` in pure C++
MainBank load_main_merged_csv(const std::string& csv_path);

struct NativeCertReport {
    int n = 0;
    bool certified = false;
    bool beats_main = false;
    bool is_dust = false;
    double safety_factor = 1.0;
    double L_double = 0.0;
    double main_L = 0.0;
    double delta_mm = 0.0;
    std::string L_literal;
    std::string L_pandas;
    std::string csv_text;
};

// Format `{n: p}` into canonical `id,x,y,deg` with `s`-prefixed 75-digit exact `rad * 180 / pi`
std::string format_final_csv_single(int n, const Layout& p, double safety_scale = 1.0);

// Pure C++ interval-padded extended-precision (106-bit double-double) feasibility & side certifier
NativeCertReport certify_single_candidate_native(int n, const Layout& p, double main_L);

}  // namespace ff
