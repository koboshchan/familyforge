#pragma once

#include <string>
#include <vector>

namespace ff::official_checker {

struct OfficialRow {
    std::string id;
    std::string x;
    std::string y;
    std::string a;
};

struct OfficialTask {
    int n = 0;
    std::vector<OfficialRow> rows;
};

struct OfficialResult {
    int n = 0;
    double score = 0.0;
    std::string L;
    std::string reason;
};

// Returns true when built with MPFR + GMP native official-metric checker support.
bool is_available();

// Evaluate a single puzzle group using the C++ port of the official metric
// (203-bit MPFR L measurement, float broadphase/SAT, outward-rounded interval
// escalation at 169/336/668/1664 bits, and exact rational ties-to-even 50-decimal L).
OfficialResult evaluate_group(const OfficialTask& task);

// Convert an s-prefixed `deg` string from final.csv into 75-significant-digit
// radians matching `mp.workdps(95): mp.nstr(mp.mpf(deg) * mp.pi / 180, 75)`.
std::string deg_str_to_rad_75(const std::string& deg_no_prefix);

}  // namespace ff::official_checker
