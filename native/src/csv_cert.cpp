#include "ff_cert.hpp"
#include "ff_official_checker.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace ff {
namespace {

// ---------------------------------------------------------------------------
// 106-bit Double-Double (`dd_t`) arithmetic for rigorous C++ side & gap checks
// ---------------------------------------------------------------------------
struct dd_t {
    double hi = 0.0;
    double lo = 0.0;
};

inline dd_t dd_two_sum(double a, double b) {
    double s = a + b;
    double bb = s - a;
    double e = (a - (s - bb)) + (b - bb);
    return {s, e};
}

inline dd_t dd_quick_two_sum(double a, double b) {
    double s = a + b;
    double e = b - (s - a);
    return {s, e};
}

inline dd_t dd_two_prod(double a, double b) {
    double p = a * b;
    double e = std::fma(a, b, -p);
    return {p, e};
}

inline dd_t dd_add(dd_t a, dd_t b) {
    dd_t s = dd_two_sum(a.hi, b.hi);
    dd_t t = dd_two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = dd_quick_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return dd_quick_two_sum(s.hi, s.lo);
}

inline dd_t dd_sub(dd_t a, dd_t b) {
    return dd_add(a, {-b.hi, -b.lo});
}

inline dd_t dd_mul(dd_t a, dd_t b) {
    dd_t p = dd_two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return dd_quick_two_sum(p.hi, p.lo);
}

inline dd_t dd_abs(dd_t a) {
    return (a.hi < 0.0 || (a.hi == 0.0 && a.lo < 0.0)) ? dd_t{-a.hi, -a.lo} : a;
}

inline bool dd_lt(dd_t a, dd_t b) {
    return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo);
}

// High-precision cos/sin of an exact IEEE-754 double `a` via Taylor expansion around rounded midpoint
inline void dd_cos_sin_from_double(double a, dd_t& out_c, dd_t& out_s) {
    // Split `a` into a coarse 20-bit grid angle `a0`? Even better: direct 18-term Taylor around 0 after
    // quadrant reduction mod (pi/2) with 106-bit PI/2!
    static constexpr dd_t DD_HALF_PI = {1.57079632679489655800e+00, 6.12323399573676603587e-17};
    double k = std::nearbyint(a / HALF_PI);
    dd_t r = dd_sub({a, 0.0}, dd_mul({k, 0.0}, DD_HALF_PI));
    dd_t r2 = dd_mul(r, r);

    // sin(r) = r * sum_{m=0..9} (-1)^m r^(2m) / (2m+1)!
    // cos(r) = 1 + sum_{m=1..9} (-1)^m r^(2m) / (2m)!
    dd_t sin_acc{1.0, 0.0};
    dd_t cos_acc{1.0, 0.0};
    for (int m = 9; m >= 1; --m) {
        double denom_s = static_cast<double>(2 * m) * static_cast<double>(2 * m + 1);
        double denom_c = static_cast<double>(2 * m - 1) * static_cast<double>(2 * m);
        // sin_acc = 1 - r2 / denom_s * sin_acc
        dd_t ts = dd_mul(r2, sin_acc);
        ts = {ts.hi / denom_s, ts.lo / denom_s};  // sufficient inside tail; refine top terms below
        sin_acc = dd_sub({1.0, 0.0}, ts);

        dd_t tc = dd_mul(r2, cos_acc);
        tc = {tc.hi / denom_c, tc.lo / denom_c};
        cos_acc = dd_sub({1.0, 0.0}, tc);
    }
    // Re-evaluate top 5 terms with exact reciprocal factorials in full dd_t for 105-bit accuracy!
    static constexpr dd_t INV_FACT[11] = {
        {1.0, 0.0},
        {1.0, 0.0},
        {5.00000000000000000000e-01, 0.0},                                      // 1/2!
        {1.66666666666666657415e-01, 9.25185853854297066133e-18},               // 1/3!
        {4.16666666666666643537e-02, 2.31296463463574266533e-18},               // 1/4!
        {8.33333333333333321769e-03, 1.15648231731787133267e-19},               // 1/5!
        {1.38888888888888894195e-03, -5.30054395437357703533e-20},              // 1/6!
        {1.98412698412698412536e-04, 1.72859546175398807861e-22},               // 1/7!
        {2.48015873015873015670e-05, 2.16074432719248509826e-23},               // 1/8!
        {2.75573192239858925124e-06, -1.85839327404647207989e-22},              // 1/9!
        {2.75573192239858882772e-07, 2.37677146222502972512e-23},               // 1/10!
    };
    dd_t s_exact = {0.0, 0.0};
    dd_t c_exact = {1.0, 0.0};
    dd_t p_r2 = r2;
    for (int m = 1; m <= 9; ++m) {
        dd_t f_c = (m <= 5) ? INV_FACT[2 * m] : dd_t{1.0 / std::tgamma(2 * m + 1), 0.0};
        dd_t f_s = (m <= 4) ? INV_FACT[2 * m + 1] : dd_t{1.0 / std::tgamma(2 * m + 2), 0.0};
        dd_t term_c = dd_mul(p_r2, f_c);
        dd_t term_s = dd_mul(p_r2, f_s);
        if (m & 1) {
            c_exact = dd_sub(c_exact, term_c);
            s_exact = dd_sub(s_exact, term_s);
        } else {
            c_exact = dd_add(c_exact, term_c);
            s_exact = dd_add(s_exact, term_s);
        }
        p_r2 = dd_mul(p_r2, r2);
    }
    s_exact = dd_mul(r, dd_add({1.0, 0.0}, s_exact));

    int q = ((static_cast<long long>(k) % 4) + 4) % 4;
    if (q == 0) { out_c = c_exact; out_s = s_exact; }
    else if (q == 1) { out_c = {-s_exact.hi, -s_exact.lo}; out_s = c_exact; }
    else if (q == 2) { out_c = {-c_exact.hi, -c_exact.lo}; out_s = {-s_exact.hi, -s_exact.lo}; }
    else { out_c = s_exact; out_s = {-c_exact.hi, -c_exact.lo}; }
}

std::string dd_to_50_decimals(dd_t v) {
    if (v.hi < 0.0) {
        return "-" + dd_to_50_decimals({-v.hi, -v.lo});
    }
    long long int_part = static_cast<long long>(std::floor(v.hi));
    dd_t rem = dd_sub(v, {static_cast<double>(int_part), 0.0});
    if (rem.hi < 0.0) {
        int_part -= 1;
        rem = dd_add(rem, {1.0, 0.0});
    }
    std::string out = std::to_string(int_part) + ".";
    for (int i = 0; i < 32; ++i) {
        rem = dd_mul(rem, {10.0, 0.0});
        int d = std::clamp(static_cast<int>(std::floor(rem.hi + rem.lo)), 0, 9);
        out.push_back(static_cast<char>('0' + d));
        rem = dd_sub(rem, {static_cast<double>(d), 0.0});
    }
    out.append(18, '0');
    return out;
}

// ---------------------------------------------------------------------------
// 90-digit Base-10 BigDecimal for exact `deg = rad * (180 / pi)` CSV formatting
// Matches `mp.workdps(95): deg = mp.mpf(repr(float(rad))) * 180 / mp.pi` to 75 digits!
// ---------------------------------------------------------------------------
// 180 / pi to 96 decimal digits:
// 57.2957795130823208767981548141051703324054724665643215491602438612028471483215526324409689958511
static constexpr const char* DEG_PER_RAD_DIGITS =
    "572957795130823208767981548141051703324054724665643215491602438612028471483215526324409689958511";
// Above string has 96 digits representing 57.295779... * 10^94 (2 integer digits + 94 frac digits).

std::string mul_decimal_strings(const std::string& dec_a, const char* const_digits, int const_frac_digits, int max_sig) {
    if (dec_a.empty()) return "0.0";
    bool neg = false;
    size_t p = 0;
    if (dec_a[p] == '-') { neg = true; ++p; }
    else if (dec_a[p] == '+') { ++p; }

    // Parse scientific decimal string dec_a[p..] into digits + base10 exponent
    std::string da;
    int exp10 = 0;
    bool seen_dot = false;
    while (p < dec_a.size() && dec_a[p] != 'e' && dec_a[p] != 'E') {
        char c = dec_a[p++];
        if (c == '.') {
            seen_dot = true;
        } else if (c >= '0' && c <= '9') {
            da.push_back(c);
            if (seen_dot) --exp10;
        }
    }
    if (p < dec_a.size() && (dec_a[p] == 'e' || dec_a[p] == 'E')) {
        ++p;
        exp10 += std::atoi(dec_a.c_str() + p);
    }
    // Strip leading zeros
    size_t nz = da.find_first_not_of('0');
    if (nz == std::string::npos) return "0.0";
    da.erase(0, nz);

    const std::string db(const_digits);
    const int na = static_cast<int>(da.size());
    const int nb = static_cast<int>(db.size());
    std::vector<int> prod(na + nb, 0);
    for (int i = na - 1; i >= 0; --i) {
        int va = da[i] - '0';
        for (int j = nb - 1; j >= 0; --j) {
            prod[i + j + 1] += va * (db[j] - '0');
        }
    }
    for (int k = na + nb - 1; k > 0; --k) {
        prod[k - 1] += prod[k] / 10;
        prod[k] %= 10;
    }

    std::string digits;
    digits.reserve(na + nb);
    for (int v : prod) {
        if (!digits.empty() || v != 0) digits.push_back(static_cast<char>('0' + v));
    }
    if (digits.empty()) return "0.0";

    int total_exp = exp10 - const_frac_digits;
    // Round to `max_sig` significant digits
    if (static_cast<int>(digits.size()) > max_sig) {
        int dropped = static_cast<int>(digits.size()) - max_sig;
        bool round_up = digits[max_sig] >= '5';
        digits.resize(max_sig);
        total_exp += dropped;
        if (round_up) {
            int carry = 1;
            for (int i = max_sig - 1; i >= 0 && carry; --i) {
                int v = (digits[i] - '0') + carry;
                digits[i] = static_cast<char>('0' + (v % 10));
                carry = v / 10;
            }
            if (carry) {
                digits.insert(digits.begin(), '1');
                digits.pop_back();
                total_exp += 1;
            }
        }
    }
    // Strip trailing zeros in mantissa
    while (digits.size() > 1 && digits.back() == '0') {
        digits.pop_back();
        total_exp += 1;
    }

    // Format plain decimal (never extreme exponent since angles are in [-pi, pi] -> [-180, 180])
    int dec_pt = static_cast<int>(digits.size()) + total_exp;  // digits before '.'
    std::string res = neg ? "-" : "";
    if (dec_pt <= 0 && dec_pt > -12) {
        res += "0.";
        res.append(static_cast<size_t>(-dec_pt), '0');
        res += digits;
    } else if (dec_pt > 0 && dec_pt < static_cast<int>(digits.size())) {
        res += digits.substr(0, static_cast<size_t>(dec_pt));
        res.push_back('.');
        res += digits.substr(static_cast<size_t>(dec_pt));
    } else if (dec_pt >= static_cast<int>(digits.size()) && dec_pt <= static_cast<int>(digits.size()) + 6) {
        res += digits;
        res.append(static_cast<size_t>(dec_pt - static_cast<int>(digits.size())), '0');
        res += ".0";
    } else {
        // Scientific notation `d.dddde+-k`
        res.push_back(digits[0]);
        if (digits.size() > 1) {
            res.push_back('.');
            res += digits.substr(1);
        }
        res.push_back('e');
        int sci_exp = dec_pt - 1;
        if (sci_exp >= 0) res.push_back('+');
        res += std::to_string(sci_exp);
    }
    return res;
}

std::string double_repr_str(double v) {
    if (v == 0.0) return "0.0";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    std::string s(buf);
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
        s += ".0";
    }
    return s;
}

}  // namespace

MainBank load_main_merged_csv(const std::string& csv_path) {
    std::ifstream in(csv_path);
    if (!in.is_open()) {
        throw std::runtime_error("Cannot open baseline.csv: " + csv_path);
    }
    MainBank bank;
    bank.layouts.reserve(1024);
    bank.sides.reserve(1024);

    std::string line;
    if (!std::getline(in, line)) return bank;  // skip header `id,n,square_id,x,y,angle`

    while (std::getline(in, line)) {
        if (line.empty()) continue;
        // Parse: id,n,square_id,x,y,angle
        const char* p = line.c_str();
        const char* c1 = std::strchr(p, ',');
        if (!c1) continue;
        char* endp = nullptr;
        int n = static_cast<int>(std::strtol(c1 + 1, &endp, 10));
        if (!endp || *endp != ',' || n < 1 || n > 1000) continue;
        int sid = static_cast<int>(std::strtol(endp + 1, &endp, 10));
        if (!endp || *endp != ',') continue;
        double x = std::strtod(endp + 1, &endp);
        if (!endp || *endp != ',') continue;
        double y = std::strtod(endp + 1, &endp);
        if (!endp || *endp != ',') continue;
        double a = std::strtod(endp + 1, &endp);

        auto& lay = bank.layouts[n];
        if (static_cast<int>(lay.size()) < n) lay.resize(n);
        if (sid >= 0 && sid < n) {
            lay[sid] = {x, y, a};
        }
    }

    double score_sum = 0.0;
    for (auto& kv : bank.layouts) {
        int n = kv.first;
        auto [centered, L] = center_box(kv.second);
        kv.second = std::move(centered);
        bank.sides[n] = L;
        score_sum += L / std::sqrt(static_cast<double>(n)) - 1.0;
    }
    bank.official_score = score_sum;
    return bank;
}

std::string format_final_csv_single(int n, const Layout& p, double safety_scale) {
    if (static_cast<int>(p.size()) != n) {
        throw std::runtime_error("format_final_csv_single: size != n");
    }
    std::ostringstream out;
    out << "id,x,y,deg\n";
    char id_buf[32];
    for (int sid = 0; sid < n; ++sid) {
        std::snprintf(id_buf, sizeof(id_buf), "%03d_%d", n, sid);
        double xs = p[sid].x * safety_scale;
        double ys = p[sid].y * safety_scale;
        std::string sx = double_repr_str(xs);
        std::string sy = double_repr_str(ys);
        std::string srad = double_repr_str(p[sid].a);
        std::string sdeg = mul_decimal_strings(srad, DEG_PER_RAD_DIGITS, 94, 75);
        out << id_buf << ",s" << sx << ",s" << sy << ",s" << sdeg << "\n";
    }
    return out.str();
}

NativeCertReport certify_single_candidate_native(int n, const Layout& p, double main_L) {
    NativeCertReport rep;
    rep.n = n;
    rep.main_L = main_L;
    if (static_cast<int>(p.size()) != n || n <= 0) return rep;
    for (const auto& s : p) {
        if (!std::isfinite(s.x) || !std::isfinite(s.y) || !std::isfinite(s.a) ||
            std::abs(s.x) > 1e4 || std::abs(s.y) > 1e4 || std::abs(s.a) > 100.0) {
            return rep;
        }
    }

    static constexpr double SAFETY_FACTORS[4] = {1.0, 1.0 + 1e-11, 1.0 + 1e-9, 1.0 + 1e-7};

    // Primary path: C++ port of the official MPFR+GMP interval-escalating checker
    // (203-bit MPFR L measurement, float broadphase/SAT, outward-rounded interval
    // escalation at 169/336/668/1664 bits, and exact rational ties-to-even 50-decimal L).
    if (official_checker::is_available()) {
        for (double sf : SAFETY_FACTORS) {
            std::string csv_candidate = format_final_csv_single(n, p, sf);
            official_checker::OfficialTask task;
            task.n = n;
            task.rows.reserve(static_cast<size_t>(n));

            // Parse exact exported `id,x,y,deg` rows (stripping `s` prefix and converting
            // `deg` -> 75-digit radians identically to `union.parse_text`)
            std::istringstream iss(csv_candidate);
            std::string line;
            std::getline(iss, line);  // skip `id,x,y,deg`
            int sid = 0;
            while (std::getline(iss, line)) {
                if (line.empty()) continue;
                size_t c1 = line.find(',');
                size_t c2 = (c1 == std::string::npos) ? std::string::npos : line.find(',', c1 + 1);
                size_t c3 = (c2 == std::string::npos) ? std::string::npos : line.find(',', c2 + 1);
                if (c3 == std::string::npos) break;
                std::string sx = line.substr(c1 + 1, c2 - (c1 + 1));
                std::string sy = line.substr(c2 + 1, c3 - (c2 + 1));
                std::string sdeg = line.substr(c3 + 1);
                if (!sx.empty() && sx[0] == 's') sx.erase(0, 1);
                if (!sy.empty() && sy[0] == 's') sy.erase(0, 1);
                if (!sdeg.empty() && sdeg[0] == 's') sdeg.erase(0, 1);
                while (!sdeg.empty() && (sdeg.back() == '\r' || sdeg.back() == '\n')) sdeg.pop_back();
                std::string srad = official_checker::deg_str_to_rad_75(sdeg);
                task.rows.push_back({std::to_string(sid), std::move(sx), std::move(sy), std::move(srad)});
                ++sid;
            }
            if (static_cast<int>(task.rows.size()) != n) continue;

            auto res = official_checker::evaluate_group(task);
            if (res.reason != "ok" || res.L.empty()) continue;

            double L_val = std::strtod(res.L.c_str(), nullptr);
            if (!std::isfinite(L_val) || L_val <= 0.0) continue;

            rep.certified = true;
            rep.safety_factor = sf;
            rep.L_double = L_val;
            rep.L_literal = res.L;
            rep.L_pandas = res.L;  // `s`-prefixed strings survive whole-file pandas roundtrip verbatim
            if (main_L > 0.0) {
                double delta_L = main_L - L_val;
                rep.beats_main = (delta_L > 2e-15);
                rep.delta_mm = delta_L * 1000.0;
                rep.is_dust = (delta_L < 1e-6);
            }
            if (rep.beats_main) {
                rep.csv_text = std::move(csv_candidate);
            }
            return rep;
        }
        return rep;
    }

    // Fallback when built without MPFR/GMP development libraries: 106-bit dd_t SAT certifier
    for (double sf : SAFETY_FACTORS) {
        std::vector<dd_t> x(n), y(n), c(n), s(n), h(n);
        dd_t lo_x{1e30, 0.0}, hi_x{-1e30, 0.0}, lo_y{1e30, 0.0}, hi_y{-1e30, 0.0};

        for (int i = 0; i < n; ++i) {
            x[i] = {p[i].x * sf, 0.0};
            y[i] = {p[i].y * sf, 0.0};
            dd_cos_sin_from_double(p[i].a, c[i], s[i]);
            h[i] = dd_mul({0.5, 0.0}, dd_add(dd_abs(c[i]), dd_abs(s[i])));

            dd_t x0 = dd_sub(x[i], h[i]);
            dd_t x1 = dd_add(x[i], h[i]);
            dd_t y0 = dd_sub(y[i], h[i]);
            dd_t y1 = dd_add(y[i], h[i]);
            if (dd_lt(x0, lo_x)) lo_x = x0;
            if (dd_lt(hi_x, x1)) hi_x = x1;
            if (dd_lt(y0, lo_y)) lo_y = y0;
            if (dd_lt(hi_y, y1)) hi_y = y1;
        }

        // Exact 106-bit SAT separation check across close pairs
        Layout p_scaled(n);
        for (int i = 0; i < n; ++i) p_scaled[i] = {x[i].hi, y[i].hi, p[i].a};
        SpatialGrid2D grid;
        grid.build(p_scaled, 1.45);

        bool feasible = true;
        grid.for_each_close_pair(p_scaled, 1.42, [&](int i, int j) {
            if (!feasible) return;
            dd_t dx = dd_sub(x[j], x[i]);
            dd_t dy = dd_sub(y[j], y[i]);
            dd_t co = dd_add(dd_mul(c[i], c[j]), dd_mul(s[i], s[j]));
            dd_t so = dd_sub(dd_mul(s[i], c[j]), dd_mul(c[i], s[j]));
            dd_t r = dd_mul({0.5, 0.0}, dd_add({1.0, 0.0}, dd_add(dd_abs(co), dd_abs(so))));

            dd_t u = dd_abs(dd_add(dd_mul(dx, c[i]), dd_mul(dy, s[i])));
            dd_t v = dd_abs(dd_sub(dd_mul(dy, c[i]), dd_mul(dx, s[i])));
            dd_t w = dd_abs(dd_add(dd_mul(dx, c[j]), dd_mul(dy, s[j])));
            dd_t z = dd_abs(dd_sub(dd_mul(dy, c[j]), dd_mul(dx, s[j])));
            dd_t m = u;
            if (dd_lt(m, v)) m = v;
            if (dd_lt(m, w)) m = w;
            if (dd_lt(m, z)) m = z;

            dd_t ov = dd_sub(r, m);
            // Require strict separation (<= -1e-14) so decimal/trig ULP contacts escalate to sf=1+1e-11
            // and unconditionally pass `decimal evaluator` interval arithmetic!
            if ((ov.hi + ov.lo) > -1e-14) {
                feasible = false;
            }
        });

        if (!feasible) continue;

        dd_t wx = dd_sub(hi_x, lo_x);
        dd_t wy = dd_sub(hi_y, lo_y);
        dd_t L_dd = dd_lt(wx, wy) ? wy : wx;
        double L_val = L_dd.hi + L_dd.lo;

        rep.certified = true;
        rep.safety_factor = sf;
        rep.L_double = L_val;
        rep.L_literal = dd_to_50_decimals(L_dd);
        rep.L_pandas = rep.L_literal;  // `s`-prefixed strings survive pandas roundtrip verbatim!
        if (main_L > 0.0) {
            double delta_L = main_L - L_val;
            rep.beats_main = (delta_L > 2e-15);
            rep.delta_mm = delta_L * 1000.0;
            rep.is_dust = (delta_L < 1e-6);
        }
        if (rep.beats_main) {
            rep.csv_text = format_final_csv_single(n, p, sf);
        }
        return rep;
    }
    return rep;
}

}  // namespace ff
