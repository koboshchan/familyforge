#include "ff_official_checker.hpp"

#if defined(FF_HAS_OFFICIAL_CHECKER) && FF_HAS_OFFICIAL_CHECKER

// Integrated in-process wrapper around `native/official_checker/checker.cpp`.
// Compiled with `-fno-fast-math -ffp-contract=off` (GCC/Clang) or `/fp:precise` (MSVC)
// so float broadphase/SAT and 203/169/336/668/1664-bit MPFR directed-rounding
// interval escalation match the standalone native official checker identically.
#include <mpfr.h>
#include <gmp.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <limits>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ff::official_checker {
namespace impl {

using namespace std;

thread_local int prec = 203;
struct F {
    mpfr_t v;
    F() { mpfr_init2(v, prec); mpfr_set_zero(v, 0); }
    F(int a) : F() { mpfr_set_si(v, a, MPFR_RNDN); }
    F(string s) : F() { if (mpfr_set_str(v, s.c_str(), 10, MPFR_RNDN)) throw runtime_error("decimal"); }
    F(const F& o) : F() { mpfr_set(v, o.v, MPFR_RNDN); }
    F(F&& o) noexcept : F() { mpfr_swap(v, o.v); }
    F& operator=(const F& o) { mpfr_set(v, o.v, MPFR_RNDN); return *this; }
    ~F() { mpfr_clear(v); }
    double d() const { return mpfr_get_d(v, MPFR_RNDN); }
};

#define FF_OC_OP(sym, fn) inline F operator sym(const F& a, const F& b) { F r; fn(r.v, a.v, b.v, MPFR_RNDN); return r; }
FF_OC_OP(+, mpfr_add)
FF_OC_OP(-, mpfr_sub)
FF_OC_OP(*, mpfr_mul)
#undef FF_OC_OP

inline bool operator<(const F& a, const F& b) { return mpfr_less_p(a.v, b.v); }
inline F operator-(const F& a) { F r; mpfr_neg(r.v, a.v, MPFR_RNDN); return r; }
inline F sn(const F& a) { F r; mpfr_sin(r.v, a.v, MPFR_RNDN); return r; }
inline F cs(const F& a) { F r; mpfr_cos(r.v, a.v, MPFR_RNDN); return r; }

struct I {
    F lo, hi;
    I() {}
    I(string s) { mpfr_set_str(lo.v, s.c_str(), 10, MPFR_RNDD); mpfr_set_str(hi.v, s.c_str(), 10, MPFR_RNDU); }
    I(int x) : I(to_string(x)) {}
};
inline I operator+(const I& a, const I& b) { I r; mpfr_add(r.lo.v, a.lo.v, b.lo.v, MPFR_RNDD); mpfr_add(r.hi.v, a.hi.v, b.hi.v, MPFR_RNDU); return r; }
inline I operator-(const I& a, const I& b) { I r; mpfr_sub(r.lo.v, a.lo.v, b.hi.v, MPFR_RNDD); mpfr_sub(r.hi.v, a.hi.v, b.lo.v, MPFR_RNDU); return r; }
inline I operator-(const I& a) { I r; mpfr_neg(r.lo.v, a.hi.v, MPFR_RNDD); mpfr_neg(r.hi.v, a.lo.v, MPFR_RNDU); return r; }
inline I operator*(const I& a, const I& b) {
    I r; F l, h; bool first = true;
    for (auto x : {a.lo.v, a.hi.v}) for (auto y : {b.lo.v, b.hi.v}) {
        mpfr_mul(l.v, x, y, MPFR_RNDD); mpfr_mul(h.v, x, y, MPFR_RNDU);
        if (first || l < r.lo) r.lo = l;
        if (first || r.hi < h) r.hi = h;
        first = false;
    }
    return r;
}
inline I imin(const I& a, const I& b) { I r; r.lo = min(a.lo, b.lo); r.hi = min(a.hi, b.hi); return r; }
inline I imax(const I& a, const I& b) { I r; r.lo = max(a.lo, b.lo); r.hi = max(a.hi, b.hi); return r; }

pair<I, I> trig(const I& a) {
    if (mpfr_zero_p(a.lo.v) && mpfr_zero_p(a.hi.v)) return {I(1), I(0)};
    int p = prec; prec = p + 20;
    F al, ah; mpfr_set(al.v, a.lo.v, MPFR_RNDN); mpfr_set(ah.v, a.hi.v, MPFR_RNDN);
    F cl = cs(al), ch = cs(ah), sl = sn(al), sh = sn(ah);
    F cmin = min(cl, ch), cmax = max(cl, ch), smin = min(sl, sh), smax = max(sl, sh);
    F pi; mpfr_const_pi(pi.v, MPFR_RNDN); F halfpi; mpfr_div_ui(halfpi.v, pi.v, 2, MPFR_RNDN);
    F ql, qh; mpfr_div(ql.v, al.v, halfpi.v, MPFR_RNDD); mpfr_div(qh.v, ah.v, halfpi.v, MPFR_RNDU);
    long l = mpfr_get_si(ql.v, MPFR_RNDD), h = mpfr_get_si(qh.v, MPFR_RNDD);
    for (long k = l + 1; k <= h; k++) {
        int z = ((k % 4) + 4) % 4;
        if (z == 0) cmax = F(1);
        if (z == 2) cmin = F(-1);
        if (z == 1) smax = F(1);
        if (z == 3) smin = F(-1);
    }
    auto finish = [&](const F& v, bool upper) {
        F scale(1), eps(1); mpfr_mul_2si(eps.v, eps.v, -p - 10, MPFR_RNDN);
        bool neg = mpfr_sgn(v.v) < 0;
        if (neg == !upper) mpfr_add(scale.v, scale.v, eps.v, MPFR_RNDN);
        else mpfr_sub(scale.v, scale.v, eps.v, MPFR_RNDN);
        prec = p; F out; mpfr_mul(out.v, v.v, scale.v, upper ? MPFR_RNDU : MPFR_RNDD); prec = p + 20;
        if (mpfr_cmp_si(out.v, 1) > 0) mpfr_set_si(out.v, 1, MPFR_RNDN);
        if (mpfr_cmp_si(out.v, -1) < 0) mpfr_set_si(out.v, -1, MPFR_RNDN);
        return out;
    };
    F clo = finish(cmin, false), chi = finish(cmax, true), slo = finish(smin, false), shi = finish(smax, true);
    prec = p; I c, s; c.lo = clo; c.hi = chi; s.lo = slo; s.hi = shi; return {c, s};
}

template<class T> using Pt = pair<T, T>;
template<class T> array<Pt<T>, 4> corners(T x, T y, T c, T s) {
    T h = T(string("0.5"));
    T dx1 = h * c - h * s, dy1 = h * s + h * c, dx2 = -h * c - h * s, dy2 = -h * s + h * c;
    return {{{x + dx1, y + dy1}, {x + dx2, y + dy2}, {x - dx1, y - dy1}, {x - dx2, y - dy2}}};
}
array<Pt<double>, 4> dcorners(double x, double y, double a) {
    double c = cos(a), s = sin(a), dx1 = .5 * c - .5 * s, dy1 = .5 * s + .5 * c, dx2 = -.5 * c - .5 * s, dy2 = -.5 * s + .5 * c;
    return {{{x + dx1, y + dy1}, {x + dx2, y + dy2}, {x - dx1, y - dy1}, {x - dx2, y - dy2}}};
}

struct Row { string id, x, y, a; };
struct Task { int n; vector<Row> rows; };
struct Result { int n; double score; string L, reason; };

#include "../official_checker/unicode_tables.h"

vector<uint32_t> decode(const string& s) {
    vector<uint32_t> v;
    for (size_t i = 0; i < s.size();) {
        uint32_t c = (unsigned char)s[i++]; int k = 0;
        if (c >= 240) { c &= 7; k = 3; }
        else if (c >= 224) { c &= 15; k = 2; }
        else if (c >= 192) { c &= 31; k = 1; }
        while (k--) { if (i >= s.size()) throw runtime_error("bad UTF8"); c = (c << 6) | ((unsigned char)s[i++] & 63); }
        v.push_back(c);
    }
    return v;
}
string encode(uint32_t c) {
    string s;
    if (c < 128) s += char(c);
    else if (c < 2048) { s += char(192 | (c >> 6)); s += char(128 | (c & 63)); }
    else if (c < 65536) { s += char(224 | (c >> 12)); s += char(128 | ((c >> 6) & 63)); s += char(128 | (c & 63)); }
    else { s += char(240 | (c >> 18)); s += char(128 | ((c >> 12) & 63)); s += char(128 | ((c >> 6) & 63)); s += char(128 | (c & 63)); }
    return s;
}
template<size_t N> bool inranges(uint32_t c, const uint32_t(&ranges)[N][2]) {
    size_t lo = 0, hi = N;
    while (lo < hi) { size_t m = (lo + hi) / 2; if (ranges[m][1] < c) lo = m + 1; else hi = m; }
    return lo < N && ranges[lo][0] <= c;
}
string trim(string s) {
    auto v = decode(s); size_t b = 0, e = v.size();
    while (b < e && inranges(v[b], spaces)) b++;
    while (e > b && inranges(v[e - 1], spaces)) e--;
    string r; for (size_t i = b; i < e; i++) r += encode(v[i]); return r;
}
string numeric_ascii(string s) {
    string r;
    for (auto c : decode(s)) {
        for (auto start : digit_starts) if (c >= start && c < start + 10) { c = '0' + c - start; break; }
        r += encode(c);
    }
    return r;
}
string pyrepr(string s) {
    char quote = s.find('\'') != string::npos && s.find('"') == string::npos ? '"' : '\'';
    string r(1, quote);
    for (auto c : decode(s)) {
        if (c == uint32_t(quote) || c == '\\') { r += '\\'; r += char(c); }
        else if (c == '\n') r += "\\n";
        else if (c == '\r') r += "\\r";
        else if (c == '\t') r += "\\t";
        else if (inranges(c, nonprint)) {
            ostringstream o;
            o << '\\' << (c <= 255 ? 'x' : c <= 65535 ? 'u' : 'U') << hex << setfill('0') << setw(c <= 255 ? 2 : c <= 65535 ? 4 : 8) << c;
            r += o.str();
        } else r += encode(c);
    }
    return r + quote;
}
string decimal(string s) {
    s = trim(s); auto chars = decode(s); string normalized = numeric_ascii(s);
    static const regex rx(R"(^[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?$)");
    if (chars.size() > 100 || !regex_match(normalized, rx)) {
        string shown;
        if (chars.size() <= 40) shown = s;
        else { for (size_t i = 0; i < 40; i++) shown += encode(chars[i]); shown += "..."; }
        throw runtime_error("not a decimal number: " + pyrepr(shown));
    }
    return normalized;
}
double parse_double(string s) {
    string orig = trim(s); s = decimal(s); char* end; double d = strtod(s.c_str(), &end);
    if (!isfinite(d)) throw runtime_error("value out of range for a double: " + pyrepr(orig));
    return d;
}
bool pint(string s, string& v) {
    s = numeric_ascii(trim(s)); static const regex rx(R"(^[+-]?[0-9](_?[0-9])*$)");
    if (!regex_match(s, rx)) return false;
    s.erase(remove(s.begin(), s.end(), '_'), s.end());
    if (s[0] == '+') s.erase(0, 1);
    mpz_t z; mpz_init(z);
    if (mpz_set_str(z, s.c_str(), 10)) { mpz_clear(z); return false; }
    char* str = mpz_get_str(nullptr, 10, z); v = str;
    void(*freefn)(void*, size_t); mp_get_memory_functions(nullptr, nullptr, &freefn);
    freefn(str, strlen(str) + 1); mpz_clear(z); return true;
}

struct Sq { Row r; double a; array<Pt<double>, 4> c; array<double, 4> box; };
struct ISq { array<Pt<I>, 4> c; I co, si; };
ISq isquare(const Row& r) { I x(r.x), y(r.y), a(r.a); auto [c, s] = trig(a); return {corners(x, y, c, s), c, s}; }

int interval_sat(const ISq& a, const ISq& b) {
    array<Pt<I>, 4> axes = {{{a.co, a.si}, {-a.si, a.co}, {b.co, b.si}, {-b.si, b.co}}};
    bool undec = false;
    for (auto& [ax, ay] : axes) {
        I min1, max1, min2, max2;
        for (int k = 0; k < 4; k++) {
            I p = ax * a.c[k].first + ay * a.c[k].second, q = ax * b.c[k].first + ay * b.c[k].second;
            if (k == 0) { min1 = max1 = p; min2 = max2 = q; }
            else { min1 = imin(min1, p); max1 = imax(max1, p); min2 = imin(min2, q); max2 = imax(max2, q); }
        }
        I o = imin(max1, max2) - imax(min1, min2);
        if (mpfr_sgn(o.hi.v) <= 0) return 1;
        if (mpfr_sgn(o.lo.v) <= 0) undec = true;
    }
    return undec ? 0 : -1;
}

int float_sat(const Sq& a, const Sq& b) {
    array<Pt<double>, 4> axes = {{{cos(a.a), sin(a.a)}, {-sin(a.a), cos(a.a)}, {cos(b.a), sin(b.a)}, {-sin(b.a), cos(b.a)}}};
    double mo = numeric_limits<double>::infinity();
    for (auto [ax, ay] : axes) {
        double l1 = INFINITY, h1 = -INFINITY, l2 = INFINITY, h2 = -INFINITY;
        for (int k = 0; k < 4; k++) {
            double p = ax * a.c[k].first + ay * a.c[k].second, q = ax * b.c[k].first + ay * b.c[k].second;
            l1 = min(l1, p); h1 = max(h1, p); l2 = min(l2, q); h2 = max(h2, q);
        }
        double o = min(h1, h2) - max(l1, l2);
        if (o < -1e-8) return 1;
        mo = min(mo, o);
    }
    return mo > 1e-8 ? -1 : 0;
}

string detail(const F& L) {
    mpq_t q; mpq_init(q); mpfr_get_q(q, L.v);
    mpz_t pow, num, quo, rem, twice; mpz_inits(pow, num, quo, rem, twice, nullptr); mpz_ui_pow_ui(pow, 10, 50);
    mpz_mul(num, mpq_numref(q), pow); bool neg = mpz_sgn(num) < 0; mpz_abs(num, num);
    mpz_fdiv_qr(quo, rem, num, mpq_denref(q)); mpz_mul_ui(twice, rem, 2);
    int cmp = mpz_cmp(twice, mpq_denref(q));
    if (cmp > 0 || (cmp == 0 && mpz_odd_p(quo))) mpz_add_ui(quo, quo, 1);
    char* str = mpz_get_str(nullptr, 10, quo); string s(str);
    void(*freefn)(void*, size_t); mp_get_memory_functions(nullptr, nullptr, &freefn);
    freefn(str, strlen(str) + 1);
    if (s.size() < 51) s = string(51 - s.size(), '0') + s;
    s.insert(s.size() - 50, ".");
    if (neg && mpz_sgn(quo)) s = "-" + s;
    mpz_clears(pow, num, quo, rem, twice, nullptr); mpq_clear(q);
    return s;
}

Result evaluate(const Task& t) {
    int n = t.n;
    double root = sqrt(double(n));
    Result out{n, ceil(root) / root - 1, "", ""};
    auto bad = [&](string why) { out.reason = why; return out; };
    if (t.rows.size() != size_t(n)) return bad("n=" + to_string(n) + ": expected " + to_string(n) + " rows, got " + to_string(t.rows.size()));
    vector<Row> rows(n); vector<string> ids;
    for (auto& r : t.rows) {
        string sid; if (!pint(r.id, sid)) return bad("n=" + to_string(n) + ": invalid square_id: " + pyrepr(r.id));
        ids.push_back(sid);
        if (sid.size() < 5 && sid[0] != '-') { int id = stoi(sid); if (id < n) rows[id] = r; }
    }
    auto lessint = [](const string& a, const string& b) {
        bool na = a[0] == '-', nb = b[0] == '-'; if (na != nb) return na;
        if (a.size() != b.size()) return na ? a.size() > b.size() : a.size() < b.size();
        return na ? a > b : a < b;
    };
    auto unique = ids; sort(unique.begin(), unique.end(), lessint); unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
    bool valid = unique.size() == size_t(n);
    for (int i = 0; valid && i < n; i++) valid = unique[i] == to_string(i);
    if (!valid) {
        ostringstream s; s << "n=" << n << ": square_ids should be 0.." << n - 1 << ", got [";
        for (size_t i = 0; i < unique.size(); i++) { if (i) s << ", "; s << unique[i]; }
        return bad(s.str() + "]");
    }
    for (int i = 0; i < n; i++) {
        Row& r = rows[i]; r.x = trim(r.x); r.y = trim(r.y); r.a = trim(r.a);
        double x, y, a;
        try { x = parse_double(r.x); y = parse_double(r.y); a = parse_double(r.a); }
        catch (exception& e) { return bad("n=" + to_string(n) + ", square " + to_string(i) + ": cannot parse coordinates: " + e.what()); }
        if (abs(x) > 1e4 || abs(y) > 1e4) return bad("n=" + to_string(n) + ", square " + to_string(i) + ": coordinate out of bounds (|x|, |y| must be <= 10000)");
        if (abs(a) > 100) return bad("n=" + to_string(n) + ", square " + to_string(i) + ": angle out of bounds (|angle| must be <= 100 radians)");
        r.x = numeric_ascii(r.x); r.y = numeric_ascii(r.y); r.a = numeric_ascii(r.a);
    }
    prec = 203; F x0(rows[0].x), y0(rows[0].y);
    prec = 53; F pi; mpfr_const_pi(pi.v, MPFR_RNDN); F two(2), twopi = two * pi;
    vector<Sq> squares;
    squares.reserve(n);
    for (auto& r : rows) {
        prec = 203; F x(r.x), y(r.y), a(r.a); prec = 53; F dx = x - x0, dy = y - y0, ar;
        mpfr_fmod(ar.v, a.v, twopi.v, MPFR_RNDN);
        if (mpfr_sgn(a.v) < 0 && !mpfr_zero_p(ar.v)) {
            prec = 203 + 64; F rem; mpfr_fmod(rem.v, a.v, twopi.v, MPFR_RNDN); F z = rem + twopi; prec = 53; mpfr_set(ar.v, z.v, MPFR_RNDN);
        }
        Sq sq; sq.r = r; sq.a = ar.d(); sq.c = dcorners(dx.d(), dy.d(), sq.a);
        double lx = INFINITY, ly = INFINITY, hx = -INFINITY, hy = -INFINITY;
        for (auto [cx, cy] : sq.c) { lx = min(lx, cx); ly = min(ly, cy); hx = max(hx, cx); hy = max(hy, cy); }
        sq.box = {lx - 1e-7, ly - 1e-7, hx + 1e-7, hy + 1e-7};
        squares.push_back(std::move(sq));
    }
    prec = 203; F xmin, xmax, ymin, ymax; bool first = true;
    for (auto& r : rows) {
        F x(r.x), y(r.y), a(r.a); auto c = corners(x - x0, y - y0, cs(a), sn(a));
        for (auto& [cx, cy] : c) {
            if (first) { xmin = xmax = cx; ymin = ymax = cy; first = false; }
            else { xmin = min(xmin, cx); xmax = max(xmax, cx); ymin = min(ymin, cy); ymax = max(ymax, cy); }
        }
    }
    F L = max(xmax - xmin, ymax - ymin);
    vector<int> order(n); for (int i = 0; i < n; i++) order[i] = i;
    stable_sort(order.begin(), order.end(), [&](int a, int b) { return squares[a].box[0] < squares[b].box[0]; });
    vector<pair<int, int>> undec;
    for (int ii = 0; ii < n; ii++) for (int jj = ii + 1; jj < n; jj++) {
        int i = order[ii], j = order[jj]; auto& a = squares[i].box; auto& b = squares[j].box;
        if (b[0] > a[2]) break;
        if (a[2] < b[0] || b[2] < a[0] || a[3] < b[1] || b[3] < a[1]) continue;
        int lo = min(i, j), hi = max(i, j), r = float_sat(squares[lo], squares[hi]);
        if (r < 0) return bad("infeasible: Squares " + to_string(lo) + " and " + to_string(hi) + " overlap (float check)");
        if (r == 0) undec.push_back({lo, hi});
    }
    if (!undec.empty()) {
        bool accepted = false;
        for (int p : {169, 336, 668, 1664}) {
            prec = p; vector<ISq> ivals(n); vector<bool> built(n); bool undecided = false;
            for (auto [i, j] : undec) {
                if (!built[i]) { ivals[i] = isquare(rows[i]); built[i] = true; }
                if (!built[j]) { ivals[j] = isquare(rows[j]); built[j] = true; }
                int r = interval_sat(ivals[i], ivals[j]);
                if (r < 0) return bad("infeasible: Squares overlap (certified)");
                if (r == 0) undecided = true;
            }
            if (!undecided) { accepted = true; break; }
        }
        if (!accepted) return bad("infeasible: Overlap undecidable at max precision");
    }
    if (L.d() < root - 1e-7) {
        ostringstream s; s << fixed << setprecision(6) << "infeasible: L=" << L.d() << " is below area lower bound sqrt(" << n << ")=" << root;
        return bad(s.str());
    }
    out.score = max(0.0, L.d() / root - 1.0); out.L = detail(L); out.reason = "ok"; return out;
}

// Match `with mp.workdps(95): mp.nstr(mp.mpf(deg) * mp.pi / 180, 75)`
string mpfr_deg_to_rad_75(const string& deg_str) {
    // mp.workdps(95) -> floor(95 * 3.3219280948873626) + 3 = 318 bits (mpmath dps_to_prec(95) = 319 bits)
    constexpr mpfr_prec_t WPREC = 319;
    mpfr_t deg, pi, rad;
    mpfr_init2(deg, WPREC);
    mpfr_init2(pi, WPREC);
    mpfr_init2(rad, WPREC);
    if (mpfr_set_str(deg, deg_str.c_str(), 10, MPFR_RNDN) != 0 || mpfr_zero_p(deg)) {
        mpfr_clears(deg, pi, rad, nullptr);
        return "0.0";
    }
    mpfr_const_pi(pi, MPFR_RNDN);
    mpfr_mul(rad, deg, pi, MPFR_RNDN);
    mpfr_div_ui(rad, rad, 180, MPFR_RNDN);

    mpfr_exp_t exp10 = 0;
    char* raw = mpfr_get_str(nullptr, &exp10, 10, 75, rad, MPFR_RNDN);
    string s(raw);
    mpfr_free_str(raw);
    mpfr_clears(deg, pi, rad, nullptr);

    bool neg = false;
    if (!s.empty() && s[0] == '-') {
        neg = true;
        s.erase(0, 1);
    }
    while (s.size() > 1 && s.back() == '0') {
        s.pop_back();
    }
    if (s.empty() || s == "0") return "0.0";

    // exp10 is number of digits before '.' (i.e. value = 0.s * 10^exp10)
    long pt = static_cast<long>(exp10);
    string out = neg ? "-" : "";
    if (pt <= 0 && pt > -5) {
        out += "0.";
        out.append(static_cast<size_t>(-pt), '0');
        out += s;
    } else if (pt > 0 && pt < static_cast<long>(s.size())) {
        out += s.substr(0, static_cast<size_t>(pt));
        out.push_back('.');
        out += s.substr(static_cast<size_t>(pt));
    } else if (pt >= static_cast<long>(s.size()) && pt <= 75) {
        out += s;
        out.append(static_cast<size_t>(pt - static_cast<long>(s.size())), '0');
        out += ".0";
    } else {
        out.push_back(s[0]);
        if (s.size() > 1) {
            out.push_back('.');
            out += s.substr(1);
        }
        out.push_back('e');
        long sci = pt - 1;
        if (sci >= 0) out.push_back('+');
        out += std::to_string(sci);
    }
    return out;
}

}  // namespace impl

bool is_available() {
    return true;
}

OfficialResult evaluate_group(const OfficialTask& task) {
    impl::Task t;
    t.n = task.n;
    t.rows.resize(task.rows.size());
    for (size_t i = 0; i < task.rows.size(); ++i) {
        t.rows[i] = {task.rows[i].id, task.rows[i].x, task.rows[i].y, task.rows[i].a};
    }
    try {
        impl::Result r = impl::evaluate(t);
        return {r.n, r.score, std::move(r.L), std::move(r.reason)};
    } catch (const std::exception& e) {
        double root = std::sqrt(static_cast<double>(std::max(1, task.n)));
        return {task.n, std::ceil(root) / root - 1.0, "", std::string("worker error: ") + e.what()};
    }
}

std::string deg_str_to_rad_75(const std::string& deg_no_prefix) {
    return impl::mpfr_deg_to_rad_75(deg_no_prefix);
}

}  // namespace ff::official_checker

#else  // !FF_HAS_OFFICIAL_CHECKER

namespace ff::official_checker {

bool is_available() {
    return false;
}

OfficialResult evaluate_group(const OfficialTask& task) {
    return {task.n, 0.0, "", "native official checker disabled (MPFR/GMP not linked)"};
}

std::string deg_str_to_rad_75(const std::string&) {
    return "";
}

}  // namespace ff::official_checker

#endif
