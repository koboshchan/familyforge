#include "ff_win32_ui.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <unordered_set>

#ifdef _WIN32
#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <commctrl.h>
#include <dpapi.h>
#include <shlobj.h>
#include <wincrypt.h>

#pragma comment(lib, "user32.lib")
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "comctl32.lib")
#pragma comment(lib, "crypt32.lib")
#pragma comment(lib, "shell32.lib")
#pragma comment(lib, "ole32.lib")

// Enable standard Windows Common Controls v6 visual styles (default modern Windows look, no custom theme)
#pragma comment(linker, "\"/manifestdependency:type='win32' \
name='Microsoft.Windows.Common-Controls' version='6.0.0.0' \
processorArchitecture='*' publicKeyToken='6595b64144ccf1df' language='*'\"")
#endif

namespace ff {

namespace {
struct RateSample {
    std::chrono::steady_clock::time_point tp;
    int attempts = 0;
};
}  // namespace

// Keep sliding window state per WorkerTelemetry without exposing std::deque in header
static std::mutex g_rate_mu;
static std::unordered_map<const WorkerTelemetry*, std::deque<RateSample>> g_rate_windows;
static std::unordered_map<const WorkerTelemetry*, std::unordered_set<int>> g_local_eval_ns;

WorkerTelemetry::WorkerTelemetry()
    : started_tp_(std::chrono::steady_clock::now()),
      last_rate_tp_(started_tp_) {}

WorkerTelemetry::~WorkerTelemetry() {
    std::lock_guard<std::mutex> lk(g_rate_mu);
    g_rate_windows.erase(this);
    g_local_eval_ns.erase(this);
}

void WorkerTelemetry::configure_hardware(
    int cpu_threads,
    int max_cpu_threads,
    const std::string& role_label,
    bool has_gpu,
    int gpu_device_id,
    double initial_main_score) {
    std::lock_guard<std::mutex> lk(mu_);
    max_cpu_threads_ = std::max(1, max_cpu_threads);
    int clamped = std::clamp(cpu_threads > 0 ? cpu_threads : 1, 1, max_cpu_threads_);
    cpu_threads_ = clamped;
    target_cpu_threads_.store(clamped);
    role_label_ = role_label;
    has_gpu_ = has_gpu;
    gpu_device_id_ = gpu_device_id;
    if (initial_main_score > 0.1) {
        main_score_ = initial_main_score;
        current_score_ = initial_main_score;
    }
}

void WorkerTelemetry::set_target_cpu_threads(int threads) {
    int max_t = 1;
    {
        std::lock_guard<std::mutex> lk(mu_);
        max_t = std::max(1, max_cpu_threads_);
        int clamped = std::clamp(threads, 1, max_t);
        cpu_threads_ = clamped;
        target_cpu_threads_.store(clamped);
    }
    pause_cv_.notify_all();
}

bool WorkerTelemetry::wait_until_cpu_slot_active(int slot_id, const std::atomic<bool>& stop_flag) {
    if (!paused_.load() && slot_id < target_cpu_threads_.load()) {
        return !stop_flag.load() && !quit_requested_.load() && !logout_requested_.load();
    }
    std::unique_lock<std::mutex> lk(pause_mu_);
    pause_cv_.wait(lk, [&]() {
        return (!paused_.load() && slot_id < target_cpu_threads_.load()) ||
               stop_flag.load() || quit_requested_.load() || logout_requested_.load();
    });
    return !stop_flag.load() && !quit_requested_.load() && !logout_requested_.load();
}

void WorkerTelemetry::set_paused(bool p) {
    paused_.store(p);
    if (p) {
        std::lock_guard<std::mutex> rlk(g_rate_mu);
        g_rate_windows[this].clear();
    }
    pause_cv_.notify_all();
}

bool WorkerTelemetry::wait_if_paused(const std::atomic<bool>& stop_flag) {
    if (!paused_.load()) {
        return !stop_flag.load() && !quit_requested_.load() && !logout_requested_.load();
    }
    std::unique_lock<std::mutex> lk(pause_mu_);
    pause_cv_.wait(lk, [&]() {
        return !paused_.load() || stop_flag.load() || quit_requested_.load() || logout_requested_.load();
    });
    return !stop_flag.load() && !quit_requested_.load() && !logout_requested_.load();
}

void WorkerTelemetry::request_quit() {
    quit_requested_.store(true);
    paused_.store(false);
    pause_cv_.notify_all();
}

void WorkerTelemetry::request_logout() {
    logout_requested_.store(true);
    paused_.store(false);
    pause_cv_.notify_all();
}

void WorkerTelemetry::on_job_started(int n, const std::string& stage, double main_L, double known_best_L) {
    std::lock_guard<std::mutex> lk(mu_);
    active_n_ = n;
    active_stage_ = stage;
    if (main_L > 0.0) {
        main_L_by_n_[n] = main_L;
        active_main_L_ = main_L;
    } else {
        auto it = main_L_by_n_.find(n);
        active_main_L_ = (it != main_L_by_n_.end()) ? it->second : 0.0;
    }

    // A server result is a comparison point, never a local achievement.
    if (known_best_L > 0.0 && known_best_L < 1e50) server_L_by_n_[n] = known_best_L;
    const double best_v = best_L_by_n_[n];
    active_worker_L_ = best_v;

    // Update or prepend running entry in recent_
    for (auto it = recent_.begin(); it != recent_.end(); ++it) {
        if (it->n == n && it->stage == stage && it->running) {
            it->worker_best_L = best_v;
            it->main_best_L = active_main_L_;
            RecentTargetEntry moved = *it;
            recent_.erase(it);
            recent_.insert(recent_.begin(), std::move(moved));
            return;
        }
    }
    RecentTargetEntry row;
    row.n = n;
    row.stage = stage;
    row.running = true;
    row.worker_best_L = best_v;
    row.main_best_L = active_main_L_;
    recent_.insert(recent_.begin(), std::move(row));
    if (recent_.size() > 30) recent_.resize(30);
}

void WorkerTelemetry::on_candidate_progress(int n, const std::string& stage, double best_L, double main_L) {
    if (!(best_L > 0.0 && best_L < 1e50)) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (main_L > 0.0) main_L_by_n_[n] = main_L;

    auto bit = best_L_by_n_.find(n);
    if (bit == best_L_by_n_.end() || bit->second <= 0 || best_L < bit->second) {
        best_L_by_n_[n] = best_L;
    }
    double eff = best_L_by_n_[n];

    if (active_n_ == n) {
        active_worker_L_ = (active_worker_L_ > 0.0) ? std::min(active_worker_L_, best_L) : best_L;
        if (main_L > 0.0) active_main_L_ = main_L;
    }
    for (auto& r : recent_) {
        if (r.n == n && r.stage == stage && r.running) {
            r.worker_best_L = (r.worker_best_L > 0.0) ? std::min(r.worker_best_L, best_L) : eff;
            if (main_L > 0.0) r.main_best_L = main_L;
            break;
        }
    }
}

void WorkerTelemetry::on_job_finished(
    int n,
    const std::string& stage,
    double best_L,
    double main_L,
    int attempts,
    double /*wall_sec*/,
    int new_wins) {
    auto now = std::chrono::steady_clock::now();
    int local_eval_cnt = 0;
    {
        std::lock_guard<std::mutex> rlk(g_rate_mu);
        auto& q = g_rate_windows[this];
        q.push_back({now, std::max(1, attempts)});
        while (!q.empty() && std::chrono::duration<double>(now - q.front().tp).count() > 12.0) {
            q.pop_front();
        }
        auto& ens = g_local_eval_ns[this];
        ens.insert(n);
        local_eval_cnt = static_cast<int>(ens.size());
    }

    std::lock_guard<std::mutex> lk(mu_);
    ++jobs_done_;
    if (new_wins > 0) wins_count_ += new_wins;
    if (local_eval_cnt > evaluated_targets_) {
        evaluated_targets_ = local_eval_cnt;
        if (total_targets_ < evaluated_targets_) total_targets_ = evaluated_targets_;
    }
    if (main_L > 0.0) main_L_by_n_[n] = main_L;

    double disp_L = (best_L > 0.0 && best_L < 1e50) ? best_L : 0.0;
    if (disp_L > 0.0) {
        auto bit = best_L_by_n_.find(n);
        if (bit == best_L_by_n_.end() || bit->second <= 0 || disp_L < bit->second) {
            best_L_by_n_[n] = disp_L;
        }
    }
    disp_L = best_L_by_n_[n];
    if (active_n_ == n && active_stage_ == stage) {
        if (disp_L > 0.0) active_worker_L_ = disp_L;
        if (main_L > 0.0) active_main_L_ = main_L;
    }

    bool updated = false;
    for (auto& r : recent_) {
        if (r.n == n && r.stage == stage && r.running) {
            r.running = false;
            if (disp_L > 0.0) r.worker_best_L = disp_L;
            if (main_L > 0.0) r.main_best_L = main_L;
            updated = true;
            break;
        }
    }
    if (!updated) {
        // Deduplicate older completed row for exact same (n, stage) to keep table fresh
        for (auto it = recent_.begin(); it != recent_.end(); ++it) {
            if (!it->running && it->n == n && it->stage == stage) {
                recent_.erase(it);
                break;
            }
        }
        RecentTargetEntry row;
        row.n = n;
        row.stage = stage;
        row.running = false;
        row.worker_best_L = disp_L;
        row.main_best_L = (main_L > 0.0) ? main_L : main_L_by_n_[n];
        recent_.insert(recent_.begin(), std::move(row));
        if (recent_.size() > 30) recent_.resize(30);
    }
}

void WorkerTelemetry::on_job_aborted(int n, const std::string& stage) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = recent_.begin(); it != recent_.end(); ++it) {
        if (it->n == n && it->stage == stage && it->running) {
            recent_.erase(it);
            break;
        }
    }
}

void WorkerTelemetry::update_gpu_stats(int util_pct, double vram_gb) {
    std::lock_guard<std::mutex> lk(mu_);
    gpu_util_pct_ = util_pct;
    gpu_vram_gb_ = vram_gb;
}

const char* worker_link_label(WorkerLink link) {
    switch (link) {
    case WorkerLink::CacheReady: return "Offline cache ready";
    case WorkerLink::Offline: return "Offline - cached CPU work";
    case WorkerLink::Waiting: return "Offline - waiting for network";
    case WorkerLink::Syncing: return "Syncing saved work";
    case WorkerLink::SyncError: return "Sync failed - retrying";
    default: return "Online";
    }
}

void WorkerTelemetry::initialize_session(const JsonValue& st, bool deferred_update) {
    admin_ = st["role"].as_string() == "admin";
    deferred_update_ = deferred_update;
    set_link(st["offline_start"].as_bool() ? WorkerLink::Offline : WorkerLink::Online);
    apply_server_stats(st);
}

void WorkerTelemetry::apply_server_stats(const JsonValue& st) {
    if (!st.is_object()) return;
    std::lock_guard<std::mutex> lk(mu_);

    if (st.contains("baseline") && st["baseline"].is_object()) {
        double bs = st["baseline"]["score"].as_double(0.0);
        if (bs > 0.1) main_score_ = bs;
    }

    if (st.contains("queues") && st["queues"].is_object()) {
        int tt = static_cast<int>(st["queues"]["total_targets"].as_int(0));
        if (tt > 0) total_targets_ = std::max(total_targets_, tt);
    }

    if (st.contains("sweep_summary") && st["sweep_summary"].is_object()) {
        const auto& sw = st["sweep_summary"];
        int tt = static_cast<int>(sw["total_targets"].as_int(0));
        int ev = static_cast<int>(sw["evaluated_targets"].as_int(0));
        int ties = static_cast<int>(sw["exact_ties"].as_int(0));
        int wins = static_cast<int>(sw["non_dust_wins"].as_int(0));
        double delta = sw["targets_score_delta"].as_double(0.0);
        if (tt > 0) total_targets_ = tt;
        if (ev > 0) evaluated_targets_ = ev;
        ties_count_ = ties;
        wins_count_ = wins;
        current_score_ = main_score_ + delta;
    }

    if (st.contains("closest_to_main") && st["closest_to_main"].is_array()) {
        const auto& arr = st["closest_to_main"].arr_val;

        for (const auto& item : arr) {
            int n = static_cast<int>(item["n"].as_int(0));
            double bL = item["best_L"].as_double(0.0);
            double mL = item["main_L"].as_double(0.0);
            if (n <= 0 || bL <= 0.0) continue;
            if (mL > 0.0) main_L_by_n_[n] = mL;
            server_L_by_n_[n] = bL;
        }
    }
}

TelemetrySnapshot WorkerTelemetry::snapshot() const {
    auto now = std::chrono::steady_clock::now();
    double rate = 0.0;
    if (!paused_.load()) {
        std::lock_guard<std::mutex> rlk(g_rate_mu);
        auto it = g_rate_windows.find(this);
        if (it != g_rate_windows.end() && !it->second.empty()) {
            auto& q = it->second;
            while (!q.empty() && std::chrono::duration<double>(now - q.front().tp).count() > 12.0) {
                q.pop_front();
            }
            if (!q.empty()) {
                long long sum_att = 0;
                for (const auto& s : q) sum_att += s.attempts;
                double span = std::chrono::duration<double>(now - q.front().tp).count();
                span = std::clamp(span, 1.0, 12.0);
                rate = static_cast<double>(sum_att) / span;
            }
        }
    }

    std::lock_guard<std::mutex> lk(mu_);
    TelemetrySnapshot out;
    out.link = link_.load();
    out.paused = paused_.load();
    out.uptime_sec = std::max(0.0, std::chrono::duration<double>(now - started_tp_).count());
    out.current_score = current_score_;
    out.main_score = main_score_;
    out.wins_count = wins_count_;
    out.ties_count = ties_count_;
    out.evaluated_targets = evaluated_targets_;
    out.total_targets = total_targets_;
    out.active_n = active_n_;
    out.active_stage = active_stage_;
    out.active_worker_L = active_worker_L_;
    out.active_main_L = active_main_L_;
    out.throughput_per_sec = rate;
    out.jobs_done = jobs_done_;
    out.cpu_threads = target_cpu_threads_.load();
    out.max_cpu_threads = max_cpu_threads_;
    out.role_label = role_label_;
    out.has_gpu = has_gpu_;
    out.gpu_device_id = gpu_device_id_;
    out.gpu_util_pct = gpu_util_pct_;
    out.gpu_vram_gb = gpu_vram_gb_;
    out.recent = recent_;
    auto server = [&](int n) {
        auto it = server_L_by_n_.find(n);
        return it == server_L_by_n_.end() ? 0.0 : it->second;
    };
    out.active_server_L = server(active_n_);
    for (auto& row : out.recent) row.server_best_L = server(row.n);
    return out;
}

#ifdef _WIN32

// =============================================================================
// Windows DPAPI Local Token Store
// =============================================================================
std::filesystem::path default_dpapi_token_path() {
    // Isolate credentials and settings for a separate GUI profile.
    const char* profile = std::getenv("FAMILYFORGE_GUI_PROFILE");
    if (profile && *profile) return std::filesystem::path(profile) / L"worker_token.dpapi";
    wchar_t* appdata = nullptr;
    std::filesystem::path base;
    if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_LocalAppData, 0, nullptr, &appdata)) && appdata) {
        base = std::filesystem::path(appdata) / L"FamilyForge";
        CoTaskMemFree(appdata);
    } else {
        const char* env_la = std::getenv("LOCALAPPDATA");
        base = env_la ? (std::filesystem::path(env_la) / "FamilyForge")
                      : (std::filesystem::temp_directory_path() / "FamilyForge");
    }
    return base / "worker_token.dpapi";
}

bool dpapi_save_token(const std::string& token, const std::filesystem::path& custom_path) {
    if (token.empty()) return false;
    std::filesystem::path p = custom_path.empty() ? default_dpapi_token_path() : custom_path;
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);

    DATA_BLOB in_blob = {};
    in_blob.pbData = reinterpret_cast<BYTE*>(const_cast<char*>(token.data()));
    in_blob.cbData = static_cast<DWORD>(token.size());

    DATA_BLOB out_blob = {};
    if (!CryptProtectData(&in_blob, L"FamilyForgeWorkerToken", nullptr, nullptr, nullptr,
                          CRYPTPROTECT_UI_FORBIDDEN, &out_blob)) {
        return false;
    }

    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    bool ok = false;
    if (f.is_open()) {
        f.write(reinterpret_cast<const char*>(out_blob.pbData), static_cast<std::streamsize>(out_blob.cbData));
        ok = f.good();
        f.close();
    }
    if (out_blob.pbData) {
        SecureZeroMemory(out_blob.pbData, out_blob.cbData);
        LocalFree(out_blob.pbData);
    }
    return ok;
}

std::string dpapi_load_token(const std::filesystem::path& custom_path) {
    std::filesystem::path p = custom_path.empty() ? default_dpapi_token_path() : custom_path;
    std::error_code ec;
    if (!std::filesystem::exists(p, ec)) return "";

    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f.is_open()) return "";
    auto sz = f.tellg();
    if (sz <= 0 || sz > 65536) return "";
    f.seekg(0, std::ios::beg);
    std::vector<BYTE> enc(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(enc.data()), sz)) return "";

    DATA_BLOB in_blob = { static_cast<DWORD>(enc.size()), enc.data() };
    DATA_BLOB out_blob = {};
    if (!CryptUnprotectData(&in_blob, nullptr, nullptr, nullptr, nullptr,
                            CRYPTPROTECT_UI_FORBIDDEN, &out_blob)) {
        return "";
    }
    std::string tok(reinterpret_cast<const char*>(out_blob.pbData), out_blob.cbData);
    SecureZeroMemory(out_blob.pbData, out_blob.cbData);
    LocalFree(out_blob.pbData);
    return tok;
}

void dpapi_clear_token(const std::filesystem::path& custom_path) {
    std::filesystem::path p = custom_path.empty() ? default_dpapi_token_path() : custom_path;
    std::error_code ec;
    std::filesystem::remove(p, ec);
}

std::filesystem::path default_ui_settings_path() {
    return default_dpapi_token_path().parent_path() / "ui_settings.json";
}

SavedUiSettings load_ui_settings(const std::filesystem::path& custom_path) {
    SavedUiSettings out;
    std::filesystem::path p = custom_path.empty() ? default_ui_settings_path() : custom_path;
    std::error_code ec;
    if (!std::filesystem::exists(p, ec)) return out;
    std::ifstream f(p, std::ios::binary);
    if (!f.is_open()) return out;
    std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    try {
        JsonValue j = JsonValue::parse(raw);
        if (!j.is_object()) return out;
        out.server_url = j["server_url"].as_string();
        out.role = j["role"].as_string();
        out.cpu_workers = static_cast<int>(j["cpu_workers"].as_int(-1));
        out.checkpoint_dir = j["checkpoint_dir"].as_string();
        out.worker_id = j["worker_id"].as_string();
        out.device_str = j["device_str"].as_string();
        out.merged_csv = j["merged_csv"].as_string();
        out.families_csv = j["families_csv"].as_string();
        out.batch_size = static_cast<int>(j["batch_size"].as_int(0));
        out.lease_ttl_sec = static_cast<int>(j["lease_ttl_sec"].as_int(0));
        out.cpu_close_budget_sec = j["cpu_close_budget_sec"].as_double(0.0);
    } catch (...) {}
    return out;
}

bool save_ui_settings(const SavedUiSettings& cfg, const std::filesystem::path& custom_path) {
    std::filesystem::path p = custom_path.empty() ? default_ui_settings_path() : custom_path;
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
    JsonValue j = JsonValue::object();
    j["server_url"] = cfg.server_url;
    j["role"] = cfg.role;
    j["cpu_workers"] = cfg.cpu_workers;
    j["checkpoint_dir"] = cfg.checkpoint_dir;
    j["worker_id"] = cfg.worker_id;
    j["device_str"] = cfg.device_str;
    j["merged_csv"] = cfg.merged_csv;
    j["families_csv"] = cfg.families_csv;
    j["batch_size"] = cfg.batch_size;
    j["lease_ttl_sec"] = cfg.lease_ttl_sec;
    j["cpu_close_budget_sec"] = cfg.cpu_close_budget_sec;
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) return false;
    std::string dumped = j.dump();
    f.write(dumped.data(), static_cast<std::streamsize>(dumped.size()));
    return f.good();
}

// =============================================================================
// Win32 Helpers & Standard System Fonts
// =============================================================================
namespace {

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return L"";
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return L"";
    std::wstring out(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
    return out;
}

std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return "";
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return "";
    std::string out(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), out.data(), n, nullptr, nullptr);
    return out;
}

std::string trim_ascii(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

struct UiFonts {
    HFONT normal = nullptr;
    HFONT bold   = nullptr;
    HFONT title  = nullptr;
    HFONT mono   = nullptr;
    int dpi = 96;

    int S(int px) const { return MulDiv(px, dpi, 96); }

    void init(int d) {
        dpi = (d > 0) ? d : 96;
        NONCLIENTMETRICSW ncm = {};
        ncm.cbSize = sizeof(ncm);
        SystemParametersInfoW(SPI_GETNONCLIENTMETRICS, sizeof(ncm), &ncm, 0);

        LOGFONTW lf = ncm.lfMessageFont;
        lf.lfHeight = -MulDiv(9, dpi, 72);
        lf.lfWeight = FW_NORMAL;
        normal = CreateFontIndirectW(&lf);

        LOGFONTW lfb = lf;
        lfb.lfWeight = FW_SEMIBOLD;
        bold = CreateFontIndirectW(&lfb);

        LOGFONTW lft = lf;
        lft.lfHeight = -MulDiv(13, dpi, 72);
        lft.lfWeight = FW_BOLD;
        title = CreateFontIndirectW(&lft);

        LOGFONTW lfm = {};
        lfm.lfHeight = -MulDiv(9, dpi, 72);
        lfm.lfWeight = FW_NORMAL;
        lfm.lfCharSet = DEFAULT_CHARSET;
        lfm.lfQuality = CLEARTYPE_QUALITY;
        wcscpy_s(lfm.lfFaceName, L"Consolas");
        mono = CreateFontIndirectW(&lfm);
    }

    void destroy() {
        if (normal) { DeleteObject(normal); normal = nullptr; }
        if (bold)   { DeleteObject(bold);   bold = nullptr; }
        if (title)  { DeleteObject(title);  title = nullptr; }
        if (mono)   { DeleteObject(mono);   mono = nullptr; }
    }
};

void set_ctrl_font(HWND h, HFONT f) {
    if (h && f) SendMessageW(h, WM_SETFONT, reinterpret_cast<WPARAM>(f), TRUE);
}

void set_text_if_changed(HWND h, std::wstring& cache, const std::wstring& next) {
    if (h && cache != next) {
        cache = next;
        SetWindowTextW(h, next.c_str());
    }
}

void set_progress_permille(HWND hProg, int& cached, int permille) {
    permille = std::clamp(permille, 0, 1000);
    if (!hProg || cached == permille) return;
    cached = permille;
    if (permille < 1000) {
        SendMessageW(hProg, PBM_SETPOS, permille + 1, 0);
        SendMessageW(hProg, PBM_SETPOS, permille, 0);
    } else {
        SendMessageW(hProg, PBM_SETPOS, 1000, 0);
    }
}

HWND create_centered_dialog_window(
    HINSTANCE hInst,
    const wchar_t* cls_name,
    const wchar_t* title,
    const UiFonts& F,
    int clientW,
    int clientH,
    void* user_ptr) {
    DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    DWORD exStyle = 0;
    RECT rc = {0, 0, F.S(clientW), F.S(clientH)};
    AdjustWindowRectEx(&rc, style, FALSE, exStyle);
    int w = rc.right - rc.left;
    int h = rc.bottom - rc.top;

    RECT wa = {0, 0, 1280, 720};
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &wa, 0);
    int x = static_cast<int>(wa.left) + std::max<int>(20, (static_cast<int>(wa.right - wa.left) - w) / 2);
    int y = static_cast<int>(wa.top) + std::max<int>(20, (static_cast<int>(wa.bottom - wa.top) - h) / 2);

    return CreateWindowExW(exStyle, cls_name, title, style, x, y, w, h, nullptr, nullptr, hInst, user_ptr);
}

HWND add_child_ctrl(
    HWND parent,
    const UiFonts& F,
    const wchar_t* cls,
    const wchar_t* text,
    DWORD style,
    int x, int y, int w, int h,
    HFONT font,
    int ctrl_id = 0,
    DWORD exStyle = 0) {
    HWND c = CreateWindowExW(
        exStyle, cls, text, WS_CHILD | WS_VISIBLE | style,
        F.S(x), F.S(y), F.S(w), F.S(h),
        parent,
        ctrl_id ? reinterpret_cast<HMENU>(static_cast<INT_PTR>(ctrl_id)) : nullptr,
        GetModuleHandleW(nullptr),
        nullptr);
    set_ctrl_font(c, font);
    return c;
}

// =============================================================================
// 1. Simple Plain Windows Token Login Screen ("Just a token field and a button")
// =============================================================================
constexpr int IDC_LOGIN_EDIT = 1001;
constexpr int IDC_LOGIN_BTN  = IDOK;

struct LoginDialogCtx {
    const Win32UiAppHooks* hooks = nullptr;
    const UiFonts* fonts = nullptr;
    HWND hwnd = nullptr;
    HWND hEdit = nullptr;
    HWND hBtn = nullptr;
    HWND hStatus = nullptr;
    std::string accepted_token;
    JsonValue initial_stats;
    bool done = false;
    bool accepted = false;
};

LRESULT CALLBACK LoginWndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    auto* ctx = reinterpret_cast<LoginDialogCtx*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    switch (msg) {
        case WM_NCCREATE: {
            auto* cs = reinterpret_cast<CREATESTRUCTW*>(lp);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
            return DefWindowProcW(hwnd, msg, wp, lp);
        }
        case WM_CTLCOLORSTATIC: {
            HDC hdc = reinterpret_cast<HDC>(wp);
            SetBkMode(hdc, TRANSPARENT);
            SetTextColor(hdc, GetSysColor(COLOR_WINDOWTEXT));
            return reinterpret_cast<LRESULT>(GetSysColorBrush(COLOR_BTNFACE));
        }
        case WM_COMMAND: {
            if (ctx && LOWORD(wp) == IDC_LOGIN_BTN && HIWORD(wp) == BN_CLICKED) {
                int len = GetWindowTextLengthW(ctx->hEdit);
                std::wstring wbuf(static_cast<size_t>(std::max(0, len) + 1), L'\0');
                if (len > 0) GetWindowTextW(ctx->hEdit, wbuf.data(), len + 1);
                wbuf.resize(static_cast<size_t>(std::max(0, len)));
                std::string tok = trim_ascii(wide_to_utf8(wbuf));
                if (!wbuf.empty()) SecureZeroMemory(wbuf.data(), wbuf.size() * sizeof(wchar_t));

                if (tok.empty()) {
                    SetWindowTextW(ctx->hStatus, L"Paste worker token to connect.");
                    SetFocus(ctx->hEdit);
                    return 0;
                }

                SetWindowTextW(ctx->hStatus, L"Connecting...");
                EnableWindow(ctx->hBtn, FALSE);
                UpdateWindow(hwnd);

                JsonValue init_st;
                std::string err = ctx->hooks->verify_token ? ctx->hooks->verify_token(tok, &init_st) : "";
                if (!err.empty()) {
                    EnableWindow(ctx->hBtn, TRUE);
                    std::wstring werr = utf8_to_wide(err);
                    SetWindowTextW(ctx->hStatus, werr.c_str());
                    SetFocus(ctx->hEdit);
                    SendMessageW(ctx->hEdit, EM_SETSEL, 0, -1);
                    return 0;
                }

                dpapi_save_token(tok);
                ctx->accepted_token = std::move(tok);
                ctx->initial_stats = std::move(init_st);
                ctx->accepted = true;
                ctx->done = true;
                DestroyWindow(hwnd);
                return 0;
            }
            break;
        }
        case WM_CLOSE: {
            if (ctx) {
                ctx->accepted = false;
                ctx->done = true;
            }
            DestroyWindow(hwnd);
            return 0;
        }
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

bool run_token_login_window(HINSTANCE hInst, const UiFonts& F, const Win32UiAppHooks& hooks, std::string& out_token, JsonValue& out_stats) {
    LoginDialogCtx ctx;
    ctx.hooks = &hooks;
    ctx.fonts = &F;

    HWND hwnd = create_centered_dialog_window(hInst, L"FFWorkerLoginWnd", L"FamilyForge Worker", F, 384, 114, &ctx);
    ctx.hwnd = hwnd;

    add_child_ctrl(hwnd, F, WC_STATICW, L"Worker Token:", 0, 16, 14, 140, 18, F.normal);
    ctx.hEdit = add_child_ctrl(hwnd, F, WC_EDITW, L"", WS_TABSTOP | ES_PASSWORD | ES_AUTOHSCROLL,
                               16, 35, 352, 24, F.normal, IDC_LOGIN_EDIT, WS_EX_CLIENTEDGE);
    ctx.hStatus = add_child_ctrl(hwnd, F, WC_STATICW, L"", 0, 16, 74, 242, 18, F.normal);
    ctx.hBtn = add_child_ctrl(hwnd, F, WC_BUTTONW, L"Connect", WS_TABSTOP | BS_DEFPUSHBUTTON,
                              268, 68, 100, 28, F.normal, IDC_LOGIN_BTN);

    ShowWindow(hwnd, SW_SHOW);
    UpdateWindow(hwnd);
    SetFocus(ctx.hEdit);

    MSG msg;
    while (!ctx.done && GetMessageW(&msg, nullptr, 0, 0) > 0) {
        if (!IsWindow(hwnd) || !IsDialogMessageW(hwnd, &msg)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    if (ctx.accepted) {
        out_token = std::move(ctx.accepted_token);
        out_stats = std::move(ctx.initial_stats);
        return true;
    }
    return false;
}

// =============================================================================
// 2. Main Worker Window (Layout 1 Stacked GroupBoxes + Recent Targets ListView)
// =============================================================================
constexpr int IDC_BTN_TOGGLE = 2001;
constexpr int IDC_BTN_LOGOUT = 2002;
constexpr int IDC_SLIDER_CPU = 2003;
constexpr UINT_PTR IDT_UI_REFRESH = 1;

struct MainWindowCtx {
    const Win32UiAppHooks* hooks = nullptr;
    const UiFonts* fonts = nullptr;
    WorkerTelemetry* telemetry = nullptr;

    HWND hwnd = nullptr;
    HWND hScoreVal = nullptr;
    HWND hMainRef = nullptr;
    HWND hProgText = nullptr;
    HWND hProgBar = nullptr;

    HWND hActiveTarget = nullptr;
    HWND hWorkerBestL = nullptr;
    HWND hMainBestL = nullptr;
    HWND hGapText = nullptr, hServerGap = nullptr;

    HWND hThroughput = nullptr;
    HWND hGpuUsage = nullptr;
    HWND hJobsDone = nullptr;
    HWND hCpuRole = nullptr;
    HWND hCpuSlider = nullptr;
    HWND hCpuSliderVal = nullptr;

    HWND hListView = nullptr;
    HWND hStatusText = nullptr;
    HWND hBtnLogout = nullptr;
    HWND hBtnToggle = nullptr;

    // Cached strings to guarantee zero-flicker SetWindowTextW updates
    std::wstring cScoreVal, cMainRef, cProgText;
    std::wstring cActiveTarget, cWorkerBestL, cMainBestL, cGapText, cServerGap;
    std::wstring cThroughput, cGpuUsage, cJobsDone, cCpuRole, cCpuSliderVal;
    std::wstring cStatusText, cBtnToggle;
    int cProgPermille = -1;
    std::vector<std::vector<std::wstring>> cRows;

    int tick_counter = 0;
    std::wstring cached_gpu_str = L"Checking...";
    bool window_closed = false;
    bool resume_after_update = false;
};

std::wstring format_int_commas(long long v) {
    std::wstring s = std::to_wstring(std::abs(v));
    std::wstring out;
    int cnt = 0;
    for (int i = static_cast<int>(s.size()) - 1; i >= 0; --i) {
        if (cnt > 0 && (cnt % 3) == 0) out.push_back(L',');
        out.push_back(s[static_cast<size_t>(i)]);
        ++cnt;
    }
    if (v < 0) out.push_back(L'-');
    std::reverse(out.begin(), out.end());
    return out;
}

std::wstring format_hms(double sec) {
    long long s = std::max(0LL, static_cast<long long>(sec));
    long long hh = s / 3600;
    long long mm = (s % 3600) / 60;
    long long ss = s % 60;
    wchar_t buf[64];
    swprintf_s(buf, L"%02lld:%02lld:%02lld", hh, mm, ss);
    return buf;
}

std::wstring format_gap_mm(double worker_L, double main_L, bool compact = false) {
    if (!(worker_L > 0.0 && main_L > 0.0)) return compact ? L"—" : L"Gap: —";
    double gap_mm = (worker_L - main_L) * 1000.0;
    wchar_t buf[64];
    if (std::abs(gap_mm) < 0.00001) {
        return compact ? L"0.00000 (tie)" : L"Gap: 0.00000 mm (tie)";
    }
    if (compact) {
        swprintf_s(buf, L"%+.5f mm", gap_mm);
    } else {
        swprintf_s(buf, L"Gap: %+.5f mm", gap_mm);
    }
    return buf;
}

void refresh_main_window(MainWindowCtx& ctx) {
    if (!ctx.telemetry || !ctx.hwnd) return;
    TelemetrySnapshot snap = ctx.telemetry->snapshot();

    wchar_t buf[256];

    // 1. Score & Progress
    swprintf_s(buf, L"%.8f", snap.current_score);
    set_text_if_changed(ctx.hScoreVal, ctx.cScoreVal, buf);

    swprintf_s(buf, L"Main: %.8f (%d wins, %d ties)", snap.main_score, snap.wins_count, snap.ties_count);
    set_text_if_changed(ctx.hMainRef, ctx.cMainRef, buf);

    int tot = std::max(0, snap.total_targets);
    int ev  = std::clamp(snap.evaluated_targets, 0, std::max(tot, snap.evaluated_targets));
    double pct = (tot > 0) ? (100.0 * static_cast<double>(ev) / static_cast<double>(tot)) : 0.0;
    swprintf_s(buf, L"%d / %d targets evaluated (%.1f%%)", ev, tot, pct);
    set_text_if_changed(ctx.hProgText, ctx.cProgText, buf);
    set_progress_permille(ctx.hProgBar, ctx.cProgPermille, static_cast<int>(std::llround(pct * 10.0)));

    // 2. Current Target
    if (snap.link == WorkerLink::Offline || snap.link == WorkerLink::Waiting ||
        snap.link == WorkerLink::Syncing || snap.link == WorkerLink::SyncError) {
        swprintf_s(buf, L"%s", utf8_to_wide(worker_link_label(snap.link)).c_str());
    } else if (snap.paused) {
        if (snap.active_n > 0) {
            swprintf_s(buf, L"n = %d   (Paused)", snap.active_n);
        } else {
            swprintf_s(buf, L"Paused");
        }
    } else if (snap.active_n > 0) {
        std::wstring wst = utf8_to_wide(snap.active_stage.empty() ? "working" : snap.active_stage);
        swprintf_s(buf, L"n = %d   (Stage: %s)", snap.active_n, wst.c_str());
    } else {
        swprintf_s(buf, L"Waiting for job lease...");
    }
    set_text_if_changed(ctx.hActiveTarget, ctx.cActiveTarget, buf);

    if (snap.active_worker_L > 0.0) {
        swprintf_s(buf, L"%.8f", snap.active_worker_L);
        set_text_if_changed(ctx.hWorkerBestL, ctx.cWorkerBestL, buf);
    } else {
        set_text_if_changed(ctx.hWorkerBestL, ctx.cWorkerBestL, L"—");
    }

    if (snap.active_main_L > 0.0) {
        swprintf_s(buf, L"%.8f", snap.active_main_L);
        set_text_if_changed(ctx.hMainBestL, ctx.cMainBestL, buf);
    } else {
        set_text_if_changed(ctx.hMainBestL, ctx.cMainBestL, L"—");
    }

    set_text_if_changed(ctx.hGapText, ctx.cGapText, L"Gap vs Main   " + format_gap_mm(snap.active_worker_L, snap.active_main_L, true));
    set_text_if_changed(ctx.hServerGap, ctx.cServerGap, L"Gap vs Server Best   " +
                        format_gap_mm(snap.active_worker_L, snap.active_server_L, true));

    // 3. Worker Statistics
    if (snap.paused) {
        set_text_if_changed(ctx.hThroughput, ctx.cThroughput, L"0 layouts/s (paused)");
    } else {
        long long r_int = static_cast<long long>(std::llround(snap.throughput_per_sec));
        std::wstring r_str = format_int_commas(r_int) + L" layouts/s";
        set_text_if_changed(ctx.hThroughput, ctx.cThroughput, r_str);
    }

    if ((ctx.tick_counter++ % 4) == 0) {
        if (!snap.has_gpu) {
            ctx.cached_gpu_str = L"CPU-only mode";
        } else if (snap.paused) {
            ctx.cached_gpu_str = L"Idle (CUDA)";
        } else if (snap.gpu_util_pct >= 0 && snap.gpu_vram_gb > 0.0) {
            swprintf_s(buf, L"%d%% (%.1f GB)", snap.gpu_util_pct, snap.gpu_vram_gb);
            ctx.cached_gpu_str = buf;
        } else {
            ctx.cached_gpu_str = L"Active (CUDA)";
        }
    }
    set_text_if_changed(ctx.hGpuUsage, ctx.cGpuUsage, ctx.cached_gpu_str);

    std::wstring jobs_str = format_int_commas(snap.jobs_done) + L" leases";
    set_text_if_changed(ctx.hJobsDone, ctx.cJobsDone, jobs_str);

    std::wstring wrole = utf8_to_wide(snap.role_label);
    set_text_if_changed(ctx.hCpuRole, ctx.cCpuRole, wrole);

    if (ctx.hooks && !ctx.hooks->cpu_slider_enabled) {
        set_text_if_changed(ctx.hCpuSliderVal, ctx.cCpuSliderVal, L"0 (GPU-only)");
    } else {
        swprintf_s(buf, L"%d / %d", snap.cpu_threads, snap.max_cpu_threads);
        set_text_if_changed(ctx.hCpuSliderVal, ctx.cCpuSliderVal, buf);
    }

    // 4. Recent Targets ListView (Layout 3 table underneath stacked groups)
    std::vector<std::vector<std::wstring>> nextRows;
    size_t maxR = std::min<size_t>(16, snap.recent.size());
    nextRows.reserve(maxR);
    for (size_t i = 0; i < maxR; ++i) {
        const auto& r = snap.recent[i];
        std::vector<std::wstring> cols(6);
        swprintf_s(buf, L"n = %d", r.n);
        cols[0] = buf;

        std::wstring wst = utf8_to_wide(r.stage);
        if (r.running) {
            cols[1] = snap.paused ? (L"Paused (" + wst + L")") : (L"Running (" + wst + L")");
        } else {
            cols[1] = L"Done (" + wst + L")";
        }

        if (r.worker_best_L > 0.0) {
            swprintf_s(buf, L"%.8f", r.worker_best_L);
            cols[2] = buf;
        } else {
            cols[2] = L"...";
        }

        if (r.main_best_L > 0.0) {
            swprintf_s(buf, L"%.8f", r.main_best_L);
            cols[3] = buf;
        } else {
            cols[3] = L"—";
        }

        cols[4] = (r.worker_best_L > 0.0 && r.main_best_L > 0.0)
            ? format_gap_mm(r.worker_best_L, r.main_best_L, true)
            : L"...";
        cols[5] = format_gap_mm(r.worker_best_L, r.server_best_L, true);
        nextRows.push_back(std::move(cols));
    }

    if (nextRows != ctx.cRows) {
        SendMessageW(ctx.hListView, WM_SETREDRAW, FALSE, 0);
        int curCount = ListView_GetItemCount(ctx.hListView);
        int newCount = static_cast<int>(nextRows.size());
        while (curCount > newCount) {
            ListView_DeleteItem(ctx.hListView, curCount - 1);
            --curCount;
        }
        for (int r = 0; r < newCount; ++r) {
            if (r >= curCount) {
                LVITEMW it = {};
                it.mask = LVIF_TEXT;
                it.iItem = r;
                it.pszText = const_cast<wchar_t*>(nextRows[static_cast<size_t>(r)][0].c_str());
                ListView_InsertItem(ctx.hListView, &it);
                for (int c = 1; c < 6; ++c) {
                    ListView_SetItemText(ctx.hListView, r, c,
                        const_cast<wchar_t*>(nextRows[static_cast<size_t>(r)][static_cast<size_t>(c)].c_str()));
                }
            } else {
                for (int c = 0; c < 6; ++c) {
                    if (r >= static_cast<int>(ctx.cRows.size()) ||
                        ctx.cRows[static_cast<size_t>(r)][static_cast<size_t>(c)] != nextRows[static_cast<size_t>(r)][static_cast<size_t>(c)]) {
                        ListView_SetItemText(ctx.hListView, r, c,
                            const_cast<wchar_t*>(nextRows[static_cast<size_t>(r)][static_cast<size_t>(c)].c_str()));
                    }
                }
            }
        }
        if (newCount > 0) {
            ListView_SetItemState(ctx.hListView, 0, LVIS_SELECTED, LVIS_SELECTED);
        }
        ctx.cRows = std::move(nextRows);
        SendMessageW(ctx.hListView, WM_SETREDRAW, TRUE, 0);
        InvalidateRect(ctx.hListView, nullptr, FALSE);
    }

    // 5. Bottom Status & Start/Stop Button
    std::wstring up = format_hms(snap.uptime_sec);
    std::wstring st_line;
    if (snap.link != WorkerLink::Online) {
        st_line = (snap.paused ? L"Stopped  |  " : L"") + utf8_to_wide(worker_link_label(snap.link));
        if (!snap.paused && snap.link == WorkerLink::CacheReady) st_line = L"Running  |  " + st_line;
    } else if (snap.paused) {
        st_line = (snap.jobs_done == 0)
            ? L"Status: Ready (Stopped) — click Start Worker"
            : (L"Status: Stopped (Paused)  (Uptime " + up + L")");
    } else {
        st_line = L"Status: Running  (Uptime " + up + L")";
    }
    set_text_if_changed(ctx.hStatusText, ctx.cStatusText, st_line);

    std::wstring btn_lbl = snap.paused ? L"Start Worker" : L"Stop Worker";
    set_text_if_changed(ctx.hBtnToggle, ctx.cBtnToggle, btn_lbl);
}

LRESULT CALLBACK MainWorkerWndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    auto* ctx = reinterpret_cast<MainWindowCtx*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    switch (msg) {
        case WM_NCCREATE: {
            auto* cs = reinterpret_cast<CREATESTRUCTW*>(lp);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
            return DefWindowProcW(hwnd, msg, wp, lp);
        }
        case WM_CTLCOLORSTATIC: {
            HDC hdc = reinterpret_cast<HDC>(wp);
            SetBkMode(hdc, TRANSPARENT);
            SetTextColor(hdc, GetSysColor(COLOR_WINDOWTEXT));
            return reinterpret_cast<LRESULT>(GetSysColorBrush(COLOR_BTNFACE));
        }
        case WM_TIMER: {
            if (ctx && wp == IDT_UI_REFRESH) {
                if (ctx->telemetry && ctx->telemetry->update_requested()) {
                    ctx->resume_after_update = !ctx->telemetry->is_paused();
                    SendMessageW(hwnd, WM_CLOSE, 0, 0);
                    return 0;
                }
                refresh_main_window(*ctx);
                return 0;
            }
            break;
        }
        case WM_HSCROLL: {
            if (ctx && ctx->telemetry && ctx->hCpuSlider &&
                reinterpret_cast<HWND>(lp) == ctx->hCpuSlider) {
                int pos = static_cast<int>(SendMessageW(ctx->hCpuSlider, TBM_GETPOS, 0, 0));
                int max_t = std::max(1, ctx->telemetry->max_cpu_threads());
                pos = std::clamp(pos, 1, max_t);
                ctx->telemetry->set_target_cpu_threads(pos);
                refresh_main_window(*ctx);
                WORD code = LOWORD(wp);
                if (code != TB_THUMBTRACK && ctx->hooks && ctx->hooks->on_cpu_threads_changed) {
                    ctx->hooks->on_cpu_threads_changed(pos);
                }
                return 0;
            }
            break;
        }
        case WM_COMMAND: {
            if (!ctx || !ctx->telemetry) break;
            if (LOWORD(wp) == IDC_BTN_TOGGLE && HIWORD(wp) == BN_CLICKED) {
                ctx->telemetry->set_paused(!ctx->telemetry->is_paused());
                refresh_main_window(*ctx);
                return 0;
            }
            if (LOWORD(wp) == IDC_BTN_LOGOUT && HIWORD(wp) == BN_CLICKED) {
                KillTimer(hwnd, IDT_UI_REFRESH);
                SetWindowTextW(ctx->hStatusText, L"Status: Logging out & releasing leases...");
                EnableWindow(ctx->hBtnToggle, FALSE);
                EnableWindow(ctx->hBtnLogout, FALSE);
                UpdateWindow(hwnd);
                dpapi_clear_token();
                ctx->telemetry->request_logout();
                ctx->window_closed = true;
                DestroyWindow(hwnd);
                return 0;
            }
            break;
        }
        case WM_CLOSE: {
            if (ctx && ctx->telemetry) {
                KillTimer(hwnd, IDT_UI_REFRESH);
                SetWindowTextW(ctx->hStatusText, L"Status: Stopping cleanly & releasing leases...");
                EnableWindow(ctx->hBtnToggle, FALSE);
                EnableWindow(ctx->hBtnLogout, FALSE);
                UpdateWindow(hwnd);
                ctx->telemetry->request_quit();
                ctx->window_closed = true;
            }
            DestroyWindow(hwnd);
            return 0;
        }
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

bool run_main_worker_window(
    HINSTANCE hInst,
    const UiFonts& F,
    Win32UiAppHooks& hooks,
    const std::string& token,
    const JsonValue& initial_stats) {
    auto telemetry = std::make_shared<WorkerTelemetry>();
    telemetry->configure_hardware(
        hooks.cpu_threads,
        hooks.max_cpu_threads,
        hooks.role_label,
        hooks.has_gpu,
        hooks.gpu_device_id,
        hooks.initial_main_score);
    if (!hooks.autostart) {
        telemetry->set_paused(true);
    }
    telemetry->initialize_session(initial_stats, hooks.deferred_update);

    MainWindowCtx ctx;
    ctx.hooks = &hooks;
    ctx.fonts = &F;
    ctx.telemetry = telemetry.get();

    HWND w = create_centered_dialog_window(hInst, L"FFWorkerMainWnd", L"FamilyForge Worker", F, 780, 582, &ctx);
    ctx.hwnd = w;

    // Group 1: Overall Score & Progress
    add_child_ctrl(w, F, WC_BUTTONW, L"Overall Score && Progress", BS_GROUPBOX, 12, 10, 756, 106, F.normal);
    add_child_ctrl(w, F, WC_STATICW, L"Current Score:", 0, 26, 33, 94, 20, F.normal);
    ctx.hScoreVal = add_child_ctrl(w, F, WC_STATICW, L"22.06121074", 0, 122, 29, 148, 24, F.title);
    ctx.hMainRef  = add_child_ctrl(w, F, WC_STATICW, L"Main: 22.06121074 (0 wins, 0 ties)", SS_RIGHT, 272, 34, 260, 18, F.normal);

    add_child_ctrl(w, F, WC_STATICW, L"Sweep Progress:", 0, 26, 62, 110, 18, F.normal);
    ctx.hProgText = add_child_ctrl(w, F, WC_STATICW, L"0 / 0 targets evaluated (0.0%)", SS_RIGHT, 210, 62, 322, 18, F.normal);
    ctx.hProgBar  = add_child_ctrl(w, F, PROGRESS_CLASSW, L"", PBS_SMOOTH, 26, 84, 508, 18, nullptr);
    SendMessageW(ctx.hProgBar, PBM_SETRANGE32, 0, 1000);

    // Group 2: Current Target
    add_child_ctrl(w, F, WC_BUTTONW, L"Current Target", BS_GROUPBOX, 12, 124, 756, 104, F.normal);
    add_child_ctrl(w, F, WC_STATICW, L"Active Packing:", 0, 26, 146, 100, 18, F.normal);
    ctx.hActiveTarget = add_child_ctrl(w, F, WC_STATICW, L"Connecting to server...", 0, 130, 146, 402, 18, F.bold);

    add_child_ctrl(w, F, WC_STATICW, L"Worker Best L:", 0, 26, 172, 100, 18, F.normal);
    ctx.hWorkerBestL = add_child_ctrl(w, F, WC_STATICW, L"—", 0, 130, 172, 150, 18, F.mono);
    ctx.hGapText     = add_child_ctrl(w, F, WC_STATICW, L"", SS_RIGHT, 370, 172, 382, 18, F.bold);
    ctx.hServerGap   = add_child_ctrl(w, F, WC_STATICW, L"", SS_RIGHT, 370, 196, 382, 18, F.bold);

    add_child_ctrl(w, F, WC_STATICW, L"Main Best L:", 0, 26, 196, 100, 18, F.normal);
    ctx.hMainBestL   = add_child_ctrl(w, F, WC_STATICW, L"—", 0, 130, 196, 150, 18, F.mono);

    // Group 3: Worker Statistics + Live CPU Threads Trackbar
    add_child_ctrl(w, F, WC_BUTTONW, L"Worker Statistics", BS_GROUPBOX, 12, 236, 756, 106, F.normal);
    add_child_ctrl(w, F, WC_STATICW, L"Throughput:", 0, 26, 258, 82, 18, F.normal);
    ctx.hThroughput = add_child_ctrl(w, F, WC_STATICW, L"0 layouts/s", 0, 110, 258, 165, 18, F.bold);
    add_child_ctrl(w, F, WC_STATICW, L"GPU Usage:", 0, 290, 258, 78, 18, F.normal);
    ctx.hGpuUsage   = add_child_ctrl(w, F, WC_STATICW, L"Checking...", 0, 372, 258, 160, 18, F.bold);

    add_child_ctrl(w, F, WC_STATICW, L"Jobs Done:", 0, 26, 282, 82, 18, F.normal);
    ctx.hJobsDone   = add_child_ctrl(w, F, WC_STATICW, L"0 leases", 0, 110, 282, 165, 18, F.normal);
    add_child_ctrl(w, F, WC_STATICW, L"Worker Role:", 0, 290, 282, 78, 18, F.normal);
    ctx.hCpuRole    = add_child_ctrl(w, F, WC_STATICW, L"—", 0, 372, 282, 160, 18, F.normal);

    add_child_ctrl(w, F, WC_STATICW, L"CPU Threads:", 0, 26, 310, 82, 18, F.normal);
    int max_t = std::max(1, hooks.max_cpu_threads);
    int init_t = std::clamp(hooks.cpu_threads > 0 ? hooks.cpu_threads : 1, 1, max_t);
    ctx.hCpuSlider = add_child_ctrl(
        w, F, TRACKBAR_CLASSW, L"",
        WS_TABSTOP | TBS_HORZ | TBS_AUTOTICKS,
        108, 305, 330, 26, nullptr, IDC_SLIDER_CPU);
    SendMessageW(ctx.hCpuSlider, TBM_SETRANGEMIN, FALSE, 1);
    SendMessageW(ctx.hCpuSlider, TBM_SETRANGEMAX, FALSE, max_t);
    SendMessageW(ctx.hCpuSlider, TBM_SETTICFREQ, std::max(1, max_t / 8), 0);
    SendMessageW(ctx.hCpuSlider, TBM_SETPAGESIZE, 0, std::max(1, max_t / 8));
    SendMessageW(ctx.hCpuSlider, TBM_SETPOS, TRUE, init_t);
    if (!hooks.cpu_slider_enabled) {
        EnableWindow(ctx.hCpuSlider, FALSE);
    }
    ctx.hCpuSliderVal = add_child_ctrl(w, F, WC_STATICW, L"1 / 1", SS_RIGHT, 442, 310, 90, 18, F.bold);

    // Group 4: Recent Targets (Layout 3 SysListView32 table underneath stacked GroupBoxes)
    add_child_ctrl(w, F, WC_BUTTONW, L"Recent Targets", BS_GROUPBOX, 12, 350, 756, 184, F.normal);
    ctx.hListView = add_child_ctrl(
        w, F, WC_LISTVIEWW, L"",
        LVS_REPORT | LVS_SINGLESEL | LVS_SHOWSELALWAYS | LVS_NOSORTHEADER,
        24, 372, 732, 150, F.normal, 0, WS_EX_CLIENTEDGE);
    ListView_SetExtendedListViewStyle(
        ctx.hListView,
        LVS_EX_FULLROWSELECT | LVS_EX_GRIDLINES | LVS_EX_DOUBLEBUFFER);

    struct ColSpec { const wchar_t* title; int width; int fmt; };
    ColSpec cols[] = {
        { L"Target",        62,  LVCFMT_LEFT  },
        { L"Stage / State", 178, LVCFMT_LEFT  },
        { L"Worker Best L", 104,  LVCFMT_RIGHT },
        { L"Main Best L",   104,  LVCFMT_RIGHT },
        { L"Gap vs Main",   116, LVCFMT_RIGHT },
        { L"Gap vs Server Best", 136, LVCFMT_RIGHT }
    };
    for (int i = 0; i < 6; ++i) {
        LVCOLUMNW col = {};
        col.mask = LVCF_TEXT | LVCF_WIDTH | LVCF_FMT | LVCF_SUBITEM;
        col.pszText = const_cast<wchar_t*>(cols[i].title);
        col.cx = F.S(cols[i].width);
        col.fmt = cols[i].fmt;
        col.iSubItem = i;
        ListView_InsertColumn(ctx.hListView, i, &col);
    }

    // Bottom status + Log Out + Stop/Start buttons
    ctx.hStatusText = add_child_ctrl(w, F, WC_STATICW, L"Status: Running  (Uptime 00:00:00)", 0, 14, 548, 314, 20, F.normal);
    ctx.hBtnLogout  = add_child_ctrl(w, F, WC_BUTTONW, L"Log Out", WS_TABSTOP | BS_PUSHBUTTON, 556, 542, 92, 28, F.normal, IDC_BTN_LOGOUT);
    ctx.hBtnToggle  = add_child_ctrl(w, F, WC_BUTTONW, L"Stop Worker", WS_TABSTOP | BS_DEFPUSHBUTTON, 656, 542, 112, 28, F.normal, IDC_BTN_TOGGLE);

    refresh_main_window(ctx);
    ShowWindow(w, SW_SHOW);
    UpdateWindow(w);
    SetTimer(w, IDT_UI_REFRESH, 250, nullptr);

    // Start live worker threads asynchronously
    std::function<void()> stop_and_join;
    if (hooks.start_worker_session) {
        stop_and_join = hooks.start_worker_session(token, telemetry);
    }

    MSG msg;
    while (!ctx.window_closed && GetMessageW(&msg, nullptr, 0, 0) > 0) {
        if (!IsWindow(w) || !IsDialogMessageW(w, &msg)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }

    telemetry->set_paused(false);
    const bool is_logout = telemetry->logout_requested();
    if (!is_logout) {
        telemetry->request_quit();
    }

    if (stop_and_join) {
        if (is_logout) {
            // Tear down previous session asynchronously so Login window opens immediately
            std::thread([telemetry, stop_fn = std::move(stop_and_join)]() mutable {
                stop_fn();
                std::lock_guard<std::mutex> rlk(g_rate_mu);
                g_rate_windows.erase(telemetry.get());
                g_local_eval_ns.erase(telemetry.get());
            }).detach();
        } else {
            stop_and_join();
            std::lock_guard<std::mutex> rlk(g_rate_mu);
            g_rate_windows.erase(telemetry.get());
            g_local_eval_ns.erase(telemetry.get());
        }
    }

    if (!is_logout && telemetry->update_requested() && hooks.on_update_required) {
        const bool current = hooks.on_update_required(ctx.resume_after_update);
        if (current && hooks.deferred_update) {
            hooks.deferred_update = false;
            hooks.autostart = ctx.resume_after_update;
            return true;
        }
    }
    return is_logout;
}

}  // namespace

int run_win32_worker_ui(const Win32UiAppHooks& initial_hooks) {
    auto hooks = initial_hooks;
    hooks.verify_token = [&](const std::string& token, JsonValue* stats) -> std::string {
        auto error = initial_hooks.verify_token(token, stats);
        if (error.empty() && hooks.deferred_update && !(*stats)["offline_start"].as_bool())
            return "Update check unavailable. Reconnect and reopen FamilyForge.";
        return error;
    };
    // Enforce single-instance per GUI profile directory so duplicate desktop workers cannot start accidentally,
    // while isolated test profiles (FAMILYFORGE_GUI_PROFILE) remain independent.
    std::wstring prof_dir = default_dpapi_token_path().parent_path().wstring();
    uint64_t fnv = 14695981039346656037ULL;
    for (wchar_t wc : prof_dir) {
        wchar_t lo = (wc >= L'A' && wc <= L'Z') ? static_cast<wchar_t>(wc + (L'a' - L'A')) : wc;
        if (lo == L'/') lo = L'\\';
        fnv ^= static_cast<uint64_t>(lo);
        fnv *= 1099511628211ULL;
    }
    wchar_t mutex_name[64] = {};
    swprintf_s(mutex_name, L"Local\\FamilyForgeV3Gui_%016llx", static_cast<unsigned long long>(fnv));
    HANDLE hSingleInstance = CreateMutexW(nullptr, FALSE, mutex_name);
    if (hSingleInstance && GetLastError() == ERROR_ALREADY_EXISTS) {
        const char* custom_prof = std::getenv("FAMILYFORGE_GUI_PROFILE");
        if (!custom_prof || !*custom_prof) {
            if (HWND hExisting = FindWindowW(L"FFWorkerMainWnd", nullptr)) {
                if (IsIconic(hExisting)) ShowWindow(hExisting, SW_RESTORE);
                SetForegroundWindow(hExisting);
            } else if (HWND hLogin = FindWindowW(L"FFWorkerLoginWnd", nullptr)) {
                if (IsIconic(hLogin)) ShowWindow(hLogin, SW_RESTORE);
                SetForegroundWindow(hLogin);
            }
        }
        std::fprintf(stderr, "[gui] Duplicate launch suppressed: another GUI worker is already running for this profile.\n");
        std::fflush(stderr);
        CloseHandle(hSingleInstance);
        return 0;
    }
    struct MutexGuard {
        HANDLE h = nullptr;
        ~MutexGuard() { if (h) CloseHandle(h); }
    } instance_guard{hSingleInstance};

    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    INITCOMMONCONTROLSEX icc = {
        sizeof(icc),
        ICC_STANDARD_CLASSES | ICC_PROGRESS_CLASS | ICC_LISTVIEW_CLASSES | ICC_BAR_CLASSES
    };
    InitCommonControlsEx(&icc);

    HINSTANCE hInst = GetModuleHandleW(nullptr);

    WNDCLASSEXW wcLogin = {};
    wcLogin.cbSize = sizeof(wcLogin);
    wcLogin.lpfnWndProc = LoginWndProc;
    wcLogin.hInstance = hInst;
    wcLogin.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wcLogin.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
    wcLogin.hIconSm = LoadIconW(nullptr, IDI_APPLICATION);
    wcLogin.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_BTNFACE + 1);
    wcLogin.lpszClassName = L"FFWorkerLoginWnd";
    RegisterClassExW(&wcLogin);

    WNDCLASSEXW wcMain = wcLogin;
    wcMain.lpfnWndProc = MainWorkerWndProc;
    wcMain.lpszClassName = L"FFWorkerMainWnd";
    RegisterClassExW(&wcMain);

    UiFonts F;
    F.init(static_cast<int>(GetDpiForSystem()));

    std::string active_tok = trim_ascii(hooks.initial_token);
    if (active_tok.empty()) {
        active_tok = trim_ascii(dpapi_load_token());
    }

    while (true) {
        JsonValue init_stats;
        bool token_ready = false;

        if (!active_tok.empty()) {
            std::string err = hooks.verify_token ? hooks.verify_token(active_tok, &init_stats) : "";
            if (err.empty()) {
                dpapi_save_token(active_tok);
                token_ready = true;
            } else {
                // Saved token was rejected or server unreachable -> fall back to login dialog
                if (err.find("401") != std::string::npos || err.find("Unauthorized") != std::string::npos ||
                    err.find("unauthorized") != std::string::npos) {
                    dpapi_clear_token();
                }
                active_tok.clear();
            }
        }

        if (!token_ready) {
            if (!run_token_login_window(hInst, F, hooks, active_tok, init_stats)) {
                break;  // User closed login window -> exit cleanly
            }
        }

        const bool deferred = hooks.deferred_update;
        bool logged_out = run_main_worker_window(hInst, F, hooks, active_tok, init_stats);
        if (deferred && !hooks.deferred_update) continue;  // Update check passed. Verify the same login again.
        SecureZeroMemory(active_tok.data(), active_tok.size());
        active_tok.clear();
        if (!logged_out) {
            break;  // Normal exit
        }
        // User clicked "Log Out" -> loop back to show simple token login window!
    }

    F.destroy();
    return 0;
}

#endif  // _WIN32

}  // namespace ff
