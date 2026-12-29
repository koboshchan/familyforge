#pragma once

#include "ff_families.hpp"
#include "ff_json.hpp"
#include "ff_v3_client.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace ff {

struct RecentTargetEntry {
    int n = 0;
    std::string stage;
    bool running = false;
    double worker_best_L = 0.0;
    double main_best_L = 0.0;
    double server_best_L = 0.0;
};

enum class WorkerLink { Online, CacheReady, Offline, Waiting, Syncing, SyncError };

const char* worker_link_label(WorkerLink link);

struct TelemetrySnapshot {
    WorkerLink link = WorkerLink::Online;
    bool paused = false;
    double uptime_sec = 0.0;

    double current_score = 22.06121074;
    double main_score = 22.06121074;
    int wins_count = 0;
    int ties_count = 0;

    int evaluated_targets = 0;
    int total_targets = 0;

    int active_n = 0;
    std::string active_stage;
    double active_worker_L = 0.0;
    double active_main_L = 0.0;
    double active_server_L = 0.0;

    double throughput_per_sec = 0.0;
    int jobs_done = 0;
    int cpu_threads = 1;
    int max_cpu_threads = 1;
    std::string role_label;
    bool has_gpu = false;
    int gpu_device_id = 0;
    int gpu_util_pct = -1;
    double gpu_vram_gb = 0.0;

    std::vector<RecentTargetEntry> recent;
};

class WorkerTelemetry {
public:
    WorkerTelemetry();
    ~WorkerTelemetry();

    void configure_hardware(
        int cpu_threads,
        int max_cpu_threads,
        const std::string& role_label,
        bool has_gpu,
        int gpu_device_id,
        double initial_main_score);

    int target_cpu_threads() const { return target_cpu_threads_.load(); }
    int max_cpu_threads() const { return max_cpu_threads_; }
    void set_target_cpu_threads(int threads);
    bool is_cpu_slot_active(int slot_id) const { return slot_id < target_cpu_threads_.load(); }
    bool wait_until_cpu_slot_active(int slot_id, const std::atomic<bool>& stop_flag);

    bool is_paused() const { return paused_.load(); }
    void set_paused(bool p);
    bool wait_if_paused(const std::atomic<bool>& stop_flag);

    void request_quit();
    void request_logout();
    bool quit_requested() const { return quit_requested_.load(); }
    bool logout_requested() const { return logout_requested_.load(); }
    void request_update() { update_requested_.store(true); }
    bool update_requested() const { return update_requested_.load(); }

    void on_job_started(int n, const std::string& stage, double main_L, double known_best_L);
    void on_candidate_progress(int n, const std::string& stage, double best_L, double main_L);
    void on_job_finished(int n, const std::string& stage, double best_L, double main_L, int attempts, double wall_sec, int new_wins);
    void on_job_aborted(int n, const std::string& stage);
    void update_gpu_stats(int util_pct, double vram_gb);

    void initialize_session(const JsonValue& st, bool deferred_update);
    void set_link(WorkerLink link) { link_.store(link); }
    bool admin_session() const { return admin_; }
    bool deferred_update() const { return deferred_update_; }
    bool can_search_offline() const {
        return !is_paused() && !quit_requested() && !logout_requested() && !update_requested();
    }
    void apply_server_stats(const JsonValue& st);

    TelemetrySnapshot snapshot() const;

private:
    std::atomic<WorkerLink> link_{WorkerLink::Online};
    bool admin_ = false, deferred_update_ = false;
    std::atomic<bool> paused_{false};
    std::atomic<bool> quit_requested_{false};
    std::atomic<bool> logout_requested_{false};
    std::atomic<bool> update_requested_{false};
    std::atomic<int> target_cpu_threads_{1};
    int max_cpu_threads_ = 1;
    mutable std::mutex pause_mu_;
    std::condition_variable pause_cv_;

    mutable std::mutex mu_;
    std::chrono::steady_clock::time_point started_tp_;
    double main_score_ = 22.06121074;
    double current_score_ = 22.06121074;
    int wins_count_ = 0;
    int ties_count_ = 0;
    int evaluated_targets_ = 0;
    int total_targets_ = 0;

    int active_n_ = 0;
    std::string active_stage_;
    double active_worker_L_ = 0.0;
    double active_main_L_ = 0.0;

    double throughput_ema_ = 0.0;
    std::chrono::steady_clock::time_point last_rate_tp_;
    int jobs_done_ = 0;

    int cpu_threads_ = 0;
    std::string role_label_ = "auto";
    bool has_gpu_ = false;
    int gpu_device_id_ = 0;
    int gpu_util_pct_ = -1;
    double gpu_vram_gb_ = 0.0;

    std::unordered_map<int, double> best_L_by_n_, server_L_by_n_;
    std::unordered_map<int, double> main_L_by_n_;
    std::vector<RecentTargetEntry> recent_;
};

#ifdef _WIN32
// Secure local token storage using Windows DPAPI (CryptProtectData / CryptUnprotectData).
std::filesystem::path default_dpapi_token_path();
bool dpapi_save_token(const std::string& token, const std::filesystem::path& custom_path = {});
std::string dpapi_load_token(const std::filesystem::path& custom_path = {});
void dpapi_clear_token(const std::filesystem::path& custom_path = {});

// Non-secret persisted GUI worker settings (CLI arguments always override saved settings).
struct SavedUiSettings {
    std::string server_url;
    std::string role;
    int cpu_workers = -1;
    std::string checkpoint_dir;
    std::string worker_id;
    std::string device_str;
    std::string merged_csv;
    std::string families_csv;
    int batch_size = 0;
    int lease_ttl_sec = 0;
    double cpu_close_budget_sec = 0.0;
};

std::filesystem::path default_ui_settings_path();
SavedUiSettings load_ui_settings(const std::filesystem::path& custom_path = {});
bool save_ui_settings(const SavedUiSettings& cfg, const std::filesystem::path& custom_path = {});

// Callback invoked by the Win32 UI once a valid worker token is available.
// The callback runs the worker loop on a background thread until `telemetry.quit_requested()`
// or `telemetry.logout_requested()` triggers stop.
struct Win32UiAppHooks {
    bool deferred_update = false;
    std::function<bool(bool)> on_update_required;
    std::string server_url;
    std::string initial_token;  // non-empty if --auth-token or env token was supplied
    bool autostart = false;     // if true, begins running immediately; otherwise waits for Start click
    int cpu_threads = 1;
    int max_cpu_threads = 1;
    bool cpu_slider_enabled = true;
    std::string role_label;
    bool has_gpu = false;
    int gpu_device_id = 0;
    int gpu_util_pct = -1;
    double gpu_vram_gb = 0.0;
    double initial_main_score = 22.06121074;

    // Optional callback invoked when user adjusts the CPU threads trackbar.
    std::function<void(int new_threads)> on_cpu_threads_changed;

    // Validates token against server; returns empty string on success, or human error message on failure.
    std::function<std::string(const std::string& token, JsonValue* initial_stats_out)> verify_token;

    // Starts the worker session asynchronously with `token` and `telemetry`; returns a stop+join closure.
    std::function<std::function<void()>(const std::string& token, std::shared_ptr<WorkerTelemetry> telemetry)> start_worker_session;
};

int run_win32_worker_ui(const Win32UiAppHooks& hooks);
#endif

}  // namespace ff
