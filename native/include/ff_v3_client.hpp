#pragma once

#include "ff_geometry.hpp"
#include "ff_json.hpp"
#include "ff_worker_socket.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ff {

class WorkerTelemetry;

// Each mirror owns its current elite references. Hybrid clients share one WAL
// database and pending batch per checkpoint directory.
class LocalBlobCache {
public:
    explicit LocalBlobCache(const std::filesystem::path& dir);
    ~LocalBlobCache();
    LocalBlobCache(const LocalBlobCache&) = delete;
    LocalBlobCache& operator=(const LocalBlobCache&) = delete;
    void replace(int n, const std::vector<JsonValue>& elites);
    void clear();
    std::optional<std::vector<uint8_t>> get(int n, const std::string& hash) const;
    void put(int n, const std::string& hash, const std::vector<uint8_t>& raw);

private:
    struct Database;
    std::shared_ptr<Database> db_;
    std::unordered_map<int, std::unordered_set<std::string>> live_;
};

class LiveStateMirror {
public:
    explicit LiveStateMirror(const std::filesystem::path& dir) : parents_(dir) {}
    LocalBlobCache& parents() { return parents_; }
    void apply_lease_context(
        int n,
        double best_L,
        const JsonValue& elites,
        const JsonValue& neighbor_elites,
        const JsonValue& closed_basins,
        int64_t server_seq,
        const std::string& baseline_sha = "",
        const JsonValue* checked_inputs = nullptr,
        const JsonValue* reply = nullptr);
    std::string watch_query();
    JsonValue watched_sizes() const;
    void pending(int n, const std::string& hash, int change);
    void invalidate(int n);

    int apply_sync_payload(const JsonValue& payload);

    double get_best_L(int n, double fallback) const;
    void update_best_L(int n, double val);
    bool is_basin_closed(int n, const std::string& hash) const;
    std::unordered_set<std::string> get_closed_basins(int n) const;
    void mark_basin_closed(int n, const std::string& graph_hash);
    std::vector<JsonValue> get_elite_metas(int n, int radius = 2, size_t limit = 10) const;
    int64_t current_seq() const;
    std::string baseline_sha() const;
    void set_baseline_sha(const std::string& sha);

private:
    LocalBlobCache parents_;
    mutable std::mutex mu_;
    int64_t seq_ = 0, epoch_ = 0, generation_ = 0;
    struct Watch { int64_t revision = -1, hint = -1; std::chrono::steady_clock::time_point touched; };
    std::map<int, Watch> watch_;
    std::map<std::pair<int, std::string>, int> pending_;
    std::string baseline_sha_;
    std::unordered_map<int, double> best_L_;
    std::unordered_map<int, std::vector<JsonValue>> elites_meta_;
    std::unordered_map<int, std::unordered_set<std::string>> closed_basins_;
    int wins_count_ = 0;
};

// Optimistic suppression is scoped to the lifetime of a report.
class PendingClosures {
    LiveStateMirror& mirror_;
    int n_;
    std::vector<std::string> hashes_;
public:
    PendingClosures(LiveStateMirror& m, int n) : mirror_(m), n_(n) {}
    void add(const std::string& hash) {
        if (hash.empty()) return;
        hashes_.push_back(hash);
        mirror_.pending(n_, hash, 1);
    }
    ~PendingClosures() {
        for (const auto& h : hashes_) mirror_.pending(n_, h, -1);
    }
};

class OfflineCache;
class FamilyForgeV3Client {
public:
    FamilyForgeV3Client(
        std::string server_url,
        std::string auth_token,
        const std::filesystem::path& cache_dir,
        std::string worker_id,
        std::string device_type = "cpu",
        JsonValue capabilities = JsonValue::object(),
        int timeout_ms = 45000);

    ~FamilyForgeV3Client();

    const std::string& worker_id() const { return worker_id_; }
    LiveStateMirror& mirror() { return shared_ ? *shared_ : mirror_; }
    void share_state(FamilyForgeV3Client& owner) { shared_ = &owner.mirror(); offline_ = owner.offline_; }
    void enable_offline(const std::filesystem::path& dir);
    bool warm() const;
    bool recovering() const;
    void replay_offline();

    bool health();
    JsonValue get_worker_session();
    void configure_gui_session(const std::filesystem::path& dir, const WorkerTelemetry& telemetry);
    JsonValue get_gui_session(const std::filesystem::path& dir);
    JsonValue get_stats();
    bool is_admin_session() const { return is_admin_.load(); }
    void set_admin_session(bool v) { is_admin_.store(v); }
    JsonValue seed_targets(
        const JsonValue& targets,
        const JsonValue& jobs = JsonValue::array(),
        bool enable_auto_wave = true,
        bool replace_targets = false,
        bool replace_jobs = false);

    std::future<WorkerReply> begin_lease(
        const JsonValue& capabilities,
        const std::vector<std::string>& families,
        int lease_ttl_sec = 600,
        bool allow_auto_wave = true);
    JsonValue finish_lease(std::future<WorkerReply> pending, std::vector<uint8_t>& inputs);

    JsonValue heartbeat(const std::string& lease_id, int extend_sec = 600);
    bool release_lease(const std::string& lease_id);

    std::string upload_blob(const std::vector<uint8_t>& raw, int n, const std::string& dtype = "f64", bool compress = true);
    std::vector<uint8_t> get_blob(const std::string& blob_hash);
    std::vector<std::vector<uint8_t>> get_blobs_parallel(const std::vector<std::string>& hashes, size_t max_concurrency = 8);
    std::vector<Layout> fetch_parent_arrays(int n, const JsonValue& lease_resp, size_t max_parents = 8);
    bool fetch_baseline_merged_csv(const std::filesystem::path& dest_path, std::string* out_sha = nullptr);

    JsonValue stream_candidates(
        const std::string& lease_id,
        int n,
        const std::string& family,
        const std::string& stage,
        const JsonValue& candidates);

    JsonValue report_job(
        const std::string& lease_id,
        int n,
        const std::string& family,
        const std::string& stage,
        const JsonValue& candidates,
        const JsonValue& stats,
        bool complete = true,
        const std::string& seed_blob_hash = "",
        int seed_count = 0,
        double seed_best_L = 0.0,
        const std::vector<uint8_t>& layouts = {},
        const std::function<void()>& after_enqueue = {});

    JsonValue sync_once(int wait_sec = 0);
    void start_background_sync(int wait_sec = 10, WorkerTelemetry* telemetry = nullptr);
    void stop_background_sync();

private:
    JsonValue request_json(const std::string& method, const std::string& path, const JsonValue* payload = nullptr, int timeout_override_ms = 0);

    WorkerSocket socket_;
    std::string worker_id_;
    std::string device_type_;
    JsonValue capabilities_;
    int timeout_ms_;

    LiveStateMirror mirror_;
    LiveStateMirror* shared_ = nullptr;
    std::shared_ptr<OfflineCache> offline_;
    std::string cache_key_;
    std::mutex sync_mu_;
    int64_t sync_epoch_ = 0;

    std::atomic<bool> is_admin_{false};

    std::atomic<bool> sync_stop_{false};
    std::mutex sync_lifecycle_mu_;
    std::mutex sync_cv_mu_;
    std::condition_variable sync_cv_;
    std::thread sync_thread_;
};

class V3LeaseHeartbeater {
public:
    V3LeaseHeartbeater(FamilyForgeV3Client* client, std::string lease_id, int n, double interval_sec, int extend_sec);
    ~V3LeaseHeartbeater();

    bool is_expired() const { return expired_.load(); }
    bool is_canceled() const { return canceled_.load(); }

private:
    void run();

    FamilyForgeV3Client* client_;
    std::string lease_id_;
    int n_;
    double interval_sec_;
    int extend_sec_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> expired_{false};
    std::atomic<bool> canceled_{false};
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread thread_;
};

class LocalCheckpointManager {
public:
    explicit LocalCheckpointManager(const std::filesystem::path& dir);

    void save_elite(int n, const Layout& p, double L);
    std::vector<Layout> load_elites(int n, int radius = 2, size_t max_out = 6);
    bool record_certified_win(int n, const std::string& csv_text, double L_val, double delta_mm, const std::string& family);
    std::filesystem::path final_csv_path() const { return root_ / "final.csv"; }

private:
    std::filesystem::path root_;
    std::mutex mu_;
    std::unordered_map<int, std::vector<std::pair<double, Layout>>> mem_elites_;
    std::unordered_map<int, double> best_win_L_;
};

}  // namespace ff
