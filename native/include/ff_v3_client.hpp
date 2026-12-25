#pragma once

#include "ff_geometry.hpp"
#include "ff_json.hpp"
#include "ff_worker_socket.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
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

class LocalBlobCache {
public:
    explicit LocalBlobCache(const std::filesystem::path& cache_dir, size_t max_mem_items = 128);

    std::optional<std::vector<uint8_t>> get(const std::string& blob_hash);
    std::string put(const uint8_t* raw, size_t len);
    std::string put(const std::vector<uint8_t>& raw) { return put(raw.data(), raw.size()); }

private:
    friend class FamilyForgeV3Client;
    void put_verified(const std::string& h, const uint8_t* raw, size_t len);
    struct Database;
    std::shared_ptr<Database> db_;
    void put_mem(const std::string& h, std::vector<uint8_t> raw);

    size_t max_mem_;
    std::mutex mu_;
    std::unordered_map<std::string, std::vector<uint8_t>> mem_;
    std::vector<std::string> order_;
};

class LiveStateMirror {
public:
    void apply_lease_context(
        int n,
        double best_L,
        const JsonValue& elites,
        const JsonValue& neighbor_elites,
        const JsonValue& closed_basins,
        int64_t server_seq,
        const std::string& baseline_sha = "");

    int apply_sync_payload(const JsonValue& payload);

    double get_best_L(int n, double fallback) const;
    void update_best_L(int n, double val);
    std::unordered_set<std::string> get_closed_basins(int n) const;
    void mark_basin_closed(int n, const std::string& graph_hash);
    std::vector<JsonValue> get_elite_metas(int n, int radius = 2, size_t limit = 10) const;
    int64_t current_seq() const;
    std::string baseline_sha() const;
    void set_baseline_sha(const std::string& sha);

private:
    mutable std::mutex mu_;
    int64_t seq_ = 0;
    std::string baseline_sha_;
    std::unordered_map<int, double> best_L_;
    std::unordered_map<int, std::vector<JsonValue>> elites_meta_;
    std::unordered_map<int, std::unordered_set<std::string>> closed_basins_;
    int wins_count_ = 0;
};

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
    LocalBlobCache& blobs() { return blobs_; }
    LiveStateMirror& mirror() { return mirror_; }

    bool health();
    JsonValue get_worker_session();
    JsonValue get_stats();
    bool is_admin_session() const { return is_admin_.load(); }
    void set_admin_session(bool v) { is_admin_.store(v); }
    JsonValue seed_targets(
        const JsonValue& targets,
        const JsonValue& jobs = JsonValue::array(),
        bool enable_auto_wave = true,
        bool replace_targets = false,
        bool replace_jobs = false);

    JsonValue lease_job(
        const JsonValue& capabilities,
        const std::vector<std::string>& families,
        int lease_ttl_sec = 600,
        bool allow_auto_wave = true);

    JsonValue heartbeat(const std::string& lease_id, int extend_sec = 600);
    bool release_lease(const std::string& lease_id);

    void reset_upload_cache();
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
        double seed_best_L = 0.0);

    JsonValue sync_once(int wait_sec = 0);
    void start_background_sync(int wait_sec = 10);
    void stop_background_sync();

private:
    JsonValue request_json(const std::string& method, const std::string& path, const JsonValue* payload = nullptr, int timeout_override_ms = 0);

    WorkerSocket socket_;
    std::string worker_id_;
    std::string device_type_;
    JsonValue capabilities_;
    int timeout_ms_;

    LocalBlobCache blobs_;
    LiveStateMirror mirror_;

    std::mutex upload_mu_;
    std::unordered_set<std::string> uploaded_hashes_;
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
