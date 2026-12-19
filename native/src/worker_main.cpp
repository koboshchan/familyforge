#include "ff_cert.hpp"
#include "ff_close_cpu.hpp"
#include "ff_cuda.hpp"
#include "ff_families.hpp"
#include "ff_geometry.hpp"
#include "ff_json.hpp"
#include "ff_v3_client.hpp"
#include "ff_win32_ui.hpp"
#include "upload_survivors.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winsock2.h>
#include <shellapi.h>
#include <io.h>
#include <share.h>
#include <cwchar>
#include "cuda_helper_win32.hpp"
#else
#include <unistd.h>
#endif

namespace ff {
namespace {

constexpr const char* STAGE_FAMILY_SEARCH  = "family_search";
constexpr const char* STAGE_SQUEEZE_BROAD  = "squeeze_broad";
constexpr const char* STAGE_SQUEEZE_REFINE = "squeeze_refine";
constexpr const char* STAGE_CLOSE_CERTIFY  = "close_certify";

std::atomic<bool> g_signal_stop{false};

void on_posix_signal(int sig) {
    std::fprintf(stderr, "\n[v3-native] Signal %d received; stopping cleanly & releasing active leases...\n", sig);
    std::fflush(stderr);
    g_signal_stop.store(true);
}

#ifdef _WIN32
BOOL WINAPI on_win_ctrl(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT ||
        ctrl_type == CTRL_CLOSE_EVENT || ctrl_type == CTRL_SHUTDOWN_EVENT) {
        std::fprintf(stderr, "\n[v3-native] Console stop event (%lu); releasing active leases...\n",
                     static_cast<unsigned long>(ctrl_type));
        std::fflush(stderr);
        g_signal_stop.store(true);
        return TRUE;
    }
    return FALSE;
}
#endif

std::string get_env_str(const char* name, const std::string& fallback = "") {
    const char* v = std::getenv(name);
    return (v && *v) ? std::string(v) : fallback;
}

std::string get_hostname_str() {
#ifdef _WIN32
    char buf[256] = {0};
    DWORD sz = sizeof(buf);
    if (GetComputerNameA(buf, &sz) && sz > 0) return std::string(buf, sz);
    return "win-host";
#else
    char buf[256] = {0};
    if (gethostname(buf, sizeof(buf) - 1) == 0 && buf[0]) return std::string(buf);
    return "unix-host";
#endif
}

std::vector<std::string> split_csv_list(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t a = item.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) continue;
        size_t b = item.find_last_not_of(" \t\r\n");
        out.push_back(item.substr(a, b - a + 1));
    }
    return out;
}

bool is_known_stage(const std::string& s) {
    return s == STAGE_FAMILY_SEARCH || s == STAGE_SQUEEZE_BROAD ||
           s == STAGE_SQUEEZE_REFINE || s == STAGE_CLOSE_CERTIFY;
}

int parse_cuda_device_id(const std::string& dev) {
    for (const char* pref : {"cuda:", "metal:", "mps:"}) {
        size_t plen = std::strlen(pref);
        if (dev.rfind(pref, 0) == 0 && dev.size() > plen) {
            try { return std::max(0, std::stoi(dev.substr(plen))); } catch (...) {}
        }
    }
    return 0;
}

struct WorkerArgs {
    std::string server_url = get_env_str("FAMILYFORGE_URL", "http://127.0.0.1:18379");
    bool server_url_explicit = !get_env_str("FAMILYFORGE_URL", "").empty();
    std::string auth_token = get_env_str("FAMILYFORGE_TOKEN", get_env_str("AUTH_TOKEN", ""));
    bool auth_token_explicit = false;
    std::filesystem::path checkpoint_dir = "./forge_ckpt";
    bool checkpoint_dir_explicit = false;
    std::string worker_id;
    bool worker_id_explicit = false;
    std::string role = "auto";
    bool role_explicit = false;
    int cpu_workers = -1;  // -1 = auto
    bool cpu_workers_explicit = false;
    std::string device_str;
    bool device_explicit = false;
    std::filesystem::path merged_csv = "baseline.csv";
    bool merged_csv_explicit = false;
    std::vector<std::string> families;
    std::string families_raw;
    bool families_explicit = false;
    int batch_size = 0;
    bool batch_size_explicit = false;
    int lease_ttl_sec = 600;
    bool lease_ttl_explicit = false;
    double cpu_close_budget_sec = 32.0;
    bool cpu_close_budget_explicit = false;
    int max_jobs = 0;
    bool allow_auto_wave = true;
    bool seed_targets_if_empty = true;
    std::string self_bench_out;
#ifdef FF_WIN32_GUI_SUBSYSTEM
    bool ui_mode = true;
#else
    bool ui_mode = false;
#endif
    bool autostart = false;
    bool logout_saved_token = false;
};

struct WorkerPlan {
    std::string device_label;
    CudaGPUProfile gpu_profile;
    bool has_gpu = false;
    std::vector<std::string> gpu_roles;
    JsonValue gpu_caps = JsonValue::object();
    std::vector<std::string> cpu_roles;
    JsonValue cpu_caps = JsonValue::object();
    int cpu_workers = 0;
    int total_cores = 2;
};

#ifdef _WIN32
inline bool use_out_of_process_cuda(bool ui_mode) {
#ifdef FF_WIN32_GUI_SUBSYSTEM
    (void)ui_mode;
    return true;
#else
    return ui_mode;
#endif
}
#endif

WorkerPlan resolve_worker_plan_native(const WorkerArgs& args) {
    WorkerPlan plan;
    plan.total_cores = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));

    bool want_cpu_device = (args.device_str == "cpu");
    int dev_id = parse_cuda_device_id(args.device_str);
#ifdef _WIN32
    if (!want_cpu_device && use_out_of_process_cuda(args.ui_mode)) {
        try {
            if (cuda_ipc::global_cuda_helper().is_available()) {
                plan.gpu_profile = cuda_ipc::global_cuda_helper().detect_profile(200, dev_id, args.batch_size);
                plan.has_gpu = plan.gpu_profile.available;
            }
        } catch (const std::exception& exc) {
            std::fprintf(stderr, "[gui] initial CUDA helper probe error: %s\n", exc.what());
            std::fflush(stderr);
        }
    } else
#endif
    if (!want_cpu_device && cuda_is_available_native()) {
        plan.gpu_profile = detect_cuda_profile_native(200, dev_id, args.batch_size);
        plan.has_gpu = plan.gpu_profile.available;
    }

    std::string role_norm = args.role;
    for (char& c : role_norm) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    auto parts = split_csv_list(role_norm);
    std::vector<std::string> explicit_stages;
    for (const auto& p : parts) {
        if (is_known_stage(p)) explicit_stages.push_back(p);
    }

    if (!explicit_stages.empty()) {
        for (const auto& st : explicit_stages) {
            if (st == STAGE_SQUEEZE_BROAD || st == STAGE_SQUEEZE_REFINE) {
                if (!plan.has_gpu) {
                    throw std::runtime_error("GPU stage '" + st + "' requested, but no GPU (CUDA/Metal) is available.");
                }
                plan.gpu_roles.push_back(st);
            } else {
                plan.cpu_roles.push_back(st);
            }
        }
    } else if (role_norm == "gpu") {
        if (!plan.has_gpu) {
            throw std::runtime_error("--role gpu requested, but no GPU (CUDA/Metal) detected.");
        }
        if (plan.gpu_profile.fp64_tflops >= 2.5) {
            plan.gpu_roles = {STAGE_SQUEEZE_REFINE, STAGE_SQUEEZE_BROAD};
        } else {
            plan.gpu_roles = {STAGE_SQUEEZE_BROAD, STAGE_SQUEEZE_REFINE};
        }
    } else if (role_norm == "cpu") {
        plan.has_gpu = false;
        plan.cpu_roles = {STAGE_CLOSE_CERTIFY, STAGE_FAMILY_SEARCH};
    } else if (role_norm == "hybrid") {
        if (!plan.has_gpu) {
            throw std::runtime_error("--role hybrid requested, but no GPU (CUDA/Metal) detected (use --role cpu or --role auto).");
        }
        if (plan.gpu_profile.fp64_tflops >= 2.5) {
            plan.gpu_roles = {STAGE_SQUEEZE_REFINE, STAGE_SQUEEZE_BROAD};
        } else {
            plan.gpu_roles = {STAGE_SQUEEZE_BROAD, STAGE_SQUEEZE_REFINE};
        }
        plan.cpu_roles = {STAGE_CLOSE_CERTIFY, STAGE_FAMILY_SEARCH};
    } else {  // "auto"
        if (plan.has_gpu) {
            if (plan.gpu_profile.fp64_tflops >= 2.5) {
                plan.gpu_roles = {STAGE_SQUEEZE_REFINE, STAGE_SQUEEZE_BROAD};
            } else {
                plan.gpu_roles = {STAGE_SQUEEZE_BROAD, STAGE_SQUEEZE_REFINE};
            }
        }
        plan.cpu_roles = {STAGE_CLOSE_CERTIFY, STAGE_FAMILY_SEARCH};
    }

    if (args.cpu_workers >= 0) {
        plan.cpu_workers = args.cpu_workers;
    } else if (plan.cpu_roles.empty()) {
        plan.cpu_workers = 0;
    } else if (!plan.gpu_roles.empty()) {
        if (plan.total_cores >= 12) plan.cpu_workers = std::max(2, plan.total_cores - 4);
        else if (plan.total_cores >= 4) plan.cpu_workers = std::max(1, std::min(2, plan.total_cores / 2));
        else plan.cpu_workers = 1;
    } else {
        plan.cpu_workers = (plan.total_cores >= 6) ? std::max(1, plan.total_cores - 2) : std::max(1, plan.total_cores);
    }

    if (plan.cpu_workers <= 0) {
        plan.cpu_workers = 0;
        plan.cpu_roles.clear();
    }

    if (plan.has_gpu && !plan.gpu_roles.empty()) {
        std::string lbl = plan.gpu_profile.name;
        for (char& c : lbl) if (c == ' ') c = '_';
        plan.device_label = lbl;

        JsonValue roles_arr = JsonValue::array();
        for (const auto& r : plan.gpu_roles) roles_arr.push_back(r);

        JsonValue pref = JsonValue::object();
        pref[STAGE_SQUEEZE_BROAD] = plan.gpu_profile.stage1_batch;
        pref[STAGE_SQUEEZE_REFINE] = plan.gpu_profile.stage2_batch;

        plan.gpu_caps = JsonValue::object();
        plan.gpu_caps["roles"] = std::move(roles_arr);
        plan.gpu_caps["backend"] = plan.gpu_profile.backend;
        plan.gpu_caps["device_name"] = plan.gpu_profile.name;
        plan.gpu_caps["vram_gb"] = plan.gpu_profile.vram_gb;
        plan.gpu_caps["fp64_tflops"] = plan.gpu_profile.fp64_tflops;
        plan.gpu_caps["fp32_tflops"] = plan.gpu_profile.fp32_tflops;
        plan.gpu_caps["supports_fp64"] = plan.gpu_profile.supports_fp64;
        plan.gpu_caps["cpu_cores"] = plan.total_cores;
        plan.gpu_caps["min_n"] = 1;
        plan.gpu_caps["max_n"] = 1000;
        plan.gpu_caps["preferred_batch"] = std::move(pref);
    } else {
        plan.device_label = "Native_CPU_" + std::to_string(plan.total_cores) + "t";
    }

    if (!plan.cpu_roles.empty() && plan.cpu_workers > 0) {
        JsonValue roles_arr = JsonValue::array();
        for (const auto& r : plan.cpu_roles) roles_arr.push_back(r);

        JsonValue pref = JsonValue::object();
        pref[STAGE_FAMILY_SEARCH] = 64;

        plan.cpu_caps = JsonValue::object();
        plan.cpu_caps["roles"] = std::move(roles_arr);
        plan.cpu_caps["backend"] = "cpu";
        plan.cpu_caps["device_name"] = "Native_CPU_" + std::to_string(plan.total_cores) + "t";
        plan.cpu_caps["vram_gb"] = 0.0;
        plan.cpu_caps["fp64_tflops"] = 0.25;
        plan.cpu_caps["fp32_tflops"] = 1.0;
        plan.cpu_caps["supports_fp64"] = true;
        plan.cpu_caps["cpu_cores"] = plan.cpu_workers;
        plan.cpu_caps["min_n"] = 1;
        plan.cpu_caps["max_n"] = 1000;
        plan.cpu_caps["preferred_batch"] = std::move(pref);
    }

    return plan;
}

std::filesystem::path resolve_merged_csv_path(const std::filesystem::path& p) {
    return p;
}

void seed_server_targets_if_needed(
    FamilyForgeV3Client& client,
    const MainBank& bank,
    int max_targets = 90) {
    if (bank.layouts.empty()) return;
    JsonValue st = client.get_stats();
    int total_targets = static_cast<int>(st["queues"]["total_targets"].as_int(0));
    bool has_konig_ops = false;
    if (st.contains("operator_stats") && st["operator_stats"].is_object()) {
        const auto& ops = st["operator_stats"].obj_val;
        has_konig_ops = (ops.count("dual_axis_konig") > 0 || ops.count("soft_triple_konig") > 0);
    }
    if (total_targets > 0 && has_konig_ops) return;

    auto ranked = rank_trend_anomaly_targets_cpp(bank, max_targets, 35);
    JsonValue targets = JsonValue::array();
    for (const auto& r : ranked) {
        JsonValue t = JsonValue::object();
        t["n"] = r.n;
        t["main_L"] = r.L_main;
        t["tier"] = r.tier;
        t["priority"] = r.priority;
        JsonValue fams = JsonValue::array();
        for (const auto& f : r.families) fams.push_back(f);
        t["families"] = std::move(fams);
        targets.push_back(std::move(t));
    }
    auto res = client.seed_targets(targets, JsonValue::array(), true, true, false);
    std::printf("[v3-native] Synced %lld Konig-splice & motif trend targets on server.\n",
                static_cast<long long>(res["targets_upserted"].as_int(0)));
    std::fflush(stdout);
}

// ---------------------------------------------------------------------------
// Native Heterogeneous Worker Runner (Double-Buffered CUDA + Multi-Thread CPU)
// ---------------------------------------------------------------------------
class NativeWorkerRunner {
public:
    NativeWorkerRunner(
        FamilyForgeV3Client& client,
        LocalCheckpointManager& ckpt,
        const WorkerPlan& plan,
        const MainBank& bank,
        const WorkerArgs& args,
        WorkerTelemetry* telemetry = nullptr)
        : client_(client),
          ckpt_(ckpt),
          plan_(plan),
          bank_(bank),
          args_(args),
          telemetry_(telemetry) {}

    void request_stop() {
        stop_.store(true);
    }

    JsonValue run() {
        client_.start_background_sync(12);

        std::vector<std::thread> threads;
        if (!plan_.gpu_roles.empty() && plan_.has_gpu) {
            threads.emplace_back([this]() { run_gpu_loop(); });
        }
        int cpu_pool_slots = plan_.cpu_workers;
        if (telemetry_ && !plan_.cpu_roles.empty()) {
            cpu_pool_slots = std::max(plan_.cpu_workers, plan_.total_cores);
        }
        for (int slot = 0; slot < cpu_pool_slots; ++slot) {
            threads.emplace_back([this, slot]() { run_cpu_slot(slot); });
        }

        while (true) {
            if (g_signal_stop.load()) {
                stop_.store(true);
            }
            bool any_alive = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (finished_threads_ < static_cast<int>(threads.size())) {
                    any_alive = true;
                }
            }
            if (!any_alive) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
        }

        stop_.store(true);
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }

        std::vector<std::string> remaining;
        {
            std::lock_guard<std::mutex> lk(mu_);
            remaining.assign(active_leases_.begin(), active_leases_.end());
            active_leases_.clear();
        }
        for (const auto& lid : remaining) {
            client_.release_lease(lid);
        }
        client_.stop_background_sync();
#ifdef _WIN32
        if (use_out_of_process_cuda(args_.ui_mode)) {
            cuda_ipc::global_cuda_helper().reset();
        }
#endif

        JsonValue summary = JsonValue::object();
        summary["completed_jobs"] = completed_jobs_;
        summary["gpu_jobs"] = gpu_jobs_;
        summary["cpu_jobs"] = cpu_jobs_;
        summary["certified_wins"] = certified_wins_;
        summary["final_csv"] = ckpt_.final_csv_path().string();
        return summary;
    }

private:
    struct PrefetchedGpuJob {
        JsonValue resp;
        std::vector<Layout> refine_inputs;
        std::vector<JsonValue> refine_items;
        std::vector<Layout> seed_pack;
        std::vector<std::string> seed_genomes;
        int parent_count = 0;
        std::vector<Layout> parents;
    };

    bool should_stop() const {
        if (stop_.load() || g_signal_stop.load()) return true;
        if (telemetry_ && (telemetry_->quit_requested() || telemetry_->logout_requested())) return true;
        return false;
    }

    void sleep_interruptible(double sec) {
        auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(sec);
        while (!should_stop() && !(telemetry_ && telemetry_->is_paused()) &&
               std::chrono::steady_clock::now() < end) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }

    bool try_claim_job_slot() {
        if (should_stop()) return false;
        std::lock_guard<std::mutex> lk(mu_);
        if (args_.max_jobs > 0 && claimed_jobs_ >= args_.max_jobs) return false;
        ++claimed_jobs_;
        return true;
    }

    void refund_job_slot() {
        std::lock_guard<std::mutex> lk(mu_);
        if (claimed_jobs_ > 0) --claimed_jobs_;
    }

    void track_lease(const std::string& lid) {
        if (lid.empty()) return;
        std::lock_guard<std::mutex> lk(mu_);
        active_leases_.insert(lid);
    }

    void untrack_lease(const std::string& lid) {
        if (lid.empty()) return;
        std::lock_guard<std::mutex> lk(mu_);
        active_leases_.erase(lid);
    }

    void record_done(bool is_gpu, int wins) {
        std::lock_guard<std::mutex> lk(mu_);
        ++completed_jobs_;
        if (is_gpu) ++gpu_jobs_;
        else ++cpu_jobs_;
        certified_wins_ += wins;
        if (args_.max_jobs > 0 && completed_jobs_ >= args_.max_jobs) {
            stop_.store(true);
        }
    }

    void mark_thread_finished() {
        std::lock_guard<std::mutex> lk(mu_);
        ++finished_threads_;
    }

    double get_main_L(int n, const JsonValue& job) const {
        double jm = job["main_L"].as_double(0.0);
        if (jm > 0.0) return jm;
        auto it = bank_.sides.find(n);
        if (it != bank_.sides.end()) return it->second;
        return std::ceil(std::sqrt(static_cast<double>(n)));
    }

    std::vector<Layout> gather_parents(int n, const JsonValue& lease_resp) {
        std::vector<Layout> parents = client_.fetch_parent_arrays(n, lease_resp, 8);
        auto loc = ckpt_.load_elites(n, 2, 6);
        for (auto& p : loc) parents.push_back(std::move(p));

        int m = static_cast<int>(std::floor(std::sqrt(std::max(2, n))));
        int s = n - m * m;
        std::vector<int> donor_ns = {n, n + 1, n - 1, n + 2, n - 2, n + 3};
        static constexpr int DKS[10] = {1, 2, -1, 3, 4, -2, 5, 6, -3, -4};
        for (int dk : DKS) {
            int mk = m + dk;
            if (mk < 3) continue;
            int c1 = mk * mk + s;
            int c2 = mk * mk + static_cast<int>(std::llround(static_cast<double>(s * mk) / std::max(1, m)));
            for (int kc : {c1, c2}) {
                if (kc > mk * mk && kc < (mk + 1) * (mk + 1) && kc <= 1000) {
                    donor_ns.push_back(kc);
                }
            }
        }
        std::unordered_set<int> seen;
        for (int kid : donor_ns) {
            if (kid >= 2 && seen.insert(kid).second) {
                auto it = bank_.layouts.find(kid);
                if (it != bank_.layouts.end()) {
                    parents.push_back(it->second);
                    if (parents.size() >= 24) break;
                }
            }
        }
        return parents;
    }

    std::optional<PrefetchedGpuJob> prefetch_gpu_lease() {
        if (!try_claim_job_slot()) return std::nullopt;
        JsonValue resp;
        try {
            resp = client_.lease_job(plan_.gpu_caps, args_.families, args_.lease_ttl_sec, args_.allow_auto_wave);
        } catch (...) {
            refund_job_slot();
            throw;
        }
        if (!resp.contains("job") || resp["job"].is_null() || !resp["job"].is_object()) {
            refund_job_slot();
            return std::nullopt;
        }

        std::string lease_id = resp["lease_id"].as_string();
        track_lease(lease_id);

        const JsonValue& job = resp["job"];
        int n = static_cast<int>(job["n"].as_int());
        std::string stage = job["stage"].as_string();

        PrefetchedGpuJob out;
        out.resp = resp;
        try {
            if (stage == STAGE_SQUEEZE_REFINE) {
                if (job.contains("input_items") && job["input_items"].is_array()) {
                    for (const auto& it : job["input_items"].arr_val) {
                        std::string bh = it["blob_hash"].as_string();
                        auto raw = client_.get_blob(bh);
                        out.refine_inputs.push_back(decode_f64_layout(raw.data(), raw.size(), n));
                        out.refine_items.push_back(it);
                    }
                }
            } else {
                std::string seed_bh = job["seed_blob_hash"].as_string();
                if (!seed_bh.empty()) {
                    auto raw = client_.get_blob(seed_bh);
                    out.seed_pack = decode_f32_pack(raw.data(), raw.size(), n);
                } else {
                    out.parents = gather_parents(n, resp);
                    out.parent_count = static_cast<int>(out.parents.size());
                    std::string fam = job["family"].as_string();
                    if (fam.empty()) fam = "mixed_all";
                    std::string gen_fam = (fam == "cross_elite_graft") ? "motif_param_evolve" : fam;
                    uint64_t seed = static_cast<uint64_t>(std::max<int64_t>(1, job["seed"].as_int(1)));
                    double L_main = get_main_L(n, job);
                    double L_ref = client_.mirror().get_best_L(n, L_main);
                    CudaGPUProfile prof_est = derive_cuda_profile_for_n(plan_.gpu_profile, n, args_.batch_size);
                    int job_B = static_cast<int>(job["batch_size"].as_int(0));
                    int B = (args_.batch_size > 0) ? args_.batch_size : ((job_B > 0) ? job_B : prof_est.stage1_batch);
                    int K_init = std::min(B, 64);
                    auto [gen_p, gen_g] = generate_family_batch_cpu(
                        gen_fam, n, L_ref, K_init, seed, out.parents,
                        bank_.layouts.empty() ? nullptr : &bank_);
                    out.seed_pack = std::move(gen_p);
                    out.seed_genomes = std::move(gen_g);
                    out.parents.clear();
                }
            }
        } catch (...) {
            client_.release_lease(lease_id);
            untrack_lease(lease_id);
            refund_job_slot();
            throw;
        }
        return out;
    }

    void run_gpu_loop() {
        struct ThreadExitGuard {
            NativeWorkerRunner* self;
            ~ThreadExitGuard() { self->mark_thread_finished(); }
        } guard{this};

        // Opt-in host trace. All durations are seconds. Upload and report
        // are background times and overlap the foreground loop.
        using Clock = std::chrono::steady_clock;
        auto epoch = Clock::now();
        auto tick = [epoch]() { return std::chrono::duration<double>(Clock::now()-epoch).count(); };
        auto trace = std::make_shared<std::ofstream>();
        const auto path = get_env_str("FAMILYFORGE_GPU_TRACE");
        if (!path.empty()) {
            trace->open(path, std::ios::app);
            if (*trace) *trace << "epoch,stage,n,batch,emitted,fetch,setup,relax,post,wait,loop,upload,report,ok\n";
        }
        std::future<void> pending_upload;
        std::future<std::optional<PrefetchedGpuJob>> next_future;
        bool has_next = false;

        try {
            while (!should_stop()) {
                if (telemetry_ && telemetry_->is_paused()) {
                    if (pending_upload.valid()) {
                        pending_upload.get();
                    }
                    if (has_next && next_future.valid()) {
                        has_next = false;
                        try {
                            auto pref = next_future.get();
                            if (pref.has_value()) {
                                std::string lid = pref->resp["lease_id"].as_string();
                                client_.release_lease(lid);
                                untrack_lease(lid);
                                refund_job_slot();
                            }
                        } catch (...) {}
                    }
                    if (!telemetry_->wait_if_paused(stop_)) break;
                    continue;
                }

                const auto start = tick();
                std::optional<PrefetchedGpuJob> fetched;
                try {
                    if (has_next) {
                        has_next = false;
                        fetched = next_future.get();
                    } else {
                        fetched = prefetch_gpu_lease();
                    }
                } catch (const std::exception& exc) {
                    std::fprintf(stderr, "[gpu] lease/prefetch warning: %s\n", exc.what());
                    sleep_interruptible(2.0);
                    continue;
                }

                if (!fetched.has_value()) {
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (args_.max_jobs > 0 && claimed_jobs_ >= args_.max_jobs) break;
                    }
                    if (!args_.allow_auto_wave && args_.max_jobs > 0) break;
                    sleep_interruptible(2.0);
                    continue;
                }

                const auto ready = tick();
                double launch = 0, done = 0;
                JsonValue resp = std::move(fetched->resp);
                const JsonValue& job = resp["job"];
                std::string lease_id = resp["lease_id"].as_string();
                int n = static_cast<int>(job["n"].as_int());
                std::string fam = job["family"].as_string();
                if (fam.empty()) fam = "mixed_all";
                std::string stage = job["stage"].as_string();
                uint64_t seed = static_cast<uint64_t>(std::max<int64_t>(1, job["seed"].as_int(1)));
                double L_main = get_main_L(n, job);
                double L_ref = client_.mirror().get_best_L(n, L_main);
                if (telemetry_) {
                    double known_L = client_.mirror().get_best_L(n, 0.0);
                    telemetry_->on_job_started(n, stage, L_main, known_L);
                }

                bool can_prefetch = false;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    can_prefetch = (args_.max_jobs == 0 || claimed_jobs_ < args_.max_jobs);
                }
                if (can_prefetch && !should_stop() && !(telemetry_ && telemetry_->is_paused())) {
                    next_future = std::async(std::launch::async, [this]() { return prefetch_gpu_lease(); });
                    has_next = true;
                }

                auto t0 = std::chrono::steady_clock::now();

                std::vector<Layout> p_top;
                std::vector<double> L_top, gap_top;
                std::vector<int> orig_idx;
                std::vector<std::string> genomes, item_fams;
                int attempts = 0, s2_cnt = 0, max_emit = 16;
                std::string src_note;
                bool hb_dead = false;

                try {
                    CudaGPUProfile prof = derive_cuda_profile_for_n(plan_.gpu_profile, n, args_.batch_size);
                    V3LeaseHeartbeater hb(
                        &client_, lease_id, n,
                        std::min(60.0, std::max(20.0, args_.lease_ttl_sec / 4.0)),
                        args_.lease_ttl_sec);

                    if (stage == STAGE_SQUEEZE_REFINE) {
                        if (fetched->refine_inputs.empty()) {
                            client_.release_lease(lease_id);
                            untrack_lease(lease_id);
                            refund_job_slot();
                            continue;
                        }
                        launch = tick();
#ifdef _WIN32
                        int helper_util = -1;
                        double helper_vram = 0.0;
                        auto rel = use_out_of_process_cuda(args_.ui_mode)
                            ? cuda_ipc::global_cuda_helper().relax_stage2(fetched->refine_inputs, L_ref, prof, &helper_util, &helper_vram)
                            : relax_stage2_only_cuda(fetched->refine_inputs, L_ref, prof);
                        if (telemetry_ && helper_util >= 0) telemetry_->update_gpu_stats(helper_util, helper_vram);
#else
                        auto rel = relax_stage2_only_cuda(fetched->refine_inputs, L_ref, prof);
#endif
                        done = tick();
                        p_top = std::move(rel.p_top);
                        L_top = std::move(rel.L_top);
                        gap_top = std::move(rel.gap_top);
                        orig_idx = std::move(rel.orig_indices);
                        attempts = static_cast<int>(fetched->refine_inputs.size());
                        s2_cnt = attempts;
                        for (const auto& it : fetched->refine_items) {
                            genomes.push_back(it["genome"].as_string());
                            std::string ifam = it["family"].as_string();
                            item_fams.push_back(ifam.empty() ? fam : ifam);
                        }
                        max_emit = std::min(12, static_cast<int>(L_top.size()));
                        src_note = "agg_items=" + std::to_string(attempts);
                    } else {
                        int job_B = static_cast<int>(job["batch_size"].as_int(0));
                        int B = (args_.batch_size > 0) ? args_.batch_size : ((job_B > 0) ? job_B : prof.stage1_batch);
                        std::vector<Layout> pack;
                        std::vector<std::string> pack_genomes;
                        if (!fetched->seed_pack.empty() && fetched->seed_genomes.empty()) {
                            pack = std::move(fetched->seed_pack);
                            std::string sbh = job["seed_blob_hash"].as_string();
                            src_note = "seed_pack=" + sbh.substr(0, std::min<size_t>(10, sbh.size())) +
                                       "(" + std::to_string(pack.size()) + "->" + std::to_string(B) + ")";
                            for (size_t i = 0; i < pack.size(); ++i) {
                                pack_genomes.push_back("pack;" + fam + ";i=" + std::to_string(i));
                            }
                        } else if (!fetched->seed_pack.empty()) {
                            pack = std::move(fetched->seed_pack);
                            pack_genomes = std::move(fetched->seed_genomes);
                            src_note = "parents=" + std::to_string(fetched->parent_count) +
                                       "(bg_pack=" + std::to_string(pack.size()) + "->" + std::to_string(B) + ")";
                        } else {
                            std::string gen_fam = (fam == "cross_elite_graft") ? "motif_param_evolve" : fam;
                            int K_init = std::min(B, 64);
                            auto [gen_p, gen_g] = generate_family_batch_cpu(
                                gen_fam, n, L_ref, K_init, seed, fetched->parents,
                                bank_.layouts.empty() ? nullptr : &bank_);
                            pack = std::move(gen_p);
                            pack_genomes = std::move(gen_g);
                            src_note = "parents=" + std::to_string(fetched->parents.size()) +
                                       "(cpu_pack=" + std::to_string(pack.size()) + "->" + std::to_string(B) + ")";
                        }

                        launch = tick();
#ifdef _WIN32
                        int helper_util = -1;
                        double helper_vram = 0.0;
                        auto rel = use_out_of_process_cuda(args_.ui_mode)
                            ? cuda_ipc::global_cuda_helper().relax_stage1(pack, L_ref, prof, B, 0, seed, &helper_util, &helper_vram)
                            : relax_stage1_only_cuda(pack, L_ref, prof, B, 0, seed);
                        if (telemetry_ && helper_util >= 0) telemetry_->update_gpu_stats(helper_util, helper_vram);
#else
                        auto rel = relax_stage1_only_cuda(pack, L_ref, prof, B, 0, seed);
#endif
                        done = tick();
                        p_top = std::move(rel.p_top);
                        L_top = std::move(rel.L_top);
                        gap_top = std::move(rel.gap_top);
                        orig_idx = std::move(rel.orig_indices);
                        attempts = B;
                        s2_cnt = 0;
                        genomes.resize(B);
                        item_fams.assign(B, fam);
                        for (int i = 0; i < B; ++i) {
                            genomes[i] = pack_genomes.empty() ? fam : pack_genomes[i % pack_genomes.size()];
                        }
                        max_emit = 16;
                    }

                    hb_dead = hb.is_expired() || hb.is_canceled();
                } catch (const std::exception& gpu_exc) {
                    std::fprintf(stderr, "[gpu:%s] job exception on n=%d: %s\n", stage.c_str(), n, gpu_exc.what());
                    std::fflush(stderr);
                    client_.release_lease(lease_id);
                    if (telemetry_) telemetry_->on_job_aborted(n, stage);
                    untrack_lease(lease_id);
                    refund_job_slot();
                    if (pending_upload.valid()) {
                        try { pending_upload.get(); } catch (...) {}
                    }
#ifdef _WIN32
                    if (use_out_of_process_cuda(args_.ui_mode)) {
                        cuda_ipc::global_cuda_helper().reset();
                        std::fprintf(stderr, "[gpu] Isolated CUDA helper reset; will respawn fresh helper after backoff\n");
                        std::fflush(stderr);
                    } else
#endif
                    {
                        bool reset_ok = cuda_reset_device_native(plan_.gpu_profile.device_id);
                        std::fprintf(stderr, "[gpu] CUDA context recovery after error: %s\n", reset_ok ? "ok" : "failed");
                        std::fflush(stderr);
                    }
                    sleep_interruptible(3.0);
                    continue;
                }

                if (hb_dead) {
                    if (telemetry_) telemetry_->on_job_aborted(n, stage);
                    untrack_lease(lease_id);
                    refund_job_slot();
                    continue;
                }

                double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                auto known_closed = client_.mirror().get_closed_basins(n);
                std::unordered_set<std::string> seen_local;
                std::vector<std::pair<Layout, JsonValue>> survivors;
                int local_dedup_skip = 0;

                for (size_t ri = 0; ri < L_top.size(); ++ri) {
                    double Lv = L_top[ri];
                    if (!std::isfinite(Lv) || Lv > 1e100) continue;
                    std::string gh = layout_basin_hash(p_top[ri]);
                    if (seen_local.count(gh) || known_closed.count(gh)) {
                        if (known_closed.count(gh)) ++local_dedup_skip;
                        continue;
                    }
                    seen_local.insert(gh);
                    int oi = orig_idx[ri];

                    JsonValue meta = JsonValue::object();
                    meta["n"] = n;
                    meta["L"] = Lv;
                    meta["raw_L"] = Lv;
                    meta["min_gap"] = gap_top[ri];
                    meta["family"] = (oi >= 0 && oi < static_cast<int>(item_fams.size())) ? item_fams[oi] : fam;
                    meta["genome"] = (oi >= 0 && oi < static_cast<int>(genomes.size())) ? genomes[oi] : "";
                    meta["graph_hash"] = gh;
                    meta["stage"] = stage;
                    meta["closed"] = false;

                    survivors.emplace_back(p_top[ri], std::move(meta));
                    if (static_cast<int>(survivors.size()) >= max_emit) break;
                }

                double best_L = (!L_top.empty() && std::isfinite(L_top[0]) && L_top[0] < 1e100) ? L_top[0] : 1e300;
                if (telemetry_ && best_L < 1e100) {
                    telemetry_->on_candidate_progress(n, stage, best_L, L_main);
                }
                int feas_cnt = 0;
                for (double v : L_top) if (std::isfinite(v) && v < L_main * 1.05) ++feas_cnt;

                JsonValue stats = JsonValue::object();
                stats["attempts"] = attempts;
                stats["stage2_count"] = s2_cnt;
                stats["cpu_closed"] = 0;
                stats["feasible_count"] = feas_cnt;
                stats["wall_sec"] = wall_sec;
                stats["throughput"] = static_cast<double>(attempts) / std::max(1e-6, wall_sec);
                stats["best_L"] = (best_L < 1e100) ? best_L : 0.0;
                stats["best_delta_L"] = (best_L < 1e100) ? (L_main - best_L) : -999.0;

                if (stage == STAGE_SQUEEZE_REFINE) {
                    for (size_t i = 0; i < std::min<size_t>(6, survivors.size()); ++i) {
                        ckpt_.save_elite(n, survivors[i].first, survivors[i].second["L"].as_double());
                    }
                }

                const auto submit = tick();
                if (pending_upload.valid()) {
                    pending_upload.get();
                }
#ifdef _WIN32
                // Adaptive residual WDDM breathing gap after the CUDA burst (`done`):
                // short bursts (<=60ms) already yield 3-5ms during IPC + post-processing, avoiding
                // 15.6ms Windows timer-quantum sleeps while honoring explicit FAMILYFORGE_GPU_PACE_MS.
                {
                    static const int env_pace = []() {
                        std::string env_p = get_env_str("FAMILYFORGE_GPU_PACE_MS", "-1");
                        try { return std::clamp(std::stoi(env_p), -1, 500); }
                        catch (...) { return -1; }
                    }();
                    const double burst_ms = (done > launch) ? ((done - launch) * 1000.0) : 0.0;
                    const double pace_ms = (env_pace >= 0)
                        ? static_cast<double>(env_pace)
                        : ((burst_ms > 60.0) ? std::min(12.0, burst_ms * 0.08) : 2.5);
                    if (pace_ms > 0.0 && done > 0.0) {
                        double elapsed_gap_ms = (tick() - done) * 1000.0;
                        if (elapsed_gap_ms < pace_ms) {
                            std::this_thread::sleep_for(
                                std::chrono::duration<double, std::milli>(pace_ms - elapsed_gap_ms));
                        }
                    }
                }
#endif
                const auto dispatch = tick();

                pending_upload = std::async(
                    std::launch::async,
                    [this, lease_id, n, fam, stage, L_main, src_note, local_dedup_skip,
                     tick, trace, start, ready, launch, done, submit, dispatch,
                     surv = std::move(survivors), st = std::move(stats)]() mutable {
                        double uploaded = dispatch;
                        bool success = false;
                        try {
                            JsonValue cands = JsonValue::array();
                            detail::upload_survivors(surv.size(), [&](size_t i) {
                                auto& pr = surv[i];
                                pr.second["blob_hash"] = client_.upload_blob(encode_f64_layout(pr.first), n, "f64", true);
                            });
                            for (auto& pr : surv) cands.push_back(std::move(pr.second));
                            uploaded = tick();
                            auto rep = client_.report_job(lease_id, n, fam, stage, cands, st, true);
                            success = true;
                            std::printf("[gpu:%s] n=%d fam=%s B=%lld (%s) best_L=%.6f (vs %.6f) | %.0f/s in %.2fs sync_dedup=%d -> downstream=%lld\n",
                                        stage.c_str(), n, fam.c_str(),
                                        static_cast<long long>(st["attempts"].as_int()),
                                        src_note.c_str(),
                                        st["best_L"].as_double(), L_main,
                                        st["throughput"].as_double(),
                                        st["wall_sec"].as_double(),
                                        local_dedup_skip,
                                        static_cast<long long>(rep["enqueued_downstream"].as_int(0)));
                            std::fflush(stdout);
                        } catch (const std::exception& exc) {
                            std::fprintf(stderr, "[gpu:%s] report error on n=%d: %s\n", stage.c_str(), n, exc.what());
                            client_.release_lease(lease_id);
                            if (telemetry_) telemetry_->on_job_aborted(n, stage);
                        }
                        untrack_lease(lease_id);
                        if (trace->is_open() && dispatch < 300) {
                            *trace << start << ',' << stage << ',' << n << ',' << st["attempts"].as_int()
                                   << ',' << surv.size() << ',' << ready-start << ',' << launch-ready
                                   << ',' << done-launch << ',' << submit-done << ',' << dispatch-submit
                                   << ',' << dispatch-start << ',' << uploaded-dispatch << ',' << tick()-uploaded
                                   << ',' << success << std::endl;
                        }
                        record_done(true, 0);
                        if (telemetry_) {
                            telemetry_->on_job_finished(
                                n, stage,
                                st["best_L"].as_double(0.0),
                                L_main,
                                static_cast<int>(st["attempts"].as_int(1)),
                                st["wall_sec"].as_double(0.01),
                                0);
                        }
                    });
            }

            if (pending_upload.valid()) {
                pending_upload.get();
            }
        } catch (const std::exception& exc) {
            std::fprintf(stderr, "[gpu] fatal loop exception: %s\n", exc.what());
        }

        if (has_next && next_future.valid()) {
            try {
                auto pref = next_future.get();
                if (pref.has_value()) {
                    std::string lid = pref->resp["lease_id"].as_string();
                    client_.release_lease(lid);
                    untrack_lease(lid);
                }
            } catch (...) {}
        }
    }

    void run_cpu_slot(int slot_id) {
        struct ThreadExitGuard {
            NativeWorkerRunner* self;
            ~ThreadExitGuard() { self->mark_thread_finished(); }
        } guard{this};

        auto fast_closer = make_fast_konig_sqp_closer();

        try {
        while (!should_stop()) {
            if (telemetry_ && !telemetry_->wait_until_cpu_slot_active(slot_id, stop_)) break;
            if (!try_claim_job_slot()) break;

            JsonValue cpu_caps_req = plan_.cpu_caps;
            if (telemetry_) {
                cpu_caps_req["cpu_cores"] = telemetry_->target_cpu_threads();
            }

            JsonValue resp;
            try {
                resp = client_.lease_job(cpu_caps_req, args_.families, args_.lease_ttl_sec, args_.allow_auto_wave);
            } catch (const std::exception& exc) {
                refund_job_slot();
                std::fprintf(stderr, "[cpu-%d] lease retry (%s)\n", slot_id, exc.what());
                sleep_interruptible(2.5);
                continue;
            }

            if (!resp.contains("job") || resp["job"].is_null() || !resp["job"].is_object()) {
                refund_job_slot();
                if (!args_.allow_auto_wave && args_.max_jobs > 0) break;
                sleep_interruptible(1.5);
                continue;
            }

            std::string lease_id = resp["lease_id"].as_string();
            track_lease(lease_id);

            const JsonValue& job = resp["job"];
            int n = static_cast<int>(job["n"].as_int());
            std::string fam = job["family"].as_string();
            if (fam.empty()) fam = "mixed_all";
            std::string stage = job["stage"].as_string();
            uint64_t seed = static_cast<uint64_t>(std::max<int64_t>(1, job["seed"].as_int(1)));
            double L_main = get_main_L(n, job);
            auto t0 = std::chrono::steady_clock::now();
            if (telemetry_) {
                telemetry_->on_job_started(n, stage, L_main, client_.mirror().get_best_L(n, 0.0));
            }

            try {
                V3LeaseHeartbeater hb(
                    &client_, lease_id, n,
                    std::max(25.0, args_.lease_ttl_sec / 4.0),
                    args_.lease_ttl_sec);

                if (stage == STAGE_CLOSE_CERTIFY) {
                    JsonValue cands_out = JsonValue::array();
                    int job_wins = 0;
                    double best_L = 1e300;
                    int n_inputs = 0;

                    if (job.contains("input_items") && job["input_items"].is_array()) {
                        const auto& items = job["input_items"].arr_val;
                        n_inputs = static_cast<int>(items.size());
                        const auto closed_set = client_.mirror().get_closed_basins(n);

                        // Prefetch next blob asynchronously for multi-item jobs & overlap blob uploads
                        struct PendingUpload {
                            std::future<std::string> bh_fut;
                            JsonValue entry;
                            bool beats = false;
                        };
                        std::vector<PendingUpload> pending_uploads;
                        pending_uploads.reserve(items.size());

                        std::future<std::vector<uint8_t>> prefetch_fut;
                        size_t prefetch_idx = items.size();
                        auto start_prefetch = [&](size_t idx) {
                            while (idx < items.size()) {
                                std::string ih = items[idx]["graph_hash"].as_string();
                                std::string bh = items[idx]["blob_hash"].as_string();
                                if (!bh.empty() && (ih.empty() || closed_set.find(ih) == closed_set.end())) {
                                    prefetch_idx = idx;
                                    prefetch_fut = std::async(std::launch::async, [this, bh]() {
                                        return client_.get_blob(bh);
                                    });
                                    return;
                                }
                                ++idx;
                            }
                            prefetch_idx = items.size();
                        };
                        if (items.size() > 1) start_prefetch(0);

                        for (size_t item_i = 0; item_i < items.size(); ++item_i) {
                            const auto& it = items[item_i];
                            if (should_stop() ||
                                (telemetry_ && (telemetry_->is_paused() || !telemetry_->is_cpu_slot_active(slot_id))) ||
                                hb.is_canceled() || hb.is_expired()) break;
                            std::string in_hash = it["graph_hash"].as_string();
                            if (!in_hash.empty() && closed_set.find(in_hash) != closed_set.end()) {
                                continue;
                            }

                            std::vector<uint8_t> raw_b;
                            if (prefetch_idx == item_i && prefetch_fut.valid()) {
                                raw_b = prefetch_fut.get();
                            } else {
                                raw_b = client_.get_blob(it["blob_hash"].as_string());
                            }
                            if (item_i + 1 < items.size() && prefetch_idx <= item_i) {
                                start_prefetch(item_i + 1);
                            }

                            Layout p_cand = decode_f64_layout(raw_b.data(), raw_b.size(), n);
                            double L_ref = client_.mirror().get_best_L(n, L_main);

                            CloseResult cl = hybrid_close_candidate_cpp(
                                p_cand, L_ref, 0.020, 20, 8, 105, args_.cpu_close_budget_sec);

                            best_L = std::min(best_L, cl.L_best);
                            if (telemetry_) telemetry_->on_candidate_progress(n, stage, best_L, L_main);
                            std::string gh_out = layout_basin_hash(cl.p_best);
                            auto encoded_out = encode_f64_layout(cl.p_best);
                            auto up_fut = std::async(std::launch::async, [this, enc = std::move(encoded_out), n]() {
                                return client_.upload_blob(enc, n, "f64", true);
                            });

                            NativeCertReport cr;
                            bool beats = false;
                            // Run native C++ official MPFR+GMP interval-escalating certification check
                            // (overlapped with WebSocket blob upload!) whenever competitive or beating main.
                            if (cl.L_best <= L_main + 1e-4) {
                                cr = certify_single_candidate_native(n, cl.p_best, L_main);
                                beats = cr.certified && cr.beats_main;
                            }

                            std::string ifam = it["family"].as_string();
                            if (ifam.empty()) ifam = fam;

                            JsonValue entry = JsonValue::object();
                            entry["n"] = n;
                            entry["L"] = cl.L_best;
                            entry["raw_L"] = it["L"].as_double(cl.L_best);
                            entry["min_gap"] = cl.min_gap;
                            entry["family"] = ifam;
                            entry["genome"] = it["genome"].as_string();
                            entry["graph_hash"] = gh_out;
                            entry["stage"] = STAGE_CLOSE_CERTIFY;
                            entry["closed"] = true;
                            entry["certified_literal"] = cr.certified ? cr.L_literal : "";
                            entry["certified_pandas"] = cr.certified ? cr.L_pandas : "";
                            entry["beats_main"] = beats;
                            entry["delta_mm"] = cr.certified ? cr.delta_mm : 0.0;
                            entry["csv_text"] = beats ? cr.csv_text : "";

                            client_.mirror().mark_basin_closed(n, in_hash);
                            client_.mirror().mark_basin_closed(n, gh_out);
                            ckpt_.save_elite(n, cl.p_best, cl.L_best);

                            if (beats) {
                                if (ckpt_.record_certified_win(n, cr.csv_text, cr.L_double, cr.delta_mm, ifam)) {
                                    ++job_wins;
                                }
                                std::printf("  *** [cpu-%d] CERTIFIED STRICT WIN n=%d (%s): L_lit=%s delta=%.4fmm ***\n",
                                            slot_id, n, ifam.c_str(),
                                            cr.L_literal.substr(0, 14).c_str(), cr.delta_mm);
                                std::fflush(stdout);
                            }
                            pending_uploads.push_back({std::move(up_fut), std::move(entry), beats});
                        }
                        if (prefetch_fut.valid()) {
                            try { (void)prefetch_fut.get(); } catch (...) {}
                        }
                        for (auto& pu : pending_uploads) {
                            pu.entry["blob_hash"] = pu.bh_fut.get();
                            if (pu.beats) {
                                JsonValue single_arr = JsonValue::array();
                                single_arr.push_back(pu.entry);
                                client_.stream_candidates(lease_id, n, fam, STAGE_CLOSE_CERTIFY, single_arr);
                            }
                            cands_out.push_back(std::move(pu.entry));
                        }
                    }

                    if (hb.is_expired()) {
                        if (telemetry_) telemetry_->on_job_aborted(n, stage);
                        untrack_lease(lease_id);
                        refund_job_slot();
                        continue;
                    }
                    if ((hb.is_canceled() || should_stop() ||
                         (telemetry_ && (telemetry_->is_paused() || !telemetry_->is_cpu_slot_active(slot_id)))) &&
                        cands_out.arr_val.empty()) {
                        client_.release_lease(lease_id);
                        if (telemetry_) telemetry_->on_job_aborted(n, stage);
                        untrack_lease(lease_id);
                        refund_job_slot();
                        continue;
                    }

                    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    int closed_cnt = static_cast<int>(cands_out.arr_val.size());
                    JsonValue stats = JsonValue::object();
                    stats["attempts"] = n_inputs;
                    stats["stage2_count"] = 0;
                    stats["cpu_closed"] = closed_cnt;
                    stats["feasible_count"] = closed_cnt;
                    stats["wall_sec"] = wall_sec;
                    stats["throughput"] = static_cast<double>(std::max(1, closed_cnt)) / std::max(1e-6, wall_sec);
                    stats["best_L"] = (best_L < 1e100) ? best_L : 0.0;
                    stats["best_delta_L"] = (best_L < 1e100) ? (L_main - best_L) : -999.0;

                    client_.report_job(lease_id, n, fam, STAGE_CLOSE_CERTIFY, cands_out, stats, true);
                    std::printf("[cpu-%d:close] n=%d closed=%d best_L=%.6f (dL=%+.6f) in %.2fs\n",
                                slot_id, n, closed_cnt,
                                (best_L < 1e100 ? best_L : 0.0),
                                (best_L < 1e100 ? (L_main - best_L) : 0.0),
                                wall_sec);
                    std::fflush(stdout);
                    untrack_lease(lease_id);
                    record_done(false, job_wins);
                    if (telemetry_) {
                        telemetry_->on_job_finished(
                            n, STAGE_CLOSE_CERTIFY,
                            (best_L < 1e100 ? best_L : 0.0),
                            L_main,
                            std::max(1, n_inputs),
                            wall_sec,
                            job_wins);
                    }

                } else if (stage == STAGE_FAMILY_SEARCH) {
                    int pack_sz = static_cast<int>(job["batch_size"].as_int(64));
                    if (pack_sz <= 0 || pack_sz > 256) pack_sz = 64;
                    auto parents = gather_parents(n, resp);
                    auto known = client_.mirror().get_closed_basins(n);
                    double best_L_live = client_.mirror().get_best_L(n, L_main);

                    auto res_fs = run_cpu_family_search_cpp(
                        n, fam, L_main, best_L_live, seed, pack_sz, parents, known,
                        bank_.layouts.empty() ? nullptr : &bank_,
                        2, 20, fast_closer);

                    if (hb.is_expired() || hb.is_canceled() || should_stop() ||
                        (telemetry_ && (telemetry_->is_paused() || !telemetry_->is_cpu_slot_active(slot_id)))) {
                        if (!hb.is_expired()) client_.release_lease(lease_id);
                        if (telemetry_) telemetry_->on_job_aborted(n, stage);
                        untrack_lease(lease_id);
                        refund_job_slot();
                        continue;
                    }

                    auto pack_bytes = encode_f32_pack(res_fs.pack, n);
                    std::string pack_hash = client_.upload_blob(pack_bytes, n, "f32", true);

                    JsonValue fs_cands = JsonValue::array();
                    int fs_wins = 0;
                    for (const auto& dc : res_fs.direct_closed) {
                        std::string bh_dc = client_.upload_blob(encode_f64_layout(dc.p_best), n, "f64", true);
                        NativeCertReport cr_dc;
                        bool beats_dc = false;
                        if (dc.L_best < L_main - 1e-10) {
                            cr_dc = certify_single_candidate_native(n, dc.p_best, L_main);
                            beats_dc = cr_dc.certified && cr_dc.beats_main;
                        }
                        JsonValue entry = JsonValue::object();
                        entry["n"] = n;
                        entry["L"] = dc.L_best;
                        entry["raw_L"] = dc.L_best;
                        entry["min_gap"] = dc.min_gap;
                        entry["family"] = fam;
                        entry["genome"] = dc.genome;
                        entry["graph_hash"] = dc.graph_hash;
                        entry["blob_hash"] = bh_dc;
                        entry["stage"] = STAGE_FAMILY_SEARCH;
                        entry["closed"] = true;
                        entry["certified_literal"] = cr_dc.certified ? cr_dc.L_literal : "";
                        entry["certified_pandas"] = cr_dc.certified ? cr_dc.L_pandas : "";
                        entry["beats_main"] = beats_dc;
                        entry["delta_mm"] = cr_dc.certified ? cr_dc.delta_mm : 0.0;
                        entry["csv_text"] = beats_dc ? cr_dc.csv_text : "";

                        client_.mirror().mark_basin_closed(n, dc.graph_hash);
                        ckpt_.save_elite(n, dc.p_best, dc.L_best);
                        if (beats_dc) {
                            if (ckpt_.record_certified_win(n, cr_dc.csv_text, cr_dc.L_double, cr_dc.delta_mm, fam)) {
                                ++fs_wins;
                            }
                            std::printf("  *** [cpu-%d] CERTIFIED STRICT WIN (direct Konig+SQP) n=%d (%s): L_lit=%s delta=%.4fmm ***\n",
                                        slot_id, n, fam.c_str(),
                                        cr_dc.L_literal.substr(0, 14).c_str(), cr_dc.delta_mm);
                            std::fflush(stdout);
                        }
                        fs_cands.push_back(std::move(entry));
                    }

                    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    int seed_count = static_cast<int>(res_fs.pack.size());
                    JsonValue stats = JsonValue::object();
                    stats["attempts"] = res_fs.attempts;
                    stats["stage2_count"] = 0;
                    stats["cpu_closed"] = static_cast<int>(fs_cands.arr_val.size());
                    stats["feasible_count"] = seed_count;
                    stats["wall_sec"] = wall_sec;
                    stats["throughput"] = static_cast<double>(res_fs.attempts) / std::max(1e-6, wall_sec);
                    stats["best_L"] = res_fs.seed_best_L;
                    stats["best_delta_L"] = L_main - res_fs.seed_best_L;

                    client_.report_job(
                        lease_id, n, fam, STAGE_FAMILY_SEARCH, fs_cands, stats,
                        true, pack_hash, seed_count, res_fs.seed_best_L);

                    std::printf("[cpu-%d:family] n=%d fam=%s seeds=%d direct_sqp=%zu (dedup_skip=%d) est_L=%.4f in %.2fs -> queued GPU pack\n",
                                slot_id, n, fam.c_str(), seed_count,
                                fs_cands.arr_val.size(), res_fs.skipped_known_basins,
                                res_fs.seed_best_L, wall_sec);
                    std::fflush(stdout);
                    untrack_lease(lease_id);
                    record_done(false, fs_wins);
                    if (telemetry_) {
                        telemetry_->on_job_finished(
                            n, STAGE_FAMILY_SEARCH,
                            res_fs.seed_best_L,
                            L_main,
                            std::max(1, res_fs.attempts),
                            wall_sec,
                            fs_wins);
                    }
                } else {
                    client_.release_lease(lease_id);
                    if (telemetry_) telemetry_->on_job_aborted(n, stage);
                    untrack_lease(lease_id);
                    refund_job_slot();
                }
            } catch (const std::exception& exc) {
                std::fprintf(stderr, "[cpu-%d] job error on n=%d (%s): %s\n",
                             slot_id, n, stage.c_str(), exc.what());
                std::fflush(stderr);
                client_.release_lease(lease_id);
                if (telemetry_) telemetry_->on_job_aborted(n, stage);
                untrack_lease(lease_id);
                refund_job_slot();
            }
        }
        } catch (const std::exception& fatal_exc) {
            std::fprintf(stderr, "[cpu-%d] fatal slot exception: %s\n", slot_id, fatal_exc.what());
            std::fflush(stderr);
        }
    }

    FamilyForgeV3Client& client_;
    LocalCheckpointManager& ckpt_;
    WorkerPlan plan_;
    const MainBank& bank_;
    WorkerArgs args_;
    WorkerTelemetry* telemetry_ = nullptr;

    std::atomic<bool> stop_{false};
    std::mutex mu_;
    std::set<std::string> active_leases_;
    int claimed_jobs_ = 0;
    int completed_jobs_ = 0;
    int gpu_jobs_ = 0;
    int cpu_jobs_ = 0;
    int certified_wins_ = 0;
    int finished_threads_ = 0;
};

// ---------------------------------------------------------------------------
// Deterministic In-Process Native Benchmark Suite (`--self-bench <out.json>`)
// ---------------------------------------------------------------------------
MainBank make_synthetic_bank() {
    MainBank b;
    for (int n = 1; n <= 200; ++n) {
        int k = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(n))));
        Layout p(n);
        for (int i = 0; i < n; ++i) {
            p[i] = {(i % k) - 0.5 * (k - 1), (i / k) - 0.5 * (k - 1), 0.0};
        }
        b.sides[n] = bounding_extent(p);
        b.layouts[n] = std::move(p);
    }
    return b;
}

int run_self_benchmark(const WorkerArgs& args) {
    auto csv_path = resolve_merged_csv_path(args.merged_csv);
    auto t0 = std::chrono::steady_clock::now();
    MainBank bank = std::filesystem::exists(csv_path)
        ? load_main_merged_csv(csv_path.string())
        : make_synthetic_bank();
    double load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    JsonValue out = JsonValue::object();
    out["merged_load_sec"] = load_sec;
    out["official_score"] = bank.official_score;

    // 1. CPU family_search on n=147 (64-seed pack, matched seed=101)
    std::vector<Layout> parents147 = {
        bank.layouts.at(147), bank.layouts.at(148), bank.layouts.at(172), bank.layouts.at(124)
    };
    double L147 = bank.sides.at(147);

    auto fast_closer = make_fast_konig_sqp_closer();
    auto t_dual = std::chrono::steady_clock::now();
    auto fs_dual = run_cpu_family_search_cpp(
        147, "dual_axis_konig", L147, L147, 101, 64, parents147, {}, &bank, 2, 20, fast_closer);
    double dual_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dual).count();

    auto t_tri = std::chrono::steady_clock::now();
    auto fs_tri = run_cpu_family_search_cpp(
        147, "soft_triple_konig", L147, L147, 101, 64, parents147, {}, &bank, 2, 20, fast_closer);
    double tri_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_tri).count();

    out["cpu_family_dual_axis_n147_sec"] = dual_sec;
    out["cpu_family_dual_axis_n147_best_L"] = fs_dual.seed_best_L;
    out["cpu_family_soft_triple_n147_sec"] = tri_sec;
    out["cpu_family_soft_triple_n147_best_L"] = fs_tri.seed_best_L;

    // 2. Pure CUDA GPU Stage 1 & Stage 2 on n=147 (matched B1=1024, steps=280; B2=64, 6x24)
    if (cuda_is_available_native()) {
        auto prof = detect_cuda_profile_native(147, 0);
        prof.stage1_steps = 280;
        prof.stage2_alm_outer = 6;
        prof.stage2_lbfgs_iters = 24;

        // Warmup CUDA context + scratch pool once
        (void)relax_stage1_only_cuda(fs_dual.pack, L147, prof, 128, 16, 7ULL);
        (void)relax_stage2_only_cuda({fs_dual.pack[0]}, L147, prof);

        auto t_s1 = std::chrono::steady_clock::now();
        auto s1 = relax_stage1_only_cuda(fs_dual.pack, L147, prof, 1024, 64, 101ULL);
        double s1_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_s1).count();

        auto t_s2 = std::chrono::steady_clock::now();
        auto s2 = relax_stage2_only_cuda(s1.p_top, L147, prof);
        double s2_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_s2).count();

        out["gpu_name"] = prof.name;
        out["gpu_stage1_n147_B1024_sec"] = s1_sec;
        out["gpu_stage1_n147_layouts_per_sec"] = 1024.0 / std::max(1e-6, s1_sec);
        out["gpu_stage1_n147_best_L"] = s1.L_top[0];
        out["gpu_stage2_n147_B64_sec"] = s2_sec;
        out["gpu_stage2_n147_layouts_per_sec"] = 64.0 / std::max(1e-6, s2_sec);
        out["gpu_stage2_n147_best_L"] = s2.L_top[0];
        out["gpu_stage2_n147_max_ov"] = sat_max_overlap(s2.p_top[0]);
    }

    // 3. CPU Exact Closer (`hybrid_close_candidate_cpp`) on perturbed n=26, n=39, n=147 + CSV certification
    JsonValue close_arr = JsonValue::array();
    for (int n_test : {26, 39, 147}) {
        Layout pert = center_box(bank.layouts.at(n_test)).first;
        for (auto& s : pert) { s.x *= 0.996; s.y *= 0.996; }
        double L_m = bank.sides.at(n_test);
        auto tc = std::chrono::steady_clock::now();
        auto cl = hybrid_close_candidate_cpp(pert, L_m, 0.020, 20, 8, 105, 12.0);
        double c_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc).count();
        auto cert = certify_single_candidate_native(n_test, cl.p_best, L_m + 0.05);

        JsonValue item = JsonValue::object();
        item["n"] = n_test;
        item["main_L"] = L_m;
        item["closed_L"] = cl.L_best;
        item["min_gap"] = cl.min_gap;
        item["sec"] = c_sec;
        item["native_certified"] = cert.certified;
        item["L_literal"] = cert.L_literal;
        item["csv_text"] = cert.csv_text;
        close_arr.push_back(std::move(item));
    }
    out["cpu_close_cases"] = std::move(close_arr);

    std::ofstream f(args.self_bench_out, std::ios::binary | std::ios::trunc);
    std::string dumped = out.dump();
    f.write(dumped.data(), static_cast<std::streamsize>(dumped.size()));
    f.close();
    std::printf("[v3-native] Self-benchmark written to %s\n", args.self_bench_out.c_str());
    return 0;
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --ui                       Launch native Windows GUI (token login, live score/targets/stats, Start/Stop)\n"
        "  --autostart                In GUI mode, start running jobs immediately upon login (default: wait for Start)\n"
        "  --no-autostart             In GUI mode, open paused and wait for Start button\n"
        "  --logout                   Clear locally saved (DPAPI) worker token before starting\n"
        "  --server-url <url>         FamilyForge v3 server URL (alias: --server; overrides saved setting)\n"
        "  --auth-token <token>       Bearer token (alias: --token; overrides saved DPAPI token)\n"
        "  --checkpoint-dir <dir>     Local blob cache & elite checkpoint directory (default: ./forge_ckpt)\n"
        "  --worker-id <id>           Explicit worker ID (default: stable persisted <host>-<device>)\n"
        "  --role <role>              auto | gpu | cpu | hybrid | comma-separated stages\n"
        "  --cpu-workers <N>          Number of native C++ CPU worker threads (alias: --threads; default: auto)\n"
        "  --device <dev>             cuda | cuda:0 | metal | metal:0 | cpu\n"
        "  --merged-csv <path>        Path to baseline baseline.csv\n"
        "  --families <csv>           Optional comma-separated family filter\n"
        "  --batch-size <B>           Stage-1 GPU batch size override\n"
        "  --lease-ttl <sec>          Lease TTL in seconds (default: 600)\n"
        "  --cpu-close-budget <sec>   Per-candidate CPU close budget in seconds (default: 32.0)\n"
        "  --max-jobs <N>             Stop after N completed jobs (0 = run continuously)\n"
        "  --no-auto-wave             Disable server UCB auto-wave synthesis when queue is empty\n"
        "  --no-seed-targets          Skip initial target seeding check\n"
        "  --self-bench <json_path>   Run deterministic pure-C++/CUDA benchmark suite and write JSON\n",
        prog);
}

std::string sanitize_id_part(std::string s) {
    for (const char* pref : {"NVIDIA_GeForce_", "NVIDIA_", "Native_"}) {
        size_t plen = std::strlen(pref);
        if (s.rfind(pref, 0) == 0 && s.size() > plen) {
            s = s.substr(plen);
            break;
        }
    }
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_') {
            out.push_back(c);
        } else if (c == ' ' || c == '.') {
            out.push_back('_');
        }
    }
    if (out.size() > 28) out.resize(28);
    return out.empty() ? "worker" : out;
}

std::string resolve_stable_worker_id(const std::filesystem::path& ckpt_dir, const std::string& device_label) {
    std::string short_dev = sanitize_id_part(device_label);
    std::filesystem::path id_file = ckpt_dir / ("worker_id_" + short_dev + ".txt");
    std::error_code ec;
    if (std::filesystem::exists(id_file, ec)) {
        std::ifstream f(id_file);
        std::string saved;
        if (std::getline(f, saved)) {
            size_t a = saved.find_first_not_of(" \t\r\n");
            if (a != std::string::npos) {
                size_t b = saved.find_last_not_of(" \t\r\n");
                saved = saved.substr(a, b - a + 1);
                if (!saved.empty()) return saved;
            }
        }
    }
    std::string generated = sanitize_id_part(get_hostname_str()) + "-" + short_dev;
    std::filesystem::create_directories(ckpt_dir, ec);
    std::ofstream out(id_file, std::ios::trunc);
    if (out.is_open()) {
        out << generated << "\n";
    }
    return generated;
}

int entry_main(int argc, char** argv) {
#ifdef _WIN32
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cuda-helper") == 0) {
            return cuda_ipc::run_cuda_helper_stdio();
        }
    }
#endif
    WorkerArgs args;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for argument " + a);
            return std::string(argv[++i]);
        };
        if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (a == "--ui") {
            args.ui_mode = true;
        } else if (a == "--autostart") {
            args.autostart = true;
        } else if (a == "--no-autostart" || a == "--start-paused") {
            args.autostart = false;
        } else if (a == "--logout") {
            args.logout_saved_token = true;
        } else if (a == "--server-url" || a == "--server") {
            args.server_url = next_val();
            args.server_url_explicit = true;
        } else if (a == "--auth-token" || a == "--token") {
            args.auth_token = next_val();
            args.auth_token_explicit = true;
        } else if (a == "--checkpoint-dir") {
            args.checkpoint_dir = next_val();
            args.checkpoint_dir_explicit = true;
        } else if (a == "--worker-id") {
            args.worker_id = next_val();
            args.worker_id_explicit = true;
        } else if (a == "--role") {
            args.role = next_val();
            args.role_explicit = true;
        } else if (a == "--cpu-workers" || a == "--threads") {
            args.cpu_workers = std::stoi(next_val());
            args.cpu_workers_explicit = true;
        } else if (a == "--device") {
            args.device_str = next_val();
            args.device_explicit = true;
        } else if (a == "--merged-csv") {
            args.merged_csv = next_val();
            args.merged_csv_explicit = true;
        } else if (a == "--families") {
            args.families_raw = next_val();
            args.families = split_csv_list(args.families_raw);
            args.families_explicit = true;
        } else if (a == "--batch-size") {
            args.batch_size = std::stoi(next_val());
            args.batch_size_explicit = true;
        } else if (a == "--lease-ttl") {
            args.lease_ttl_sec = std::stoi(next_val());
            args.lease_ttl_explicit = true;
        } else if (a == "--cpu-close-budget") {
            args.cpu_close_budget_sec = std::stod(next_val());
            args.cpu_close_budget_explicit = true;
        } else if (a == "--max-jobs") {
            args.max_jobs = std::stoi(next_val());
        } else if (a == "--no-auto-wave") {
            args.allow_auto_wave = false;
        } else if (a == "--no-seed-targets") {
            args.seed_targets_if_empty = false;
        } else if (a == "--self-bench") {
            args.self_bench_out = next_val();
        } else if (a == "--enable-mps") {
            // Accepted for CLI compatibility with Python worker
        } else if (a == "--hf-repo-id" || a == "--hf-token") {
            (void)next_val();  // Accepted for CLI compatibility
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    try {
        if (!args.self_bench_out.empty()) {
            return run_self_benchmark(args);
        }

#ifdef _WIN32
        if (args.logout_saved_token) {
            dpapi_clear_token();
        }

        if (args.ui_mode) {
            // Load persisted GUI settings first; explicit command-line args always override saved values.
            SavedUiSettings saved = load_ui_settings();
            if (!args.server_url_explicit) {
                args.server_url = !saved.server_url.empty() ? saved.server_url : "https://forge.kjt.lol";
            }
            if (!args.role_explicit && !saved.role.empty()) {
                args.role = saved.role;
            }
            if (!args.cpu_workers_explicit && saved.cpu_workers >= 0) {
                args.cpu_workers = saved.cpu_workers;
            }
            if (!args.checkpoint_dir_explicit && !saved.checkpoint_dir.empty()) {
                args.checkpoint_dir = saved.checkpoint_dir;
            }
            if (!args.worker_id_explicit && !saved.worker_id.empty()) {
                args.worker_id = saved.worker_id;
            }
            if (!args.device_explicit && !saved.device_str.empty()) {
                args.device_str = saved.device_str;
            }
            if (!args.merged_csv_explicit && !saved.merged_csv.empty()) {
                args.merged_csv = saved.merged_csv;
            }
            if (!args.families_explicit && !saved.families_csv.empty()) {
                args.families_raw = saved.families_csv;
                args.families = split_csv_list(saved.families_csv);
            }
            if (!args.batch_size_explicit && saved.batch_size > 0) {
                args.batch_size = saved.batch_size;
            }
            if (!args.lease_ttl_explicit && saved.lease_ttl_sec > 0) {
                args.lease_ttl_sec = saved.lease_ttl_sec;
            }
            if (!args.cpu_close_budget_explicit && saved.cpu_close_budget_sec > 0.0) {
                args.cpu_close_budget_sec = saved.cpu_close_budget_sec;
            }
        }
#endif

        std::signal(SIGINT, on_posix_signal);
        std::signal(SIGTERM, on_posix_signal);
#ifdef _WIN32
        SetConsoleCtrlHandler(on_win_ctrl, TRUE);
#endif

        WorkerPlan plan = resolve_worker_plan_native(args);
        if (args.worker_id.empty()) {
            args.worker_id = resolve_stable_worker_id(args.checkpoint_dir, plan.device_label);
        }

#ifdef _WIN32
        if (args.ui_mode) {
            SavedUiSettings prev_saved = load_ui_settings();
            SavedUiSettings to_save;
            to_save.server_url = args.server_url;
            to_save.role = args.role;
            to_save.cpu_workers = args.cpu_workers;
            to_save.checkpoint_dir = args.checkpoint_dir.string();
            to_save.worker_id = args.worker_id_explicit ? args.worker_id : prev_saved.worker_id;
            to_save.device_str = args.device_str;
            to_save.merged_csv = args.merged_csv.string();
            to_save.families_csv = args.families_raw;
            to_save.batch_size = args.batch_size;
            to_save.lease_ttl_sec = args.lease_ttl_sec;
            to_save.cpu_close_budget_sec = args.cpu_close_budget_sec;
            save_ui_settings(to_save);
        }
#endif

        MainBank bank;
        auto csv_path = resolve_merged_csv_path(args.merged_csv);
        if (std::filesystem::exists(csv_path)) {
            bank = load_main_merged_csv(csv_path.string());
        }

        JsonValue primary_caps = !plan.gpu_roles.empty() ? plan.gpu_caps : plan.cpu_caps;

#ifdef _WIN32
        if (args.ui_mode) {
            if (!plan.cpu_roles.empty()) {
                plan.cpu_workers = std::clamp(plan.cpu_workers > 0 ? plan.cpu_workers : 1, 1, std::max(1, plan.total_cores));
                plan.cpu_caps["cpu_cores"] = plan.cpu_workers;
            }
            std::string eff_role = (!plan.gpu_roles.empty() && !plan.cpu_roles.empty())
                ? "hybrid"
                : (!plan.gpu_roles.empty() ? "gpu" : "cpu");

            Win32UiAppHooks hooks;
            hooks.server_url = args.server_url;
            hooks.initial_token = args.logout_saved_token ? "" : args.auth_token;
            hooks.autostart = args.autostart;
            hooks.cpu_threads = std::max(1, plan.cpu_workers);
            hooks.max_cpu_threads = std::max(1, plan.total_cores);
            hooks.cpu_slider_enabled = !plan.cpu_roles.empty();
            hooks.role_label = eff_role;
            hooks.has_gpu = plan.has_gpu && !plan.gpu_roles.empty();
            hooks.gpu_device_id = plan.gpu_profile.device_id;
            hooks.initial_main_score = (bank.official_score > 0.1) ? bank.official_score : 22.06121074;
            hooks.on_cpu_threads_changed = [](int new_threads) {
                SavedUiSettings s = load_ui_settings();
                s.cpu_workers = new_threads;
                save_ui_settings(s);
            };

            hooks.verify_token = [&](const std::string& tok, JsonValue* st_out) -> std::string {
                try {
                    FamilyForgeV3Client probe(
                        args.server_url, tok, args.checkpoint_dir,
                        args.worker_id, plan.device_label, primary_caps, 12000);
                    JsonValue st = probe.get_stats();
                    if (st_out) *st_out = std::move(st);
                    return "";
                } catch (const std::exception& exc) {
                    std::string msg = exc.what();
                    if (msg.find("401") != std::string::npos) {
                        return "Invalid worker token (401 Unauthorized).";
                    }
                    return "Connection error: " + msg.substr(0, 72);
                }
            };

            struct RunningUiSession {
                std::shared_ptr<WorkerTelemetry> tel_ptr;
                LocalCheckpointManager ckpt;
                FamilyForgeV3Client client;
                NativeWorkerRunner runner;
                std::atomic<bool> poll_stop{false};
                std::thread worker_thread;
                std::thread stats_thread;

                RunningUiSession(
                    const WorkerArgs& a,
                    const std::string& tok,
                    const WorkerPlan& pl,
                    const MainBank& bk,
                    const JsonValue& caps,
                    std::shared_ptr<WorkerTelemetry> tel)
                    : tel_ptr(std::move(tel)),
                      ckpt(a.checkpoint_dir),
                      client(a.server_url, tok, a.checkpoint_dir, a.worker_id, pl.device_label, caps),
                      runner(client, ckpt, pl, bk, a, tel_ptr.get()) {}
            };

            hooks.start_worker_session = [&](const std::string& tok, std::shared_ptr<WorkerTelemetry> tel) -> std::function<void()> {
                auto sess = std::make_shared<RunningUiSession>(args, tok, plan, bank, primary_caps, tel);
                if (args.seed_targets_if_empty && !bank.layouts.empty()) {
                    try { seed_server_targets_if_needed(sess->client, bank); } catch (...) {}
                }
                sess->worker_thread = std::thread([sess]() {
                    try { (void)sess->runner.run(); } catch (...) {}
                });
                sess->stats_thread = std::thread([sess]() {
                    auto& t = *sess->tel_ptr;
                    while (!sess->poll_stop.load() && !t.quit_requested() && !t.logout_requested()) {
                        for (int i = 0; i < 40; ++i) {
                            if (sess->poll_stop.load() || t.quit_requested() || t.logout_requested()) return;
                            std::this_thread::sleep_for(std::chrono::milliseconds(100));
                        }
                        try {
                            JsonValue st = sess->client.get_stats();
                            t.apply_server_stats(st);
                        } catch (...) {}
                    }
                });
                return [sess]() {
                    sess->poll_stop.store(true);
                    sess->runner.request_stop();
                    // runner.run() owns the sync thread and joins it after
                    // draining leases. Concurrent joins from the UI are unsafe.
                    if (sess->stats_thread.joinable()) sess->stats_thread.join();
                    if (sess->worker_thread.joinable()) sess->worker_thread.join();
                };
            };

            return run_win32_worker_ui(hooks);
        }
#else
        if (args.ui_mode) {
            std::fprintf(stderr, "Error: --ui native Win32 window is only available on Windows builds.\n");
            return 2;
        }
#endif

        if (args.auth_token.empty()) {
            std::fprintf(stderr, "Error: --auth-token (or env FAMILYFORGE_TOKEN / AUTH_TOKEN) is required.\n");
            return 2;
        }

        LocalCheckpointManager ckpt(args.checkpoint_dir);
        FamilyForgeV3Client client(
            args.server_url,
            args.auth_token,
            args.checkpoint_dir,
            args.worker_id,
            plan.device_label,
            primary_caps);

        if (!client.health()) {
            throw std::runtime_error("FamilyForge v3 server health check failed: " + args.server_url);
        }

        if (args.seed_targets_if_empty && !bank.layouts.empty()) {
            seed_server_targets_if_needed(client, bank);
        }

        auto join_roles = [](const std::vector<std::string>& r) {
            std::string s = "[";
            for (size_t i = 0; i < r.size(); ++i) {
                if (i) s += ", ";
                s += r[i];
            }
            return s + "]";
        };

        std::printf("[v3-native] Connected to %s as %s\n"
                    "            GPU roles=%s (%s) | CPU roles=%s (%d threads / %d cores) | main_bank=%zu\n",
                    args.server_url.c_str(),
                    args.worker_id.c_str(),
                    join_roles(plan.gpu_roles).c_str(),
                    plan.device_label.c_str(),
                    join_roles(plan.cpu_roles).c_str(),
                    plan.cpu_workers,
                    plan.total_cores,
                    bank.layouts.size());
        std::fflush(stdout);

        NativeWorkerRunner runner(client, ckpt, plan, bank, args);
        JsonValue summary = runner.run();
        std::printf("[v3-native] Summary: %s\n", summary.dump().c_str());
        std::fflush(stdout);
        return 0;
    } catch (const std::exception& exc) {
        std::fprintf(stderr, "[v3-native] Fatal error: %s\n", exc.what());
        return 1;
    }
}

}  // namespace
}  // namespace ff

#if defined(_WIN32) && defined(FF_WIN32_GUI_SUBSYSTEM)
namespace {
wchar_t g_crash_log_path[MAX_PATH] = {};

void format_utc_iso(char* buf, size_t cap) {
    SYSTEMTIME st{};
    GetSystemTime(&st);
    std::snprintf(buf, cap, "%04u-%02u-%02uT%02u:%02u:%02u.%03uZ",
                  st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond, st.wMilliseconds);
}

LONG WINAPI on_unhandled_seh(EXCEPTION_POINTERS* ep) {
    char ts[48] = {};
    format_utc_iso(ts, sizeof(ts));
    unsigned long code = (ep && ep->ExceptionRecord) ? ep->ExceptionRecord->ExceptionCode : 0UL;
    void* addr = (ep && ep->ExceptionRecord) ? ep->ExceptionRecord->ExceptionAddress : nullptr;
    char msg[256] = {};
    int len = std::snprintf(msg, sizeof(msg),
                            "[%s] [FATAL SEH] pid=%lu code=0x%08lX addr=%p\r\n",
                            ts, static_cast<unsigned long>(GetCurrentProcessId()), code, addr);
    if (len > 0) {
        bool wrote = false;
        int err_fd = _fileno(stderr);
        if (err_fd >= 0) {
            intptr_t osf = _get_osfhandle(err_fd);
            if (osf != -1 && reinterpret_cast<HANDLE>(osf) != INVALID_HANDLE_VALUE) {
                DWORD written = 0;
                if (WriteFile(reinterpret_cast<HANDLE>(osf), msg, static_cast<DWORD>(len), &written, nullptr)) {
                    FlushFileBuffers(reinterpret_cast<HANDLE>(osf));
                    wrote = true;
                }
            }
        }
        if (!wrote && g_crash_log_path[0] != L'\0') {
            HANDLE hf = CreateFileW(g_crash_log_path, FILE_APPEND_DATA,
                                    FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                    OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (hf != INVALID_HANDLE_VALUE) {
                DWORD written = 0;
                WriteFile(hf, msg, static_cast<DWORD>(len), &written, nullptr);
                FlushFileBuffers(hf);
                CloseHandle(hf);
            }
        }
    }
    return EXCEPTION_CONTINUE_SEARCH;
}
}  // namespace

int WINAPI WinMain(HINSTANCE, HINSTANCE, LPSTR, int) {
    if (const wchar_t* cmdline = GetCommandLineW()) {
        if (std::wcsstr(cmdline, L"--cuda-helper") != nullptr) {
            return ff::cuda_ipc::run_cuda_helper_stdio();
        }
    }
    {
        std::error_code ec;
        auto log_dir = ff::default_dpapi_token_path().parent_path();
        std::filesystem::create_directories(log_dir, ec);
        auto log_file = log_dir / "worker.log";
        auto crash_file = log_dir / "worker.crash.log";
        std::wstring wcrash = crash_file.wstring();
        if (wcrash.size() < MAX_PATH) {
            wcscpy_s(g_crash_log_path, wcrash.c_str());
        }
        SetUnhandledExceptionFilter(on_unhandled_seh);

        if (AttachConsole(ATTACH_PARENT_PROCESS)) {
            FILE* fp = nullptr;
            freopen_s(&fp, "CONOUT$", "w", stdout);
        }
        // Always persist GUI stderr to worker.log with _SH_DENYNO (FILE_SHARE_READ | FILE_SHARE_WRITE)
        // so crash diagnostics, GPU recovery logs, and duplicate-launch notices are always captured on disk.
        if (std::filesystem::exists(log_file, ec) &&
            std::filesystem::file_size(log_file, ec) > 8 * 1024 * 1024) {
            std::filesystem::rename(log_file, log_dir / "worker.prev.log", ec);
        }
        FILE* nul_fp = nullptr;
        freopen_s(&nul_fp, "NUL", "w", stderr);
        FILE* shared_fp = _wfsopen(log_file.wstring().c_str(), L"a", _SH_DENYNO);
        if (shared_fp && _fileno(stderr) >= 0) {
            _dup2(_fileno(shared_fp), _fileno(stderr));
            std::fclose(shared_fp);
            std::setvbuf(stderr, nullptr, _IONBF, 0);
        } else if (shared_fp) {
            std::fclose(shared_fp);
        }
    }
    {
        char ts[48] = {};
        format_utc_iso(ts, sizeof(ts));
        std::fprintf(stderr, "[%s] [gui] starting pid=%lu\n",
                     ts, static_cast<unsigned long>(GetCurrentProcessId()));
        std::fflush(stderr);
    }
    int wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    int rc = 0;
    if (!wargv || wargc <= 0) {
        rc = ff::entry_main(__argc, __argv);
    } else {
        std::vector<std::string> utf8_args(static_cast<size_t>(wargc));
        std::vector<char*> arg_ptrs(static_cast<size_t>(wargc));
        for (int i = 0; i < wargc; ++i) {
            int len = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
            if (len > 1) {
                utf8_args[static_cast<size_t>(i)].resize(static_cast<size_t>(len - 1));
                WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, utf8_args[static_cast<size_t>(i)].data(), len, nullptr, nullptr);
            }
            arg_ptrs[static_cast<size_t>(i)] = utf8_args[static_cast<size_t>(i)].data();
        }
        LocalFree(wargv);
        rc = ff::entry_main(wargc, arg_ptrs.data());
    }
    {
        char ts[48] = {};
        format_utc_iso(ts, sizeof(ts));
        std::fprintf(stderr, "[%s] [gui] exiting pid=%lu rc=%d\n",
                     ts, static_cast<unsigned long>(GetCurrentProcessId()), rc);
        std::fflush(stderr);
    }
    return rc;
}
#else
int main(int argc, char** argv) {
    return ff::entry_main(argc, argv);
}
#endif
