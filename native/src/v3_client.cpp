#include "ff_v3_client.hpp"
#include "ff_win32_ui.hpp"
#include "ff_gzip.hpp"
#include "ff_sha256.hpp"
#include <sqlite3.h>
#include "upload_survivors.hpp"
#include "report_recovery.hpp"
#include "offline_cache.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>

namespace ff {
namespace {

std::string lower_trim(std::string s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    s = s.substr(a, b - a);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// New servers append ordered binary inputs after the lease JSON line.
// Ordinary replies (including older servers) remain plain JSON.
JsonValue parse_reply(WorkerReply& reply, std::vector<uint8_t>* inputs = nullptr) {
    if (reply.gzip) reply.body = gzip_decompress(reply.body.data(), reply.body.size(), 33u << 20);
    std::string_view text(reinterpret_cast<const char*>(reply.body.data()), reply.body.size());
    if (inputs) {
        inputs->clear();
        auto lf = text.find('\n');
        if (lf != std::string_view::npos && lf + 1 < text.size()) {
            auto meta = JsonValue::parse(text.substr(0, lf));
            if (!meta["gpu_bundle"].as_bool() && !meta["cpu_bundle"].as_bool())
                throw std::runtime_error("Unexpected lease attachment");
            inputs->assign(reply.body.begin() + lf + 1, reply.body.end());
            return meta;
        }
    }
    return JsonValue::parse(text);
}

}  // namespace

// ---------------------------------------------------------------------------
// LocalBlobCache
// ---------------------------------------------------------------------------

// Both hybrid clients share pending rows. The server remains authoritative:
// losing the last unflushed cache batch only causes a fresh download.
struct LocalBlobCache::Database {
    sqlite3* db = nullptr;
    std::mutex mu;
    std::unordered_map<std::string, std::vector<uint8_t>> pending;
    std::unordered_map<std::string, size_t> refs;
    std::unordered_set<std::string> stored, removed;
    size_t bytes = 0;
    explicit Database(const std::filesystem::path& dir) {
        std::filesystem::create_directories(dir);
        auto file = (dir / "cache.sqlite3").u8string();
        if (sqlite3_open(reinterpret_cast<const char*>(file.c_str()), &db) != SQLITE_OK ||
            sqlite3_busy_timeout(db, 5000) != SQLITE_OK ||
            !exec("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;"
                  "CREATE TABLE IF NOT EXISTS blobs(hash TEXT PRIMARY KEY, data BLOB NOT NULL);"
                  // No leases survive a process restart. Reuse the freed pages.
                  "DELETE FROM blobs;")) {
            sqlite3_close(db);
            throw std::runtime_error("Cannot initialize SQLite worker cache");
        }
    }
    bool exec(const char* sql) { return sqlite3_exec(db, sql, nullptr, nullptr, nullptr) == SQLITE_OK; }
    void flush() {
        if (pending.empty() && removed.empty())
            return;
        sqlite3_stmt* st = nullptr;
        bool ok =
            exec("BEGIN IMMEDIATE") &&
            sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO blobs VALUES(?,?)", -1, &st, nullptr) == SQLITE_OK;
        for (const auto& [hash, data] : pending) {
            if (!ok)
                break;
            ok = sqlite3_bind_text(st, 1, hash.c_str(), -1, SQLITE_STATIC) == SQLITE_OK &&
                 sqlite3_bind_blob(st, 2, data.data(), static_cast<int>(data.size()), SQLITE_STATIC) ==
                     SQLITE_OK &&
                 sqlite3_step(st) == SQLITE_DONE;
            sqlite3_reset(st);
        }
        sqlite3_finalize(st);
        if (ok && !removed.empty()) {
            st = nullptr;
            ok = sqlite3_prepare_v2(db, "DELETE FROM blobs WHERE hash=?", -1, &st, nullptr) == SQLITE_OK;
            for (const auto& hash : removed) {
                if (!ok) break;
                ok = sqlite3_bind_text(st, 1, hash.c_str(), -1, SQLITE_STATIC) == SQLITE_OK &&
                     sqlite3_step(st) == SQLITE_DONE;
                sqlite3_reset(st);
            }
            sqlite3_finalize(st);
        }
        if (!ok || !exec("COMMIT")) {
            exec("ROLLBACK");
            std::fprintf(stderr, "[cache] SQLite batch failed, dropping expendable local copies\n");
        } else {
            for (const auto& entry : pending) stored.insert(entry.first);
            for (const auto& hash : removed) stored.erase(hash);
            removed.clear();
        }
        pending.clear();
        bytes = 0;
    }
    void release(const std::string& hash) {
        auto ref = refs.find(hash);
        if (--ref->second != 0) return;
        refs.erase(ref);
        auto it = pending.find(hash);
        if (it != pending.end()) {
            bytes -= it->second.size();
            pending.erase(it);
        }
        if (stored.count(hash)) removed.insert(hash);
    }
    ~Database() {
        flush();
        sqlite3_close(db);
    }
    std::optional<std::vector<uint8_t>> find(const std::string& hash) {
        auto it = pending.find(hash);
        if (it != pending.end())
            return it->second;
        sqlite3_stmt* st = nullptr;
        std::optional<std::vector<uint8_t>> result;
        if (sqlite3_prepare_v2(db, "SELECT data FROM blobs WHERE hash=?", -1, &st, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(st, 1, hash.c_str(), -1, SQLITE_STATIC);
            if (sqlite3_step(st) == SQLITE_ROW) {
                auto data = static_cast<const uint8_t*>(sqlite3_column_blob(st, 0));
                int len = sqlite3_column_bytes(st, 0);
                if (data && len > 0)
                    result.emplace(data, data + len);
            }
        }
        sqlite3_finalize(st);
        return result;
    }
};

LocalBlobCache::LocalBlobCache(const std::filesystem::path& cache_dir) {
    static std::mutex registry_mu;
    static std::unordered_map<std::filesystem::path, std::weak_ptr<Database>> registry;
    std::lock_guard<std::mutex> lock(registry_mu);
    auto& weak = registry[std::filesystem::absolute(cache_dir).lexically_normal()];
    db_ = weak.lock();
    if (!db_)
        weak = db_ = std::make_shared<Database>(cache_dir);
}

LocalBlobCache::~LocalBlobCache() { clear(); }

void LocalBlobCache::replace(int n, const std::vector<JsonValue>& elites) {
    std::unordered_set<std::string> next;
    for (const auto& e : elites) {
        const auto& h = e["blob_hash"].as_string();
        if (!h.empty()) next.insert(h);
    }
    std::lock_guard<std::mutex> lk(db_->mu);
    auto& old = live_[n];
    for (const auto& h : next)
        if (!old.count(h)) {
            ++db_->refs[h];
            db_->removed.erase(h);
        }
    for (const auto& h : old)
        if (!next.count(h)) db_->release(h);
    old.swap(next);
    if (old.empty()) live_.erase(n);
    if (!db_->removed.empty()) db_->flush();
}

void LocalBlobCache::clear() {
    std::lock_guard<std::mutex> lk(db_->mu);
    for (const auto& pool : live_)
        for (const auto& h : pool.second) db_->release(h);
    live_.clear();
    if (!db_->removed.empty()) db_->flush();
}

std::optional<std::vector<uint8_t>> LocalBlobCache::get(int n, const std::string& hash) const {
    std::optional<std::vector<uint8_t>> raw;
    {
        std::lock_guard<std::mutex> lk(db_->mu);
        auto pool = live_.find(n);
        if (pool == live_.end() || !pool->second.count(hash)) return std::nullopt;
        raw = db_->find(hash);
    }
    if (!raw || sha256_hex(*raw) != hash) return std::nullopt;
    return raw;
}

void LocalBlobCache::put(int n, const std::string& hash, const std::vector<uint8_t>& raw) {
    if (raw.empty() || sha256_hex(raw) != hash) return;
    std::lock_guard<std::mutex> lk(db_->mu);
    // A download can finish after the elite was replaced.
    auto pool = live_.find(n);
    if (pool == live_.end() || !pool->second.count(hash)) return;
    if (db_->pending.try_emplace(hash, raw).second) db_->bytes += raw.size();
    if (db_->pending.size() >= 64 || db_->bytes >= 4 * 1024 * 1024) db_->flush();
}

// ---------------------------------------------------------------------------
// LiveStateMirror
// ---------------------------------------------------------------------------

void LiveStateMirror::apply_lease_context(
    int n,
    double best_L,
    const JsonValue& elites,
    const JsonValue& neighbor_elites,
    const JsonValue& closed_basins,
    int64_t server_seq,
    const std::string& baseline_sha,
    const JsonValue* checked_inputs, const JsonValue* reply) {
    std::lock_guard<std::mutex> lk(mu_);
    if (reply && reply->contains("sync_epoch")) {
        const auto epoch = (*reply)["sync_epoch"].as_int64();
        const auto generation = (*reply)["generation"].as_int64();
        if (epoch_ && (epoch != epoch_ || generation != generation_)) return;
        if (!epoch_) { epoch_ = epoch; generation_ = generation; }
        auto& w = watch_[n];
        w.touched = std::chrono::steady_clock::now();
        if (watch_.size() > 32) {
            auto oldest = std::min_element(watch_.begin(), watch_.end(),
                [n](const auto& a, const auto& b){
                    return a.first != n && (b.first == n || a.second.touched < b.second.touched);
                });
            closed_basins_.erase(oldest->first);
            watch_.erase(oldest);
        }
        if (server_seq < w.hint || server_seq < w.revision) return;
        w.hint = server_seq;
        if ((*reply)["replace_size"].as_bool()) {
            closed_basins_.erase(n);
            w.revision = server_seq;
        }
    }
    if (!baseline_sha.empty()) {
        baseline_sha_ = baseline_sha;
    }
    if (best_L > 0.0) {
        auto it = best_L_.find(n);
        if (it == best_L_.end() || best_L < it->second) {
            best_L_[n] = best_L;
        }
    }
    if (elites.is_array()) {
        elites_meta_[n] = elites.arr_val;
        parents_.replace(n, elites_meta_.at(n));
    }
    if (neighbor_elites.is_array()) {
        for (const auto& item : neighbor_elites.arr_val) {
            int en = item["n"].as_int(0);
            if (en > 0 && elites_meta_.find(en) == elites_meta_.end()) {
                elites_meta_[en] = {item};
                parents_.replace(en, elites_meta_[en]);
            }
        }
    }
    // A lease covers only one size. Never advance the global cursor or
    // overwrite newer closures from the sync stream with a late reply.
    if (server_seq < seq_ && (!reply || !reply->contains("sync_epoch"))) return;
    if (checked_inputs && checked_inputs->is_array()) {
        auto it = closed_basins_.find(n);
        if (it != closed_basins_.end()) {
            for (const auto& item : checked_inputs->arr_val)
                it->second.erase(item["graph_hash"].as_string());
        }
    }
    if (closed_basins.is_array()) {
        auto& set_n = closed_basins_[n];
        for (const auto& h : closed_basins.arr_val) {
            if (h.is_string() && !h.as_string().empty()) {
                set_n.insert(h.as_string());
            }
        }
    }
}

std::string LiveStateMirror::watch_query() {
    std::lock_guard<std::mutex> lk(mu_);
    const auto cutoff = std::chrono::steady_clock::now() - std::chrono::minutes(2);
    for (auto it = watch_.begin(); it != watch_.end();) {
        if (it->second.touched < cutoff) {
            closed_basins_.erase(it->first);
            it = watch_.erase(it);
        } else ++it;
    }
    std::string result;
    for (const auto& [n, w] : watch_) {
        if (!result.empty()) result += ",";
        result += std::to_string(n) + "." + std::to_string(w.revision);
    }
    return result;
}

JsonValue LiveStateMirror::watched_sizes() const {
    std::lock_guard<std::mutex> lk(mu_);
    JsonValue out = JsonValue::array();
    for (const auto& [n,w] : watch_) if (w.revision >= 0) out.push_back(n);
    return out;
}

void LiveStateMirror::pending(int n, const std::string& hash, int change) {
    std::lock_guard<std::mutex> lk(mu_);
    auto key = std::make_pair(n, hash);
    if ((pending_[key] += change) <= 0) pending_.erase(key);
}

void LiveStateMirror::invalidate(int n) {
    std::lock_guard<std::mutex> lk(mu_);
    closed_basins_.erase(n);
    auto it = watch_.find(n);
    if (it != watch_.end()) it->second.revision = -1;
}

int LiveStateMirror::apply_sync_payload(const JsonValue& payload) {
    int applied = 0;
    std::lock_guard<std::mutex> lk(mu_);
    const bool full = payload["full_resync"].as_bool(false);
    const bool compact = payload.contains("sync_epoch");
    const bool scoped = payload["sync_version"].as_int() == 2;
    const auto seq = payload["server_seq"].as_int64();
    const auto epoch = payload["sync_epoch"].as_int64();
    const auto generation = payload["generation"].as_int64();
    if (scoped && !full && (epoch != epoch_ || generation != generation_ || seq < seq_)) return 0;
    if (full && compact) {
        for (auto& [n, w] : watch_) w.revision = w.hint = -1;
        epoch_ = epoch;
        generation_ = generation;
        best_L_.clear();
        closed_basins_.clear();
        baseline_sha_.clear();
    }
    std::set<int> covered;
    if (scoped) {
        wins_count_ = payload["win_total"].as_int();
        for (const auto& item : payload["covered"].arr_val) {
            int n = item.as_int();
            auto it = watch_.find(n);
            if (it == watch_.end() || it->second.revision > seq) continue;
            const auto& replace = payload["replace"][std::to_string(n)];
            if (replace.is_array()) {
                auto& dst = closed_basins_[n];
                dst.clear();
                for (const auto& h : replace.arr_val) if (h.is_string()) dst.insert(h.as_string());
            } else if (it->second.revision < 0) continue;
            it->second.revision = seq;
            covered.insert(n);
        }
    } else if (compact) wins_count_ += payload["wins"].as_int(0);
    if (payload.contains("baseline_sha") && payload["baseline_sha"].is_string()) {
        std::string bsha = payload["baseline_sha"].as_string();
        if (!bsha.empty()) baseline_sha_ = bsha;
    }
    if (full || compact) {
        const auto& bl = payload["best_L"];
        if (bl.is_object()) {
            for (const auto& kv : bl.obj_val) {
                int n = std::atoi(kv.first.c_str());
                double fv = kv.second.as_double(0.0);
                if (n > 0 && fv > 0.0) {
                    auto it = best_L_.find(n);
                    best_L_[n] = (it == best_L_.end()) ? fv : std::min(fv, it->second);
                }
            }
        }
        const auto& te = payload["top_elites"];
        // A worker resync may omit the admin-only elite list.
        if (full) {
            elites_meta_.clear();
            parents_.clear();
        }
        if (te.is_object()) {
            for (const auto& kv : te.obj_val) {
                int n = std::atoi(kv.first.c_str());
                if (n > 0 && kv.second.is_array() && !kv.second.arr_val.empty()) {
                    elites_meta_[n] = kv.second.arr_val;
                    parents_.replace(n, elites_meta_[n]);
                }
            }
        }
        const auto& reopened = payload["reopened_basins"];
        if (reopened.is_object()) {
            for (const auto& kv : reopened.obj_val) {
                if (scoped && !covered.count(std::atoi(kv.first.c_str()))) continue;
                auto it = closed_basins_.find(std::atoi(kv.first.c_str()));
                if (it == closed_basins_.end() || !kv.second.is_array()) continue;
                for (const auto& hash : kv.second.arr_val) it->second.erase(hash.as_string());
            }
        }
        const auto& cb = payload["closed_basins"];
        if (cb.is_object()) {
            for (const auto& kv : cb.obj_val) {
                int n = std::atoi(kv.first.c_str());
                if (scoped && !covered.count(n)) continue;
                if (n > 0 && kv.second.is_array()) {
                    auto& set_n = closed_basins_[n];
                    for (const auto& hv : kv.second.arr_val) {
                        if (hv.is_string() && !hv.as_string().empty()) {
                            set_n.insert(hv.as_string());
                        }
                    }
                }
            }
        }
    }

    const auto& evs = payload["events"];
    if (evs.is_array()) {
        for (const auto& ev : evs.arr_val) {
            ++applied;
            std::string kind = ev["kind"].as_string();
            int n = ev["n"].as_int(0);
            const auto& data = ev["data"];
            if (kind == "best_updated" && n > 0) {
                double bl = data["best_L"].as_double(0.0);
                if (bl > 0.0) {
                    auto it = best_L_.find(n);
                    best_L_[n] = (it == best_L_.end()) ? bl : std::min(bl, it->second);
                }
            } else if (kind == "elite_improved" && n > 0) {
                double bl = data["L"].as_double(0.0);
                if (bl > 0.0) {
                    auto it = best_L_.find(n);
                    best_L_[n] = (it == best_L_.end()) ? bl : std::min(bl, it->second);
                }
                std::string bh = data["blob_hash"].as_string();
                std::string gh = data["graph_hash"].as_string();
                if (!bh.empty()) {
                    auto& vec = elites_meta_[n];
                    vec.erase(std::remove_if(vec.begin(), vec.end(), [&](const JsonValue& x) {
                        return x["graph_hash"].as_string() == gh;
                    }), vec.end());
                    JsonValue entry = JsonValue::object();
                    entry["n"] = n;
                    entry["L"] = bl;
                    entry["family"] = data["family"].as_string();
                    entry["graph_hash"] = gh;
                    entry["blob_hash"] = bh;
                    entry["closed"] = data["closed"].as_bool(false);
                    vec.push_back(std::move(entry));
                    std::sort(vec.begin(), vec.end(), [](const JsonValue& a, const JsonValue& b) {
                        return a["L"].as_double(1e9) < b["L"].as_double(1e9);
                    });
                    if (vec.size() > 12) vec.resize(12);
                    parents_.replace(n, elites_meta_.at(n));
                }
                if (data["closed"].as_bool(false) && !gh.empty()) {
                    closed_basins_[n].insert(gh);
                }
            } else if (kind == "basin_reopened" && n > 0) {
                closed_basins_[n].erase(data["graph_hash"].as_string());
            } else if (kind == "basin_closed" && n > 0) {
                std::string gh = data["graph_hash"].as_string();
                if (!gh.empty()) closed_basins_[n].insert(gh);
            } else if (kind == "win_certified") {
                ++wins_count_;
                std::string gh = data["graph_hash"].as_string();
                if (n > 0 && !gh.empty()) closed_basins_[n].insert(gh);
            } else if (kind == "baseline_updated") {
                std::string bsha = data["baseline_sha"].as_string();
                if (!bsha.empty()) baseline_sha_ = bsha;
                best_L_.clear();
                elites_meta_.clear();
                parents_.clear();
            }
        }
    }

    int64_t sseq = payload["server_seq"].as_int64(0);
    if (full || sseq > seq_) seq_ = sseq;
    return applied;
}

double LiveStateMirror::get_best_L(int n, double fallback) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = best_L_.find(n);
    if (it != best_L_.end() && it->second > 0.0) {
        return std::min(fallback, it->second);
    }
    return fallback;
}

void LiveStateMirror::update_best_L(int n, double val) {
    if (val <= 0.0) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = best_L_.find(n);
    if (it == best_L_.end() || val < it->second) {
        best_L_[n] = val;
    }
}

bool LiveStateMirror::is_basin_closed(int n, const std::string& hash) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = closed_basins_.find(n);
    return pending_.count({n, hash}) || (it != closed_basins_.end() && it->second.count(hash) != 0);
}

std::unordered_set<std::string> LiveStateMirror::get_closed_basins(int n) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = closed_basins_.find(n);
    auto result = it != closed_basins_.end() ? it->second : std::unordered_set<std::string>{};
    for (const auto& kv : pending_) if (kv.first.first == n) result.insert(kv.first.second);
    return result;
}

void LiveStateMirror::mark_basin_closed(int n, const std::string& graph_hash) {
    if (graph_hash.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    closed_basins_[n].insert(graph_hash);
}

std::vector<JsonValue> LiveStateMirror::get_elite_metas(int n, int radius, size_t limit) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<JsonValue> out;
    auto it = elites_meta_.find(n);
    if (it != elites_meta_.end()) {
        for (size_t i = 0; i < it->second.size() && out.size() < limit; ++i) {
            out.push_back(it->second[i]);
        }
    }
    for (int dn = -radius; dn <= radius && out.size() < limit; ++dn) {
        if (dn == 0) continue;
        auto nit = elites_meta_.find(n + dn);
        if (nit != elites_meta_.end() && !nit->second.empty()) {
            out.push_back(nit->second[0]);
        }
    }
    return out;
}

int64_t LiveStateMirror::current_seq() const {
    std::lock_guard<std::mutex> lk(mu_);
    return seq_;
}

std::string LiveStateMirror::baseline_sha() const {
    std::lock_guard<std::mutex> lk(mu_);
    return baseline_sha_;
}

void LiveStateMirror::set_baseline_sha(const std::string& sha) {
    if (sha.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    baseline_sha_ = sha;
}

// ---------------------------------------------------------------------------
// FamilyForgeV3Client
// ---------------------------------------------------------------------------

FamilyForgeV3Client::FamilyForgeV3Client(
    std::string server_url,
    std::string auth_token,
    const std::filesystem::path& cache_dir,
    std::string worker_id,
    std::string device_type,
    JsonValue capabilities,
    int timeout_ms)
    : socket_(server_url, auth_token, worker_id),
      worker_id_(std::move(worker_id)),
      device_type_(std::move(device_type)),
      capabilities_(std::move(capabilities)),
      timeout_ms_(timeout_ms),
      mirror_(cache_dir),
      cache_key_(sha256_hex(server_url + "\n" + worker_id_ + "\n" + auth_token)) {}

void FamilyForgeV3Client::enable_offline(const std::filesystem::path& dir) {
    offline_ = std::make_shared<OfflineCache>(dir / ("standby-" + cache_key_ + ".sqlite3"));
}

bool FamilyForgeV3Client::warm() const {
    return offline_ && offline_->warm();
}

bool FamilyForgeV3Client::recovering() const {
    return offline_ && offline_->recovering.load();
}

void FamilyForgeV3Client::replay_offline() {
    if (!offline_) return;
    offline_->replay([this](const std::string& id, const std::string& hash, const auto& raw) {
        if (sync_stop_.load()) return false;
        const auto path = "/api/v3/offline-report?id=" + id + "&sha256=" + hash;
        auto reply = socket_.request("POST", path, raw.data(), raw.size(), timeout_ms_);
        if (reply.status == 410 || reply.status == 409) {
            std::fprintf(stderr, "[offline] retired stale or conflicting assignment (HTTP %d)\n", reply.status);
            return true;
        }
        if (reply.status != 200) throw std::runtime_error("HTTP " + std::to_string(reply.status) + " replaying offline work");
        const auto ack = parse_reply(reply);
        if (!ack["accepted"].as_bool() || ack["id"].as_string() != id || ack["sha256"].as_string() != hash)
            throw std::runtime_error("Mismatched offline acknowledgement");
        std::fprintf(stderr, "[offline] synchronized %s\n", id.c_str());
        return true;
    });
}

FamilyForgeV3Client::~FamilyForgeV3Client() {
    stop_background_sync();
}

JsonValue FamilyForgeV3Client::request_json(
    const std::string& method,
    const std::string& path,
    const JsonValue* payload,
    int timeout_override_ms) {
    std::string body_str = payload ? payload->dump() : "";
    int t_ms = timeout_override_ms > 0 ? timeout_override_ms : timeout_ms_;
    std::string last_err;
    for (int attempt = 0; attempt < 4; ++attempt) {
        try {
            WorkerReply resp = socket_.request(
                method,
                path,
                payload ? reinterpret_cast<const uint8_t*>(body_str.data()) : nullptr,
                payload ? body_str.size() : 0,
                t_ms);
            if (resp.status >= 200 && resp.status < 300) {
                return parse_reply(resp);
            }
            if (resp.status >= 400 && resp.status < 500) {
                throw std::runtime_error("HTTP " + std::to_string(resp.status) + " " + method + " " + path + ": " + resp.body_text());
            }
            last_err = "HTTP " + std::to_string(resp.status);
        } catch (const std::exception& e) {
            std::string msg = e.what();
            // A dropped reply does not imply the server rejected a mutation; intentional local disconnect must not retry.
            if (path == "/api/v3/worker/session" || (offline_ && path.find("/api/v3/sync?") == 0) ||
                method == "POST" || msg.rfind("HTTP 4", 0) == 0 ||
                msg.find("WebSocket disconnected") != std::string::npos ||
                msg.find("WebSocket stopped") != std::string::npos) {
                throw;
            }
            last_err = msg;
        }
        if (attempt + 1 < 4) {
            std::this_thread::sleep_for(std::chrono::milliseconds(600 * (attempt + 1)));
        }
    }
    throw std::runtime_error("FamilyForgeV3Client request failed (" + method + " " + path + "): " + last_err);
}

bool FamilyForgeV3Client::health() {
    auto resp = socket_.request("GET", "/health", nullptr, 0, timeout_ms_);
    return resp.status == 200 && lower_trim(resp.body_text()) == "ok";
}

void FamilyForgeV3Client::configure_gui_session(const std::filesystem::path& dir, const WorkerTelemetry& telemetry) {
    set_admin_session(telemetry.admin_session());
    if (!telemetry.admin_session()) {
        try {
            enable_offline(dir);
        } catch (const std::exception& e) {
            if (telemetry.deferred_update() || telemetry.snapshot().link == WorkerLink::Offline) throw;
            std::fprintf(stderr, "[gui] offline cache unavailable: %s\n", e.what());
        }
    }
}

JsonValue FamilyForgeV3Client::get_gui_session(const std::filesystem::path& dir) {
    try {
        JsonValue st = get_worker_session();
        if (is_admin_session()) {
            try { st = get_stats(); } catch (...) {}
        }
        st["role"] = is_admin_session() ? "admin" : "worker";
        st["offline_start"] = false;
        return st;
    } catch (const WorkerUnavailable&) {
        enable_offline(dir);
        if (!warm()) throw WorkerUnavailable("Offline mode requires a warm cache. Connect first.");
        auto st = JsonValue::object();
        st["role"] = "worker";
        st["offline_start"] = true;
        return st;
    }
}

JsonValue FamilyForgeV3Client::get_worker_session() {
    try {
        JsonValue sess = request_json("GET", "/api/v3/worker/session");
        std::string role = sess["role"].as_string();
        is_admin_.store(role == "admin");
        if (sess.contains("baseline") && sess["baseline"].is_object()) {
            std::string bsha = sess["baseline"]["sha"].as_string();
            if (!bsha.empty()) mirror().set_baseline_sha(bsha);
        }
        return sess;
    } catch (const std::exception& exc) {
        std::string msg = exc.what();
        if (msg.find("HTTP 404") != std::string::npos) {
            JsonValue st = get_stats();
            is_admin_.store(true);
            return st;
        }
        throw;
    }
}

JsonValue FamilyForgeV3Client::get_stats() {
    JsonValue st = request_json("GET", "/api/v3/stats");
    is_admin_.store(true);
    if (st.contains("baseline") && st["baseline"].is_object()) {
        std::string bsha = st["baseline"]["sha"].as_string();
        if (!bsha.empty()) mirror().set_baseline_sha(bsha);
    }
    return st;
}

JsonValue FamilyForgeV3Client::seed_targets(
    const JsonValue& targets,
    const JsonValue& jobs,
    bool enable_auto_wave,
    bool replace_targets,
    bool replace_jobs) {
    JsonValue req = JsonValue::object();
    req["targets"] = targets;
    req["jobs"] = jobs;
    req["enable_auto_wave"] = enable_auto_wave;
    req["replace_targets"] = replace_targets;
    req["replace_jobs"] = replace_jobs;
    return request_json("POST", "/api/v3/targets/seed", &req);
}

std::future<WorkerReply> FamilyForgeV3Client::begin_lease(
    const JsonValue& capabilities,
    const std::vector<std::string>& families,
    int lease_ttl_sec,
    bool allow_auto_wave) {
    if (recovering())
        throw std::runtime_error("waiting for offline synchronization");
    JsonValue fams = JsonValue::array();
    for (const auto& f : families) fams.push_back(JsonValue(f));

    JsonValue req = JsonValue::object();
    req["worker_id"] = worker_id_;
    req["device_type"] = device_type_;
    req["version"] = "v3-native-blob2";
    req["build"] = FF_WORKER_BUILD;
    req["capabilities"] = capabilities.is_null() ? capabilities_ : capabilities;
    req["families"] = std::move(fams);
    req["lease_ttl_sec"] = lease_ttl_sec;
    if (req["capabilities"]["backend"].as_string() == "cpu") {
        req["wait_ms"] = 3000;
        req["cpu_bundle"] = true;
    } else {
        req["gpu_bundle"] = true;
    }
    req["lean_context"] = true;
    req["sync_version"] = 2;
    if (offline_ && offline_->needs_work()) req["offline"] = true;
    req["watch"] = mirror().watched_sizes();
    req["elite_radius"] = 2;
    req["elite_limit"] = 8;
    req["allow_auto_wave"] = allow_auto_wave;

    const auto body = req.dump();
    return socket_.request_async("POST", "/api/v3/lease",
                                 reinterpret_cast<const uint8_t*>(body.data()), body.size(), timeout_ms_);
}

JsonValue FamilyForgeV3Client::finish_lease(std::future<WorkerReply> pending, std::vector<uint8_t>& inputs) {
    auto reply = pending.get();
    if (reply.status < 200 || reply.status >= 300)
        throw std::runtime_error("Lease HTTP " + std::to_string(reply.status) + ": " + reply.body_text());
    JsonValue resp = parse_reply(reply, &inputs);
    const auto& job = resp["job"];
    std::string bsha = resp.contains("baseline_sha") ? resp["baseline_sha"].as_string() : "";
    if (job.is_object()) {
        mirror().apply_lease_context(
            job["n"].as_int(0),
            resp["best_L"].as_double(0.0),
            resp["elites"],
            resp["neighbor_elites"],
            resp["closed_basins"],
            resp["server_seq"].as_int64(0),
            bsha, resp["inputs_checked"].as_bool(false) ? &job["input_items"] : nullptr, &resp);
        if (offline_ && resp.contains("standby") && offline_->needs_work()) {
            try {
                const auto& plan = resp["standby"];
                const auto& hash = plan["parent"].as_string();
                if (!inputs.empty() && sha256_hex(inputs) == hash)
                    offline_->install(plan, inputs);
                else
                    offline_->install(plan, get_blob(hash));
                std::fprintf(stderr, "[offline] cache warmed for n=%d\n", plan["n"].as_int());
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[offline] could not warm cache: %s\n", e.what());
            }
        }
        if (resp.contains("parent_indices")) {
            // Parents are optional cache fills. Invalid or evicted entries are
            // fetched by hash when fetch_parent_arrays encounters a miss.
            const auto& exact = resp["elites"].arr_val;
            const auto& neighbors = resp["neighbor_elites"].arr_val;
            size_t pos = 0;
            for (const auto& index : resp["parent_indices"].arr_val) {
                const auto i = static_cast<size_t>(index.as_int(-1));
                if (i >= exact.size() + neighbors.size()) break;
                const auto& meta = i < exact.size() ? exact[i] : neighbors[i - exact.size()];
                const int n = meta["n"].as_int();
                if (n < 1 || n > 1000 || inputs.size() - pos < static_cast<size_t>(n) * 24) break;
                const size_t end = pos + n * 24;
                mirror().parents().put(n, meta["blob_hash"].as_string(),
                                      {inputs.begin() + pos, inputs.begin() + end});
                pos = end;
            }
            inputs.clear();
        }
    }
    return resp;
}

JsonValue FamilyForgeV3Client::heartbeat(const std::string& lease_id, int extend_sec) {
    JsonValue req = JsonValue::object();
    req["lease_id"] = lease_id;
    req["worker_id"] = worker_id_;
    req["extend_sec"] = extend_sec;
    return request_json("POST", "/api/v3/heartbeat", &req, 10000);
}

bool FamilyForgeV3Client::release_lease(const std::string& lease_id) {
    if (lease_id.empty()) return false;
    try {
        JsonValue req = JsonValue::object();
        req["lease_id"] = lease_id;
        req["worker_id"] = worker_id_;
        JsonValue resp = request_json("POST", "/api/v3/release", &req, 5000);
        return resp["released"].as_bool(false);
    } catch (...) {
        return false;
    }
}

std::string FamilyForgeV3Client::upload_blob(
    const std::vector<uint8_t>& raw,
    int n,
    const std::string& dtype,
    bool compress) {
    std::string blob_hash = sha256_hex(raw);
    const auto gz = detail::upload_wrapper(raw, compress);
    const auto& wire = gz.empty() ? raw : gz;

    std::string path = "/api/v3/blobs?n=" + std::to_string(n) + "&dtype=" + dtype +
        "&format=2&encoding=" + (gz.empty() ? "raw" : "gzip") + "&sha256=" + blob_hash;
    WorkerReply resp;
    std::string last_err;
    bool ok = false;
    for (int attempt = 0; attempt < 4; ++attempt) {
        try {
            resp = socket_.request("POST", path, wire.data(), wire.size(), timeout_ms_);
            if (resp.status >= 200 && resp.status < 300) {
                ok = true;
                break;
            }
            if (resp.status >= 400 && resp.status < 500) {
                throw std::runtime_error("upload_blob HTTP " + std::to_string(resp.status) + ": " + resp.body_text());
            }
            last_err = "HTTP " + std::to_string(resp.status);
        } catch (const std::exception& e) {
            std::string msg = e.what();
            if (msg.rfind("upload_blob HTTP 4", 0) == 0) throw;
            last_err = msg;
        }
        if (attempt + 1 < 4) {
            std::this_thread::sleep_for(std::chrono::milliseconds(600 * (attempt + 1)));
        }
    }
    if (!ok) {
        throw std::runtime_error("upload_blob failed after retries: " + last_err);
    }
    auto out = parse_reply(resp);
    std::string srv_hash = out["blob_hash"].as_string();
    if (srv_hash != blob_hash) throw std::runtime_error("Uploaded blob SHA-256 mismatch");
    return srv_hash;
}

std::vector<uint8_t> FamilyForgeV3Client::get_blob(const std::string& blob_hash) {
    std::string h = lower_trim(blob_hash);
    if (h.size() != 64 || h.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::invalid_argument("Invalid blob hash");
    WorkerReply resp;
    std::string last_err;
    bool ok = false;
    for (int attempt = 0; attempt < 4; ++attempt) {
        try {
            resp = socket_.request("GET", "/api/v3/blobs/" + h, nullptr, 0, timeout_ms_);
            if (resp.status >= 200 && resp.status < 300) {
                ok = true;
                break;
            }
            if (resp.status >= 400 && resp.status < 500) {
                throw std::runtime_error("get_blob HTTP " + std::to_string(resp.status) + " for " + h);
            }
            last_err = "HTTP " + std::to_string(resp.status);
        } catch (const std::exception& e) {
            std::string msg = e.what();
            if (msg.rfind("get_blob HTTP 4", 0) == 0) throw;
            last_err = msg;
        }
        if (attempt + 1 < 4) {
            std::this_thread::sleep_for(std::chrono::milliseconds(600 * (attempt + 1)));
        }
    }
    if (!ok) {
        throw std::runtime_error("get_blob failed after retries for " + h + ": " + last_err);
    }

    std::vector<uint8_t> raw;
    if (resp.gzip) {
        raw = gzip_decompress(resp.body.data(), resp.body.size(), 32u << 20);
    } else {
        raw = std::move(resp.body);
    }

    std::string got_hash = sha256_hex(raw);
    if (got_hash != h) {
        throw std::runtime_error("Blob SHA-256 mismatch: expected " + h + ", got " + got_hash);
    }
    return raw;
}

std::vector<std::vector<uint8_t>> FamilyForgeV3Client::get_blobs_parallel(
    const std::vector<std::string>& hashes,
    size_t max_concurrency) {
    std::vector<std::vector<uint8_t>> results(hashes.size());
    if (hashes.empty()) return results;
    detail::upload_survivors(
        hashes.size(),
        [&](size_t i) { results[i] = get_blob(hashes[i]); },
        std::max<size_t>(1, max_concurrency));
    return results;
}

std::vector<Layout> FamilyForgeV3Client::fetch_parent_arrays(int n, const JsonValue& lease_resp, size_t max_parents) {
    std::vector<JsonValue> metas;
    if (lease_resp.is_object()) {
        if (lease_resp["elites"].is_array()) {
            for (const auto& e : lease_resp["elites"].arr_val) metas.push_back(e);
        }
        if (lease_resp["neighbor_elites"].is_array()) {
            for (const auto& e : lease_resp["neighbor_elites"].arr_val) metas.push_back(e);
        }
    }
    for (const auto& e : mirror().get_elite_metas(n, 2, max_parents)) {
        metas.push_back(e);
    }

    std::unordered_set<std::string> seen_bh;
    struct Wanted { std::string bh; int en; };
    std::vector<Wanted> wanted;
    wanted.reserve(max_parents);
    for (const auto& item : metas) {
        if (wanted.size() >= max_parents) break;
        std::string bh = item["blob_hash"].as_string();
        int en = static_cast<int>(item["n"].as_int(0));
        if (bh.empty() || en <= 0 || seen_bh.count(bh)) continue;
        seen_bh.insert(bh);
        wanted.push_back({std::move(bh), en});
    }
    if (wanted.empty()) return {};

    // Only cache misses need network concurrency. Preserve parent order
    // across cache hits, lease attachments and individual downloads.
    std::vector<std::optional<Layout>> decoded(wanted.size());
    std::vector<size_t> missing;
    for (size_t i = 0; i < wanted.size(); ++i) {
        const auto& parent = wanted[i];
        if (auto raw = mirror().parents().get(parent.en, parent.bh)) {
            try {
                decoded[i] = decode_f64_layout(raw->data(), raw->size(), parent.en);
            } catch (const std::exception&) {}
        } else {
            missing.push_back(i);
        }
    }
    detail::upload_survivors(
        missing.size(),
        [&](size_t j) {
            const size_t i = missing[j];
            try {
                const auto& parent = wanted[i];
                auto raw = get_blob(parent.bh);
                decoded[i] = decode_f64_layout(raw.data(), raw.size(), parent.en);
                mirror().parents().put(parent.en, parent.bh, raw);
            } catch (...) {}
        },
        8);

    std::vector<Layout> out;
    out.reserve(wanted.size());
    for (auto& d : decoded) {
        if (d.has_value()) out.push_back(std::move(*d));
    }
    return out;
}

bool FamilyForgeV3Client::fetch_baseline_merged_csv(
    const std::filesystem::path& dest_path,
    std::string* out_sha) {
    try {
        WorkerReply resp = socket_.request("GET", "/api/v3/baseline/merged.csv", nullptr, 0, 60000);
        if (resp.status == 404) return false;
        if (resp.status < 200 || resp.status >= 300 || resp.body.empty()) return false;

        std::vector<uint8_t> raw;
        if (resp.gzip || is_gzip_bytes(resp.body.data(), resp.body.size())) {
            raw = gzip_decompress(resp.body.data(), resp.body.size());
        } else {
            raw = std::move(resp.body);
        }
        if (raw.size() < 1024) return false;

        std::error_code ec;
        std::filesystem::create_directories(dest_path.parent_path(), ec);
        auto tmp = dest_path;
        tmp += ".tmp";
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out.is_open()) return false;
            out.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
            out.flush();
            if (!out.good()) return false;
        }
        std::filesystem::rename(tmp, dest_path, ec);
        if (ec) {
            std::filesystem::copy_file(tmp, dest_path, std::filesystem::copy_options::overwrite_existing, ec);
            std::filesystem::remove(tmp, ec);
            if (ec) return false;
        }
        if (out_sha) {
            *out_sha = mirror().baseline_sha();
        }
        return true;
    } catch (...) {
        return false;
    }
}

JsonValue FamilyForgeV3Client::stream_candidates(
    const std::string& lease_id,
    int n,
    const std::string& family,
    const std::string& stage,
    const JsonValue& candidates) {
    JsonValue req = JsonValue::object();
    req["lease_id"] = lease_id;
    req["worker_id"] = worker_id_;
    req["n"] = n;
    req["family"] = family;
    req["stage"] = stage;
    req["candidates"] = candidates;
    return request_json("POST", "/api/v3/candidates", &req);
}

JsonValue FamilyForgeV3Client::report_job(
    const std::string& lease_id,
    int n,
    const std::string& family,
    const std::string& stage,
    const JsonValue& candidates,
    const JsonValue& stats,
    bool complete,
    const std::string& seed_blob_hash,
    int seed_count,
    double seed_best_L,
    const std::vector<uint8_t>& layouts,
    const std::function<void()>& after_enqueue) {
    JsonValue req = JsonValue::object();
    req["lease_id"] = lease_id;
    req["worker_id"] = worker_id_;
    req["n"] = n;
    req["family"] = family;
    req["stage"] = stage;
    req["complete"] = complete;
    if (!seed_blob_hash.empty()) req["seed_blob_hash"] = seed_blob_hash;
    if (seed_count > 0) req["seed_count"] = seed_count;
    if (seed_best_L > 0.0) req["seed_best_L"] = seed_best_L;
    req["candidates"] = candidates;
    req["stats"] = stats;
    if (layouts.empty()) return request_json("POST", "/api/v3/report", &req);

    auto line = req.dump();
    std::vector<uint8_t> body;
    body.reserve(line.size() + 1 + layouts.size());
    body.insert(body.end(), line.begin(), line.end());
    body.push_back('\n');
    body.insert(body.end(), layouts.begin(), layouts.end());
    const auto gz = detail::upload_wrapper(body, true);
    const auto& wire = gz.empty() ? body : gz;
    // The whole report may already have committed if the reply was lost.
    const bool cpu = stage == "close_certify" || stage == "family_search";
    auto pending = socket_.request_async("POST", cpu ? "/api/v3/cpu-report" : "/api/v3/gpu-report",
                                         wire.data(), wire.size(), timeout_ms_);
    if (after_enqueue) after_enqueue();
    auto reply = pending.get();
    if (reply.status < 200 || reply.status >= 300)
        throw std::runtime_error("Bundled report HTTP " + std::to_string(reply.status) + ": " + reply.body_text());
    return parse_reply(reply);
}

JsonValue FamilyForgeV3Client::sync_once(int wait_sec) {
    std::lock_guard<std::mutex> lk(sync_mu_);
    int w = std::clamp(wait_sec, 0, 20);
    std::string path = "/api/v3/sync?since=" + std::to_string(mirror().current_seq()) +
                       "&wait=" + std::to_string(w) + "&compact=1&v=2&epoch=" + std::to_string(sync_epoch_) +
                       "&watch=" + mirror().watch_query();
    JsonValue payload = request_json("GET", path, nullptr, std::max(timeout_ms_, (w + 10) * 1000));
    mirror().apply_sync_payload(payload);
    sync_epoch_ = payload["sync_epoch"].as_int64(0);
    if (offline_ && payload["full_resync"].as_bool() && payload["sync_version"].as_int() == 2)
        offline_->reconcile(payload["baseline_sha"].as_string());
    return payload;
}

void FamilyForgeV3Client::start_background_sync(int wait_sec, WorkerTelemetry* telemetry) {
    std::lock_guard<std::mutex> lk(sync_lifecycle_mu_);
    if (sync_thread_.joinable()) return;
    sync_stop_.store(false);
    // Block both GUI lease sockets until the initial sync and replay attempt.
    if (telemetry && offline_) offline_->recovering.store(true);
    sync_thread_ = std::thread([this, wait_sec, telemetry]() {
        bool refresh = true;
        auto next_cache_check = std::chrono::steady_clock::now();
        std::mt19937 rng(std::random_device{}());
        while (!sync_stop_.load()) {
            try {
                auto reply = sync_once(refresh ? 0 : wait_sec);
                // A busy event stream should not read SQLite for every delta.
                auto now = std::chrono::steady_clock::now();
                if (!refresh && !reply["full_resync"].as_bool() && now < next_cache_check) continue;
                next_cache_check = now + std::chrono::seconds(3);
                refresh = false;
            } catch (const std::exception& e) {
                if (sync_stop_.load()) break;
                refresh = true;
                if (offline_) offline_->recovering.store(true);
                // A rejected login or an invalid payload is not an outage.
                if (offline_ && dynamic_cast<const WorkerUnavailable*>(&e)) {
                    try {
                        if (telemetry) telemetry->set_link(offline_->has_search() ? WorkerLink::Offline : WorkerLink::Waiting);
                        if (!telemetry || telemetry->can_search_offline()) offline_->compute();
                        if (telemetry && !offline_->has_search()) telemetry->set_link(WorkerLink::Waiting);
                    } catch (const std::exception& err) {
                        if (telemetry) telemetry->set_link(WorkerLink::SyncError);
                        std::fprintf(stderr, "[offline] %s\n", err.what());
                    }
                } else if (telemetry) {
                    telemetry->set_link(WorkerLink::SyncError);
                }
                std::unique_lock<std::mutex> clk(sync_cv_mu_);
                sync_cv_.wait_for(clk, std::chrono::milliseconds(1800 + rng() % 1200), [this]() { return sync_stop_.load(); });
                continue;
            }
            if (telemetry && recovering()) telemetry->set_link(WorkerLink::Syncing);
            try {
                replay_offline();
                if (telemetry) telemetry->set_link(offline_ && offline_->has_search() ?
                    WorkerLink::CacheReady : WorkerLink::Online);
            } catch (const std::exception& err) {
                if (telemetry) telemetry->set_link(WorkerLink::SyncError);
                std::fprintf(stderr, "[offline] replay pending: %s\n", err.what());
            }
            if (telemetry && telemetry->deferred_update()) {
                // Resume the normal release check before taking any online leases.
                telemetry->request_update();
                break;
            }
            if (offline_) offline_->recovering.store(false);
        }
    });
}

void FamilyForgeV3Client::stop_background_sync() {
    sync_stop_.store(true);
    sync_cv_.notify_all();
    std::thread to_join;
    {
        std::lock_guard<std::mutex> lk(sync_lifecycle_mu_);
        if (sync_thread_.joinable()) {
            to_join = std::move(sync_thread_);
        }
    }
    if (to_join.joinable()) {
        // Interrupt any in-flight long-poll /api/v3/sync frame immediately so UI/CLI shutdown does not wait 12s.
        socket_.disconnect();
        to_join.join();
    }
}

// ---------------------------------------------------------------------------
// V3LeaseHeartbeater
// ---------------------------------------------------------------------------

V3LeaseHeartbeater::V3LeaseHeartbeater(
    FamilyForgeV3Client* client,
    std::string lease_id,
    int n,
    double interval_sec,
    int extend_sec)
    : client_(client),
      lease_id_(std::move(lease_id)),
      n_(n),
      interval_sec_(interval_sec),
      extend_sec_(extend_sec) {
    if (client_ && !lease_id_.empty()) {
        thread_ = std::thread(&V3LeaseHeartbeater::run, this);
    }
}

V3LeaseHeartbeater::~V3LeaseHeartbeater() {
    stop_.store(true);
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void V3LeaseHeartbeater::run() {
    auto wait_ms = static_cast<int>(std::max(1000.0, interval_sec_ * 1000.0));
    while (true) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (cv_.wait_for(lk, std::chrono::milliseconds(wait_ms), [this]() { return stop_.load(); })) {
                return;
            }
        }
        try {
            JsonValue resp = client_->heartbeat(lease_id_, extend_sec_);
            double bl = resp["best_L"].as_double(0.0);
            if (bl > 0.0) client_->mirror().update_best_L(n_, bl);
            if (resp["cancel"].as_bool(false)) {
                canceled_.store(true);
                return;
            }
        } catch (const std::exception& e) {
            std::string msg = e.what();
            if (msg.find("HTTP 409") != std::string::npos) {
                expired_.store(true);
                return;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// LocalCheckpointManager
// ---------------------------------------------------------------------------

LocalCheckpointManager::LocalCheckpointManager(const std::filesystem::path& dir) : root_(dir) {
    std::error_code ec;
    std::filesystem::create_directories(root_ / "elites", ec);
    std::filesystem::create_directories(root_ / "certified", ec);
}

void LocalCheckpointManager::save_elite(int n, const Layout& p, double L) {
    if (!std::isfinite(L) || static_cast<int>(p.size()) != n) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto& vec = mem_elites_[n];
    const bool improved = vec.empty() || L < vec.front().first;
    vec.emplace_back(L, p);
    std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    if (vec.size() > 8) vec.resize(8);
    if (!improved) return;

    char fname[32];
    std::snprintf(fname, sizeof(fname), "n%04d_best.f64", n);
    auto raw = encode_f64_layout(vec[0].second);
    std::ofstream out(root_ / "elites" / fname, std::ios::binary);
    if (out.is_open()) {
        out.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    }
}

std::vector<Layout> LocalCheckpointManager::load_elites(int n, int radius, size_t max_out) {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<Layout> out;
    auto add_from = [&](int m) {
        auto it = mem_elites_.find(m);
        if (it != mem_elites_.end()) {
            for (const auto& pr : it->second) {
                if (out.size() >= max_out) return;
                out.push_back(pr.second);
            }
        } else {
            char fname[32];
            std::snprintf(fname, sizeof(fname), "n%04d_best.f64", m);
            auto path = root_ / "elites" / fname;
            std::error_code ec;
            if (std::filesystem::exists(path, ec)) {
                std::ifstream in(path, std::ios::binary | std::ios::ate);
                if (in.is_open()) {
                    auto sz = in.tellg();
                    if (sz == static_cast<std::streamoff>(m * 24)) {
                        in.seekg(0);
                        std::vector<uint8_t> buf(static_cast<size_t>(sz));
                        if (in.read(reinterpret_cast<char*>(buf.data()), sz)) {
                            out.push_back(decode_f64_layout(buf.data(), buf.size(), m));
                        }
                    }
                }
            }
        }
    };
    add_from(n);
    for (int d = 1; d <= radius && out.size() < max_out; ++d) {
        add_from(n + d);
        if (n - d >= 2 && out.size() < max_out) add_from(n - d);
    }
    return out;
}

bool LocalCheckpointManager::record_certified_win(
    int n,
    const std::string& csv_text,
    double L_val,
    double /*delta_mm*/,
    const std::string& /*family*/) {
    if (csv_text.empty()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = best_win_L_.find(n);
    if (it != best_win_L_.end() && L_val >= it->second - 1e-12) {
        return false;
    }
    best_win_L_[n] = L_val;
    char fname[32];
    std::snprintf(fname, sizeof(fname), "n%04d.csv", n);
    auto cert_dir = root_ / "certified";
    std::error_code ec;
    std::filesystem::create_directories(cert_dir, ec);
    std::ofstream out(cert_dir / fname, std::ios::binary | std::ios::trunc);
    if (out.is_open()) {
        out.write(csv_text.data(), static_cast<std::streamsize>(csv_text.size()));
        out.close();
    }

    // Rebuild merged `final.csv` across all `certified/n*.csv` wins (matching Python CheckpointManager)
    std::vector<std::filesystem::path> part_files;
    if (std::filesystem::exists(cert_dir, ec)) {
        for (const auto& de : std::filesystem::directory_iterator(cert_dir, ec)) {
            if (de.is_regular_file() && de.path().extension() == ".csv") {
                part_files.push_back(de.path());
            }
        }
    }
    std::sort(part_files.begin(), part_files.end());
    std::ofstream fout(root_ / "final.csv", std::ios::binary | std::ios::trunc);
    if (fout.is_open()) {
        fout << "id,x,y,deg\n";
        for (const auto& pf : part_files) {
            std::ifstream pin(pf);
            std::string line;
            bool first = true;
            while (std::getline(pin, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (first) {
                    first = false;
                    if (line == "id,x,y,deg") continue;
                }
                if (!line.empty()) fout << line << "\n";
            }
        }
    }
    return true;
}

}  // namespace ff
