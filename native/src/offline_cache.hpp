#pragma once

#include "ff_families.hpp"
#include "ff_json.hpp"
#include "ff_sha256.hpp"
#include <atomic>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <mutex>
#include <sqlite3.h>
#include <stdexcept>

namespace ff {

// A single transaction publishes the parent and all server-issued seeds.
// Completed packs survive process death, missing ACKs and socket reconnects.
class OfflineCache {
    sqlite3* db_ = nullptr;
    std::mutex mu_;
    using Bytes = std::vector<uint8_t>;
    struct Statement {
        sqlite3_stmt* st = nullptr;
        Statement(sqlite3* db, const char* sql) {
            if (sqlite3_prepare_v2(db, sql, -1, &st, nullptr) != SQLITE_OK)
                throw std::runtime_error(sqlite3_errmsg(db));
        }
        ~Statement() { sqlite3_finalize(st); }
        void bind(int i, const std::string& s) { sqlite3_bind_text(st, i, s.c_str(), -1, SQLITE_TRANSIENT); }
        void bind(int i, const Bytes& b) {
            sqlite3_bind_blob(st, i, b.data(), static_cast<int>(b.size()), SQLITE_TRANSIENT);
        }
        bool row() {
            int rc = sqlite3_step(st);
            if (rc != SQLITE_ROW && rc != SQLITE_DONE)
                throw std::runtime_error(sqlite3_errmsg(sqlite3_db_handle(st)));
            return rc == SQLITE_ROW;
        }
        std::string text(int i) {
            auto p = sqlite3_column_text(st, i);
            return p ? reinterpret_cast<const char*>(p) : "";
        }
        Bytes bytes(int i) {
            auto p = static_cast<const uint8_t*>(sqlite3_column_blob(st, i));
            return p ? Bytes(p, p + sqlite3_column_bytes(st, i)) : Bytes{};
        }
    };
    void exec(const char* sql) {
        if (sqlite3_exec(db_, sql, nullptr, nullptr, nullptr) != SQLITE_OK)
            throw std::runtime_error(sqlite3_errmsg(db_));
    }
    struct Assignment {
        std::string id;
        int n = 0;
        int64_t seed = 0;
        double main = 0;
        Layout parent;
    };
    Assignment next() {
        Statement q(db_, "SELECT id,n,seed,main,parent,digest FROM work WHERE pack IS NULL "
                         "AND expires>strftime('%s','now') ORDER BY id LIMIT 1");
        if (!q.row())
            return {};
        auto raw = q.bytes(4);
        int n = sqlite3_column_int(q.st, 1);
        if (n < 2 || n > 1000 || raw.size() != static_cast<size_t>(24 * n) || sha256_hex(raw) != q.text(5))
            return {};
        double main = sqlite3_column_double(q.st, 3);
        if (!(main > 0 && std::isfinite(main)))
            return {};
        auto layout = decode_f64_layout(raw.data(), raw.size(), n);
        for (const auto& p : layout)
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.a))
                return {};
        return {q.text(0), n, sqlite3_column_int64(q.st, 2), main, std::move(layout)};
    }

  public:
    std::atomic<bool> recovering{false};
    explicit OfflineCache(const std::filesystem::path& path) {
        std::filesystem::create_directories(path.parent_path());
        const auto file = path.u8string();
        if (sqlite3_open(reinterpret_cast<const char*>(file.c_str()), &db_) != SQLITE_OK) {
            sqlite3_close(db_);
            throw std::runtime_error("Cannot open offline cache");
        }
        sqlite3_busy_timeout(db_, 3000);
        try {
            exec("CREATE TABLE IF NOT EXISTS work(id TEXT PRIMARY KEY,n INTEGER,seed INTEGER,main REAL,"
                 "expires INTEGER,parent BLOB,digest TEXT,pack BLOB,checksum TEXT,baseline TEXT)");
        } catch (...) {
            sqlite3_close(db_);
            throw;
        }
    }
    ~OfflineCache() { sqlite3_close(db_); }
    void reconcile(const std::string& baseline) {
        std::lock_guard<std::mutex> lk(mu_);
        Statement q(db_, "DELETE FROM work WHERE pack IS NULL AND baseline<>?");
        q.bind(1, baseline);
        q.row();
    }
    bool has_search() {
        std::lock_guard<std::mutex> lk(mu_);
        return !next().id.empty();
    }
    bool warm() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!next().id.empty())
            return true;
        Statement q(db_, "SELECT pack,checksum FROM work WHERE pack IS NOT NULL LIMIT 1");
        return q.row() && sha256_hex(q.bytes(0)) == q.text(1);
    }
    bool needs_work() {
        std::lock_guard<std::mutex> lk(mu_);
        Statement q(db_, "SELECT 1 FROM work WHERE pack IS NOT NULL OR expires>strftime('%s','now') LIMIT 1");
        return !q.row();
    }
    void install(const JsonValue& plan, const Bytes& raw) {
        const int n = plan["n"].as_int();
        if (n < 2 || n > 1000 || plan["tickets"].arr_val.size() > 8 ||
            sha256_hex(raw) != plan["parent"].as_string())
            throw std::runtime_error("Invalid standby parent");
        Bytes parent;
        if (plan["fp32"].as_bool()) {
            if (raw.size() < static_cast<size_t>(12 * n) || raw.size() % (12 * n))
                throw std::runtime_error("Invalid seed pack");
            parent = encode_f64_layout(decode_f32_pack(raw.data(), 12 * n, n).front());
        } else {
            if (raw.size() != static_cast<size_t>(24 * n))
                throw std::runtime_error("Invalid parent size");
            parent = raw;
        }
        for (const auto& pose : decode_f64_layout(parent.data(), parent.size(), n)) {
            if (!std::isfinite(pose.x) || !std::isfinite(pose.y) || !std::isfinite(pose.a))
                throw std::runtime_error("Invalid offline parent");
        }
        std::lock_guard<std::mutex> lk(mu_);
        exec("BEGIN IMMEDIATE");
        try {
            exec("DELETE FROM work WHERE pack IS NULL AND expires<=strftime('%s','now')");
            for (const auto& t : plan["tickets"].arr_val) {
                Statement q(db_, "INSERT OR IGNORE INTO work(id,n,seed,main,expires,parent,digest,baseline) "
                                 "VALUES(?,?,?,?,?,?,?,?)");
                q.bind(1, t["id"].as_string());
                sqlite3_bind_int(q.st, 2, n);
                sqlite3_bind_int64(q.st, 3, t["seed"].as_int64());
                sqlite3_bind_double(q.st, 4, plan["main_L"].as_double());
                sqlite3_bind_int64(q.st, 5, t["expires"].as_int64());
                q.bind(6, parent);
                q.bind(7, sha256_hex(parent));
                q.bind(8, plan["baseline_sha"].as_string());
                q.row();
            }
            exec("COMMIT");
        } catch (...) {
            sqlite3_exec(db_, "ROLLBACK", nullptr, nullptr, nullptr);
            throw;
        }
    }
    bool compute() {
        Assignment a;
        {
            std::lock_guard<std::mutex> lk(mu_);
            a = next();
        }
        if (a.id.empty())
            return false;
        auto result =
            run_cpu_family_search_cpp(a.n, "mixed_all", a.main, a.main, a.seed, 64, {a.parent}, {}, nullptr);
        auto raw = encode_f32_pack(result.pack, a.n);
        if (raw.empty() || result.pack.size() > 64)
            throw std::runtime_error("Invalid offline result");
        std::lock_guard<std::mutex> lk(mu_);
        Statement q(db_, "UPDATE work SET pack=?,checksum=? WHERE id=? AND pack IS NULL");
        q.bind(1, raw);
        q.bind(2, sha256_hex(raw));
        q.bind(3, a.id);
        q.row();
        std::fprintf(stderr, "[offline] saved %zu seeds for n=%d\n", result.pack.size(), a.n);
        return true;
    }
    template <class Submit> void replay(Submit submit) {
        for (;;) {
            std::string id, hash;
            Bytes raw;
            {
                std::lock_guard<std::mutex> lk(mu_);
                Statement q(db_,
                            "SELECT id,pack,checksum FROM work WHERE pack IS NOT NULL ORDER BY id LIMIT 1");
                if (!q.row())
                    return;
                id = q.text(0);
                raw = q.bytes(1);
                hash = q.text(2);
            }
            if (raw.empty() || sha256_hex(raw) != hash)
                throw std::runtime_error("Damaged offline pack");
            if (!submit(id, hash, raw))
                return;
            std::lock_guard<std::mutex> lk(mu_);
            Statement q(db_, "DELETE FROM work WHERE id=? AND checksum=?");
            q.bind(1, id);
            q.bind(2, hash);
            q.row();
        }
    }
};
} // namespace ff
