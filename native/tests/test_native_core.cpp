#include "ff_cert.hpp"
#include "ff_close_cpu.hpp"
#include "ff_cuda.hpp"
#include "ff_families.hpp"
#include "ff_geometry.hpp"
#include "ff_gzip.hpp"
#include "ff_json.hpp"
#include "ff_official_checker.hpp"
#include "ff_sha256.hpp"
#include "ff_v3_client.hpp"
#include "ff_win32_ui.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <string>

#define FF_CHECK(cond) \
    do { \
        if (!(cond)) { \
            std::fprintf(stderr, "[FF_CHECK FAILED] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::fflush(stderr); \
            std::exit(1); \
        } \
    } while (0)

namespace {
ff::Layout make_tilted_fixture(int n, double spacing = 1.03, double tilt = 0.08) {
    int k = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(n))));
    ff::Layout p(n);
    for (int i = 0; i < n; ++i) {
        double x = ((i % k) - 0.5 * (k - 1)) * spacing;
        double y = ((i / k) - 0.5 * (k - 1)) * spacing;
        double a = ((i % 3) == 0) ? tilt : 0.0;
        p[i] = {x, y, a};
    }
    return ff::inflated_layout(p, 1e-6).p;
}
}  // namespace

// Invoked by the coordinator's loopback outage test. Exercise the same login,
// pause, cache and reconnect code as both GUIs without accessing saved tokens.
static int gui_probe(const std::string& url, const std::filesystem::path& dir, bool live) {
    using namespace ff;
    using namespace std::chrono_literals;
    WorkerTelemetry tel;
    auto caps = JsonValue::parse(R"({"roles":["family_search"],"backend":"cpu","cpu_cores":1})");
    FamilyForgeV3Client client(url, "offline", dir, "cpu", "cpu", caps);
    try {
        auto info = client.get_gui_session(dir);
        const bool offline = info["offline_start"].as_bool();
        tel.initialize_session(info, offline);
        client.configure_gui_session(dir, tel);
        if (live) {
            FF_CHECK(!offline && client.warm());
            client.start_background_sync(1, &tel);
            bool monitoring = false, lost = false;
            for (int i = 0; i < 450; ++i) {
                auto link = tel.snapshot().link;
                if (!monitoring && link == WorkerLink::CacheReady) {
                    std::fprintf(stderr, "[gui] monitoring\n");
                    monitoring = true;
                }
                if (link == WorkerLink::Offline) lost = true;
                if (lost && link == WorkerLink::CacheReady && !client.recovering()) break;
                std::this_thread::sleep_for(100ms);
            }
            client.stop_background_sync();
            FF_CHECK(monitoring && lost && !tel.update_requested() && !client.recovering());
            return 0;
        }
        if (!offline) {
            client.sync_once();
            std::vector<uint8_t> inputs;
            client.finish_lease(client.begin_lease(caps, {}, 600, false), inputs);
            FF_CHECK(client.warm());
            return 0;
        }
        tel.set_paused(true);
        FF_CHECK(tel.snapshot().link == WorkerLink::Offline && !tel.can_search_offline());
        client.start_background_sync(1, &tel);
        std::this_thread::sleep_for(3500ms);
        std::fprintf(stderr, "[gui] starting searches\n");
        tel.set_paused(false);
        for (int i = 0; i < 450 && !tel.update_requested(); ++i) std::this_thread::sleep_for(100ms);
        client.stop_background_sync();
        FF_CHECK(tel.update_requested() && tel.snapshot().link == WorkerLink::CacheReady);
        try {
            client.begin_lease(caps, {}, 600, false);
            FF_CHECK(false);
        } catch (const std::runtime_error& e) {
            FF_CHECK(std::string(e.what()).find("waiting for offline") != std::string::npos);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}

int main(int argc, char** argv) {
    if (argc == 4 && std::string(argv[1]) == "--gui-probe") return gui_probe(argv[2], argv[3], false);
    if (argc == 4 && std::string(argv[1]) == "--gui-live") return gui_probe(argv[2], argv[3], true);
    using namespace ff;

    // 1. SHA-256 test vectors
    FF_CHECK(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    FF_CHECK(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    // 2. RFC-1952 Gzip roundtrip
    std::string sample;
    for (int i = 0; i < 600; ++i) sample += "FamilyForgeV3NativeBlob_" + std::to_string(i % 17) + "|";
    auto gz = gzip_compress(reinterpret_cast<const uint8_t*>(sample.data()), sample.size());
    FF_CHECK(is_gzip_bytes(gz.data(), gz.size()));
    FF_CHECK(gz.size() < sample.size() / 2);
    auto unz = gzip_decompress(gz.data(), gz.size());
    std::string roundtrip(reinterpret_cast<const char*>(unz.data()), unz.size());
    FF_CHECK(roundtrip == sample);

    // 3. JSON parse + dump roundtrip
    auto j = JsonValue::parse(R"({"worker_id":"native-1","n":39,"roles":["squeeze_broad","close_certify"],"ok":true})");
    FF_CHECK(j["worker_id"].as_string() == "native-1");
    FF_CHECK(j["n"].as_int() == 39);
    FF_CHECK(j["roles"].arr_val.size() == 2);
    FF_CHECK(j["ok"].as_bool() == true);

    // 4. Canonical integer-wall basin hash collapse
    Layout grid15(15);
    for (int i = 0; i < 15; ++i) grid15[i] = {(i % 4) - 1.5, (i / 4) - 1.5, 0.0};
    Layout grid15_rattler = grid15;
    grid15_rattler[14].x += 0.23;
    FF_CHECK(layout_basin_hash(grid15) == "axis_wall_n0015_k04");
    FF_CHECK(layout_basin_hash(grid15_rattler) == "axis_wall_n0015_k04");
    Layout tilted = {{-10.05, 0, 0.12}, {0, 0, 0}, {10.05, 0, -0.12}};
    FF_CHECK(layout_basin_hash(tilted) == sha256_hex("3|0.00,10.05,10.05|0.00,0.12,0.12").substr(0, 20));

    // 5. Certifier & integrated C++ official checker (MPFR+GMP when available) on synthetic feasible packing
    Layout p26 = make_tilted_fixture(26, 1.05, 0.12);
    double L26_init = bounding_extent(p26);
    auto rep26 = certify_single_candidate_native(26, p26, L26_init + 0.01);
    FF_CHECK(rep26.certified && rep26.beats_main && !rep26.csv_text.empty());
    if (official_checker::is_available()) {
        official_checker::OfficialTask t1;
        t1.n = 1;
        t1.rows.push_back({"0", "0", "0", "0"});
        auto r1 = official_checker::evaluate_group(t1);
        FF_CHECK(r1.reason == "ok" && r1.L == ("1." + std::string(50, '0')));

        // Verify intentional overlap rejection in C++ official checker
        official_checker::OfficialTask t_bad;
        t_bad.n = 2;
        t_bad.rows.push_back({"0", "0.0", "0.0", "0.0"});
        t_bad.rows.push_back({"1", "0.5", "0.0", "0.0"});
        auto r_bad = official_checker::evaluate_group(t_bad);
        FF_CHECK(r_bad.reason != "ok" && r_bad.L.empty());
        std::printf("[test_native_core] Integrated C++ official checker (MPFR+GMP) verified: L26=%s\n",
                    rep26.L_literal.substr(0, 20).c_str());
    }

    // A delayed lease must not undo a newer snapshot, best or reopen.
    {
        LiveStateMirror m(std::filesystem::temp_directory_path() / "ff_scoped_test");
        m.apply_sync_payload(JsonValue::parse(
            R"({"sync_version":2,"sync_epoch":10,"server_seq":1,"full_resync":true})"));
        auto scoped = JsonValue::parse(R"({"sync_epoch":10,"replace_size":true})");
        auto hashes = JsonValue::parse(R"(["done"])");
        m.apply_lease_context(39, 7, {}, {}, hashes, 3, "base", nullptr, &scoped);
        FF_CHECK(m.watch_query() == "39.3" && m.current_seq() == 1 && m.is_basin_closed(39, "done"));
        m.apply_sync_payload(JsonValue::parse(
            R"({"sync_version":2,"sync_epoch":10,"server_seq":4,"covered":[39],"reopened_basins":{"39":["done"]}})"));
        m.apply_lease_context(39, 6, {}, {}, hashes, 3, "late", nullptr, &scoped);
        FF_CHECK(!m.is_basin_closed(39, "done") && m.get_best_L(39, 10) == 7 && m.baseline_sha() == "base");
        {
            PendingClosures pending(m, 39);
            pending.add("pending");
            FF_CHECK(m.is_basin_closed(39, "pending"));
        }
        FF_CHECK(!m.is_basin_closed(39, "pending"));
        m.apply_sync_payload(JsonValue::parse(
            R"({"sync_version":2,"sync_epoch":11,"server_seq":0,"full_resync":true,"covered":[39],"replace":{"39":["fresh"]}})"));
        m.apply_lease_context(39, 6, {}, {}, hashes, 100, "late", nullptr, &scoped);
        FF_CHECK(m.is_basin_closed(39, "fresh") && !m.is_basin_closed(39, "done"));
        m.invalidate(39);
        FF_CHECK(m.watch_query() == "39.-1" && m.watched_sizes().arr_val.empty());
    }

    // 6. Share both pending and committed parents until their last live reference.
    {
        auto dir = std::filesystem::temp_directory_path() / "ff_public_test_cache";
        LiveStateMirror cpu(dir), gpu(dir);
        // A concurrent lease for 26 must not skip another size's closure.
        cpu.apply_sync_payload(JsonValue::parse(R"({"sync_epoch":1,"full_resync":true,"server_seq":4})"));
        cpu.apply_lease_context(26, 7, {}, {}, {}, 9);
        FF_CHECK(cpu.current_seq() == 4);
        cpu.apply_sync_payload(JsonValue::parse(
            R"({"sync_epoch":1,"server_seq":9,"best_L":{"39":6.9},"closed_basins":{"39":["done"]}})"));
        FF_CHECK(cpu.current_seq() == 9 && cpu.is_basin_closed(39, "done"));
        auto checked = JsonValue::parse(R"([{"graph_hash":"done"}])");
        cpu.apply_lease_context(39, 0, {}, {}, {}, 8, "", &checked);
        FF_CHECK(cpu.is_basin_closed(39, "done"));
        cpu.apply_lease_context(39, 0, {}, {}, {}, 10, "", &checked);
        FF_CHECK(!cpu.is_basin_closed(39, "done"));
        cpu.mark_basin_closed(39, "done");
        cpu.apply_sync_payload(JsonValue::parse(
            R"({"sync_epoch":1,"server_seq":10,"reopened_basins":{"39":["done"]}})"));
        cpu.apply_lease_context(39, 0, {}, {}, JsonValue::parse(R"(["done"])"), 9);
        FF_CHECK(!cpu.is_basin_closed(39, "done"));
        cpu.mark_basin_closed(39, "done");
        FF_CHECK(cpu.get_best_L(39, 8) == 6.9 && cpu.get_best_L(26, 8) == 7);
        cpu.apply_sync_payload(JsonValue::parse(
            R"({"sync_epoch":2,"server_seq":1,"full_resync":true,"best_L":{"39":7.5}})"));
        FF_CHECK(cpu.current_seq() == 1 && !cpu.is_basin_closed(39, "done"));
        FF_CHECK(cpu.get_best_L(39, 8) == 7.5);
        auto raw = encode_f64_layout(p26);
        auto hash = sha256_hex(raw);
        auto elite = JsonValue::object();
        elite["blob_hash"] = hash;
        auto elites = JsonValue::array({elite});
        cpu.apply_lease_context(26, 0, elites, {}, {}, 1);
        gpu.apply_lease_context(26, 0, elites, {}, {}, 1);
        cpu.parents().put(26, hash, raw);
        FF_CHECK(gpu.parents().get(26, hash) == raw);
        for (int i = 0; i < 63; ++i) {
            auto data = raw;
            data.push_back(static_cast<uint8_t>(i));
            auto h = sha256_hex(data);
            elite["blob_hash"] = h;
            cpu.parents().replace(100 + i, {elite});
            cpu.parents().put(100 + i, h, data);
        }
        FF_CHECK(std::filesystem::exists(dir / "cache.sqlite3-wal"));
        cpu.apply_lease_context(26, 0, JsonValue::array(), {}, {}, 2);
        FF_CHECK(!cpu.parents().get(26, hash));
        FF_CHECK(gpu.parents().get(26, hash) == raw);
        gpu.apply_lease_context(26, 0, JsonValue::array(), {}, {}, 2);
        gpu.parents().put(26, hash, raw);  // Late download after eviction.
        cpu.apply_lease_context(26, 0, elites, {}, {}, 3);
        FF_CHECK(!cpu.parents().get(26, hash));
        cpu.parents().put(26, hash, raw);
        cpu.apply_sync_payload(JsonValue::parse(R"({"full_resync":true})"));
        cpu.apply_lease_context(26, 0, elites, {}, {}, 4);
        FF_CHECK(!cpu.parents().get(26, hash));
    }

    // 7. 2D sweep-line lazy segment-tree compact_k_subset & Hopcroft-Karp König MIS
    Layout core3x3;
    for (int i = 0; i < 9; ++i) core3x3.push_back({0.5 + (i % 3), 0.5 + (i / 3), 0.0});
    Layout with_outliers = core3x3;
    with_outliers.push_back({7.5, 7.5, 0.0});
    with_outliers.push_back({8.5, 1.5, 0.2});
    auto comp9 = compact_k_subset(with_outliers, 9);
    FF_CHECK(comp9.has_value() && comp9->first.size() == 9 && std::abs(comp9->second - 3.0) < 1e-5);

    // The largest possible x and y origins come from different clusters.
    // A feasible crop still exists away from that corner.
    Layout split = {{0, 4, 0}, {1, 4, 0}, {4, 0, 0}, {4, 1, 0}};
    auto comp2 = compact_k_subset(split, 2);
    FF_CHECK(comp2 && comp2->first.size() == 2 && std::abs(comp2->second - 2.0) < 1e-8);

    // Check the bounded sweep against all subsets, including tied crop edges.
    std::mt19937 crop_rng(42);
    for (int trial = 0; trial < 32; ++trial) {
        Layout layout;
        for (int i = 0; i < 8; ++i) {
            auto offset = [&]() { return 0.125 * (crop_rng() % 3); };
            layout.push_back({1.5 * (i % 3) + offset(), 1.5 * (i / 3) + offset(),
                              trial % 2 ? 0.05 * (crop_rng() % 4) : 0.0});
        }
        std::array<double, 9> best;
        best.fill(std::numeric_limits<double>::infinity());
        for (int mask = 1; mask < 256; ++mask) {
            Layout subset;
            for (int i = 0; i < 8; ++i)
                if (mask & (1 << i)) subset.push_back(layout[i]);
            best[subset.size()] = std::min(best[subset.size()], bounding_extent(subset));
        }
        for (int k = 2; k < 8; ++k) {
            auto crop = compact_k_subset(layout, k, 40);
            FF_CHECK(crop && static_cast<int>(crop->first.size()) == k);
            FF_CHECK(std::abs(crop->second - best[k]) < 1e-8);
        }
    }

    // Interleave indices across grid cells and compare every pair to brute force.
    SpatialGrid2D grid;
    Layout points = {{0, 0, 0}, {1.6, 0, 0}, {0.6, 0, 0}, {1.7, 0, 0}, {0.9, 0, 0}};
    grid.build(points);
    int visits[5][5] = {};
    grid.for_each_close_pair(points, 1.4, [&](int i, int j) { ++visits[i][j]; });
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) {
            FF_CHECK(visits[i][j] == (i < j && std::abs(points[i].x - points[j].x) <= 1.4));
        }
    }

    auto ab_m = konig_mis_merge(core3x3, with_outliers, 0.015);
    FF_CHECK(ab_m.size() >= 9);

    // 8. Mehrotra IPM Box-LP, Infeasible Corner-SQP, Sparse Corner-SOC, and Hybrid Closer
    std::vector<int> rp = {0, 2, 4}, ci = {0, 1, 0, 1};
    std::vector<double> vv = {1.0, 1.0, 2.0, 1.0}, b = {4.0, 6.0}, c = {-2.0, -3.0}, lb = {0.0, 0.0}, ub = {3.0, 3.0};
    auto lp = solve_sparse_box_lp_ipm(2, 2, rp, ci, vv, b, c, lb, ub);
    FF_CHECK(lp.success && std::abs(lp.obj - (-11.0)) < 1e-6);
    ub[1] = std::numeric_limits<double>::infinity();
    auto mixed = solve_sparse_box_lp_ipm(2, 2, rp, ci, vv, b, c, lb, ub);
    FF_CHECK(mixed.success && std::abs(mixed.obj + 12.0) < 1e-6);

    auto cl26 = hybrid_close_candidate_cpp(p26, L26_init, 0.020, 14, 6, 80, 4.0);
    FF_CHECK(cl26.L_best < L26_init - 1e-3);
    FF_CHECK(certify_single_candidate_native(26, cl26.p_best, L26_init).certified);
    std::printf("[test_native_core] CPU closer shrank synthetic n=26: %.6f -> %.6f\n", L26_init, cl26.L_best);

    // 9. CPU family_search + Pure CUDA Stage-1 & Stage-2 (when CUDA GPU is present)
    std::vector<Layout> parents39 = {make_tilted_fixture(39), make_tilted_fixture(40), make_tilted_fixture(52)};
    double L39_ref = bounding_extent(parents39[0]);
    auto fs39 = run_cpu_family_search_cpp(39, "dual_axis_konig", L39_ref, L39_ref, 42, 32, parents39, {}, nullptr);
    FF_CHECK(fs39.pack.size() == 32);
    auto fs39_alias = run_cpu_family_search_cpp(39, "ocean_dual_axis_konig", L39_ref, L39_ref, 42, 16, parents39, {}, nullptr);
    FF_CHECK(fs39_alias.family == "dual_axis_konig" && fs39_alias.pack.size() == 16);
    auto [mss39, mss39_g] = generate_family_batch_cpu("motif_step_surgical", 39, L39_ref, 8, 99, parents39, nullptr);
    FF_CHECK(mss39.size() == 8 && mss39[0].size() == 39 && mss39_g.size() == 8);

    if (cuda_is_available_native()) {
        auto prof = detect_cuda_profile_native(39, 0);
        auto s1 = relax_stage1_only_cuda(fs39.pack, L39_ref, prof, 256, 16, 42ULL);
        FF_CHECK(s1.batch_size == 256 && s1.top_k == 16);
        auto s2 = relax_stage2_only_cuda(s1.p_top, L39_ref, prof);
        FF_CHECK(s2.batch_size == 16 && sat_max_overlap(s2.p_top[0]) <= 0.0);
        std::printf("[test_native_core] CUDA Stage-1 (%.0f/s) + Stage-2 FP64 (%.0f/s) verified on %s\n",
                    s1.gpu_layouts_per_sec, s2.gpu_layouts_per_sec, prof.name.c_str());
    }

    // 10. WorkerTelemetry snapshot + live CPU slider thread scaling + Windows DPAPI encrypted token roundtrip
    WorkerTelemetry tel;
    tel.configure_hardware(16, 32, "hybrid", true, 0, 22.06121074);
    FF_CHECK(tel.target_cpu_threads() == 16 && tel.max_cpu_threads() == 32);
    FF_CHECK(tel.is_cpu_slot_active(15) && !tel.is_cpu_slot_active(16));
    tel.set_target_cpu_threads(24);
    FF_CHECK(tel.target_cpu_threads() == 24 && tel.is_cpu_slot_active(23) && !tel.is_cpu_slot_active(24));
    tel.set_target_cpu_threads(4);
    FF_CHECK(tel.target_cpu_threads() == 4 && tel.is_cpu_slot_active(3) && !tel.is_cpu_slot_active(4));
    tel.on_job_started(266, "close_certify", 16.82302875, 16.82302800);
    FF_CHECK(tel.snapshot().active_worker_L == 0.0);
    tel.on_job_finished(266, "close_certify", 16.82302923, 16.82302875, 4, 1.0, 0);
    auto snap = tel.snapshot();
    FF_CHECK(snap.jobs_done == 1 && !snap.recent.empty() && snap.recent[0].n == 266 && !snap.recent[0].running);
    FF_CHECK(snap.active_worker_L == 16.82302923 && snap.active_server_L == 16.82302800);
    FF_CHECK(snap.recent[0].worker_best_L == 16.82302923 && snap.recent[0].server_best_L == 16.82302800);
    FF_CHECK(snap.recent[0].main_best_L == 16.82302875);
    tel.set_paused(true);
    FF_CHECK(tel.is_paused());
    tel.set_paused(false);
    FF_CHECK(!tel.is_paused());

#ifdef _WIN32
    auto tmp_dpapi = std::filesystem::temp_directory_path() / "ff_test_tok.dpapi";
    dpapi_clear_token(tmp_dpapi);
    FF_CHECK(dpapi_load_token(tmp_dpapi).empty());
    FF_CHECK(dpapi_save_token("test-ephemeral-token-value-123", tmp_dpapi));
    FF_CHECK(dpapi_load_token(tmp_dpapi) == "test-ephemeral-token-value-123");
    dpapi_clear_token(tmp_dpapi);
    FF_CHECK(dpapi_load_token(tmp_dpapi).empty());

    auto tmp_cfg = std::filesystem::temp_directory_path() / "ff_test_ui_settings.json";
    SavedUiSettings s_in;
    s_in.server_url = "http://127.0.0.1:18379";
    s_in.role = "hybrid";
    s_in.cpu_workers = 12;
    s_in.worker_id = "TESTHOST-RTX_4070";
    FF_CHECK(save_ui_settings(s_in, tmp_cfg));
    SavedUiSettings s_out = load_ui_settings(tmp_cfg);
    FF_CHECK(s_out.server_url == s_in.server_url && s_out.role == "hybrid" &&
             s_out.cpu_workers == 12 && s_out.worker_id == "TESTHOST-RTX_4070");
    std::error_code ec;
    std::filesystem::remove(tmp_cfg, ec);
#endif

    std::cout << "[test_native_core] ALL TESTS PASSED\n";
    return 0;
}
