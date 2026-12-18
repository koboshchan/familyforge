#pragma once

#ifdef _WIN32

#include "ff_cuda.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <fcntl.h>
#include <io.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace ff {
namespace cuda_ipc {

class HelperNvmlSampler {
public:
    HelperNvmlSampler() {
        hmod_ = LoadLibraryW(L"nvml.dll");
        if (!hmod_) return;
        fn_init_ = reinterpret_cast<FnInit>(GetProcAddress(hmod_, "nvmlInit_v2"));
        if (!fn_init_) fn_init_ = reinterpret_cast<FnInit>(GetProcAddress(hmod_, "nvmlInit"));
        fn_get_handle_ = reinterpret_cast<FnGetHandle>(GetProcAddress(hmod_, "nvmlDeviceGetHandleByIndex_v2"));
        if (!fn_get_handle_) fn_get_handle_ = reinterpret_cast<FnGetHandle>(GetProcAddress(hmod_, "nvmlDeviceGetHandleByIndex"));
        fn_get_util_ = reinterpret_cast<FnGetUtil>(GetProcAddress(hmod_, "nvmlDeviceGetUtilizationRates"));
        fn_get_mem_ = reinterpret_cast<FnGetMem>(GetProcAddress(hmod_, "nvmlDeviceGetMemoryInfo"));
        if (fn_init_ && fn_get_handle_ && fn_get_util_ && fn_get_mem_ && fn_init_() == 0) {
            ready_ = true;
        }
    }

    ~HelperNvmlSampler() {
        if (hmod_) FreeLibrary(hmod_);
    }

    void sample_throttled(int device_idx, int32_t& util_pct, double& used_gb) {
        auto now = std::chrono::steady_clock::now();
        if (has_sample_ && std::chrono::duration<double>(now - last_tp_).count() < 1.0) {
            util_pct = last_util_;
            used_gb = last_vram_;
            return;
        }
        last_tp_ = now;
        if (!ready_) {
            util_pct = -1;
            used_gb = 0.0;
            return;
        }
        void* dev = nullptr;
        if (fn_get_handle_(static_cast<unsigned int>(device_idx > 0 ? device_idx : 0), &dev) != 0 || !dev) {
            return;
        }
        struct Util { unsigned int gpu; unsigned int mem; unsigned int pad[4]; } u = {};
        struct Mem  { unsigned long long total; unsigned long long free; unsigned long long used; unsigned long long pad[4]; } m = {};
        if (fn_get_util_(dev, &u) == 0 && fn_get_mem_(dev, &m) == 0) {
            last_util_ = static_cast<int32_t>(u.gpu);
            last_vram_ = static_cast<double>(m.used) / (1024.0 * 1024.0 * 1024.0);
            has_sample_ = true;
        }
        util_pct = last_util_;
        used_gb = last_vram_;
    }

private:
    using FnInit = int (*)();
    using FnGetHandle = int (*)(unsigned int, void**);
    using FnGetUtil = int (*)(void*, void*);
    using FnGetMem = int (*)(void*, void*);
    HMODULE hmod_ = nullptr;
    FnInit fn_init_ = nullptr;
    FnGetHandle fn_get_handle_ = nullptr;
    FnGetUtil fn_get_util_ = nullptr;
    FnGetMem fn_get_mem_ = nullptr;
    bool ready_ = false;
    bool has_sample_ = false;
    int32_t last_util_ = -1;
    double last_vram_ = 0.0;
    std::chrono::steady_clock::time_point last_tp_{};
};

enum class Op : uint8_t {
    IsAvailable = 1,
    DetectProfile = 2,
    RelaxStage1 = 3,
    RelaxStage2 = 4,
};

inline bool write_exact(HANDLE h, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t rem = len;
    while (rem > 0) {
        DWORD chunk = static_cast<DWORD>(rem > (1u << 24) ? (1u << 24) : rem);
        DWORD written = 0;
        if (!WriteFile(h, p, chunk, &written, nullptr) || written == 0) {
            return false;
        }
        p += written;
        rem -= written;
    }
    return true;
}

inline bool read_exact(HANDLE h, void* data, size_t len) {
    auto* p = static_cast<uint8_t*>(data);
    size_t rem = len;
    while (rem > 0) {
        DWORD chunk = static_cast<DWORD>(rem > (1u << 24) ? (1u << 24) : rem);
        DWORD got = 0;
        if (!ReadFile(h, p, chunk, &got, nullptr) || got == 0) {
            return false;
        }
        p += got;
        rem -= got;
    }
    return true;
}

struct WireProfile {
    double vram_gb = 0.0;
    double free_vram_gb = 0.0;
    double fp64_tflops = 0.15;
    double fp32_tflops = 0.60;
    int32_t device_id = 0;
    int32_t cc_major = 0;
    int32_t cc_minor = 0;
    int32_t sm_count = 0;
    int32_t k_neighbors = 28;
    int32_t stage1_batch = 64;
    int32_t stage2_batch = 12;
    int32_t stage1_steps = 280;
    int32_t stage2_alm_outer = 6;
    int32_t stage2_lbfgs_iters = 24;
    uint8_t available = 0;
    uint8_t use_bf16 = 0;
    uint8_t supports_fp64 = 1;
    uint8_t pad = 0;
};

inline bool write_str(HANDLE h, const std::string& s) {
    uint32_t len = static_cast<uint32_t>(s.size());
    return write_exact(h, &len, sizeof(len)) && (len == 0 || write_exact(h, s.data(), len));
}

inline bool read_str(HANDLE h, std::string& s) {
    uint32_t len = 0;
    if (!read_exact(h, &len, sizeof(len)) || len > (16u << 20)) return false;
    s.resize(len);
    return len == 0 || read_exact(h, s.data(), len);
}

inline bool write_profile(HANDLE h, const CudaGPUProfile& p) {
    WireProfile w{};
    w.vram_gb = p.vram_gb;
    w.free_vram_gb = p.free_vram_gb;
    w.fp64_tflops = p.fp64_tflops;
    w.fp32_tflops = p.fp32_tflops;
    w.device_id = p.device_id;
    w.cc_major = p.cc_major;
    w.cc_minor = p.cc_minor;
    w.sm_count = p.sm_count;
    w.k_neighbors = p.k_neighbors;
    w.stage1_batch = p.stage1_batch;
    w.stage2_batch = p.stage2_batch;
    w.stage1_steps = p.stage1_steps;
    w.stage2_alm_outer = p.stage2_alm_outer;
    w.stage2_lbfgs_iters = p.stage2_lbfgs_iters;
    w.available = p.available ? 1 : 0;
    w.use_bf16 = p.use_bf16 ? 1 : 0;
    w.supports_fp64 = p.supports_fp64 ? 1 : 0;
    return write_exact(h, &w, sizeof(w)) && write_str(h, p.name) && write_str(h, p.backend);
}

inline bool read_profile(HANDLE h, CudaGPUProfile& p) {
    WireProfile w{};
    if (!read_exact(h, &w, sizeof(w))) return false;
    if (!read_str(h, p.name) || !read_str(h, p.backend)) return false;
    p.vram_gb = w.vram_gb;
    p.free_vram_gb = w.free_vram_gb;
    p.fp64_tflops = w.fp64_tflops;
    p.fp32_tflops = w.fp32_tflops;
    p.device_id = w.device_id;
    p.cc_major = w.cc_major;
    p.cc_minor = w.cc_minor;
    p.sm_count = w.sm_count;
    p.k_neighbors = w.k_neighbors;
    p.stage1_batch = w.stage1_batch;
    p.stage2_batch = w.stage2_batch;
    p.stage1_steps = w.stage1_steps;
    p.stage2_alm_outer = w.stage2_alm_outer;
    p.stage2_lbfgs_iters = w.stage2_lbfgs_iters;
    p.available = (w.available != 0);
    p.use_bf16 = (w.use_bf16 != 0);
    p.supports_fp64 = (w.supports_fp64 != 0);
    return true;
}

inline bool write_layouts(HANDLE h, const std::vector<Layout>& vec) {
    uint32_t count = static_cast<uint32_t>(vec.size());
    uint32_t n = count > 0 ? static_cast<uint32_t>(vec[0].size()) : 0;
    if (!write_exact(h, &count, sizeof(count)) || !write_exact(h, &n, sizeof(n))) return false;
    if (count == 0 || n == 0) return true;
    thread_local std::vector<double> flat;
    flat.resize(static_cast<size_t>(count) * n * 3);
    for (uint32_t b = 0; b < count; ++b) {
        const auto& lay = vec[b];
        double* dst = flat.data() + static_cast<size_t>(b) * n * 3;
        for (uint32_t i = 0; i < n; ++i) {
            dst[i * 3 + 0] = lay[i].x;
            dst[i * 3 + 1] = lay[i].y;
            dst[i * 3 + 2] = lay[i].a;
        }
    }
    return write_exact(h, flat.data(), flat.size() * sizeof(double));
}

inline bool read_layouts(HANDLE h, std::vector<Layout>& vec) {
    uint32_t count = 0, n = 0;
    if (!read_exact(h, &count, sizeof(count)) || !read_exact(h, &n, sizeof(n))) return false;
    if (count > 16384 || n > 2048) return false;
    vec.assign(count, Layout(n));
    if (count == 0 || n == 0) return true;
    thread_local std::vector<double> flat;
    flat.resize(static_cast<size_t>(count) * n * 3);
    if (!read_exact(h, flat.data(), flat.size() * sizeof(double))) return false;
    for (uint32_t b = 0; b < count; ++b) {
        auto& lay = vec[b];
        const double* src = flat.data() + static_cast<size_t>(b) * n * 3;
        for (uint32_t i = 0; i < n; ++i) {
            lay[i] = {src[i * 3 + 0], src[i * 3 + 1], src[i * 3 + 2]};
        }
    }
    return true;
}

inline bool write_layouts_f32(HANDLE h, const std::vector<Layout>& vec) {
    uint32_t count = static_cast<uint32_t>(vec.size());
    uint32_t n = count > 0 ? static_cast<uint32_t>(vec[0].size()) : 0;
    if (!write_exact(h, &count, sizeof(count)) || !write_exact(h, &n, sizeof(n))) return false;
    if (count == 0 || n == 0) return true;
    thread_local std::vector<float> flat;
    flat.resize(static_cast<size_t>(count) * n * 3);
    for (uint32_t b = 0; b < count; ++b) {
        const auto& lay = vec[b];
        float* dst = flat.data() + static_cast<size_t>(b) * n * 3;
        for (uint32_t i = 0; i < n; ++i) {
            dst[i * 3 + 0] = static_cast<float>(lay[i].x);
            dst[i * 3 + 1] = static_cast<float>(lay[i].y);
            dst[i * 3 + 2] = static_cast<float>(lay[i].a);
        }
    }
    return write_exact(h, flat.data(), flat.size() * sizeof(float));
}

inline bool read_layouts_f32(HANDLE h, std::vector<Layout>& vec) {
    uint32_t count = 0, n = 0;
    if (!read_exact(h, &count, sizeof(count)) || !read_exact(h, &n, sizeof(n))) return false;
    if (count > 16384 || n > 2048) return false;
    vec.assign(count, Layout(n));
    if (count == 0 || n == 0) return true;
    thread_local std::vector<float> flat;
    flat.resize(static_cast<size_t>(count) * n * 3);
    if (!read_exact(h, flat.data(), flat.size() * sizeof(float))) return false;
    for (uint32_t b = 0; b < count; ++b) {
        auto& lay = vec[b];
        const float* src = flat.data() + static_cast<size_t>(b) * n * 3;
        for (uint32_t i = 0; i < n; ++i) {
            lay[i] = {static_cast<double>(src[i * 3 + 0]),
                      static_cast<double>(src[i * 3 + 1]),
                      static_cast<double>(src[i * 3 + 2])};
        }
    }
    return true;
}

// Entry point for isolated CUDA subprocess (`--cuda-helper`).
// Runs all WDDM CUDA calls out-of-process so a kernel-level WDDM channel reset (`nvlddmkm` Event ID 153)
// can only terminate this disposable helper while the Win32 GUI + 14 CPU workers stay alive and respawn it.
inline int run_cuda_helper_stdio() {
    HANDLE hIn = GetStdHandle(STD_INPUT_HANDLE);
    HANDLE hRawOut = GetStdHandle(STD_OUTPUT_HANDLE);
    if (!hIn || hIn == INVALID_HANDLE_VALUE || !hRawOut || hRawOut == INVALID_HANDLE_VALUE) {
        return 2;
    }
    HANDLE hOut = INVALID_HANDLE_VALUE;
    if (!DuplicateHandle(GetCurrentProcess(), hRawOut, GetCurrentProcess(), &hOut, 0, FALSE, DUPLICATE_SAME_ACCESS)) {
        return 2;
    }
    // Redirect CRT stdout/stderr to NUL so stray library prints can never corrupt the binary IPC pipe.
    FILE* nul_out = nullptr;
    FILE* nul_err = nullptr;
    freopen_s(&nul_out, "NUL", "w", stdout);
    freopen_s(&nul_err, "NUL", "w", stderr);

    HelperNvmlSampler nvml;
    uint8_t op_byte = 0;
    while (read_exact(hIn, &op_byte, 1)) {
        Op op = static_cast<Op>(op_byte);
        try {
            if (op == Op::IsAvailable) {
                uint8_t ok = 1;
                uint8_t avail = cuda_is_available_native() ? 1 : 0;
                if (!write_exact(hOut, &ok, 1) || !write_exact(hOut, &avail, 1)) break;
            } else if (op == Op::DetectProfile) {
                int32_t args[3] = {};
                if (!read_exact(hIn, args, sizeof(args))) break;
                CudaGPUProfile prof = detect_cuda_profile_native(args[0], args[1], args[2]);
                uint8_t ok = 1;
                if (!write_exact(hOut, &ok, 1) || !write_profile(hOut, prof)) break;
            } else if (op == Op::RelaxStage1) {
                double L_ref = 0.0;
                CudaGPUProfile prof;
                int32_t target_B = 0, top_k = 0;
                uint64_t seed = 0;
                std::vector<Layout> pack;
                if (!read_exact(hIn, &L_ref, sizeof(L_ref)) ||
                    !read_profile(hIn, prof) ||
                    !read_exact(hIn, &target_B, sizeof(target_B)) ||
                    !read_exact(hIn, &top_k, sizeof(top_k)) ||
                    !read_exact(hIn, &seed, sizeof(seed)) ||
                    !read_layouts_f32(hIn, pack)) {
                    break;
                }
                auto res = relax_stage1_only_cuda(pack, L_ref, prof, target_B, top_k, seed);
                int32_t util_pct = -1;
                double vram_gb = 0.0;
                nvml.sample_throttled(prof.device_id, util_pct, vram_gb);
                uint8_t ok = 1;
                uint32_t k_cnt = static_cast<uint32_t>(res.L_top.size());
                if (!write_exact(hOut, &ok, 1) ||
                    !write_layouts(hOut, res.p_top) ||
                    !write_exact(hOut, &k_cnt, sizeof(k_cnt)) ||
                    (k_cnt > 0 && !write_exact(hOut, res.L_top.data(), k_cnt * sizeof(double))) ||
                    (k_cnt > 0 && !write_exact(hOut, res.gap_top.data(), k_cnt * sizeof(double))) ||
                    (k_cnt > 0 && !write_exact(hOut, res.orig_indices.data(), k_cnt * sizeof(int32_t))) ||
                    !write_exact(hOut, &res.stage1_sec, sizeof(double)) ||
                    !write_exact(hOut, &res.batch_size, sizeof(int32_t)) ||
                    !write_exact(hOut, &res.top_k, sizeof(int32_t)) ||
                    !write_exact(hOut, &res.gpu_layouts_per_sec, sizeof(double)) ||
                    !write_exact(hOut, &util_pct, sizeof(int32_t)) ||
                    !write_exact(hOut, &vram_gb, sizeof(double))) {
                    break;
                }
            } else if (op == Op::RelaxStage2) {
                double L_ref = 0.0;
                CudaGPUProfile prof;
                std::vector<Layout> cands;
                if (!read_exact(hIn, &L_ref, sizeof(L_ref)) ||
                    !read_profile(hIn, prof) ||
                    !read_layouts(hIn, cands)) {
                    break;
                }
                auto res = relax_stage2_only_cuda(cands, L_ref, prof);
                int32_t util_pct = -1;
                double vram_gb = 0.0;
                nvml.sample_throttled(prof.device_id, util_pct, vram_gb);
                uint8_t ok = 1;
                uint32_t k_cnt = static_cast<uint32_t>(res.L_top.size());
                if (!write_exact(hOut, &ok, 1) ||
                    !write_layouts(hOut, res.p_top) ||
                    !write_exact(hOut, &k_cnt, sizeof(k_cnt)) ||
                    (k_cnt > 0 && !write_exact(hOut, res.L_top.data(), k_cnt * sizeof(double))) ||
                    (k_cnt > 0 && !write_exact(hOut, res.gap_top.data(), k_cnt * sizeof(double))) ||
                    (k_cnt > 0 && !write_exact(hOut, res.orig_indices.data(), k_cnt * sizeof(int32_t))) ||
                    !write_exact(hOut, &res.stage2_sec, sizeof(double)) ||
                    !write_exact(hOut, &res.batch_size, sizeof(int32_t)) ||
                    !write_exact(hOut, &res.gpu_layouts_per_sec, sizeof(double)) ||
                    !write_exact(hOut, &util_pct, sizeof(int32_t)) ||
                    !write_exact(hOut, &vram_gb, sizeof(double))) {
                    break;
                }
            } else {
                break;
            }
        } catch (const std::exception& exc) {
            uint8_t ok = 0;
            if (!write_exact(hOut, &ok, 1) || !write_str(hOut, exc.what())) break;
        }
    }
    CloseHandle(hOut);
    return 0;
}

class Win32CudaHelperClient {
public:
    Win32CudaHelperClient() {
        job_ = CreateJobObjectW(nullptr, nullptr);
        if (job_) {
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(job_, JobObjectExtendedLimitInformation, &info, sizeof(info));
        }
    }

    ~Win32CudaHelperClient() {
        std::lock_guard<std::mutex> lk(mu_);
        teardown_locked();
        if (job_) CloseHandle(job_);
    }

    void reset() {
        std::lock_guard<std::mutex> lk(mu_);
        teardown_locked();
    }

    bool is_available() {
        std::lock_guard<std::mutex> lk(mu_);
        ensure_started_locked();
        uint8_t op = static_cast<uint8_t>(Op::IsAvailable);
        if (!write_exact(to_child_, &op, 1)) fail_pipe_locked("write IsAvailable");
        check_ok_locked("IsAvailable");
        uint8_t avail = 0;
        if (!read_exact(from_child_, &avail, 1)) fail_pipe_locked("read IsAvailable");
        return avail != 0;
    }

    CudaGPUProfile detect_profile(int n, int device_id, int batch_override) {
        std::lock_guard<std::mutex> lk(mu_);
        ensure_started_locked();
        uint8_t op = static_cast<uint8_t>(Op::DetectProfile);
        int32_t args[3] = {n, device_id, batch_override};
        if (!write_exact(to_child_, &op, 1) || !write_exact(to_child_, args, sizeof(args))) {
            fail_pipe_locked("write DetectProfile");
        }
        check_ok_locked("DetectProfile");
        CudaGPUProfile out;
        if (!read_profile(from_child_, out)) fail_pipe_locked("read DetectProfile");
        return out;
    }

    Stage1CudaOutput relax_stage1(
        const std::vector<Layout>& seed_pack,
        double L_ref,
        const CudaGPUProfile& profile,
        int target_B,
        int top_k,
        uint64_t fanout_seed,
        int* out_util_pct = nullptr,
        double* out_vram_gb = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        ensure_started_locked();
        uint8_t op = static_cast<uint8_t>(Op::RelaxStage1);
        int32_t tb = target_B, tk = top_k;
        if (!write_exact(to_child_, &op, 1) ||
            !write_exact(to_child_, &L_ref, sizeof(L_ref)) ||
            !write_profile(to_child_, profile) ||
            !write_exact(to_child_, &tb, sizeof(tb)) ||
            !write_exact(to_child_, &tk, sizeof(tk)) ||
            !write_exact(to_child_, &fanout_seed, sizeof(fanout_seed)) ||
            !write_layouts_f32(to_child_, seed_pack)) {
            fail_pipe_locked("write RelaxStage1");
        }
        check_ok_locked("RelaxStage1");
        Stage1CudaOutput res;
        uint32_t k_cnt = 0;
        if (!read_layouts(from_child_, res.p_top) ||
            !read_exact(from_child_, &k_cnt, sizeof(k_cnt)) ||
            k_cnt != res.p_top.size()) {
            fail_pipe_locked("read RelaxStage1 layouts");
        }
        res.L_top.resize(k_cnt);
        res.gap_top.resize(k_cnt);
        res.orig_indices.resize(k_cnt);
        int32_t util_pct = -1;
        double vram_gb = 0.0;
        if ((k_cnt > 0 && !read_exact(from_child_, res.L_top.data(), k_cnt * sizeof(double))) ||
            (k_cnt > 0 && !read_exact(from_child_, res.gap_top.data(), k_cnt * sizeof(double))) ||
            (k_cnt > 0 && !read_exact(from_child_, res.orig_indices.data(), k_cnt * sizeof(int32_t))) ||
            !read_exact(from_child_, &res.stage1_sec, sizeof(double)) ||
            !read_exact(from_child_, &res.batch_size, sizeof(int32_t)) ||
            !read_exact(from_child_, &res.top_k, sizeof(int32_t)) ||
            !read_exact(from_child_, &res.gpu_layouts_per_sec, sizeof(double)) ||
            !read_exact(from_child_, &util_pct, sizeof(int32_t)) ||
            !read_exact(from_child_, &vram_gb, sizeof(double))) {
            fail_pipe_locked("read RelaxStage1 metrics");
        }
        if (out_util_pct) *out_util_pct = util_pct;
        if (out_vram_gb) *out_vram_gb = vram_gb;
        return res;
    }

    Stage2CudaOutput relax_stage2(
        const std::vector<Layout>& candidates,
        double L_ref,
        const CudaGPUProfile& profile,
        int* out_util_pct = nullptr,
        double* out_vram_gb = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        ensure_started_locked();
        uint8_t op = static_cast<uint8_t>(Op::RelaxStage2);
        if (!write_exact(to_child_, &op, 1) ||
            !write_exact(to_child_, &L_ref, sizeof(L_ref)) ||
            !write_profile(to_child_, profile) ||
            !write_layouts(to_child_, candidates)) {
            fail_pipe_locked("write RelaxStage2");
        }
        check_ok_locked("RelaxStage2");
        Stage2CudaOutput res;
        uint32_t k_cnt = 0;
        if (!read_layouts(from_child_, res.p_top) ||
            !read_exact(from_child_, &k_cnt, sizeof(k_cnt)) ||
            k_cnt != res.p_top.size()) {
            fail_pipe_locked("read RelaxStage2 layouts");
        }
        res.L_top.resize(k_cnt);
        res.gap_top.resize(k_cnt);
        res.orig_indices.resize(k_cnt);
        int32_t util_pct = -1;
        double vram_gb = 0.0;
        if ((k_cnt > 0 && !read_exact(from_child_, res.L_top.data(), k_cnt * sizeof(double))) ||
            (k_cnt > 0 && !read_exact(from_child_, res.gap_top.data(), k_cnt * sizeof(double))) ||
            (k_cnt > 0 && !read_exact(from_child_, res.orig_indices.data(), k_cnt * sizeof(int32_t))) ||
            !read_exact(from_child_, &res.stage2_sec, sizeof(double)) ||
            !read_exact(from_child_, &res.batch_size, sizeof(int32_t)) ||
            !read_exact(from_child_, &res.gpu_layouts_per_sec, sizeof(double)) ||
            !read_exact(from_child_, &util_pct, sizeof(int32_t)) ||
            !read_exact(from_child_, &vram_gb, sizeof(double))) {
            fail_pipe_locked("read RelaxStage2 metrics");
        }
        if (out_util_pct) *out_util_pct = util_pct;
        if (out_vram_gb) *out_vram_gb = vram_gb;
        return res;
    }

private:
    void ensure_started_locked() {
        if (proc_) {
            DWORD wait_rc = WaitForSingleObject(proc_, 0);
            if (wait_rc == WAIT_TIMEOUT) return;
            DWORD exit_code = 0;
            GetExitCodeProcess(proc_, &exit_code);
            std::fprintf(stderr, "[gpu] Previous CUDA helper pid=%lu exited (code=0x%08lX); respawning clean helper\n",
                         static_cast<unsigned long>(child_pid_), static_cast<unsigned long>(exit_code));
            std::fflush(stderr);
            teardown_locked();
        }

        SECURITY_ATTRIBUTES sa{};
        sa.nLength = sizeof(sa);
        sa.bInheritHandle = TRUE;

        HANDLE child_stdin_rd = nullptr, parent_stdin_wr = nullptr;
        HANDLE parent_stdout_rd = nullptr, child_stdout_wr = nullptr;
        if (!CreatePipe(&child_stdin_rd, &parent_stdin_wr, &sa, 1 << 20)) {
            throw std::runtime_error("CreatePipe(stdin) failed for CUDA helper");
        }
        if (!CreatePipe(&parent_stdout_rd, &child_stdout_wr, &sa, 1 << 20)) {
            CloseHandle(child_stdin_rd);
            CloseHandle(parent_stdin_wr);
            throw std::runtime_error("CreatePipe(stdout) failed for CUDA helper");
        }
        SetHandleInformation(parent_stdin_wr, HANDLE_FLAG_INHERIT, 0);
        SetHandleInformation(parent_stdout_rd, HANDLE_FLAG_INHERIT, 0);

        wchar_t self_buf[MAX_PATH] = {};
        DWORD len = GetModuleFileNameW(nullptr, self_buf, MAX_PATH);
        std::filesystem::path self_path(std::wstring(self_buf, len));
        std::filesystem::path helper_exe = self_path.parent_path() / L"familyforge_v3_native.exe";
        std::error_code ec;
        if (!std::filesystem::exists(helper_exe, ec)) {
            std::fprintf(stderr, "[gpu] warning: familyforge_v3_native.exe not found next to %ls; falling back to self\n",
                         self_path.c_str());
            std::fflush(stderr);
            helper_exe = self_path;
        }

        std::wstring cmd = L"\"" + helper_exe.wstring() + L"\" --cuda-helper";
        std::vector<wchar_t> cmd_mut(cmd.begin(), cmd.end());
        cmd_mut.push_back(L'\0');

        STARTUPINFOW si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = child_stdin_rd;
        si.hStdOutput = child_stdout_wr;
        si.hStdError = child_stdout_wr;

        PROCESS_INFORMATION pi{};
        BOOL ok = CreateProcessW(
            helper_exe.c_str(),
            cmd_mut.data(),
            nullptr,
            nullptr,
            TRUE,
            CREATE_NO_WINDOW | CREATE_SUSPENDED,
            nullptr,
            nullptr,
            &si,
            &pi);

        CloseHandle(child_stdin_rd);
        CloseHandle(child_stdout_wr);

        if (!ok) {
            CloseHandle(parent_stdin_wr);
            CloseHandle(parent_stdout_rd);
            throw std::runtime_error("CreateProcessW failed launching --cuda-helper");
        }

        if (job_) {
            AssignProcessToJobObject(job_, pi.hProcess);
        }
        ResumeThread(pi.hThread);
        CloseHandle(pi.hThread);

        proc_ = pi.hProcess;
        child_pid_ = pi.dwProcessId;
        to_child_ = parent_stdin_wr;
        from_child_ = parent_stdout_rd;
    }

    void check_ok_locked(const char* stage) {
        uint8_t ok = 0;
        if (!read_exact(from_child_, &ok, 1)) {
            fail_pipe_locked(stage);
        }
        if (!ok) {
            std::string err;
            if (!read_str(from_child_, err)) {
                fail_pipe_locked(stage);
            }
            throw std::runtime_error(err);
        }
    }

    [[noreturn]] void fail_pipe_locked(const char* where) {
        DWORD exit_code = 0;
        DWORD pid = child_pid_;
        if (proc_) {
            WaitForSingleObject(proc_, 200);
            GetExitCodeProcess(proc_, &exit_code);
        }
        teardown_locked();
        char buf[256] = {};
        std::snprintf(buf, sizeof(buf),
                      "CUDA helper subprocess (pid=%lu) terminated during %s (exit=0x%08lX / WDDM channel reset)",
                      static_cast<unsigned long>(pid), where, static_cast<unsigned long>(exit_code));
        throw std::runtime_error(buf);
    }

    void teardown_locked() {
        if (to_child_) { CloseHandle(to_child_); to_child_ = nullptr; }
        if (from_child_) { CloseHandle(from_child_); from_child_ = nullptr; }
        if (proc_) {
            if (WaitForSingleObject(proc_, 150) == WAIT_TIMEOUT) {
                TerminateProcess(proc_, 1);
                WaitForSingleObject(proc_, 500);
            }
            CloseHandle(proc_);
            proc_ = nullptr;
        }
        child_pid_ = 0;
    }

    std::mutex mu_;
    HANDLE job_ = nullptr;
    HANDLE proc_ = nullptr;
    DWORD child_pid_ = 0;
    HANDLE to_child_ = nullptr;
    HANDLE from_child_ = nullptr;
};

inline Win32CudaHelperClient& global_cuda_helper() {
    static Win32CudaHelperClient inst;
    return inst;
}

}  // namespace cuda_ipc
}  // namespace ff

#endif  // _WIN32
