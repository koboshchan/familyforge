#pragma once

#include "ff_win32_ui.hpp"

namespace ff {

struct MacUiAppHooks {
    std::string server_url;
    std::string initial_token;
    bool clear_saved_token = false;
    bool autostart = false;
    int cpu_threads = 1;
    int max_cpu_threads = 1;
    bool cpu_slider_enabled = true;
    std::string role_label;
    bool has_gpu = false;
    int gpu_device_id = 0;
    double initial_main_score = 0.0;
    std::function<std::string(const std::string&, const std::string&, JsonValue*)> verify_token;
    std::function<std::function<void()>(const std::string&, const std::string&,
                                       std::shared_ptr<WorkerTelemetry>)> start_worker_session;
};

std::string mac_gui_saved_server();
int mac_gui_saved_cpu_threads();
std::filesystem::path mac_gui_data_dir();
int run_macos_worker_ui(const MacUiAppHooks& hooks);

struct MetalUsage {
    int busy_percent = 0;
    bool command_in_flight = false;
    uint64_t allocated_bytes = 0;
};
MetalUsage sample_metal_usage();

}  // namespace ff
