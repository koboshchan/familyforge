#pragma once

#include <cstdint>
#include <future>
#include <memory>
#include <string>
#include <stdexcept>
#include <vector>

namespace ff {

// Only connectivity failures can authorize work from a verified local cache.
struct WorkerUnavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct WorkerReply {
    int status;
    bool gzip;
    std::vector<uint8_t> body;

    std::string body_text() const { return {body.begin(), body.end()}; }
};

// Thread-safe. Each call blocks only its caller, including long-poll sync.
class WorkerSocket {
public:
    WorkerSocket(std::string url, const std::string& token, const std::string& worker_id);
    ~WorkerSocket();

    std::future<WorkerReply> request_async(const std::string& method, const std::string& path,
                                           const uint8_t* body, size_t length, int timeout_ms);
    WorkerReply request(const std::string& method, const std::string& path,
                        const uint8_t* body, size_t length, int timeout_ms);

    // Interrupts any blocked long-poll call (e.g. background sync) immediately during shutdown.
    void disconnect();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ff
