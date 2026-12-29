#include "ff_worker_socket.hpp"
#include "ff_json.hpp"

#include <curl/curl.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <future>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace ff {
namespace {
using Clock = std::chrono::steady_clock;
constexpr size_t max_message = 33 * 1024 * 1024;

void check(CURLcode rc) {
    if (rc == CURLE_OK) return;
    auto msg = std::string("WebSocket: ") + curl_easy_strerror(rc);
    switch (rc) {
    case CURLE_COULDNT_RESOLVE_HOST:
    case CURLE_COULDNT_RESOLVE_PROXY:
    case CURLE_COULDNT_CONNECT:
    case CURLE_OPERATION_TIMEDOUT:
    case CURLE_SEND_ERROR:
    case CURLE_RECV_ERROR:
    case CURLE_GOT_NOTHING:
        throw WorkerUnavailable(msg);
    default:
        throw std::runtime_error(msg);
    }
}

struct CurlInit {
    CurlInit() { check(curl_global_init(CURL_GLOBAL_DEFAULT)); }
    ~CurlInit() { curl_global_cleanup(); }
};

struct Call {
    int64_t id;
    Clock::time_point deadline;
    std::vector<uint8_t> data;
    size_t offset = 0;
    bool reconnected_once = false;
    std::promise<WorkerReply> reply;
};
using Request = std::shared_ptr<Call>;
}  // namespace

// Only the I/O thread touches the easy handle. curl_multi_wakeup interrupts
// its socket poll immediately when another worker queues a request.
struct WorkerSocket::Impl {
    std::string url;
    std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)> headers{nullptr, curl_slist_free_all};
    std::unique_ptr<CURLM, decltype(&curl_multi_cleanup)> poller{nullptr, curl_multi_cleanup};
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> socket{nullptr, curl_easy_cleanup};
    std::mutex mu;
    std::deque<Request> incoming;
    std::atomic<int64_t> next_id{1};
    std::atomic<bool> stopping{false};
    std::atomic<bool> disconnecting{false};
    std::thread io;

    std::deque<Request> sending;
    std::map<int64_t, Request> waiting;
    std::vector<uint8_t> message;
    curl_socket_t fd = CURL_SOCKET_BAD;

    Impl(std::string base, const std::string& token, const std::string& worker_id) {
        static CurlInit init;
        if (base.compare(0, 7, "http://") == 0 || base.compare(0, 8, "https://") == 0)
            base.replace(0, 4, "ws");
        if (base.compare(0, 5, "ws://") != 0 && base.compare(0, 6, "wss://") != 0)
            throw std::invalid_argument("Expected http(s) or ws(s) server URL");
        while (base.back() == '/') base.pop_back();
        url = base + "/api/v3/ws";
        for (auto& h : {"Authorization: Bearer " + token, "X-Worker-ID: " + worker_id,
                        std::string("X-Worker-Gzip: 1"), "X-Worker-Build: " + std::to_string(FF_WORKER_BUILD)}) {
            if (h.find_first_of("\r\n") != std::string::npos) throw std::invalid_argument("Invalid worker header");
            auto* list = curl_slist_append(headers.get(), h.c_str());
            if (!list) throw std::bad_alloc();
            headers.release();
            headers.reset(list);
        }
        poller.reset(curl_multi_init());
        if (!poller) throw std::bad_alloc();
        io = std::thread([this] { run(); });
    }

    ~Impl() {
        stopping = true;
        curl_multi_wakeup(poller.get());
        io.join();
    }

    void connect() {
        socket.reset(curl_easy_init());
        auto* c = socket.get();
        if (!c) throw std::bad_alloc();
        check(curl_easy_setopt(c, CURLOPT_URL, url.c_str()));
        check(curl_easy_setopt(c, CURLOPT_HTTPHEADER, headers.get()));
        check(curl_easy_setopt(c, CURLOPT_USERAGENT,
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 familyforge-client/3.0"));
#ifndef _WIN32
        {
            static const std::string ca_bundle = []() -> std::string {
                for (const char* env_k : {"CURL_CA_BUNDLE", "SSL_CERT_FILE"}) {
                    if (const char* v = std::getenv(env_k); v && *v) {
                        std::error_code ec;
                        if (std::filesystem::exists(v, ec)) return std::string(v);
                    }
                }
                for (const char* cand : {
                         "/etc/ssl/certs/ca-certificates.crt",
                         "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem",
                         "/etc/pki/tls/certs/ca-bundle.crt",
                         "/etc/ssl/cert.pem",
                         "/usr/local/share/certs/ca-root-nss.crt"}) {
                    std::error_code ec;
                    if (std::filesystem::exists(cand, ec)) return std::string(cand);
                }
                return {};
            }();
            if (!ca_bundle.empty()) {
                check(curl_easy_setopt(c, CURLOPT_CAINFO, ca_bundle.c_str()));
            }
        }
#endif
        check(curl_easy_setopt(c, CURLOPT_CONNECT_ONLY, 2L));
        check(curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L));
        check(curl_easy_setopt(c, CURLOPT_TCP_NODELAY, 1L));
        check(curl_easy_setopt(c, CURLOPT_TCP_KEEPALIVE, 1L));
        check(curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT_MS, 10000L));
        check(curl_easy_setopt(c, CURLOPT_TIMEOUT_MS, 15000L));
        auto rc = curl_easy_perform(c);
        long status = 0;
        check(curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &status));
        if (status && status != 101)
            throw std::runtime_error("HTTP " + std::to_string(status) + " upgrading /api/v3/ws");
        check(rc);
        // Clear overall transfer timeout after HTTP 101 upgrade so multi-hour persistent WS I/O never expires Curl_timeleft_ms.
        check(curl_easy_setopt(c, CURLOPT_TIMEOUT_MS, 0L));
        check(curl_easy_getinfo(c, CURLINFO_ACTIVESOCKET, &fd));
        if (fd == CURL_SOCKET_BAD) throw WorkerUnavailable("WebSocket closed on upgrade");
    }

    void receive() {
        uint8_t buf[65536];
        for (;;) {
            size_t n = 0;
            const curl_ws_frame* frame = nullptr;
            auto rc = curl_ws_recv(socket.get(), buf, sizeof(buf), &n, &frame);
            if (rc == CURLE_AGAIN) return;
            check(rc);
            if (frame->flags & CURLWS_CLOSE) throw WorkerUnavailable("WebSocket closed");
            if (frame->flags & (CURLWS_PONG | CURLWS_PING)) continue;
            if (!(frame->flags & CURLWS_BINARY) || message.size() + n > max_message)
                throw std::runtime_error("Invalid WebSocket reply");
            if (frame->bytesleft < 0 || static_cast<uint64_t>(frame->bytesleft) > max_message - message.size() - n)
                throw std::runtime_error("Oversized WebSocket frame");
            if (message.empty()) message.reserve(n + static_cast<size_t>(frame->bytesleft));
            message.insert(message.end(), buf, buf + n);
            if (frame->bytesleft || (frame->flags & CURLWS_CONT)) continue;

            auto lf = std::find(message.begin(), message.end(), '\n');
            if (lf == message.end() || lf - message.begin() > 4096)
                throw std::runtime_error("Invalid WebSocket header");
            auto h = JsonValue::parse(std::string(message.begin(), lf));
            auto it = waiting.find(h["id"].as_int64());
            int status = h["status"].as_int();
            if (it == waiting.end() || status < 100 || status > 599)
                throw std::runtime_error("Unexpected WebSocket reply");
            it->second->reply.set_value({status, h["gzip"].as_bool(), {lf + 1, message.end()}});
            waiting.erase(it);
            message.clear();
        }
    }

    void send() {
        while (!sending.empty()) {
            auto& call = *sending.front();
            size_t n = 0;
            auto rc = curl_ws_send(socket.get(), call.data.data() + call.offset,
                                    call.data.size() - call.offset, &n, 0, CURLWS_BINARY);
            call.offset += n;
            if (rc == CURLE_AGAIN) return;
            check(rc);
            if (call.offset < call.data.size()) return;
            std::vector<uint8_t>().swap(call.data);
            waiting.emplace(call.id, std::move(sending.front()));
            sending.pop_front();
        }
    }

    void step() {
        {
            std::lock_guard<std::mutex> lock(mu);
            while (!incoming.empty()) {
                sending.push_back(std::move(incoming.front()));
                incoming.pop_front();
            }
        }
        if (disconnecting.exchange(false)) {
            if (socket || !sending.empty() || !waiting.empty()) {
                throw std::runtime_error("WebSocket disconnected");
            }
        }
        if (!socket && !sending.empty()) connect();
        auto now = Clock::now();
        auto deadline = now + std::chrono::seconds(30);
        for (auto& item : waiting) deadline = std::min(deadline, item.second->deadline);
        for (auto& call : sending) deadline = std::min(deadline, call->deadline);
        if (now >= deadline) throw WorkerUnavailable("WebSocket request timed out");
        if (socket) {
            receive();
            send();
        }
        curl_waitfd event{fd, CURL_WAIT_POLLIN, 0};
        if (!sending.empty()) event.events |= CURL_WAIT_POLLOUT;
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        if (curl_multi_poll(poller.get(), &event, socket ? 1 : 0, static_cast<int>(ms), nullptr) != CURLM_OK)
            throw std::runtime_error("WebSocket poll failed");
    }

    void run() {
        while (!stopping) {
            bool had_open_socket = (socket != nullptr);
            try {
                step();
            } catch (...) {
                // Any request that already transmitted bytes (offset > 0 or waiting) may have
                // committed on the server and must NEVER be replayed automatically.
                // Requests with offset == 0 when an already-open idle socket dropped have sent
                // zero bytes over the wire and can reconnect transparently once.
                auto error = std::current_exception();
                socket.reset();
                fd = CURL_SOCKET_BAD;
                message.clear();
                auto now = Clock::now();
                std::deque<Request> retry_unsent;
                for (auto& call : sending) {
                    if (had_open_socket && !stopping && call->offset == 0 && !call->reconnected_once && now < call->deadline) {
                        call->reconnected_once = true;
                        retry_unsent.push_back(std::move(call));
                    } else {
                        call->reply.set_exception(error);
                    }
                }
                for (auto& item : waiting) item.second->reply.set_exception(error);
                sending = std::move(retry_unsent);
                waiting.clear();
            }
        }
        auto stopped_err = std::make_exception_ptr(std::runtime_error("WebSocket stopped"));
        socket.reset();
        fd = CURL_SOCKET_BAD;
        message.clear();
        {
            std::lock_guard<std::mutex> lock(mu);
            for (auto& call : incoming) call->reply.set_exception(stopped_err);
            incoming.clear();
        }
        for (auto& call : sending) call->reply.set_exception(stopped_err);
        for (auto& item : waiting) item.second->reply.set_exception(stopped_err);
        sending.clear();
        waiting.clear();
    }
};

WorkerSocket::WorkerSocket(std::string base, const std::string& token, const std::string& worker_id)
    : impl_(std::make_unique<Impl>(std::move(base), token, worker_id)) {}
WorkerSocket::~WorkerSocket() = default;

WorkerReply WorkerSocket::request(const std::string& method, const std::string& path,
                                  const uint8_t* body, size_t length, int timeout_ms) {
    return request_async(method, path, body, length, timeout_ms).get();
}

std::future<WorkerReply> WorkerSocket::request_async(const std::string& method, const std::string& path,
                                                      const uint8_t* body, size_t length, int timeout_ms) {
    auto call = std::make_shared<Call>();
    call->id = impl_->next_id++;
    call->deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    auto h = JsonValue::object({{"id", call->id}, {"method", method}, {"path", path}}).dump() + "\n";
    call->data.reserve(h.size() + length);
    call->data.insert(call->data.end(), h.begin(), h.end());
    if (length) call->data.insert(call->data.end(), body, body + length);
    auto result = call->reply.get_future();
    {
        std::lock_guard<std::mutex> lock(impl_->mu);
        impl_->incoming.push_back(call);
    }
    curl_multi_wakeup(impl_->poller.get());
    return result;
}

void WorkerSocket::disconnect() {
    impl_->disconnecting.store(true);
    curl_multi_wakeup(impl_->poller.get());
}
}  // namespace ff
