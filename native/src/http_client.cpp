#include "ff_http.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <stdexcept>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winhttp.h>
#else
#include <curl/curl.h>
#endif

namespace ff {
namespace {

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string trim_ascii(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) throw std::runtime_error("MultiByteToWideChar failed");
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return std::string();
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return std::string();
    std::string s(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

struct WinHttpHandle {
    HINTERNET h = nullptr;
    explicit WinHttpHandle(HINTERNET handle = nullptr) : h(handle) {}
    ~WinHttpHandle() { if (h) WinHttpCloseHandle(h); }
    WinHttpHandle(const WinHttpHandle&) = delete;
    WinHttpHandle& operator=(const WinHttpHandle&) = delete;
};
#endif

}  // namespace

HttpResponse http_request(
    const std::string& method,
    const std::string& full_url,
    const std::vector<std::pair<std::string, std::string>>& headers,
    const uint8_t* body,
    size_t body_len,
    int timeout_ms) {
#ifdef _WIN32
    std::wstring wurl = utf8_to_wide(full_url);
    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    wchar_t host_buf[256] = {};
    wchar_t path_buf[2048] = {};
    uc.lpszHostName = host_buf;
    uc.dwHostNameLength = 255;
    uc.lpszUrlPath = path_buf;
    uc.dwUrlPathLength = 2047;

    if (!WinHttpCrackUrl(wurl.c_str(), static_cast<DWORD>(wurl.size()), 0, &uc)) {
        throw std::runtime_error("WinHttpCrackUrl failed for URL: " + full_url);
    }

    // Reuse a process-wide thread-safe WinHTTP session so TLS 1.3 tickets and HTTP keep-alive
    // sockets are pooled across requests (prevents TCP ephemeral port churn over multi-hour runs).
    static HINTERNET s_session = []() {
        HINTERNET h = WinHttpOpen(
            L"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 familyforge-client/3.0",
            WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
            WINHTTP_NO_PROXY_NAME,
            WINHTTP_NO_PROXY_BYPASS,
            0);
        if (h) {
            DWORD max_conns = 64;
            WinHttpSetOption(h, WINHTTP_OPTION_MAX_CONNS_PER_SERVER, &max_conns, sizeof(max_conns));
        }
        return h;
    }();
    if (!s_session) throw std::runtime_error("WinHttpOpen failed");

    WinHttpHandle hConnect(WinHttpConnect(
        s_session,
        std::wstring(uc.lpszHostName, uc.dwHostNameLength).c_str(),
        uc.nPort,
        0));
    if (!hConnect.h) throw std::runtime_error("WinHttpConnect failed: " + full_url);

    DWORD flags = (uc.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0;
    std::wstring wmethod = utf8_to_wide(method);
    std::wstring wpath(uc.lpszUrlPath, uc.dwUrlPathLength);
    if (wpath.empty()) wpath = L"/";

    WinHttpHandle hReq(WinHttpOpenRequest(
        hConnect.h,
        wmethod.c_str(),
        wpath.c_str(),
        nullptr,
        WINHTTP_NO_REFERER,
        WINHTTP_DEFAULT_ACCEPT_TYPES,
        flags));
    if (!hReq.h) throw std::runtime_error("WinHttpOpenRequest failed");
    WinHttpSetTimeouts(hReq.h, timeout_ms, timeout_ms, timeout_ms, timeout_ms);

    std::wstring hdr_block;
    for (const auto& kv : headers) {
        hdr_block += utf8_to_wide(kv.first + ": " + kv.second + "\r\n");
    }
    if (!hdr_block.empty()) {
        WinHttpAddRequestHeaders(
            hReq.h,
            hdr_block.c_str(),
            static_cast<DWORD>(hdr_block.size()),
            WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE);
    }

    DWORD total_len = static_cast<DWORD>(body_len);
    LPVOID opt_data = (body && body_len > 0) ? const_cast<uint8_t*>(body) : WINHTTP_NO_REQUEST_DATA;
    DWORD opt_len = (body && body_len > 0) ? total_len : 0;

    if (!WinHttpSendRequest(hReq.h, WINHTTP_NO_ADDITIONAL_HEADERS, 0, opt_data, opt_len, opt_len, 0)) {
        DWORD err = GetLastError();
        throw std::runtime_error("WinHttpSendRequest failed (err=" + std::to_string(err) + ") for " + full_url);
    }
    if (!WinHttpReceiveResponse(hReq.h, nullptr)) {
        DWORD err = GetLastError();
        throw std::runtime_error("WinHttpReceiveResponse failed (err=" + std::to_string(err) + ") for " + full_url);
    }

    HttpResponse resp;
    DWORD status_code = 0;
    DWORD sz_status = sizeof(status_code);
    WinHttpQueryHeaders(
        hReq.h,
        WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
        WINHTTP_HEADER_NAME_BY_INDEX,
        &status_code,
        &sz_status,
        WINHTTP_NO_HEADER_INDEX);
    resp.status = static_cast<int>(status_code);

    DWORD raw_hdr_bytes = 0;
    WinHttpQueryHeaders(
        hReq.h,
        WINHTTP_QUERY_RAW_HEADERS_CRLF,
        WINHTTP_HEADER_NAME_BY_INDEX,
        WINHTTP_NO_OUTPUT_BUFFER,
        &raw_hdr_bytes,
        WINHTTP_NO_HEADER_INDEX);
    if (raw_hdr_bytes > sizeof(wchar_t)) {
        std::wstring whdrs(raw_hdr_bytes / sizeof(wchar_t), L'\0');
        if (WinHttpQueryHeaders(
                hReq.h,
                WINHTTP_QUERY_RAW_HEADERS_CRLF,
                WINHTTP_HEADER_NAME_BY_INDEX,
                whdrs.data(),
                &raw_hdr_bytes,
                WINHTTP_NO_HEADER_INDEX)) {
            std::string all_h = wide_to_utf8(whdrs);
            size_t start = 0;
            while (start < all_h.size()) {
                size_t nl = all_h.find('\n', start);
                if (nl == std::string::npos) nl = all_h.size();
                std::string line = trim_ascii(all_h.substr(start, nl - start));
                size_t col = line.find(':');
                if (col != std::string::npos) {
                    resp.headers[to_lower_ascii(trim_ascii(line.substr(0, col)))] =
                        trim_ascii(line.substr(col + 1));
                }
                start = nl + 1;
            }
        }
    }

    while (true) {
        DWORD avail = 0;
        if (!WinHttpQueryDataAvailable(hReq.h, &avail)) break;
        if (avail == 0) break;
        size_t old_sz = resp.body.size();
        resp.body.resize(old_sz + avail);
        DWORD got = 0;
        if (!WinHttpReadData(hReq.h, resp.body.data() + old_sz, avail, &got)) {
            throw std::runtime_error("WinHttpReadData failed");
        }
        resp.body.resize(old_sz + got);
    }
    return resp;

#else
    CURL* curl = curl_easy_init();
    if (!curl) throw std::runtime_error("curl_easy_init failed");

    HttpResponse resp;
    curl_easy_setopt(curl, CURLOPT_URL, full_url.c_str());
    curl_easy_setopt(curl, CURLOPT_CUSTOMREQUEST, method.c_str());
    curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, static_cast<long>(timeout_ms));
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_USERAGENT,
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 familyforge-client/3.0");

    struct curl_slist* hdr_list = nullptr;
    for (const auto& kv : headers) {
        std::string hline = kv.first + ": " + kv.second;
        hdr_list = curl_slist_append(hdr_list, hline.c_str());
    }
    if (hdr_list) curl_easy_setopt(curl, CURLOPT_HTTPHEADER, hdr_list);

    if (body && body_len > 0) {
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(body_len));
    }

    auto write_cb = +[](char* ptr, size_t size, size_t nmemb, void* userdata) -> size_t {
        size_t total = size * nmemb;
        auto* vec = static_cast<std::vector<uint8_t>*>(userdata);
        vec->insert(vec->end(), reinterpret_cast<uint8_t*>(ptr), reinterpret_cast<uint8_t*>(ptr) + total);
        return total;
    };
    auto header_cb = +[](char* buffer, size_t size, size_t nitems, void* userdata) -> size_t {
        size_t total = size * nitems;
        auto* hmap = static_cast<std::map<std::string, std::string>*>(userdata);
        std::string line(buffer, total);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            (*hmap)[to_lower_ascii(trim_ascii(line.substr(0, col)))] = trim_ascii(line.substr(col + 1));
        }
        return total;
    };

    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &resp.body);
    curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, header_cb);
    curl_easy_setopt(curl, CURLOPT_HEADERDATA, &resp.headers);

    CURLcode res = curl_easy_perform(curl);
    long http_code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);
    resp.status = static_cast<int>(http_code);

    if (hdr_list) curl_slist_free_all(hdr_list);
    curl_easy_cleanup(curl);

    if (res != CURLE_OK) {
        throw std::runtime_error(std::string("libcurl error: ") + curl_easy_strerror(res));
    }
    return resp;
#endif
}

}  // namespace ff
