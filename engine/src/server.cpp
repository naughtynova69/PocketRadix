// Milestone 5: Zero-Dependency POSIX TCP HTTP/1.1 JSON Inference Server.
// Exposes:
//   GET  /health          -> {"status":"ok","num_layers":28,"rank_k":...}
//   POST /v1/generate_ids -> {"prompt_tokens":[...],"max_new_tokens":64,"alpha":[...],"mode":[...]}
//                            returns {"tokens":[...],"decode_tok_s":...,"telemetry_peak_layer":[p0,p1,p2,p3]}
// Zero external dependencies (standard C++17 + CUDA Runtime + POSIX sockets on Linux).

#include "model.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

using namespace q4steer;

namespace {

#ifndef _WIN32
std::vector<int> extract_int_array(const std::string& body, const std::string& key) {
    std::vector<int> out;
    const std::string pat = "\"" + key + "\"";
    size_t pos = body.find(pat);
    if (pos == std::string::npos) return out;
    size_t lb = body.find('[', pos);
    size_t rb = body.find(']', lb);
    if (lb == std::string::npos || rb == std::string::npos) return out;
    std::stringstream ss(body.substr(lb + 1, rb - lb - 1));
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::atoi(item.c_str()));
    }
    return out;
}

std::vector<float> extract_float_array(const std::string& body, const std::string& key) {
    std::vector<float> out;
    const std::string pat = "\"" + key + "\"";
    size_t pos = body.find(pat);
    if (pos == std::string::npos) return out;
    size_t lb = body.find('[', pos);
    size_t rb = body.find(']', lb);
    if (lb == std::string::npos || rb == std::string::npos) return out;
    std::stringstream ss(body.substr(lb + 1, rb - lb - 1));
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::strtof(item.c_str(), nullptr));
    }
    return out;
}

int extract_int_field(const std::string& body, const std::string& key, int fallback) {
    const std::string pat = "\"" + key + "\"";
    size_t pos = body.find(pat);
    if (pos == std::string::npos) return fallback;
    size_t col = body.find(':', pos);
    if (col == std::string::npos) return fallback;
    return std::atoi(body.c_str() + col + 1);
}

void send_json(int fd, int status, const std::string& json_body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << (status == 200 ? " OK" : " Bad Request") << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Content-Length: " << json_body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << json_body;
    const std::string resp = oss.str();
    (void)::send(fd, resp.data(), resp.size(), 0);
}
#endif

} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    (void)argc;
    (void)argv;
    std::fprintf(stderr, "q4steer_server uses POSIX sockets and targets Linux GPU hosts (Kaggle/Colab).\n");
    return 1;
#else
    std::string model_path;
    int port = 8080;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: %s --model <path.q4steer> [--port 8080]\n", argv[0]);
        return 1;
    }

    Q4SteerRuntime runtime;
    std::string err;
    if (!runtime.init(model_path, 0, 0, &err)) {
        std::fprintf(stderr, "[ERROR] runtime.init failed: %s\n", err.c_str());
        return 1;
    }

    int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    ::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::bind(srv_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 || ::listen(srv_fd, 8) < 0) {
        std::fprintf(stderr, "[ERROR] Failed to bind/listen on port %d\n", port);
        return 1;
    }

    const Q4SteerHeader& hdr = runtime.header();
    std::printf("[q4steer_server] Listening on 0.0.0.0:%d (L=%u, rank_k=%u)\n",
                port, hdr.model_cfg.num_layers, hdr.subspace_meta.rank_k);
    std::fflush(stdout);

    while (true) {
        int cfd = ::accept(srv_fd, nullptr, nullptr);
        if (cfd < 0) continue;

        std::string req(65536, '\0');
        ssize_t n = ::recv(cfd, req.data(), req.size() - 1, 0);
        if (n <= 0) {
            ::close(cfd);
            continue;
        }
        req.resize(static_cast<size_t>(n));

        if (req.rfind("GET /health", 0) == 0) {
            std::ostringstream js;
            js << "{\"status\":\"ok\",\"num_layers\":" << hdr.model_cfg.num_layers
               << ",\"rank_k\":" << hdr.subspace_meta.rank_k << "}";
            send_json(cfd, 200, js.str());
            ::close(cfd);
            continue;
        }

        size_t sep = req.find("\r\n\r\n");
        std::string body = (sep != std::string::npos) ? req.substr(sep + 4) : "";
        std::vector<int> prompt_tokens = extract_int_array(body, "prompt_tokens");
        int max_new = extract_int_field(body, "max_new_tokens", 64);
        std::vector<float> alphas = extract_float_array(body, "alpha");
        std::vector<int> modes = extract_int_array(body, "mode");

        if (prompt_tokens.empty()) {
            send_json(cfd, 400, "{\"error\":\"missing prompt_tokens\"}");
            ::close(cfd);
            continue;
        }

        runtime.reset_kv_cache();
        SteerParams steer{};
        steer.rank_k = static_cast<int>(hdr.subspace_meta.rank_k);
        for (uint32_t j = 0; j < Qwen25Coder7BConfig::kMaxSteerRank; ++j) {
            steer.alpha[j] = (j < alphas.size()) ? alphas[j] : 0.0f;
            steer.mode[j]  = (j < modes.size()) ? static_cast<uint32_t>(modes[j]) : hdr.subspace_meta.default_modes[j];
        }

        int next_tok = 0;
        int pos = 0;
        for (int tok : prompt_tokens) {
            runtime.forward_token(tok, pos++, steer, &next_tok, nullptr);
        }

        std::vector<float> last_prompt_tel;
        runtime.read_telemetry_slot(pos - 1, last_prompt_tel);

        std::vector<int> generated;
        auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < max_new; ++s) {
            generated.push_back(next_tok);
            if (s + 1 == max_new) break;
            runtime.forward_token(next_tok, pos++, steer, &next_tok, nullptr);
        }
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double tok_s = (sec > 0.0 && max_new > 1) ? (static_cast<double>(max_new - 1) / sec) : 0.0;

        const size_t peak_l = (hdr.model_cfg.num_layers > 24) ? 24 : (hdr.model_cfg.num_layers - 1);
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        if (last_prompt_tel.size() >= (peak_l + 1) * 4) {
            p0 = last_prompt_tel[peak_l * 4 + 0];
            p1 = last_prompt_tel[peak_l * 4 + 1];
            p2 = last_prompt_tel[peak_l * 4 + 2];
            p3 = last_prompt_tel[peak_l * 4 + 3];
        }

        std::ostringstream js;
        js << "{\"tokens\":[";
        for (size_t i = 0; i < generated.size(); ++i) {
            if (i > 0) js << ",";
            js << generated[i];
        }
        js << "],\"decode_tok_s\":" << tok_s
           << ",\"telemetry_peak_layer\":[" << p0 << "," << p1 << "," << p2 << "," << p3 << "]}";
        send_json(cfd, 200, js.str());
        ::close(cfd);
    }
    return 0;
#endif
}
