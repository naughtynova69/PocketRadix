#include "pocketradix.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

using namespace pocketradix;

static void run_profile() {
    unsigned int threads = 4;
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    threads = static_cast<unsigned int>(si.dwNumberOfProcessors);
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 0) threads = static_cast<unsigned int>(n);
#endif
    std::cout << "{\n"
              << "  \"engine\": \"PocketRadix C++17 Core v0.2.0\",\n"
              << "  \"cpu_threads\": " << threads << ",\n"
              << "  \"micro_page_bytes\": " << sizeof(MicroPageHeader) << ",\n"
              << "  \"ssd_page_bytes\": " << SsdAsVramArena::PAGE_BYTES << ",\n"
              << "  \"recommended_mobile\": \"GUI-JEPA (~150MB) + Qwen3.5-0.8B / LFM3-1.7B (Galaxy F23 5G SD750G / iPhone 13)\",\n"
              << "  \"recommended_edge_tpu\": \"Qwen4-35B-A3B / Inkling 2 Mini (Hot-Expert Pinning + 4KiB SSD-as-VRAM / TPU v5e-1)\"\n"
              << "}\n";
}

static void run_bench_moe() {
    std::mt19937 rng(42);
    auto sample_zipf = [&](int n_exp, int k_act, double alpha) {
        std::vector<double> probs(n_exp);
        for (int i = 0; i < n_exp; ++i) probs[i] = 1.0 / std::pow(static_cast<double>(i + 1), alpha);
        std::discrete_distribution<int> dist(probs.begin(), probs.end());
        std::vector<int> out;
        out.reserve(k_act);
        while (static_cast<int>(out.size()) < k_act) {
            int e = dist(rng);
            if (std::find(out.begin(), out.end(), e) == out.end()) out.push_back(e);
        }
        return out;
    };

    const int L = 8, E = 256, K = 8;
    HotExpertPager pager(L, E);
    for (int t = 0; t < 400; ++t)
        for (int l = 0; l < L; ++l)
            pager.route_token(l, sample_zipf(E, K, 1.25));
    pager.pin_top_k_experts((L * E) / 4, (L * E) / 4);

    long long hits = 0, total = 0;
    for (int t = 0; t < 1600; ++t) {
        for (int l = 0; l < L; ++l) {
            auto st = pager.route_token(l, sample_zipf(E, K, 1.25));
            hits += st.vram_hits;
            total += K;
        }
    }
    double hit_pct = 100.0 * static_cast<double>(hits) / static_cast<double>(total);

    const std::string tmp = "tmp_cli_ssd_arena.bin";
    double ssd_ms = 0.0;
    {
        SsdAsVramArena arena(tmp);
        std::vector<uint8_t> buf(SsdAsVramArena::PAGE_BYTES, 0x3C);
        std::vector<uint8_t> rbuf(SsdAsVramArena::PAGE_BYTES, 0);
        auto t0 = std::chrono::high_resolution_clock::now();
        for (uint32_t p = 0; p < 64; ++p) arena.write_page(p, buf.data());
        for (uint32_t p = 0; p < 64; ++p) arena.read_page(p, rbuf.data());
        auto t1 = std::chrono::high_resolution_clock::now();
        ssd_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    std::remove(tmp.c_str());

    std::cout << "[BENCH-MOE] Qwen4-35B-A3B Hot-Expert VRAM Hit @25% budget = " << hit_pct
              << "% | 64x4KiB SSD-as-VRAM round-trip = " << ssd_ms << " ms\n";
}

static void run_bench_reglut() {
    const int M = 512, K = 1024, G = K / 4;
    std::mt19937 rng(77);
    std::uniform_int_distribution<int> wd(-1, 1);
    std::normal_distribution<float> xd(0.0f, 1.0f);
    std::vector<float> x(K), y_lut(M, 0.0f), y_ref(M, 0.0f);
    for (float& v : x) v = xd(rng);

    std::vector<int8_t> w_raw(M * K);
    std::vector<uint8_t> w_pack(M * G);
    for (int m = 0; m < M; ++m) {
        for (int g = 0; g < G; ++g) {
            int8_t w0 = static_cast<int8_t>(wd(rng));
            int8_t w1 = static_cast<int8_t>(wd(rng));
            int8_t w2 = static_cast<int8_t>(wd(rng));
            int8_t w3 = static_cast<int8_t>(wd(rng));
            w_raw[m * K + g * 4 + 0] = w0;
            w_raw[m * K + g * 4 + 1] = w1;
            w_raw[m * K + g * 4 + 2] = w2;
            w_raw[m * K + g * 4 + 3] = w3;
            w_pack[m * G + g] = pack_4_ternary(w0, w1, w2, w3);
        }
    }
    for (int m = 0; m < M; ++m) {
        float s = 0.0f;
        for (int k = 0; k < K; ++k) s += w_raw[m * K + k] * x[k];
        y_ref[m] = s;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < 100; ++it) reglut_ternary_gemv(x.data(), w_pack.data(), y_lut.data(), M, K);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 100.0;

    float max_err = 0.0f;
    for (int m = 0; m < M; ++m) max_err = std::max(max_err, std::fabs(y_ref[m] - y_lut[m]));
    std::cout << "[BENCH-REGLUT] 512x1024 1.58-bit GEMV latency = " << ms
              << " ms | max_abs_err = " << max_err << "\n";
}

int main(int argc, char** argv) {
    std::string mode = (argc > 1) ? argv[1] : "--all";
    if (mode == "--profile") {
        run_profile();
    } else if (mode == "--bench-moe") {
        run_bench_moe();
    } else if (mode == "--bench-reglut") {
        run_bench_reglut();
    } else {
        run_profile();
        run_bench_moe();
        run_bench_reglut();
    }
    return 0;
}
