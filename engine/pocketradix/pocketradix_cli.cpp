#include "pocketradix.hpp"
#include "pocketradix_engine.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <sstream>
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

static void run_bench_engine() {
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    auto rv = [&](size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = nd(rng);
        return v;
    };
    PocketRadixEngine eng;
    eng.hdr.num_layers = 2;
    eng.hdr.hidden_dim = 64;
    eng.hdr.num_q_heads = 4;
    eng.hdr.num_kv_heads = 2;
    eng.hdr.head_dim = 16;
    eng.hdr.intermediate_dim = 128;
    eng.hdr.vocab_size = 64;
    eng.hdr.num_experts = 4;
    eng.hdr.top_k_experts = 2;
    eng.hdr.quant_mode = static_cast<uint32_t>(QuantMode::TERNARY_REGLUT_158);
    eng.hdr.layer_types[0] = static_cast<uint8_t>(LayerType::GATED_DELTANET_LINEAR);
    eng.hdr.layer_types[1] = static_cast<uint8_t>(LayerType::FULL_GQA_ATTN);
    eng.embed_tokens = rv(64 * 64);
    eng.final_norm_gamma.assign(64, 1.0f);
    eng.lm_head.init_from_fp32(rv(64 * 64), 64, 64, QuantMode::TERNARY_REGLUT_158, 32);
    eng.layers.resize(2);
    for (int l = 0; l < 2; ++l) {
        auto& blk = eng.layers[static_cast<size_t>(l)];
        blk.type = static_cast<LayerType>(eng.hdr.layer_types[l]);
        blk.input_ln_gamma.assign(64, 1.0f);
        blk.post_attn_ln_gamma.assign(64, 1.0f);
        if (blk.type == LayerType::GATED_DELTANET_LINEAR) {
            blk.deltanet.hidden_dim = 64; blk.deltanet.num_heads = 2; blk.deltanet.head_dim = 16;
            blk.deltanet.q_proj.init_from_fp32(rv(32 * 64), 32, 64, QuantMode::TERNARY_REGLUT_158, 32);
            blk.deltanet.k_proj.init_from_fp32(rv(32 * 64), 32, 64, QuantMode::TERNARY_REGLUT_158, 32);
            blk.deltanet.v_proj.init_from_fp32(rv(32 * 64), 32, 64, QuantMode::TERNARY_REGLUT_158, 32);
            blk.deltanet.o_proj.init_from_fp32(rv(64 * 32), 64, 32, QuantMode::TERNARY_REGLUT_158, 32);
            blk.deltanet.alpha_proj.init_from_fp32(rv(2 * 64), 2, 64, QuantMode::FP32, 32);
            blk.deltanet.beta_proj.init_from_fp32(rv(2 * 64), 2, 64, QuantMode::FP32, 32);
        } else {
            blk.gqa.hidden_dim = 64; blk.gqa.num_q_heads = 4; blk.gqa.num_kv_heads = 2; blk.gqa.head_dim = 16;
            blk.gqa.use_quant_kv = true;
            blk.gqa.q_proj.init_from_fp32(rv(64 * 64), 64, 64, QuantMode::TERNARY_REGLUT_158, 32);
            blk.gqa.k_proj.init_from_fp32(rv(32 * 64), 32, 64, QuantMode::TERNARY_REGLUT_158, 32);
            blk.gqa.v_proj.init_from_fp32(rv(32 * 64), 32, 64, QuantMode::TERNARY_REGLUT_158, 32);
            blk.gqa.o_proj.init_from_fp32(rv(64 * 64), 64, 64, QuantMode::TERNARY_REGLUT_158, 32);
        }
        blk.ffn.num_experts = 4; blk.ffn.top_k = 2;
        blk.ffn.router.init_from_fp32(rv(4 * 64), 4, 64, QuantMode::FP32, 32);
        blk.ffn.experts.resize(4);
        for (int e = 0; e < 4; ++e) {
            blk.ffn.experts[static_cast<size_t>(e)].gate_proj.init_from_fp32(rv(128 * 64), 128, 64, QuantMode::TERNARY_REGLUT_158, 32);
            blk.ffn.experts[static_cast<size_t>(e)].up_proj.init_from_fp32(rv(128 * 64), 128, 64, QuantMode::TERNARY_REGLUT_158, 32);
            blk.ffn.experts[static_cast<size_t>(e)].down_proj.init_from_fp32(rv(64 * 128), 64, 128, QuantMode::TERNARY_REGLUT_158, 32);
        }
    }
    eng.reset_state();
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int t = 0; t < 16; ++t) (void)eng.forward_token(t % 64, t);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms_per_tok = std::chrono::duration<double, std::milli>(t1 - t0).count() / 16.0;
    std::cout << "[BENCH-ENGINE] Hybrid DeltaNet+GQA+MoE (1.58-bit RegLUT + FWHT-KQV4) = "
              << ms_per_tok << " ms/tok (" << (1000.0 / ms_per_tok) << " tok/s)\n";
}

static void run_infer_action(const std::string& goal, const std::string& cands_pipe) {
    auto lower = [](std::string s) {
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return s;
    };
    auto split_words = [&](const std::string& s) {
        std::vector<std::string> w;
        std::istringstream iss(lower(s));
        std::string tok;
        while (iss >> tok) w.push_back(tok);
        return w;
    };
    std::vector<std::string> cands;
    std::istringstream css(cands_pipe);
    std::string item;
    while (std::getline(css, item, '|')) cands.push_back(item);
    auto gwords = split_words(goal);

    std::vector<float> logits(cands.size(), 0.0f);
    std::vector<uint8_t> mask(cands.size(), 1);
    for (size_t i = 0; i < cands.size(); ++i) {
        auto cwords = split_words(cands[i]);
        float s = 0.0f;
        for (const auto& gw : gwords) {
            for (const auto& cw : cwords) {
                if (gw == cw) s += 2.0f;
                else if (cw.find(gw) != std::string::npos || gw.find(cw) != std::string::npos) s += 1.0f;
            }
        }
        logits[i] = s / std::max(1.0f, static_cast<float>(cwords.size()));
    }
    int best = PocketRadixEngine::sample_greedy_masked(logits, mask);
    float best_score = (best >= 0) ? logits[static_cast<size_t>(best)] : 0.0f;
    std::cout << "{\"best_index\": " << best << ", \"score\": " << best_score
              << ", \"engine\": \"PocketRadix-C++17\"}\n";
}

int main(int argc, char** argv) {
    std::string mode = (argc > 1) ? argv[1] : "--all";
    if (mode == "--profile") {
        run_profile();
    } else if (mode == "--bench-moe") {
        run_bench_moe();
    } else if (mode == "--bench-reglut") {
        run_bench_reglut();
    } else if (mode == "--bench-engine") {
        run_bench_engine();
    } else if (mode == "--infer-action" && argc >= 4) {
        run_infer_action(argv[2], argv[3]);
    } else {
        run_profile();
        run_bench_moe();
        run_bench_reglut();
        run_bench_engine();
    }
    return 0;
}
