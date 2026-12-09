#include "pocketradix.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <vector>

using namespace pocketradix;

static std::vector<int> sample_zipf_experts(std::mt19937& rng, int num_experts, int k_active, double alpha) {
    std::vector<double> probs(num_experts);
    for (int i = 0; i < num_experts; ++i) {
        probs[i] = 1.0 / std::pow(static_cast<double>(i + 1), alpha);
    }
    std::discrete_distribution<int> dist(probs.begin(), probs.end());
    std::vector<int> picked;
    picked.reserve(k_active);
    while (static_cast<int>(picked.size()) < k_active) {
        int e = dist(rng);
        if (std::find(picked.begin(), picked.end(), e) == picked.end()) {
            picked.push_back(e);
        }
    }
    return picked;
}

static void test_struct_alignment() {
    assert(sizeof(MicroPageHeader) == 64);
    assert(alignof(MicroPageHeader) == 64);
    std::cout << "[PASS] test_struct_alignment (MicroPageHeader = 64B, align = 64B)\n";
}

static void test_hot_expert_qwen4_and_inkling() {
    std::mt19937 rng(42);
    // Qwen4-35B-A3B proxy: 8 layers, 256 experts/layer, 8 active/token, 25% VRAM budget
    const int L = 8, E = 256, K = 8;
    HotExpertPager pager(L, E);

    // Warmup profiling (400 tokens)
    for (int t = 0; t < 400; ++t) {
        for (int l = 0; l < L; ++l) {
            pager.route_token(l, sample_zipf_experts(rng, E, K, 1.25));
        }
    }
    // Pin top 25% experts in VRAM, next 25% in RAM, bottom 50% on SSD
    pager.pin_top_k_experts((L * E) / 4, (L * E) / 4);

    long long vram_hits = 0, total_routes = 0;
    for (int t = 0; t < 1600; ++t) {
        for (int l = 0; l < L; ++l) {
            auto st = pager.route_token(l, sample_zipf_experts(rng, E, K, 1.25));
            vram_hits += st.vram_hits;
            total_routes += K;
        }
    }
    double hit_rate = 100.0 * static_cast<double>(vram_hits) / static_cast<double>(total_routes);
    assert(hit_rate > 75.0);

    // Inkling 2 Mini looped-layer priority test (middle layers 2..5 loop 3x)
    HotExpertPager inkling(8, 128);
    inkling.set_loop_multiplier(2, 6, 3.0f);
    for (int t = 0; t < 200; ++t) {
        for (int l = 0; l < 8; ++l) {
            inkling.route_token(l, sample_zipf_experts(rng, 128, 8, 1.25));
        }
    }
    inkling.pin_top_k_experts((8 * 128) / 4, (8 * 128) / 4);
    int looped_in_vram = 0;
    for (int l = 2; l < 6; ++l) {
        for (int e = 0; e < 128; ++e) {
            if (inkling.get_tier(l, e) == MemoryTier::VRAM_HBM) looped_in_vram++;
        }
    }
    assert(looped_in_vram > 150); // looped layers receive strong VRAM preference
    std::cout << "[PASS] test_hot_expert_qwen4_and_inkling (Qwen4 VRAM hit=" << hit_rate
              << "% @ 25% budget vs ~25% layer-split; Inkling looped VRAM experts=" << looped_in_vram << ")\n";
}

static void test_ssd_as_vram_arena() {
    const std::string tmp_path = "tmp_ssd_arena.bin";
    {
        SsdAsVramArena arena(tmp_path);
        std::vector<uint8_t> wbuf(SsdAsVramArena::PAGE_BYTES);
        std::vector<uint8_t> rbuf(SsdAsVramArena::PAGE_BYTES);

        auto t0 = std::chrono::high_resolution_clock::now();
        for (uint32_t p = 0; p < 64; ++p) {
            for (size_t i = 0; i < wbuf.size(); ++i) {
                wbuf[i] = static_cast<uint8_t>((p * 37 + i) & 0xFF);
            }
            arena.write_page(p, wbuf.data());
        }
        for (uint32_t p = 0; p < 64; ++p) {
            bool ok = arena.read_page(p, rbuf.data());
            assert(ok);
            for (size_t i = 0; i < rbuf.size(); ++i) {
                assert(rbuf[i] == static_cast<uint8_t>((p * 37 + i) & 0xFF));
            }
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << "[PASS] test_ssd_as_vram_arena (64x4KiB byte-exact write+read in " << ms << " ms)\n";
    }
    std::remove(tmp_path.c_str());
}

static void test_uidelta_radix_rope_and_unlearning() {
    // 1) RoPE re-rotation exactness
    const int n_tok = 8, d_h = 128, p1 = 200, delta = 73;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> k_raw(n_tok * d_h);
    for (float& v : k_raw) v = nd(rng);

    std::vector<float> k_p1 = k_raw;
    std::vector<float> k_p2_direct = k_raw;
    rope_rerotate_block(k_p1.data(), n_tok, d_h, p1);
    rope_rerotate_block(k_p2_direct.data(), n_tok, d_h, p1 + delta);
    rope_rerotate_block(k_p1.data(), n_tok, d_h, delta);

    float max_err = 0.0f;
    for (size_t i = 0; i < k_raw.size(); ++i) {
        max_err = std::max(max_err, std::fabs(k_p1[i] - k_p2_direct[i]));
    }
    assert(max_err < 1e-5f);

    // 2) Radix prefix reuse & Theorem 5 cryptographic unlearning
    UiDeltaRadixTree tree;
    std::vector<uint8_t> pub_data(64, 0xAB);
    std::vector<uint8_t> sec_data(64, 0x5E);
    uint32_t pub_id = tree.insert_page(0x1111ULL, 0xAAA1U, 0, TaintPrivilege::SYSTEM, pub_data);
    uint32_t sec_id = tree.insert_page(0x2222ULL, 0xBBB2U, 8, TaintPrivilege::EPHEMERAL_SECRET, sec_data);

    int cleared = tree.unlearn_secret_pages();
    assert(cleared == 1);
    uint32_t found = 0;
    assert(tree.lookup(0x1111ULL, found) && found == pub_id);
    assert(!tree.lookup(0x2222ULL, found));
    for (uint8_t b : tree.get_page(sec_id).payload) assert(b == 0);
    for (uint8_t b : tree.get_page(pub_id).payload) assert(b == 0xAB);

    std::cout << "[PASS] test_uidelta_radix_rope_and_unlearning (RoPE max_err=" << max_err
              << ", secret_cleared=" << cleared << ")\n";
}

static void test_reglut_ternary_parity() {
    const int M = 256, K = 512, G = K / 4;
    std::mt19937 rng(99);
    std::uniform_int_distribution<int> wdist(-1, 1);
    std::normal_distribution<float> xdist(0.0f, 1.0f);

    std::vector<float> x(K);
    for (float& v : x) v = xdist(rng);

    std::vector<int8_t> w_raw(M * K);
    std::vector<uint8_t> w_packed(M * G);
    for (int m = 0; m < M; ++m) {
        for (int g = 0; g < G; ++g) {
            int8_t w0 = static_cast<int8_t>(wdist(rng));
            int8_t w1 = static_cast<int8_t>(wdist(rng));
            int8_t w2 = static_cast<int8_t>(wdist(rng));
            int8_t w3 = static_cast<int8_t>(wdist(rng));
            w_raw[m * K + g * 4 + 0] = w0;
            w_raw[m * K + g * 4 + 1] = w1;
            w_raw[m * K + g * 4 + 2] = w2;
            w_raw[m * K + g * 4 + 3] = w3;
            w_packed[m * G + g] = pack_4_ternary(w0, w1, w2, w3);
        }
    }

    std::vector<float> y_ref(M, 0.0f), y_lut(M, 0.0f);
    for (int m = 0; m < M; ++m) {
        float s = 0.0f;
        for (int k = 0; k < K; ++k) s += w_raw[m * K + k] * x[k];
        y_ref[m] = s;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < 200; ++it) {
        reglut_ternary_gemv(x.data(), w_packed.data(), y_lut.data(), M, K);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 200.0;

    float max_err = 0.0f;
    for (int m = 0; m < M; ++m) {
        max_err = std::max(max_err, std::fabs(y_ref[m] - y_lut[m]));
    }
    assert(max_err < 1e-4f);
    std::cout << "[PASS] test_reglut_ternary_parity (256x512 max_err=" << max_err
              << ", latency=" << ms << " ms)\n";
}

int main() {
    test_struct_alignment();
    test_hot_expert_qwen4_and_inkling();
    test_ssd_as_vram_arena();
    test_uidelta_radix_rope_and_unlearning();
    test_reglut_ternary_parity();
    std::cout << "ALL 5/5 POCKETRADIX C++17 MODULE A TESTS PASSED!\n";
    return 0;
}
