#include "config.h"
#include "kernels.cuh"
#include "model.h"
#include "q4steer_format.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace q4steer;

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,       \
                         __LINE__, cudaGetErrorString(err__));                \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

namespace {

std::vector<__half> to_half(const std::vector<float>& v) {
    std::vector<__half> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half(v[i]);
    return h;
}

std::vector<float> from_half(const std::vector<__half>& h) {
    std::vector<float> v(h.size());
    for (size_t i = 0; i < h.size(); ++i) v[i] = __half2float(h[i]);
    return v;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

// 1. W4A16 GEMV parity test
bool test_w4a16_gemv_gpu() {
    const int M = 256, K = 512, gs = 128;
    std::mt19937 rng(101);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);

    std::vector<uint32_t> h_qw(M * (K / 8), 0);
    std::vector<float> h_sc_f(M * (K / gs)), h_zp_f(M * (K / gs)), h_bias_f(M), h_x_f(K);
    for (auto& v : h_sc_f)   v = 0.02f + 0.05f * std::fabs(udist(rng));
    for (auto& v : h_zp_f)   v = 7.5f;
    for (auto& v : h_bias_f) v = udist(rng) * 0.25f;
    for (auto& v : h_x_f)    v = udist(rng);

    auto h_sc = to_half(h_sc_f);
    auto h_zp = to_half(h_zp_f);
    auto h_bias = to_half(h_bias_f);
    auto h_x = to_half(h_x_f);
    auto x_q = from_half(h_x);

    std::vector<float> y_ref(M, 0.0f);
    for (int r = 0; r < M; ++r) {
        float acc = __half2float(h_bias[r]);
        for (int k = 0; k < K; ++k) {
            const uint32_t q = (static_cast<uint32_t>(r * 13 + k * 7)) & 0xFu;
            h_qw[r * (K / 8) + (k / 8)] |= (q << (4u * (k % 8)));
            const int g = k / gs;
            const float sc = __half2float(h_sc[r * (K / gs) + g]);
            const float zp = __half2float(h_zp[r * (K / gs) + g]);
            acc += (static_cast<float>(q) - zp) * sc * x_q[k];
        }
        y_ref[r] = acc;
    }

    uint32_t* d_qw = nullptr;
    __half *d_sc = nullptr, *d_zp = nullptr, *d_bias = nullptr, *d_x = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_qw, h_qw.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_zp, h_zp.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_bias, h_bias.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_y, M * sizeof(__half)));

    CUDA_CHECK(cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_zp, h_zp.data(), h_zp.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__half), cudaMemcpyHostToDevice));

    CUDA_CHECK(launch_w4a16_gemv(d_qw, d_sc, d_zp, d_bias, d_x, d_y, M, K, gs));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__half> h_y(M);
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, M * sizeof(__half), cudaMemcpyDeviceToHost));
    const float err = max_abs_diff(from_half(h_y), y_ref);
    const bool ok = (err < 1e-2f);
    std::printf("[%s] GPU W4A16 GEMV parity (M=%d, K=%d) | max_err=%.6f\n", ok ? "PASS" : "FAIL", M, K, err);

    cudaFree(d_qw); cudaFree(d_sc); cudaFree(d_zp); cudaFree(d_bias); cudaFree(d_x); cudaFree(d_y);
    return ok;
}

// 2. RoPE + KV cache parity test
bool test_rope_kv_cache_gpu() {
    const int nqh = 28, nkvh = 4, hd = 128, pos = 19, max_seq = 32;
    const float theta = Qwen25Coder7BConfig::kRopeTheta;
    std::mt19937 rng(202);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    std::vector<float> q_f(nqh * hd), k_f(nkvh * hd), v_f(nkvh * hd);
    for (auto& v : q_f) v = ndist(rng);
    for (auto& v : k_f) v = ndist(rng);
    for (auto& v : v_f) v = ndist(rng);

    auto q_h = to_half(q_f), k_h = to_half(k_f), v_h = to_half(v_f);
    auto q_ref = from_half(q_h), k_ref = from_half(k_h), v_ref = from_half(v_h);

    auto apply_rope = [&](std::vector<float>& vec, int heads) {
        const int half = hd / 2;
        for (int h = 0; h < heads; ++h) {
            for (int i = 0; i < half; ++i) {
                const double inv_freq = std::pow(static_cast<double>(theta), -2.0 * i / hd);
                const float c = static_cast<float>(std::cos(pos * inv_freq));
                const float s = static_cast<float>(std::sin(pos * inv_freq));
                const float x0 = vec[h * hd + i];
                const float x1 = vec[h * hd + i + half];
                vec[h * hd + i]        = x0 * c - x1 * s;
                vec[h * hd + i + half] = x0 * s + x1 * c;
            }
        }
    };
    apply_rope(q_ref, nqh);
    apply_rope(k_ref, nkvh);

    __half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_kc = nullptr, *d_vc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, q_h.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_k, k_h.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_v, v_h.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_kc, max_seq * nkvh * hd * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_vc, max_seq * nkvh * hd * sizeof(__half)));

    CUDA_CHECK(cudaMemcpy(d_q, q_h.data(), q_h.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, k_h.data(), k_h.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, v_h.data(), v_h.size() * sizeof(__half), cudaMemcpyHostToDevice));

    CUDA_CHECK(launch_rope_kv_cache(d_q, d_k, d_v, d_kc, d_vc, pos, nqh, nkvh, hd, theta));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__half> q_got(nqh * hd), k_got(nkvh * hd), v_got(nkvh * hd);
    CUDA_CHECK(cudaMemcpy(q_got.data(), d_q, q_got.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(k_got.data(), d_kc + pos * nkvh * hd, k_got.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(v_got.data(), d_vc + pos * nkvh * hd, v_got.size() * sizeof(__half), cudaMemcpyDeviceToHost));

    const float err_q = max_abs_diff(from_half(q_got), q_ref);
    const float err_k = max_abs_diff(from_half(k_got), k_ref);
    const float err_v = max_abs_diff(from_half(v_got), v_ref);
    const bool ok = (err_q < 1e-2f) && (err_k < 1e-2f) && (err_v < 1e-4f);
    std::printf("[%s] GPU RoPE + KV Cache parity | err_q=%.6f err_k=%.6f err_v=%.6f\n",
                ok ? "PASS" : "FAIL", err_q, err_k, err_v);

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_kc); cudaFree(d_vc);
    return ok;
}

// 3. GQA Flash Decode parity test
bool test_gqa_flash_decode_gpu() {
    const int seq_len = 64, nqh = 28, nkvh = 4, hd = 128;
    std::mt19937 rng(303);
    std::normal_distribution<float> ndist(0.0f, 0.5f);

    std::vector<float> q_f(nqh * hd), kc_f(seq_len * nkvh * hd), vc_f(seq_len * nkvh * hd);
    for (auto& v : q_f)  v = ndist(rng);
    for (auto& v : kc_f) v = ndist(rng);
    for (auto& v : vc_f) v = ndist(rng);

    auto q_h = to_half(q_f), kc_h = to_half(kc_f), vc_h = to_half(vc_f);
    auto q_q = from_half(q_h), kc_q = from_half(kc_h), vc_q = from_half(vc_h);

    std::vector<float> out_ref(nqh * hd, 0.0f);
    const int ratio = nqh / nkvh;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (int qh = 0; qh < nqh; ++qh) {
        const int kvh = qh / ratio;
        std::vector<float> sc(seq_len);
        float mx = -1e30f;
        for (int t = 0; t < seq_len; ++t) {
            float dot = 0.0f;
            for (int i = 0; i < hd; ++i) dot += q_q[qh * hd + i] * kc_q[(t * nkvh + kvh) * hd + i];
            sc[t] = dot * scale;
            mx = std::max(mx, sc[t]);
        }
        float sum_e = 0.0f;
        for (int t = 0; t < seq_len; ++t) { sc[t] = std::exp(sc[t] - mx); sum_e += sc[t]; }
        for (int i = 0; i < hd; ++i) {
            float acc = 0.0f;
            for (int t = 0; t < seq_len; ++t) acc += (sc[t] / sum_e) * vc_q[(t * nkvh + kvh) * hd + i];
            out_ref[qh * hd + i] = acc;
        }
    }

    __half *d_q = nullptr, *d_kc = nullptr, *d_vc = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, q_h.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_kc, kc_h.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_vc, vc_h.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out, nqh * hd * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_q, q_h.data(), q_h.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kc, kc_h.data(), kc_h.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vc, vc_h.data(), vc_h.size() * sizeof(__half), cudaMemcpyHostToDevice));

    CUDA_CHECK(launch_gqa_flash_decode(d_q, d_kc, d_vc, d_out, seq_len, nqh, nkvh, hd));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__half> out_h(nqh * hd);
    CUDA_CHECK(cudaMemcpy(out_h.data(), d_out, out_h.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    const float err = max_abs_diff(from_half(out_h), out_ref);
    const bool ok = (err < 1e-2f);
    std::printf("[%s] GPU GQA Flash Decode parity (seq=%d) | max_err=%.6f\n", ok ? "PASS" : "FAIL", seq_len, err);

    cudaFree(d_q); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_out);
    return ok;
}

// 4. Fused SwiGLU parity test
bool test_fused_swiglu_gpu() {
    const int n = Qwen25Coder7BConfig::kIntermediateDim;
    std::mt19937 rng(404);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    std::vector<float> g_f(n), u_f(n);
    for (auto& v : g_f) v = ndist(rng);
    for (auto& v : u_f) v = ndist(rng);
    auto g_h = to_half(g_f), u_h = to_half(u_f);
    auto g_q = from_half(g_h), u_q = from_half(u_h);

    std::vector<float> ref(n);
    for (int i = 0; i < n; ++i) ref[i] = (g_q[i] / (1.0f + std::exp(-g_q[i]))) * u_q[i];

    __half *d_g = nullptr, *d_u = nullptr, *d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_g, n * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_u, n * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_o, n * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_g, g_h.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u, u_h.data(), n * sizeof(__half), cudaMemcpyHostToDevice));

    CUDA_CHECK(launch_fused_swiglu(d_g, d_u, d_o, n));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__half> o_h(n);
    CUDA_CHECK(cudaMemcpy(o_h.data(), d_o, n * sizeof(__half), cudaMemcpyDeviceToHost));
    const float err = max_abs_diff(from_half(o_h), ref);
    const bool ok = (err < 1e-2f);
    std::printf("[%s] GPU Fused SwiGLU parity (n=%d) | max_err=%.6f\n", ok ? "PASS" : "FAIL", n, err);

    cudaFree(d_g); cudaFree(d_u); cudaFree(d_o);
    return ok;
}

// 5. Argmax parity test
bool test_sample_argmax_gpu() {
    const int vocab = Qwen25Coder7BConfig::kVocabSize;
    std::mt19937 rng(505);
    std::uniform_real_distribution<float> udist(-10.0f, 10.0f);
    std::vector<float> logits(vocab);
    for (auto& v : logits) v = udist(rng);
    const int target_idx = 123456;
    logits[target_idx] = 42.0f;

    auto l_h = to_half(logits);
    __half* d_l = nullptr;
    int* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_l, vocab * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_l, l_h.data(), vocab * sizeof(__half), cudaMemcpyHostToDevice));

    CUDA_CHECK(launch_sample_argmax(d_l, d_out, vocab));
    CUDA_CHECK(cudaDeviceSynchronize());

    int got = -1;
    CUDA_CHECK(cudaMemcpy(&got, d_out, sizeof(int), cudaMemcpyDeviceToHost));
    const bool ok = (got == target_idx);
    std::printf("[%s] GPU Sample Argmax parity (vocab=%d) | got=%d exp=%d\n",
                ok ? "PASS" : "FAIL", vocab, got, target_idx);

    cudaFree(d_l); cudaFree(d_out);
    return ok;
}

// Micro-benchmarks (100 warmup, 1000 iters) on Qwen2.5-Coder-7B dimensions
void run_microbenchmarks() {
    constexpr int kWarmup = 100;
    constexpr int kIters  = 1000;
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto bench = [&](const char* name, auto&& fn) {
        for (int i = 0; i < kWarmup; ++i) fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < kIters; ++i) fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        std::printf("[BENCH] %-32s | %.2f us/iter\n", name, (ms * 1000.0f) / kIters);
    };

    const int d = Qwen25Coder7BConfig::kHiddenDim;
    const int mlp = Qwen25Coder7BConfig::kIntermediateDim;
    const int gs = Qwen25Coder7BConfig::kQuantGroupSize;
    const int vocab = Qwen25Coder7BConfig::kVocabSize;

    // W4A16 GEMV 3584x3584
    uint32_t* d_qw = nullptr;
    __half *d_sc = nullptr, *d_zp = nullptr, *d_x = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_qw, static_cast<size_t>(mlp) * (d / 8) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_sc, static_cast<size_t>(mlp) * (d / gs) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_zp, static_cast<size_t>(mlp) * (d / gs) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_x, mlp * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_y, vocab * sizeof(__half)));

    bench("w4a16_gemv (3584x3584)", [&]() {
        launch_w4a16_gemv(d_qw, d_sc, d_zp, nullptr, d_x, d_y, d, d, gs);
    });
    bench("w4a16_gemv (18944x3584)", [&]() {
        launch_w4a16_gemv(d_qw, d_sc, d_zp, nullptr, d_x, d_y, mlp, d, gs);
    });
    bench("fused_swiglu (18944)", [&]() {
        launch_fused_swiglu(d_x, d_x, d_y, mlp);
    });
    int* d_tok = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tok, sizeof(int)));
    bench("sample_argmax (152064)", [&]() {
        launch_sample_argmax(d_y, d_tok, vocab);
    });

    cudaFree(d_qw); cudaFree(d_sc); cudaFree(d_zp); cudaFree(d_x); cudaFree(d_y); cudaFree(d_tok);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
}

// Optional end-to-end GPU Q4SteerRuntime parity test against mini_ref.bin
bool test_mini_runtime_gpu(const std::string& model_path, const std::string& ref_path) {
    Q4SteerRuntime rt;
    std::string err;
    if (!rt.init(model_path, 64, 64, &err)) {
        std::fprintf(stderr, "[FAIL] Q4SteerRuntime::init failed: %s\n", err.c_str());
        return false;
    }

    std::ifstream rf(ref_path, std::ios::binary);
    if (!rf.is_open()) {
        std::fprintf(stderr, "[FAIL] Could not open mini_ref.bin: %s\n", ref_path.c_str());
        return false;
    }
    uint32_t magic = 0, num_prompt = 0, vocab = 0, hidden_dim = 0;
    rf.read(reinterpret_cast<char*>(&magic), 4);
    rf.read(reinterpret_cast<char*>(&num_prompt), 4);
    rf.read(reinterpret_cast<char*>(&vocab), 4);
    rf.read(reinterpret_cast<char*>(&hidden_dim), 4);
    if (magic != 0x52454633u) return false;

    std::vector<int32_t> prompt(num_prompt);
    int32_t exp_u = -1, exp_s = -1;
    std::vector<float> ref_u(vocab), ref_s(vocab);
    rf.read(reinterpret_cast<char*>(prompt.data()), num_prompt * sizeof(int32_t));
    rf.read(reinterpret_cast<char*>(&exp_u), 4);
    rf.read(reinterpret_cast<char*>(&exp_s), 4);
    rf.read(reinterpret_cast<char*>(ref_u.data()), vocab * sizeof(float));
    rf.read(reinterpret_cast<char*>(ref_s.data()), vocab * sizeof(float));

    // Unsteered
    SteerParams sp_off{};
    int tok_u = -1;
    std::vector<float> got_u;
    rt.reset_kv_cache();
    for (uint32_t i = 0; i < num_prompt; ++i) {
        rt.forward_token(prompt[i], static_cast<int>(i), sp_off, &tok_u,
                         (i + 1 == num_prompt) ? &got_u : nullptr);
    }
    const float err_u = max_abs_diff(got_u, ref_u);
    const bool ok_u = (err_u < 1e-2f) && (tok_u == exp_u);
    std::printf("[%s] Mini .q4steer GPU Unsteered | max_err=%.6f | tok=%d (exp=%d)\n",
                ok_u ? "PASS" : "FAIL", err_u, tok_u, exp_u);

    // Steered
    SteerParams sp_on{};
    sp_on.rank_k = static_cast<int>(rt.header().subspace_meta.rank_k);
    sp_on.alpha[0] = 1.0f; sp_on.alpha[1] = 0.5f; sp_on.alpha[2] = 0.25f; sp_on.alpha[3] = 0.0f;
    for (int j = 0; j < 4; ++j) sp_on.mode[j] = rt.header().subspace_meta.default_modes[j];
    int tok_s = -1;
    std::vector<float> got_s;
    rt.reset_kv_cache();
    for (uint32_t i = 0; i < num_prompt; ++i) {
        rt.forward_token(prompt[i], static_cast<int>(i), sp_on, &tok_s,
                         (i + 1 == num_prompt) ? &got_s : nullptr);
    }
    const float err_s = max_abs_diff(got_s, ref_s);
    const bool ok_s = (err_s < 1e-2f) && (tok_s == exp_s);
    std::printf("[%s] Mini .q4steer GPU Steered   | max_err=%.6f | tok=%d (exp=%d)\n",
                ok_s ? "PASS" : "FAIL", err_s, tok_s, exp_s);

    return ok_u && ok_s;
}

} // namespace

int main(int argc, char** argv) {
    bool all_ok = true;
    all_ok &= test_w4a16_gemv_gpu();
    all_ok &= test_rope_kv_cache_gpu();
    all_ok &= test_gqa_flash_decode_gpu();
    all_ok &= test_fused_swiglu_gpu();
    all_ok &= test_sample_argmax_gpu();

    run_microbenchmarks();

    if (argc >= 3) {
        all_ok &= test_mini_runtime_gpu(argv[1], argv[2]);
    }

    if (!all_ok) {
        std::fprintf(stderr, "\n=== MILESTONE 3 GPU TESTS FAILED ===\n");
        return 1;
    }
    std::printf("\n=== ALL MILESTONE 3 GPU TESTS PASSED ===\n");
    return 0;
}
