#include "config.h"
#include "kernels.cuh"
#include "q4steer_format.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

// Strict naive TWO-PASS FP32 reference (no norm shortcut!)
void naive_two_pass_fp32_reference(
    const std::vector<float>& x,
    const std::vector<float>& dx,
    const std::vector<float>& gamma,
    const std::vector<float>& U, // [K, d]
    const float               tau[4],
    const float               gain[4],
    const SteerParams&        params,
    float                     eps,
    int                       d,
    int                       num_tokens,
    std::vector<float>&       h_out_ref,
    std::vector<float>&       norm_out_ref,
    std::vector<float>&       p_ref
) {
    h_out_ref.assign(static_cast<size_t>(num_tokens) * d, 0.0f);
    norm_out_ref.assign(static_cast<size_t>(num_tokens) * d, 0.0f);
    p_ref.assign(static_cast<size_t>(num_tokens) * 4, 0.0f);

    const int K = params.rank_k;
    for (int t = 0; t < num_tokens; ++t) {
        const size_t base = static_cast<size_t>(t) * d;

        // Pass 1a: h = x + dx
        std::vector<double> h(d);
        for (int i = 0; i < d; ++i) {
            h[i] = static_cast<double>(x[base + i]) +
                   (dx.empty() ? 0.0 : static_cast<double>(dx[base + i]));
        }

        // Pass 1b: p_j = dot(h, u_j), gate c_j, compute h' = h + sum c_j u_j
        double c[4] = {0.0, 0.0, 0.0, 0.0};
        for (int j = 0; j < K; ++j) {
            double pj = 0.0;
            for (int i = 0; i < d; ++i) {
                pj += h[i] * static_cast<double>(U[static_cast<size_t>(j) * d + i]);
            }
            p_ref[static_cast<size_t>(t) * 4 + j] = static_cast<float>(pj);
            const double eff_alpha = static_cast<double>(params.alpha[j]) * static_cast<double>(gain[j]);
            switch (static_cast<SteerAxisMode>(params.mode[j])) {
                case SteerAxisMode::CLAMPED_SUPPRESS:
                    c[j] = (pj > static_cast<double>(tau[j])) ? (-eff_alpha * pj) : 0.0;
                    break;
                case SteerAxisMode::AMPLIFY:
                    c[j] = eff_alpha;
                    break;
                case SteerAxisMode::CLAMPED_AMPLIFY:
                    c[j] = (pj < static_cast<double>(tau[j])) ? eff_alpha : 0.0;
                    break;
                case SteerAxisMode::OFF:
                default:
                    c[j] = 0.0;
                    break;
            }
        }

        std::vector<double> hp(d);
        for (int i = 0; i < d; ++i) {
            double v = h[i];
            for (int j = 0; j < K; ++j) {
                v += c[j] * static_cast<double>(U[static_cast<size_t>(j) * d + i]);
            }
            hp[i] = v;
            h_out_ref[base + i] = static_cast<float>(v);
        }

        // Pass 2 (Naive): explicitly recompute ||h'||^2 from h'
        double norm_sq_hp = 0.0;
        for (int i = 0; i < d; ++i) {
            norm_sq_hp += hp[i] * hp[i];
        }
        const double inv_rms = 1.0 / std::sqrt(norm_sq_hp / static_cast<double>(d) + static_cast<double>(eps));

        for (int i = 0; i < d; ++i) {
            norm_out_ref[base + i] = static_cast<float>(hp[i] * inv_rms * static_cast<double>(gamma[i]));
        }
    }
}

// Gram-Schmidt orthonormalization on host (double precision)
std::vector<float> make_orthonormal_basis(int K, int d, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> dist(0.0, 1.0);
    std::vector<std::vector<double>> vecs(K, std::vector<double>(d));

    for (int j = 0; j < K; ++j) {
        for (int i = 0; i < d; ++i) vecs[j][i] = dist(rng);
        for (int prev = 0; prev < j; ++prev) {
            double dot = 0.0;
            for (int i = 0; i < d; ++i) dot += vecs[j][i] * vecs[prev][i];
            for (int i = 0; i < d; ++i) vecs[j][i] -= dot * vecs[prev][i];
        }
        double norm = 0.0;
        for (int i = 0; i < d; ++i) norm += vecs[j][i] * vecs[j][i];
        norm = std::sqrt(norm);
        for (int i = 0; i < d; ++i) vecs[j][i] /= norm;
    }

    std::vector<float> flat(static_cast<size_t>(K) * d);
    for (int j = 0; j < K; ++j) {
        for (int i = 0; i < d; ++i) {
            flat[static_cast<size_t>(j) * d + i] = static_cast<float>(vecs[j][i]);
        }
    }
    return flat;
}

std::vector<__half> to_half_vec(const std::vector<float>& src) {
    std::vector<__half> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) dst[i] = __float2half(src[i]);
    return dst;
}

std::vector<float> from_half_vec(const std::vector<__half>& src) {
    std::vector<float> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) dst[i] = __half2float(src[i]);
    return dst;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

bool run_parity_case(
    const char*        name,
    int                d,
    int                num_tokens,
    const SteerParams& params,
    const float        tau[4],
    const float        gain[4],
    bool               test_in_place_alias,
    float              tol_norm,
    float              tol_h
) {
    std::mt19937 rng(42 + num_tokens);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> gdist(0.5f, 1.5f);

    std::vector<float> x_f32(static_cast<size_t>(num_tokens) * d);
    std::vector<float> dx_f32(static_cast<size_t>(num_tokens) * d);
    std::vector<float> gamma_f32(d);
    for (auto& v : x_f32) v = dist(rng);
    for (auto& v : dx_f32) v = dist(rng) * 0.25f;
    for (auto& v : gamma_f32) v = gdist(rng);

    const int K = params.rank_k;
    std::vector<float> U_f32 = (K > 0) ? make_orthonormal_basis(K, d, 1337) : std::vector<float>{};

    // Round inputs to FP16 and back to FP32 so reference compares identical FP16 inputs
    std::vector<__half> x_h     = to_half_vec(x_f32);
    std::vector<__half> dx_h    = to_half_vec(dx_f32);
    std::vector<__half> gamma_h = to_half_vec(gamma_f32);
    std::vector<__half> U_h     = to_half_vec(U_f32);

    std::vector<float> x_q     = from_half_vec(x_h);
    std::vector<float> dx_q    = from_half_vec(dx_h);
    std::vector<float> gamma_q = from_half_vec(gamma_h);
    std::vector<float> U_q     = from_half_vec(U_h);

    std::vector<float> h_ref, norm_ref, p_ref;
    naive_two_pass_fp32_reference(
        x_q, dx_q, gamma_q, U_q, tau, gain, params,
        Qwen25Coder7BConfig::kRmsNormEps, d, num_tokens, h_ref, norm_ref, p_ref);

    __half *d_x = nullptr, *d_dx = nullptr, *d_gamma = nullptr, *d_U = nullptr;
    __half *d_hout = nullptr, *d_nout = nullptr;
    float  *d_tau = nullptr, *d_gain = nullptr, *d_tel = nullptr;

    const size_t act_bytes = static_cast<size_t>(num_tokens) * d * sizeof(__half);
    CUDA_CHECK(cudaMalloc(&d_x, act_bytes));
    CUDA_CHECK(cudaMalloc(&d_dx, act_bytes));
    CUDA_CHECK(cudaMalloc(&d_gamma, d * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_nout, act_bytes));
    if (!test_in_place_alias) {
        CUDA_CHECK(cudaMalloc(&d_hout, act_bytes));
    } else {
        d_hout = d_x;
    }

    CUDA_CHECK(cudaMemcpy(d_x, x_h.data(), act_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dx, dx_h.data(), act_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, gamma_h.data(), d * sizeof(__half), cudaMemcpyHostToDevice));

    if (K > 0) {
        CUDA_CHECK(cudaMalloc(&d_U, U_h.size() * sizeof(__half)));
        CUDA_CHECK(cudaMemcpy(d_U, U_h.data(), U_h.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_tau, 4 * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_tau, tau, 4 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_gain, 4 * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_gain, gain, 4 * sizeof(float), cudaMemcpyHostToDevice));
    }

    const int tel_cap = 16;
    const int tel_layers = 28;
    const int layer_idx = 14;
    const int tok_offset = 3;
    CUDA_CHECK(cudaMalloc(&d_tel, tel_cap * tel_layers * 4 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_tel, 0, tel_cap * tel_layers * 4 * sizeof(float)));

    TelemetryRingBuffer tel{d_tel, tel_cap, tel_layers};

    CUDA_CHECK(launch_fused_subspace_steer_rmsnorm(
        d_x, d_dx, d_gamma, d_U, d_tau, d_gain,
        d_hout, d_nout, params, Qwen25Coder7BConfig::kRmsNormEps,
        d, num_tokens, tel, layer_idx, tok_offset, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__half> h_gpu_h(static_cast<size_t>(num_tokens) * d);
    std::vector<__half> n_gpu_h(static_cast<size_t>(num_tokens) * d);
    CUDA_CHECK(cudaMemcpy(h_gpu_h.data(), d_hout, act_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(n_gpu_h.data(), d_nout, act_bytes, cudaMemcpyDeviceToHost));

    std::vector<float> h_gpu = from_half_vec(h_gpu_h);
    std::vector<float> n_gpu = from_half_vec(n_gpu_h);
    std::vector<float> n_ref_f16 = from_half_vec(to_half_vec(norm_ref));

    const float err_h = max_abs_diff(h_gpu, h_ref);
    const float err_n = max_abs_diff(n_gpu, norm_ref);
    const float err_n_f16 = max_abs_diff(n_gpu, n_ref_f16);

    float err_tel = 0.0f;
    if (K > 0) {
        std::vector<float> tel_host(tel_cap * tel_layers * 4);
        CUDA_CHECK(cudaMemcpy(tel_host.data(), d_tel, tel_host.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int t = 0; t < num_tokens; ++t) {
            const int slot = (tok_offset + t) % tel_cap;
            const int base = (slot * tel_layers + layer_idx) * 4;
            for (int j = 0; j < K; ++j) {
                err_tel = std::max(err_tel, std::fabs(tel_host[base + j] - p_ref[t * 4 + j]));
            }
        }
    }

    const bool pass = (err_n < tol_norm) && (err_n_f16 < tol_norm) && (err_h < tol_h) && (err_tel < 1e-3f);
    std::printf("[%s] %-42s | d=%4d tok=%d K=%d | err_n=%.6f vs_f16=%.6f err_h=%.6f err_tel=%.6f\n",
                pass ? "PASS" : "FAIL", name, d, num_tokens, K, err_n, err_n_f16, err_h, err_tel);

    cudaFree(d_x);
    cudaFree(d_dx);
    cudaFree(d_gamma);
    cudaFree(d_nout);
    if (!test_in_place_alias) cudaFree(d_hout);
    if (d_U) cudaFree(d_U);
    if (d_tau) cudaFree(d_tau);
    if (d_gain) cudaFree(d_gain);
    cudaFree(d_tel);
    return pass;
}

bool run_python_fixture_test(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        std::printf("[SKIP] External Python fixture not found at %s (run prep/generate_test_fixtures.py)\n",
                    path.c_str());
        return true;
    }

    uint32_t magic = 0, d = 0, K = 0, num_cases = 0;
    f.read(reinterpret_cast<char*>(&magic), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    f.read(reinterpret_cast<char*>(&K), 4);
    f.read(reinterpret_cast<char*>(&num_cases), 4);
    if (magic != 0x58494651u) { // "QFIX"
        std::fprintf(stderr, "[FAIL] Bad fixture magic in %s\n", path.c_str());
        return false;
    }

    bool all_ok = true;
    for (uint32_t c = 0; c < num_cases; ++c) {
        SteerParams params{};
        params.rank_k = static_cast<int>(K);
        float tau[4], gain[4], eps = 1e-6f;
        f.read(reinterpret_cast<char*>(params.alpha), 4 * sizeof(float));
        f.read(reinterpret_cast<char*>(params.mode),  4 * sizeof(uint32_t));
        f.read(reinterpret_cast<char*>(tau),          4 * sizeof(float));
        f.read(reinterpret_cast<char*>(gain),         4 * sizeof(float));
        f.read(reinterpret_cast<char*>(&eps),         sizeof(float));

        std::vector<float> x_f(d), dx_f(d), gamma_f(d), U_f(K * d), h_ref(d), n_ref(d), p_ref(4);
        f.read(reinterpret_cast<char*>(x_f.data()),     d * sizeof(float));
        f.read(reinterpret_cast<char*>(dx_f.data()),    d * sizeof(float));
        f.read(reinterpret_cast<char*>(gamma_f.data()), d * sizeof(float));
        f.read(reinterpret_cast<char*>(U_f.data()),     K * d * sizeof(float));
        f.read(reinterpret_cast<char*>(h_ref.data()),   d * sizeof(float));
        f.read(reinterpret_cast<char*>(n_ref.data()),   d * sizeof(float));
        f.read(reinterpret_cast<char*>(p_ref.data()),   4 * sizeof(float));

        auto x_h = to_half_vec(x_f);
        auto dx_h = to_half_vec(dx_f);
        auto g_h = to_half_vec(gamma_f);
        auto U_h = to_half_vec(U_f);

        __half *d_x, *d_dx, *d_g, *d_U, *d_ho, *d_no;
        float *d_tau, *d_gain;
        CUDA_CHECK(cudaMalloc(&d_x, d * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_dx, d * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_g, d * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_U, K * d * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_ho, d * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_no, d * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_tau, 4 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gain, 4 * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_x, x_h.data(), d * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dx, dx_h.data(), d * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_g, g_h.data(), d * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_U, U_h.data(), K * d * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tau, tau, 4 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gain, gain, 4 * sizeof(float), cudaMemcpyHostToDevice));

        TelemetryRingBuffer tel{};
        CUDA_CHECK(launch_fused_subspace_steer_rmsnorm(
            d_x, d_dx, d_g, d_U, d_tau, d_gain, d_ho, d_no,
            params, eps, static_cast<int>(d), 1, tel, 0, 0, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> ho_h(d), no_h(d);
        CUDA_CHECK(cudaMemcpy(ho_h.data(), d_ho, d * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(no_h.data(), d_no, d * sizeof(__half), cudaMemcpyDeviceToHost));

        const float err_n = max_abs_diff(from_half_vec(no_h), n_ref);
        const float err_h = max_abs_diff(from_half_vec(ho_h), h_ref);
        const bool ok = (err_n < 2e-3f) && (err_h < 5e-3f);
        all_ok &= ok;
        std::printf("[%s] Python fixture case %u | err_norm=%.6f err_h=%.6f\n",
                    ok ? "PASS" : "FAIL", c, err_n, err_h);

        cudaFree(d_x); cudaFree(d_dx); cudaFree(d_g); cudaFree(d_U);
        cudaFree(d_ho); cudaFree(d_no); cudaFree(d_tau); cudaFree(d_gain);
    }
    return all_ok;
}

void run_microbenchmark() {
    constexpr int d = Qwen25Coder7BConfig::kHiddenDim;
    constexpr int warmup = 100;
    constexpr int iters  = 1000;

    std::vector<float> zeros_f(d, 0.5f);
    auto h_buf = to_half_vec(zeros_f);
    auto U_h   = to_half_vec(make_orthonormal_basis(4, d, 99));

    __half *d_x, *d_dx, *d_g, *d_U, *d_ho, *d_no;
    float  *d_tau, *d_gain, *d_tel, *d_scratch;
    CUDA_CHECK(cudaMalloc(&d_x, d * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_dx, d * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_g, d * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_U, 4 * d * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_ho, d * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_no, d * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_tau, 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gain, 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tel, 1024 * 28 * 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, 4 * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_x, h_buf.data(), d * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dx, h_buf.data(), d * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g, h_buf.data(), d * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_U, U_h.data(), 4 * d * sizeof(__half), cudaMemcpyHostToDevice));

    float tau[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
    float gain[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    CUDA_CHECK(cudaMemcpy(d_tau, tau, 4 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gain, gain, 4 * sizeof(float), cudaMemcpyHostToDevice));

    SteerParams p0{{0, 0, 0, 0}, {0, 0, 0, 0}, 0};
    SteerParams p4{
        {1.0f, 0.5f, 0.3f, 0.2f},
        {
            static_cast<uint32_t>(SteerAxisMode::CLAMPED_SUPPRESS),
            static_cast<uint32_t>(SteerAxisMode::AMPLIFY),
            static_cast<uint32_t>(SteerAxisMode::AMPLIFY),
            static_cast<uint32_t>(SteerAxisMode::CLAMPED_AMPLIFY),
        },
        4
    };
    TelemetryRingBuffer tel{d_tel, 1024, 28};

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    auto bench = [&](const char* label, auto fn) -> float {
        for (int i = 0; i < warmup; ++i) fn(i);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < iters; ++i) fn(i);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        float us = (ms * 1000.0f) / static_cast<float>(iters);
        std::printf("  %-38s : %7.3f us / call  (28 layers = %7.2f us)\n", label, us, us * 28.0f);
        return us;
    };

    std::printf("\n=== cudaEvent Micro-Benchmark (d=%d, warmup=%d, iters=%d) ===\n", d, warmup, iters);
    float us_k0 = bench("Fused K=0 (unsteered ResAdd+RMSNorm)", [&](int i) {
        launch_fused_subspace_steer_rmsnorm(d_x, d_dx, d_g, nullptr, nullptr, nullptr,
            d_ho, d_no, p0, 1e-6f, d, 1, TelemetryRingBuffer{}, 0, i);
    });
    float us_k4 = bench("Fused K=4 (1-pass Steer+RMSNorm+Tel)", [&](int i) {
        launch_fused_subspace_steer_rmsnorm(d_x, d_dx, d_g, d_U, d_tau, d_gain,
            d_ho, d_no, p4, 1e-6f, d, 1, tel, 14, i);
    });
    float us_unfused = bench("Unfused K=4 (2-pass baseline)", [&](int) {
        launch_unfused_steer_then_rmsnorm_baseline(d_x, d_dx, d_g, d_U, d_tau, d_gain,
            d_ho, d_no, d_scratch, p4, 1e-6f, d, 1);
    });
    std::printf("  Fusion speedup vs Unfused 2-pass       : %.2fx (delta vs K=0: +%.3f us/layer)\n",
                us_unfused / us_k4, us_k4 - us_k0);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_x); cudaFree(d_dx); cudaFree(d_g); cudaFree(d_U);
    cudaFree(d_ho); cudaFree(d_no); cudaFree(d_tau); cudaFree(d_gain);
    cudaFree(d_tel); cudaFree(d_scratch);
}

} // namespace

int main(int argc, char** argv) {
    int dev_count = 0;
    cudaError_t err = cudaGetDeviceCount(&dev_count);
    if (err != cudaSuccess || dev_count == 0) {
        std::fprintf(stderr, "No CUDA GPU detected (%s). Run this binary on Kaggle T4 or Colab L4.\n",
                     cudaGetErrorString(err));
        return 2;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Running on GPU: %s (sm_%d%d, L2=%.1f MB)\n\n",
                prop.name, prop.major, prop.minor, prop.l2CacheSize / (1024.0 * 1024.0));

    bool ok = true;
    const float tau_default[4]  = {0.5f, 0.0f, 0.0f, 100.0f};
    const float gain_default[4] = {1.0f, 1.0f, 0.8f, 1.0f};

    // Test 1: alpha = [0, 0, 0, 0] bit-for-bit parity within FP16 rounding
    SteerParams p_zero{
        {0.0f, 0.0f, 0.0f, 0.0f},
        {
            static_cast<uint32_t>(SteerAxisMode::CLAMPED_SUPPRESS),
            static_cast<uint32_t>(SteerAxisMode::AMPLIFY),
            static_cast<uint32_t>(SteerAxisMode::AMPLIFY),
            static_cast<uint32_t>(SteerAxisMode::CLAMPED_AMPLIFY),
        },
        4
    };
    ok &= run_parity_case("alpha=0 parity (K=4, d=3584)", 3584, 1, p_zero, tau_default, gain_default, false, 3e-3f, 3e-3f);

    // Test 2: Rank-4 mixed suppression (triggered) + amplification + threshold-gated skip
    SteerParams p_mixed{
        {1.0f, 2.5f, 1.25f, 1.5f},
        {
            static_cast<uint32_t>(SteerAxisMode::CLAMPED_SUPPRESS), // triggers when p_0 > -100
            static_cast<uint32_t>(SteerAxisMode::AMPLIFY),          // always +2.5 * gain
            static_cast<uint32_t>(SteerAxisMode::CLAMPED_SUPPRESS), // high tau -> untouched!
            static_cast<uint32_t>(SteerAxisMode::CLAMPED_AMPLIFY),  // triggers when p_3 < +100
        },
        4
    };
    const float tau_mixed[4] = {-100.0f, 0.0f, 100.0f, 100.0f};
    ok &= run_parity_case("Rank-4 mixed suppress+amplify (d=3584)", 3584, 1, p_mixed, tau_mixed, gain_default, false, 3e-3f, 3e-3f);

    // Test 3: In-place aliasing h_out == x (verifies register caching prevents data hazard)
    ok &= run_parity_case("Rank-4 in-place alias h_out==x (d=3584)", 3584, 1, p_mixed, tau_mixed, gain_default, true, 3e-3f, 3e-3f);

    // Test 4: Batched prefill (num_tokens = 4, d = 3584)
    ok &= run_parity_case("Rank-4 batched prefill (tok=4, d=3584)", 3584, 4, p_mixed, tau_mixed, gain_default, false, 3e-3f, 3e-3f);

    // Test 5: Generic path (d = 512)
    ok &= run_parity_case("Rank-4 generic path (d=512)", 512, 2, p_mixed, tau_mixed, gain_default, false, 3e-3f, 3e-3f);

    // Test 6: External Python fixture
    std::string fix_path = (argc > 1) ? argv[1] : "../prep/fixtures/fused_steer_rmsnorm_test.bin";
    ok &= run_python_fixture_test(fix_path);

    run_microbenchmark();

    if (!ok) {
        std::fprintf(stderr, "\nONE OR MORE TESTS FAILED!\n");
        return 1;
    }
    std::printf("\nALL GPU PARITY TESTS PASSED.\n");
    return 0;
}
