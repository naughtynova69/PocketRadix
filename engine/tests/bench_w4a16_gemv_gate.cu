#include "config.h"
#include "kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace q4steer;

namespace {

#define CUDA_CHECK(call)                                                                  \
    do {                                                                                  \
        cudaError_t err__ = (call);                                                       \
        if (err__ != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,         \
                         cudaGetErrorString(err__));                                      \
            std::exit(2);                                                                 \
        }                                                                                 \
    } while (0)

struct ShapeSpec {
    const char* name;
    int         out_features;
    int         in_features;
    int         group_size;
    int         calls_per_token;
    bool        has_bias;
};

// Exact Qwen2.5-Coder-7B decode GEMV call distribution per generated token:
//   28 layers x (q, o [3584x3584]; k, v [512x3584]; gate, up [18944x3584]; down [3584x18944])
//   + 1 x lm_head [152064x3584]
static constexpr ShapeSpec kBenchShapes[] = {
    {"q_o_proj",     3584,   3584,  128, 56, true},
    {"kv_proj",       512,   3584,  128, 56, true},
    {"gate_up_proj", 18944,  3584,  128, 56, false},
    {"down_proj",    3584,  18944,  128, 28, false},
    {"lm_head",     152064,  3584,  128,  1, false},
};

struct AccuracyBatch {
    int  out_features;
    int  in_features;
    int  group_size;
    int  num_vectors;
    bool test_bias;
};

// Total = 50 randomized test vectors across diverse Qwen2.5 shapes and bias modes
static constexpr AccuracyBatch kAccuracyBatches[] = {
    { 512,  3584, 128, 15, true},
    {3584,  3584, 128, 15, true},
    {2048,  3584, 128, 10, false},
    { 512, 18944, 128, 10, false},
};

void cpu_ref_w4a16_gemv(
    const uint32_t* qweight,
    const __half*   scales,
    const __half*   zeros,
    const __half*   bias,
    const __half*   x,
    float*          y_ref,
    int             out_features,
    int             in_features,
    int             group_size
) {
    const int num_words  = in_features / 8;
    const int num_groups = in_features / group_size;

    std::vector<float> x_f32(in_features);
    for (int k = 0; k < in_features; ++k) {
        x_f32[k] = __half2float(x[k]);
    }

    for (int r = 0; r < out_features; ++r) {
        const uint32_t* rq = qweight + static_cast<size_t>(r) * num_words;
        const __half*   rs = scales  + static_cast<size_t>(r) * num_groups;
        const __half*   rz = zeros   + static_cast<size_t>(r) * num_groups;

        double acc = 0.0;
        for (int w = 0; w < num_words; ++w) {
            const uint32_t word = rq[w];
            const int g = (w * 8) / group_size;
            const double sc = static_cast<double>(__half2float(rs[g]));
            const double zp = static_cast<double>(__half2float(rz[g]));
            const int k_base = w * 8;
            for (int i = 0; i < 8; ++i) {
                const double q = static_cast<double>((word >> (4 * i)) & 0xFu);
                acc += (q - zp) * sc * static_cast<double>(x_f32[k_base + i]);
            }
        }
        if (bias != nullptr) {
            acc += static_cast<double>(__half2float(bias[r]));
        }
        y_ref[r] = static_cast<float>(acc);
    }
}

struct AccuracySummary {
    int    total_vectors = 0;
    double max_abs_err   = 0.0;
    double mean_abs_err  = 0.0;
    bool   has_nan_inf   = false;
};

AccuracySummary run_50_vector_accuracy_gate() {
    std::mt19937 rng(202604);
    std::uniform_int_distribution<uint32_t> dist_u32(0u, 0xFFFFFFFFu);
    std::uniform_real_distribution<float>   dist_scale(0.002f, 0.025f);
    std::uniform_real_distribution<float>   dist_zp(4.0f, 11.0f);
    std::uniform_real_distribution<float>   dist_x(-0.5f, 0.5f);
    std::uniform_real_distribution<float>   dist_bias(-0.25f, 0.25f);

    AccuracySummary summary{};
    double err_sum   = 0.0;
    size_t err_count = 0;

    for (const auto& batch : kAccuracyBatches) {
        const int M = batch.out_features;
        const int K = batch.in_features;
        const int G = batch.group_size;
        const int num_words  = K / 8;
        const int num_groups = K / G;

        std::vector<uint32_t> h_qw(static_cast<size_t>(M) * num_words);
        std::vector<__half>   h_sc(static_cast<size_t>(M) * num_groups);
        std::vector<__half>   h_zp(static_cast<size_t>(M) * num_groups);
        std::vector<__half>   h_bias(M);
        std::vector<__half>   h_x(K);
        std::vector<__half>   h_y(M);
        std::vector<float>    h_ref(M);

        for (auto& w : h_qw) w = dist_u32(rng);
        for (auto& s : h_sc) s = __float2half(dist_scale(rng));
        for (auto& z : h_zp) z = __float2half(std::round(dist_zp(rng)));
        for (auto& b : h_bias) b = __float2half(dist_bias(rng));

        uint32_t* d_qw   = nullptr;
        __half*   d_sc   = nullptr;
        __half*   d_zp   = nullptr;
        __half*   d_bias = nullptr;
        __half*   d_x    = nullptr;
        __half*   d_y    = nullptr;

        CUDA_CHECK(cudaMalloc(&d_qw, h_qw.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size() * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_zp, h_zp.size() * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_bias, h_bias.size() * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_y, h_y.size() * sizeof(__half)));

        CUDA_CHECK(cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_zp, h_zp.data(), h_zp.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(__half), cudaMemcpyHostToDevice));

        for (int v = 0; v < batch.num_vectors; ++v) {
            for (int k = 0; k < K; ++k) {
                h_x[k] = __float2half(dist_x(rng));
            }
            CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__half), cudaMemcpyHostToDevice));

            const bool use_bias = batch.test_bias && ((v & 1) == 0);
            CUDA_CHECK(launch_w4a16_gemv(
                d_qw, d_sc, d_zp, use_bias ? d_bias : nullptr, d_x, d_y, M, K, G, nullptr
            ));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(__half), cudaMemcpyDeviceToHost));

            cpu_ref_w4a16_gemv(
                h_qw.data(), h_sc.data(), h_zp.data(), use_bias ? h_bias.data() : nullptr,
                h_x.data(), h_ref.data(), M, K, G
            );

            for (int r = 0; r < M; ++r) {
                const float got = __half2float(h_y[r]);
                if (!std::isfinite(got)) {
                    summary.has_nan_inf = true;
                    summary.max_abs_err = 999.0;
                } else {
                    const double err = std::fabs(static_cast<double>(got) - static_cast<double>(h_ref[r]));
                    if (err > summary.max_abs_err) summary.max_abs_err = err;
                    err_sum += err;
                    ++err_count;
                }
            }
            ++summary.total_vectors;
        }

        CUDA_CHECK(cudaFree(d_qw));
        CUDA_CHECK(cudaFree(d_sc));
        CUDA_CHECK(cudaFree(d_zp));
        CUDA_CHECK(cudaFree(d_bias));
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_y));
    }

    summary.mean_abs_err = (err_count > 0) ? (err_sum / static_cast<double>(err_count)) : 0.0;
    return summary;
}

struct ShapeBenchResult {
    const char* name;
    int         out_features;
    int         in_features;
    int         calls_per_token;
    double      mean_us;
    double      achieved_gbps;
    double      bytes_moved;
};

ShapeBenchResult benchmark_shape(const ShapeSpec& spec, int warmup, int iters) {
    const size_t M = static_cast<size_t>(spec.out_features);
    const size_t K = static_cast<size_t>(spec.in_features);
    const size_t G = static_cast<size_t>(spec.group_size);
    const size_t num_words  = K / 8;
    const size_t num_groups = K / G;

    const size_t qw_bytes   = M * num_words * sizeof(uint32_t);
    const size_t sc_bytes   = M * num_groups * sizeof(__half);
    const size_t zp_bytes   = M * num_groups * sizeof(__half);
    const size_t bias_bytes = spec.has_bias ? (M * sizeof(__half)) : 0;
    const size_t x_bytes    = K * sizeof(__half);
    const size_t y_bytes    = M * sizeof(__half);

    uint32_t* d_qw   = nullptr;
    __half*   d_sc   = nullptr;
    __half*   d_zp   = nullptr;
    __half*   d_bias = nullptr;
    __half*   d_x    = nullptr;
    __half*   d_y    = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qw, qw_bytes));
    CUDA_CHECK(cudaMalloc(&d_sc, sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_zp, zp_bytes));
    if (spec.has_bias) CUDA_CHECK(cudaMalloc(&d_bias, bias_bytes));
    CUDA_CHECK(cudaMalloc(&d_x, x_bytes));
    CUDA_CHECK(cudaMalloc(&d_y, y_bytes));

    CUDA_CHECK(cudaMemset(d_qw, 0x5A, qw_bytes));
    CUDA_CHECK(cudaMemset(d_sc, 0x3C, sc_bytes));
    CUDA_CHECK(cudaMemset(d_zp, 0x48, zp_bytes));
    if (spec.has_bias) CUDA_CHECK(cudaMemset(d_bias, 0, bias_bytes));
    CUDA_CHECK(cudaMemset(d_x, 0x38, x_bytes));

    for (int i = 0; i < warmup; ++i) {
        CUDA_CHECK(launch_w4a16_gemv(
            d_qw, d_sc, d_zp, d_bias, d_x, d_y,
            spec.out_features, spec.in_features, spec.group_size, nullptr
        ));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    CUDA_CHECK(cudaEventRecord(ev_start));
    for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(launch_w4a16_gemv(
            d_qw, d_sc, d_zp, d_bias, d_x, d_y,
            spec.out_features, spec.in_features, spec.group_size, nullptr
        ));
    }
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev_start, ev_stop));

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaFree(d_qw));
    CUDA_CHECK(cudaFree(d_sc));
    CUDA_CHECK(cudaFree(d_zp));
    if (spec.has_bias) CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));

    const double mean_us     = (static_cast<double>(total_ms) * 1000.0) / static_cast<double>(iters);
    const double bytes_moved = static_cast<double>(qw_bytes + sc_bytes + zp_bytes + bias_bytes + x_bytes + y_bytes);
    const double gbps        = (bytes_moved / 1e9) / (mean_us / 1e6);

    return ShapeBenchResult{
        spec.name, spec.out_features, spec.in_features, spec.calls_per_token, mean_us, gbps, bytes_moved
    };
}

} // namespace

int main(int argc, char** argv) {
    int  warmup = 100;
    int  iters  = 1000;
    bool skip_bench_on_fail = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--warmup" && i + 1 < argc) {
            warmup = std::atoi(argv[++i]);
        } else if (arg == "--iters" && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
        } else if (arg == "--skip-bench-on-fail") {
            skip_bench_on_fail = true;
        }
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    const AccuracySummary acc = run_50_vector_accuracy_gate();
    const bool acc_passed = (!acc.has_nan_inf) && (acc.max_abs_err < 1e-2);

    std::vector<ShapeBenchResult> results;
    double weighted_gemv_ms   = 0.0;
    double total_token_bytes  = 0.0;
    double achieved_gbps      = 0.0;

    if (acc_passed || !skip_bench_on_fail) {
        for (const auto& spec : kBenchShapes) {
            ShapeBenchResult r = benchmark_shape(spec, warmup, iters);
            weighted_gemv_ms  += (r.mean_us * static_cast<double>(r.calls_per_token)) / 1000.0;
            total_token_bytes += r.bytes_moved * static_cast<double>(r.calls_per_token);
            results.push_back(r);
        }
        achieved_gbps = (weighted_gemv_ms > 0.0)
                            ? ((total_token_bytes / 1e9) / (weighted_gemv_ms / 1e3))
                            : 0.0;
    }

    // Machine-parseable single-line JSON for optimizer/evolve_kernels.py
    std::printf(
        "GATE_JSON:{\"gpu\":\"%s\",\"sm\":\"sm_%d%d\",\"vectors\":%d,\"max_abs_err\":%.6f,"
        "\"mean_abs_err\":%.6f,\"has_nan_inf\":%s,\"accuracy_passed\":%s,"
        "\"warmup\":%d,\"iters\":%d,\"weighted_gemv_ms\":%.4f,\"achieved_gbps\":%.2f,\"shapes\":{",
        prop.name, prop.major, prop.minor, acc.total_vectors, acc.max_abs_err, acc.mean_abs_err,
        acc.has_nan_inf ? "true" : "false",
        acc_passed ? "true" : "false",
        warmup, iters, weighted_gemv_ms, achieved_gbps
    );
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        std::printf(
            "%s\"%s\":{\"us\":%.3f,\"gbps\":%.2f}",
            (i > 0 ? "," : ""), r.name, r.mean_us, r.achieved_gbps
        );
    }
    std::printf("}}\n");

    return acc_passed ? 0 : 1;
}
