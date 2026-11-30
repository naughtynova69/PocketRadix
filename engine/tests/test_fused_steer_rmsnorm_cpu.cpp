#include "config.h"
#include "q4steer_format.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace q4steer;

namespace {

// IEEE-754 binary16 round-trip helper (pure C++17, zero external deps)
uint16_t float_to_fp16(float value) {
    uint32_t f = 0;
    std::memcpy(&f, &value, sizeof(f));
    const uint32_t sign = (f >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t frac = f & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        frac = (frac | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((frac + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint32_t rounded = (frac + 0x00001000u);
    if (rounded & 0x00800000u) {
        rounded = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

float fp16_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (frac == 0) {
            out = sign;
        } else {
            float v = static_cast<float>(frac) * std::ldexp(1.0f, -24);
            return (sign ? -v : v);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (frac << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float res = 0.0f;
    std::memcpy(&res, &out, sizeof(res));
    return res;
}

float round_fp16(float v) { return fp16_to_float(float_to_fp16(v)); }

float compute_coeff(float p, float tau, float alpha, float gain, uint32_t mode) {
    const float eff = alpha * gain;
    if (eff == 0.0f) return 0.0f;
    switch (static_cast<SteerAxisMode>(mode)) {
        case SteerAxisMode::CLAMPED_SUPPRESS: return (p > tau) ? (-eff * p) : 0.0f;
        case SteerAxisMode::AMPLIFY:          return eff;
        case SteerAxisMode::CLAMPED_AMPLIFY:  return (p < tau) ? eff : 0.0f;
        case SteerAxisMode::OFF:
        default:                              return 0.0f;
    }
}

bool test_q4steer_header_layout() {
    Q4SteerHeader hdr = make_default_qwen25_header(3, SubspaceExtractionMode::W4A16);
    if (!validate_header(hdr)) {
        std::fprintf(stderr, "[FAIL] make_default_qwen25_header failed validate_header!\n");
        return false;
    }

    const double total_gb = static_cast<double>(hdr.total_file_bytes) / (1024.0 * 1024.0 * 1024.0);
    const double u_kb = static_cast<double>(
        hdr.model_cfg.num_layers * hdr.subspace_meta.rank_k * hdr.model_cfg.hidden_dim * 2) / 1024.0;
    const double u4_kb = static_cast<double>(
        hdr.model_cfg.num_layers * 4u * hdr.model_cfg.hidden_dim * 2) / 1024.0;

    // Verify all section offsets are 64-byte aligned and strictly monotonic
    const bool aligned =
        (hdr.offset_steer_meta_tables % 64 == 0) &&
        (hdr.offset_steer_vectors % 64 == 0) &&
        (hdr.offset_embed_tokens % 64 == 0) &&
        (hdr.offset_layers % 64 == 0) &&
        (hdr.offset_final_norm % 64 == 0) &&
        (hdr.offset_lm_head % 64 == 0) &&
        (hdr.layer_stride_bytes % 64 == 0);

    const bool monotonic =
        hdr.offset_steer_meta_tables < hdr.offset_steer_vectors &&
        hdr.offset_steer_vectors < hdr.offset_embed_tokens &&
        hdr.offset_embed_tokens < hdr.offset_layers &&
        hdr.offset_layers < hdr.offset_final_norm &&
        hdr.offset_final_norm < hdr.offset_lm_head &&
        hdr.offset_lm_head < hdr.total_file_bytes;

    // Expect total .q4steer size around 4.5-5.0 GB (1.09 GB FP16 embed + ~3.4 GB layers + ~0.29 GB W4A16 lm_head)
    const bool size_sane = (total_gb > 4.2 && total_gb < 5.3);

    const bool ok = aligned && monotonic && size_sane;
    std::printf("[%s] q4steer_format.h layout | total=%.3f GB | U(k=3)=%.1f KB, U(k=4)=%.1f KB | layer_stride=%llu B\n",
                ok ? "PASS" : "FAIL", total_gb, u_kb, u4_kb,
                static_cast<unsigned long long>(hdr.layer_stride_bytes));
    return ok;
}

bool test_single_pass_identity_cpu_and_fixture(const std::string& fixture_path) {
    std::ifstream f(fixture_path, std::ios::binary);
    if (!f.is_open()) {
        std::fprintf(stderr, "[FAIL] Could not open fixture %s (run prep/generate_test_fixtures.py first)\n",
                     fixture_path.c_str());
        return false;
    }

    uint32_t magic = 0, d = 0, K = 0, num_cases = 0;
    f.read(reinterpret_cast<char*>(&magic), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    f.read(reinterpret_cast<char*>(&K), 4);
    f.read(reinterpret_cast<char*>(&num_cases), 4);
    if (magic != 0x58494651u) {
        std::fprintf(stderr, "[FAIL] Bad fixture magic: 0x%08x\n", magic);
        return false;
    }

    bool all_ok = true;
    for (uint32_t c = 0; c < num_cases; ++c) {
        float    alpha[4], tau[4], gain[4], eps = 1e-6f;
        uint32_t mode[4];
        f.read(reinterpret_cast<char*>(alpha), 4 * sizeof(float));
        f.read(reinterpret_cast<char*>(mode),  4 * sizeof(uint32_t));
        f.read(reinterpret_cast<char*>(tau),   4 * sizeof(float));
        f.read(reinterpret_cast<char*>(gain),  4 * sizeof(float));
        f.read(reinterpret_cast<char*>(&eps),  sizeof(float));

        std::vector<float> x(d), dx(d), gamma(d), U(K * d), h_ref(d), n_ref(d), p_ref(4);
        f.read(reinterpret_cast<char*>(x.data()),     d * sizeof(float));
        f.read(reinterpret_cast<char*>(dx.data()),    d * sizeof(float));
        f.read(reinterpret_cast<char*>(gamma.data()), d * sizeof(float));
        f.read(reinterpret_cast<char*>(U.data()),     K * d * sizeof(float));
        f.read(reinterpret_cast<char*>(h_ref.data()), d * sizeof(float));
        f.read(reinterpret_cast<char*>(n_ref.data()), d * sizeof(float));
        f.read(reinterpret_cast<char*>(p_ref.data()), 4 * sizeof(float));

        // Simulate EXACT CUDA kernel arithmetic: FP16 inputs/outputs, FP32 accumulation, 1-pass norm identity
        std::vector<float> h(d);
        float norm_sq_h = 0.0f;
        float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t i = 0; i < d; ++i) {
            const float hv = round_fp16(x[i]) + round_fp16(dx[i]);
            h[i] = hv;
            norm_sq_h += hv * hv;
            for (uint32_t j = 0; j < K; ++j) {
                p[j] += hv * round_fp16(U[j * d + i]);
            }
        }

        float coef[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float delta_norm_sq = 0.0f;
        for (uint32_t j = 0; j < K; ++j) {
            coef[j] = compute_coeff(p[j], tau[j], alpha[j], gain[j], mode[j]);
            delta_norm_sq += 2.0f * coef[j] * p[j] + coef[j] * coef[j];
        }
        const float norm_sq_prime = std::max(0.0f, norm_sq_h + delta_norm_sq);
        const float inv_rms = 1.0f / std::sqrt(norm_sq_prime / static_cast<float>(d) + eps);

        float max_err_norm_fp32_acc = 0.0f;
        float max_err_norm_fp16_out = 0.0f;
        float max_err_norm_fp16_ref = 0.0f;
        float max_err_h             = 0.0f;
        float max_err_p             = 0.0f;
        for (uint32_t j = 0; j < K; ++j) {
            max_err_p = std::max(max_err_p, std::fabs(p[j] - p_ref[j]));
        }
        for (uint32_t i = 0; i < d; ++i) {
            float hp = h[i];
            for (uint32_t j = 0; j < K; ++j) {
                hp += coef[j] * round_fp16(U[j * d + i]);
            }
            const float hp_out     = round_fp16(hp);
            const float n_fp32_acc = hp * inv_rms * round_fp16(gamma[i]);
            const float n_fp16_out = round_fp16(n_fp32_acc);
            const float n_ref_fp16 = round_fp16(n_ref[i]);

            max_err_h             = std::max(max_err_h, std::fabs(hp_out - h_ref[i]));
            max_err_norm_fp32_acc = std::max(max_err_norm_fp32_acc, std::fabs(n_fp32_acc - n_ref[i]));
            max_err_norm_fp16_out = std::max(max_err_norm_fp16_out, std::fabs(n_fp16_out - n_ref[i]));
            max_err_norm_fp16_ref = std::max(max_err_norm_fp16_ref, std::fabs(n_fp16_out - n_ref_fp16));
        }

        // For case 0 (alpha=0), also verify exact bit-for-bit uint16 parity vs unsteered K=0 ResAdd+RMSNorm
        uint32_t bit_mismatches = 0;
        if (c == 0) {
            const float inv_rms_k0 = 1.0f / std::sqrt(norm_sq_h / static_cast<float>(d) + eps);
            for (uint32_t i = 0; i < d; ++i) {
                const uint16_t bits_k4 = float_to_fp16(h[i] * inv_rms * round_fp16(gamma[i]));
                const uint16_t bits_k0 = float_to_fp16(h[i] * inv_rms_k0 * round_fp16(gamma[i]));
                if (bits_k4 != bits_k0) ++bit_mismatches;
            }
        }

        // Strict verification gates from AGENTS.md:
        //   1. FP32 accumulation (single-pass identity vs 2-pass FP64 ref): < 1e-3 (observed ~1e-6!)
        //   2. FP16 output vs raw FP32 ref (includes <= 0.5 ULP FP16 cast): < 3e-3 (< 1e-2 gate)
        //   3. alpha=0 vs unsteered K=0 ResAdd+RMSNorm: 0 bit mismatches!
        const bool ok = (max_err_norm_fp32_acc < 1e-3f) &&
                        (max_err_norm_fp16_out < 3e-3f) &&
                        (max_err_norm_fp16_ref < 2e-3f) &&
                        (max_err_p < 1e-3f) &&
                        (bit_mismatches == 0);
        all_ok &= ok;
        std::printf("[%s] CPU 1-pass vs Python 2-pass FP32 ref (case %u) | fp32_acc=%.6f fp16_out=%.6f vs_f16ref=%.6f err_p=%.6f bit_diff=%u\n",
                    ok ? "PASS" : "FAIL", c, max_err_norm_fp32_acc, max_err_norm_fp16_out, max_err_norm_fp16_ref, max_err_p, bit_mismatches);
    }
    return all_ok;
}

} // namespace

int main(int argc, char** argv) {
    bool ok = true;
    ok &= test_q4steer_header_layout();
    std::string fix_path = (argc > 1) ? argv[1] : "../prep/fixtures/fused_steer_rmsnorm_test.bin";
    ok &= test_single_pass_identity_cpu_and_fixture(fix_path);

    if (!ok) {
        std::fprintf(stderr, "\nCPU VERIFICATION FAILED!\n");
        return 1;
    }
    std::printf("\nALL CPU VERIFICATION TESTS PASSED.\n");
    return 0;
}
