#include "config.h"
#include "model.h"
#include "q4steer_format.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace q4steer;

namespace {

// Pure C++17 IEEE-754 binary16 helpers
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
    uint32_t rounded = frac + 0x00001000u;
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
            return sign ? -v : v;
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

// ---- CPU FP32 Reference Implementations of All 6 Kernels ----

void cpu_w4a16_gemv(
    const Q4LinearView& w,
    const std::vector<float>& x,
    std::vector<float>& y
) {
    const uint32_t M  = w.out_features;
    const uint32_t K  = w.in_features;
    const uint32_t gs = w.group_size;
    const uint32_t words_per_row  = K / 8;
    const uint32_t groups_per_row = K / gs;

    y.assign(M, 0.0f);
    for (uint32_t r = 0; r < M; ++r) {
        const uint32_t* qw_row = w.qweight + static_cast<size_t>(r) * words_per_row;
        const uint16_t* sc_row = w.scales  + static_cast<size_t>(r) * groups_per_row;
        const uint16_t* zp_row = w.zeros   + static_cast<size_t>(r) * groups_per_row;

        float acc = 0.0f;
        for (uint32_t g = 0; g < groups_per_row; ++g) {
            const float scale = fp16_to_float(sc_row[g]);
            const float zp    = fp16_to_float(zp_row[g]);
            const uint32_t k0 = g * gs;
            for (uint32_t k = 0; k < gs; k += 8) {
                const uint32_t word = qw_row[(k0 + k) / 8];
                for (uint32_t b = 0; b < 8; ++b) {
                    const uint32_t q = (word >> (4u * b)) & 0xFu;
                    const float wf = (static_cast<float>(q) - zp) * scale;
                    acc += wf * x[k0 + k + b];
                }
            }
        }
        if (w.bias != nullptr) {
            acc += fp16_to_float(w.bias[r]);
        }
        y[r] = round_fp16(acc);
    }
}

void cpu_fp16_gemv(
    const uint16_t* W,
    uint32_t M,
    uint32_t K,
    const std::vector<float>& x,
    std::vector<float>& y
) {
    y.assign(M, 0.0f);
    for (uint32_t r = 0; r < M; ++r) {
        const uint16_t* row = W + static_cast<size_t>(r) * K;
        float acc = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
            acc += fp16_to_float(row[k]) * x[k];
        }
        y[r] = round_fp16(acc);
    }
}

void cpu_rope_neox_inplace(
    std::vector<float>& vec,
    int num_heads,
    int head_dim,
    int pos,
    float rope_theta
) {
    const int half = head_dim / 2;
    for (int h = 0; h < num_heads; ++h) {
        float* base = vec.data() + static_cast<size_t>(h) * head_dim;
        for (int i = 0; i < half; ++i) {
            const double exponent = -2.0 * static_cast<double>(i) / static_cast<double>(head_dim);
            const double inv_freq = std::pow(static_cast<double>(rope_theta), exponent);
            const double angle    = static_cast<double>(pos) * inv_freq;
            const float c = static_cast<float>(std::cos(angle));
            const float s = static_cast<float>(std::sin(angle));
            const float x0 = base[i];
            const float x1 = base[i + half];
            base[i]        = round_fp16(x0 * c - x1 * s);
            base[i + half] = round_fp16(x0 * s + x1 * c);
        }
    }
}

void cpu_gqa_attention(
    const std::vector<float>& q,       // [num_q_heads * head_dim]
    const std::vector<float>& k_cache, // [seq_len * num_kv_heads * head_dim]
    const std::vector<float>& v_cache, // [seq_len * num_kv_heads * head_dim]
    std::vector<float>& out,           // [num_q_heads * head_dim]
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim
) {
    out.assign(static_cast<size_t>(num_q_heads) * head_dim, 0.0f);
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<float> scores(static_cast<size_t>(seq_len));
    for (int qh = 0; qh < num_q_heads; ++qh) {
        const int kvh = qh / gqa_ratio;
        const float* q_ptr = q.data() + static_cast<size_t>(qh) * head_dim;

        float max_s = -std::numeric_limits<float>::infinity();
        for (int t = 0; t < seq_len; ++t) {
            const float* k_ptr = k_cache.data() + (static_cast<size_t>(t) * num_kv_heads + kvh) * head_dim;
            float dot = 0.0f;
            for (int i = 0; i < head_dim; ++i) dot += q_ptr[i] * k_ptr[i];
            scores[t] = dot * inv_sqrt_hd;
            max_s = std::max(max_s, scores[t]);
        }

        float sum_e = 0.0f;
        for (int t = 0; t < seq_len; ++t) {
            scores[t] = std::exp(scores[t] - max_s);
            sum_e += scores[t];
        }
        const float inv_sum = 1.0f / sum_e;

        float* o_ptr = out.data() + static_cast<size_t>(qh) * head_dim;
        for (int i = 0; i < head_dim; ++i) {
            float acc = 0.0f;
            for (int t = 0; t < seq_len; ++t) {
                const float* v_ptr = v_cache.data() + (static_cast<size_t>(t) * num_kv_heads + kvh) * head_dim;
                acc += (scores[t] * inv_sum) * v_ptr[i];
            }
            o_ptr[i] = round_fp16(acc);
        }
    }
}

void cpu_swiglu(
    const std::vector<float>& gate,
    const std::vector<float>& up,
    std::vector<float>& out
) {
    out.resize(gate.size());
    for (size_t i = 0; i < gate.size(); ++i) {
        const float g = gate[i];
        const float silu = g / (1.0f + std::exp(-g));
        out[i] = round_fp16(silu * up[i]);
    }
}

int cpu_argmax(const std::vector<float>& logits) {
    int best_idx = 0;
    float best_val = logits[0];
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_idx = static_cast<int>(i);
        }
    }
    return best_idx;
}

float compute_steer_coeff(float p, float tau, float alpha, float gain, uint32_t mode) {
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

void cpu_fused_steer_rmsnorm(
    std::vector<float>&       x,       // [d] updated in-place to h'
    const std::vector<float>* dx,      // [d] or nullptr
    const uint16_t*           gamma,   // [d] FP16
    const uint16_t*           U_layer, // [rank_k, d] FP16 or nullptr
    const float*              tau,     // [4] or nullptr
    const float*              gain,    // [4] or nullptr
    const float               alpha[4],
    const uint32_t            mode[4],
    int                       rank_k,
    float                     eps,
    std::vector<float>&       norm_out
) {
    const int d = static_cast<int>(x.size());
    std::vector<float> h(d);
    float norm_sq_h = 0.0f;
    float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int i = 0; i < d; ++i) {
        const float hv = x[i] + (dx ? (*dx)[i] : 0.0f);
        h[i] = hv;
        norm_sq_h += hv * hv;
        for (int j = 0; j < rank_k; ++j) {
            p[j] += hv * fp16_to_float(U_layer[static_cast<size_t>(j) * d + i]);
        }
    }

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float delta_norm_sq = 0.0f;
    for (int j = 0; j < rank_k; ++j) {
        const float tj = tau ? tau[j] : 0.0f;
        const float gj = gain ? gain[j] : 1.0f;
        c[j] = compute_steer_coeff(p[j], tj, alpha[j], gj, mode[j]);
        delta_norm_sq += 2.0f * c[j] * p[j] + c[j] * c[j];
    }

    const float norm_sq_hp = std::max(0.0f, norm_sq_h + delta_norm_sq);
    const float inv_rms = 1.0f / std::sqrt(norm_sq_hp / static_cast<float>(d) + eps);

    norm_out.resize(d);
    for (int i = 0; i < d; ++i) {
        float hp = h[i];
        for (int j = 0; j < rank_k; ++j) {
            hp += c[j] * fp16_to_float(U_layer[static_cast<size_t>(j) * d + i]);
        }
        x[i] = round_fp16(hp);
        norm_out[i] = round_fp16(hp * inv_rms * fp16_to_float(gamma[i]));
    }
}

// ---- Unit Tests for the 5 New Kernels ----

bool test_cpu_kernel_references() {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);

    // 1. W4A16 nibble packing + GEMV
    {
        const uint32_t M = 16, K = 256, gs = 128;
        std::vector<uint32_t> qweight(M * (K / 8), 0);
        std::vector<uint16_t> scales(M * (K / gs));
        std::vector<uint16_t> zeros(M * (K / gs));
        std::vector<uint16_t> bias(M);
        std::vector<float> x(K);
        for (auto& v : x) v = round_fp16(udist(rng));
        for (auto& b : bias) b = float_to_fp16(udist(rng) * 0.25f);
        for (auto& s : scales) s = float_to_fp16(0.05f + 0.05f * std::fabs(udist(rng)));
        for (auto& z : zeros) z = float_to_fp16(7.5f);

        std::vector<float> dense_w(M * K);
        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t q = (r * 7u + k * 3u) & 0xFu;
                qweight[r * (K / 8) + (k / 8)] |= (q << (4u * (k % 8)));
                const uint32_t g = k / gs;
                dense_w[r * K + k] = (static_cast<float>(q) - fp16_to_float(zeros[r * (K / gs) + g])) *
                                     fp16_to_float(scales[r * (K / gs) + g]);
            }
        }

        Q4LinearView view{qweight.data(), scales.data(), zeros.data(), bias.data(), M, K, gs};
        std::vector<float> y_q4;
        cpu_w4a16_gemv(view, x, y_q4);

        float max_err = 0.0f;
        for (uint32_t r = 0; r < M; ++r) {
            float ref = fp16_to_float(bias[r]);
            for (uint32_t k = 0; k < K; ++k) ref += dense_w[r * K + k] * x[k];
            max_err = std::max(max_err, std::fabs(y_q4[r] - ref));
        }
        const bool ok = (max_err < 1e-2f);
        std::printf("[%s] CPU ref W4A16 GEMV (M=%u, K=%u, gs=%u) | max_err=%.6f\n",
                    ok ? "PASS" : "FAIL", M, K, gs, max_err);
        if (!ok) return false;
    }

    // 2. NeoX half-split RoPE (norm preservation & pos=0 identity)
    {
        const int nqh = 4, hd = 128;
        std::vector<float> q0(nqh * hd);
        for (auto& v : q0) v = round_fp16(udist(rng));
        std::vector<float> q_pos0 = q0;
        cpu_rope_neox_inplace(q_pos0, nqh, hd, 0, Qwen25Coder7BConfig::kRopeTheta);
        float err_pos0 = 0.0f;
        for (size_t i = 0; i < q0.size(); ++i) err_pos0 = std::max(err_pos0, std::fabs(q_pos0[i] - q0[i]));

        std::vector<float> q_pos17 = q0;
        cpu_rope_neox_inplace(q_pos17, nqh, hd, 17, Qwen25Coder7BConfig::kRopeTheta);
        float norm0 = 0.0f, norm17 = 0.0f;
        for (size_t i = 0; i < q0.size(); ++i) {
            norm0 += q0[i] * q0[i];
            norm17 += q_pos17[i] * q_pos17[i];
        }
        const float norm_diff = std::fabs(std::sqrt(norm0) - std::sqrt(norm17));
        const bool ok = (err_pos0 < 1e-5f) && (norm_diff < 1e-2f);
        std::printf("[%s] CPU ref NeoX RoPE | pos0_err=%.6f | norm_diff=%.6f\n",
                    ok ? "PASS" : "FAIL", err_pos0, norm_diff);
        if (!ok) return false;
    }

    // 3. GQA Attention (uniform V -> exact V recovery)
    {
        const int seq_len = 8, nqh = 14, nkvh = 2, hd = 64;
        std::vector<float> q(nqh * hd, 0.1f);
        std::vector<float> k_cache(seq_len * nkvh * hd, 0.2f);
        std::vector<float> v_cache(seq_len * nkvh * hd);
        for (int t = 0; t < seq_len; ++t) {
            for (int h = 0; h < nkvh; ++h) {
                for (int i = 0; i < hd; ++i) {
                    v_cache[(t * nkvh + h) * hd + i] = static_cast<float>(h + 1) * 0.5f;
                }
            }
        }
        std::vector<float> out;
        cpu_gqa_attention(q, k_cache, v_cache, out, seq_len, nqh, nkvh, hd);
        float max_err = 0.0f;
        for (int qh = 0; qh < nqh; ++qh) {
            const float expected = static_cast<float>((qh / (nqh / nkvh)) + 1) * 0.5f;
            for (int i = 0; i < hd; ++i) {
                max_err = std::max(max_err, std::fabs(out[qh * hd + i] - expected));
            }
        }
        const bool ok = (max_err < 1e-3f);
        std::printf("[%s] CPU ref GQA Attention (7:1) | max_err=%.6f\n", ok ? "PASS" : "FAIL", max_err);
        if (!ok) return false;
    }

    // 4. SwiGLU
    {
        std::vector<float> gate = {0.0f, 1.0f, -1.0f, 2.0f};
        std::vector<float> up   = {2.0f, 3.0f,  4.0f, 0.5f};
        std::vector<float> out;
        cpu_swiglu(gate, up, out);
        float max_err = 0.0f;
        for (size_t i = 0; i < gate.size(); ++i) {
            const float ref = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
            max_err = std::max(max_err, std::fabs(out[i] - ref));
        }
        const bool ok = (max_err < 1e-2f);
        std::printf("[%s] CPU ref SwiGLU | max_err=%.6f\n", ok ? "PASS" : "FAIL", max_err);
        if (!ok) return false;
    }

    // 5. Argmax
    {
        std::vector<float> logits = {-10.5f, -3.2f, -0.1f, -4.4f, -0.05f, -9.9f};
        const int idx = cpu_argmax(logits);
        const bool ok = (idx == 4);
        std::printf("[%s] CPU ref Argmax | got=%d expected=4\n", ok ? "PASS" : "FAIL", idx);
        if (!ok) return false;
    }

    return true;
}

// ---- Optional End-to-End Mini .q4steer CPU Forward Pass Parity Test ----

void run_cpu_forward_sequence(
    const Q4SteerHostFile&  hf,
    const std::vector<int>& prompt_tokens,
    const float             alpha[4],
    const uint32_t          mode[4],
    int                     rank_k,
    std::vector<float>&     out_logits,
    int&                    out_next_token
) {
    const auto& cfg = hf.header().model_cfg;
    const int L     = static_cast<int>(cfg.num_layers);
    const int d     = static_cast<int>(cfg.hidden_dim);
    const int nqh   = static_cast<int>(cfg.num_q_heads);
    const int nkvh  = static_cast<int>(cfg.num_kv_heads);
    const int hd    = static_cast<int>(cfg.head_dim);
    const int kv_dim = nkvh * hd;
    const int max_t = static_cast<int>(prompt_tokens.size());

    std::vector<std::vector<float>> k_caches(L, std::vector<float>(static_cast<size_t>(max_t) * kv_dim, 0.0f));
    std::vector<std::vector<float>> v_caches(L, std::vector<float>(static_cast<size_t>(max_t) * kv_dim, 0.0f));

    const float    zero_alpha[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t zero_mode[4]  = {0u, 0u, 0u, 0u};

    const uint16_t* embed = hf.embed_tokens();
    const uint16_t* U_all = hf.steer_vectors();
    const float*    tau_all  = hf.tau_table();
    const float*    gain_all = hf.layer_gain_table();
    const int file_k = static_cast<int>(hf.header().subspace_meta.rank_k);
    const int eff_k  = std::min(rank_k, file_k);

    std::vector<float> x(d), norm_out(d), q, k, v, attn_out, dx, gate, up, swiglu;

    for (int pos = 0; pos < max_t; ++pos) {
        const int tok = prompt_tokens[pos];
        const uint16_t* row = embed + static_cast<size_t>(tok) * d;
        for (int i = 0; i < d; ++i) x[i] = fp16_to_float(row[i]);

        // Layer 0 input_ln
        cpu_fused_steer_rmsnorm(x, nullptr, hf.layer_view(0).input_ln, nullptr, nullptr, nullptr,
                                zero_alpha, zero_mode, 0, cfg.rms_norm_eps, norm_out);

        for (int l = 0; l < L; ++l) {
            const Q4LayerWeights lw = hf.layer_view(static_cast<uint32_t>(l));
            cpu_w4a16_gemv(lw.q_proj, norm_out, q);
            cpu_w4a16_gemv(lw.k_proj, norm_out, k);
            cpu_w4a16_gemv(lw.v_proj, norm_out, v);

            cpu_rope_neox_inplace(q, nqh, hd, pos, cfg.rope_theta);
            cpu_rope_neox_inplace(k, nkvh, hd, pos, cfg.rope_theta);

            std::memcpy(k_caches[l].data() + static_cast<size_t>(pos) * kv_dim, k.data(), kv_dim * sizeof(float));
            std::memcpy(v_caches[l].data() + static_cast<size_t>(pos) * kv_dim, v.data(), kv_dim * sizeof(float));

            cpu_gqa_attention(q, k_caches[l], v_caches[l], attn_out, pos + 1, nqh, nkvh, hd);
            cpu_w4a16_gemv(lw.o_proj, attn_out, dx);

            cpu_fused_steer_rmsnorm(x, &dx, lw.post_attn_ln, nullptr, nullptr, nullptr,
                                    zero_alpha, zero_mode, 0, cfg.rms_norm_eps, norm_out);

            cpu_w4a16_gemv(lw.gate_proj, norm_out, gate);
            cpu_w4a16_gemv(lw.up_proj,   norm_out, up);
            cpu_swiglu(gate, up, swiglu);
            cpu_w4a16_gemv(lw.down_proj, swiglu, dx);

            const uint16_t* next_gamma = (l + 1 < L)
                ? hf.layer_view(static_cast<uint32_t>(l + 1)).input_ln
                : hf.final_norm();
            const uint16_t* U_l = (file_k > 0 && U_all)
                ? (U_all + static_cast<size_t>(l) * file_k * d)
                : nullptr;
            const float* tau_l  = tau_all  + static_cast<size_t>(l) * 4;
            const float* gain_l = gain_all + static_cast<size_t>(l) * 4;

            cpu_fused_steer_rmsnorm(x, &dx, next_gamma, U_l, tau_l, gain_l,
                                    alpha, mode, eff_k, cfg.rms_norm_eps, norm_out);
        }

        if (pos + 1 == max_t) {
            if (cfg.lm_head_quantized) {
                cpu_w4a16_gemv(hf.lm_head_q4(), norm_out, out_logits);
            } else {
                cpu_fp16_gemv(hf.lm_head_fp16(), cfg.vocab_size, cfg.hidden_dim, norm_out, out_logits);
            }
            out_next_token = cpu_argmax(out_logits);
        }
    }
}

bool test_mini_q4steer_parity(const std::string& model_path, const std::string& ref_path) {
    Q4SteerHostFile hf;
    std::string err;
    if (!hf.load(model_path, &err)) {
        std::fprintf(stderr, "[FAIL] Q4SteerHostFile::load failed: %s\n", err.c_str());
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
    if (magic != 0x52454633u) {
        std::fprintf(stderr, "[FAIL] Bad mini_ref.bin magic: 0x%08x (expected 0x52454633)\n", magic);
        return false;
    }

    std::vector<int32_t> prompt_tokens(num_prompt);
    int32_t exp_unsteered = -1, exp_steered = -1;
    std::vector<float> ref_logits_unsteered(vocab), ref_logits_steered(vocab);

    rf.read(reinterpret_cast<char*>(prompt_tokens.data()), num_prompt * sizeof(int32_t));
    rf.read(reinterpret_cast<char*>(&exp_unsteered), sizeof(int32_t));
    rf.read(reinterpret_cast<char*>(&exp_steered),   sizeof(int32_t));
    rf.read(reinterpret_cast<char*>(ref_logits_unsteered.data()), vocab * sizeof(float));
    rf.read(reinterpret_cast<char*>(ref_logits_steered.data()),   vocab * sizeof(float));

    // Unsteered pass
    const float    alpha_off[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t mode_off[4]  = {0u, 0u, 0u, 0u};
    std::vector<float> got_unsteered;
    int tok_unsteered = -1;
    run_cpu_forward_sequence(hf, prompt_tokens, alpha_off, mode_off, 0, got_unsteered, tok_unsteered);

    float max_err_u = 0.0f;
    for (uint32_t i = 0; i < vocab; ++i) {
        max_err_u = std::max(max_err_u, std::fabs(got_unsteered[i] - ref_logits_unsteered[i]));
    }
    const bool ok_u = (max_err_u < 1e-2f) && (tok_unsteered == exp_unsteered);
    std::printf("[%s] Mini .q4steer CPU Unsteered | max_err=%.6f | tok=%d (exp=%d)\n",
                ok_u ? "PASS" : "FAIL", max_err_u, tok_unsteered, exp_unsteered);

    // Steered pass (uses header default_modes with alpha=[1.0, 0.5, 0.25, 0.0])
    const float alpha_on[4] = {1.0f, 0.5f, 0.25f, 0.0f};
    uint32_t mode_on[4];
    for (int j = 0; j < 4; ++j) mode_on[j] = hf.header().subspace_meta.default_modes[j];
    std::vector<float> got_steered;
    int tok_steered = -1;
    run_cpu_forward_sequence(hf, prompt_tokens, alpha_on, mode_on,
                             static_cast<int>(hf.header().subspace_meta.rank_k),
                             got_steered, tok_steered);

    float max_err_s = 0.0f;
    for (uint32_t i = 0; i < vocab; ++i) {
        max_err_s = std::max(max_err_s, std::fabs(got_steered[i] - ref_logits_steered[i]));
    }
    const bool ok_s = (max_err_s < 1e-2f) && (tok_steered == exp_steered);
    std::printf("[%s] Mini .q4steer CPU Steered   | max_err=%.6f | tok=%d (exp=%d)\n",
                ok_s ? "PASS" : "FAIL", max_err_s, tok_steered, exp_steered);

    return ok_u && ok_s;
}

} // namespace

int main(int argc, char** argv) {
    bool all_ok = true;
    all_ok &= test_cpu_kernel_references();

    if (argc >= 3) {
        all_ok &= test_mini_q4steer_parity(argv[1], argv[2]);
    } else {
        std::printf("[INFO] No <mini.q4steer> <mini_ref.bin> args passed; skipping mini end-to-end parity.\n");
    }

    if (!all_ok) {
        std::fprintf(stderr, "\n=== MILESTONE 3 CPU TESTS FAILED ===\n");
        return 1;
    }
    std::printf("\n=== ALL MILESTONE 3 CPU TESTS PASSED ===\n");
    return 0;
}
