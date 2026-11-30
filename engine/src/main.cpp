#include "model.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace q4steer;

namespace {

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --model <path.q4steer> --prompt-tokens <id0,id1,...> [options]\n"
        "Options:\n"
        "  --max-new-tokens <N>      Number of tokens to generate (default: 32)\n"
        "  --alpha <a0,a1,a2,a3>     Per-axis steering alpha (default: 0,0,0,0)\n"
        "  --mode  <m0,m1,m2,m3>     Per-axis mode: 0/off, 1/suppress, 2/amplify, 3/clamped_amplify\n"
        "  --max-seq-len <N>         KV cache max sequence length (default: 8192)\n"
        "  --dump-logits <path>      Write FP32 logits [vocab_size] of last prompt token to file\n"
        "  --dump-telemetry <path>   Write FP32 telemetry [total_tokens, L, 4] to file\n"
        "  --bench                   Print prefill & decode throughput (tok/s)\n",
        prog);
}

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

uint32_t parse_mode_token(const std::string& tok) {
    if (tok == "0" || tok == "off" || tok == "OFF") return static_cast<uint32_t>(SteerAxisMode::OFF);
    if (tok == "1" || tok == "suppress" || tok == "clamped_suppress" || tok == "CLAMPED_SUPPRESS")
        return static_cast<uint32_t>(SteerAxisMode::CLAMPED_SUPPRESS);
    if (tok == "2" || tok == "amplify" || tok == "AMPLIFY")
        return static_cast<uint32_t>(SteerAxisMode::AMPLIFY);
    if (tok == "3" || tok == "clamped_amplify" || tok == "CLAMPED_AMPLIFY")
        return static_cast<uint32_t>(SteerAxisMode::CLAMPED_AMPLIFY);
    return static_cast<uint32_t>(std::strtoul(tok.c_str(), nullptr, 10));
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string prompt_csv;
    std::string alpha_csv;
    std::string mode_csv;
    std::string dump_logits_path;
    std::string dump_telemetry_path;
    int max_new_tokens = 32;
    uint32_t max_seq_len = 0;
    bool bench = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", name);
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "--model") {
            model_path = need_val("--model");
        } else if (arg == "--prompt-tokens") {
            prompt_csv = need_val("--prompt-tokens");
        } else if (arg == "--max-new-tokens") {
            max_new_tokens = std::atoi(need_val("--max-new-tokens").c_str());
        } else if (arg == "--alpha") {
            alpha_csv = need_val("--alpha");
        } else if (arg == "--mode") {
            mode_csv = need_val("--mode");
        } else if (arg == "--max-seq-len") {
            max_seq_len = static_cast<uint32_t>(std::strtoul(need_val("--max-seq-len").c_str(), nullptr, 10));
        } else if (arg == "--dump-logits") {
            dump_logits_path = need_val("--dump-logits");
        } else if (arg == "--dump-telemetry") {
            dump_telemetry_path = need_val("--dump-telemetry");
        } else if (arg == "--bench") {
            bench = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty() || prompt_csv.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    std::vector<int> prompt_tokens;
    for (const auto& s : split_csv(prompt_csv)) {
        prompt_tokens.push_back(std::atoi(s.c_str()));
    }
    if (prompt_tokens.empty()) {
        std::fprintf(stderr, "No valid prompt tokens provided.\n");
        return 1;
    }

    Q4SteerRuntime runtime;
    std::string err;
    if (!runtime.init(model_path, max_seq_len, 0, &err)) {
        std::fprintf(stderr, "[ERROR] runtime.init failed: %s\n", err.c_str());
        return 1;
    }

    const Q4SteerHeader& hdr = runtime.header();
    SteerParams steer{};
    steer.rank_k = static_cast<int>(hdr.subspace_meta.rank_k);
    for (uint32_t j = 0; j < Qwen25Coder7BConfig::kMaxSteerRank; ++j) {
        steer.alpha[j] = 0.0f;
        steer.mode[j]  = hdr.subspace_meta.default_modes[j];
    }
    if (!alpha_csv.empty()) {
        auto vals = split_csv(alpha_csv);
        for (size_t j = 0; j < vals.size() && j < Qwen25Coder7BConfig::kMaxSteerRank; ++j) {
            steer.alpha[j] = std::strtof(vals[j].c_str(), nullptr);
        }
    }
    if (!mode_csv.empty()) {
        auto vals = split_csv(mode_csv);
        for (size_t j = 0; j < vals.size() && j < Qwen25Coder7BConfig::kMaxSteerRank; ++j) {
            steer.mode[j] = parse_mode_token(vals[j]);
        }
    }

    std::vector<float> dumped_logits;
    std::vector<float> all_telemetry;
    const size_t tel_slot_elems =
        static_cast<size_t>(hdr.model_cfg.num_layers) * Qwen25Coder7BConfig::kMaxSteerRank;

    // Prefill
    const auto t_prefill_start = std::chrono::steady_clock::now();
    int next_token = 0;
    int pos = 0;
    for (size_t i = 0; i < prompt_tokens.size(); ++i) {
        const bool is_last_prompt = (i + 1 == prompt_tokens.size());
        std::vector<float>* logits_ptr = (is_last_prompt && !dump_logits_path.empty()) ? &dumped_logits : nullptr;
        if (!runtime.forward_token(prompt_tokens[i], pos, steer, &next_token, logits_ptr)) {
            std::fprintf(stderr, "[ERROR] forward_token failed during prefill at pos=%d\n", pos);
            return 1;
        }
        if (!dump_telemetry_path.empty()) {
            std::vector<float> slot;
            if (runtime.read_telemetry_slot(pos, slot)) {
                all_telemetry.insert(all_telemetry.end(), slot.begin(), slot.end());
            }
        }
        ++pos;
    }
    const auto t_prefill_end = std::chrono::steady_clock::now();

    // Decode
    std::vector<int> generated;
    generated.reserve(static_cast<size_t>(std::max(0, max_new_tokens)));
    const auto t_decode_start = std::chrono::steady_clock::now();
    for (int step = 0; step < max_new_tokens; ++step) {
        generated.push_back(next_token);
        if (step + 1 == max_new_tokens) break;

        if (!runtime.forward_token(next_token, pos, steer, &next_token, nullptr)) {
            std::fprintf(stderr, "[ERROR] forward_token failed during decode at pos=%d\n", pos);
            return 1;
        }
        if (!dump_telemetry_path.empty()) {
            std::vector<float> slot;
            if (runtime.read_telemetry_slot(pos, slot)) {
                all_telemetry.insert(all_telemetry.end(), slot.begin(), slot.end());
            }
        }
        ++pos;
    }
    const auto t_decode_end = std::chrono::steady_clock::now();

    // Print generated token IDs cleanly (comma-separated on a single stdout line)
    for (size_t i = 0; i < generated.size(); ++i) {
        if (i > 0) std::printf(",");
        std::printf("%d", generated[i]);
    }
    std::printf("\n");

    if (!dump_logits_path.empty() && !dumped_logits.empty()) {
        std::ofstream lf(dump_logits_path, std::ios::binary);
        lf.write(reinterpret_cast<const char*>(dumped_logits.data()),
                 static_cast<std::streamsize>(dumped_logits.size() * sizeof(float)));
    }

    if (!dump_telemetry_path.empty() && !all_telemetry.empty()) {
        std::ofstream tf(dump_telemetry_path, std::ios::binary);
        tf.write(reinterpret_cast<const char*>(all_telemetry.data()),
                 static_cast<std::streamsize>(all_telemetry.size() * sizeof(float)));
    }

    if (bench) {
        const double prefill_s = std::chrono::duration<double>(t_prefill_end - t_prefill_start).count();
        const double decode_s  = std::chrono::duration<double>(t_decode_end - t_decode_start).count();
        const int decode_steps = std::max(0, max_new_tokens - 1);
        std::fprintf(stderr,
            "[BENCH] prefill: %zu tok in %.3f s (%.2f tok/s) | decode: %d tok in %.3f s (%.2f tok/s) | tel_elems=%zu\n",
            prompt_tokens.size(), prefill_s,
            (prefill_s > 0.0) ? (static_cast<double>(prompt_tokens.size()) / prefill_s) : 0.0,
            decode_steps, decode_s,
            (decode_s > 0.0 && decode_steps > 0) ? (static_cast<double>(decode_steps) / decode_s) : 0.0,
            all_telemetry.size() / std::max<size_t>(1, tel_slot_elems));
    }

    return 0;
}
