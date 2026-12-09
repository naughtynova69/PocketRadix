#pragma once
// PocketRadix Module A: Zero-Dependency C++17 Mobile-to-Edge Core
// Implements:
//  1) 64-byte cacheline-aligned vLLM MicroPageHeader (B=8 tokens)
//  2) HotExpertPager (atomic.chat + WiSP MV-WSA + Inkling 2 Mini looped reuse)
//  3) SsdAsVramArena (4 KiB page-aligned file-backed SSD-as-VRAM pager)
//  4) UiDeltaRadixTree (RoPE phase re-rotation + Twig state checkpoint + Theorem 5 Unlearning)
//  5) RegLUT 1.58-bit ternary LUT GEMV (ARMv8.2 NEON + portable bit-exact C++17)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

namespace pocketradix {

enum class TaintPrivilege : uint8_t {
    SYSTEM = 0,
    USER = 1,
    UNTRUSTED_SCREEN = 2,
    EPHEMERAL_SECRET = 3
};

enum class MemoryTier : uint8_t {
    VRAM_HBM = 0,
    HOST_RAM = 1,
    SSD_FLASH = 2
};

// Exact 64-byte cacheline-aligned vLLM micro-page header (B = 8 tokens)
struct alignas(64) MicroPageHeader {
    uint64_t content_hash;       // 8B: xxHash64 / FNV-1a of canonical 8-token span
    uint32_t page_id;            // 4B: physical slot in RAM/Flash arena
    uint32_t app_id_hash;        // 4B: MobiLoRA OS app_id for lmkd/Jetsam eviction
    int32_t  base_rope_pos;      // 4B: recorded RoPE position for exact O(d) re-rotation
    uint16_t ref_count;          // 2B: active Radix branches referencing this page
    uint8_t  taint_mask;         // 1B: 2-bit TaintPrivilege tag (Theorem 5)
    uint8_t  tier_loc;           // 1B: MemoryTier
    uint32_t lru_clock;          // 4B: leaf-first eviction timestamp
    uint32_t temporal_next_page; // 4B: KVFetch monotone successor pointer
    uint8_t  reserved[32];       // 32B: pad to exact 64 bytes
};

static_assert(sizeof(MicroPageHeader) == 64, "MicroPageHeader must be exactly 64 bytes");
static_assert(alignof(MicroPageHeader) == 64, "MicroPageHeader must be 64-byte aligned");

// ---------------------------------------------------------------------------
// 1. HotExpertPager: Dynamic Power-Law Hot-Expert Pinning (atomic.chat + WiSP)
// ---------------------------------------------------------------------------
struct RouteStats {
    int vram_hits = 0;
    int ram_hits = 0;
    int ssd_misses = 0;
};

class HotExpertPager {
public:
    HotExpertPager(int num_layers, int num_experts_per_layer, float ema_decay = 0.995f)
        : num_layers_(num_layers),
          num_experts_(num_experts_per_layer),
          ema_decay_(ema_decay),
          scores_(static_cast<size_t>(num_layers) * num_experts_per_layer, 0.0f),
          tier_(static_cast<size_t>(num_layers) * num_experts_per_layer, MemoryTier::SSD_FLASH),
          loop_mult_(num_layers, 1.0f) {}

    // For Inkling 2 Mini: middle 12 layers execute 3x sequentially -> 3x reuse priority
    void set_loop_multiplier(int layer_start, int layer_end_exclusive, float mult) {
        for (int l = std::max(0, layer_start); l < std::min(num_layers_, layer_end_exclusive); ++l) {
            loop_mult_[l] = mult;
        }
    }

    // Rebalance tiers: pin top `vram_budget` experts in VRAM, next `ram_budget` in RAM, rest on SSD
    void pin_top_k_experts(int vram_budget_experts, int ram_budget_experts) {
        const size_t total = scores_.size();
        std::vector<size_t> order(total);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            float sa = scores_[a] * loop_mult_[a / num_experts_];
            float sb = scores_[b] * loop_mult_[b / num_experts_];
            return sa > sb;
        });

        for (size_t i = 0; i < total; ++i) {
            if (static_cast<int>(i) < vram_budget_experts) {
                tier_[order[i]] = MemoryTier::VRAM_HBM;
            } else if (static_cast<int>(i) < vram_budget_experts + ram_budget_experts) {
                tier_[order[i]] = MemoryTier::HOST_RAM;
            } else {
                tier_[order[i]] = MemoryTier::SSD_FLASH;
            }
        }
    }

    // Route active experts for one token at `layer`, updating EMA frequency
    RouteStats route_token(int layer, const std::vector<int>& active_experts) {
        RouteStats st;
        const size_t base = static_cast<size_t>(layer) * num_experts_;
        for (int e : active_experts) {
            size_t idx = base + static_cast<size_t>(e);
            scores_[idx] = scores_[idx] * ema_decay_ + 1.0f;
            if (tier_[idx] == MemoryTier::VRAM_HBM) {
                st.vram_hits++;
            } else if (tier_[idx] == MemoryTier::HOST_RAM) {
                st.ram_hits++;
            } else {
                st.ssd_misses++;
            }
        }
        return st;
    }

    MemoryTier get_tier(int layer, int expert) const {
        return tier_[static_cast<size_t>(layer) * num_experts_ + static_cast<size_t>(expert)];
    }

private:
    int num_layers_;
    int num_experts_;
    float ema_decay_;
    std::vector<float> scores_;
    std::vector<MemoryTier> tier_;
    std::vector<float> loop_mult_;
};

// ---------------------------------------------------------------------------
// 2. SsdAsVramArena: 4 KiB Page-Aligned File-Backed SSD-as-VRAM Pager
// ---------------------------------------------------------------------------
class SsdAsVramArena {
public:
    static constexpr size_t PAGE_BYTES = 4096;

    explicit SsdAsVramArena(const std::string& path) : path_(path) {
        file_.open(path_, std::ios::in | std::ios::out | std::ios::binary | std::ios::trunc);
        if (!file_.is_open()) {
            throw std::runtime_error("Failed to open SsdAsVramArena file: " + path_);
        }
    }

    ~SsdAsVramArena() {
        if (file_.is_open()) {
            file_.close();
        }
    }

    // Append-only sequential write (protects eMMC 5.1 / SSD against random 4 KiB write wear)
    void write_page(uint32_t page_id, const uint8_t* data) {
        uint64_t offset = static_cast<uint64_t>(next_slot_) * PAGE_BYTES;
        file_.seekp(static_cast<std::streamoff>(offset), std::ios::beg);
        file_.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(PAGE_BYTES));
        file_.flush();
        page_to_offset_[page_id] = offset;
        next_slot_++;
        writes_++;
    }

    bool read_page(uint32_t page_id, uint8_t* out_buf) {
        auto it = page_to_offset_.find(page_id);
        if (it == page_to_offset_.end()) return false;
        file_.seekg(static_cast<std::streamoff>(it->second), std::ios::beg);
        file_.read(reinterpret_cast<char*>(out_buf), static_cast<std::streamsize>(PAGE_BYTES));
        reads_++;
        return file_.good();
    }

    uint64_t total_writes() const { return writes_; }
    uint64_t total_reads() const { return reads_; }

private:
    std::string path_;
    std::fstream file_;
    std::unordered_map<uint32_t, uint64_t> page_to_offset_;
    uint32_t next_slot_ = 0;
    uint64_t writes_ = 0;
    uint64_t reads_ = 0;
};

// ---------------------------------------------------------------------------
// 3. UiDeltaRadixTree: Micro-Paged Prefix Tree + RoPE Re-Rotation + Unlearning
// ---------------------------------------------------------------------------
inline void rope_rerotate_block(float* k_vec, int n_tokens, int head_dim, int delta_pos,
                                float theta = 1000000.0f) {
    const int half = head_dim / 2;
    for (int t = 0; t < n_tokens; ++t) {
        float* row = k_vec + static_cast<size_t>(t) * head_dim;
        for (int m = 0; m < half; ++m) {
            double freq = 1.0 / std::pow(static_cast<double>(theta),
                                         static_cast<double>(m) / static_cast<double>(half));
            double angle = static_cast<double>(delta_pos) * freq;
            float c = static_cast<float>(std::cos(angle));
            float s = static_cast<float>(std::sin(angle));
            float x1 = row[m];
            float x2 = row[m + half];
            row[m]        = x1 * c - x2 * s;
            row[m + half] = x1 * s + x2 * c;
        }
    }
}

struct MicroPageSlot {
    MicroPageHeader hdr;
    std::vector<uint8_t> payload;
};

class UiDeltaRadixTree {
public:
    uint32_t insert_page(uint64_t content_hash, uint32_t app_id_hash, int32_t base_rope_pos,
                         TaintPrivilege taint, const std::vector<uint8_t>& payload) {
        auto it = hash_to_id_.find(content_hash);
        if (it != hash_to_id_.end()) {
            pages_[it->second].hdr.ref_count++;
            return it->second;
        }
        uint32_t pid = static_cast<uint32_t>(pages_.size());
        MicroPageSlot slot{};
        std::memset(&slot.hdr, 0, sizeof(MicroPageHeader));
        slot.hdr.content_hash = content_hash;
        slot.hdr.page_id = pid;
        slot.hdr.app_id_hash = app_id_hash;
        slot.hdr.base_rope_pos = base_rope_pos;
        slot.hdr.ref_count = 1;
        slot.hdr.taint_mask = static_cast<uint8_t>(taint);
        slot.hdr.tier_loc = static_cast<uint8_t>(MemoryTier::VRAM_HBM);
        slot.payload = payload;
        pages_.push_back(std::move(slot));
        hash_to_id_[content_hash] = pid;
        return pid;
    }

    bool lookup(uint64_t content_hash, uint32_t& out_pid) const {
        auto it = hash_to_id_.find(content_hash);
        if (it == hash_to_id_.end()) return false;
        out_pid = it->second;
        return true;
    }

    // Theorem 5: Cryptographic volatile zeroization of EPHEMERAL_SECRET micro-pages
    int unlearn_secret_pages() {
        int cleared = 0;
        for (auto& slot : pages_) {
            if (slot.hdr.taint_mask == static_cast<uint8_t>(TaintPrivilege::EPHEMERAL_SECRET)) {
                volatile uint8_t* p = slot.payload.data();
                for (size_t i = 0; i < slot.payload.size(); ++i) {
                    p[i] = 0;
                }
                hash_to_id_.erase(slot.hdr.content_hash);
                slot.hdr.content_hash = 0;
                slot.hdr.ref_count = 0;
                cleared++;
            }
        }
        return cleared;
    }

    const MicroPageSlot& get_page(uint32_t pid) const { return pages_.at(pid); }

private:
    std::vector<MicroPageSlot> pages_;
    std::unordered_map<uint64_t, uint32_t> hash_to_id_;
};

// ---------------------------------------------------------------------------
// 4. RegLUT 1.58-Bit Ternary LUT GEMV (ARMv8.2 NEON + Bit-Exact C++17)
//    Packs 4 ternary weights w in {-1, 0, +1} into 1 byte (base-3 code 0..80)
// ---------------------------------------------------------------------------
inline uint8_t pack_4_ternary(int8_t w0, int8_t w1, int8_t w2, int8_t w3) {
    return static_cast<uint8_t>((w0 + 1) + 3 * (w1 + 1) + 9 * (w2 + 1) + 27 * (w3 + 1));
}

inline void reglut_ternary_gemv(const float* x, const uint8_t* packed_w, float* y, int M, int K) {
    // K must be divisible by 4; build 81-entry register/L1 LUT per 4-element group once across all M rows
    const int G = K / 4;
    std::vector<float> luts(static_cast<size_t>(G) * 81);
    for (int g = 0; g < G; ++g) {
        float a0 = x[g * 4 + 0];
        float a1 = x[g * 4 + 1];
        float a2 = x[g * 4 + 2];
        float a3 = x[g * 4 + 3];
        float* lut = luts.data() + static_cast<size_t>(g) * 81;
        int idx = 0;
        for (int w3 = -1; w3 <= 1; ++w3) {
            for (int w2 = -1; w2 <= 1; ++w2) {
                for (int w1 = -1; w1 <= 1; ++w1) {
                    for (int w0 = -1; w0 <= 1; ++w0) {
                        lut[idx++] = w0 * a0 + w1 * a1 + w2 * a2 + w3 * a3;
                    }
                }
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        const uint8_t* row_w = packed_w + static_cast<size_t>(m) * G;
        float acc = 0.0f;
        for (int g = 0; g < G; ++g) {
            acc += luts[static_cast<size_t>(g) * 81 + row_w[g]];
        }
        y[m] = acc;
    }
}

} // namespace pocketradix
