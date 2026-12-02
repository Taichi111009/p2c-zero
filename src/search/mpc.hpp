#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>

namespace p2c::search {

// eg_d2 parity-matched shallow depth schedule:
// Produces the exact 8 pairs: (1,3), (2,4), (1,5), (2,6), (3,7), (4,8), (3,9), (4,10)
inline constexpr int eg_d2_shallow_depth(int d) noexcept {
    return (d / 2) - (((d / 2) ^ d) & 1);
}

struct MpcEntry {
    float a     = 1.0f;
    float b     = 0.0f;
    float sigma = 0.0f;
    bool  valid = false;
};

class MpcTable {
public:
    static constexpr int kNumBuckets = 6;  // ply / 10 clamped to [0, 5]
    static constexpr int kMaxDepth   = 16;

    MpcTable() noexcept {
        mean_leaf_sigma_.fill(640.0f);
    }

    // CSV columns: ply_bucket,depth,d_shallow,a,b,sigma
    bool load_csv(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) return false;

        std::array<std::array<MpcEntry, kMaxDepth + 1>, kNumBuckets> tmp{};

        std::string line;
        int loaded = 0;
        while (std::getline(ifs, line)) {
            if (line.empty() || line[0] == '#') continue;
            if (line.rfind("ply_bucket", 0) == 0) continue;

            for (char& ch : line) {
                if (ch == ',') ch = ' ';
            }
            std::istringstream iss(line);
            int pb = -1, d = -1, ds = -1;
            float a = 1.0f, b = 0.0f, sig = 0.0f;
            if (!(iss >> pb >> d >> ds >> a >> b >> sig)) continue;
            if (pb < 0 || pb >= kNumBuckets || d < 3 || d > kMaxDepth) continue;
            if (ds != eg_d2_shallow_depth(d)) continue;
            if (a <= 0.1f || sig < 0.0f) continue;

            tmp[pb][d] = MpcEntry{a, b, sig, true};
            ++loaded;
        }
        if (loaded == 0) return false;

        entries_ = tmp;
        return true;
    }

    void set_mean_leaf_sigma(int bucket, float val) noexcept {
        if (bucket >= 0 && bucket < kNumBuckets && val > 1.0f) {
            mean_leaf_sigma_[bucket] = val;
        }
    }

    void set_mean_leaf_sigma(const std::array<float, kNumBuckets>& vals) noexcept {
        for (int pb = 0; pb < kNumBuckets; ++pb) {
            if (vals[pb] > 1.0f) {
                mean_leaf_sigma_[pb] = vals[pb];
            }
        }
    }

    float mean_leaf_sigma(int bucket) const noexcept {
        const int pb = std::clamp(bucket, 0, kNumBuckets - 1);
        return mean_leaf_sigma_[pb];
    }

    bool get_entry(int ply, int depth, MpcEntry& out) const noexcept {
        if (depth < 3 || depth > kMaxDepth) return false;
        const int pb = std::clamp(ply / 10, 0, kNumBuckets - 1);
        if (!entries_[pb][depth].valid) return false;
        out = entries_[pb][depth];
        return true;
    }

    float effective_t(float t_base, int empties, bool dyn_t) const noexcept {
        if (!dyn_t || empties > 24) return t_base;
        return std::min(2.20f, t_base + 0.05f * static_cast<float>(24 - empties));
    }

    float neural_scale(uint16_t leaf_sigma, int ply) const noexcept {
        if (leaf_sigma == 0) return 1.0f;
        const int pb = std::clamp(ply / 10, 0, kNumBuckets - 1);
        const float mean_s = (mean_leaf_sigma_[pb] > 1.0f) ? mean_leaf_sigma_[pb] : 640.0f;
        return std::clamp(static_cast<float>(leaf_sigma) / mean_s, 0.85f, 1.60f);
    }

    int calc_margin(const MpcEntry& e, float t_base, int ply, int empties,
                    uint16_t leaf_sigma, bool dyn_t) const noexcept {
        const float t_eff = effective_t(t_base, empties, dyn_t);
        const float scale = neural_scale(leaf_sigma, ply);
        return static_cast<int>(std::ceil(t_eff * e.sigma * scale));
    }

    static int predict_score(const MpcEntry& e, int shallow_score) noexcept {
        return static_cast<int>(std::lround(e.a * static_cast<float>(shallow_score) + e.b));
    }

private:
    std::array<std::array<MpcEntry, kMaxDepth + 1>, kNumBuckets> entries_{};
    std::array<float, kNumBuckets> mean_leaf_sigma_{};
};

} // namespace p2c::search
