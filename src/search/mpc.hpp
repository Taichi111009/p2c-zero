#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace p2c::search {

// eg_d2 parity-matched non-regressing half-depth schedule:
// 3->1, 4->2, 5->3, 6->2, 7->3, 8->4, 9->5, 10->4, 11->5, 12->6, 13->7, 14->6, 15->7, 16->8
inline constexpr int eg_d2_shallow_depth(int d) noexcept {
    return 2 * (d / 4) + (d & 1);
}

// Parity-matched shallow depth schedule for selective endgame search (13..30 empties).
// Preserves (empties - ds) % 2 == 0 so side-to-move at leaf matches parity.
// Produces: 13->1, 14->2, 15->3, 16->2, 17->3, 18->4, 19->3, 20->4, 21->5, 22->4,
//           23->5, 24->6, 25->5, 26->6, 27->5, 28->6, 29->7, 30->6.
inline constexpr int eg_mpc_shallow_depth(int empties) noexcept {
    if (empties <= 14) return (empties & 1) ? 1 : 2;
    if (empties <= 17) return (empties & 1) ? 3 : 2;
    if (empties <= 20) return (empties & 1) ? 3 : 4;
    if (empties <= 23) return (empties & 1) ? 5 : 4;
    if (empties <= 28) return (empties & 1) ? 5 : 6;
    return (empties & 1) ? 7 : 6;
}

struct MpcEntry {
    float a     = 1.0f;
    float b     = 0.0f;
    float sigma = 0.0f;
    bool  valid = false;
    float inv_a = 1.0f;
};

struct EofmFgCsvRow {
    uint8_t  stage = 0;
    uint8_t  mode  = 0;
    uint16_t c1_q8 = 512;
    int16_t  b1    = 512;
    uint16_t c2_q8 = 384;
    int16_t  b2    = 384;
};

class MpcTable {
public:
    static constexpr int kNumBuckets      = 6;  // ply / 10 clamped to [0, 5]
    static constexpr int kMinDepth        = 2;
    static constexpr int kMaxDepth        = 24;
    static constexpr int kEgMpcMinEmpties = 13;
    static constexpr int kEgMpcMaxEmpties = 30;

    struct ParamMid {
        float w0     = 1.60f;
        float w1     = 0.0f;
        float w2     = 0.0f;
        float alpha  = 0.35f;
        float beta   = 0.15f;
        float k_tail = 1.08f;
    };

    struct ParamEg {
        float c0     = 3.50f;
        float c_odd  = 1.00f;
        float gamma1 = 0.50f;
        float gamma2 = 0.42f;
        float k_eg   = 1.00f;
    };

    static constexpr int kUaDim = 11;

    struct UaMpcParams {
        std::array<float, kUaDim> w{};
        float scale_min = 0.80f;
        float scale_max = 1.50f;
        bool  valid     = false;
    };

    static inline void extract_ua_features(uint64_t P, uint64_t O,
                                           int mob_p, int mob_o,
                                           int empties, int static_sc128,
                                           float out_f[kUaDim]) noexcept {
        const uint64_t occ = P | O;
        const uint64_t emp = ~occ;
        const int emp_edge = __builtin_popcountll(emp & 0xFF818181818181FFULL);

        const uint64_t ec   = emp & 0x8100000000000081ULL;
        const uint64_t ec_t = (ec >> 56) + (ec & 0xFFULL);
        const int emp_corners = static_cast<int>((ec_t & 3ULL) + (ec_t >> 7));

        const uint64_t x_mask = ((ec << 9) & (1ULL << 9))
                              | ((ec << 7) & (1ULL << 14))
                              | ((ec >> 7) & (1ULL << 49))
                              | ((ec >> 9) & (1ULL << 54));
        const uint64_t c_mask = ((ec & 0x0101010101010101ULL) << 1)
                              | ((ec & 0x8080808080808080ULL) >> 1)
                              | (ec << 8)
                              | (ec >> 8);
        const uint64_t xm = occ & x_mask;
        const uint64_t xt = (xm >> 40) + (xm & 0xFFFFULL);
        const int x_tens  = static_cast<int>(((xt >> 9) & 3ULL) + ((xt >> 14) & 3ULL));

        const uint64_t cm = occ & c_mask;
        const uint64_t c0 = (cm & 0xFFULL) + (cm >> 56);
        const uint64_t c1 = ((cm >> 8) & 0xFFULL) + ((cm >> 48) & 0xFFULL);
        const int c_tens  = static_cast<int>(((c0 >> 1) & 3ULL) + (c0 >> 6) + (c1 & 3ULL) + (c1 >> 7));

        uint64_t q = emp ^ (emp >> 8);
        q ^= (q >> 16);
        q ^= (q >> 2);
        q ^= (q >> 1);
        const uint64_t q_bits = q & 0x0000001100000011ULL;
        const int odd_q = static_cast<int>(((q_bits * 0x0000001100000011ULL) >> 36) & 7ULL);

        const float abs_ev = std::min(std::abs(static_cast<float>(static_sc128)) * (1.0f / 128.0f), 24.0f);

        out_f[0]  = 1.0f;
        out_f[1]  = static_cast<float>(emp_edge)    * (1.0f / 28.0f);
        out_f[2]  = static_cast<float>(mob_p)       * (1.0f / 16.0f);
        out_f[3]  = static_cast<float>(mob_o)       * (1.0f / 16.0f);
        out_f[4]  = static_cast<float>(std::abs(mob_p - mob_o)) * (1.0f / 16.0f);
        out_f[5]  = static_cast<float>(emp_corners) * (1.0f / 4.0f);
        out_f[6]  = static_cast<float>(x_tens)      * (1.0f / 4.0f);
        out_f[7]  = static_cast<float>(c_tens)      * (1.0f / 8.0f);
        out_f[8]  = static_cast<float>(odd_q)       * (1.0f / 4.0f);
        out_f[9]  = abs_ev                          * (1.0f / 24.0f);
        out_f[10] = static_cast<float>(std::min(std::max(empties, 0), 40)) * (1.0f / 40.0f);
    }

    static inline float fast_exp_ua(float x) noexcept {
        // x is clamped to [-1.5f, 1.5f]; k in [-2, 2], |r| <= ln(2)/2 ~= 0.346574
        constexpr float kInvLn2 = 1.4426950408889634f;
        constexpr float kLn2Hi  = 0.6931471824645996f;
        constexpr float kLn2Lo  = -1.9046542121e-09f;
        const int32_t k = static_cast<int32_t>(x * kInvLn2 + 2.5f) - 2;
        const float kf  = static_cast<float>(k);
        const float r   = (x - kf * kLn2Hi) - kf * kLn2Lo;
        const float poly = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f
                           + r * (0.041666668f + r * (0.008333334f + r * 0.0013888889f)))));
        const uint32_t pow2k_bits = static_cast<uint32_t>(k + 127) << 23;
        float pow2k;
        std::memcpy(&pow2k, &pow2k_bits, sizeof(pow2k));
        return poly * pow2k;
    }

    static inline float eval_ua_scale(const UaMpcParams& p, const float f[kUaDim], float strength) noexcept {
        if (!p.valid || strength <= 0.0f) return 1.0f;
        float s = 0.0f;
        for (int k = 0; k < kUaDim; ++k) s += p.w[static_cast<size_t>(k)] * f[k];
        const float scaled = std::clamp(0.5f * strength * s, -1.5f, 1.5f);
        return std::clamp(fast_exp_ua(scaled), p.scale_min, p.scale_max);
    }

    static constexpr float selectivity_t(uint8_t lvl) noexcept {
        switch (lvl) {
            case 0:  return 0.0f;  // 100% exact
            case 1:  return 3.30f; // ~99%
            case 2:  return 2.60f; // ~98%
            case 3:  return 2.00f; // ~95%
            case 4:  return 1.50f; // ~87%
            default: return 1.10f; // ~73%
        }
    }

    // Maps midgame/probe selectivity threshold `t` to the matching 3-bit TT confidence tier:
    // smaller mpc_level == higher confidence (0: exact, 1: >=3.00, 2: >=2.30, 3: >=1.75, 4: >=1.30, 5: <1.30).
    static constexpr uint8_t midgame_mpc_level_for_t(float t) noexcept {
        if (t <= 0.0f)  return 0u;
        if (t >= 3.00f) return 1u;
        if (t >= 2.30f) return 2u;
        if (t >= 1.75f) return 3u;
        if (t >= 1.30f) return 4u;
        return 5u;
    }

    MpcTable() noexcept {
        mean_leaf_sigma_.fill(640.0f);
        fast_gate_sigma_.fill(640.0f);
        rebuild_luts();
    }

    // CSV columns: ply_bucket,depth,d_shallow,a,b,sigma
    // Optional endgame lines: # eg_mpc: empties,d_shallow,a,b,sigma
    bool load_csv(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) return false;

        std::array<std::array<MpcEntry, kMaxDepth + 1>, kNumBuckets> tmp{};
        std::array<MpcEntry, kEgMpcMaxEmpties + 1> eg_tmp{};
        std::array<float, kNumBuckets> fg_tmp{};
        fg_tmp.fill(640.0f);
        std::array<float, kNumBuckets> mls_tmp{};
        mls_tmp.fill(640.0f);
        bool has_mls = false;
        std::vector<EofmFgCsvRow> eofm_fg_tmp;
        ParamMid pmid_tmp{};
        ParamEg  peg_tmp{};
        bool has_pmid = false;
        bool has_peg  = false;
        UaMpcParams ua_mid_tmp{{}, 0.80f, 1.50f, false};
        UaMpcParams ua_eg_tmp{{}, 0.82f, 1.45f, false};

        std::string line;
        int loaded = 0;
        int eg_loaded = 0;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;

            // Check for # eg_mpc: / # fast_gate_sigma: / # eofm_fg: / # param_mid: / # param_eg: / # ua_mid: / # ua_eg: directives
            const size_t first_ns = line.find_first_not_of(" \t");
            if (first_ns == std::string::npos) continue;
            if (line[first_ns] == '#') {
                const std::string eg_prefix      = "# eg_mpc:";
                const std::string fg_prefix      = "# fast_gate_sigma:";
                const std::string mls_prefix     = "# mean_leaf_sigma:";
                const std::string eofm_fg_prefix = "# eofm_fg:";
                const std::string pmid_prefix    = "# param_mid:";
                const std::string peg_prefix     = "# param_eg:";
                const std::string ua_mid_prefix  = "# ua_mid:";
                const std::string ua_eg_prefix   = "# ua_eg:";
                auto parse_ua_line = [](std::string rest, UaMpcParams& dst) {
                    for (char& ch : rest) if (ch == ',') ch = ' ';
                    std::istringstream uiss(rest);
                    float s_min = 0.0f, s_max = 0.0f;
                    std::array<float, kUaDim> w_tmp{};
                    if (!(uiss >> s_min >> s_max)) return;
                    for (int k = 0; k < kUaDim; ++k) {
                        if (!(uiss >> w_tmp[static_cast<size_t>(k)])) return;
                    }
                    std::string extra;
                    if (uiss >> extra) return;
                    if (!std::isfinite(s_min) || !std::isfinite(s_max)) return;
                    if (s_min < 0.50f || s_min > 1.0f || s_max < 1.0f || s_max > 2.50f) return;
                    for (int k = 0; k < kUaDim; ++k) {
                        if (!std::isfinite(w_tmp[static_cast<size_t>(k)])) return;
                    }
                    dst.scale_min = s_min;
                    dst.scale_max = s_max;
                    dst.w         = w_tmp;
                    dst.valid     = true;
                };
                if (line.compare(first_ns, pmid_prefix.size(), pmid_prefix) == 0) {
                    std::string rest = line.substr(first_ns + pmid_prefix.size());
                    for (char& ch : rest) if (ch == ',') ch = ' ';
                    std::istringstream piss(rest);
                    ParamMid pm{};
                    if (piss >> pm.w0 >> pm.w1 >> pm.w2 >> pm.alpha >> pm.beta >> pm.k_tail) {
                        if (pm.w0 > 0.05f && pm.k_tail > 0.1f) {
                            pmid_tmp = pm;
                            has_pmid = true;
                        }
                    }
                } else if (line.compare(first_ns, peg_prefix.size(), peg_prefix) == 0) {
                    std::string rest = line.substr(first_ns + peg_prefix.size());
                    for (char& ch : rest) if (ch == ',') ch = ' ';
                    std::istringstream piss(rest);
                    std::vector<float> vals;
                    float v = 0.0f;
                    while (piss >> v) vals.push_back(v);
                    ParamEg pe{};
                    bool parsed = false;
                    if (vals.size() >= 5u) {
                        pe = ParamEg{vals[0], std::clamp(vals[1], 0.5f, 2.0f), vals[2], vals[3], vals[4]};
                        parsed = true;
                    } else if (vals.size() == 4u) {
                        pe = ParamEg{vals[0], 1.0f, vals[1], vals[2], vals[3]};
                        parsed = true;
                    }
                    if (parsed && pe.c0 > 0.05f && pe.k_eg > 0.1f) {
                        peg_tmp = pe;
                        has_peg = true;
                    }
                } else if (line.compare(first_ns, eg_prefix.size(), eg_prefix) == 0) {
                    std::string rest = line.substr(first_ns + eg_prefix.size());
                    for (char& ch : rest) {
                        if (ch == ',') ch = ' ';
                    }
                    std::istringstream eiss(rest);
                    int emp = -1, ds = -1;
                    float a = 1.0f, b = 0.0f, sig = 0.0f;
                    if (eiss >> emp >> ds >> a >> b >> sig) {
                        if (emp >= kEgMpcMinEmpties && emp <= kEgMpcMaxEmpties &&
                            ds == eg_mpc_shallow_depth(emp) &&
                            a > 0.1f && sig >= 0.0f) {
                            eg_tmp[emp] = MpcEntry{a, b, sig, true, calc_inv_a(a)};
                            ++eg_loaded;
                        }
                    }
                } else if (line.compare(first_ns, fg_prefix.size(), fg_prefix) == 0) {
                    std::string rest = line.substr(first_ns + fg_prefix.size());
                    for (char& ch : rest) if (ch == ',') ch = ' ';
                    std::istringstream fiss(rest);
                    for (int pb = 0; pb < kNumBuckets; ++pb) {
                        float val = 0.0f;
                        if (!(fiss >> val)) break;
                        if (val > 1.0f) fg_tmp[pb] = val;
                    }
                } else if (line.compare(first_ns, mls_prefix.size(), mls_prefix) == 0) {
                    std::string rest = line.substr(first_ns + mls_prefix.size());
                    for (char& ch : rest) if (ch == ',') ch = ' ';
                    std::istringstream miss(rest);
                    for (int pb = 0; pb < kNumBuckets; ++pb) {
                        float val = 0.0f;
                        if (!(miss >> val)) break;
                        if (val > 1.0f) { mls_tmp[pb] = val; has_mls = true; }
                    }
                } else if (line.compare(first_ns, eofm_fg_prefix.size(), eofm_fg_prefix) == 0) {
                    std::string rest = line.substr(first_ns + eofm_fg_prefix.size());
                    for (char& ch : rest) {
                        if (ch == ',') ch = ' ';
                    }
                    std::istringstream ciss(rest);
                    int st = -1, mode = -1, c1 = 0, b1 = 0, c2 = 0, b2 = 0;
                    if (ciss >> st >> mode >> c1 >> b1 >> c2 >> b2) {
                        if (st >= 0 && st < 22 && mode >= 0 && mode <= 1) {
                            eofm_fg_tmp.push_back(EofmFgCsvRow{
                                static_cast<uint8_t>(st),
                                static_cast<uint8_t>(mode),
                                static_cast<uint16_t>(std::clamp(c1, 0, 65535)),
                                static_cast<int16_t>(std::clamp(b1, 0, 32767)),
                                static_cast<uint16_t>(std::clamp(c2, 0, 65535)),
                                static_cast<int16_t>(std::clamp(b2, 0, 32767))
                            });
                        }
                    }
                } else if (line.compare(first_ns, ua_mid_prefix.size(), ua_mid_prefix) == 0) {
                    parse_ua_line(line.substr(first_ns + ua_mid_prefix.size()), ua_mid_tmp);
                } else if (line.compare(first_ns, ua_eg_prefix.size(), ua_eg_prefix) == 0) {
                    parse_ua_line(line.substr(first_ns + ua_eg_prefix.size()), ua_eg_tmp);
                }
                continue;
            }
            if (line.rfind("ply_bucket", 0) == 0) continue;

            for (char& ch : line) {
                if (ch == ',') ch = ' ';
            }
            std::istringstream iss(line);
            int pb = -1, d = -1, ds = -1;
            float a = 1.0f, b = 0.0f, sig = 0.0f;
            if (!(iss >> pb >> d >> ds >> a >> b >> sig)) continue;
            if (pb < 0 || pb >= kNumBuckets || d < kMinDepth || d > kMaxDepth) continue;
            if (ds != eg_d2_shallow_depth(d)) continue;
            if (a <= 0.1f || sig < 0.0f) continue;

            tmp[pb][d] = MpcEntry{a, b, sig, true, calc_inv_a(a)};
            ++loaded;
        }
        if (loaded == 0 && eg_loaded == 0 && eofm_fg_tmp.empty() && !has_pmid && !has_peg) return false;

        entries_ = tmp;
        eg_entries_ = eg_tmp;
        fast_gate_sigma_ = fg_tmp;
        if (has_mls) mean_leaf_sigma_ = mls_tmp;
        eofm_fg_rows_ = std::move(eofm_fg_tmp);
        param_mid_ = pmid_tmp;
        param_eg_  = peg_tmp;
        has_param_mid_ = has_pmid;
        has_param_eg_  = has_peg;
        ua_mid_ = ua_mid_tmp;
        ua_eg_  = ua_eg_tmp;
        rebuild_ua_scaled(ua_mid_, ua_mid_scaled_);
        rebuild_ua_scaled(ua_eg_, ua_eg_scaled_);
        extrapolate_high_depths();
        extrapolate_eg_entries();
        rebuild_luts();
        return true;
    }

    void set_entry(int ply_bucket, int depth, const MpcEntry& e) noexcept {
        if (ply_bucket < 0 || ply_bucket >= kNumBuckets || depth < kMinDepth || depth > kMaxDepth) return;
        if (e.a <= 0.1f || e.sigma < 0.0f) return;
        entries_[ply_bucket][depth] = e;
        entries_[ply_bucket][depth].valid = true;
        entries_[ply_bucket][depth].inv_a = calc_inv_a(e.a);
        rebuild_luts();
    }

    void set_param_mid(const ParamMid& pm) noexcept {
        param_mid_ = pm;
        has_param_mid_ = true;
        rebuild_luts();
    }
    void set_param_eg(const ParamEg& pe) noexcept {
        param_eg_ = pe;
        has_param_eg_ = true;
        for (int e = kEgMpcMinEmpties; e <= kEgMpcMaxEmpties; ++e) {
            const int ds = eg_mpc_shallow_depth(e);
            const float sig = eval_param_eg_units(param_eg_, e, ds);
            eg_entries_[e] = MpcEntry{1.0f, 0.0f, sig, true, 1.0f};
        }
    }
    void override_param_eg_c0(float c0, float k_eg = 1.0f) noexcept {
        if (c0 <= 0.05f || k_eg <= 0.1f) return;
        param_eg_.c0 = c0;
        param_eg_.k_eg = k_eg;
        has_param_eg_ = true;
        for (int e = kEgMpcMinEmpties; e <= kEgMpcMaxEmpties; ++e) {
            const int ds = eg_mpc_shallow_depth(e);
            const float sig = eval_param_eg_units(param_eg_, e, ds);
            eg_entries_[e] = MpcEntry{1.0f, 0.0f, sig, true, 1.0f};
        }
    }
    bool has_param_mid() const noexcept { return has_param_mid_; }
    bool has_param_eg() const noexcept  { return has_param_eg_; }
    const ParamMid& param_mid() const noexcept { return param_mid_; }
    const ParamEg&  param_eg() const noexcept  { return param_eg_; }

    static float eval_param_mid_units(const ParamMid& pm, int ply, int d, int ds) noexcept {
        const float u = static_cast<float>(std::clamp(ply, 0, 60)) / 60.0f;
        const float base = std::max(0.25f, pm.w0 + pm.w1 * u + pm.w2 * u * u);
        const float diff = static_cast<float>(std::max(1, d - ds)) / 4.0f;
        const float sh   = static_cast<float>(std::max(0, ds) + 2) / 4.0f;
        const float sig_discs = pm.k_tail * base * std::pow(diff, pm.alpha) * std::pow(sh, -pm.beta);
        return std::max(64.0f, sig_discs * 128.0f);
    }

    static float eval_param_eg_units(const ParamEg& pe, int empties, int ds) noexcept {
        const float diff = static_cast<float>(std::max(1, empties - ds)) / 12.0f;
        const float sh   = static_cast<float>(std::max(0, ds) + 2) / 4.0f;
        const float p_mul = ((empties & 1) != 0) ? pe.c_odd : 1.0f;
        const float sig_discs = pe.k_eg * pe.c0 * p_mul * std::pow(diff, pe.gamma1) * std::pow(sh, -pe.gamma2);
        return std::max(128.0f, sig_discs * 128.0f);
    }

    [[gnu::noinline, gnu::cold]]
    float mid_sigma_units_slow(int ply, int d, int ds) const noexcept {
        if (has_param_mid_) {
            return eval_param_mid_units(param_mid_, ply, d, ds);
        }
        if (ds == 0) {
            const int pb = std::clamp(ply / 10, 0, kNumBuckets - 1);
            if (entries_[pb][2].valid) {
                return std::max(64.0f, entries_[pb][2].sigma * std::sqrt(static_cast<float>(std::max(1, d)) * 0.5f));
            }
            return mean_leaf_sigma_[pb];
        }
        if (d >= kMinDepth && d <= kMaxDepth) {
            const int pb = std::clamp(ply / 10, 0, kNumBuckets - 1);
            if (entries_[pb][d].valid) return entries_[pb][d].sigma;
        }
        return mean_leaf_sigma(ply / 10);
    }

    [[gnu::always_inline]]
    inline float mid_sigma_units(int ply, int d, int ds) const noexcept {
        const int p = std::clamp(ply, 0, 60);
        if (__builtin_expect(d >= 0 && d <= kMaxDepth, 1)) {
            if (ds == 0) return mid_sigma_ds0_lut_[p][d];
            if (ds == eg_d2_shallow_depth(d)) return mid_sigma_rec_lut_[p][d];
        }
        return mid_sigma_units_slow(ply, d, ds);
    }

    float eg_sigma_units(int empties, int ds) const noexcept {
        if (empties >= kEgMpcMinEmpties && empties <= kEgMpcMaxEmpties && eg_entries_[empties].valid) {
            return eg_entries_[empties].sigma;
        }
        if (has_param_eg_) {
            return eval_param_eg_units(param_eg_, empties, ds);
        }
        return 512.0f;
    }

    bool get_eg_entry(int empties, MpcEntry& out) const noexcept {
        if (empties < kEgMpcMinEmpties || empties > kEgMpcMaxEmpties) return false;
        if (eg_entries_[empties].valid) {
            out = eg_entries_[empties];
            return true;
        }
        if (has_param_eg_) {
            out = MpcEntry{1.0f, 0.0f, eval_param_eg_units(param_eg_, empties, eg_mpc_shallow_depth(empties)), true, 1.0f};
            return true;
        }
        return false;
    }

    void set_eg_entry(int empties, const MpcEntry& e) noexcept {
        if (empties < kEgMpcMinEmpties || empties > kEgMpcMaxEmpties) return;
        if (e.a <= 0.1f || e.sigma < 0.0f) return;
        eg_entries_[empties] = e;
        eg_entries_[empties].valid = true;
        eg_entries_[empties].inv_a = calc_inv_a(e.a);
    }

    bool has_eg_entries() const noexcept {
        if (has_param_eg_) return true;
        for (int e = kEgMpcMinEmpties; e <= kEgMpcMaxEmpties; ++e) {
            if (eg_entries_[e].valid) return true;
        }
        return false;
    }

    void clear_entries_above(int max_d) noexcept {
        for (int pb = 0; pb < kNumBuckets; ++pb) {
            for (int d = std::max(kMinDepth, max_d + 1); d <= kMaxDepth; ++d) {
                entries_[pb][d] = MpcEntry{};
            }
        }
        rebuild_luts();
    }

    void extrapolate_high_depths() noexcept {
        for (int pb = 0; pb < kNumBuckets; ++pb) {
            if (!entries_[pb][2].valid && entries_[pb][4].valid) {
                const MpcEntry& ref4 = entries_[pb][4];
                entries_[pb][2] = MpcEntry{
                    ref4.a, ref4.b, std::max(ref4.sigma * 1.15f, 160.0f), true, calc_inv_a(ref4.a)
                };
            }
            for (int d = 4; d <= kMaxDepth; ++d) {
                if (entries_[pb][d].valid) continue;
                int d_ref = -1;
                for (int r = d - 1; r >= kMinDepth; --r) {
                    if ((r & 1) == (d & 1) && entries_[pb][r].valid) {
                        d_ref = r;
                        break;
                    }
                }
                if (d_ref < 0) continue;
                const MpcEntry& ref = entries_[pb][d_ref];
                const int ds = eg_d2_shallow_depth(d);
                const int ds_ref = eg_d2_shallow_depth(d_ref);
                const float num = static_cast<float>(std::max(1, d - ds));
                const float den = static_cast<float>(std::max(1, d_ref - ds_ref));
                const float scale = std::sqrt(num / den);
                entries_[pb][d] = MpcEntry{
                    ref.a, ref.b, std::max(ref.sigma * scale, 64.0f), true, calc_inv_a(ref.a)
                };
            }
        }
        rebuild_luts();
    }

    void extrapolate_eg_entries() noexcept {
        if (!has_eg_entries()) {
            // Legacy CSV compatibility: synthesize conservative 13..20 entries from late-midgame (bucket 4).
            for (int emp = kEgMpcMinEmpties; emp <= 20; ++emp) {
                const int parity = emp & 1;
                int best_pb = -1;
                int best_d = -1;
                // Prefer bucket 4 (ply 40..49 -> empties 20..11) and highest same-parity depth <= 10.
                const std::array<int, kNumBuckets> pb_order = {4, 5, 3, 2, 1, 0};
                for (int pb : pb_order) {
                    for (int d = 10; d >= 3; --d) {
                        if ((d & 1) == parity && entries_[pb][d].valid) {
                            best_pb = pb;
                            best_d = d;
                            break;
                        }
                    }
                    if (best_d >= 0) break;
                }
                if (best_d < 0) continue;
                const MpcEntry& ref = entries_[best_pb][best_d];
                const int ds = eg_mpc_shallow_depth(emp);
                const int ds_ref = eg_d2_shallow_depth(best_d);
                const float num = static_cast<float>(std::max(1, emp - ds));
                const float den = static_cast<float>(std::max(1, best_d - ds_ref));
                const float scale = std::sqrt(num / den);
                eg_entries_[emp] = MpcEntry{
                    ref.a, ref.b, std::max(ref.sigma * scale, 128.0f), true, calc_inv_a(ref.a)
                };
            }
        }
        // Extrapolate any missing entries across 13..30 from ParamEg (when present) or nearest same-parity valid entry.
        for (int emp = kEgMpcMinEmpties; emp <= kEgMpcMaxEmpties; ++emp) {
            if (eg_entries_[emp].valid) continue;
            if (has_param_eg_) {
                const int ds = eg_mpc_shallow_depth(emp);
                eg_entries_[emp] = MpcEntry{
                    1.0f, 0.0f, eval_param_eg_units(param_eg_, emp, ds), true, 1.0f
                };
                continue;
            }
            int e_ref = -1;
            int best_dist = 999;
            for (int r = kEgMpcMinEmpties; r <= kEgMpcMaxEmpties; ++r) {
                if (!eg_entries_[r].valid || (r & 1) != (emp & 1)) continue;
                const int dist = std::abs(emp - r);
                // Prefer smaller empties (calibrated) at equal distance
                if (dist < best_dist || (dist == best_dist && r < e_ref)) {
                    best_dist = dist;
                    e_ref = r;
                }
            }
            if (e_ref < 0) {
                // Fallback to any parity if one parity bucket was completely empty
                for (int r = kEgMpcMinEmpties; r <= kEgMpcMaxEmpties; ++r) {
                    if (!eg_entries_[r].valid) continue;
                    const int dist = std::abs(emp - r);
                    if (dist < best_dist) {
                        best_dist = dist;
                        e_ref = r;
                    }
                }
            }
            if (e_ref < 0) continue;
            const MpcEntry& ref = eg_entries_[e_ref];
            const int ds = eg_mpc_shallow_depth(emp);
            const int ds_ref = eg_mpc_shallow_depth(e_ref);
            const float g1 = param_eg_.gamma1;
            const float g2 = param_eg_.gamma2;
            const float num = static_cast<float>(std::max(1, emp - ds));
            const float den = static_cast<float>(std::max(1, e_ref - ds_ref));
            const float scale = std::pow(num / den, g1)
                              * std::pow(static_cast<float>(ds + 2) / static_cast<float>(ds_ref + 2), -g2);
            eg_entries_[emp] = MpcEntry{
                ref.a, ref.b, std::max(ref.sigma * scale, 64.0f), true, calc_inv_a(ref.a)
            };
        }
    }

    void set_mean_leaf_sigma(int bucket, float val) noexcept {
        if (bucket >= 0 && bucket < kNumBuckets && val > 1.0f) {
            mean_leaf_sigma_[bucket] = val;
            rebuild_luts();
        }
    }

    void set_mean_leaf_sigma(const std::array<float, kNumBuckets>& vals) noexcept {
        for (int pb = 0; pb < kNumBuckets; ++pb) {
            if (vals[pb] > 1.0f) {
                mean_leaf_sigma_[pb] = vals[pb];
            }
        }
        rebuild_luts();
    }

    float mean_leaf_sigma(int bucket) const noexcept {
        const int pb = std::clamp(bucket, 0, kNumBuckets - 1);
        return mean_leaf_sigma_[pb];
    }

    void set_fast_gate_sigma(int bucket, float val) noexcept {
        if (bucket >= 0 && bucket < kNumBuckets && val > 1.0f) {
            fast_gate_sigma_[bucket] = val;
        }
    }

    void set_fast_gate_sigma(const std::array<float, kNumBuckets>& vals) noexcept {
        for (int pb = 0; pb < kNumBuckets; ++pb) {
            if (vals[pb] > 1.0f) {
                fast_gate_sigma_[pb] = vals[pb];
            }
        }
    }

    float fast_gate_sigma(int bucket) const noexcept {
        const int pb = std::clamp(bucket, 0, kNumBuckets - 1);
        return fast_gate_sigma_[pb];
    }

    bool get_entry(int ply, int depth, MpcEntry& out) const noexcept {
        if (depth < kMinDepth || depth > kMaxDepth) return false;
        if (has_param_mid_) {
            const int p = std::clamp(ply, 0, 60);
            out = MpcEntry{1.0f, 0.0f, mid_sigma_lut_[p][depth], true, 1.0f};
            return true;
        }
        const int pb = std::clamp(ply / 10, 0, kNumBuckets - 1);
        if (!entries_[pb][depth].valid) return false;
        out = entries_[pb][depth];
        return true;
    }

    float effective_t(float t_base, int empties, bool dyn_t,
                      float dyn_t_slope = 0.05f) const noexcept {
        if (!dyn_t || empties > 24) return t_base;
        return std::min(std::max(t_base, 2.20f), t_base + dyn_t_slope * static_cast<float>(24 - empties));
    }

    float neural_scale(uint16_t leaf_sigma, int ply) const noexcept {
        if (leaf_sigma == 0) return 1.0f;
        const int p = std::clamp(ply, 0, 60);
        return std::clamp(static_cast<float>(leaf_sigma) * inv_mean_leaf_sigma_ply_[p], 0.85f, 1.60f);
    }

    int calc_margin(const MpcEntry& e, float t_base, int ply, int empties,
                    uint16_t leaf_sigma, bool dyn_t,
                    float dyn_t_slope = 0.05f) const noexcept {
        const float t_eff = effective_t(t_base, empties, dyn_t, dyn_t_slope);
        const float scale = neural_scale(leaf_sigma, ply);
        return static_cast<int>(std::ceil(t_eff * e.sigma * scale));
    }

    int calc_eg_margin(const MpcEntry& e, float eg_t, int ply,
                       uint16_t leaf_sigma = 0, float sigma_mult = 1.0f) const noexcept {
        float scale = 1.0f;
        if (leaf_sigma > 0) {
            const int p = std::clamp(ply, 0, 60);
            scale = std::clamp(static_cast<float>(leaf_sigma) * inv_mean_leaf_sigma_ply_[p], 0.90f, 1.25f);
        }
        return static_cast<int>(std::ceil(eg_t * scale * sigma_mult * e.sigma));
    }

    bool has_eofm_fg() const noexcept { return !eofm_fg_rows_.empty(); }
    const std::vector<EofmFgCsvRow>& eofm_fg_rows() const noexcept { return eofm_fg_rows_; }

    bool has_ua_mid() const noexcept { return ua_mid_.valid; }
    bool has_ua_eg() const noexcept  { return ua_eg_.valid; }
    bool has_ua(bool is_eg) const noexcept { return is_eg ? ua_eg_.valid : ua_mid_.valid; }
    float ua_min_scale(bool is_eg) const noexcept {
        const auto& p = is_eg ? ua_eg_ : ua_mid_;
        return p.valid ? p.scale_min : 1.0f;
    }
    const UaMpcParams& ua_mid() const noexcept { return ua_mid_; }
    const UaMpcParams& ua_eg() const noexcept  { return ua_eg_; }
    void set_ua_mid(const UaMpcParams& p) noexcept {
        ua_mid_ = p;
        rebuild_ua_scaled(ua_mid_, ua_mid_scaled_);
    }
    void set_ua_eg(const UaMpcParams& p) noexcept {
        ua_eg_ = p;
        rebuild_ua_scaled(ua_eg_, ua_eg_scaled_);
    }

    float calc_ua_scale(bool is_eg, uint64_t P, uint64_t O,
                        int mob_p, int mob_o, int empties,
                        int static_sc128, float strength) const noexcept {
        const auto& p = is_eg ? ua_eg_ : ua_mid_;
        if (!p.valid || strength <= 0.0f) return 1.0f;
        const auto& ws = is_eg ? ua_eg_scaled_ : ua_mid_scaled_;

        const uint64_t occ = P | O;
        const uint64_t emp = ~occ;
        const int emp_edge = __builtin_popcountll(emp & 0xFF818181818181FFULL);

        const uint64_t ec   = emp & 0x8100000000000081ULL;
        const uint64_t ec_t = (ec >> 56) + (ec & 0xFFULL);
        const int emp_corners = static_cast<int>((ec_t & 3ULL) + (ec_t >> 7));

        const uint64_t x_mask = ((ec << 9) & (1ULL << 9))
                              | ((ec << 7) & (1ULL << 14))
                              | ((ec >> 7) & (1ULL << 49))
                              | ((ec >> 9) & (1ULL << 54));
        const uint64_t c_mask = ((ec & 0x0101010101010101ULL) << 1)
                              | ((ec & 0x8080808080808080ULL) >> 1)
                              | (ec << 8)
                              | (ec >> 8);
        const int x_tens  = __builtin_popcountll(occ & x_mask);
        const int c_tens  = __builtin_popcountll(occ & c_mask);

        uint64_t q = emp ^ (emp >> 8);
        q ^= (q >> 16);
        q ^= (q >> 2);
        q ^= (q >> 1);
        const uint64_t q_bits = q & 0x0000001100000011ULL;
        const int odd_q = static_cast<int>(((q_bits * 0x0000001100000011ULL) >> 36) & 7ULL);

        const int mob_diff = std::abs(mob_p - mob_o);
        const int abs_ev_i = std::min(std::abs(static_sc128), 3072);
        const int emp_c    = std::clamp(empties, 0, 40);

        const float a0 = ws[0] + ws[1] * static_cast<float>(emp_edge)
                               + ws[2] * static_cast<float>(mob_p);
        const float a1 = ws[3] * static_cast<float>(mob_o)
                       + ws[4] * static_cast<float>(mob_diff)
                       + ws[5] * static_cast<float>(emp_corners);
        const float a2 = ws[6] * static_cast<float>(x_tens)
                       + ws[7] * static_cast<float>(c_tens)
                       + ws[8] * static_cast<float>(odd_q);
        const float a3 = ws[9] * static_cast<float>(abs_ev_i)
                       + ws[10] * static_cast<float>(emp_c);
        const float s = (a0 + a1) + (a2 + a3);
        const float scaled = std::clamp(strength * s, -1.5f, 1.5f);
        return std::clamp(fast_exp_ua(scaled), p.scale_min, p.scale_max);
    }

    [[gnu::always_inline]]
    static inline int predict_score(const MpcEntry& e, int shallow_score) noexcept {
        if (e.a == 1.0f && e.b == 0.0f) return shallow_score;
        return static_cast<int>(std::lround(e.a * static_cast<float>(shallow_score) + e.b));
    }

private:
    static constexpr float calc_inv_a(float a) noexcept {
        return (a == 1.0f) ? 1.0f : (1.0f / a);
    }

    void rebuild_luts() noexcept {
        for (int p = 0; p <= 60; ++p) {
            const int pb = std::clamp(p / 10, 0, kNumBuckets - 1);
            const float mean_s = (mean_leaf_sigma_[pb] > 1.0f) ? mean_leaf_sigma_[pb] : 640.0f;
            inv_mean_leaf_sigma_ply_[p] = 1.0f / mean_s;
            for (int d = 0; d <= kMaxDepth; ++d) {
                if (has_param_mid_) {
                    mid_sigma_lut_[p][d]     = eval_param_mid_units(param_mid_, p, d, eg_d2_shallow_depth(d));
                    mid_sigma_ds0_lut_[p][d] = eval_param_mid_units(param_mid_, p, d, 0);
                    mid_sigma_rec_lut_[p][d] = mid_sigma_lut_[p][d];
                } else {
                    mid_sigma_ds0_lut_[p][d] = entries_[pb][2].valid
                        ? std::max(64.0f, entries_[pb][2].sigma * std::sqrt(static_cast<float>(std::max(1, d)) * 0.5f))
                        : mean_leaf_sigma_[pb];
                    mid_sigma_rec_lut_[p][d] = (d >= kMinDepth && entries_[pb][d].valid)
                        ? entries_[pb][d].sigma
                        : mean_leaf_sigma_[pb];
                    mid_sigma_lut_[p][d] = mid_sigma_rec_lut_[p][d];
                }
            }
        }
    }

    static void rebuild_ua_scaled(const UaMpcParams& p, std::array<float, 12>& out) noexcept {
        static constexpr float kNorm[kUaDim] = {
            1.0f,
            1.0f / 28.0f,
            1.0f / 16.0f,
            1.0f / 16.0f,
            1.0f / 16.0f,
            1.0f / 4.0f,
            1.0f / 4.0f,
            1.0f / 8.0f,
            1.0f / 4.0f,
            1.0f / 3072.0f,
            1.0f / 40.0f
        };
        for (int k = 0; k < kUaDim; ++k) {
            out[static_cast<size_t>(k)] = 0.5f * p.w[static_cast<size_t>(k)] * kNorm[k];
        }
        out[11] = 0.0f;
    }

    std::array<std::array<MpcEntry, kMaxDepth + 1>, kNumBuckets> entries_{};
    std::array<MpcEntry, kEgMpcMaxEmpties + 1> eg_entries_{};
    std::array<float, kNumBuckets> mean_leaf_sigma_{};
    std::array<float, 61> inv_mean_leaf_sigma_ply_{};
    std::array<float, kNumBuckets> fast_gate_sigma_{};
    std::array<std::array<float, kMaxDepth + 1>, 61> mid_sigma_lut_{};
    std::array<std::array<float, kMaxDepth + 1>, 61> mid_sigma_ds0_lut_{};
    std::array<std::array<float, kMaxDepth + 1>, 61> mid_sigma_rec_lut_{};
    std::vector<EofmFgCsvRow> eofm_fg_rows_{};
    ParamMid param_mid_{};
    ParamEg  param_eg_{};
    bool     has_param_mid_ = false;
    bool     has_param_eg_  = false;
    UaMpcParams ua_mid_{{}, 0.80f, 1.50f, false};
    UaMpcParams ua_eg_{{}, 0.82f, 1.45f, false};
    std::array<float, 12> ua_mid_scaled_{};
    std::array<float, 12> ua_eg_scaled_{};
};

} // namespace p2c::search
