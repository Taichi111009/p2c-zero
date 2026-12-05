#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "core/bitboard_simd.hpp"
#include "core/board.hpp"
#include "core/types.hpp"
#include "eval/eval_common.hpp"
#include "eval/eval_interface.hpp"

namespace p2c::eval {

// -----------------------------------------------------------------------------
// E0-2: Per-ply 2-segment odd-symmetric exact integer PWL score scaling
// -----------------------------------------------------------------------------
struct alignas(64) PwlCalTable {
    static constexpr int32_t kKnot = 10 * SCORE_UNIT; // 1280 (10.0 discs)
    std::array<int32_t, 60> m1{}; // Q16 (65536 = 1.0)
    std::array<int32_t, 60> m2{}; // Q16 (65536 = 1.0)
    bool enabled = false;

    PwlCalTable() noexcept {
        m1.fill(65536);
        m2.fill(65536);
    }

    bool load_csv(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) return false;

        PwlCalTable tmp;
        std::string line;
        int parsed = 0;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            size_t pos = 0;
            while (pos < line.size() && std::isspace(static_cast<unsigned char>(line[pos]))) ++pos;
            if (pos >= line.size() || line[pos] == '#') continue;
            if (!std::isdigit(static_cast<unsigned char>(line[pos]))) continue; // skip header

            for (char& ch : line) {
                if (ch == ',') ch = ' ';
            }
            std::istringstream iss(line);
            int ply = -1;
            int64_t q1 = 0, q2 = 0;
            if (!(iss >> ply >> q1 >> q2)) continue;
            if (ply < 0 || ply >= 60 || q1 <= 0 || q2 <= 0) continue;
            tmp.m1[static_cast<size_t>(ply)] = static_cast<int32_t>(std::clamp<int64_t>(q1, 1, 1 << 20));
            tmp.m2[static_cast<size_t>(ply)] = static_cast<int32_t>(std::clamp<int64_t>(q2, 1, 1 << 20));
            ++parsed;
        }
        if (parsed <= 0) return false;
        tmp.enabled = true;
        *this = tmp;
        return true;
    }

    bool save_csv(const std::string& path) const {
        std::ofstream ofs(path);
        if (!ofs) return false;
        ofs << "ply,m1_q16,m2_q16\n";
        for (int ply = 0; ply < 60; ++ply) {
            ofs << ply << ',' << m1[static_cast<size_t>(ply)] << ',' << m2[static_cast<size_t>(ply)] << '\n';
        }
        return static_cast<bool>(ofs);
    }
};

inline int32_t apply_pwl_exact(int32_t v, int ply_c, const PwlCalTable& cal) noexcept {
    if (!cal.enabled) return v;
    const size_t idx    = static_cast<size_t>(std::clamp(ply_c, 0, 59));
    const int32_t v_in  = std::clamp(v, -PwlCalTable::kKnot, PwlCalTable::kKnot);
    const int32_t v_out = v - v_in;
    const int64_t num   = static_cast<int64_t>(v_in)  * cal.m1[idx]
                        + static_cast<int64_t>(v_out) * cal.m2[idx];
    const int64_t adj   = (num >= 0) ? (num + 32768) : (num - 32768);
    return std::clamp<int32_t>(static_cast<int32_t>(adj / 65536), -SCORE_MAX, SCORE_MAX);
}

// -----------------------------------------------------------------------------
// Candidate A: FusedNTupleEval (FusedEntry16 + Rest-40 + 48-term Cross + SDOT MLP)
// - 16 pattern types, 64 instances, 410,022 base states:
//     Key-14    (idx  0..13): 91,854 states
//     Center-10 (idx 14..23): 19,683 states
//     Rest-40   (idx 24..63): 298,485 states
// - FusedEntry16 (16 EO-separated blocks): 16 * 111,537 * 16B = ~27.23 MiB
// - Rest-40 (60 plies): 60 * 298,485 * 2B = ~34.16 MiB
// - L1D-resident Cross + SDOT 32->16->2(4) MLP for all 60 plies: ~44.3 KiB
// - Supports both RAW_NTUPLE_64 linear mode (use_nonlinear = false) and full SDOT.
// -----------------------------------------------------------------------------
class FusedNTupleEval {
public:
    static constexpr bool kIncremental = true;
    static constexpr bool kHasSigma    = true;
    static constexpr bool kHasFastGate = true;
    static constexpr bool kHasRegDiff  = true;

    struct alignas(16) PatState {
        alignas(16) uint16_t idx[64]{};
        uint8_t stm = 0;
    };

    // E5-A: Pre-inverted parent base indices for depth==1 NWS:
    //   if parent stm==0: base[p] = max_idx[p] - idx_[p]
    //   if parent stm==1: base[p] = idx_[p]
    // Then for EVERY child move (regardless of stm), child's stm-adjusted effective index
    // is unconditionally: eff[p] = base[p] + delta_pow3[sq][p] + 2 * sum(delta_pow3[fsq][p])!
    struct alignas(16) PreInvertedState {
        alignas(16) uint16_t base[64]{};
    };

    static constexpr int kNumTypes       = 16;
    static constexpr int kNumPatterns    = 64;
    static constexpr int kNumKey14       = 14;
    static constexpr int kNumCenter10    = 10;
    static constexpr int kNumFused       = 24;
    static constexpr int kKey14States    = 91854;
    static constexpr int kCenter10States = 19683;
    static constexpr int kFusedStates    = 111537; // 91,854 + 19,683
    static constexpr int kRest40States   = 298485;
    static constexpr int kTotalStates    = 410022;
    static constexpr int kNumPlies       = 60;
    static constexpr int kNumEo16Blocks  = 16;

    struct alignas(16) FusedEntry16 {
        int16_t w[4];
        int8_t  h[8];
    };
    static_assert(sizeof(FusedEntry16) == 16, "FusedEntry16 must be 16 bytes");

    struct alignas(64) DenseHead {
        int32_t linear_bias[kNumPlies]{};
        int16_t beta[kNumPlies][48]{};
        int8_t  w1[kNumPlies][4 * 8 * 16]{}; // 32 -> 16 (30 KiB total)
        int32_t b1[kNumPlies][16]{};
        int8_t  w2[kNumPlies][1 * 4 * 16]{}; // 16 -> 4  (3.75 KiB total; lane0=score, lane1=sigma)
        int32_t b2[kNumPlies][4]{};
    };

    struct PatSpec {
        uint8_t  type_id     = 0;
        uint8_t  num_cells   = 0;
        uint8_t  group       = 0; // 0=Key14, 1=Center10, 2=Rest40
        uint32_t max_idx     = 0; // 3^k - 1
        uint32_t empty_idx   = 0; // (3^k - 1) / 2
        uint32_t state_count = 0; // 3^k
        uint32_t table_offset = 0; // offset inside fused (if group<2) or rest (if group==2)
        uint8_t  cells[10]{};
    };

    struct SqPatUpdate {
        uint16_t pow3   = 0;
        uint8_t  pat_id = 0;
    };

    struct TypeSymInfo {
        uint8_t  num_cells   = 0;
        uint8_t  group       = 0;
        uint32_t state_count = 0;
        uint32_t table_offset = 0;
        uint8_t  num_stab    = 0;
        uint8_t  stab_perms[8][10]{};
    };

    struct PatternTables {
        alignas(64) std::array<std::array<uint16_t, kNumPatterns>, 64> delta_pow3{};
        alignas(16) std::array<uint16_t, kNumPatterns> max_idx_arr{};
        alignas(16) std::array<uint32_t, kNumPatterns> table_offset_arr{};
        alignas(64) std::array<uint32_t, kNumFused> fused_byte_off{};
        alignas(64) std::array<uint32_t, kNumPatterns - kNumFused> rest_byte_off{};
        std::array<PatSpec, kNumPatterns>         pats{};
        std::array<TypeSymInfo, kNumTypes>        types{};
        std::array<std::array<SqPatUpdate, 20>, 64> sq_updates{};
        std::array<uint8_t, 64>                   sq_count{};
    };

    static const PatternTables& tables() {
        static const PatternTables tbl = build_tables();
        return tbl;
    }

    struct Weights {
        HugePageBuffer<FusedEntry16> fused; // kNumEo16Blocks * kFusedStates
        HugePageBuffer<int16_t>      rest;  // kNumPlies * kRest40States
        DenseHead                    head{};

        Weights() { zero_init(); }

        void zero_init() {
            fused.assign(static_cast<size_t>(kNumEo16Blocks) * kFusedStates, FusedEntry16{});
            rest.assign(static_cast<size_t>(kNumPlies) * kRest40States, int16_t{0});
            head = DenseHead{};
        }

        size_t memory_bytes() const noexcept {
            return fused.size() * sizeof(FusedEntry16)
                 + rest.size() * sizeof(int16_t)
                 + sizeof(DenseHead);
        }

        // Enforce strict D4 symmetry for every pattern type with |Stab| > 1
        // and symmetric cross/MLP channels across mirror-equivalent orbits.
        void symmetrize() {
            const auto& tbl = tables();
            std::vector<int> pow3_arr(11, 1);
            for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3;

            for (int tid = 0; tid < kNumTypes; ++tid) {
                const auto& ts = tbl.types[tid];
                if (ts.num_stab <= 1) continue;

                const int k = ts.num_cells;
                const uint32_t sc = ts.state_count;
                std::vector<uint8_t> digits(static_cast<size_t>(k), 0);

                for (uint32_t s = 0; s < sc; ++s) {
                    uint32_t tmp = s;
                    for (int i = 0; i < k; ++i) {
                        digits[i] = static_cast<uint8_t>(tmp % 3u);
                        tmp /= 3u;
                    }
                    uint32_t canon = s;
                    for (int si = 1; si < ts.num_stab; ++si) {
                        uint32_t ps = 0;
                        for (int i = 0; i < k; ++i) {
                            ps += static_cast<uint32_t>(digits[ts.stab_perms[si][i]])
                                * static_cast<uint32_t>(pow3_arr[i]);
                        }
                        if (ps < canon) canon = ps;
                    }
                    if (canon == s) continue;

                    if (ts.group < 2) {
                        for (int blk = 0; blk < kNumEo16Blocks; ++blk) {
                            const size_t base = static_cast<size_t>(blk) * kFusedStates + ts.table_offset;
                            fused[base + s] = fused[base + canon];
                        }
                    } else {
                        for (int p = 0; p < kNumPlies; ++p) {
                            const size_t base = static_cast<size_t>(p) * kRest40States + ts.table_offset;
                            rest[base + s] = rest[base + canon];
                        }
                    }
                }
            }
        }

        void randomize(uint64_t seed, bool extreme = false) {
            auto next_rng = [](uint64_t& st) -> uint64_t {
                uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                return z ^ (z >> 31);
            };
            uint64_t st = seed ^ 0xA0761D6478BD642FULL;

            const auto& tbl = tables();
            (void)tbl;

            fused.resize(static_cast<size_t>(kNumEo16Blocks) * kFusedStates);
            rest.resize(static_cast<size_t>(kNumPlies) * kRest40States);

            for (size_t i = 0; i < fused.size(); ++i) {
                auto& e = fused[i];
                for (int j = 0; j < 4; ++j) {
                    uint64_t r = next_rng(st);
                    if (extreme) {
                        e.w[j] = (r & 1ULL) ? static_cast<int16_t>(2047) : static_cast<int16_t>(-2047);
                    } else {
                        e.w[j] = static_cast<int16_t>(static_cast<int>(r % 1025ULL) - 512);
                    }
                }
                for (int j = 0; j < 8; ++j) {
                    uint64_t r = next_rng(st);
                    if (extreme) {
                        e.h[j] = (r & 1ULL) ? static_cast<int8_t>(127) : static_cast<int8_t>(-127);
                    } else {
                        e.h[j] = static_cast<int8_t>(static_cast<int>(r % 255ULL) - 127);
                    }
                }
            }

            for (size_t i = 0; i < rest.size(); ++i) {
                uint64_t r = next_rng(st);
                if (extreme) {
                    rest[i] = (r & 1ULL) ? static_cast<int16_t>(2047) : static_cast<int16_t>(-2047);
                } else {
                    rest[i] = static_cast<int16_t>(static_cast<int>(r % 1025ULL) - 512);
                }
            }

            for (int p = 0; p < kNumPlies; ++p) {
                uint64_t rb = next_rng(st);
                head.linear_bias[p] = extreme
                    ? ((rb & 1ULL) ? 2047 : -2047)
                    : static_cast<int32_t>(static_cast<int>(rb % 2049ULL) - 1024);

                for (int k = 0; k < 48; ++k) {
                    uint64_t r = next_rng(st);
                    head.beta[p][k] = extreme
                        ? ((r & 1ULL) ? static_cast<int16_t>(1023) : static_cast<int16_t>(-1023))
                        : static_cast<int16_t>(static_cast<int>(r % 2047ULL) - 1023);
                }
                for (size_t i = 0; i < sizeof(head.w1[p]); ++i) {
                    uint64_t r = next_rng(st);
                    head.w1[p][i] = extreme
                        ? ((r & 1ULL) ? static_cast<int8_t>(127) : static_cast<int8_t>(-127))
                        : static_cast<int8_t>(static_cast<int>(r % 255ULL) - 127);
                }
                for (int i = 0; i < 16; ++i) {
                    uint64_t r = next_rng(st);
                    head.b1[p][i] = extreme
                        ? ((r & 1ULL) ? 2047 : -2047)
                        : static_cast<int32_t>(static_cast<int>(r % 4097ULL) - 2048);
                }
                std::memset(head.w2[p], 0, sizeof(head.w2[p]));
                for (int o = 0; o < 2; ++o) {
                    for (int in = 0; in < 16; ++in) {
                        uint64_t r = next_rng(st);
                        const int8_t val = extreme
                            ? ((r & 1ULL) ? static_cast<int8_t>(127) : static_cast<int8_t>(-127))
                            : static_cast<int8_t>(static_cast<int>(r % 255ULL) - 127);
                        head.w2[p][sdot_weight_offset(16, o, in)] = val;
                    }
                }
                for (int o = 0; o < 2; ++o) {
                    uint64_t r = next_rng(st);
                    head.b2[p][o] = extreme
                        ? ((r & 1ULL) ? 2047 : -2047)
                        : static_cast<int32_t>(static_cast<int>(r % 4097ULL) - 2048);
                }
                head.b2[p][2] = 0;
                head.b2[p][3] = 0;
            }

            symmetrize();
        }

        bool save_p2z(const std::string& path, bool nonlinear_mode = true) const {
            const uint64_t fused_bytes = static_cast<uint64_t>(fused.size()) * sizeof(FusedEntry16);
            const uint64_t rest_bytes  = static_cast<uint64_t>(rest.size()) * sizeof(int16_t);
            const uint64_t head_bytes  = sizeof(DenseHead);
            const uint64_t payload     = fused_bytes + rest_bytes + head_bytes;

            uint64_t cksum = 0xCBF29CE484222325ULL;
            auto mix = [&](const void* ptr, size_t len) {
                const auto* p = static_cast<const uint8_t*>(ptr);
                for (size_t i = 0; i < len; ++i) {
                    cksum ^= static_cast<uint64_t>(p[i]);
                    cksum *= 0x100000001B3ULL;
                }
            };
            mix(fused.data(), fused_bytes);
            mix(rest.data(), rest_bytes);
            mix(&head, head_bytes);

            const P2zHeader hdr = make_p2z_header(1u, nonlinear_mode ? 1u : 0u, payload, cksum);
            std::ofstream ofs(path, std::ios::binary);
            if (!ofs) return false;
            ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            ofs.write(reinterpret_cast<const char*>(fused.data()), static_cast<std::streamsize>(fused_bytes));
            ofs.write(reinterpret_cast<const char*>(rest.data()), static_cast<std::streamsize>(rest_bytes));
            ofs.write(reinterpret_cast<const char*>(&head), static_cast<std::streamsize>(head_bytes));
            return static_cast<bool>(ofs);
        }

        bool load_p2z(const std::string& path, bool* out_nonlinear = nullptr) {
            std::ifstream ifs(path, std::ios::binary);
            if (!ifs) return false;

            P2zHeader hdr{};
            ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            if (!ifs) return false;

            const uint64_t fused_bytes = static_cast<uint64_t>(kNumEo16Blocks) * kFusedStates * sizeof(FusedEntry16);
            const uint64_t rest_bytes  = static_cast<uint64_t>(kNumPlies) * kRest40States * sizeof(int16_t);
            const uint64_t head_bytes  = sizeof(DenseHead);
            const uint64_t expected_payload = fused_bytes + rest_bytes + head_bytes;

            if (hdr.sub_config > 1u) return false;
            if (!validate_p2z_header(hdr, 1u, hdr.sub_config, expected_payload)) return false;

            HugePageBuffer<FusedEntry16> tmp_fused(static_cast<size_t>(kNumEo16Blocks) * kFusedStates);
            HugePageBuffer<int16_t>      tmp_rest(static_cast<size_t>(kNumPlies) * kRest40States);
            DenseHead tmp_head{};

            ifs.read(reinterpret_cast<char*>(tmp_fused.data()), static_cast<std::streamsize>(fused_bytes));
            ifs.read(reinterpret_cast<char*>(tmp_rest.data()), static_cast<std::streamsize>(rest_bytes));
            ifs.read(reinterpret_cast<char*>(&tmp_head), static_cast<std::streamsize>(head_bytes));
            if (!ifs) return false;

            uint64_t cksum = 0xCBF29CE484222325ULL;
            auto mix = [&](const void* ptr, size_t len) {
                const auto* p = static_cast<const uint8_t*>(ptr);
                for (size_t i = 0; i < len; ++i) {
                    cksum ^= static_cast<uint64_t>(p[i]);
                    cksum *= 0x100000001B3ULL;
                }
            };
            mix(tmp_fused.data(), fused_bytes);
            mix(tmp_rest.data(), rest_bytes);
            mix(&tmp_head, head_bytes);
            if (cksum != hdr.checksum_fnv1a64) return false;

            fused = std::move(tmp_fused);
            rest  = std::move(tmp_rest);
            head  = tmp_head;
            if (out_nonlinear) *out_nonlinear = (hdr.sub_config != 0u);
            return true;
        }
    };

    explicit FusedNTupleEval(std::shared_ptr<const Weights> weights = nullptr,
                             bool use_nonlinear = true)
        : weights_(weights ? std::move(weights) : default_zero_weights()),
          use_nonlinear_(use_nonlinear) {
        reset(Board::initial().P, Board::initial().O);
    }

    void set_weights(std::shared_ptr<const Weights> w) noexcept {
        weights_ = w ? std::move(w) : default_zero_weights();
    }
    const std::shared_ptr<const Weights>& weights() const noexcept { return weights_; }

    void set_use_nonlinear(bool v) noexcept { use_nonlinear_ = v; }
    bool use_nonlinear() const noexcept { return use_nonlinear_; }

    void set_pwl(const PwlCalTable& cal) noexcept { pwl_ = cal; }
    bool load_pwl_csv(const std::string& path) { return pwl_.load_csv(path); }
    const PwlCalTable& pwl() const noexcept { return pwl_; }

    // EvaluatorConcept incremental hooks (absolute-color encoding + 1-sub PTM)
    void reset(uint64_t P, uint64_t O) noexcept {
        stm_ = 0;
        compute_indices_rel(P, O, idx_);
    }

    void make_move(uint64_t, uint64_t, int sq, uint64_t flipped) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        if (stm_ == 0) {
            apply_move_neon<false>(sq, flipped);
        } else {
            apply_move_neon<true>(sq, flipped);
        }
#else
        const auto& tbl = tables();
        if (stm_ == 0) {
            // stm==0 corresponds to trit=0: empty(1)->0 (-pow3), opp(2)->0 (-2*pow3)
            const uint8_t sc = tbl.sq_count[sq];
            const auto& su   = tbl.sq_updates[sq];
            for (uint8_t i = 0; i < sc; ++i) {
                idx_[su[i].pat_id] = static_cast<uint16_t>(idx_[su[i].pat_id] - su[i].pow3);
            }
            uint64_t f = flipped;
            while (f) {
                int fsq = bb::ctz(f);
                f &= (f - 1);
                const uint8_t fc = tbl.sq_count[fsq];
                const auto& fu   = tbl.sq_updates[fsq];
                for (uint8_t i = 0; i < fc; ++i) {
                    idx_[fu[i].pat_id] = static_cast<uint16_t>(idx_[fu[i].pat_id] - 2u * fu[i].pow3);
                }
            }
        } else {
            // stm==1 corresponds to trit=2: empty(1)->2 (+pow3), opp(0)->2 (+2*pow3)
            const uint8_t sc = tbl.sq_count[sq];
            const auto& su   = tbl.sq_updates[sq];
            for (uint8_t i = 0; i < sc; ++i) {
                idx_[su[i].pat_id] = static_cast<uint16_t>(idx_[su[i].pat_id] + su[i].pow3);
            }
            uint64_t f = flipped;
            while (f) {
                int fsq = bb::ctz(f);
                f &= (f - 1);
                const uint8_t fc = tbl.sq_count[fsq];
                const auto& fu   = tbl.sq_updates[fsq];
                for (uint8_t i = 0; i < fc; ++i) {
                    idx_[fu[i].pat_id] = static_cast<uint16_t>(idx_[fu[i].pat_id] + 2u * fu[i].pow3);
                }
            }
        }
#endif
        stm_ ^= 1u;
    }

    void unmake_move(uint64_t, uint64_t, int sq, uint64_t flipped) noexcept {
        stm_ ^= 1u;
#if defined(__ARM_NEON) || defined(__aarch64__)
        if (stm_ == 0) {
            apply_move_neon<true>(sq, flipped);
        } else {
            apply_move_neon<false>(sq, flipped);
        }
#else
        const auto& tbl = tables();
        if (stm_ == 0) {
            const uint8_t sc = tbl.sq_count[sq];
            const auto& su   = tbl.sq_updates[sq];
            for (uint8_t i = 0; i < sc; ++i) {
                idx_[su[i].pat_id] = static_cast<uint16_t>(idx_[su[i].pat_id] + su[i].pow3);
            }
            uint64_t f = flipped;
            while (f) {
                int fsq = bb::ctz(f);
                f &= (f - 1);
                const uint8_t fc = tbl.sq_count[fsq];
                const auto& fu   = tbl.sq_updates[fsq];
                for (uint8_t i = 0; i < fc; ++i) {
                    idx_[fu[i].pat_id] = static_cast<uint16_t>(idx_[fu[i].pat_id] + 2u * fu[i].pow3);
                }
            }
        } else {
            const uint8_t sc = tbl.sq_count[sq];
            const auto& su   = tbl.sq_updates[sq];
            for (uint8_t i = 0; i < sc; ++i) {
                idx_[su[i].pat_id] = static_cast<uint16_t>(idx_[su[i].pat_id] - su[i].pow3);
            }
            uint64_t f = flipped;
            while (f) {
                int fsq = bb::ctz(f);
                f &= (f - 1);
                const uint8_t fc = tbl.sq_count[fsq];
                const auto& fu   = tbl.sq_updates[fsq];
                for (uint8_t i = 0; i < fc; ++i) {
                    idx_[fu[i].pat_id] = static_cast<uint16_t>(idx_[fu[i].pat_id] - 2u * fu[i].pow3);
                }
            }
        }
#endif
    }

    void make_pass() noexcept { stm_ ^= 1u; }
    void unmake_pass() noexcept { stm_ ^= 1u; }

    void snapshot_state(PatState& st) const noexcept {
        std::memcpy(st.idx, idx_, sizeof(idx_));
        st.stm = stm_;
    }

    EvalOutput evaluate(uint64_t P, uint64_t O, int ply) const noexcept {
        return evaluate_with_indices_neon(P, O, ply, idx_, stm_, false, 0ULL);
    }

    EvalOutput evaluate_with_moves(uint64_t P, uint64_t O, int ply, uint64_t mP) const noexcept {
        return evaluate_with_indices_neon(P, O, ply, idx_, stm_, true, mP);
    }

    EvalOutput evaluate_lazy_with_moves(uint64_t P, uint64_t O, int ply, uint64_t mP,
                                        int alpha, int beta, int margin,
                                        bool& out_lazy_hit) const noexcept {
        return evaluate_lazy_with_indices_neon(P, O, ply, idx_, stm_, alpha, beta, margin,
                                               out_lazy_hit, true, mP);
    }

    // E5-1: Zero-unmake child evaluation from parent PatState (for depth==1 NWS hot path)
    EvalOutput evaluate_child_from_state(const PatState& parent, int sq, uint64_t flipped,
                                         uint64_t cP, uint64_t cO, int child_ply,
                                         int alpha, int beta, int fg_margin,
                                         bool use_fg) const noexcept {
        alignas(16) uint16_t child_idx[kNumPatterns];
        apply_move_to_buf(parent.idx, parent.stm, sq, flipped, child_idx);
        const uint8_t c_stm = static_cast<uint8_t>(parent.stm ^ 1u);
        if (use_fg) {
            bool dummy_hit = false;
            return evaluate_lazy_with_indices_neon(cP, cO, child_ply, child_idx, c_stm,
                                                   alpha, beta, fg_margin, dummy_hit, false, 0ULL);
        }
        return evaluate_with_indices_neon(cP, cO, child_ply, child_idx, c_stm, false, 0ULL);
    }

    // E5-3: Zero-unmake 24-pattern Fused fast child evaluation for Move Ordering
    // (replaces evaluate_stateless: only updates 3 NEON registers [0..23], zero board scan)
    int16_t evaluate_child_fast_from_state(const PatState& parent, int sq, uint64_t flipped,
                                           int child_ply) const noexcept {
        alignas(16) uint16_t child_fused[kNumFused];
        apply_move_fused24_to_buf(parent.idx, parent.stm, sq, flipped, child_fused);
        return eval_fast_from_indices(child_ply, child_fused, static_cast<uint8_t>(parent.stm ^ 1u));
    }

    // E5-A: Pre-inverted depth==1 state preparation (once per parent node)
    void prepare_d1_state(PreInvertedState& st) const noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        if (stm_ == 0) {
            const uint16_t* mp = tables().max_idx_arr.data();
            for (int k = 0; k < 8; ++k) {
                const int off = k * 8;
                vst1q_u16(st.base + off, vsubq_u16(vld1q_u16(mp + off), vld1q_u16(idx_ + off)));
            }
        } else {
            for (int k = 0; k < 8; ++k) {
                const int off = k * 8;
                vst1q_u16(st.base + off, vld1q_u16(idx_ + off));
            }
        }
#else
        if (stm_ == 0) {
            const auto& mp = tables().max_idx_arr;
            for (int p = 0; p < kNumPatterns; ++p) {
                st.base[p] = static_cast<uint16_t>(mp[p] - idx_[p]);
            }
        } else {
            std::memcpy(st.base, idx_, sizeof(idx_));
        }
#endif
    }

    // E5-A: Zero-unmake, zero-stm-inversion child evaluation for depth==1 NWS
    // Always uses unconditional addition (eff = st.base + delta) for both stm==0 and stm==1!
    EvalOutput evaluate_d1_child(const PreInvertedState& st, int sq, uint64_t flipped,
                                 uint64_t cP, uint64_t cO, int child_ply,
                                 int alpha, int beta, int fg_margin,
                                 bool use_fg) const noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        const auto& dp3 = tables().delta_pow3;
        uint16x8_t f0 = vdupq_n_u16(0), f1 = vdupq_n_u16(0), f2 = vdupq_n_u16(0), f3 = vdupq_n_u16(0);
        uint16x8_t f4 = vdupq_n_u16(0), f5 = vdupq_n_u16(0), f6 = vdupq_n_u16(0), f7 = vdupq_n_u16(0);
        uint64_t f = flipped;
        while (f) {
            const int fsq = bb::ctz(f);
            f &= (f - 1);
            const uint16_t* fp = dp3[fsq].data();
            f0 = vaddq_u16(f0, vld1q_u16(fp + 0));
            f1 = vaddq_u16(f1, vld1q_u16(fp + 8));
            f2 = vaddq_u16(f2, vld1q_u16(fp + 16));
            f3 = vaddq_u16(f3, vld1q_u16(fp + 24));
            f4 = vaddq_u16(f4, vld1q_u16(fp + 32));
            f5 = vaddq_u16(f5, vld1q_u16(fp + 40));
            f6 = vaddq_u16(f6, vld1q_u16(fp + 48));
            f7 = vaddq_u16(f7, vld1q_u16(fp + 56));
        }
        const uint16_t* sp = dp3[sq].data();
        const uint16x8_t eff_v[8] = {
            vaddq_u16(vld1q_u16(st.base + 0),  vaddq_u16(vld1q_u16(sp + 0),  vshlq_n_u16(f0, 1))),
            vaddq_u16(vld1q_u16(st.base + 8),  vaddq_u16(vld1q_u16(sp + 8),  vshlq_n_u16(f1, 1))),
            vaddq_u16(vld1q_u16(st.base + 16), vaddq_u16(vld1q_u16(sp + 16), vshlq_n_u16(f2, 1))),
            vaddq_u16(vld1q_u16(st.base + 24), vaddq_u16(vld1q_u16(sp + 24), vshlq_n_u16(f3, 1))),
            vaddq_u16(vld1q_u16(st.base + 32), vaddq_u16(vld1q_u16(sp + 32), vshlq_n_u16(f4, 1))),
            vaddq_u16(vld1q_u16(st.base + 40), vaddq_u16(vld1q_u16(sp + 40), vshlq_n_u16(f5, 1))),
            vaddq_u16(vld1q_u16(st.base + 48), vaddq_u16(vld1q_u16(sp + 48), vshlq_n_u16(f6, 1))),
            vaddq_u16(vld1q_u16(st.base + 56), vaddq_u16(vld1q_u16(sp + 56), vshlq_n_u16(f7, 1)))
        };
        if (use_fg) {
            alignas(16) uint16_t eff_buf[kNumPatterns];
            for (int k = 0; k < 8; ++k) vst1q_u16(eff_buf + k * 8, eff_v[k]);
            bool dummy_hit = false;
            return evaluate_lazy_with_indices_neon(cP, cO, child_ply, eff_buf, 0u,
                                                   alpha, beta, fg_margin, dummy_hit, false, ~0ULL);
        }
        return evaluate_with_eff_v_neon(cP, cO, child_ply, eff_v, ~0ULL);
#else
        alignas(16) uint16_t eff_buf[kNumPatterns];
        std::memcpy(eff_buf, st.base, sizeof(eff_buf));
        const auto& tbl = tables();
        const uint8_t sc = tbl.sq_count[sq];
        const auto& su   = tbl.sq_updates[sq];
        for (uint8_t i = 0; i < sc; ++i) {
            eff_buf[su[i].pat_id] = static_cast<uint16_t>(eff_buf[su[i].pat_id] + su[i].pow3);
        }
        uint64_t f = flipped;
        while (f) {
            const int fsq = bb::ctz(f);
            f &= (f - 1);
            const uint8_t fc = tbl.sq_count[fsq];
            const auto& fu   = tbl.sq_updates[fsq];
            for (uint8_t i = 0; i < fc; ++i) {
                eff_buf[fu[i].pat_id] = static_cast<uint16_t>(eff_buf[fu[i].pat_id] + 2u * fu[i].pow3);
            }
        }
        if (use_fg) {
            bool dummy_hit = false;
            return evaluate_lazy_with_indices_scalar(cP, cO, child_ply, eff_buf, 0u,
                                                     alpha, beta, fg_margin, dummy_hit);
        }
        return evaluate_with_indices_scalar(cP, cO, child_ply, eff_buf, 0u);
#endif
    }

    // E5-A: Pass evaluation at depth==1 using pre-inverted parent state (zero make/unmake pass)
    EvalOutput evaluate_d1_pass(const PreInvertedState& st, uint64_t opp_P, uint64_t opp_O,
                                int ply, uint64_t opp_moves) const noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        const uint16x8_t eff_v[8] = {
            vld1q_u16(st.base + 0),  vld1q_u16(st.base + 8),
            vld1q_u16(st.base + 16), vld1q_u16(st.base + 24),
            vld1q_u16(st.base + 32), vld1q_u16(st.base + 40),
            vld1q_u16(st.base + 48), vld1q_u16(st.base + 56)
        };
        return evaluate_with_eff_v_neon(opp_P, opp_O, ply, eff_v, opp_moves);
#else
        (void)opp_moves;
        return evaluate_with_indices_scalar(opp_P, opp_O, ply, st.base, 0u);
#endif
    }

    // E5-A: Ultra-fast Key-14 (14 patterns, 2 NEON regs) delta move-ordering eval (zero unmake)
    int16_t eval_key14_delta_neon(int sq, uint64_t flipped, int child_ply) const noexcept {
        const auto& tbl    = tables();
        const int ply_c    = std::clamp(child_ply, 0, kNumPlies - 1);
        const int eo16_blk = (ply_c / 8) * 2 + (ply_c & 1);
        const int sub      = (ply_c / 2) & 3;
        const auto* fbase  = reinterpret_cast<const uint8_t*>(
            weights_->fused.data() + static_cast<size_t>(eo16_blk) * kFusedStates
        );

        alignas(16) uint16_t eff16[16];
#if defined(__ARM_NEON) || defined(__aarch64__)
        const auto& dp3 = tbl.delta_pow3;
        uint16x8_t f0 = vdupq_n_u16(0), f1 = vdupq_n_u16(0);
        uint64_t f = flipped;
        while (f) {
            const int fsq = bb::ctz(f);
            f &= (f - 1);
            const uint16_t* fp = dp3[fsq].data();
            f0 = vaddq_u16(f0, vld1q_u16(fp + 0));
            f1 = vaddq_u16(f1, vld1q_u16(fp + 8));
        }
        const uint16_t* sp = dp3[sq].data();
        const uint16x8_t d0 = vaddq_u16(vld1q_u16(sp + 0), vshlq_n_u16(f0, 1));
        const uint16x8_t d1 = vaddq_u16(vld1q_u16(sp + 8), vshlq_n_u16(f1, 1));
        uint16x8_t b0 = vld1q_u16(idx_ + 0);
        uint16x8_t b1 = vld1q_u16(idx_ + 8);
        if (stm_ == 0) {
            const uint16_t* mp = tbl.max_idx_arr.data();
            b0 = vsubq_u16(vld1q_u16(mp + 0), b0);
            b1 = vsubq_u16(vld1q_u16(mp + 8), b1);
        }
        vst1q_u16(eff16 + 0, vaddq_u16(b0, d0));
        vst1q_u16(eff16 + 8, vaddq_u16(b1, d1));
#else
        const auto& dp3 = tbl.delta_pow3;
        for (int p = 0; p < kNumKey14; ++p) {
            uint16_t base = (stm_ == 0) ? static_cast<uint16_t>(tbl.max_idx_arr[p] - idx_[p]) : idx_[p];
            uint16_t d = dp3[sq][p];
            uint64_t f = flipped;
            while (f) {
                const int fsq = bb::ctz(f);
                f &= (f - 1);
                d = static_cast<uint16_t>(d + 2u * dp3[fsq][p]);
            }
            eff16[p] = static_cast<uint16_t>(base + d);
        }
#endif
        const uint32_t* fbo = tbl.fused_byte_off.data();
        uint32_t offs[kNumKey14];
        for (int p = 0; p < kNumKey14; ++p) {
            offs[p] = fbo[p] + (static_cast<uint32_t>(eff16[p]) << 4);
            __builtin_prefetch(fbase + offs[p], 0, 3);
        }
        int32_t lin_sum = weights_->head.linear_bias[ply_c];
        for (int p = 0; p < kNumKey14; ++p) {
            const auto* e = reinterpret_cast<const FusedEntry16*>(fbase + offs[p]);
            lin_sum += static_cast<int32_t>(e->w[sub]);
        }
        return static_cast<int16_t>(std::clamp<int32_t>(asr32<4>(lin_sum), -SCORE_MAX, SCORE_MAX));
    }

    EvalOutput evaluate_stateless(uint64_t P, uint64_t O, int ply) const noexcept {
        uint16_t local_idx[kNumPatterns];
        compute_indices_rel(P, O, local_idx);
        return evaluate_with_indices_neon(P, O, ply, local_idx, 0u, false, 0ULL);
    }

    int16_t evaluate_fast_score(uint64_t, uint64_t, int ply) const noexcept {
        return eval_fast_from_indices(ply, idx_, stm_);
    }

    EvalOutput evaluate_stateless_fast(uint64_t P, uint64_t O, int ply) const noexcept {
        uint16_t local_idx[kNumFused];
        compute_fused_indices_rel(P, O, local_idx);
        return EvalOutput{eval_fast_from_indices(ply, local_idx, 0u), 0};
    }

    EvalOutput evaluate_lazy(uint64_t P, uint64_t O, int ply,
                             int alpha, int beta, int margin,
                             bool& out_lazy_hit) const noexcept {
        return evaluate_lazy_with_indices_neon(P, O, ply, idx_, stm_, alpha, beta, margin, out_lazy_hit, false, 0ULL);
    }

    EvalOutput evaluate_scalar_ref(uint64_t P, uint64_t O, int ply) const noexcept {
        return evaluate_with_indices_scalar(P, O, ply, idx_, stm_);
    }

    EvalOutput evaluate_stateless_scalar_ref(uint64_t P, uint64_t O, int ply) const noexcept {
        uint16_t local_idx[kNumPatterns];
        compute_indices_rel(P, O, local_idx);
        return evaluate_with_indices_scalar(P, O, ply, local_idx, 0u);
    }

    const uint16_t* raw_indices() const noexcept { return idx_; }
    uint8_t stm() const noexcept { return stm_; }

    static void compute_indices_rel(uint64_t P, uint64_t O, uint16_t out_idx[kNumPatterns]) noexcept {
        const auto& tbl = tables();
        uint8_t trit[64];
        for (int sq = 0; sq < 64; ++sq) {
            const uint64_t bit = 1ULL << sq;
            trit[sq] = (O & bit) ? 2u : ((P & bit) ? 0u : 1u);
        }
        for (int p = 0; p < kNumPatterns; ++p) {
            const auto& ps = tbl.pats[p];
            uint32_t idx = 0;
            uint32_t mul = 1;
            for (int i = 0; i < ps.num_cells; ++i) {
                idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                mul *= 3u;
            }
            out_idx[p] = static_cast<uint16_t>(idx);
        }
    }

    static void compute_fused_indices_rel(uint64_t P, uint64_t O, uint16_t out_idx[kNumFused]) noexcept {
        const auto& tbl = tables();
        uint8_t trit[64];
        for (int sq = 0; sq < 64; ++sq) {
            const uint64_t bit = 1ULL << sq;
            trit[sq] = (O & bit) ? 2u : ((P & bit) ? 0u : 1u);
        }
        for (int p = 0; p < kNumFused; ++p) {
            const auto& ps = tbl.pats[p];
            uint32_t idx = 0;
            uint32_t mul = 1;
            for (int i = 0; i < ps.num_cells; ++i) {
                idx += static_cast<uint32_t>(trit[ps.cells[i]]) * mul;
                mul *= 3u;
            }
            out_idx[p] = static_cast<uint16_t>(idx);
        }
    }

private:
    static std::shared_ptr<const Weights> default_zero_weights() {
        static auto z = std::make_shared<const Weights>();
        return z;
    }

#if defined(__ARM_NEON) || defined(__aarch64__)
    template <bool Add>
    void apply_move_neon(int sq, uint64_t flipped) noexcept {
        const auto& dp3 = tables().delta_pow3;
        uint16x8_t f0 = vdupq_n_u16(0), f1 = vdupq_n_u16(0), f2 = vdupq_n_u16(0), f3 = vdupq_n_u16(0);
        uint16x8_t f4 = vdupq_n_u16(0), f5 = vdupq_n_u16(0), f6 = vdupq_n_u16(0), f7 = vdupq_n_u16(0);
        uint64_t f = flipped;
        while (f) {
            const int fsq = bb::ctz(f);
            f &= (f - 1);
            const uint16_t* fp = dp3[fsq].data();
            f0 = vaddq_u16(f0, vld1q_u16(fp + 0));
            f1 = vaddq_u16(f1, vld1q_u16(fp + 8));
            f2 = vaddq_u16(f2, vld1q_u16(fp + 16));
            f3 = vaddq_u16(f3, vld1q_u16(fp + 24));
            f4 = vaddq_u16(f4, vld1q_u16(fp + 32));
            f5 = vaddq_u16(f5, vld1q_u16(fp + 40));
            f6 = vaddq_u16(f6, vld1q_u16(fp + 48));
            f7 = vaddq_u16(f7, vld1q_u16(fp + 56));
        }

        const uint16_t* sp = dp3[sq].data();
        const uint16x8_t d0 = vaddq_u16(vld1q_u16(sp + 0),  vshlq_n_u16(f0, 1));
        const uint16x8_t d1 = vaddq_u16(vld1q_u16(sp + 8),  vshlq_n_u16(f1, 1));
        const uint16x8_t d2 = vaddq_u16(vld1q_u16(sp + 16), vshlq_n_u16(f2, 1));
        const uint16x8_t d3 = vaddq_u16(vld1q_u16(sp + 24), vshlq_n_u16(f3, 1));
        const uint16x8_t d4 = vaddq_u16(vld1q_u16(sp + 32), vshlq_n_u16(f4, 1));
        const uint16x8_t d5 = vaddq_u16(vld1q_u16(sp + 40), vshlq_n_u16(f5, 1));
        const uint16x8_t d6 = vaddq_u16(vld1q_u16(sp + 48), vshlq_n_u16(f6, 1));
        const uint16x8_t d7 = vaddq_u16(vld1q_u16(sp + 56), vshlq_n_u16(f7, 1));

        uint16x8_t v0 = vld1q_u16(idx_ + 0),  v1 = vld1q_u16(idx_ + 8);
        uint16x8_t v2 = vld1q_u16(idx_ + 16), v3 = vld1q_u16(idx_ + 24);
        uint16x8_t v4 = vld1q_u16(idx_ + 32), v5 = vld1q_u16(idx_ + 40);
        uint16x8_t v6 = vld1q_u16(idx_ + 48), v7 = vld1q_u16(idx_ + 56);

        if constexpr (Add) {
            v0 = vaddq_u16(v0, d0); v1 = vaddq_u16(v1, d1);
            v2 = vaddq_u16(v2, d2); v3 = vaddq_u16(v3, d3);
            v4 = vaddq_u16(v4, d4); v5 = vaddq_u16(v5, d5);
            v6 = vaddq_u16(v6, d6); v7 = vaddq_u16(v7, d7);
        } else {
            v0 = vsubq_u16(v0, d0); v1 = vsubq_u16(v1, d1);
            v2 = vsubq_u16(v2, d2); v3 = vsubq_u16(v3, d3);
            v4 = vsubq_u16(v4, d4); v5 = vsubq_u16(v5, d5);
            v6 = vsubq_u16(v6, d6); v7 = vsubq_u16(v7, d7);
        }

        vst1q_u16(idx_ + 0,  v0); vst1q_u16(idx_ + 8,  v1);
        vst1q_u16(idx_ + 16, v2); vst1q_u16(idx_ + 24, v3);
        vst1q_u16(idx_ + 32, v4); vst1q_u16(idx_ + 40, v5);
        vst1q_u16(idx_ + 48, v6); vst1q_u16(idx_ + 56, v7);
    }

    template <bool Add>
    static void apply_move_to_buf_neon(const uint16_t src_idx[kNumPatterns],
                                       int sq, uint64_t flipped,
                                       uint16_t dst_idx[kNumPatterns]) noexcept {
        const auto& dp3 = tables().delta_pow3;
        uint16x8_t f0 = vdupq_n_u16(0), f1 = vdupq_n_u16(0), f2 = vdupq_n_u16(0), f3 = vdupq_n_u16(0);
        uint16x8_t f4 = vdupq_n_u16(0), f5 = vdupq_n_u16(0), f6 = vdupq_n_u16(0), f7 = vdupq_n_u16(0);
        uint64_t f = flipped;
        while (f) {
            const int fsq = bb::ctz(f);
            f &= (f - 1);
            const uint16_t* fp = dp3[fsq].data();
            f0 = vaddq_u16(f0, vld1q_u16(fp + 0));
            f1 = vaddq_u16(f1, vld1q_u16(fp + 8));
            f2 = vaddq_u16(f2, vld1q_u16(fp + 16));
            f3 = vaddq_u16(f3, vld1q_u16(fp + 24));
            f4 = vaddq_u16(f4, vld1q_u16(fp + 32));
            f5 = vaddq_u16(f5, vld1q_u16(fp + 40));
            f6 = vaddq_u16(f6, vld1q_u16(fp + 48));
            f7 = vaddq_u16(f7, vld1q_u16(fp + 56));
        }

        const uint16_t* sp = dp3[sq].data();
        const uint16x8_t d0 = vaddq_u16(vld1q_u16(sp + 0),  vshlq_n_u16(f0, 1));
        const uint16x8_t d1 = vaddq_u16(vld1q_u16(sp + 8),  vshlq_n_u16(f1, 1));
        const uint16x8_t d2 = vaddq_u16(vld1q_u16(sp + 16), vshlq_n_u16(f2, 1));
        const uint16x8_t d3 = vaddq_u16(vld1q_u16(sp + 24), vshlq_n_u16(f3, 1));
        const uint16x8_t d4 = vaddq_u16(vld1q_u16(sp + 32), vshlq_n_u16(f4, 1));
        const uint16x8_t d5 = vaddq_u16(vld1q_u16(sp + 40), vshlq_n_u16(f5, 1));
        const uint16x8_t d6 = vaddq_u16(vld1q_u16(sp + 48), vshlq_n_u16(f6, 1));
        const uint16x8_t d7 = vaddq_u16(vld1q_u16(sp + 56), vshlq_n_u16(f7, 1));

        const uint16x8_t v0 = vld1q_u16(src_idx + 0),  v1 = vld1q_u16(src_idx + 8);
        const uint16x8_t v2 = vld1q_u16(src_idx + 16), v3 = vld1q_u16(src_idx + 24);
        const uint16x8_t v4 = vld1q_u16(src_idx + 32), v5 = vld1q_u16(src_idx + 40);
        const uint16x8_t v6 = vld1q_u16(src_idx + 48), v7 = vld1q_u16(src_idx + 56);

        if constexpr (Add) {
            vst1q_u16(dst_idx + 0,  vaddq_u16(v0, d0)); vst1q_u16(dst_idx + 8,  vaddq_u16(v1, d1));
            vst1q_u16(dst_idx + 16, vaddq_u16(v2, d2)); vst1q_u16(dst_idx + 24, vaddq_u16(v3, d3));
            vst1q_u16(dst_idx + 32, vaddq_u16(v4, d4)); vst1q_u16(dst_idx + 40, vaddq_u16(v5, d5));
            vst1q_u16(dst_idx + 48, vaddq_u16(v6, d6)); vst1q_u16(dst_idx + 56, vaddq_u16(v7, d7));
        } else {
            vst1q_u16(dst_idx + 0,  vsubq_u16(v0, d0)); vst1q_u16(dst_idx + 8,  vsubq_u16(v1, d1));
            vst1q_u16(dst_idx + 16, vsubq_u16(v2, d2)); vst1q_u16(dst_idx + 24, vsubq_u16(v3, d3));
            vst1q_u16(dst_idx + 32, vsubq_u16(v4, d4)); vst1q_u16(dst_idx + 40, vsubq_u16(v5, d5));
            vst1q_u16(dst_idx + 48, vsubq_u16(v6, d6)); vst1q_u16(dst_idx + 56, vsubq_u16(v7, d7));
        }
    }

    template <bool Add>
    static void apply_move_fused24_to_buf_neon(const uint16_t src_idx[kNumPatterns],
                                               int sq, uint64_t flipped,
                                               uint16_t dst_idx[kNumFused]) noexcept {
        const auto& dp3 = tables().delta_pow3;
        uint16x8_t f0 = vdupq_n_u16(0), f1 = vdupq_n_u16(0), f2 = vdupq_n_u16(0);
        uint64_t f = flipped;
        while (f) {
            const int fsq = bb::ctz(f);
            f &= (f - 1);
            const uint16_t* fp = dp3[fsq].data();
            f0 = vaddq_u16(f0, vld1q_u16(fp + 0));
            f1 = vaddq_u16(f1, vld1q_u16(fp + 8));
            f2 = vaddq_u16(f2, vld1q_u16(fp + 16));
        }
        const uint16_t* sp = dp3[sq].data();
        const uint16x8_t d0 = vaddq_u16(vld1q_u16(sp + 0),  vshlq_n_u16(f0, 1));
        const uint16x8_t d1 = vaddq_u16(vld1q_u16(sp + 8),  vshlq_n_u16(f1, 1));
        const uint16x8_t d2 = vaddq_u16(vld1q_u16(sp + 16), vshlq_n_u16(f2, 1));
        const uint16x8_t v0 = vld1q_u16(src_idx + 0);
        const uint16x8_t v1 = vld1q_u16(src_idx + 8);
        const uint16x8_t v2 = vld1q_u16(src_idx + 16);
        if constexpr (Add) {
            vst1q_u16(dst_idx + 0,  vaddq_u16(v0, d0));
            vst1q_u16(dst_idx + 8,  vaddq_u16(v1, d1));
            vst1q_u16(dst_idx + 16, vaddq_u16(v2, d2));
        } else {
            vst1q_u16(dst_idx + 0,  vsubq_u16(v0, d0));
            vst1q_u16(dst_idx + 8,  vsubq_u16(v1, d1));
            vst1q_u16(dst_idx + 16, vsubq_u16(v2, d2));
        }
    }
#endif

    static void apply_move_to_buf(const uint16_t src_idx[kNumPatterns], uint8_t stm,
                                  int sq, uint64_t flipped,
                                  uint16_t dst_idx[kNumPatterns]) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        if (stm == 0) apply_move_to_buf_neon<false>(src_idx, sq, flipped, dst_idx);
        else          apply_move_to_buf_neon<true>(src_idx, sq, flipped, dst_idx);
#else
        std::memcpy(dst_idx, src_idx, sizeof(uint16_t) * kNumPatterns);
        const auto& tbl = tables();
        const uint8_t sc = tbl.sq_count[sq];
        const auto& su   = tbl.sq_updates[sq];
        if (stm == 0) {
            for (uint8_t i = 0; i < sc; ++i)
                dst_idx[su[i].pat_id] = static_cast<uint16_t>(dst_idx[su[i].pat_id] - su[i].pow3);
            uint64_t f = flipped;
            while (f) {
                const int fsq = bb::ctz(f);
                f &= (f - 1);
                const uint8_t fc = tbl.sq_count[fsq];
                const auto& fu   = tbl.sq_updates[fsq];
                for (uint8_t i = 0; i < fc; ++i)
                    dst_idx[fu[i].pat_id] = static_cast<uint16_t>(dst_idx[fu[i].pat_id] - 2u * fu[i].pow3);
            }
        } else {
            for (uint8_t i = 0; i < sc; ++i)
                dst_idx[su[i].pat_id] = static_cast<uint16_t>(dst_idx[su[i].pat_id] + su[i].pow3);
            uint64_t f = flipped;
            while (f) {
                const int fsq = bb::ctz(f);
                f &= (f - 1);
                const uint8_t fc = tbl.sq_count[fsq];
                const auto& fu   = tbl.sq_updates[fsq];
                for (uint8_t i = 0; i < fc; ++i)
                    dst_idx[fu[i].pat_id] = static_cast<uint16_t>(dst_idx[fu[i].pat_id] + 2u * fu[i].pow3);
            }
        }
#endif
    }

    static void apply_move_fused24_to_buf(const uint16_t src_idx[kNumPatterns], uint8_t stm,
                                          int sq, uint64_t flipped,
                                          uint16_t dst_idx[kNumFused]) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        if (stm == 0) apply_move_fused24_to_buf_neon<false>(src_idx, sq, flipped, dst_idx);
        else          apply_move_fused24_to_buf_neon<true>(src_idx, sq, flipped, dst_idx);
#else
        std::memcpy(dst_idx, src_idx, sizeof(uint16_t) * kNumFused);
        const auto& dp3 = tables().delta_pow3;
        if (stm == 0) {
            for (int p = 0; p < kNumFused; ++p)
                dst_idx[p] = static_cast<uint16_t>(dst_idx[p] - dp3[sq][p]);
            uint64_t f = flipped;
            while (f) {
                const int fsq = bb::ctz(f);
                f &= (f - 1);
                for (int p = 0; p < kNumFused; ++p)
                    dst_idx[p] = static_cast<uint16_t>(dst_idx[p] - 2u * dp3[fsq][p]);
            }
        } else {
            for (int p = 0; p < kNumFused; ++p)
                dst_idx[p] = static_cast<uint16_t>(dst_idx[p] + dp3[sq][p]);
            uint64_t f = flipped;
            while (f) {
                const int fsq = bb::ctz(f);
                f &= (f - 1);
                for (int p = 0; p < kNumFused; ++p)
                    dst_idx[p] = static_cast<uint16_t>(dst_idx[p] + 2u * dp3[fsq][p]);
            }
        }
#endif
    }

    int16_t eval_fast_from_indices(int ply, const uint16_t pat_idx[kNumFused], uint8_t stm) const noexcept {
        const auto& tbl = tables();
        const int ply_c    = std::clamp(ply, 0, kNumPlies - 1);
        const int eo16_blk = (ply_c / 8) * 2 + (ply_c & 1);
        const int sub      = (ply_c / 2) & 3;
        const FusedEntry16* fused_blk = weights_->fused.data()
                                      + static_cast<size_t>(eo16_blk) * kFusedStates;

        uint32_t eff_idx[kNumFused];
        for (int p = 0; p < kNumFused; ++p) {
            const auto& ps   = tbl.pats[p];
            const uint32_t i = stm ? (ps.max_idx - pat_idx[p]) : pat_idx[p];
            const uint32_t off = ps.table_offset + i;
            eff_idx[p] = off;
            __builtin_prefetch(fused_blk + off, 0, 3);
        }

        int32_t lin_sum = weights_->head.linear_bias[ply_c];
        for (int p = 0; p < kNumFused; ++p) {
            lin_sum += static_cast<int32_t>(fused_blk[eff_idx[p]].w[sub]);
        }
        const int32_t sc = apply_pwl_exact(
            std::clamp<int32_t>(asr32<4>(lin_sum), -SCORE_MAX, SCORE_MAX), ply_c, pwl_
        );
        return static_cast<int16_t>(sc);
    }

#if defined(__ARM_NEON) || defined(__aarch64__)
    EvalOutput finish_eval_neon(uint64_t P, uint64_t O, int ply_c, int32_t lin_sum,
                                int16x8_t g0, int16x8_t g1, int16x8_t g2, int16x8_t g3,
                                uint64_t mP_known) const noexcept {
        const int16x8_t zero16 = vdupq_n_s16(0);
        const int16x8_t c127   = vdupq_n_s16(127);
        const int16x8_t a0 = vminq_s16(vmaxq_s16(vshrq_n_s16(g0, 2), zero16), c127);
        const int16x8_t a1 = vminq_s16(vmaxq_s16(vshrq_n_s16(g1, 1), zero16), c127);
        const int16x8_t a2 = vminq_s16(vmaxq_s16(vshrq_n_s16(g2, 4), zero16), c127);
        const int16x8_t a3 = vminq_s16(vmaxq_s16(vshrq_n_s16(g3, 3), zero16), c127);

        const int16x8_t r0 = vshrq_n_s16(vmulq_s16(a0, a0), 7);
        const int16x8_t r1 = vshrq_n_s16(vmulq_s16(a1, a1), 7);
        const int16x8_t r2 = vshrq_n_s16(vmulq_s16(a2, a2), 7);
        const int16x8_t r3 = vshrq_n_s16(vmulq_s16(a3, a3), 7);
        const int16x8_t r4 = vshrq_n_s16(vmulq_s16(a0, a1), 7);
        const int16x8_t r5 = vshrq_n_s16(vmulq_s16(a2, a3), 7);

        const int16_t* bp = weights_->head.beta[ply_c];
        int32x4_t cacc0 = vdupq_n_s32(0);
        int32x4_t cacc1 = vdupq_n_s32(0);
        auto mac8 = [&](int16x8_t r, int offset) noexcept {
            const int16x8_t b = vld1q_s16(bp + offset);
            cacc0 = vmlal_s16(cacc0, vget_low_s16(r), vget_low_s16(b));
            cacc1 = vmlal_high_s16(cacc1, r, b);
        };
        mac8(r0, 0);
        mac8(r1, 8);
        mac8(r2, 16);
        mac8(r3, 24);
        mac8(r4, 32);
        mac8(r5, 40);
        const int32_t cross_sum = vaddvq_s32(vaddq_s32(cacc0, cacc1));

        alignas(16) int8_t mlp_in[32];
        extract_mobility_features_16_neon(P, O, mlp_in, mP_known);

        const int16x8_t p01 = vshrq_n_s16(vaddq_s16(r0, r1), 1);
        const int16x8_t p23 = vshrq_n_s16(vaddq_s16(r2, r3), 1);
        vst1q_s8(mlp_in + 16, vcombine_s8(vmovn_s16(p01), vmovn_s16(p23)));

        alignas(16) int32_t h1_out[16];
        sdot_linear_neon<32, 16>(mlp_in, weights_->head.w1[ply_c], weights_->head.b1[ply_c], h1_out);

        alignas(16) int8_t h1_act[16];
        {
            auto screlu8 = [&](const int32_t* p) -> int8x8_t {
                const int16x8_t q = vcombine_s16(
                    vqmovn_s32(vshrq_n_s32(vld1q_s32(p + 0), 7)),
                    vqmovn_s32(vshrq_n_s32(vld1q_s32(p + 4), 7))
                );
                const int16x8_t u = vminq_s16(vmaxq_s16(q, zero16), c127);
                return vmovn_s16(vshrq_n_s16(vmulq_s16(u, u), 7));
            };
            vst1q_s8(h1_act, vcombine_s8(screlu8(h1_out + 0), screlu8(h1_out + 8)));
        }

        alignas(16) int32_t h2_out[4];
        sdot_linear_neon<16, 4>(h1_act, weights_->head.w2[ply_c], weights_->head.b2[ply_c], h2_out);

        int32_t total = asr32<4>(lin_sum) + asr32<7>(cross_sum) + asr32<6>(h2_out[0]);
        total = apply_pwl_exact(std::clamp<int32_t>(total, -SCORE_MAX, SCORE_MAX), ply_c, pwl_);
        return EvalOutput{static_cast<int16_t>(total), logit_to_sigma(h2_out[1])};
    }
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
    template <int Shift>
    static inline void calc_4_addrs_neon(uint16x4_t idx4, const uint32_t* byte_off_ptr,
                                         uint32_t out_off[4]) noexcept {
        const uint32x4_t bo = vaddq_u32(vshll_n_u16(idx4, Shift), vld1q_u32(byte_off_ptr));
        const uint64x2_t pairs = vreinterpretq_u64_u32(bo);
        const uint64_t p0 = vgetq_lane_u64(pairs, 0);
        const uint64_t p1 = vgetq_lane_u64(pairs, 1);
        out_off[0] = static_cast<uint32_t>(p0);
        out_off[1] = static_cast<uint32_t>(p0 >> 32);
        out_off[2] = static_cast<uint32_t>(p1);
        out_off[3] = static_cast<uint32_t>(p1 >> 32);
    }

    // E5-A: Core branchless NEON evaluator operating on pre-inverted eff_v[0..7]
    // with 4-wide USHLL+ADD.4S address gen, D=8 chunked PRFM PLDL1KEEP (MSHR-safe),
    // and zero-duplication g0/g1/g2/g3 accumulation.
    EvalOutput evaluate_with_eff_v_neon(uint64_t P, uint64_t O, int ply,
                                        const uint16x8_t eff_v[8],
                                        uint64_t mP_known) const noexcept {
        const auto& tbl    = tables();
        const int ply_c    = std::clamp(ply, 0, kNumPlies - 1);
        const int eo16_blk = (ply_c / 8) * 2 + (ply_c & 1);
        const int sub      = (ply_c / 2) & 3;

        const auto* fbase = reinterpret_cast<const uint8_t*>(
            weights_->fused.data() + static_cast<size_t>(eo16_blk) * kFusedStates
        );
        const auto* rbase = reinterpret_cast<const uint8_t*>(
            weights_->rest.data() + static_cast<size_t>(ply_c) * kRest40States
        );
        const uint32_t* fbo = tbl.fused_byte_off.data();
        const uint32_t* rbo = tbl.rest_byte_off.data();

        auto get_half = [&](int blk4) -> uint16x4_t {
            const uint16x8_t v = eff_v[blk4 >> 1];
            return (blk4 & 1) ? vget_high_u16(v) : vget_low_u16(v);
        };

        // 3-slot ring buffer of 4-pattern byte offsets for D=8 (2-block ahead) PRFM
        uint32_t bo_ring[3][4];
        auto prfm_fused_blk = [&](int blk4) {
            uint32_t* dst = bo_ring[blk4 % 3];
            calc_4_addrs_neon<4>(get_half(blk4), fbo + blk4 * 4, dst);
            __builtin_prefetch(fbase + dst[0], 0, 3);
            __builtin_prefetch(fbase + dst[1], 0, 3);
            __builtin_prefetch(fbase + dst[2], 0, 3);
            __builtin_prefetch(fbase + dst[3], 0, 3);
        };
        auto prfm_rest_blk = [&](int blk4) {
            uint32_t* dst = bo_ring[blk4 % 3];
            calc_4_addrs_neon<1>(get_half(blk4), rbo + (blk4 - 6) * 4, dst);
            __builtin_prefetch(rbase + dst[0], 0, 3);
            __builtin_prefetch(rbase + dst[1], 0, 3);
            __builtin_prefetch(rbase + dst[2], 0, 3);
            __builtin_prefetch(rbase + dst[3], 0, 3);
        };

        // Prologue: prefetch first 8 patterns (blocks 0 and 1)
        prfm_fused_blk(0);
        prfm_fused_blk(1);

        int32_t lin_sum = weights_->head.linear_bias[ply_c];

        if (!use_nonlinear_) {
            for (int blk = 0; blk < 6; ++blk) {
                if (blk + 2 < 6) prfm_fused_blk(blk + 2);
                else             prfm_rest_blk(blk + 2);
                const uint32_t* cur = bo_ring[blk % 3];
                lin_sum += static_cast<int32_t>(reinterpret_cast<const FusedEntry16*>(fbase + cur[0])->w[sub]);
                lin_sum += static_cast<int32_t>(reinterpret_cast<const FusedEntry16*>(fbase + cur[1])->w[sub]);
                lin_sum += static_cast<int32_t>(reinterpret_cast<const FusedEntry16*>(fbase + cur[2])->w[sub]);
                lin_sum += static_cast<int32_t>(reinterpret_cast<const FusedEntry16*>(fbase + cur[3])->w[sub]);
            }
            for (int blk = 6; blk < 16; ++blk) {
                if (blk + 2 < 16) prfm_rest_blk(blk + 2);
                const uint32_t* cur = bo_ring[blk % 3];
                lin_sum += static_cast<int32_t>(*reinterpret_cast<const int16_t*>(rbase + cur[0]));
                lin_sum += static_cast<int32_t>(*reinterpret_cast<const int16_t*>(rbase + cur[1]));
                lin_sum += static_cast<int32_t>(*reinterpret_cast<const int16_t*>(rbase + cur[2]));
                lin_sum += static_cast<int32_t>(*reinterpret_cast<const int16_t*>(rbase + cur[3]));
            }
            int32_t sc = std::clamp<int32_t>(asr32<4>(lin_sum), -SCORE_MAX, SCORE_MAX);
            sc = apply_pwl_exact(sc, ply_c, pwl_);
            return EvalOutput{static_cast<int16_t>(sc), 0};
        }

        int16x8_t g0 = vdupq_n_s16(0); // 4 edges (0..3)
        int16x8_t g1 = vdupq_n_s16(0); // 2 diags (8..9)
        int16x8_t g2 = vdupq_n_s16(0); // Remaining Key-14 (4..7, 10..13), merged with g0+g1 after loop
        int16x8_t g3 = vdupq_n_s16(0); // Global Center-10 (14..23)

        auto load_f = [&](uint32_t off) -> const FusedEntry16* {
            return reinterpret_cast<const FusedEntry16*>(fbase + off);
        };

        // Block 0 (p=0..3 -> g0 only) + PRFM block 2
        prfm_fused_blk(2);
        {
            const uint32_t* cur = bo_ring[0];
            for (int i = 0; i < 4; ++i) {
                const FusedEntry16* e = load_f(cur[i]);
                lin_sum += static_cast<int32_t>(e->w[sub]);
                g0 = vaddw_s8(g0, vld1_s8(e->h));
            }
        }
        // Block 1 (p=4..7 -> g2) + PRFM block 3
        prfm_fused_blk(3);
        {
            const uint32_t* cur = bo_ring[1];
            for (int i = 0; i < 4; ++i) {
                const FusedEntry16* e = load_f(cur[i]);
                lin_sum += static_cast<int32_t>(e->w[sub]);
                g2 = vaddw_s8(g2, vld1_s8(e->h));
            }
        }
        // Block 2 (p=8..9 -> g1 only, p=10..11 -> g2) + PRFM block 4
        prfm_fused_blk(4);
        {
            const uint32_t* cur = bo_ring[2];
            for (int i = 0; i < 2; ++i) {
                const FusedEntry16* e = load_f(cur[i]);
                lin_sum += static_cast<int32_t>(e->w[sub]);
                g1 = vaddw_s8(g1, vld1_s8(e->h));
            }
            for (int i = 2; i < 4; ++i) {
                const FusedEntry16* e = load_f(cur[i]);
                lin_sum += static_cast<int32_t>(e->w[sub]);
                g2 = vaddw_s8(g2, vld1_s8(e->h));
            }
        }
        // Block 3 (p=12..13 -> g2, p=14..15 -> g3) + PRFM block 5
        prfm_fused_blk(5);
        {
            const uint32_t* cur = bo_ring[0];
            for (int i = 0; i < 2; ++i) {
                const FusedEntry16* e = load_f(cur[i]);
                lin_sum += static_cast<int32_t>(e->w[sub]);
                g2 = vaddw_s8(g2, vld1_s8(e->h));
            }
            for (int i = 2; i < 4; ++i) {
                const FusedEntry16* e = load_f(cur[i]);
                lin_sum += static_cast<int32_t>(e->w[sub]);
                g3 = vaddw_s8(g3, vld1_s8(e->h));
            }
        }
        // Block 4 (p=16..19 -> g3) + PRFM block 6 (Rest 0..3)
        prfm_rest_blk(6);
        {
            const uint32_t* cur = bo_ring[1];
            for (int i = 0; i < 4; ++i) {
                const FusedEntry16* e = load_f(cur[i]);
                lin_sum += static_cast<int32_t>(e->w[sub]);
                g3 = vaddw_s8(g3, vld1_s8(e->h));
            }
        }
        // Block 5 (p=20..23 -> g3) + PRFM block 7 (Rest 4..7)
        prfm_rest_blk(7);
        {
            const uint32_t* cur = bo_ring[2];
            for (int i = 0; i < 4; ++i) {
                const FusedEntry16* e = load_f(cur[i]);
                lin_sum += static_cast<int32_t>(e->w[sub]);
                g3 = vaddw_s8(g3, vld1_s8(e->h));
            }
        }

        // Single-instruction merge of g0 + g1 into g2 (eliminates 6 duplicate vaddw_s8)
        g2 = vaddq_s16(g2, vaddq_s16(g0, g1));

        // Blocks 6..15: Rest-40 linear lookup with D=8 chunked PRFM
        for (int blk = 6; blk < 16; ++blk) {
            if (blk + 2 < 16) prfm_rest_blk(blk + 2);
            const uint32_t* cur = bo_ring[blk % 3];
            lin_sum += static_cast<int32_t>(*reinterpret_cast<const int16_t*>(rbase + cur[0]));
            lin_sum += static_cast<int32_t>(*reinterpret_cast<const int16_t*>(rbase + cur[1]));
            lin_sum += static_cast<int32_t>(*reinterpret_cast<const int16_t*>(rbase + cur[2]));
            lin_sum += static_cast<int32_t>(*reinterpret_cast<const int16_t*>(rbase + cur[3]));
        }

        return finish_eval_neon(P, O, ply_c, lin_sum, g0, g1, g2, g3, mP_known);
    }
#endif

    EvalOutput evaluate_with_indices_neon(uint64_t P, uint64_t O, int ply,
                                          const uint16_t pat_idx[kNumPatterns],
                                          uint8_t stm,
                                          bool has_mP, uint64_t mP_pre) const noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint16x8_t eff_v[8];
        if (stm) {
            const uint16_t* mp = tables().max_idx_arr.data();
            for (int k = 0; k < 8; ++k) {
                const int off = k * 8;
                eff_v[k] = vsubq_u16(vld1q_u16(mp + off), vld1q_u16(pat_idx + off));
            }
        } else {
            for (int k = 0; k < 8; ++k) {
                eff_v[k] = vld1q_u16(pat_idx + k * 8);
            }
        }
        return evaluate_with_eff_v_neon(P, O, ply, eff_v, has_mP ? mP_pre : ~0ULL);
#else
        (void)has_mP; (void)mP_pre;
        return evaluate_with_indices_scalar(P, O, ply, pat_idx, stm);
#endif
    }

    EvalOutput evaluate_lazy_with_indices_neon(uint64_t P, uint64_t O, int ply,
                                               const uint16_t pat_idx[kNumPatterns],
                                               uint8_t stm,
                                               int alpha, int beta, int margin,
                                               bool& out_lazy_hit,
                                               bool has_mP, uint64_t mP_pre) const noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
        const auto& tbl = tables();
        const int ply_c    = std::clamp(ply, 0, kNumPlies - 1);
        const int eo16_blk = (ply_c / 8) * 2 + (ply_c & 1);
        const int sub      = (ply_c / 2) & 3;

        const FusedEntry16* fused_blk = weights_->fused.data()
                                      + static_cast<size_t>(eo16_blk) * kFusedStates;
        const int16_t* rest_ply       = weights_->rest.data()
                                      + static_cast<size_t>(ply_c) * kRest40States;

        uint32_t eff_idx[kNumPatterns];
        for (int p = 0; p < kNumFused; ++p) {
            const auto& ps   = tbl.pats[p];
            const uint32_t i = stm ? (ps.max_idx - pat_idx[p]) : pat_idx[p];
            const uint32_t off = ps.table_offset + i;
            eff_idx[p] = off;
            __builtin_prefetch(fused_blk + off, 0, 3);
        }

        int32_t lin_sum = weights_->head.linear_bias[ply_c];
        for (int p = 0; p < kNumFused; ++p) {
            lin_sum += static_cast<int32_t>(fused_blk[eff_idx[p]].w[sub]);
        }

        const int32_t v_fast = apply_pwl_exact(
            std::clamp<int32_t>(asr32<4>(lin_sum), -SCORE_MAX, SCORE_MAX), ply_c, pwl_
        );
        if (v_fast + margin <= alpha) {
            out_lazy_hit = true;
            return EvalOutput{static_cast<int16_t>(std::clamp(v_fast + margin, -SCORE_MAX, SCORE_MAX)), 0};
        }
        if (v_fast - margin >= beta) {
            out_lazy_hit = true;
            return EvalOutput{static_cast<int16_t>(std::clamp(v_fast - margin, -SCORE_MAX, SCORE_MAX)), 0};
        }

        out_lazy_hit = false;
        for (int p = kNumFused; p < kNumPatterns; ++p) {
            const auto& ps   = tbl.pats[p];
            const uint32_t i = stm ? (ps.max_idx - pat_idx[p]) : pat_idx[p];
            const uint32_t off = ps.table_offset + i;
            eff_idx[p] = off;
            __builtin_prefetch(rest_ply + off, 0, 3);
        }

        int16x8_t g0 = vdupq_n_s16(0);
        int16x8_t g1 = vdupq_n_s16(0);
        int16x8_t g2 = vdupq_n_s16(0);
        int16x8_t g3 = vdupq_n_s16(0);
        if (use_nonlinear_) {
            for (int p = 0; p < kNumFused; ++p) {
                const int8x8_t vh = vld1_s8(fused_blk[eff_idx[p]].h);
                if (p < kNumKey14) {
                    g2 = vaddw_s8(g2, vh);
                    if (p < 4) {
                        g0 = vaddw_s8(g0, vh);
                    } else if (p == 8 || p == 9) {
                        g1 = vaddw_s8(g1, vh);
                    }
                } else {
                    g3 = vaddw_s8(g3, vh);
                }
            }
        }

        for (int p = kNumFused; p < kNumPatterns; ++p) {
            lin_sum += static_cast<int32_t>(rest_ply[eff_idx[p]]);
        }

        if (!use_nonlinear_) {
            int32_t sc = std::clamp<int32_t>(asr32<4>(lin_sum), -SCORE_MAX, SCORE_MAX);
            sc = apply_pwl_exact(sc, ply_c, pwl_);
            return EvalOutput{static_cast<int16_t>(sc), 0};
        }
        return finish_eval_neon(P, O, ply_c, lin_sum, g0, g1, g2, g3, has_mP ? mP_pre : ~0ULL);
#else
        (void)has_mP; (void)mP_pre;
        return evaluate_lazy_with_indices_scalar(P, O, ply, pat_idx, stm, alpha, beta, margin, out_lazy_hit);
#endif
    }

    EvalOutput evaluate_lazy_with_indices_scalar(uint64_t P, uint64_t O, int ply,
                                                 const uint16_t pat_idx[kNumPatterns],
                                                 uint8_t stm,
                                                 int alpha, int beta, int margin,
                                                 bool& out_lazy_hit) const noexcept {
        const int32_t v_fast = eval_fast_from_indices(ply, pat_idx, stm);
        if (v_fast + margin <= alpha) {
            out_lazy_hit = true;
            return EvalOutput{static_cast<int16_t>(std::clamp(v_fast + margin, -SCORE_MAX, SCORE_MAX)), 0};
        }
        if (v_fast - margin >= beta) {
            out_lazy_hit = true;
            return EvalOutput{static_cast<int16_t>(std::clamp(v_fast - margin, -SCORE_MAX, SCORE_MAX)), 0};
        }
        out_lazy_hit = false;
        return evaluate_with_indices_scalar(P, O, ply, pat_idx, stm);
    }

    EvalOutput evaluate_with_indices_scalar(uint64_t P, uint64_t O, int ply,
                                            const uint16_t pat_idx[kNumPatterns],
                                            uint8_t stm) const noexcept {
        const auto& tbl = tables();
        const int ply_c    = std::clamp(ply, 0, kNumPlies - 1);
        const int eo16_blk = (ply_c / 8) * 2 + (ply_c & 1);
        const int sub      = (ply_c / 2) & 3;

        const FusedEntry16* fused_blk = weights_->fused.data()
                                      + static_cast<size_t>(eo16_blk) * kFusedStates;
        const int16_t* rest_ply       = weights_->rest.data()
                                      + static_cast<size_t>(ply_c) * kRest40States;

        uint32_t eff_idx[kNumPatterns];
        for (int p = 0; p < kNumFused; ++p) {
            const auto& ps   = tbl.pats[p];
            const uint32_t i = stm ? (ps.max_idx - pat_idx[p]) : pat_idx[p];
            const uint32_t off = ps.table_offset + i;
            eff_idx[p] = off;
            __builtin_prefetch(fused_blk + off, 0, 3);
        }
        for (int p = kNumFused; p < kNumPatterns; ++p) {
            const auto& ps   = tbl.pats[p];
            const uint32_t i = stm ? (ps.max_idx - pat_idx[p]) : pat_idx[p];
            const uint32_t off = ps.table_offset + i;
            eff_idx[p] = off;
            __builtin_prefetch(rest_ply + off, 0, 3);
        }

        int32_t lin_sum = weights_->head.linear_bias[ply_c];
        int16_t g0[8]{}, g1[8]{}, g2[8]{}, g3[8]{};

        for (int p = 0; p < kNumFused; ++p) {
            const FusedEntry16& e = fused_blk[eff_idx[p]];
            lin_sum += static_cast<int32_t>(e.w[sub]);
            if (use_nonlinear_) {
                if (p < kNumKey14) {
                    for (int k = 0; k < 8; ++k) g2[k] = static_cast<int16_t>(g2[k] + e.h[k]);
                    if (p < 4) {
                        for (int k = 0; k < 8; ++k) g0[k] = static_cast<int16_t>(g0[k] + e.h[k]);
                    } else if (p == 8 || p == 9) {
                        for (int k = 0; k < 8; ++k) g1[k] = static_cast<int16_t>(g1[k] + e.h[k]);
                    }
                } else {
                    for (int k = 0; k < 8; ++k) g3[k] = static_cast<int16_t>(g3[k] + e.h[k]);
                }
            }
        }

        for (int p = kNumFused; p < kNumPatterns; ++p) {
            lin_sum += static_cast<int32_t>(rest_ply[eff_idx[p]]);
        }

        if (!use_nonlinear_) {
            int32_t sc = std::clamp<int32_t>(asr32<4>(lin_sum), -SCORE_MAX, SCORE_MAX);
            sc = apply_pwl_exact(sc, ply_c, pwl_);
            return EvalOutput{static_cast<int16_t>(sc), 0};
        }

        int16_t a0[8], a1[8], a2[8], a3[8];
        for (int k = 0; k < 8; ++k) {
            a0[k] = clamp_u7(asr16<2>(g0[k]));
            a1[k] = clamp_u7(asr16<1>(g1[k]));
            a2[k] = clamp_u7(asr16<4>(g2[k]));
            a3[k] = clamp_u7(asr16<3>(g3[k]));
        }

        int16_t terms[48];
        for (int k = 0; k < 8; ++k) {
            terms[0 + k]  = static_cast<int16_t>((a0[k] * a0[k]) >> 7);
            terms[8 + k]  = static_cast<int16_t>((a1[k] * a1[k]) >> 7);
            terms[16 + k] = static_cast<int16_t>((a2[k] * a2[k]) >> 7);
            terms[24 + k] = static_cast<int16_t>((a3[k] * a3[k]) >> 7);
            terms[32 + k] = static_cast<int16_t>((a0[k] * a1[k]) >> 7);
            terms[40 + k] = static_cast<int16_t>((a2[k] * a3[k]) >> 7);
        }

        int32_t cross_sum = 0;
        const int16_t* bp = weights_->head.beta[ply_c];
        for (int i = 0; i < 48; ++i) {
            cross_sum += static_cast<int32_t>(terms[i]) * static_cast<int32_t>(bp[i]);
        }

        int8_t mlp_in[32];
        extract_mobility_features_16_scalar(P, O, mlp_in);
        for (int k = 0; k < 8; ++k) {
            mlp_in[16 + k] = static_cast<int8_t>((terms[0 + k] + terms[8 + k]) >> 1);
            mlp_in[24 + k] = static_cast<int8_t>((terms[16 + k] + terms[24 + k]) >> 1);
        }

        int32_t h1_out[16];
        sdot_linear_scalar<32, 16>(mlp_in, weights_->head.w1[ply_c], weights_->head.b1[ply_c], h1_out);

        int8_t h1_act[16];
        for (int i = 0; i < 16; ++i) {
            const int32_t u = clamp_u7(asr32<7>(h1_out[i]));
            h1_act[i] = static_cast<int8_t>((u * u) >> 7);
        }

        int32_t h2_out[4];
        sdot_linear_scalar<16, 4>(h1_act, weights_->head.w2[ply_c], weights_->head.b2[ply_c], h2_out);

        int32_t total = asr32<4>(lin_sum) + asr32<7>(cross_sum) + asr32<6>(h2_out[0]);
        total = apply_pwl_exact(std::clamp<int32_t>(total, -SCORE_MAX, SCORE_MAX), ply_c, pwl_);
        const int16_t score = static_cast<int16_t>(total);
        const uint16_t sig  = logit_to_sigma(h2_out[1]);
        return EvalOutput{score, sig};
    }

    static PatternTables build_tables() {
        struct BaseDef {
            uint8_t num_cells;
            uint8_t group;
            uint8_t cells[10];
        };
        auto c = [](int r, int col) constexpr -> uint8_t {
            return static_cast<uint8_t>(r * 8 + col);
        };
        const std::array<BaseDef, kNumTypes> bases = {{
            // Key-14 (4 types, 14 instances, 91,854 states)
            {10, 0, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,1),c(1,6)}},
            { 9, 0, {c(0,0),c(0,1),c(0,2),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(2,2),0}},
            { 8, 0, {c(0,0),c(1,1),c(2,2),c(3,3),c(4,4),c(5,5),c(6,6),c(7,7),0,0}},
            { 8, 0, {c(1,0),c(1,1),c(1,2),c(1,3),c(1,4),c(1,5),c(1,6),c(1,7),0,0}},
            // Center-10 (3 types, 10 instances, 19,683 states)
            { 8, 1, {c(2,0),c(2,1),c(2,2),c(2,3),c(2,4),c(2,5),c(2,6),c(2,7),0,0}},
            { 8, 1, {c(3,0),c(3,1),c(3,2),c(3,3),c(3,4),c(3,5),c(3,6),c(3,7),0,0}},
            { 8, 1, {c(3,2),c(3,3),c(3,4),c(3,5),c(4,2),c(4,3),c(4,4),c(4,5),0,0}},
            // Rest-40 (9 types, 40 instances, 298,485 states)
            {10, 2, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(1,0),c(1,1),c(1,2),c(1,3),c(1,4)}},
            {10, 2, {c(0,0),c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(0,7),c(1,2),c(1,5)}},
            {10, 2, {c(0,0),c(0,1),c(0,2),c(0,3),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(3,0)}},
            {10, 2, {c(0,0),c(0,1),c(0,2),c(1,0),c(1,1),c(1,2),c(2,0),c(2,1),c(2,2),c(3,3)}},
            {10, 2, {c(0,1),c(0,2),c(0,3),c(0,4),c(0,5),c(0,6),c(1,2),c(1,3),c(1,4),c(1,5)}},
            { 7, 2, {c(0,1),c(1,2),c(2,3),c(3,4),c(4,5),c(5,6),c(6,7),0,0,0}},
            { 6, 2, {c(0,2),c(1,3),c(2,4),c(3,5),c(4,6),c(5,7),0,0,0,0}},
            { 5, 2, {c(0,3),c(1,4),c(2,5),c(3,6),c(4,7),0,0,0,0,0}},
            { 4, 2, {c(0,4),c(1,5),c(2,6),c(3,7),0,0,0,0,0,0}}
        }};

        uint32_t pow3_arr[11];
        pow3_arr[0] = 1;
        for (int i = 1; i <= 10; ++i) pow3_arr[i] = pow3_arr[i - 1] * 3u;

        PatternTables tbl{};
        int pat_idx      = 0;
        uint32_t off_f   = 0;
        uint32_t off_r   = 0;

        for (int tid = 0; tid < kNumTypes; ++tid) {
            const auto& bd   = bases[tid];
            const int k      = bd.num_cells;
            const uint32_t sc = pow3_arr[k];
            const uint32_t toff = (bd.group < 2) ? off_f : off_r;

            auto& tinfo = tbl.types[tid];
            tinfo.num_cells    = bd.num_cells;
            tinfo.group        = bd.group;
            tinfo.state_count  = sc;
            tinfo.table_offset = toff;

            uint64_t base_mask = 0ULL;
            for (int i = 0; i < k; ++i) base_mask |= (1ULL << bd.cells[i]);

            // Record stabilizer permutations + distinct D4 orbit instances
            std::vector<uint64_t> seen_masks;
            for (int sym = 0; sym < 8; ++sym) {
                uint64_t m = 0ULL;
                uint8_t transformed[10]{};
                for (int i = 0; i < k; ++i) {
                    transformed[i] = static_cast<uint8_t>(d4_sq(bd.cells[i], sym));
                    m |= (1ULL << transformed[i]);
                }
                if (m == base_mask) {
                    const uint8_t si = tinfo.num_stab++;
                    for (int i = 0; i < k; ++i) {
                        for (int j = 0; j < k; ++j) {
                            if (transformed[i] == bd.cells[j]) {
                                tinfo.stab_perms[si][i] = static_cast<uint8_t>(j);
                                break;
                            }
                        }
                    }
                }
                bool dup = false;
                for (uint64_t sm : seen_masks) {
                    if (sm == m) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    seen_masks.push_back(m);
                    auto& ps        = tbl.pats[pat_idx];
                    ps.type_id      = static_cast<uint8_t>(tid);
                    ps.num_cells    = bd.num_cells;
                    ps.group        = bd.group;
                    ps.state_count  = sc;
                    ps.max_idx      = sc - 1u;
                    ps.empty_idx    = (sc - 1u) / 2u;
                    ps.table_offset = toff;
                    tbl.max_idx_arr[pat_idx]      = static_cast<uint16_t>(sc - 1u);
                    tbl.table_offset_arr[pat_idx] = toff;
                    if (pat_idx < kNumFused) {
                        tbl.fused_byte_off[pat_idx] = toff * static_cast<uint32_t>(sizeof(FusedEntry16));
                    } else {
                        tbl.rest_byte_off[pat_idx - kNumFused] = toff * static_cast<uint32_t>(sizeof(int16_t));
                    }
                    for (int i = 0; i < k; ++i) {
                        ps.cells[i] = transformed[i];
                        const uint8_t sq = transformed[i];
                        const uint8_t cidx = tbl.sq_count[sq]++;
                        tbl.sq_updates[sq][cidx] = SqPatUpdate{
                            static_cast<uint16_t>(pow3_arr[i]),
                            static_cast<uint8_t>(pat_idx)
                        };
                        tbl.delta_pow3[sq][pat_idx] = static_cast<uint16_t>(pow3_arr[i]);
                    }
                    ++pat_idx;
                }
            }

            if (bd.group < 2) off_f += sc;
            else off_r += sc;
        }
        return tbl;
    }

    std::shared_ptr<const Weights> weights_;
    alignas(16) uint16_t idx_[kNumPatterns]{};
    uint8_t  stm_           = 0;
    bool     use_nonlinear_ = true;
    PwlCalTable pwl_{};
};

} // namespace p2c::eval
